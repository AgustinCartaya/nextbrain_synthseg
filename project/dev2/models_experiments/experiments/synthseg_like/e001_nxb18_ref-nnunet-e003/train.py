"""Train the ResEnc U-Net M baseline (PyTorch + MONAI), reproducing nnU-Net e003_nxb18_synth-fixed-nxb18_resencM fold 0.

    conda activate BrainST        # torch + monai + tensorboard + tqdm
    python train.py               # every setting is in config.py

Each epoch = `num_iterations_per_epoch` training batches + `num_val_iterations_per_epoch` validation
batches (random patches of the validation images, no augmentation), as in nnU-Net. The validation
pseudo-Dice is accumulated over all validation batches (tp/fp/fn per class) and its exponential moving
average selects checkpoint_best.pt.

Output (cfg["output_dir"]):
    training_config.json     copy of the config used
    training_log.txt         epoch summaries
    progress.csv             one row per epoch (losses, Dice per class, lr, time)
    progress.png             losses + pseudo-Dice, epoch time, lr (redrawn every epoch, as nnU-Net)
    tensorboard/             same values for TensorBoard
    checkpoint_latest.pt     every `save_every` epochs (training is resumed from it)
    checkpoint_best.pt       best EMA pseudo-Dice
    checkpoint_final.pt      after the last epoch
    evaluation/              full-image evaluation of the validation set at the end (evaluate.py)
"""

import json
import logging
import os
import random
import time

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from monai.data import CacheDataset, DataLoader
from monai.losses import DeepSupervisionLoss, DiceCELoss
from torch.amp import GradScaler, autocast
from torch.utils.data import RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import data
import evaluate
from config import CONFIG
from network import build_network

logger = logging.getLogger("train")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Not deterministic on purpose: cudnn.benchmark is much faster for 3D convs (nnU-Net does the same).
    torch.backends.cudnn.benchmark = True


def setup_logging(output_dir):
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(os.path.join(output_dir, "training_log.txt")), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)


def save_configuration(cfg, output_dir):
    with open(os.path.join(output_dir, "training_config.json"), "w") as f:
        json.dump(cfg, f, indent=4)


def plot_progress(history, path):
    """nnU-Net-like progress.png: losses + pseudo-Dice, epoch time, learning rate."""
    df = pd.DataFrame(history)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 18))

    ax1.plot(df["epoch"], df["train_loss"], color="b", label="train loss")
    ax1.plot(df["epoch"], df["val_loss"], color="r", label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1b = ax1.twinx()
    ax1b.plot(df["epoch"], df["val_dice_mean"], color="g", ls="dotted", label="pseudo Dice")
    ax1b.plot(df["epoch"], df["val_dice_ema"], color="g", label="pseudo Dice (EMA)")
    ax1b.set_ylabel("pseudo Dice")
    ax1.legend(loc=(0, 1))
    ax1b.legend(loc=(0.2, 1))

    ax2.plot(df["epoch"], df["epoch_time"], color="b")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("time [s]")

    ax3.plot(df["epoch"], df["lr"], color="b")
    ax3.set_xlabel("epoch")
    ax3.set_ylabel("learning rate")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_loss(cfg):
    lc = cfg["loss"]
    w = np.array(lc["deep_supervision_weights"], dtype=float)
    dice_ce = DiceCELoss(
        include_background=lc["include_background"],  # Dice term only; CE always uses all classes
        to_onehot_y=True,
        softmax=True,
        batch=lc["batch_dice"],
        smooth_nr=lc["smooth"],
        smooth_dr=lc["smooth"],
        lambda_dice=lc["lambda_dice"],
        lambda_ce=lc["lambda_ce"],
    )
    # Targets are downsampled (nearest) to each decoder output; weights normalized to sum 1 as nnU-Net.
    return DeepSupervisionLoss(dice_ce, weights=[float(x) for x in w / w.sum()])


def build_loaders(cfg):
    train_list, val_list = data.get_data_lists(cfg)
    train_ds = CacheDataset(train_list, data.get_train_transforms(cfg), cache_rate=cfg["cache_rate"],
                            num_workers=cfg["num_workers"])
    val_ds = CacheDataset(val_list, data.get_val_transforms(cfg), cache_rate=0.0)
    # Images are drawn at random with replacement; one pass over a loader = one epoch.
    bs = cfg["batch_size"]
    train_sampler = RandomSampler(train_ds, replacement=True, num_samples=cfg["num_iterations_per_epoch"] * bs)
    val_sampler = RandomSampler(val_ds, replacement=True, num_samples=cfg["num_val_iterations_per_epoch"] * bs)
    loader_kwargs = dict(batch_size=bs, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(train_ds, sampler=train_sampler, num_workers=cfg["num_workers"], **loader_kwargs)
    val_loader = DataLoader(val_ds, sampler=val_sampler, num_workers=max(1, cfg["num_workers"] // 2),
                            **loader_kwargs)
    logger.info(f"Fold {cfg['fold']}: {len(train_list)} training / {len(val_list)} validation images")
    return train_loader, val_loader


def save_checkpoint(path, network, optimizer, lr_scheduler, scaler, epoch, best_ema, ema, history, cfg):
    torch.save({
        "network": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "grad_scaler": scaler.state_dict(),
        "epoch": epoch,  # number of finished epochs
        "best_ema": best_ema,
        "ema": ema,
        "history": history,
        "config": cfg,
    }, path)
    logger.info(f"Saved {path}")


def load_checkpoint(path, network, optimizer, lr_scheduler, scaler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    network.load_state_dict(ckpt["network"])
    optimizer.load_state_dict(ckpt["optimizer"])
    lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
    scaler.load_state_dict(ckpt["grad_scaler"])
    logger.info(f"Resumed from {path} (epoch {ckpt['epoch']})")
    return ckpt["epoch"], ckpt["best_ema"], ckpt["ema"], ckpt["history"]


@torch.no_grad()
def validation(model, val_loader, loss_fn, num_classes, device, amp):
    """Validation loss and pseudo-Dice per foreground class over random validation patches."""
    model.eval()
    tp = torch.zeros(num_classes - 1, device=device)
    fp = torch.zeros_like(tp)
    fn = torch.zeros_like(tp)
    losses = []
    for batch in val_loader:
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True).float()
        with autocast("cuda", enabled=amp):
            output = model(image)
            losses.append(loss_fn(output, label).item())
        pred = (output[0] if isinstance(output, (list, tuple)) else output).argmax(1)
        target = label[:, 0].long()
        for c in range(1, num_classes):
            p, g = pred == c, target == c
            tp[c - 1] += (p & g).sum()
            fp[c - 1] += (p & ~g).sum()
            fn[c - 1] += (~p & g).sum()
    dice = (2 * tp / (2 * tp + fp + fn)).cpu().numpy()  # NaN for a class absent from all patches
    model.train()
    return float(np.mean(losses)), dice


def train(cfg):
    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)
    set_seed(cfg["seed"])
    save_configuration(cfg, output_dir)
    device = torch.device(cfg["device"])
    class_names = data.get_class_names(cfg)

    # ---- data
    train_loader, val_loader = build_loaders(cfg)

    # ---- network, loss, optimizer, lr scheduler
    network = build_network(cfg).to(device)
    logger.info(f"Network parameters: {sum(p.numel() for p in network.parameters()):,}")
    model = torch.compile(network) if cfg["compile"] else network  # same parameters, saved via `network`
    loss_fn = build_loss(cfg)
    optimizer = torch.optim.SGD(network.parameters(), lr=cfg["initial_lr"], momentum=cfg["momentum"],
                                nesterov=True, weight_decay=cfg["weight_decay"])
    lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=cfg["num_epochs"],
                                                         power=cfg["poly_lr_power"])
    scaler = GradScaler("cuda", enabled=cfg["amp"])

    # ---- resume
    start_epoch, best_ema, ema, history = 0, -np.inf, None, []
    latest_path = os.path.join(output_dir, "checkpoint_latest.pt")
    if cfg["resume"] and os.path.exists(latest_path):
        start_epoch, best_ema, ema, history = load_checkpoint(latest_path, network, optimizer, lr_scheduler,
                                                              scaler, device)

    writer = SummaryWriter(os.path.join(output_dir, "tensorboard"))

    def ckpt_args(n_finished_epochs):
        return network, optimizer, lr_scheduler, scaler, n_finished_epochs, best_ema, ema, history, cfg

    # ---- training loop
    model.train()
    for epoch in range(start_epoch, cfg["num_epochs"]):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_losses = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=cfg["amp"]):
                output = model(image)
                loss = loss_fn(output, label)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), cfg["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())
        lr_scheduler.step()

        # ---- validation
        val_loss, dice = validation(model, val_loader, loss_fn, cfg["num_classes"], device, cfg["amp"])
        mean_dice = float(np.nanmean(dice))
        ema = mean_dice if ema is None else cfg["ema_dice_alpha"] * ema + (1 - cfg["ema_dice_alpha"]) * mean_dice
        train_loss = float(np.mean(train_losses))
        epoch_time = time.time() - t0

        # ---- logging
        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
               "val_dice_mean": mean_dice, "val_dice_ema": ema, "epoch_time": epoch_time}
        row.update({f"dice_{name}": float(d) for name, d in zip(class_names[1:], dice)})
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(output_dir, "progress.csv"), index=False)
        plot_progress(history, os.path.join(output_dir, "progress.png"))
        for key in ("lr", "train_loss", "val_loss", "val_dice_mean", "val_dice_ema", "epoch_time"):
            writer.add_scalar(key, row[key], epoch)
        for name, d in zip(class_names[1:], dice):
            writer.add_scalar(f"val_dice/{name}", d, epoch)
        logger.info(f"Epoch {epoch} | lr {lr:.5f} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
                    f"pseudo Dice {mean_dice:.4f} (EMA {ema:.4f}) | {epoch_time:.1f} s")
        logger.info("  Dice per class: " + " ".join(f"{d:.3f}" for d in dice))

        # ---- checkpoints
        if ema > best_ema:
            best_ema = ema
            logger.info(f"  New best EMA pseudo Dice: {best_ema:.4f}")
            save_checkpoint(os.path.join(output_dir, "checkpoint_best.pt"), *ckpt_args(epoch + 1))
        if (epoch + 1) % cfg["save_every"] == 0:
            save_checkpoint(latest_path, *ckpt_args(epoch + 1))

    save_checkpoint(os.path.join(output_dir, "checkpoint_final.pt"), *ckpt_args(cfg["num_epochs"]))
    save_checkpoint(latest_path, *ckpt_args(cfg["num_epochs"]))
    writer.close()

    # ---- full-image evaluation of the validation images (nnU-Net does this at the end of training)
    if cfg["evaluate_at_end"]:
        del model, optimizer
        torch.cuda.empty_cache()
        evaluate.evaluate(cfg, "checkpoint_final.pt")


if __name__ == "__main__":
    train(CONFIG)
