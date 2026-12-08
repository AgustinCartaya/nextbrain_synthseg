"""Load the weights of a trained nnU-Net ResEnc U-Net (nnUNetResEncUNetMPlans, 3d_fullres) into the
ResEncUNet of ../network.py.

Two conversions are needed:
  1. layer names: nnU-Net (dynamic_network_architectures) names -> ../network.py names
  2. axis order : nnU-Net was trained on SimpleITK arrays (z, y, x); ../network.py works on nibabel arrays
     (x, y, z). The spatial axes of every conv / transposed-conv kernel are reversed, which makes the
     network compute exactly the same function on the transposed image. (The strides in ../config.py
     are already reversed: nnU-Net [2, 2, 1] -> [1, 2, 2].)
"""

import os
import re
import sys

import torch

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP_DIR)
from config import CONFIG  # noqa: E402
from network import build_network  # noqa: E402

# nnU-Net name pattern -> ../network.py name (applied in order, first match wins)
RENAMES = [
    (r"^encoder\.stem\.convs\.0\.conv\.", "stem.conv."),
    (r"^encoder\.stem\.convs\.0\.norm\.", "stem.adn.N."),
    (r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.(conv1|conv2|skip\.1)\.conv\.", r"encoder_stages.\1.\2.\3.conv."),
    (r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.(conv1|conv2|skip\.1)\.norm\.", r"encoder_stages.\1.\2.\3.adn.N."),
    (r"^decoder\.transpconvs\.(\d+)\.", r"upsamples.\1."),
    (r"^decoder\.stages\.(\d+)\.convs\.(\d+)\.conv\.", r"decoder_stages.\1.\2.conv."),
    (r"^decoder\.stages\.(\d+)\.convs\.(\d+)\.norm\.", r"decoder_stages.\1.\2.adn.N."),
    (r"^decoder\.seg_layers\.(\d+)\.", r"seg_heads.\1."),
]


def convert_nnunet_state_dict(nnunet_sd):
    converted = {}
    for key, value in nnunet_sd.items():
        # duplicated references to the same tensors in dynamic_network_architectures
        if key.startswith("decoder.encoder.") or ".all_modules." in key:
            continue
        for pattern, replacement in RENAMES:
            new_key, n = re.subn(pattern, replacement, key)
            if n:
                break
        else:
            raise KeyError(f"No mapping for nnU-Net parameter {key}")
        if value.ndim == 5:  # conv / transposed-conv kernel (out, in, z, y, x) -> (out, in, x, y, z)
            value = value.permute(0, 1, 4, 3, 2)
        converted[new_key] = value.contiguous()
    return converted


def load_nnunet_model(checkpoint_path, cfg=CONFIG, device="cpu"):
    """ResEncUNet (eval mode, full-resolution output only) with the weights of an nnU-Net checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    network = build_network(cfg)
    network.load_state_dict(convert_nnunet_state_dict(ckpt["network_weights"]), strict=True)
    network.deep_supervision = False
    return network.to(device).eval()
