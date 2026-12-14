"""Residual-encoder U-Net, a re-implementation of nnU-Net's ResEnc U-Net
(dynamic_network_architectures.architectures.unet.ResidualEncoderUNet) built from MONAI blocks.

With the M configuration of config.py it has the same layers, the same parameter count (101,953,855)
and the same initialization as the network of nnU-Net e003_nxb18_synth-fixed-nxb18_resencM.

    encoder: stem (conv-norm-act) -> 6 stages; each stage = n residual blocks, the first one strided
    decoder: per level: transposed conv (upsample) -> concat skip -> n conv-norm-act -> 1x1 seg head
    output : training with deep_supervision -> list of logits, full resolution first
             otherwise                      -> full-resolution logits only
"""

import torch
from torch import nn
from monai.networks.blocks import Convolution

NORM = ("instance", {"eps": 1e-5, "affine": True})
ACT = ("leakyrelu", {"negative_slope": 1e-2, "inplace": True})


def conv_norm_act(in_ch, out_ch, kernel_size=3, stride=1, act=ACT, bias=True):
    """Conv3d -> InstanceNorm -> LeakyReLU (no activation if act=None)."""
    return Convolution(3, in_ch, out_ch, strides=stride, kernel_size=kernel_size,
                       norm=NORM, act=act, bias=bias)


class ResidualBlock(nn.Module):
    """nnU-Net BasicBlockD: two 3x3x3 convs + skip; the skip is AvgPool (if strided) + 1x1 conv (if the
    number of channels changes)."""

    def __init__(self, in_ch, out_ch, kernel_size, stride):
        super().__init__()
        self.conv1 = conv_norm_act(in_ch, out_ch, kernel_size, stride)
        self.conv2 = conv_norm_act(out_ch, out_ch, kernel_size, act=None)
        skip = []
        if any(s != 1 for s in stride):
            skip.append(nn.AvgPool3d(stride, stride))
        if in_ch != out_ch:
            skip.append(conv_norm_act(in_ch, out_ch, kernel_size=1, act=None, bias=False))
        self.skip = nn.Sequential(*skip)  # empty Sequential = identity
        self.act = nn.LeakyReLU(1e-2, inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class ResEncUNet(nn.Module):
    def __init__(self, in_channels, num_classes, features_per_stage, strides, kernel_size,
                 n_blocks_per_stage, n_conv_per_stage_decoder, deep_supervision=True):
        super().__init__()
        n_stages = len(features_per_stage)
        strides = [tuple(s) for s in strides]
        self.deep_supervision = deep_supervision

        # ---- encoder
        self.stem = conv_norm_act(in_channels, features_per_stage[0], kernel_size)
        self.encoder_stages = nn.ModuleList()
        in_ch = features_per_stage[0]
        for s in range(n_stages):
            blocks = [ResidualBlock(in_ch, features_per_stage[s], kernel_size, strides[s])]
            blocks += [ResidualBlock(features_per_stage[s], features_per_stage[s], kernel_size, (1, 1, 1))
                       for _ in range(n_blocks_per_stage[s] - 1)]
            self.encoder_stages.append(nn.Sequential(*blocks))
            in_ch = features_per_stage[s]

        # ---- decoder (from the bottleneck up to full resolution)
        self.upsamples = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        self.seg_heads = nn.ModuleList()
        for s in reversed(range(n_stages - 1)):
            below, here = features_per_stage[s + 1], features_per_stage[s]
            self.upsamples.append(nn.ConvTranspose3d(below, here, strides[s + 1], strides[s + 1], bias=True))
            n_conv = n_conv_per_stage_decoder[s]
            convs = [conv_norm_act(2 * here, here, kernel_size)]
            convs += [conv_norm_act(here, here, kernel_size) for _ in range(n_conv - 1)]
            self.decoder_stages.append(nn.Sequential(*convs))
            self.seg_heads.append(nn.Conv3d(here, num_classes, 1, bias=True))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """nnU-Net init: He-normal convs, zero biases, and the last norm of each residual branch set to
        zero so every residual block starts as an identity mapping."""
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(module.weight, a=1e-2)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        if isinstance(module, ResidualBlock):
            norm = module.conv2.adn.N
            nn.init.zeros_(norm.weight)
            nn.init.zeros_(norm.bias)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for stage in self.encoder_stages:
            x = stage(x)
            skips.append(x)

        x = skips[-1]
        outputs = []
        for i, (up, stage, head) in enumerate(zip(self.upsamples, self.decoder_stages, self.seg_heads)):
            x = up(x)
            x = stage(torch.cat([x, skips[-(i + 2)]], dim=1))
            if self.deep_supervision or i == len(self.decoder_stages) - 1:
                outputs.append(head(x))

        outputs = outputs[::-1]  # full resolution first
        return outputs if self.deep_supervision else outputs[0]


def build_network(cfg):
    n = cfg["network"]
    return ResEncUNet(
        in_channels=n["in_channels"],
        num_classes=cfg["num_classes"],
        features_per_stage=n["features_per_stage"],
        strides=n["strides"],
        kernel_size=n["kernel_size"],
        n_blocks_per_stage=n["n_blocks_per_stage"],
        n_conv_per_stage_decoder=n["n_conv_per_stage_decoder"],
        deep_supervision=n["deep_supervision"],
    )
