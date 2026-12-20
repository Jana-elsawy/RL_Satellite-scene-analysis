"""Small U-Net for CPU-only training. Imported only by the segmentation code, never by the RL core."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Encoder-decoder with `depth` 2x downsamplings. Output is logits at the input resolution.

    Input height and width must be multiples of 2**depth.
    """

    def __init__(self, in_ch: int, out_ch: int = 1, base: int = 16, depth: int = 3):
        super().__init__()
        chans = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(in_ch, chans[0])] + [_block(chans[i], chans[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.Conv2d(chans[i + 1], chans[i], 1) for i in range(depth)])
        self.dec = nn.ModuleList([_block(2 * chans[i], chans[i]) for i in range(depth)])
        self.head = nn.Conv2d(chans[0], out_ch, 1)
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for i in reversed(range(self.depth)):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        return self.head(x)

    @property
    def multiple(self) -> int:
        return 2 ** self.depth


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
