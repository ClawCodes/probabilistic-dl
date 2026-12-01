from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal features of t in [0, 1] (transformer-style, with t scaled by 1000)."""
    t = t.reshape(-1).float() * 1000
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class MLPVelocity(nn.Module):
    """u_theta(x, t): MLP on [flatten(x), emb(t)]; output has the same shape as x.

    `depth` is the number of hidden layers, each `hidden` units wide with SiLU.
    """

    def __init__(self, dim: int, hidden: int = 64, depth: int = 3, temb_dim: int = 32):
        super().__init__()
        self.temb_dim = temb_dim
        layers, width = [], dim + temb_dim
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        layers.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x.flatten(1), time_embedding(t, self.temb_dim)], dim=1)
        return self.net(h).view_as(x)


class ResBlock(nn.Module):
    """GroupNorm -> SiLU -> conv, with the time embedding added between the two convs."""

    def __init__(self, c_in: int, c_out: int, temb_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.temb = nn.Linear(temb_dim, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(e)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SmallUNet(nn.Module):
    """U-Net for 1x28x28 images: 28 -> 14 -> 7 and back, with skip connections.

    Channels are (c, 2c, 2c) at resolutions (28, 14, 7).
    """

    def __init__(self, c: int = 64, temb_dim: int = 128):
        super().__init__()
        self.temb_dim = temb_dim
        self.temb_mlp = nn.Sequential(nn.Linear(temb_dim, 2 * temb_dim), nn.SiLU(), nn.Linear(2 * temb_dim, 2 * temb_dim))
        e = 2 * temb_dim
        self.inp = nn.Conv2d(1, c, 3, padding=1)
        self.down1 = ResBlock(c, c, e)
        self.pool1 = nn.Conv2d(c, c, 3, stride=2, padding=1)            # 28 -> 14
        self.down2 = ResBlock(c, 2 * c, e)
        self.pool2 = nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1)    # 14 -> 7
        self.mid1 = ResBlock(2 * c, 2 * c, e)
        self.mid2 = ResBlock(2 * c, 2 * c, e)
        self.up2 = ResBlock(4 * c, 2 * c, e)                            # cat with down2 skip
        self.up1 = ResBlock(3 * c, c, e)                                # cat with down1 skip
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t):
        e = self.temb_mlp(time_embedding(t, self.temb_dim))
        h = self.inp(x)
        s1 = self.down1(h, e)                                           # c  @ 28
        s2 = self.down2(self.pool1(s1), e)                              # 2c @ 14
        h = self.mid2(self.mid1(self.pool2(s2), e), e)                  # 2c @ 7
        h = F.interpolate(h, scale_factor=2, mode="nearest")            # -> 14
        h = self.up2(torch.cat([h, s2], 1), e)
        h = F.interpolate(h, scale_factor=2, mode="nearest")            # -> 28
        h = self.up1(torch.cat([h, s1], 1), e)
        return self.out(h)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
