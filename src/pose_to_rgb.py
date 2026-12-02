"""Photoreal pose→RGB: pix2pix UNet + PatchGAN (InstanceNorm, from scratch)."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, down=True, norm=True, dropout=False):
        super().__init__()
        if down:
            conv = nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=not norm)
        else:
            conv = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=not norm)
        layers: list[nn.Module] = [conv]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.LeakyReLU(0.2, inplace=True) if down else nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PoseToRGB(nn.Module):
    """UNet generator: pose (+ optional locked appearance ref) → RGB in [-1, 1].

    in_ch=3  → pose only
    in_ch=6  → pose (3) + reference person frame (3)  [one-person lock]
    """

    def __init__(self, in_ch=3, out_ch=3, base=64):
        super().__init__()
        self.in_ch = in_ch
        self.down1 = ConvBlock(in_ch, base, down=True, norm=False)  # /2
        self.down2 = ConvBlock(base, base * 2)
        self.down3 = ConvBlock(base * 2, base * 4)
        self.down4 = ConvBlock(base * 4, base * 8)
        self.down5 = ConvBlock(base * 8, base * 8)
        self.down6 = ConvBlock(base * 8, base * 8)
        self.up1 = ConvBlock(base * 8, base * 8, down=False, dropout=True)
        self.up2 = ConvBlock(base * 16, base * 8, down=False, dropout=True)
        self.up3 = ConvBlock(base * 16, base * 4, down=False)
        self.up4 = ConvBlock(base * 8, base * 2, down=False)
        self.up5 = ConvBlock(base * 4, base, down=False)
        self.up6 = nn.Sequential(
            nn.ConvTranspose2d(base * 2, out_ch, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        u1 = self.up1(d6)
        u2 = self.up2(torch.cat([u1, d5], dim=1))
        u3 = self.up3(torch.cat([u2, d4], dim=1))
        u4 = self.up4(torch.cat([u3, d3], dim=1))
        u5 = self.up5(torch.cat([u4, d2], dim=1))
        return self.up6(torch.cat([u5, d1], dim=1))


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=None, base=64, cond_ch=3):
        # cond_ch (pose[+ref]) + rgb(3)
        super().__init__()
        if in_ch is None:
            in_ch = cond_ch + 3
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.InstanceNorm2d(base * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.InstanceNorm2d(base * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, base * 8, 4, 1, 1),
            nn.InstanceNorm2d(base * 8, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 8, 1, 4, 1, 1),
        )

    def forward(self, pose_rgb, real_or_fake):
        return self.net(torch.cat([pose_rgb, real_or_fake], dim=1))
