# -*- coding: utf-8 -*-
"""
UNet baseline modified according to MUnet.

This version is designed for a fair comparison with MUnet:

- Same input format: [B, inc, H, W]
- Same constructor style: UNet(inc, outc, midc=16, stages=4)
- Same number of encoder/decoder stages
- Same Conv3x3 block style as MUnet
- Same training/eval return style:
    train(): returns multiscale outputs list
    eval():  returns final output
"""

import torch
import torch.nn as nn


class Conv3x3(nn.Module):
    def __init__(self, inc, outc, stride):
        super().__init__()
        self.conv = nn.Conv2d(inc, outc, 3, stride, 1)
        self.bn = nn.BatchNorm2d(outc)
        self.relu = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class UNet(nn.Module):
    def __init__(self, inc, outc, midc=16, stages=4):
        super().__init__()

        self.inc = inc
        self.outc = outc
        self.midc = midc
        self.stages = stages

        # MUnet 中每个模态是 1 -> midc
        # 这里 UNet 直接把所有模态拼在一起输入，因此是 inc -> midc
        self.inconv = Conv3x3(inc, midc, 1)

        # Encoder
        # 通道变化保持和 MUnet 融合后的特征通道一致：
        # midc -> midc*2 -> midc*4 -> ...
        self.encs = nn.ModuleList()
        stagec = midc
        for _ in range(stages):
            self.encs.append(Conv3x3(stagec, stagec * 2, 2))
            stagec *= 2

        # Decoder
        # 这里的结构和 MUnet 中的 decoder 保持一致
        self.dec = nn.ModuleList()
        self.convouts = nn.ModuleList()

        for _ in range(stages):
            self.dec.append(
                nn.ModuleList([
                    nn.ConvTranspose2d(stagec, stagec // 2, 2, 2),
                    Conv3x3(stagec, stagec // 2, 1)
                ])
            )

            stagec //= 2

            # 多尺度输出头，和 MUnet 保持一致
            self.convouts.append(
                nn.Conv2d(stagec, outc, 1, 1, 0)
            )

    def forward(self, x, return_features=False):
        if x.shape[1] != self.inc:
            raise ValueError(
                f"Expected input with {self.inc} channels, "
                f"but got {x.shape[1]} channels."
            )

        # Encoder
        feas = []
        fea = self.inconv(x)

        for layer in self.encs:
            fea = layer(fea)
            feas.append(fea)

        # Decoder
        outs = []
        fea = feas[-1]

        for i, (up, merge) in enumerate(self.dec):
            fea = up(fea)

            if i < len(feas) - 1:
                fea = merge(
                    torch.cat([fea, feas[-2 - i]], dim=1)
                )

            out = self.convouts[i](fea)
            outs.append(out)

        if return_features:
            return (outs if self.training else out), fea
        if self.training:
            return outs
        else:
            return out

