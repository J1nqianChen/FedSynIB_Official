#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DSE-AlexNet extracted from the provided FDSE code.

Key points:
- Keep module attribute names: Vshare, norm_V, Up, Vbias, bn, head
  to match FDSE's hard-coded key splitting rules.
- Provide three dataset heads:
  - DSEAlexNetDomainNet(num_classes=10)
  - DSEAlexNetPACS(num_classes=7)
  - DSEAlexNetOfficeHome(num_classes=65)  # OfficeHome default is 65 classes
- No dependency on FLGo.
"""

import math
from collections import OrderedDict
import torch
import torch.nn as nn


class DSEConv(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super().__init__()
        self.oup = oup
        self._relu_flag = relu

        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)

        self.Vshare = nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=True)
        self.norm_V = nn.BatchNorm2d(init_channels)
        self.relu = nn.ReLU(inplace=True)

        self.Up = nn.Conv2d(
            init_channels,
            new_channels,
            dw_size,
            1,
            dw_size // 2,
            groups=init_channels,
            bias=False
        )

        self.Vbias = nn.Parameter(torch.zeros(oup))
        self.bn = nn.BatchNorm2d(oup)

    def forward(self, x):
        x1 = self.relu(self.norm_V(self.Vshare(x)))
        x2 = self.Up(x1)
        out = torch.cat([x1, x2], dim=1)
        out = out[:, :self.oup, :, :]

        # identical to your code (but using a cleaner broadcast)
        out = out + self.Vbias.view(1, -1, 1, 1).expand(out.shape[0], -1, out.shape[2], out.shape[3])

        out = self.bn(out)
        if self._relu_flag:
            out = self.relu(out)
        return out


class DSELinear(nn.Module):
    def __init__(self, inp, oup, ratio=2, relu=True):
        super().__init__()
        self._relu_flag = relu

        init_channels = math.ceil(oup / ratio)
        new_channels = oup

        # Keep the same naming as the provided code
        self.Vshare = nn.Conv2d(inp, init_channels, 1, bias=True)
        self.norm_V = nn.BatchNorm2d(init_channels)
        self.relu = nn.ReLU(inplace=True)

        self.Up = nn.Conv2d(init_channels, new_channels, 1, groups=init_channels, bias=False)

        self.Vbias = nn.Parameter(torch.zeros(oup))
        self.bn = nn.BatchNorm1d(oup)

    def forward(self, x):
        # x: [B, inp]
        x = x.unsqueeze(-1).unsqueeze(-1)         # [B, inp, 1, 1]
        x1 = self.relu(self.norm_V(self.Vshare(x)))
        x2 = self.Up(x1)                          # [B, oup, 1, 1]
        x3 = x2.squeeze(-1).squeeze(-1)           # [B, oup]
        out = self.bn(x3 + self.Vbias)
        if self._relu_flag:
            out = self.relu(out)
        return out


class AlexNetEncoder(nn.Module):
    """
    DSE-AlexNet encoder used in the provided FDSE code.
    (Designed for DomainNet / Office* / PACS style DG benchmarks.)
    """
    def __init__(self, ratio=2):
        super().__init__()
        self.features = nn.Sequential(OrderedDict([
            ('conv1', DSEConv(3, 64,  kernel_size=11, stride=4, ratio=ratio)),
            ('maxpool1', nn.MaxPool2d(kernel_size=3, stride=2)),
            ('conv2', DSEConv(64, 192, kernel_size=5,  stride=1, ratio=ratio)),
            ('maxpool2', nn.MaxPool2d(kernel_size=3, stride=2)),
            ('conv3', DSEConv(192, 384, kernel_size=3, stride=1, ratio=ratio)),
            ('conv4', DSEConv(384, 256, kernel_size=3, stride=1, ratio=ratio)),
            ('conv5', DSEConv(256, 256, kernel_size=3, stride=1, ratio=ratio)),
            ('maxpool5', nn.MaxPool2d(kernel_size=3, stride=2)),
        ]))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = DSELinear(256 * 6 * 6, 1024, ratio=ratio)
        self.fc2 = DSELinear(1024, 1024, ratio=ratio)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x


class DSEAlexNet(nn.Module):
    """
    Generic DSE-AlexNet with a named 'head' classifier (important for FDSE splitting).
    """
    def __init__(self, num_classes: int, ratio: int = 2):
        super().__init__()
        self.encoder = AlexNetEncoder(ratio=ratio)
        self.head = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.encoder(x)
        x = self.head(x)
        return x


# -------- Convenience wrappers (match your planned datasets) --------

class DSEAlexNetPACS(DSEAlexNet):
    def __init__(self, num_classes: int = 7, ratio: int = 2):
        super().__init__(num_classes=num_classes, ratio=ratio)


class DSEAlexNetDomainNet(DSEAlexNet):
    # NOTE: DomainNet real benchmark typically has 345 classes.
    # Your provided code sets head out_features=10 (likely a simplified split).
    def __init__(self, num_classes: int = 10, ratio: int = 2):
        super().__init__(num_classes=num_classes, ratio=ratio)


class DSEAlexNetOfficeHome(DSEAlexNet):
    # OfficeHome default is 65 classes.
    def __init__(self, num_classes: int = 65, ratio: int = 2):
        super().__init__(num_classes=num_classes, ratio=ratio)
