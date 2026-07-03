#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Clean AlexNet Encoder
# -----------------------------
class AlexNetEncoder(nn.Module):
    """
    Clean AlexNet-style encoder with BN.

    Input:  (N, 3, H, W), H/W typically 224 or 256
    Output: (N, feat_dim) default feat_dim=1024

    Notes:
      - AdaptiveAvgPool2d((6,6)) makes it tolerant to input spatial size.
      - No FedFA FFALayer / no FDSE DSEConv.
    """
    def __init__(self, feat_dim: int = 1024):
        super().__init__()
        self.feat_dim = int(feat_dim)

        # conv blocks (AlexNet-like)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv2 = nn.Conv2d(64, 192, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm2d(192)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv3 = nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(384)

        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool5 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        # # FC layers to feature embedding
        self.fc1 = nn.Linear(256 * 6 * 6, 4096)
        self.bn_fc1 = nn.BatchNorm1d(4096)

        self.fc2 = nn.Linear(4096, self.feat_dim)
        self.bn_fc2 = nn.BatchNorm1d(self.feat_dim)

    def forward(self, x: torch.Tensor, return_shallow=False) -> torch.Tensor:
        # conv trunk
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        if return_shallow:
            f_s = x
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool5(F.relu(self.bn5(self.conv5(x))))

        # head to embedding
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # (N, 256*6*6)
        #
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = F.relu(self.bn_fc2(self.fc2(x)))  # (N, feat_dim)
        if return_shallow:
            return x, f_s
        return x


# -----------------------------
# Generic classifier wrapper
# -----------------------------
class AlexNetClassifier(nn.Module):
    """
    AlexNetEncoder + Linear head.
    - encoder: outputs feature (feat_dim)
    - head: outputs logits (num_classes)
    """
    def __init__(self, num_classes: int, feat_dim: int = 1024):
        super().__init__()
        self.encoder = AlexNetEncoder(feat_dim=feat_dim)
        # FC layers to feature embedding
        # self.fc1 = nn.Linear(256 * 6 * 6, 4096)
        # self.bn_fc1 = nn.BatchNorm1d(4096)
        #
        # self.fc2 = nn.Linear(4096, self.feat_dim)
        # self.bn_fc2 = nn.BatchNorm1d(self.feat_dim)
        self.head = nn.Linear(int(feat_dim), int(num_classes))
        # self.head = nn.Sequential(
        #     nn.Linear(256 * 6 * 6, 4096),
        #     nn.BatchNorm1d(4096),
        #     nn.Linear(4096, feat_dim),
        #     nn.BatchNorm1d(feat_dim),
        #     nn.Linear(feat_dim, num_classes),  # 如果你有保存 num_classes
        # )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor, return_shallow=False) -> torch.Tensor:
        if return_shallow:
            feat, f_shallow = self.encoder(x, return_shallow)
        else:
            feat = self.encoder(x, return_shallow)
        logits = self.head(feat)
        if return_shallow:
            return logits, f_shallow
        return logits


# -----------------------------
# Dataset-specific wrappers
# -----------------------------
class AlexNetPACS(AlexNetClassifier):
    """PACS has 7 classes."""
    def __init__(self, feat_dim: int = 1024, num_classes: int = 7):
        super().__init__(num_classes=num_classes, feat_dim=feat_dim)


class AlexNetOffice(AlexNetClassifier):
    """
    Office dataset wrapper.
    - If you mean Office-Caltech10: num_classes=10
    - If you mean Office-Home: num_classes=65 (change it accordingly)
    """
    def __init__(self, feat_dim: int = 1024, num_classes: int = 10):
        super().__init__(num_classes=num_classes, feat_dim=feat_dim)


class AlexNetDomainNetTop10(AlexNetClassifier):
    """DomainNet-top10 (your codebase uses 10 classes subset)."""
    def __init__(self, feat_dim: int = 1024, num_classes: int = 10):
        super().__init__(num_classes=num_classes, feat_dim=feat_dim)


# -----------------------------
# Quick sanity checks
# -----------------------------
if __name__ == "__main__":
    x = torch.randn(4, 3, 256, 256)

    m_pacs = AlexNetPACS()
    m_office = AlexNetOffice()          # default 10 classes
    m_dn10 = AlexNetDomainNetTop10()    # default 10 classes

    print("PACS:", m_pacs(x).shape)      # [4, 7]
    print("Office:", m_office(x).shape)  # [4, 10]
    print("DN-top10:", m_dn10(x).shape)  # [4, 10]
