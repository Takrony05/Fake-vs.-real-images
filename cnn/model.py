"""Small CNN architecture for CIFAKE (32x32 RGB real vs. AI-generated images).

Inspired by Bird & Lotfi (2024), "CIFAKE: Image Classification and Explainable
Identification of AI-Generated Synthetic Images" (arXiv:2303.14126).
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CifakeCNN(nn.Module):
    """Compact 3-block CNN for binary classification of 32x32 RGB images.

    Output is a single logit representing P(FAKE) after sigmoid.
    Label convention: 0 = REAL, 1 = FAKE.
    """

    def __init__(self, dropout: float = 0.5) -> None:
        super().__init__()
        # Block 1: 32x32 -> 16x16
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Block 2: 16x16 -> 8x8
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # Block 3: 8x8 -> 4x4 (conv3 output is 8x8 before pooling — good for Grad-CAM)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (B,)."""
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        logits = self.classifier(x).squeeze(1)
        return logits

    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional layer for Grad-CAM visualization."""
        return self.conv3


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
