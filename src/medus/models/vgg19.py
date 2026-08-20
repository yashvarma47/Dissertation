"""VGG19 (batch-norm) wrapper for CIFAR-sized inputs.

Constructed in Phase 3 so the layer-group registry can be validated against a
real module tree, but **not trained until Phase 9** (supervisor instruction:
ResNet-18 and CIFAR-10 first).

Two changes are needed versus torchvision's ImageNet ``vgg19_bn``:

1. Five max-pools reduce a 32x32 CIFAR image to 1x1, so torchvision's
   ``AdaptiveAvgPool2d(7)`` followed by a 25088-input classifier is both wrong
   and enormous. The classifier is replaced by a single ``Linear(512, C)``.
2. Dropout in the original 3-layer classifier is unnecessary at this width and
   would inject non-determinism into evaluation unless carefully disabled.

The ``features`` numbering is torchvision's and is what
``configs/model/vgg19.yaml`` addresses. Verified against torchvision 0.20.1:
53 feature modules, with block boundaries at the max-pools (indices 6, 13, 26,
39, 52).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import vgg19_bn

#: Index of the last module in each of the five convolutional blocks
#: (each is a MaxPool2d). Used to validate the layer-group config.
VGG19_BN_BLOCK_BOUNDARIES = (6, 13, 26, 39, 52)


class VGG19CIFAR(nn.Module):
    """VGG19-BN adapted to 32x32 inputs.

    Exposes ``features`` and ``classifier`` as top-level attributes so the
    chromosome's layer groups can address them by name.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        backbone = vgg19_bn(weights=None, num_classes=num_classes)

        self.features = backbone.features          # 53 modules, 5 conv blocks
        self.avgpool = nn.AdaptiveAvgPool2d(1)     # 32x32 -> 1x1 after 5 pools
        self.classifier = nn.Linear(512, num_classes)

        self._initialise_classifier()

    def _initialise_classifier(self) -> None:
        nn.init.normal_(self.classifier.weight, 0, 0.01)
        nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.classifier(out)


def vgg19_cifar(num_classes: int = 10) -> VGG19CIFAR:
    """VGG19-BN for CIFAR-sized inputs (~20M parameters)."""
    return VGG19CIFAR(num_classes=num_classes)
