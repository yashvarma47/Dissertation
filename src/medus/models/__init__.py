"""Model architectures and the layer-group registry.

``resnet18.py``      CIFAR-style ResNet-18 (3x3 stem, no max-pool), as used by AMUN.
``vgg19.py``         VGG19-BN adapted to 32x32 inputs (built, not trained until Phase 9).
``layer_groups.py``  Registry mapping an architecture to its ordered layer groups.
``checkpoint.py``    Checkpoint save/load with provenance metadata.

Layer groups (first implementation, ``L = 6`` for both architectures):

===  ==================  ==================
i    ResNet-18           VGG19
===  ==================  ==================
0    stem (conv1+bn1)    features block 1
1    layer1              features block 2
2    layer2              features block 3
3    layer3              features block 4
4    layer4              features block 5
5    fc                  classifier
===  ==================  ==================

Grouping is deliberately coarse: the chromosome addresses blocks, not individual
PyTorch parameters. A finer decomposition can be introduced later without
changing the chromosome semantics -- only ``L`` changes.
"""

from typing import Any

import torch.nn as nn

from medus.models.checkpoint import (
    CheckpointMetadata,
    load_checkpoint,
    read_metadata,
    save_checkpoint,
)
from medus.models.layer_groups import LayerGroup, LayerGroupRegistry, build_registry
from medus.models.resnet18 import ResNetCIFAR, resnet18_cifar
from medus.models.vgg19 import VGG19CIFAR, vgg19_cifar

#: Config ``model.name`` -> constructor.
MODEL_REGISTRY = {
    "resnet18": resnet18_cifar,
    "vgg19_bn": vgg19_cifar,
    "vgg19": vgg19_cifar,
}


def build_model(model_cfg: dict[str, Any], num_classes: int) -> nn.Module:
    """Instantiate the model named by a model config.

    Raises
    ------
    KeyError
        If ``model_cfg["name"]`` is not a registered architecture.
    """
    name = model_cfg["name"]
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"unknown model '{name}'; available: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name](num_classes=num_classes)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Total number of (optionally only trainable) scalar parameters."""
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad or not trainable_only
    )


__all__ = [
    "MODEL_REGISTRY",
    "build_model",
    "count_parameters",
    "ResNetCIFAR",
    "resnet18_cifar",
    "VGG19CIFAR",
    "vgg19_cifar",
    "LayerGroup",
    "LayerGroupRegistry",
    "build_registry",
    "CheckpointMetadata",
    "save_checkpoint",
    "load_checkpoint",
    "read_metadata",
]
