"""Phase 3 smoke tests: model construction, forward passes, layer groups, checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from medus.models import (
    CheckpointMetadata,
    build_model,
    build_registry,
    count_parameters,
    load_checkpoint,
    read_metadata,
    resnet18_cifar,
    save_checkpoint,
    vgg19_cifar,
)
from medus.models.vgg19 import VGG19_BN_BLOCK_BOUNDARIES
from medus.utils.config import load_config
from medus.utils.seeding import seed_everything


# --------------------------------------------------------------------------
# Forward passes
# --------------------------------------------------------------------------

def test_resnet18_forward_shape() -> None:
    model = resnet18_cifar(num_classes=10).eval()
    with torch.no_grad():
        out = model(torch.randn(8, 3, 32, 32))
    assert out.shape == (8, 10)


def test_vgg19_forward_shape() -> None:
    model = vgg19_cifar(num_classes=10).eval()
    with torch.no_grad():
        out = model(torch.randn(8, 3, 32, 32))
    assert out.shape == (8, 10)


def test_resnet18_stem_is_the_cifar_variant() -> None:
    """A 7x7 stride-2 stem plus max-pool would destroy 32x32 inputs."""
    model = resnet18_cifar()
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert not hasattr(model, "maxpool")


def test_resnet18_parameter_count_is_the_expected_11m() -> None:
    assert 11_000_000 < count_parameters(resnet18_cifar(num_classes=10)) < 11_400_000


def test_models_are_reproducible_under_a_seed() -> None:
    seed_everything(42)
    a = resnet18_cifar()
    seed_everything(42)
    b = resnet18_cifar()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_backward_pass_produces_gradients() -> None:
    model = resnet18_cifar()
    loss = torch.nn.functional.cross_entropy(
        model(torch.randn(4, 3, 32, 32)), torch.randint(0, 10, (4,))
    )
    loss.backward()
    assert model.conv1.weight.grad is not None
    assert torch.isfinite(loss)


def test_build_model_from_config() -> None:
    for name in ("model/resnet18.yaml", "model/vgg19.yaml"):
        model_cfg = load_config(name)["model"]
        model = build_model(model_cfg, num_classes=10).eval()
        with torch.no_grad():
            assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_unknown_model_raises() -> None:
    with pytest.raises(KeyError, match="unknown model"):
        build_model({"name": "not_a_model"}, num_classes=10)


def test_vgg19_block_boundaries_match_torchvision() -> None:
    """Guards the hand-written features.N indices in configs/model/vgg19.yaml."""
    model = vgg19_cifar()
    assert len(model.features) == 53
    for boundary in VGG19_BN_BLOCK_BOUNDARIES:
        assert isinstance(model.features[boundary], torch.nn.MaxPool2d)


# --------------------------------------------------------------------------
# Layer-group registry
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "config_name", ["model/resnet18.yaml", "model/vgg19.yaml"]
)
def test_registry_has_six_groups_covering_every_parameter(config_name: str) -> None:
    model_cfg = load_config(config_name)["model"]
    model = build_model(model_cfg, num_classes=10)
    registry = build_registry(model, model_cfg, require_full_coverage=True)

    assert len(registry) == 6  # L = 6
    covered = {name for group in registry for name in group.parameter_names}
    assert covered == set(dict(model.named_parameters()))


def test_registry_groups_are_disjoint() -> None:
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model = build_model(model_cfg, num_classes=10)
    registry = build_registry(model, model_cfg)

    seen: set[str] = set()
    for group in registry:
        assert not (seen & set(group.parameter_names))
        seen |= set(group.parameter_names)


def test_registry_names_are_in_forward_order() -> None:
    model_cfg = load_config("model/resnet18.yaml")["model"]
    registry = build_registry(build_model(model_cfg, num_classes=10), model_cfg)
    assert registry.names == ["stem", "layer1", "layer2", "layer3", "layer4", "fc"]


def test_registry_rejects_a_missing_module() -> None:
    model = resnet18_cifar()
    bad_cfg = {"layer_groups": [{"name": "ghost", "modules": ["layer99"]}]}
    with pytest.raises(KeyError, match="does not exist"):
        build_registry(model, bad_cfg, require_full_coverage=False)


def test_registry_rejects_overlapping_groups() -> None:
    model = resnet18_cifar()
    bad_cfg = {
        "layer_groups": [
            {"name": "a", "modules": ["layer1"]},
            {"name": "b", "modules": ["layer1"]},
        ]
    }
    with pytest.raises(ValueError, match="disjoint"):
        build_registry(model, bad_cfg, require_full_coverage=False)


def test_registry_rejects_incomplete_coverage() -> None:
    model = resnet18_cifar()
    partial_cfg = {"layer_groups": [{"name": "only_fc", "modules": ["fc"]}]}
    with pytest.raises(ValueError, match="unreachable"):
        build_registry(model, partial_cfg, require_full_coverage=True)


def test_set_trainable_applies_the_activation_mask() -> None:
    """This is the `b` gene: b_i = 0 must freeze exactly group i."""
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model = build_model(model_cfg, num_classes=10)
    registry = build_registry(model, model_cfg)

    mask = [True, False, False, False, False, True]  # stem + fc active
    registry.set_trainable(mask)

    for group, expected in zip(registry, mask):
        for parameter in registry.parameters_of(group.index):
            assert parameter.requires_grad is expected


def test_set_trainable_rejects_a_wrong_length_mask() -> None:
    model_cfg = load_config("model/resnet18.yaml")["model"]
    registry = build_registry(build_model(model_cfg, num_classes=10), model_cfg)
    with pytest.raises(ValueError, match="expected 6"):
        registry.set_trainable([True, False])


def test_freeze_then_unfreeze_round_trips() -> None:
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model = build_model(model_cfg, num_classes=10)
    registry = build_registry(model, model_cfg)
    total = count_parameters(model)

    registry.freeze_all()
    assert count_parameters(model, trainable_only=True) == 0
    registry.unfreeze_all()
    assert count_parameters(model, trainable_only=True) == total


def test_frozen_group_receives_no_gradient() -> None:
    """The freeze primitive must actually stop a gradient step reaching a group."""
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model = build_model(model_cfg, num_classes=10)
    registry = build_registry(model, model_cfg)
    registry.set_trainable([False, False, False, False, False, True])  # fc only

    loss = torch.nn.functional.cross_entropy(
        model(torch.randn(4, 3, 32, 32)), torch.randint(0, 10, (4,))
    )
    loss.backward()

    assert model.conv1.weight.grad is None
    assert model.fc.weight.grad is not None


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------

def test_checkpoint_round_trip_preserves_weights(tmp_path: Path) -> None:
    seed_everything(42)
    original = resnet18_cifar()
    path = save_checkpoint(
        tmp_path / "model.pt",
        original,
        CheckpointMetadata(model_name="resnet18", dataset="cifar10", seed=42, epoch=3),
    )

    restored = resnet18_cifar()
    metadata = load_checkpoint(path, restored)

    for a, b in zip(original.state_dict().values(), restored.state_dict().values()):
        assert torch.equal(a, b)
    assert metadata["epoch"] == 3
    assert metadata["seed"] == 42
    assert metadata["torch_version"] == torch.__version__


def test_checkpoint_saves_optimizer_state(tmp_path: Path) -> None:
    model = resnet18_cifar()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    path = save_checkpoint(
        tmp_path / "model.pt",
        model,
        CheckpointMetadata(model_name="resnet18", dataset="cifar10", seed=42),
        optimizer=optimizer,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert "optimizer_state_dict" in payload


def test_metadata_readable_without_loading_weights(tmp_path: Path) -> None:
    path = save_checkpoint(
        tmp_path / "model.pt",
        resnet18_cifar(),
        CheckpointMetadata(
            model_name="resnet18", dataset="cifar10", seed=7, notes="phase 3"
        ),
    )
    meta = read_metadata(path)
    assert meta["seed"] == 7
    assert meta["notes"] == "phase 3"
    assert path.with_suffix(".json").is_file()


def test_loading_a_missing_checkpoint_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt", resnet18_cifar())


def test_architecture_mismatch_is_detected(tmp_path: Path) -> None:
    """strict=True must catch loading a checkpoint into the wrong architecture."""
    path = save_checkpoint(
        tmp_path / "model.pt",
        resnet18_cifar(num_classes=10),
        CheckpointMetadata(model_name="resnet18", dataset="cifar10", seed=42),
    )
    with pytest.raises(RuntimeError):
        load_checkpoint(path, vgg19_cifar(num_classes=10))


@pytest.mark.gpu
def test_fp32_training_step_is_numerically_finite() -> None:
    """Regression guard for the AMP finding.

    Under fp16 autocast this model produces NaN activations in layer4 on the
    GTX 1650. Training therefore runs in fp32, and this test fails if a future
    change reintroduces a numerically unstable precision path.
    """
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")

    seed_everything(42, deterministic=False)
    model = resnet18_cifar(num_classes=10).cuda().train()
    images = torch.randn(32, 3, 32, 32, device="cuda")
    labels = torch.randint(0, 10, (32,), device="cuda")

    loss = torch.nn.functional.cross_entropy(model(images), labels)
    loss.backward()

    assert torch.isfinite(loss), f"non-finite loss in fp32: {loss}"
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient in {name}"


@pytest.mark.gpu
def test_forward_pass_on_cuda_at_eval_batch_size() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")

    data_cfg = load_config("data/cifar10.yaml")["data"]
    batch = data_cfg["batch_size"]["eval"]
    model = resnet18_cifar(num_classes=10).cuda().eval()
    with torch.no_grad():
        out = model(torch.randn(batch, 3, 32, 32, device="cuda"))
    torch.cuda.synchronize()
    assert out.shape == (batch, 10)
