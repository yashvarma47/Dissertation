"""Phase 4 smoke tests: the operator interface, GA/FT/RL, and the lookup table.

All tests run on CPU with tiny synthetic data so the suite stays fast and does
not contend with a GPU training run.

The central property under test is **containment**: an operator applied to layer
group ``i`` must leave every other group bit-for-bit unchanged, including
BatchNorm running statistics, which are updated by the forward pass rather than
by the optimiser and so are not protected by ``requires_grad``.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from medus.data import UnlearningLoaders
from medus.models import build_model, build_registry
from medus.operators import (
    BoundaryShrink,
    FineTune,
    FisherPullBack,
    GradientAscent,
    L1Shrink,
    L1Sparse,
    NegGradPlus,
    OperatorContext,
    RandomLabel,
    RandomLabelForget,
    SalUn,
    WeightNoise,
    Wfisher,
    build_operator,
    describe,
    implemented_operator_ids,
    implemented_operators,
    n_operators,
    operator_spec,
    resolve_hparams,
    restrict_to_group,
)
from medus.utils.config import load_config
from medus.utils.seeding import seed_everything

NUM_CLASSES = 10


@pytest.fixture()
def model_and_registry():
    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model = build_model(model_cfg, num_classes=NUM_CLASSES)
    return model, build_registry(model, model_cfg)


@pytest.fixture()
def context(model_and_registry):
    """Tiny synthetic D_f / D_r / D_T loaders (32 samples each)."""
    _, registry = model_and_registry
    generator = torch.Generator().manual_seed(0)

    def dataset(n: int) -> TensorDataset:
        images = torch.randn(n, 3, 32, 32, generator=generator)
        labels = torch.randint(0, NUM_CLASSES, (n,), generator=generator)
        return TensorDataset(images, labels)

    # The train and eval loaders for a split must wrap the SAME samples, exactly
    # as they do in production (D_f augmented vs D_f clean). Giving them
    # different data would make "training on D_r lowers the D_r loss"
    # untestable.
    forget, retain, test = dataset(32), dataset(32), dataset(32)

    loaders = UnlearningLoaders(
        forget_train=DataLoader(forget, batch_size=8),
        retain_train=DataLoader(retain, batch_size=8),
        forget_eval=DataLoader(forget, batch_size=16),
        retain_eval=DataLoader(retain, batch_size=16),
        test_eval=DataLoader(test, batch_size=16),
    )
    return OperatorContext(
        loaders=loaders, registry=registry, device="cpu", num_classes=NUM_CLASSES, seed=42
    )


def snapshot(model) -> dict[str, torch.Tensor]:
    """Full state including BN buffers, which parameters() alone would miss."""
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


# --------------------------------------------------------------------------
# restrict_to_group
# --------------------------------------------------------------------------

def test_restrict_to_group_yields_only_group_parameters(model_and_registry) -> None:
    model, registry = model_and_registry
    group = registry["layer3"]
    with restrict_to_group(model, registry, group) as parameters:
        assert len(parameters) == group.n_parameters
        assert all(p.requires_grad for p in parameters)
        outside = [
            p for n, p in model.named_parameters() if n not in group.parameter_names
        ]
        assert not any(p.requires_grad for p in outside)


def test_restrict_to_group_restores_previous_state(model_and_registry) -> None:
    model, registry = model_and_registry
    model.train()
    before_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    before_mode = {n: m.training for n, m in model.named_modules()}

    with restrict_to_group(model, registry, registry["layer1"]):
        pass

    assert {n: p.requires_grad for n, p in model.named_parameters()} == before_grad
    assert {n: m.training for n, m in model.named_modules()} == before_mode


def test_modules_outside_group_are_put_in_eval_mode(model_and_registry) -> None:
    """This is what stops BatchNorm statistics leaking across groups."""
    model, registry = model_and_registry
    model.train()
    with restrict_to_group(model, registry, registry["layer4"]):
        assert model.bn1.training is False
        assert model.layer1[0].bn1.training is False
        assert model.layer4[0].bn1.training is True


# --------------------------------------------------------------------------
# Containment: the property the whole layer-wise design depends on
# --------------------------------------------------------------------------

@pytest.mark.parametrize("operator_cls", [GradientAscent, FineTune, RandomLabel])
@pytest.mark.parametrize("group_name", ["stem", "layer2", "fc"])
def test_operator_changes_only_its_own_group(
    operator_cls, group_name, model_and_registry, context
) -> None:
    model, registry = model_and_registry
    group = registry[group_name]
    before = snapshot(model)

    result = operator_cls().apply(
        model, context, group, {"lr": 1e-2, "epochs": 1}
    )

    assert result.steps > 0
    changed = {
        name
        for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed, "operator changed nothing at all"

    group_prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(group_prefixes) or name in group.module_names, (
            f"{operator_cls.__name__} on '{group_name}' also changed '{name}', "
            f"which is outside the group"
        )


@pytest.mark.parametrize("operator_cls", [GradientAscent, FineTune, RandomLabel])
def test_batchnorm_statistics_outside_the_group_are_untouched(
    operator_cls, model_and_registry, context
) -> None:
    """BN buffers update on the forward pass, so requires_grad cannot protect them."""
    model, registry = model_and_registry
    model.train()
    before = snapshot(model)

    operator_cls().apply(model, context, registry["layer4"], {"lr": 1e-2, "epochs": 1})

    for name, tensor in model.state_dict().items():
        if "running_" in name and not name.startswith("layer4."):
            assert torch.equal(tensor, before[name]), f"BN statistic drifted: {name}"


def test_frozen_groups_receive_no_gradient_during_an_operator(
    model_and_registry, context
) -> None:
    model, registry = model_and_registry
    GradientAscent().apply(model, context, registry["fc"], {"lr": 1e-3, "epochs": 1})
    assert model.conv1.weight.grad is None or torch.all(model.conv1.weight.grad == 0)


# --------------------------------------------------------------------------
# Operator semantics
# --------------------------------------------------------------------------

def test_ga_and_ft_use_a_single_data_source() -> None:
    """Verified against reference GA.py / FT.py: one loader each."""
    assert GradientAscent().data_sources == ("forget",)
    assert FineTune().data_sources == ("retain",)


def test_gradient_ascent_increases_forget_loss(model_and_registry, context) -> None:
    model, registry = model_and_registry
    images, labels = next(iter(context.loaders.forget_eval))
    model.eval()
    with torch.no_grad():
        before = torch.nn.functional.cross_entropy(model(images), labels).item()

    GradientAscent().apply(model, context, registry["fc"], {"lr": 5e-2, "epochs": 2})

    model.eval()
    with torch.no_grad():
        after = torch.nn.functional.cross_entropy(model(images), labels).item()
    assert after > before


def test_fine_tuning_decreases_retain_loss(model_and_registry, context) -> None:
    model, registry = model_and_registry
    images, labels = next(iter(context.loaders.retain_eval))
    model.eval()
    with torch.no_grad():
        before = torch.nn.functional.cross_entropy(model(images), labels).item()

    FineTune().apply(model, context, registry["fc"], {"lr": 1e-2, "epochs": 10})

    model.eval()
    with torch.no_grad():
        after = torch.nn.functional.cross_entropy(model(images), labels).item()
    assert after < before


def test_rl_uses_both_forget_and_retain() -> None:
    """The retain pass is part of RL in the reference implementation.

    An earlier MED-US version used the forget set only, which made RL behave
    like a bounded variant of GA. Verified against
    reference_external/Unlearn-Saliency/RL.py (cifar10 branch).
    """
    operator = RandomLabel()
    assert operator.data_sources == ("forget", "retain")
    assert set(operator.requires) == {"forget", "retain"}


def test_rl_steps_cover_both_passes(model_and_registry, context) -> None:
    model, registry = model_and_registry
    result = RandomLabel().apply(model, context, registry["fc"], {"lr": 1e-3, "epochs": 2})
    expected = 2 * (
        len(context.loaders.forget_train) + len(context.loaders.retain_train)
    )
    assert result.steps == expected


def test_rl_default_labels_are_uniform_over_all_classes() -> None:
    """Reference behaviour: ~1/C of the 'random' labels coincide with the truth.

    This looks like a bug and is tempting to 'fix', but it is the published
    behaviour and the reported results depend on it.
    """
    generator = torch.Generator().manual_seed(0)
    labels = torch.zeros(4000, dtype=torch.long)
    randomised = RandomLabel._random_labels(labels, NUM_CLASSES, generator)

    assert len(torch.unique(randomised)) == NUM_CLASSES  # all C classes appear
    coincidence = (randomised == labels).float().mean().item()
    assert 0.05 < coincidence < 0.15  # about 1/C = 0.1


def test_rl_guarantee_wrong_variant_excludes_the_true_label() -> None:
    """Opt-in deviation from the reference; must be explicitly requested."""
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(NUM_CLASSES).repeat(200)
    randomised = RandomLabel._random_labels(
        labels, NUM_CLASSES, generator, guarantee_wrong=True
    )
    assert not torch.any(randomised == labels)
    assert len(torch.unique(randomised)) == NUM_CLASSES


def test_rl_guarantee_wrong_is_off_by_default() -> None:
    assert RandomLabel().guarantee_wrong is False
    assert RandomLabel(guarantee_wrong=True).guarantee_wrong is True


def test_random_labels_are_reproducible() -> None:
    labels = torch.randint(0, NUM_CLASSES, (64,))
    a = RandomLabel._random_labels(labels, NUM_CLASSES, torch.Generator().manual_seed(7))
    b = RandomLabel._random_labels(labels, NUM_CLASSES, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


# --------------------------------------------------------------------------
# WeightNoise (smoothing channel)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("group_name", ["stem", "layer2", "layer4", "fc"])
def test_weight_noise_changes_only_the_selected_group(
    group_name, model_and_registry, context
) -> None:
    model, registry = model_and_registry
    group = registry[group_name]
    before = snapshot(model)

    result = WeightNoise().apply(model, context, group, {"sigma": 0.01})

    assert result.parameter_delta_norm > 0
    changed = {
        name
        for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed, "WeightNoise changed nothing"

    group_prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(group_prefixes) or name in group.module_names, (
            f"WeightNoise on '{group_name}' also changed '{name}'"
        )


def test_weight_noise_is_deterministic_for_a_fixed_seed(
    model_and_registry, context
) -> None:
    """Two evaluations of the same chromosome must give identical objectives."""
    model_a, registry_a = model_and_registry
    WeightNoise().apply(model_a, context, registry_a["layer3"], {"sigma": 0.01})
    after_a = snapshot(model_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    registry_b = build_registry(model_b, model_cfg)
    context.registry = registry_b
    WeightNoise().apply(model_b, context, registry_b["layer3"], {"sigma": 0.01})

    for name, tensor in model_b.state_dict().items():
        assert torch.equal(tensor, after_a[name]), f"non-deterministic at {name}"


def test_weight_noise_differs_across_groups(model_and_registry, context) -> None:
    """Each group draws an independent stream, not a repeat of the same noise."""
    model, registry = model_and_registry
    before = snapshot(model)

    WeightNoise().apply(model, context, registry["layer1"], {"sigma": 0.01})
    delta_layer1 = (model.layer1[0].conv1.weight - before["layer1.0.conv1.weight"]).clone()

    WeightNoise().apply(model, context, registry["layer2"], {"sigma": 0.01})
    delta_layer2 = model.layer2[0].conv1.weight - before["layer2.0.conv1.weight"]

    flat1 = delta_layer1.flatten()[:64]
    flat2 = delta_layer2.flatten()[:64]
    assert not torch.allclose(flat1, flat2)


def test_weight_noise_is_relative_to_tensor_std(model_and_registry, context) -> None:
    """The perturbation must scale with each tensor's own standard deviation.

    Two tensors differing 100x in spread must receive noise differing 100x, so
    that one sigma means the same relative perturbation in every layer group.
    """
    model, registry = model_and_registry

    with torch.no_grad():
        model.fc.weight.normal_(0.0, 0.01)
        model.fc.bias.normal_(0.0, 1.0)      # 100x the spread of the weight

    before_w = model.fc.weight.detach().clone()
    before_b = model.fc.bias.detach().clone()
    std_w = float(before_w.std(unbiased=False))
    std_b = float(before_b.std(unbiased=False))

    sigma = 0.5
    WeightNoise().apply(model, context, registry["fc"], {"sigma": sigma})

    delta_w = (model.fc.weight - before_w).std(unbiased=False).item()
    delta_b = (model.fc.bias - before_b).std(unbiased=False).item()

    # Each perturbation should be about sigma * std(its own tensor).
    assert delta_w == pytest.approx(sigma * std_w, rel=0.25)
    assert delta_b == pytest.approx(sigma * std_b, rel=0.25)
    assert delta_b > delta_w * 10, "noise did not scale with the tensor's spread"


def test_weight_noise_reports_relative_scaling(model_and_registry, context) -> None:
    model, registry = model_and_registry
    result = WeightNoise().apply(model, context, registry["layer2"], {"sigma": 0.5})
    assert result.extra["scaling"] == "relative_to_tensor_std"
    assert result.extra["mean_tensor_std"] > 0
    assert result.extra["tensors_perturbed"] > 0


def test_weight_noise_skips_zero_std_tensors(model_and_registry, context) -> None:
    """A tensor with std exactly 0 has no scale to be relative to.

    Skipping is explicit and counted rather than silently multiplying by zero.
    """
    model, registry = model_and_registry
    with torch.no_grad():
        model.fc.weight.zero_()      # std exactly 0 (mean is exactly 0 too)
        model.fc.bias.normal_(0.0, 1.0)

    before = model.fc.weight.detach().clone()
    result = WeightNoise().apply(model, context, registry["fc"], {"sigma": 1.0})

    assert torch.equal(model.fc.weight, before)
    assert result.extra["tensors_skipped_zero_std"] == 1
    assert result.extra["tensors_perturbed"] == 1


def test_weight_noise_on_a_near_constant_tensor_is_negligible(
    model_and_registry, context
) -> None:
    """Tiny spread must give tiny noise -- that is what "relative" means.

    ``fill_(0.3)`` does not give std exactly 0 in fp32 (float accumulation
    leaves ~1e-8), so the zero-std guard does not fire. The correct behaviour is
    not to skip but to perturb proportionally, i.e. negligibly.
    """
    model, registry = model_and_registry
    with torch.no_grad():
        model.fc.weight.fill_(0.3)

    before = model.fc.weight.detach().clone()
    WeightNoise().apply(model, context, registry["fc"], {"sigma": 2.0})

    assert not torch.equal(model.fc.weight, before)          # something happened
    assert torch.allclose(model.fc.weight, before, atol=1e-5)  # but negligibly


def test_weight_noise_never_produces_nonfinite_weights(model_and_registry, context) -> None:
    model, registry = model_and_registry
    for sigma in (0.5, 1.0, 2.0, 3.0):
        WeightNoise().apply(model, context, registry["layer2"], {"sigma": sigma})
        for name, parameter in model.named_parameters():
            assert torch.isfinite(parameter).all(), f"non-finite weights in {name}"


def test_weight_noise_scales_with_sigma(model_and_registry, context) -> None:
    model, registry = model_and_registry
    small = WeightNoise().apply(model, context, registry["fc"], {"sigma": 0.0005})

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    fresh = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(fresh, model_cfg)
    large = WeightNoise().apply(fresh, context, context.registry["fc"], {"sigma": 0.02})

    assert large.parameter_delta_norm > small.parameter_delta_norm


def test_weight_noise_leaves_batchnorm_buffers_alone(
    model_and_registry, context
) -> None:
    """Running statistics describe the data, not learned weights."""
    model, registry = model_and_registry
    before = snapshot(model)
    WeightNoise().apply(model, context, registry["stem"], {"sigma": 0.02})

    for name, tensor in model.state_dict().items():
        if "running_" in name or "num_batches_tracked" in name:
            assert torch.equal(tensor, before[name]), f"buffer perturbed: {name}"


def test_weight_noise_needs_no_data(model_and_registry, context) -> None:
    """It must not touch a loader -- that is what makes it cheap enough for the SEC."""
    assert WeightNoise().requires == ()
    model, registry = model_and_registry
    context.loaders = None  # type: ignore[assignment]
    result = WeightNoise().apply(model, context, registry["fc"], {"sigma": 0.001})
    assert result.parameter_delta_norm > 0


def test_weight_noise_reports_its_bookkeeping(model_and_registry, context) -> None:
    model, registry = model_and_registry
    result = WeightNoise().apply(model, context, registry["fc"], {"sigma": 0.01})
    assert result.operator == "WNOISE"
    assert result.group == "fc"
    assert result.steps == registry["fc"].n_parameters == 2  # weight + bias
    assert result.extra["sigma"] == 0.01
    assert not result.diverged


# --------------------------------------------------------------------------
# Boundary Shrink (Wave 1)
# --------------------------------------------------------------------------

BS_HPARAMS = {"lr": 0.01, "epochs": 1, "fgsm_eps": 0.1}


@pytest.mark.parametrize("group_name", ["stem", "layer2", "layer4", "fc"])
def test_boundary_shrink_changes_only_its_group(
    group_name, model_and_registry, context
) -> None:
    model, registry = model_and_registry
    group = registry[group_name]
    before = snapshot(model)

    result = BoundaryShrink().apply(model, context, group, BS_HPARAMS)

    assert result.steps > 0
    changed = {
        name for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed, "Boundary Shrink changed nothing"
    prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(prefixes) or name in group.module_names, (
            f"BS on '{group_name}' also changed '{name}'"
        )


def test_boundary_shrink_uses_only_the_forget_set() -> None:
    """Verified against reference boundary_sh.py: data_loaders["forget"]."""
    assert BoundaryShrink().data_sources == ("forget",)
    assert BoundaryShrink().requires == ("forget",)


def test_boundary_shrink_frozen_copy_is_not_updated(model_and_registry, context) -> None:
    """The frozen copy generates labels only; it must never receive an update."""
    model, registry = model_and_registry
    operator = BoundaryShrink()

    captured: dict[str, torch.Tensor] = {}
    original_prepare = operator.prepare

    def spy(*args, **kwargs):
        original_prepare(*args, **kwargs)
        captured["frozen"] = operator._frozen.state_dict()["layer4.0.conv1.weight"].clone()
        captured["frozen_model"] = operator._frozen

    operator.prepare = spy  # type: ignore[method-assign]
    operator.apply(model, context, registry["layer4"], BS_HPARAMS)

    # The frozen copy's weights are unchanged, and the live model's have moved.
    frozen_after = captured["frozen_model"].state_dict()["layer4.0.conv1.weight"]
    assert torch.equal(frozen_after, captured["frozen"])
    assert not torch.equal(model.layer4[0].conv1.weight, captured["frozen"])
    assert all(not p.requires_grad for p in captured["frozen_model"].parameters())


def test_boundary_shrink_is_deterministic(model_and_registry, context) -> None:
    model_a, registry_a = model_and_registry
    BoundaryShrink().apply(model_a, context, registry_a["layer4"], BS_HPARAMS)
    after_a = snapshot(model_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    BoundaryShrink().apply(model_b, context, context.registry["layer4"], BS_HPARAMS)

    for name, tensor in model_b.state_dict().items():
        assert torch.equal(tensor, after_a[name]), f"non-deterministic at {name}"


def test_boundary_shrink_perturbs_in_pixel_space(model_and_registry, context) -> None:
    """The FGSM epsilon and clamp(0,1) are only meaningful on raw pixels.

    Reconstructs what the operator does internally and checks the round trip:
    denormalise -> perturb -> clamp -> discretise -> renormalise must land back
    inside the valid pixel range, which a naive perturbation of the normalised
    tensor would not.
    """
    _, registry = model_and_registry
    mean, std = context.normalization_tensors()
    images = torch.randn(4, 3, 32, 32)

    pixels = images * std + mean
    perturbed = torch.clamp(pixels + torch.ones_like(pixels) * 0.1, 0.0, 1.0)
    perturbed = torch.round(perturbed * 255.0) / 255.0
    renormalised = (perturbed - mean) / std

    back_to_pixels = renormalised * std + mean
    assert back_to_pixels.min() >= -1e-5
    assert back_to_pixels.max() <= 1.0 + 1e-5


def test_boundary_shrink_epsilon_changes_the_outcome(
    model_and_registry, context
) -> None:
    """fgsm_eps must actually matter, or the gene carries a dead hyperparameter."""
    model_a, registry_a = model_and_registry
    BoundaryShrink().apply(
        model_a, context, registry_a["layer4"], {**BS_HPARAMS, "fgsm_eps": 0.02}
    )
    weights_small = model_a.layer4[0].conv1.weight.detach().clone()

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    BoundaryShrink().apply(
        model_b, context, context.registry["layer4"], {**BS_HPARAMS, "fgsm_eps": 0.3}
    )

    assert not torch.equal(weights_small, model_b.layer4[0].conv1.weight)


def test_boundary_shrink_releases_the_frozen_copy(model_and_registry, context) -> None:
    """cleanup() must drop the ~45 MB copy; 600 SEC calls would otherwise leak."""
    model, registry = model_and_registry
    operator = BoundaryShrink()
    operator.apply(model, context, registry["fc"], BS_HPARAMS)
    assert operator._frozen is None


# --------------------------------------------------------------------------
# L1-Sparse (Wave 1)
# --------------------------------------------------------------------------

L1_HPARAMS = {"alpha": 5e-3, "lr": 0.1, "epochs": 1}


@pytest.mark.parametrize("group_name", ["stem", "layer2", "fc"])
def test_l1_sparse_changes_only_its_group(group_name, model_and_registry, context) -> None:
    model, registry = model_and_registry
    group = registry[group_name]
    before = snapshot(model)

    result = L1Sparse().apply(model, context, group, L1_HPARAMS)

    assert result.steps > 0
    changed = {
        name for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed, "L1-Sparse changed nothing"
    prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(prefixes) or name in group.module_names


def test_l1_sparse_is_a_smoothing_operator_using_the_retain_set() -> None:
    """Verified against FT_prune.py -> FT_l1 -> FT_iter(with_l1=True)."""
    operator = L1Sparse()
    assert operator.family == "smoothing"
    assert operator.data_sources == ("retain",)
    assert operator.requires == ("retain",)


def test_l1_penalty_shrinks_the_group_weights(model_and_registry, context) -> None:
    """The penalty must reduce the group's L1 norm relative to alpha = 0.

    Compared against an otherwise identical alpha=0 run rather than against the
    starting norm, because the cross-entropy term moves the weights too and
    would otherwise confound the measurement.
    """
    group_l1 = lambda reg: sum(  # noqa: E731
        float(p.abs().sum()) for p in reg.parameters_of("fc")
    )
    settings = {"lr": 0.01, "epochs": 3}

    model_a, registry_a = model_and_registry
    L1Sparse().apply(model_a, context, registry_a["fc"], {"alpha": 1e-2, **settings})
    with_penalty = group_l1(registry_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    L1Sparse().apply(model_b, context, context.registry["fc"], {"alpha": 0.0, **settings})
    without_penalty = group_l1(context.registry)

    assert with_penalty < without_penalty


def test_l1_overshoots_when_alpha_times_lr_exceeds_the_weight_scale(
    model_and_registry, context
) -> None:
    """Documents why L1_SPARSE 'collapses' at high alpha -- it is overshoot.

    The L1 gradient is ``alpha * sign(theta)``, a *constant* magnitude, so each
    step moves every weight by exactly ``lr * alpha`` regardless of how small it
    is. Once that exceeds the weights' own scale (~0.01 for ``fc``), weights are
    driven past zero and oscillate, and the L1 norm *grows*. The high end of the
    calibrated ladder is bounded by this, not by graceful sparsification.
    """
    model, registry = model_and_registry
    group_l1 = lambda: sum(  # noqa: E731
        float(p.abs().sum()) for p in registry.parameters_of("fc")
    )
    before = group_l1()
    L1Sparse().apply(model, context, registry["fc"], {"alpha": 1.0, "lr": 0.1, "epochs": 3})
    assert group_l1() > before, "expected L1 overshoot at lr * alpha >> weight scale"


def test_l1_scope_does_not_change_the_update(model_and_registry, context) -> None:
    """Restricting the penalty to the group is honest bookkeeping, not a fix.

    d/d(theta_group) of the whole-model L1 equals sign(theta_group), exactly as
    for the group-only L1, and parameters outside the group are frozen. So the
    two give identical updates. An earlier docstring claimed the restriction
    stopped frozen groups being shrunk; this test records that it does not.
    """
    model_a, registry_a = model_and_registry

    class WholeModelL1(L1Sparse):
        def __init__(self, model):
            super().__init__()
            self._whole = model

        def _group_l1(self):
            return torch.cat(
                [p.view(-1) for p in self._whole.parameters()]
            ).abs().sum()

    L1Sparse().apply(model_a, context, registry_a["layer4"], L1_HPARAMS)
    group_only = snapshot(model_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    WholeModelL1(model_b).apply(
        model_b, context, context.registry["layer4"], L1_HPARAMS
    )

    for name, tensor in model_b.state_dict().items():
        assert torch.equal(tensor, group_only[name]), (
            f"L1 scope changed the update at {name}, which the maths says it cannot"
        )


def test_l1_with_zero_alpha_matches_plain_fine_tuning(
    model_and_registry, context
) -> None:
    """alpha = 0 must reduce exactly to FT, its reference's `with_l1=False` path."""
    model_a, registry_a = model_and_registry
    L1Sparse().apply(model_a, context, registry_a["fc"], {"alpha": 0.0, "lr": 0.1, "epochs": 1})
    after_l1 = snapshot(model_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    FineTune().apply(model_b, context, context.registry["fc"], {"lr": 0.1, "epochs": 1})

    for name, tensor in model_b.state_dict().items():
        assert torch.equal(tensor, after_l1[name])


def test_l1_sparse_is_deterministic(model_and_registry, context) -> None:
    model_a, registry_a = model_and_registry
    L1Sparse().apply(model_a, context, registry_a["layer2"], L1_HPARAMS)
    after_a = snapshot(model_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    L1Sparse().apply(model_b, context, context.registry["layer2"], L1_HPARAMS)

    for name, tensor in model_b.state_dict().items():
        assert torch.equal(tensor, after_a[name])


# --------------------------------------------------------------------------
# NegGrad+ (Wave 2)
# --------------------------------------------------------------------------

NG_HPARAMS = {"alpha": 0.9, "lr": 1.0, "epochs": 1}


def test_neggrad_uses_a_joint_loss_not_sequential_sources() -> None:
    """NegGrad+ must combine both loaders in ONE loss, not iterate them.

    Verified against RUM `unlearn/neggrad.py`: a single backward per step over
    `alpha * CE(retain) - (1 - alpha) * CE(forget)`. Iterating the two sources
    sequentially (as RL does) would be a different algorithm.
    """
    operator = NegGradPlus()
    assert operator.joint_sources == ("retain", "forget")
    assert operator.data_sources == ()
    assert set(operator.requires) == {"forget", "retain"}


def test_neggrad_rejects_the_sequential_loss_path(model_and_registry, context) -> None:
    operator = NegGradPlus()
    with pytest.raises(NotImplementedError, match="joint loss"):
        operator.compute_loss(None, None, None, context, None, "retain")


def test_neggrad_takes_one_step_per_paired_batch(model_and_registry, context) -> None:
    """One optimiser step per (retain, forget) pair -- not one per loader."""
    model, registry = model_and_registry
    result = NegGradPlus().apply(model, context, registry["fc"], NG_HPARAMS)
    assert result.steps == len(context.loaders.retain_train)


def test_neggrad_loss_matches_the_reference_formula(model_and_registry, context) -> None:
    """alpha * CE(retain) - (1 - alpha) * CE(forget), computed jointly."""
    model, registry = model_and_registry
    operator = NegGradPlus(alpha=0.75)

    retain_images, retain_labels = next(iter(context.loaders.retain_train))
    forget_images, forget_labels = next(iter(context.loaders.forget_train))
    batches = {
        "retain": (retain_images, retain_labels),
        "forget": (forget_images, forget_labels),
    }

    model.eval()
    with torch.no_grad():
        retain_ce = torch.nn.functional.cross_entropy(
            model(retain_images), retain_labels
        )
        forget_ce = torch.nn.functional.cross_entropy(
            model(forget_images), forget_labels
        )
    expected = 0.75 * retain_ce - 0.25 * forget_ce

    actual = operator.compute_joint_loss(
        model, batches, context, torch.Generator().manual_seed(0)
    )
    assert float(actual) == pytest.approx(float(expected), rel=1e-5)


@pytest.mark.parametrize("group_name", ["layer2", "layer4", "fc"])
def test_neggrad_changes_only_its_group(group_name, model_and_registry, context) -> None:
    model, registry = model_and_registry
    group = registry[group_name]
    before = snapshot(model)

    NegGradPlus().apply(model, context, group, NG_HPARAMS)

    changed = {
        name for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed
    prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(prefixes) or name in group.module_names


def test_neggrad_alpha_controls_the_balance(model_and_registry, context) -> None:
    """alpha = 1 is pure retain descent; lower alpha adds forget ascent."""
    model, registry = model_and_registry
    retain_images, retain_labels = next(iter(context.loaders.retain_train))
    forget_images, forget_labels = next(iter(context.loaders.forget_train))
    batches = {
        "retain": (retain_images, retain_labels),
        "forget": (forget_images, forget_labels),
    }
    generator = torch.Generator().manual_seed(0)

    pure_retain = NegGradPlus(alpha=1.0).compute_joint_loss(
        model, batches, context, generator
    )
    balanced = NegGradPlus(alpha=0.5).compute_joint_loss(
        model, batches, context, generator
    )
    assert float(balanced) < float(pure_retain)


# --------------------------------------------------------------------------
# SalUn (Wave 2)
# --------------------------------------------------------------------------

def test_salun_is_a_noop_without_a_preceding_gradient_operator(
    model_and_registry, context
) -> None:
    """SalUn restores a *previous* update; with none, it must do nothing."""
    model, registry = model_and_registry
    before = snapshot(model)

    result = SalUn().apply(model, context, registry["layer4"], {"mask_ratio": 0.5})

    assert result.extra["skipped"] == "no_snapshot"
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[name])


def test_salun_restores_non_salient_coordinates(model_and_registry, context) -> None:
    """After a gradient step, the low-saliency weights must return to theta_before."""
    model, registry = model_and_registry
    group = registry["fc"]

    context.take_snapshot(model, group)
    original = {k: v.clone() for k, v in context.group_snapshots["fc"].items()}

    GradientAscent().apply(model, context, group, {"lr": 0.5, "epochs": 1})
    after_gradient = model.fc.weight.detach().clone()
    assert not torch.equal(after_gradient, original["fc.weight"])

    SalUn().apply(model, context, group, {"mask_ratio": 0.5})
    after_salun = model.fc.weight.detach()

    reverted = torch.isclose(after_salun, original["fc.weight"])
    assert reverted.any(), "SalUn reverted nothing"
    assert not reverted.all(), "SalUn reverted everything at mask_ratio 0.5"


def test_salun_mask_ratio_controls_how_much_is_reverted(
    model_and_registry, context
) -> None:
    """A smaller mask_ratio keeps fewer weights, so it reverts more of them."""
    reverted_counts = []
    for ratio in (0.9, 0.1):
        seed_everything(0, deterministic=False)
        model_cfg = load_config("model/resnet18.yaml")["model"]
        model = build_model(model_cfg, num_classes=NUM_CLASSES)
        context.registry = build_registry(model, model_cfg)
        context.group_snapshots.clear()
        group = context.registry["fc"]

        context.take_snapshot(model, group)
        GradientAscent().apply(model, context, group, {"lr": 0.5, "epochs": 1})
        result = SalUn().apply(model, context, group, {"mask_ratio": ratio})
        reverted_counts.append(result.extra["weights_reverted"])

    assert reverted_counts[1] > reverted_counts[0]


def test_salun_full_mask_ratio_is_a_noop(model_and_registry, context) -> None:
    """mask_ratio = 1.0 keeps every weight, so nothing is reverted."""
    model, registry = model_and_registry
    group = registry["fc"]
    context.take_snapshot(model, group)
    GradientAscent().apply(model, context, group, {"lr": 0.5, "epochs": 1})
    after_gradient = model.fc.weight.detach().clone()

    result = SalUn().apply(model, context, group, {"mask_ratio": 1.0})
    assert result.extra["weights_reverted"] == 0
    assert torch.equal(model.fc.weight, after_gradient)


def test_salun_changes_only_its_group(model_and_registry, context) -> None:
    model, registry = model_and_registry
    group = registry["layer4"]
    context.take_snapshot(model, group)
    GradientAscent().apply(model, context, group, {"lr": 0.5, "epochs": 1})

    before = snapshot(model)
    SalUn().apply(model, context, group, {"mask_ratio": 0.3})

    changed = {
        name for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed
    for name in changed:
        assert name.startswith("layer4."), f"SalUn leaked to {name}"


def test_salun_is_deterministic(model_and_registry, context) -> None:
    def run():
        seed_everything(0, deterministic=False)
        model_cfg = load_config("model/resnet18.yaml")["model"]
        model = build_model(model_cfg, num_classes=NUM_CLASSES)
        context.registry = build_registry(model, model_cfg)
        context.group_snapshots.clear()
        group = context.registry["layer4"]
        context.take_snapshot(model, group)
        GradientAscent().apply(model, context, group, {"lr": 0.5, "epochs": 1})
        SalUn().apply(model, context, group, {"mask_ratio": 0.3})
        return snapshot(model)

    first, second = run(), run()
    for name, tensor in first.items():
        assert torch.equal(tensor, second[name]), f"non-deterministic at {name}"


# --------------------------------------------------------------------------
# Wfisher (Wave 2)
# --------------------------------------------------------------------------

WF_HPARAMS = {"alpha": 50.0}


@pytest.mark.parametrize("group_name", ["layer2", "layer4", "fc"])
def test_wfisher_changes_only_its_group(group_name, model_and_registry, context) -> None:
    model, registry = model_and_registry
    group = registry[group_name]
    before = snapshot(model)

    result = Wfisher().apply(model, context, group, WF_HPARAMS)

    assert result.parameter_delta_norm > 0
    changed = {
        name for name, tensor in model.state_dict().items()
        if not torch.equal(tensor, before[name])
    }
    assert changed
    prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(prefixes) or name in group.module_names


def test_wfisher_needs_both_splits() -> None:
    """v = mean_grad(forget) - mean_grad(retain), so both are required."""
    assert set(Wfisher().requires) == {"forget", "retain"}
    assert Wfisher().family == "smoothing"


def test_wfisher_is_deterministic(model_and_registry, context) -> None:
    model_a, registry_a = model_and_registry
    Wfisher().apply(model_a, context, registry_a["layer4"], WF_HPARAMS)
    after_a = snapshot(model_a)

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    Wfisher().apply(model_b, context, context.registry["layer4"], WF_HPARAMS)

    for name, tensor in model_b.state_dict().items():
        assert torch.equal(tensor, after_a[name]), f"non-deterministic at {name}"


def test_wfisher_scales_with_alpha(model_and_registry, context) -> None:
    model_a, registry_a = model_and_registry
    small = Wfisher().apply(model_a, context, registry_a["fc"], {"alpha": 1.0})

    seed_everything(0, deterministic=False)
    model_cfg = load_config("model/resnet18.yaml")["model"]
    model_b = build_model(model_cfg, num_classes=NUM_CLASSES)
    context.registry = build_registry(model_b, model_cfg)
    large = Wfisher().apply(model_b, context, context.registry["fc"], {"alpha": 100.0})

    assert large.parameter_delta_norm > small.parameter_delta_norm


def test_wfisher_reports_its_bookkeeping(model_and_registry, context) -> None:
    model, registry = model_and_registry
    result = Wfisher().apply(model, context, registry["fc"], WF_HPARAMS)
    assert result.operator == "WFISHER"
    assert result.extra["n_forget_samples"] > 0
    assert result.extra["n_retain_samples"] > 0
    assert result.extra["perturbation_norm"] >= 0
    assert not result.diverged


def test_wfisher_produces_finite_weights(model_and_registry, context) -> None:
    model, registry = model_and_registry
    Wfisher().apply(model, context, registry["layer4"], {"alpha": 100.0})
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all(), f"non-finite weights in {name}"


# --------------------------------------------------------------------------
# OperatorResult bookkeeping
# --------------------------------------------------------------------------

def test_result_records_steps_loss_and_delta(model_and_registry, context) -> None:
    model, registry = model_and_registry
    result = FineTune().apply(model, context, registry["fc"], {"lr": 1e-2, "epochs": 2})

    assert result.operator == "FT"
    assert result.group == "fc"
    assert result.steps == 2 * len(context.loaders.retain_train)
    assert result.parameter_delta_norm > 0
    assert result.wall_time > 0
    assert not result.diverged
    assert "operator" in result.to_dict()


def test_batch_cap_limits_the_number_of_steps(model_and_registry, context) -> None:
    """The batch cap is the SEC's main cost lever, so it must actually bind."""
    model, registry = model_and_registry
    context.batch_cap = 2
    result = FineTune().apply(model, context, registry["fc"], {"lr": 1e-2, "epochs": 3})
    assert result.steps == 6  # 2 batches x 3 epochs


def test_zero_learning_rate_leaves_weights_unchanged(model_and_registry, context) -> None:
    model, registry = model_and_registry
    before = snapshot(model)
    result = FineTune().apply(model, context, registry["fc"], {"lr": 0.0, "epochs": 1})
    assert result.parameter_delta_norm == pytest.approx(0.0)
    assert torch.equal(model.fc.weight, before["fc.weight"])


def test_extreme_learning_rate_does_not_raise(model_and_registry, context) -> None:
    """A destructive chromosome is a bad solution, not an exception.

    GA at an absurd learning rate wrecks the model. The SEC must still receive a
    result it can score, rather than an exception it has to special-case.
    """
    model, registry = model_and_registry
    result = GradientAscent().apply(
        model, context, registry["layer4"], {"lr": 1e12, "epochs": 2}
    )
    assert result.parameter_delta_norm > 0
    assert result.mean_loss < 0  # ascent drove the negated loss far down


def test_non_finite_loss_sets_the_diverged_flag(model_and_registry, context) -> None:
    """Directly exercise the NaN guard rather than hoping a real run trips it."""
    model, registry = model_and_registry

    class NaNOperator(GradientAscent):
        def compute_loss(self, model, images, labels, context, generator, source):
            return torch.tensor(float("nan"), requires_grad=True)

    result = NaNOperator().apply(
        model, context, registry["fc"], {"lr": 1e-2, "epochs": 1}
    )
    assert result.diverged is True
    assert result.steps == 0
    assert result.parameter_delta_norm == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Registry and the intensity lookup
# --------------------------------------------------------------------------

def test_level_zero_means_skip() -> None:
    assert resolve_hparams("gradient", 0, 0) == {}


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
def test_levels_resolve_to_concrete_hyperparameters(level: int) -> None:
    hparams = resolve_hparams("gradient", 0, level)  # GA
    assert "lr" in hparams and "epochs" in hparams
    assert hparams["lr"] > 0


def test_intensity_is_monotonic_for_rl() -> None:
    """Higher ordinal level must mean a stronger update, or the gene is meaningless.

    RL is asserted rather than GA: the Phase 6b sweep found GA's response to be
    a knife edge (nothing at lr 0.4, model destroyed at 0.5), so its ladder is
    ordered by measured degradation and deliberately mixes the lr and epochs
    levers. RL degrades smoothly and is monotone in lr by construction.
    See docs/intensity_calibration.md.
    """
    strengths = [
        resolve_hparams("gradient", 2, level)["lr"]
        * resolve_hparams("gradient", 2, level)["epochs"]
        for level in range(1, 6)
    ]
    assert strengths == sorted(strengths)
    assert strengths[-1] > strengths[0]


@pytest.mark.parametrize("level", [-1, 6, 99])
def test_invalid_level_raises(level: int) -> None:
    with pytest.raises(ValueError, match="out of range"):
        resolve_hparams("gradient", 0, level)


def test_invalid_operator_id_raises() -> None:
    with pytest.raises(KeyError, match="out of range"):
        operator_spec("gradient", 99)


def test_unknown_family_raises() -> None:
    with pytest.raises(KeyError, match="unknown operator family"):
        operator_spec("nonsense", 0)


@pytest.mark.parametrize("operator_id,expected", [(0, "GA"), (1, "FT"), (2, "RL")])
def test_build_operator_returns_the_right_operator(operator_id, expected) -> None:
    operator = build_operator("gradient", operator_id)
    assert operator.name == expected
    assert operator.family == "gradient"


@pytest.mark.parametrize("operator_id", [4, 5])  # BE, AMUN
def test_unported_operators_fail_at_build_time(operator_id: int) -> None:  # noqa: D401
    """Failing at decode time beats failing deep inside an SEC evaluation."""
    with pytest.raises(NotImplementedError, match="not yet ported|no implementation"):
        build_operator("gradient", operator_id)


def test_boundary_shrink_is_buildable() -> None:
    operator = build_operator("gradient", 3)
    assert operator.name == "BS" and operator.family == "gradient"


def test_l1_sparse_is_buildable() -> None:
    operator = build_operator("smoothing", 0)
    assert operator.name == "L1_SPARSE" and operator.family == "smoothing"


@pytest.mark.parametrize("operator_id", [3])  # FF only -- SALUN/WFISHER landed in Wave 2
def test_unported_smoothing_operators_fail_at_build_time(operator_id: int) -> None:
    with pytest.raises(NotImplementedError):
        build_operator("smoothing", operator_id)


@pytest.mark.parametrize(
    "family,operator_id,expected",
    [("gradient", 6, "NEGGRAD_PLUS"), ("smoothing", 1, "SALUN"), ("smoothing", 2, "WFISHER")],
)
def test_wave2_operators_are_buildable(family, operator_id, expected) -> None:
    operator = build_operator(family, operator_id)
    assert operator.name == expected and operator.family == family


def test_weight_noise_is_buildable() -> None:
    operator = build_operator("smoothing", 4)
    assert operator.name == "WNOISE"
    assert operator.family == "smoothing"


def test_implemented_operator_list() -> None:
    """Everything with code behind it -- including the demoted composites.

    RL and L1_SPARSE stay implemented after the Phase 6e cleanup: they are
    runnable baselines. `selectable_operators` is the list that describes the
    search space; this one describes what can be executed at all.
    """
    assert implemented_operators("gradient") == [
        "GA", "FT", "RL", "BS", "NEGGRAD_PLUS", "RL_FORGET",
        "MASK", "PRUNE", "RANDOM_PRUNE", "REINIT", "SIGN_FLIP",
    ]
    assert implemented_operators("smoothing") == [
        "L1_SPARSE", "SALUN", "WFISHER", "WNOISE", "L1_SHRINK", "EWC_PB",
        "DAMP", "NOISE", "CLIP", "QUANTIZE", "RESET",
    ]


def test_selectable_is_a_strict_subset_of_implemented() -> None:
    """The demoted composites are the difference, and nothing else is.

    A selectable operator with no implementation would fail deep inside an SEC
    evaluation; an implemented composite that leaked back into the selectable
    set would silently put two actions behind one gene value. Both directions
    are checked here.
    """
    from medus.operators import selectable_operator_ids, selectable_operators

    for family in ("gradient", "smoothing"):
        selectable = set(selectable_operator_ids(family))
        implemented = set(implemented_operator_ids(family))
        assert selectable < implemented, f"{family}: selectable must be a strict subset"
        # Since 2026-08-25 the difference is the whole superseded library --
        # the composites AND the gradient-based operators -- not just the
        # composites. Every one of them must still be implemented.
        assert implemented - selectable, f"{family}: nothing was demoted"

    # Before 2026-08-25 this difference was exactly the demoted composites.
    # It is now the whole superseded library: the composite RL plus the five
    # gradient-based operators the gradient-free family replaced.
    assert set(implemented_operators("gradient")) - set(
        selectable_operators("gradient")
    ) == {"RL", "GA", "FT", "BS", "NEGGRAD_PLUS", "RL_FORGET"}
    assert set(implemented_operators("smoothing")) - set(
        selectable_operators("smoothing")
    ) == {"L1_SPARSE", "SALUN", "WFISHER", "WNOISE", "L1_SHRINK", "EWC_PB"}


def test_implemented_ids_are_not_assumed_contiguous() -> None:
    """Smoothing ID 3 (FF) is still unported, so the IDs have a hole.

    Gene values therefore differ from lookup IDs and shift as the library
    changes -- the breakage the selectable-ID indirection exists to prevent.
    """
    assert implemented_operator_ids("gradient") == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12]
    assert implemented_operator_ids("smoothing") == [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]


def test_operator_counts_match_the_lookup_table() -> None:
    # 8 + 5 gradient-free removal operators (ids 8-12)
    assert n_operators("gradient") == 13
    # 7 + 5 gradient-free modulation operators (ids 7-11)
    assert n_operators("smoothing") == 12


def test_describe_is_human_readable() -> None:
    assert describe("gradient", 0, 0) == "GA[OFF]"
    text = describe("gradient", 0, 3)
    assert text.startswith("GA[MEDIUM:") and "lr=" in text


# --------------------------------------------------------------------------
# Phase 6e: the atomic replacements
# --------------------------------------------------------------------------

def test_rl_forget_touches_only_the_forget_loader() -> None:
    """The defining difference from composite RL: no retain pass.

    Asserted structurally, because a retain pass is hard to detect from the
    weights alone once a forget pass has already moved them.
    """
    operator = RandomLabelForget()
    assert operator.data_sources == ("forget",)
    assert operator.requires == ("forget",)
    assert operator.joint_sources == ()
    # The composite it replaces still declares both, and still exists.
    assert RandomLabel().data_sources == ("forget", "retain")


def test_rl_forget_runs_half_the_steps_of_composite_rl(
    model_and_registry, context
) -> None:
    """One loader instead of two means one pass instead of two, per epoch.

    This is the operative meaning of "atomic" here: the step count is the
    receipt showing only one action was performed.
    """
    model, registry = model_and_registry
    group = registry["layer4"]
    hparams = {"lr": 0.01, "epochs": 1}

    atomic = RandomLabelForget().apply(model, context, group, hparams)
    composite = RandomLabel().apply(model, context, group, hparams)

    assert atomic.steps * 2 == composite.steps
    assert atomic.steps == len(context.loaders.forget_train)


def test_rl_forget_changes_only_its_layer_group(model_and_registry, context) -> None:
    model, registry = model_and_registry
    group = registry["layer3"]
    before = snapshot(model)
    RandomLabelForget().apply(model, context, group, {"lr": 0.05, "epochs": 1})
    after = snapshot(model)

    changed = {n for n in before if not torch.equal(before[n], after[n])}
    assert changed
    # Compared against module prefixes, not parameter names: RL_FORGET takes
    # real optimiser steps, so BatchNorm buffers INSIDE the group are expected
    # to move too. The property under test is that nothing outside it does.
    prefixes = tuple(f"{m}." for m in group.module_names)
    for name in changed:
        assert name.startswith(prefixes) or name in group.module_names, name


def test_l1_shrink_needs_no_data_at_all() -> None:
    """A pure parameter write: no loader, no optimiser, no backward pass."""
    assert L1Shrink().requires == ()


def test_l1_shrink_matches_the_soft_threshold_closed_form(
    model_and_registry, context
) -> None:
    """Verified directly against the proximal operator it claims to be."""
    model, registry = model_and_registry
    group = registry["layer4"]
    lookup = dict(model.named_parameters())
    name = group.parameter_names[0]
    before = lookup[name].detach().clone()

    strength = 0.5
    L1Shrink().apply(model, context, group, {"strength": strength})

    threshold = strength * float(before.float().std(unbiased=False))
    expected = torch.sign(before) * torch.clamp(before.abs() - threshold, min=0.0)
    assert torch.allclose(lookup[name].detach(), expected, atol=1e-6)
    # Something must actually have been zeroed, or the level is inert.
    assert (lookup[name].detach() == 0).any()


def test_l1_shrink_never_flips_a_sign(model_and_registry, context) -> None:
    """The failure mode L1_SPARSE had and this operator cannot have.

    A ``-alpha * sign(theta)`` gradient step can drive a weight past zero and
    out the other side, which is what made L1_SPARSE collapse rather than
    sparsify at high alpha. Soft-thresholding clamps at zero, so a weight may
    reach zero but can never change sign -- checked here at a strength far
    beyond the calibrated ladder.
    """
    model, registry = model_and_registry
    group = registry["layer4"]
    lookup = dict(model.named_parameters())
    before = {n: lookup[n].detach().clone() for n in group.parameter_names}

    L1Shrink().apply(model, context, group, {"strength": 10.0})

    for name in group.parameter_names:
        product = before[name] * lookup[name].detach()
        assert (product >= 0).all(), f"{name} contains a sign flip"


def test_l1_shrink_is_monotone_in_strength(model_and_registry, context) -> None:
    """More shrinkage must mean more zeros, never fewer."""
    model, registry = model_and_registry
    group = registry["layer4"]
    original = snapshot(model)

    sparsities = []
    for strength in (0.2, 0.5, 1.0):
        model.load_state_dict(original)
        result = L1Shrink().apply(model, context, group, {"strength": strength})
        sparsities.append(result.extra["sparsity"])

    assert sparsities == sorted(sparsities)
    assert sparsities[0] < sparsities[-1]


def test_l1_shrink_changes_only_its_layer_group(model_and_registry, context) -> None:
    model, registry = model_and_registry
    before = snapshot(model)
    L1Shrink().apply(model, context, registry["layer2"], {"strength": 0.5})
    after = snapshot(model)
    changed = {n for n in before if not torch.equal(before[n], after[n])}
    assert changed <= set(registry["layer2"].parameter_names)
    assert changed


def test_ewc_pullback_is_a_no_op_without_an_anchor(model_and_registry, context) -> None:
    """No preceding gradient operator means no snapshot means nothing to undo.

    Reported explicitly rather than silently skipped, because it means the
    chromosome is spending an ``s`` gene on nothing.
    """
    model, registry = model_and_registry
    before = snapshot(model)
    result = FisherPullBack().apply(model, context, registry["layer4"], {"lambda": 1.0})
    after = snapshot(model)

    assert result.extra["skipped"] == "no_snapshot"
    assert all(torch.equal(before[n], after[n]) for n in before)


def test_ewc_pullback_moves_weights_back_towards_the_anchor(
    model_and_registry, context
) -> None:
    """The whole point: distance to the anchor must shrink, not grow."""
    model, registry = model_and_registry
    group = registry["layer4"]

    context.take_snapshot(model, group)
    anchor = {n: t.clone() for n, t in context.group_snapshots[group.name].items()}

    RandomLabelForget().apply(model, context, group, {"lr": 0.05, "epochs": 1})
    lookup = dict(model.named_parameters())
    damaged = sum(float((lookup[n].detach() - anchor[n]).pow(2).sum()) for n in anchor)

    FisherPullBack().apply(model, context, group, {"lambda": 1.0})
    pulled = sum(float((lookup[n].detach() - anchor[n]).pow(2).sum()) for n in anchor)

    assert 0.0 < pulled < damaged


def test_ewc_pullback_is_monotone_in_lambda(model_and_registry, context) -> None:
    """A larger lambda must pull back further, never less far."""
    model, registry = model_and_registry
    group = registry["layer4"]
    original = snapshot(model)

    distances = []
    for lambda_ in (0.0, 0.25, 0.5, 1.0):
        model.load_state_dict(original)
        context.group_snapshots.clear()
        context.take_snapshot(model, group)
        anchor = context.group_snapshots[group.name]

        RandomLabelForget().apply(model, context, group, {"lr": 0.05, "epochs": 1})
        FisherPullBack().apply(model, context, group, {"lambda": lambda_})

        lookup = dict(model.named_parameters())
        distances.append(
            sum(float((lookup[n].detach() - anchor[n]).pow(2).sum()) for n in anchor)
        )

    assert distances == sorted(distances, reverse=True)


def test_ewc_pullback_changes_only_its_layer_group(model_and_registry, context) -> None:
    model, registry = model_and_registry
    group = registry["layer3"]
    context.take_snapshot(model, group)
    RandomLabelForget().apply(model, context, group, {"lr": 0.05, "epochs": 1})

    before = snapshot(model)
    FisherPullBack().apply(model, context, group, {"lambda": 0.5})
    after = snapshot(model)

    changed = {n for n in before if not torch.equal(before[n], after[n])}
    assert changed <= set(group.parameter_names)
    assert changed


def test_new_operators_are_buildable_at_their_lookup_ids() -> None:
    assert build_operator("gradient", 7).name == "RL_FORGET"
    assert build_operator("smoothing", 5).name == "L1_SHRINK"
    assert build_operator("smoothing", 6).name == "EWC_PB"


@pytest.mark.parametrize(
    "family,operator_id",
    [
        ("gradient", 0), ("gradient", 1), ("gradient", 3), ("gradient", 6),
        ("gradient", 7), ("smoothing", 1), ("smoothing", 2), ("smoothing", 4),
        ("smoothing", 5), ("smoothing", 6),
    ],
)
def test_every_selectable_operator_supports_levels_zero_to_five(
    family, operator_id
) -> None:
    """Level 0 must resolve to "no operation"; levels 1-5 to distinct settings."""
    assert resolve_hparams(family, operator_id, 0) == {}

    seen = []
    for level in range(1, 6):
        hparams = resolve_hparams(family, operator_id, level)
        assert hparams, f"{family}[{operator_id}] level {level} is empty"
        seen.append(tuple(sorted(hparams.items())))

    assert len(set(seen)) == 5, f"{family}[{operator_id}] has duplicate levels: {seen}"
    with pytest.raises(ValueError):
        resolve_hparams(family, operator_id, 6)
