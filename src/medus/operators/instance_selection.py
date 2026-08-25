"""Instance-DAMP: per-sample forget directions, with retain-anchor protection.

Why the previous selector was not enough
----------------------------------------
``selection.py`` scores a connection by ``|W| * (rms_f - rms_r)``: the mean
activation over *all* of D_f against the mean over *all* of D_r. Measured
directly (``experiments/analyse_forget_specificity.py``), that contrast is
indistinguishable from noise -- 24 of 4352 channels exceed the noise floor,
where chance alone gives 1%.

But a mean over 5000 images is a weak instrument. If forget sample A leans on
channel 7 and forget sample B leans on channel 300, averaging them leaves
neither visible. **The cancellation is in the method, not necessarily in the
network.**

This module removes the averaging. For each forget sample individually:

1. find its ``k`` nearest neighbours *within the retain set*, in feature space;
2. subtract their mean feature vector from it.

What remains is what makes that specific image different from the retain data
that most resembles it -- a local contrast rather than a global one. Nothing
cancels, because each sample is compared only against its own neighbourhood.

This follows DAMP's principle (identify forget-specific directions, then edit
weights in closed form) applied per instance rather than per class, and it stays
entirely gradient-free: forward passes and nearest-neighbour search only.

Retain-anchor protection
------------------------
A channel can carry a large forget-specific signal and still be load-bearing for
the retain neighbours themselves. Editing it would forget the sample and damage
its neighbours in the same stroke -- exactly the S ~ 1 failure mode.

So each channel also gets an **anchor importance**: how strongly the nearest
retain neighbours depend on it. Any channel whose anchor importance matches or
exceeds its forget-specific score is **protected** and never edited, regardless
of how attractive its forget score looks. Selection then ranks what remains by

.. math::

    \\text{score}_c = \\frac{\\text{forget specific}_c}{\\text{anchor importance}_c + \\epsilon}

which prefers channels that matter to the forget samples *and not* to their
neighbours -- the only kind of channel that can produce S > 1.

Cost
----
Scores are a property of the ORIGINAL model, so they are computed once when the
SEC is built and reused for every chromosome. Nearest-neighbour search over a
few thousand samples is milliseconds on GPU. The per-evaluation cost of the
whole scheme is therefore zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from medus.models.layer_groups import LayerGroup, LayerGroupRegistry

#: Modules whose output channels can be scored and edited.
SCORABLE = (nn.Conv2d, nn.Linear)


@dataclass
class InstanceScores:
    """Per-output-channel scores for one layer group."""

    #: module name -> forget-specific score per output channel
    forget_specific: dict[str, torch.Tensor] = field(default_factory=dict)
    #: module name -> how much the nearest retain anchors depend on that channel
    anchor_importance: dict[str, torch.Tensor] = field(default_factory=dict)
    #: module name -> True where the channel must never be edited
    protected: dict[str, torch.Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def ratio(self, module: str, epsilon: float = 1e-8) -> torch.Tensor:
        """Forget-specific signal per unit of anchor dependence."""
        return self.forget_specific[module] / (self.anchor_importance[module] + epsilon)

    def summary(self) -> dict[str, Any]:
        total = sum(int(t.numel()) for t in self.forget_specific.values())
        blocked = sum(int(t.sum()) for t in self.protected.values())
        return {
            "channels": total,
            "protected": blocked,
            "protected_pct": round(100.0 * blocked / total, 2) if total else 0.0,
            **self.meta,
        }


def _scorable_modules(model: nn.Module, group: LayerGroup) -> list[tuple[str, nn.Module]]:
    wanted = set(group.module_names)
    found = []
    for name, module in model.named_modules():
        if isinstance(module, SCORABLE) and any(
            name == w or name.startswith(f"{w}.") for w in wanted
        ):
            found.append((name, module))
    return found


@torch.no_grad()
def _collect_outputs(
    model: nn.Module,
    modules: list[tuple[str, nn.Module]],
    batches,
    device: str,
    limit: int,
) -> dict[str, torch.Tensor]:
    """Per-sample, per-output-channel activations.

    Conv2d outputs are average-pooled over space, so a sample is described by one
    number per filter. That is the granularity the operators edit at: a filter is
    a row of the weight tensor.

    Returns ``{module_name: (n_samples, n_channels)}`` on CPU -- these matrices
    are held for the nearest-neighbour search and would otherwise crowd a 4 GB
    card.
    """
    captured: dict[str, list[torch.Tensor]] = {name: [] for name, _ in modules}
    handles = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            x = output.detach()
            if x.dim() == 4:                       # (N, C, H, W) -> (N, C)
                x = x.mean(dim=(2, 3))
            captured[name].append(x.float().cpu())
        return hook

    for name, module in modules:
        handles.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    seen = 0
    try:
        for images, _labels in batches:
            if seen >= limit:
                break
            model(images.to(device, non_blocking=True))
            seen += images.shape[0]
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return {
        name: torch.cat(chunks)[:limit]
        for name, chunks in captured.items() if chunks
    }


def _nearest_neighbours(
    forget: torch.Tensor, retain: torch.Tensor, k: int, chunk: int = 256
) -> torch.Tensor:
    """Indices of the ``k`` nearest retain samples for each forget sample.

    Cosine distance on L2-normalised features: magnitude here is largely image
    contrast, and two pictures of the same thing at different brightness should
    count as neighbours. Chunked over the forget set so the pairwise matrix never
    exists in full.
    """
    f = torch.nn.functional.normalize(forget, dim=1)
    r = torch.nn.functional.normalize(retain, dim=1)
    out = []
    for start in range(0, f.shape[0], chunk):
        similarity = f[start:start + chunk] @ r.T
        out.append(similarity.topk(k, dim=1, largest=True).indices)
    return torch.cat(out)


@torch.no_grad()
def compute_instance_scores(
    model: nn.Module,
    registry: LayerGroupRegistry,
    forget_loader,
    retain_loader,
    device: str = "cpu",
    k: int = 10,
    n_forget: int = 512,
    n_retain: int = 2048,
) -> dict[str, InstanceScores]:
    """Score every output channel of every layer group, per instance.

    Parameters
    ----------
    k:
        Neighbours per forget sample. Small k makes the contrast sharp but
        noisy; large k drifts back towards the global mean this method exists to
        avoid. 10 is a middle setting.
    n_forget, n_retain:
        Samples drawn for scoring. The retain pool is the search space for
        neighbours, so it should be comfortably larger than the forget set.

    Returns
    -------
    ``{layer_group_name: InstanceScores}``.
    """
    scores: dict[str, InstanceScores] = {}

    for group in registry.groups:
        modules = _scorable_modules(model, group)
        if not modules:
            continue

        forget_features = _collect_outputs(
            model, modules, forget_loader, device, n_forget
        )
        retain_features = _collect_outputs(
            model, modules, retain_loader, device, n_retain
        )
        if not forget_features or not retain_features:
            continue

        # Neighbours are found once per group, in the feature space of its LAST
        # module -- the group's output representation, which is what "similar
        # image" means at this depth.
        anchor_name = modules[-1][0]
        if anchor_name not in forget_features or anchor_name not in retain_features:
            continue
        neighbours = _nearest_neighbours(
            forget_features[anchor_name], retain_features[anchor_name], k
        )

        # Neighbours of the RETAIN samples among themselves, for the null. The
        # first column of the top-(k+1) is the sample itself under cosine
        # similarity, so it is dropped -- leaving it in would compare a sample
        # partly against itself and shrink the null artificially.
        retain_neighbours = _nearest_neighbours(
            retain_features[anchor_name], retain_features[anchor_name], k + 1
        )[:, 1:]

        result = InstanceScores(meta={
            "k": k,
            "n_forget": int(forget_features[anchor_name].shape[0]),
            "n_retain": int(retain_features[anchor_name].shape[0]),
            "anchor_module": anchor_name,
        })

        for name, _module in modules:
            if name not in forget_features or name not in retain_features:
                continue
            f = forget_features[name]                     # (n_f, C)
            r = retain_features[name]                     # (n_r, C)

            # Per-sample forget direction: the sample minus the mean of its own
            # neighbours. No global averaging, so nothing cancels between
            # samples that rely on different channels.
            anchor_mean = r[neighbours].mean(dim=1)              # (n_f, C)
            retain_anchor_mean = r[retain_neighbours].mean(dim=1)  # (n_r, C)
            direction = f - anchor_mean                   # (n_f, C)

            # Channel score: root-mean-square deviation across forget samples.
            # RMS rather than the mean of signed values, which would cancel
            # exactly the way the global contrast did.
            forget_specific = direction.pow(2).mean(dim=0).sqrt()

            # The null: the SAME statistic computed for retain samples against
            # their own retain neighbours. A retain image is compared to the
            # retain images most like it, exactly as a forget image is.
            #
            # Getting this comparison like-for-like took two attempts. Measuring
            # anchor importance as a raw activation protected 100% of channels,
            # because a deviation is always smaller than the value it deviates
            # from. Measuring it as a spread around the GLOBAL anchor mean
            # protected 100% too, because a global spread dwarfs a local one.
            # Only a local-versus-local comparison is honest, and it is what
            # makes the ratio a real signal-to-noise figure: how far forget
            # samples sit from their neighbours, against how far retain samples
            # sit from theirs.
            retain_direction = r - retain_anchor_mean
            anchor_importance = retain_direction.pow(2).mean(dim=0).sqrt()

            result.forget_specific[name] = forget_specific
            result.anchor_importance[name] = anchor_importance
            # Protection: if the forget samples deviate no further than the
            # retain anchors naturally vary, there is no forget-specific signal
            # in this channel -- only noise -- and editing it can only cost
            # retain accuracy. Blocked outright rather than ranked low.
            result.protected[name] = anchor_importance >= forget_specific

        scores[group.name] = result

    return scores


@torch.no_grad()
def anchor_drift(
    model: nn.Module,
    registry: LayerGroupRegistry,
    group: LayerGroup,
    before: dict[str, torch.Tensor],
    forget_loader,
    retain_loader,
    device: str,
    n_forget: int = 128,
    n_retain: int = 512,
) -> dict[str, float]:
    """How far did the edit move the forget samples, and the retain anchors?

    The number that matters is the RATIO. An edit that moves forget features
    twice as far as anchor features is doing what unlearning needs; one that
    moves both equally is the S ~ 1 failure, visible directly in feature space
    rather than inferred from losses afterwards.

    ``before`` is the output of :func:`_collect_outputs` taken prior to the edit.
    """
    modules = _scorable_modules(model, group)
    if not modules:
        return {}

    after_forget = _collect_outputs(model, modules, forget_loader, device, n_forget)
    after_retain = _collect_outputs(model, modules, retain_loader, device, n_retain)

    def moved(after: dict[str, torch.Tensor], tag: str) -> float:
        total, count = 0.0, 0
        for name in after:
            key = f"{tag}:{name}"
            if key not in before:
                continue
            a, b = after[name], before[key]
            n = min(a.shape[0], b.shape[0])
            total += float((a[:n] - b[:n]).norm(dim=1).mean())
            count += 1
        return total / count if count else 0.0

    forget_moved = moved(after_forget, "forget")
    anchor_moved = moved(after_retain, "retain")
    return {
        "forget_drift": round(forget_moved, 6),
        "anchor_drift": round(anchor_moved, 6),
        "drift_ratio": round(forget_moved / anchor_moved, 4) if anchor_moved else float("inf"),
    }
