"""Smoothing / regularisation unlearning operators (the ``s`` gene).

The smoothing channel is the second half of the dual-channel chromosome
``x = (b, g, s, d_g, d_s)``. Where a gradient operator performs optimisation
steps, a smoothing operator perturbs or regularises the weights directly.

=====  =====================================  ===========================
ID     Operator                               Provenance
=====  =====================================  ===========================
``0``  L1_SPARSE -- retain CE + L1 penalty    reimplemented-verified
``1``  SALUN -- saliency-masked restore       adapted-atomic
``2``  WFISHER -- WoodFisher influence write  reimplemented-verified
``4``  WNOISE -- relative parameter noise     original (MED-US baseline)
``5``  L1_SHRINK -- soft-threshold write      adapted-atomic
``6``  EWC_PB -- Fisher-weighted pull-back    adapted-atomic
=====  =====================================  ===========================

The atomicity rule (Phase 6e)
-----------------------------
``L1_SPARSE`` (id 0) is **implemented but not selectable**. It is composite: it
descends ``CE(f(x_r), y_r) + alpha * ||theta||_1``, so a **gradient-descent step
on the retain set** sits inside the smoothing channel where the chromosome can
neither dose nor remove it. It is kept runnable so the published l1-sparse
baseline can still be reported; its atomic replacement is ``L1_SHRINK`` (id 5),
and the retain half is ``FT``'s job. See ``docs/operator_method_audit.md``.

``FF`` (id 3, Fisher Forgetting) is declared with its source but not implemented,
and is a full method that would stay non-selectable even once ported.

``WNOISE`` and ``L1_SHRINK`` have **no external reference implementation** -- they
are MED-US originals/closed forms, and their docstrings claim nothing more.

Two of these operators (``SALUN``, ``EWC_PB``) are **damage limiters**: they
revert part of a preceding gradient update, so rising intensity means *less*
forgetting, not more. Both are no-ops without a preceding gradient action on the
same group, which they report explicitly rather than skipping silently.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from medus.models.layer_groups import LayerGroup
from medus.operators.base import (
    GradientOperatorBase,
    OperatorContext,
    OperatorResult,
    UnlearningOperator,
    delta_norm,
    parameter_snapshot,
    restrict_to_group,
)
from medus.utils.seeding import derive_seed


class WeightNoise(UnlearningOperator):
    """Add **relative** isotropic Gaussian noise to one layer group's parameters.

    .. math::

        \\theta \\leftarrow \\theta + \\epsilon \\cdot \\sigma \\cdot
        \\operatorname{std}(\\theta),
        \\quad \\epsilon \\sim \\mathcal{N}(0, 1)

    where :math:`\\operatorname{std}(\\theta)` is computed **per parameter
    tensor**. ``sigma`` is therefore a dimensionless multiple of each tensor's
    own spread: ``sigma = 0.5`` means "perturb every weight by half a standard
    deviation of its own tensor", in any layer group.

    Why relative and not absolute
    -----------------------------
    Phase 6b calibrated an absolute version and found it unusable as a gene.
    On ``layer4``, ``sigma = 0.0175`` nearly destroyed the model
    (``test_acc`` 0.50); on ``fc``, ``sigma = 0.5`` -- nearly 30x larger -- still
    left ``test_acc`` at 0.88. Weight scales differ by more than an order of
    magnitude across groups, so any single absolute ladder is either destructive
    on the deep convolutional groups or inert on the classifier, and the ``s``
    gene means something different in every position. Normalising by each
    tensor's own standard deviation makes one ``sigma`` comparable across the
    whole network, which is what a layer-wise search requires.

    This is the cheapest smoothing operator available: no data, no gradients, no
    extra training, just one pass over the group's parameter tensors.
    Mechanistically it blurs the sharp minima that memorised samples sit in,
    which is what links it to forgetting -- larger ``sigma`` forgets more and
    costs more utility, the trade-off the search explores.

    Notes
    -----
    * Only **parameters** are perturbed. BatchNorm ``running_mean`` /
      ``running_var`` are buffers describing the data distribution, not learned
      weights; perturbing them would inject damage the chromosome does not
      express.
    * ``std`` is computed with ``unbiased=False`` so a single-element tensor
      yields ``0`` rather than ``nan``. Tensors whose std is zero or non-finite
      are skipped -- scaling by zero would be a silent no-op and scaling by
      ``nan`` would poison the model -- and the count is reported in the result.
    * Deterministic given ``context.seed``: noise is drawn from a generator
      seeded by ``(seed, "WNOISE", group_name)``, so the same chromosome
      evaluated twice gives identical objectives while different groups receive
      independent noise.
    """

    name = "WNOISE"
    family = "smoothing"
    requires: tuple[str, ...] = ()

    def apply(
        self,
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        hparams: dict[str, Any],
    ) -> OperatorResult:
        started = time.perf_counter()
        sigma = float(hparams["sigma"])

        result = OperatorResult(
            operator=self.name, group=group.name, hparams=dict(hparams)
        )

        with restrict_to_group(model, context.registry, group) as group_parameters:
            if not group_parameters:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "group has no parameters"
                return result

            before = parameter_snapshot(group_parameters)

            # Generated on CPU and moved to the parameter's device: CUDA
            # generators do not reproduce CPU draws, so seeding on CPU keeps
            # results identical whether the SEC runs on GPU or CPU.
            generator = torch.Generator(device="cpu")
            generator.manual_seed(derive_seed(context.seed, self.name, group.name))

            perturbed = 0
            skipped = 0
            scales: list[float] = []

            with torch.no_grad():
                for parameter in group_parameters:
                    # unbiased=False so a 1-element tensor gives 0, not nan.
                    std = float(parameter.detach().float().std(unbiased=False))
                    if not math.isfinite(std) or std <= 0.0:
                        # A constant tensor has no scale to be relative to;
                        # perturbing it would be an arbitrary absolute nudge.
                        skipped += 1
                        continue

                    noise = torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=parameter.dtype,
                        device="cpu",
                    )
                    parameter.add_(noise.to(parameter.device) * (sigma * std))
                    perturbed += 1
                    scales.append(std)

            result.steps = perturbed
            result.parameter_delta_norm = delta_norm(before, group_parameters)
            result.extra["sigma"] = sigma
            result.extra["scaling"] = "relative_to_tensor_std"
            result.extra["tensors_perturbed"] = perturbed
            result.extra["tensors_skipped_zero_std"] = skipped
            result.extra["mean_tensor_std"] = (
                round(sum(scales) / len(scales), 6) if scales else 0.0
            )

        result.wall_time = time.perf_counter() - started
        return result


class L1Sparse(GradientOperatorBase):
    """L1-sparse -- fine-tune on ``D_r`` with an L1 penalty on the group's weights.

    .. warning::
       **Composite: not selectable by a chromosome** (``selectable: false``,
       smoothing lookup id 0). It bundles a **gradient-descent step on the retain
       set** inside the smoothing channel, where the chromosome can neither dose
       nor remove it -- an ``s`` gene silently buying a ``g`` gene's action. Kept
       implemented and runnable so the published l1-sparse baseline can still be
       reported; the atomic replacement is :class:`L1Shrink`, and the retain half
       is :class:`~medus.operators.gradient.FineTune`'s job. See
       ``docs/operator_method_audit.md``.

    .. math::

        \\mathcal{L} = \\mathrm{CE}(f(x), y)
        + \\alpha \\lVert \\theta_{\\text{group}} \\rVert_1

    Sparsifying pressure shrinks small weights toward zero. Memorised samples
    tend to be supported by exactly those small, sample-specific weights, so
    pruning them away removes the memorisation while the large weights carrying
    general features survive -- which is why sparsity and unlearning interact
    (Liu et al., 2024).

    Reference: verified against
    ``Unlearn-Saliency/Classification/unlearn/FT_prune.py``, which is simply
    ``FT_l1`` plus a sparsity report, and ``FT.py::FT_iter(with_l1=True)``:

    .. code-block:: python

        loss = criterion(output_clean, target)
        if with_l1:
            loss = loss + current_alpha * l1_regularization(model)

    Deviations
    ----------
    1. **The penalty is restricted to the active layer group** -- the MED-US
       layer-wise adaptation. The reference's ``l1_regularization(model)`` sums
       over every parameter in the network.

       Note precisely what this does and does not change. It does **not** change
       the update, and it was verified empirically that it does not: since

       .. math::

           \\frac{\\partial}{\\partial \\theta_g}
           \\sum_{\\text{all}} \\lvert \\theta \\rvert
           = \\operatorname{sign}(\\theta_g)
           = \\frac{\\partial}{\\partial \\theta_g}
             \\sum_{g} \\lvert \\theta \\rvert,

       the gradient w.r.t. the group's parameters is identical either way, and
       parameters outside the group are frozen so they receive no update in
       either case. Running both variants gives bit-identical weights
       (``test_l1_scope_does_not_change_the_update``).

       What it does change is that the **reported loss is meaningful** -- a
       whole-model penalty would add a large constant dominated by frozen
       groups, making ``mean_loss`` useless for comparing intensity levels --
       and that the norm is computed over ~8.4M rather than ~11.2M parameters.
       Recording the distinction honestly matters more than the (nil) numerical
       effect: an earlier draft of this docstring claimed the restriction
       prevented frozen groups from being shrunk, which is simply not true.
    2. **No alpha schedule.** The reference can ramp ``current_alpha`` across
       ``unlearn_epochs``; MED-US uses a constant alpha per intensity level,
       since an operator runs for only 1-5 epochs.
    3. Filed under **smoothing** in MED-US because it is a regularisation
       pressure rather than a forgetting objective, even though it is
       implemented with gradient steps. The ``family`` attribute reflects which
       gene channel selects it, not the mechanism.
    """

    name = "L1_SPARSE"
    family = "smoothing"
    requires = ("retain",)
    data_sources = ("retain",)

    def __init__(self) -> None:
        self._alpha = 0.0

    def apply(self, model, context, group, hparams):  # type: ignore[override]
        self._alpha = float(hparams.get("alpha", 0.0))
        return super().apply(model, context, group, hparams)

    def compute_loss(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        context: OperatorContext,
        generator: torch.Generator,
        source: str,
    ) -> torch.Tensor:
        loss = F.cross_entropy(model(images), labels)
        if self._alpha > 0.0:
            loss = loss + self._alpha * self._group_l1()
        return loss

    def _group_l1(self) -> torch.Tensor:
        """L1 norm over the active layer group's parameters only."""
        return torch.cat(
            [parameter.view(-1) for parameter in self._group_parameters]
        ).abs().sum()


class L1Shrink(UnlearningOperator):
    """S1 -- **atomic** L1 shrinkage. One direct parameter write, no data.

    Soft-thresholding, the proximal operator of the L1 penalty:

    .. math::

        \\theta \\leftarrow \\operatorname{sign}(\\theta) \\cdot
        \\max\\!\\left(\\lvert \\theta \\rvert - \\lambda, \\, 0\\right),
        \\qquad \\lambda = \\text{strength} \\cdot \\operatorname{std}(\\theta)

    Why this replaces :class:`L1Sparse` as the selectable operator
    --------------------------------------------------------------
    ``L1_SPARSE`` computes ``CE(f(x_r), y_r) + alpha * ||theta_group||_1`` and
    descends it -- a **retain-set gradient update with a sparsity penalty
    attached**. That is two atomic actions welded together, and it puts a
    gradient-descent-on-``D_r`` step inside the smoothing channel, where the
    chromosome has no way to express it or dose it separately. Under the atomic
    rule the L1 part is the operator and the retain update is ``FT``'s job.

    Stripping the cross-entropy term leaves a closed form: no loader, no
    optimiser, no backward pass. It is the cheapest operator in the library
    alongside ``WNOISE``.

    Two properties this buys, beyond atomicity:

    * **It cannot overshoot.** Phase 6d recorded ``L1_SPARSE`` "collapsing" at
      high ``alpha`` because ``lr * alpha`` exceeded the weight scale and the
      ``-alpha * sign(theta)`` step drove weights *past* zero and out the other
      side, flipping their sign every step. Soft-thresholding clamps at zero by
      construction, so the response is monotone in ``strength`` and the failure
      mode is gone.
    * **It is comparable across layer groups.** ``lambda`` is expressed as a
      multiple of each parameter tensor's own standard deviation, for exactly the
      reason ``WNOISE`` was made relative in Phase 6c: absolute thresholds are
      destructive on one group and inert on another, so the ``s`` gene would mean
      something different in every position.

    Mechanistically this is the sparsity-unlearning argument of Liu et al.
    (2024): memorised samples are supported by small, sample-specific weights, so
    zeroing the smallest weights removes memorisation before it removes general
    features. ``strength`` is the fraction of a standard deviation below which
    weights are zeroed outright.

    Notes
    -----
    * Parameters only -- BatchNorm buffers are distribution statistics, not
      learned weights (same rule as ``WNOISE``).
    * Constant tensors (``std <= 0`` or non-finite) are skipped and counted,
      since there is no scale to be relative to.
    * Fully deterministic: no RNG is involved at all.
    """

    name = "L1_SHRINK"
    family = "smoothing"
    requires: tuple[str, ...] = ()

    def apply(
        self,
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        hparams: dict[str, Any],
    ) -> OperatorResult:
        started = time.perf_counter()
        strength = float(hparams["strength"])

        result = OperatorResult(
            operator=self.name, group=group.name, hparams=dict(hparams)
        )

        with restrict_to_group(model, context.registry, group) as group_parameters:
            if not group_parameters:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "group has no parameters"
                return result

            before = parameter_snapshot(group_parameters)

            shrunk = 0
            skipped = 0
            zeroed = 0
            total = 0

            with torch.no_grad():
                for parameter in group_parameters:
                    std = float(parameter.detach().float().std(unbiased=False))
                    if not math.isfinite(std) or std <= 0.0:
                        skipped += 1
                        continue

                    threshold = strength * std
                    magnitude = parameter.abs() - threshold
                    # clamp at 0: the defining difference from an -alpha*sign(x)
                    # gradient step, which can drive a weight past zero.
                    parameter.copy_(
                        torch.sign(parameter) * torch.clamp(magnitude, min=0.0)
                    )
                    shrunk += 1
                    zeroed += int((parameter == 0).sum().item())
                    total += parameter.numel()

            result.steps = shrunk
            result.parameter_delta_norm = delta_norm(before, group_parameters)
            result.extra["strength"] = strength
            result.extra["scaling"] = "relative_to_tensor_std"
            result.extra["tensors_shrunk"] = shrunk
            result.extra["tensors_skipped_zero_std"] = skipped
            result.extra["weights_zeroed"] = zeroed
            result.extra["sparsity"] = round(zeroed / total, 6) if total else 0.0

        result.wall_time = time.perf_counter() - started
        return result


class SalUn(UnlearningOperator):
    """SalUn -- keep only the *salient* part of the preceding gradient update.

    Weight saliency for a forget sample is ``|d(-CE(f(x_f), y_f)) / d(theta)|``:
    the weights the forget set actually depends on. SalUn keeps the top
    ``mask_ratio`` fraction of the group's weights by saliency and **reverts the
    rest to their pre-operator values**, so a gradient operator's damage is
    confined to the weights that carry the forgotten samples.

    .. math::

        \\theta \\leftarrow \\theta \\odot m
                        + \\theta_{\\text{before}} \\odot (1 - m)

    Reference: Fan et al. (2023). Mask construction verified against
    ``Ali-E/AMUN/generate_mask.py::save_gradient_ratio``, which accumulates
    ``-CE`` gradients over the forget loader, takes ``abs``, ranks all
    parameters together, and sets the top fraction to 1. The restore step is
    verified against ``_restore_masked_params`` in Unlearn-Saliency's
    ``GA.py`` / ``FT.py`` / ``RL.py`` / ``boundary_sh.py``:

    .. code-block:: python

        param.data.mul_(mask).add_(theta0 * (1 - mask))

    .. warning::
       **SalUn is adapted as a MED-US post-gradient smoothing operator; this is
       a structural adaptation, not a direct port.**

       In the reference, SalUn is not a standalone transform at all -- it is a
       ``mask`` argument threaded *into* every gradient operator, applied to the
       gradients each step (``_apply_mask_to_grads``) and re-restoring masked
       coordinates after each step. MED-US instead applies it **once, after**
       the gradient operator for the same layer group has finished, using a
       snapshot the SEC takes before that operator runs.

       The end state is the same in the single-step case and closely related in
       general -- masked coordinates end at ``theta_before`` either way -- but
       the intermediate trajectory differs: the reference prevents masked
       coordinates from ever moving, whereas MED-US lets them move and then puts
       them back. With momentum disabled (as it is here) and a per-step restore
       in the reference, the two coincide; they would diverge if a future
       operator used a stateful optimiser.

    Behaviour without a preceding gradient operator
    -----------------------------------------------
    If the chromosome puts SalUn on a group with no gradient action, there is
    nothing to mask: the snapshot equals the current weights and the operator is
    a no-op. That is reported in the result (``no_snapshot`` / ``no_change``)
    rather than silently doing nothing, because it means the ``s`` gene is
    wasting evaluation budget in that position.

    ``mask_ratio`` follows the reference's convention: it is the fraction of
    weights **kept** (allowed to have changed). ``0.9`` is the weakest
    restriction, ``0.1`` the strongest.
    """

    name = "SALUN"
    family = "smoothing"
    requires: tuple[str, ...] = ("forget",)

    def apply(
        self,
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        hparams: dict[str, Any],
    ) -> OperatorResult:
        started = time.perf_counter()
        mask_ratio = float(hparams["mask_ratio"])

        result = OperatorResult(
            operator=self.name, group=group.name, hparams=dict(hparams)
        )

        snapshot = context.group_snapshots.get(group.name)
        if snapshot is None:
            result.wall_time = time.perf_counter() - started
            result.extra["skipped"] = "no_snapshot"
            result.extra["note"] = (
                "no gradient operator ran on this group, so there is no update "
                "to mask -- SalUn is a no-op here"
            )
            return result

        with restrict_to_group(model, context.registry, group) as group_parameters:
            if not group_parameters:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "group has no parameters"
                return result

            before = parameter_snapshot(group_parameters)
            saliency = self._saliency(model, context, group)
            kept = self._restore_non_salient(
                model, context, group, snapshot, saliency, mask_ratio
            )

            result.steps = len(group_parameters)
            result.parameter_delta_norm = delta_norm(before, group_parameters)
            result.extra["mask_ratio"] = mask_ratio
            result.extra["weights_kept"] = kept["kept"]
            result.extra["weights_reverted"] = kept["reverted"]
            if result.parameter_delta_norm == 0.0:
                result.extra["note"] = "no_change (the gradient operator moved nothing)"

        result.wall_time = time.perf_counter() - started
        return result

    def _saliency(
        self, model: nn.Module, context: OperatorContext, group: LayerGroup
    ) -> dict[str, torch.Tensor]:
        """Accumulate ``|d(-CE)/d(theta)|`` over the forget loader, per parameter.

        Matches ``generate_mask.py``: the gradients of the *negated* loss are
        summed across batches first and the absolute value taken afterwards, not
        the other way round. (For the ranking it makes no difference whether the
        loss is negated -- ``abs`` removes the sign -- but the accumulate-then-abs
        order does matter, since per-batch gradients can cancel.)
        """
        model.eval()
        lookup = dict(model.named_parameters())
        target = [lookup[name] for name in group.parameter_names]

        previous = [parameter.requires_grad for parameter in target]
        for parameter in target:
            parameter.requires_grad_(True)

        totals = [torch.zeros_like(parameter) for parameter in target]
        loader = context.loaders.forget_train

        for batch_index, (images, labels) in enumerate(loader):
            if context.batch_cap is not None and batch_index >= context.batch_cap:
                break
            images = images.to(context.device, non_blocking=True)
            labels = labels.to(context.device, non_blocking=True)

            model.zero_grad(set_to_none=True)
            loss = -F.cross_entropy(model(images), labels)
            gradients = torch.autograd.grad(loss, target, allow_unused=True)
            with torch.no_grad():
                for total, gradient in zip(totals, gradients):
                    if gradient is not None:
                        total += gradient

        model.zero_grad(set_to_none=True)
        for parameter, flag in zip(target, previous):
            parameter.requires_grad_(flag)

        return {
            name: total.abs()
            for name, total in zip(group.parameter_names, totals)
        }

    @staticmethod
    def _restore_non_salient(
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        snapshot: dict[str, torch.Tensor],
        saliency: dict[str, torch.Tensor],
        mask_ratio: float,
    ) -> dict[str, int]:
        """Revert the least-salient ``1 - mask_ratio`` of the group to ``theta_before``.

        The threshold is computed over the group's parameters **pooled
        together**, as the reference ranks the whole network at once, rather
        than per tensor -- otherwise every tensor would keep the same fraction
        regardless of how salient it is relative to the others.
        """
        pooled = torch.cat([value.flatten() for value in saliency.values()])
        total = pooled.numel()
        keep_count = int(total * mask_ratio)

        if keep_count <= 0:
            threshold = float("inf")          # keep nothing: revert everything
        elif keep_count >= total:
            return {"kept": total, "reverted": 0}   # keep everything: no-op
        else:
            threshold = float(
                torch.topk(pooled, keep_count, largest=True).values.min()
            )

        lookup = dict(model.named_parameters())
        kept = 0
        with torch.no_grad():
            for name in group.parameter_names:
                mask = (saliency[name] >= threshold).to(lookup[name].dtype)
                kept += int(mask.sum().item())
                original = snapshot[name].to(lookup[name].device)
                lookup[name].mul_(mask).add_(original * (1.0 - mask))

        return {"kept": kept, "reverted": total - kept}


class Wfisher(UnlearningOperator):
    """Wfisher / IU -- one WoodFisher-corrected influence update.

    Estimates the parameter change that would result from having trained
    without ``D_f``, and applies it directly -- no fine-tuning loop:

    .. math::

        v = \\bar{g}_{f} - \\bar{g}_{r}, \\qquad
        \\theta \\leftarrow \\theta + \\alpha \\cdot \\mathrm{WF}(v)

    where ``WF`` applies a WoodFisher inverse-Hessian correction built from
    retain-set gradients.

    Reference: Liu et al. (2024). Verified against
    ``Unlearn-Saliency/Classification/unlearn/Wfisher.py``, which computes
    sample-count-weighted mean gradients over each split, forms
    ``v = forget_grad - retain_grad``, passes it through ``woodfisher(...)``, and
    finishes with ``apply_perturb(model, args.alpha * perturb)``.

    Deviations, all forced by cost
    ------------------------------
    1. **Scope.** Gradients and the perturbation cover the active layer group
       only, so the flat vectors are ~8.4M elements for ``layer4`` (~34 MB each,
       two of them) rather than 11.2M for the whole model.
    2. **The WoodFisher recursion is batched, not per-sample.** The reference
       rebuilds ``retain_loader`` with ``batch_size=1`` and runs up to
       ``N = 1000`` single-sample backward passes. That is ~1000 backwards per
       SEC call, which at ~600 calls is not affordable here. MED-US runs the
       same recursion over the existing batched retain loader, bounded by
       ``batch_cap``. The correction is therefore coarser -- it is a rank-``k``
       update with a much smaller ``k`` -- and this is a genuine approximation,
       not a reformulation.
    3. **``N`` in the recursion damping term** is set to the number of retain
       samples actually seen rather than the reference's hard-coded 1000, so the
       damping stays consistent with the number of updates applied.

    This is a direct-write operator like WNOISE: it takes no optimiser steps, so
    ``steps`` counts parameter tensors written rather than gradient steps.
    """

    name = "WFISHER"
    family = "smoothing"
    requires: tuple[str, ...] = ("forget", "retain")

    def apply(
        self,
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        hparams: dict[str, Any],
    ) -> OperatorResult:
        started = time.perf_counter()
        alpha = float(hparams["alpha"])

        result = OperatorResult(
            operator=self.name, group=group.name, hparams=dict(hparams)
        )

        with restrict_to_group(model, context.registry, group) as group_parameters:
            if not group_parameters:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "group has no parameters"
                return result

            before = parameter_snapshot(group_parameters)
            model.eval()

            forget_grad, n_forget = self._mean_gradient(
                model, context, group_parameters, context.loaders.forget_train
            )
            retain_grad, n_retain = self._mean_gradient(
                model, context, group_parameters, context.loaders.retain_train
            )

            if n_forget == 0 or n_retain == 0:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "empty forget or retain loader"
                return result

            # Reference weighting: forget_grad /= (n_f + n_r);
            # retain_grad *= n_f / ((n_f + n_r) * n_r)
            total = n_forget + n_retain
            forget_grad = forget_grad / total
            retain_grad = retain_grad * (n_forget / (total * n_retain))

            perturbation = self._woodfisher(
                model, context, group_parameters, forget_grad - retain_grad
            )

            if not torch.isfinite(perturbation).all():
                result.diverged = True
                result.extra["note"] = "non-finite WoodFisher perturbation"
            else:
                self._apply_perturbation(group_parameters, alpha * perturbation)

            result.steps = len(group_parameters)
            result.parameter_delta_norm = delta_norm(before, group_parameters)
            result.extra["alpha"] = alpha
            result.extra["n_forget_samples"] = n_forget
            result.extra["n_retain_samples"] = n_retain
            result.extra["perturbation_norm"] = round(
                float(perturbation.norm()), 6
            )

        result.wall_time = time.perf_counter() - started
        return result

    @staticmethod
    def _flat_gradient(
        loss: torch.Tensor, parameters: list[nn.Parameter]
    ) -> torch.Tensor:
        """Flatten ``d(loss)/d(parameters)`` into one vector (the reference's ``sam_grad``)."""
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).reshape(-1)
                for p, g in zip(parameters, gradients)
            ]
        )

    def _mean_gradient(
        self,
        model: nn.Module,
        context: OperatorContext,
        parameters: list[nn.Parameter],
        loader,
    ) -> tuple[torch.Tensor, int]:
        """Sample-count-weighted sum of gradients, as the reference accumulates."""
        total_gradient: torch.Tensor | None = None
        seen = 0

        for batch_index, (images, labels) in enumerate(loader):
            if context.batch_cap is not None and batch_index >= context.batch_cap:
                break
            images = images.to(context.device, non_blocking=True)
            labels = labels.to(context.device, non_blocking=True)

            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            gradient = self._flat_gradient(loss, parameters) * labels.size(0)

            total_gradient = (
                gradient.detach() if total_gradient is None
                else total_gradient + gradient.detach()
            )
            seen += labels.size(0)

        model.zero_grad(set_to_none=True)
        if total_gradient is None:
            return torch.zeros(0, device=context.device), 0
        return total_gradient, seen

    def _woodfisher(
        self,
        model: nn.Module,
        context: OperatorContext,
        parameters: list[nn.Parameter],
        v: torch.Tensor,
    ) -> torch.Tensor:
        """WoodFisher inverse-Hessian-vector correction, batched.

        Mirrors the reference recursion

        .. code-block:: python

            k_vec -= (dot(k_vec, g) / (N + dot(o_vec, g))) * o_vec
            o_vec -= (dot(o_vec, g) / (N + dot(o_vec, g))) * o_vec

        over the retain loader, but with batched gradients and ``N`` set to the
        number of samples actually used rather than a hard-coded 1000.
        """
        k_vec = v.clone()
        o_vec: torch.Tensor | None = None
        seen = 0

        for batch_index, (images, labels) in enumerate(context.loaders.retain_train):
            if context.batch_cap is not None and batch_index >= context.batch_cap:
                break
            images = images.to(context.device, non_blocking=True)
            labels = labels.to(context.device, non_blocking=True)

            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            sample_grad = self._flat_gradient(loss, parameters).detach()
            seen += labels.size(0)

            with torch.no_grad():
                if o_vec is None:
                    o_vec = sample_grad.clone()
                    continue
                n = max(seen, 1)
                tmp = torch.dot(o_vec, sample_grad)
                denominator = n + tmp
                if denominator.abs() < 1e-12:
                    continue
                k_vec -= (torch.dot(k_vec, sample_grad) / denominator) * o_vec
                o_vec -= (tmp / denominator) * o_vec

        model.zero_grad(set_to_none=True)
        return k_vec

    @staticmethod
    def _apply_perturbation(
        parameters: list[nn.Parameter], perturbation: torch.Tensor
    ) -> None:
        """Add a flat perturbation back onto the parameters (``apply_perturb``)."""
        offset = 0
        with torch.no_grad():
            for parameter in parameters:
                length = parameter.numel()
                parameter.view(-1).add_(perturbation[offset : offset + length])
                offset += length


class FisherPullBack(UnlearningOperator):
    """S4 -- **atomic** Fisher-weighted pull-back (EWC-style). One direct write.

    .. math::

        \\theta \\leftarrow \\theta - \\lambda \\, \\hat{F} \\odot
        \\left(\\theta - \\theta_{\\text{anchor}}\\right)

    where :math:`\\hat{F}` is the diagonal empirical Fisher information of the
    **retain** set, normalised into ``[0, 1]``, and :math:`\\theta_{\\text{anchor}}`
    is the group's pre-operator snapshot.

    What it does, in words: after a gradient operator has damaged a layer group,
    undo that damage **in proportion to how much the retain set depends on each
    weight**. Weights the retain data cares about are pulled most of the way back
    towards where they were; weights it does not care about are left where the
    forgetting operator put them.

    Why this is EWC's *atomic* action and not EWC
    ---------------------------------------------
    Elastic Weight Consolidation (Kirkpatrick et al., 2017) is a **training
    method**: it adds
    ``(lambda/2) * sum_i F_i (theta_i - theta*_i)^2`` to the loss and trains for
    many steps, so the quadratic anchor competes against a task objective across
    a whole optimisation run. Shipping that as an operator would smuggle an
    entire fine-tuning loop -- and a second, hidden task objective -- into one
    gene value.

    The atomic content of EWC is the **Fisher-weighted quadratic pull towards an
    anchor**. Taking one step of size ``lambda`` on that penalty alone, with the
    task term removed, gives exactly the closed form above (the gradient of the
    penalty is ``lambda * F .* (theta - theta*)``, and no loop is needed because
    there is nothing else to balance against). That single step is what this
    operator applies. ``lambda = 1`` fully reverts the maximally-important
    weights; ``lambda`` below 1 pulls back proportionally.

    Relationship to the other two mask-like operators
    -------------------------------------------------
    ``SALUN`` and this operator are both **damage limiters** that revert part of
    a preceding gradient update, but they weight by opposite quantities and this
    is the point of having both:

    ======================  ===========================  ====================
    Operator                Weights by                   Keeps
    ======================  ===========================  ====================
    ``SALUN``               ``|grad|`` on ``D_f``        forget-salient change
    ``EWC_PB``              Fisher on ``D_r``            retain-unimportant change
    ======================  ===========================  ====================

    ``SALUN`` is a hard top-``k`` mask (revert or keep); ``EWC_PB`` is a soft,
    graded pull. A chromosome can express either preference per layer group.

    Implementation notes
    --------------------
    * **Empirical diagonal Fisher.** ``F_i = E[(d CE(f(x_r), y_r) / d theta_i)^2]``,
      accumulated over the retain loader and bounded by ``batch_cap``. This is
      the batched empirical Fisher, not the true Fisher (which would need samples
      drawn from the model's own predictive distribution) -- the standard
      practical approximation, recorded here as an approximation.
    * **Normalisation.** ``F`` spans many orders of magnitude, so dividing by its
      maximum would make ``lambda`` meaningless (almost every coordinate would
      round to zero pull-back). ``F`` is instead divided by a high quantile of
      its own non-zero values and clamped to ``[0, 1]``, so a well-defined top
      slice of coordinates receives the full ``lambda`` pull. The quantile is
      exposed as ``fisher_quantile`` and estimated on a subsample for groups too
      large for ``torch.quantile``.
    * **No anchor, no action.** If no gradient operator ran on this group the
      SEC has taken no snapshot, so there is nothing to pull back towards and the
      operator reports ``no_snapshot`` rather than silently doing nothing --
      the same honest no-op contract as ``SALUN``.

    Reference: Kirkpatrick et al. (2017), *Overcoming catastrophic forgetting in
    neural networks*. **Not a port.** No reference source for EWC was used; this
    is the penalty's closed-form single step, derived here and marked
    ``adapted-atomic`` in the lookup table.
    """

    name = "EWC_PB"
    family = "smoothing"
    requires: tuple[str, ...] = ("retain",)

    #: Coordinates above this quantile of the Fisher get the full pull-back.
    DEFAULT_QUANTILE = 0.99
    #: Above this many elements, the quantile is estimated on a random subsample
    #: (``torch.quantile`` rejects very large inputs).
    _QUANTILE_SAMPLE_CAP = 1_000_000

    def apply(
        self,
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        hparams: dict[str, Any],
    ) -> OperatorResult:
        started = time.perf_counter()
        lambda_ = float(hparams["lambda"])
        quantile = float(hparams.get("fisher_quantile", self.DEFAULT_QUANTILE))

        result = OperatorResult(
            operator=self.name, group=group.name, hparams=dict(hparams)
        )

        snapshot = context.group_snapshots.get(group.name)
        if snapshot is None:
            result.wall_time = time.perf_counter() - started
            result.extra["skipped"] = "no_snapshot"
            result.extra["note"] = (
                "no gradient operator ran on this group, so there is nothing to "
                "pull back towards -- EWC_PB is a no-op here"
            )
            return result

        with restrict_to_group(model, context.registry, group) as group_parameters:
            if not group_parameters:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "group has no parameters"
                return result

            before = parameter_snapshot(group_parameters)
            model.eval()

            fisher, batches = self._diagonal_fisher(
                model, context, group, group_parameters
            )
            if batches == 0:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "empty retain loader"
                return result

            scale = self._normalisation_scale(fisher, quantile)
            if scale <= 0.0 or not math.isfinite(scale):
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "degenerate Fisher (all zero)"
                return result

            pulled = 0
            with torch.no_grad():
                for name, parameter in zip(group.parameter_names, group_parameters):
                    weight = torch.clamp(fisher[name] / scale, 0.0, 1.0)
                    anchor = snapshot[name].to(parameter.device, parameter.dtype)
                    parameter.sub_(lambda_ * weight * (parameter - anchor))
                    pulled += 1

            result.steps = pulled
            result.parameter_delta_norm = delta_norm(before, group_parameters)
            result.extra["lambda"] = lambda_
            result.extra["fisher_quantile"] = quantile
            result.extra["fisher_scale"] = round(scale, 12)
            result.extra["retain_batches"] = batches
            if result.parameter_delta_norm == 0.0:
                result.extra["note"] = "no_change (the gradient operator moved nothing)"

        result.wall_time = time.perf_counter() - started
        return result

    @staticmethod
    def _diagonal_fisher(
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        group_parameters: list[nn.Parameter],
    ) -> tuple[dict[str, torch.Tensor], int]:
        """Mean of squared retain-set gradients, per parameter tensor."""
        totals = {
            name: torch.zeros_like(parameter)
            for name, parameter in zip(group.parameter_names, group_parameters)
        }
        batches = 0

        for batch_index, (images, labels) in enumerate(context.loaders.retain_train):
            if context.batch_cap is not None and batch_index >= context.batch_cap:
                break
            images = images.to(context.device, non_blocking=True)
            labels = labels.to(context.device, non_blocking=True)

            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            gradients = torch.autograd.grad(loss, group_parameters, allow_unused=True)
            with torch.no_grad():
                for name, gradient in zip(group.parameter_names, gradients):
                    if gradient is not None:
                        totals[name] += gradient.detach().pow(2)
            batches += 1

        model.zero_grad(set_to_none=True)
        if batches:
            for name in totals:
                totals[name] /= batches
        return totals, batches

    @classmethod
    def _normalisation_scale(
        cls, fisher: dict[str, torch.Tensor], quantile: float
    ) -> float:
        """High quantile of the pooled Fisher values, subsampled if very large."""
        pooled = torch.cat([value.flatten() for value in fisher.values()]).float()
        if pooled.numel() > cls._QUANTILE_SAMPLE_CAP:
            # Deterministic stride subsample: no RNG, so the operator stays
            # reproducible without needing a seeded generator.
            stride = pooled.numel() // cls._QUANTILE_SAMPLE_CAP + 1
            pooled = pooled[::stride]
        return float(torch.quantile(pooled, quantile))


#: Operator name -> constructor, keyed by the names in the lookup table.
#:
#: FF is deliberately absent: selecting it must fail at decode time with a clear
#: message, not deep inside an SEC evaluation.
#:
#: L1_SPARSE is present but is marked `selectable: false` in the lookup table:
#: it is composite (retain CE + L1 penalty) and is kept only as a runnable
#: baseline reference. Its atomic replacement is L1_SHRINK.
# This channel carries the gradient-free MODULATION operators -- graded edits
# and repair, as opposed to the removal operators in the other channel.
from medus.operators.gradient_free import (  # noqa: E402
    Clip, Damp, Noise, Quantize, Reset,
)

SMOOTHING_OPERATORS: dict[str, Any] = {
    "WNOISE": WeightNoise,
    "L1_SPARSE": L1Sparse,
    "L1_SHRINK": L1Shrink,
    "SALUN": SalUn,
    "WFISHER": Wfisher,
    "EWC_PB": FisherPullBack,
    # --- gradient-free modulation channel (added 2026-08-25) --------------
    "DAMP": Damp,
    "NOISE": Noise,
    "CLIP": Clip,
    "QUANTIZE": Quantize,
    "RESET": Reset,
}
