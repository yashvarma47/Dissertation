"""Gradient-based unlearning operators (the ``g`` gene).

Provenance
----------
These operators are **reimplementations following the method definitions,
verified line-by-line against the reference source code** in
``OPTML-Group/Unlearn-Saliency/Classification/unlearn/``. The reference files
were downloaded to ``reference_external/Unlearn-Saliency/`` and read; they are
not vendored into MED-US, and no reference method body is copied here.

They cannot be direct ports: the reference operators act on the **whole
network** through a single global optimiser and an ``args`` namespace, whereas
MED-US must confine each operator to **one layer group** so that the chromosome
means what it says. The optimisation content is equivalent; the surrounding
machinery is ours.

Verified against the reference (see ``docs/operator_source_inventory.md`` for the
full comparison and every recorded deviation):

=====  ===============================  =========================  ==============
ID     Operator                         Reference file             Status
=====  ===============================  =========================  ==============
``0``  GA -- gradient ascent            ``GA.py`` (``GA``)         faithful
``1``  FT -- retain-set descent         ``FT.py`` (``FT_iter``)    faithful
``2``  RL -- random labels + retain     ``RL.py`` (``RL``)         faithful
``3``  BS -- boundary labels            ``boundary_sh.py``         faithful
``6``  NEGGRAD_PLUS -- joint step       ``neggrad.py``             faithful
``7``  RL_FORGET -- random labels only  ``RL.py`` (first pass)     atomic half
=====  ===============================  =========================  ==============

The atomicity rule (Phase 6e)
-----------------------------
``RL`` (id 2) is **implemented but not selectable**. It is composite: a
random-label pass over ``D_f`` *followed by* a true-label pass over ``D_r``, i.e.
two atomic actions behind one gene value. It is kept runnable so the published
baseline can still be reported, and its atomic first half is ``RL_FORGET``
(id 7), which is what chromosomes select. See ``docs/operator_method_audit.md``.

BE and AMUN (ids 4-5) are declared in the lookup table with their sources but are
not implemented; selecting one raises at decode time. Both are full methods and
would stay non-selectable even once ported.

Shared deviations from the reference, applying to all of them
------------------------------------------------------------
1. **Scope.** The reference builds ``SGD(model.parameters(), ...)``; MED-US
   builds the optimiser over the active layer group's parameters only. This is
   the entire point of the project.
2. **Optimiser.** The reference uses SGD with ``args.momentum`` and
   ``args.weight_decay``; MED-US uses plain SGD. Momentum carries update history
   *across* the group boundary between successive operators in one chromosome,
   which would blur which gene caused which change. Weight decay would shrink
   weights even for a no-op level.
3. **Scheduler and warm-up.** The reference applies ``MultiStepLR`` and an
   optional warm-up across ``args.unlearn_epochs``. MED-US operators run for 1-3
   epochs at a level-determined constant learning rate, so a decay schedule has
   nothing to act on -- intensity is expressed by the ordinal level instead.
4. **Saliency masking.** The reference threads an optional SalUn ``mask``
   through every operator. In MED-US that is a separate smoothing operator
   (``SALUN``), not a parameter of the gradient operators.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from medus.operators.base import GradientOperatorBase, OperatorContext


class GradientAscent(GradientOperatorBase):
    """GA -- maximise the loss on the forget set.

    Descends ``-CE(f(x), y)`` over ``D_f`` with the **original** labels, which
    actively destroys the model's fit to the samples being removed. The negated
    cross-entropy is unbounded below, so a high learning rate drives the loss to
    ``-inf`` and takes utility with it. That instability is exactly what MED-US
    searches over: which layers tolerate ascent, and at what intensity.

    Reference: Thudi et al. (2022). Verified against
    ``Unlearn-Saliency/Classification/unlearn/GA.py::GA``, which computes
    ``loss = -criterion(output_clean, target)`` over ``data_loaders["forget"]``
    with unmodified targets. **Faithful** -- identical loss, data source and
    label handling; differs only in the four shared deviations above.

    Note the reference's ``GA_l1`` variant adds ``args.alpha *
    l1_regularization(model)``. That is a distinct method and is represented in
    MED-US by the separate ``L1_SHRINK`` smoothing operator, not folded in here.
    """

    name = "GA"
    requires = ("forget",)
    data_sources = ("forget",)

    def compute_loss(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        context: OperatorContext,
        generator: torch.Generator,
        source: str,
    ) -> torch.Tensor:
        return -F.cross_entropy(model(images), labels)


class FineTune(GradientOperatorBase):
    """FT -- fine-tune on the retain set.

    Relies on catastrophic forgetting: continuing to train on ``D_r`` alone
    gradually erodes the fit to ``D_f`` without ever looking at it. Gentle and
    utility-preserving, but slow to forget -- the natural counterweight to GA in
    a multi-objective search.

    Reference: Warnecke et al. (2021). Verified against
    ``Unlearn-Saliency/Classification/unlearn/FT.py::FT_iter``, which computes
    ``loss = criterion(output_clean, target)`` over ``data_loaders["retain"]``.
    **Faithful.**

    The reference's ``with_l1`` branch (used by ``FT_l1`` / ``FT_prune``) adds an
    ``alpha``-weighted L1 penalty; plain ``FT`` passes ``with_l1=False``, which
    is what this operator matches. The L1 variant is the separate ``L1_SHRINK``
    smoothing operator (``L1_SPARSE`` is the composite of the two, kept as a
    non-selectable baseline).
    """

    name = "FT"
    requires = ("retain",)
    data_sources = ("retain",)

    def compute_loss(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        context: OperatorContext,
        generator: torch.Generator,
        source: str,
    ) -> torch.Tensor:
        return F.cross_entropy(model(images), labels)


class RandomLabel(GradientOperatorBase):
    """RL -- random labelling of the forget set, then a normal retain pass.

    .. warning::
       **Composite: not selectable by a chromosome** (``selectable: false``,
       lookup id 2). The two passes below are two atomic actions, so one gene
       value would buy a forgetting action *and* a hidden utility repair that the
       search could neither dose nor remove. This class is kept implemented and
       runnable so the published RL baseline can still be reported; the atomic
       first pass is :class:`RandomLabelForget`, which is what chromosomes
       select. See ``docs/operator_method_audit.md``.

    Each epoch performs **two** passes, in this order:

    1. over ``D_f`` with labels resampled uniformly at random per batch;
    2. over ``D_r`` with the true labels.

    The random-label pass destroys the memorised association while keeping the
    gradient bounded (unlike GA); the retain pass repairs the collateral damage.
    This is the mechanism SalUn builds on.

    Reference: Golatkar et al. (2020). Verified against
    ``Unlearn-Saliency/Classification/unlearn/RL.py::RL``, CIFAR-10 branch,
    which loops ``forget_loader`` with
    ``target = torch.randint(0, args.num_classes, target.shape)`` and then loops
    ``retain_loader`` with true targets, taking an optimiser step per batch in
    both. **Faithful.**

    Two details this reimplementation deliberately preserves, both of which an
    intuitive guess would get wrong:

    * **The retain pass is part of RL.** An earlier MED-US version used the
      forget set only, which made RL behave like a bounded variant of GA and
      declared a ``requires`` of ``("forget", "retain")`` that its code did not
      honour. Reading the reference caught this.
    * **Labels are uniform over all ``C`` classes, not over the ``C-1`` wrong
      ones**, so roughly ``1/C`` of the "random" labels coincide with the truth.
      That looks like a bug and is easy to "fix", but it is the published
      behaviour and the reported results depend on it. The stricter variant is
      available via ``guarantee_wrong=True`` and is **off by default**; enabling
      it is a deviation that must be reported.

    The reference draws labels from the ambient (unseeded) RNG. MED-US draws from
    a generator seeded by ``(seed, "RL", group_name)`` so that evaluating the
    same chromosome twice yields identical objectives -- without that, the NSGA-II
    fitness signal would carry label noise.
    """

    name = "RL"
    requires = ("forget", "retain")
    data_sources = ("forget", "retain")

    def __init__(self, guarantee_wrong: bool = False) -> None:
        self.guarantee_wrong = guarantee_wrong

    def compute_loss(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        context: OperatorContext,
        generator: torch.Generator,
        source: str,
    ) -> torch.Tensor:
        if source == "forget":
            labels = self._random_labels(
                labels, context.num_classes, generator, self.guarantee_wrong
            )
        return F.cross_entropy(model(images), labels)

    @staticmethod
    def _random_labels(
        labels: torch.Tensor,
        num_classes: int,
        generator: torch.Generator,
        guarantee_wrong: bool = False,
    ) -> torch.Tensor:
        """Resample labels for one batch.

        With ``guarantee_wrong=False`` (the reference behaviour) labels are drawn
        uniformly over all ``C`` classes. With ``guarantee_wrong=True`` an offset
        in ``[1, C-1]`` is added modulo ``C``, which is uniform over the wrong
        classes and needs no rejection loop.
        """
        if guarantee_wrong:
            offsets = torch.randint(
                low=1,
                high=num_classes,
                size=labels.shape,
                generator=generator,
                device="cpu",
            ).to(labels.device)
            return (labels + offsets) % num_classes

        return torch.randint(
            low=0,
            high=num_classes,
            size=labels.shape,
            generator=generator,
            device="cpu",
        ).to(labels.device)


class RandomLabelForget(RandomLabel):
    """G2 -- **atomic** random-label forget update. One action, forget set only.

    .. math::

        \\theta \\leftarrow \\theta - \\eta \\,
        \\nabla_\\theta \\, \\mathrm{CE}\\!\\left(f(x_f), \\tilde{y}\\right),
        \\qquad \\tilde{y} \\sim \\mathrm{Uniform}\\{1..C\\}

    Why this exists separately from :class:`RandomLabel`
    ----------------------------------------------------
    The published RL method performs **two** passes per epoch: random labels over
    ``D_f``, then true labels over ``D_r``. That is a *method* built from two
    atomic actions, and MED-US must not ship it as one selectable gene value --
    the chromosome would then be unable to express "random-label forgetting
    without a retain repair", and the search could not discover the retain pass
    for itself (which is exactly what a ``NEGGRAD_PLUS`` or ``FT`` gene on
    another group would represent).

    This operator is the first pass alone. The composite :class:`RandomLabel`
    remains implemented as a **baseline reference** (lookup id 2,
    ``selectable: false``) so the dissertation can still report published-RL
    numbers, but no chromosome can select it.

    Label distribution is unchanged from the reference: uniform over all ``C``
    classes, so ~``1/C`` of the draws coincide with the truth. See
    :class:`RandomLabel` for why that is preserved rather than "fixed".

    .. note::
       This is *not* equivalent to GA. Ascending the true-label loss is unbounded
       and gradient-starved on a memorised model; descending a **wrong**-label
       loss is bounded and has a healthy gradient from the first step. The
       Phase 6b calibration showed exactly that difference, and it survives the
       removal of the retain pass.
    """

    name = "RL_FORGET"
    requires = ("forget",)
    data_sources = ("forget",)


class BoundaryShrink(GradientOperatorBase):
    """BS -- fine-tune on ``D_f`` with FGSM-derived *nearest wrong* labels.

    For each forget sample, one FGSM step finds the closest point across a
    decision boundary; the class on the far side becomes the training target.
    Where RL assigns an arbitrary wrong label, BS assigns the *most plausible*
    wrong one, which reshapes the boundary around the forget samples rather than
    simply scrambling them.

    Reference: Chen et al. (2023). Verified against
    ``Unlearn-Saliency/Classification/unlearn/boundary_sh.py``:

    .. code-block:: python

        test_model = copy.deepcopy(model)                  # frozen
        x_adv = x + grad_sign * bound
        x_adv = discretize(clamp(x_adv, 0.0, 1.0))
        adv_label = argmax(test_model(x_adv))
        loss = criterion(model(image), adv_label)

    **Faithful in mechanism**, with three recorded deviations.

    1. **Normalisation (a correctness fix, not a choice).** The reference clamps
       to ``[0, 1]`` and discretises to 8-bit, which is only meaningful for raw
       pixels -- its pipeline feeds unnormalised images. MED-US normalises, so
       applying those steps directly to a normalised tensor would clamp real
       image content away. This implementation therefore **denormalises to pixel
       space, perturbs, clamps, discretises, then renormalises**. Note the FGSM
       *sign* is unaffected by the change of variables: normalisation divides by
       a positive per-channel std, so ``sign(dL/dx_pixel) == sign(dL/dx_norm)``.
       Only ``epsilon``, the clamp and the discretisation need pixel space.
    2. **Epsilon scale.** The reference hard-codes ``bound = 0.1`` in pixel
       units. MED-US exposes it as ``fgsm_eps``, calibrated per intensity level.
    3. **Frozen copy scope.** The reference deep-copies the whole model once per
       unlearning run; MED-US copies once per operator application, so the
       labels reflect the model as it was when this gene fired -- not one that
       has drifted under its own updates, and not one already changed by an
       earlier gene in the same chromosome.

    The frozen copy is used **only** to generate labels and is never updated, so
    the operator still modifies exactly one layer group. It costs ~45 MB for
    ResNet-18 plus one extra forward/backward per batch.
    """

    name = "BS"
    requires = ("forget",)
    data_sources = ("forget",)

    def __init__(self) -> None:
        self._frozen: nn.Module | None = None

    def prepare(self, model, context, group, hparams, group_parameters) -> None:
        # Snapshot before any update: labels must come from the model as it was
        # at the start of this operator.
        self._frozen = copy.deepcopy(model).to(context.device).eval()
        for parameter in self._frozen.parameters():
            parameter.requires_grad_(False)

    def cleanup(self) -> None:
        self._frozen = None

    def compute_loss(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        context: OperatorContext,
        generator: torch.Generator,
        source: str,
    ) -> torch.Tensor:
        adversarial_labels = self._nearest_wrong_labels(images, labels, context)
        return F.cross_entropy(model(images), adversarial_labels)

    def _nearest_wrong_labels(
        self, images: torch.Tensor, labels: torch.Tensor, context: OperatorContext
    ) -> torch.Tensor:
        """One FGSM step in pixel space, then read off the frozen model's label."""
        assert self._frozen is not None, "prepare() must run before compute_loss()"
        epsilon = self._epsilon
        mean, std = context.normalization_tensors()

        # --- FGSM direction, computed on the frozen model ------------------
        probe = images.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            loss = F.cross_entropy(self._frozen(probe), labels)
            (gradient,) = torch.autograd.grad(loss, probe)

        with torch.no_grad():
            # sign is invariant to the (positive, per-channel) normalisation,
            # so it can be taken in either space.
            direction = gradient.sign()

            pixels = images * std + mean                    # -> [0, 1]
            pixels = torch.clamp(pixels + direction * epsilon, 0.0, 1.0)
            pixels = torch.round(pixels * 255.0) / 255.0    # 8-bit discretisation
            adversarial = (pixels - mean) / std             # -> normalised

            return self._frozen(adversarial).argmax(dim=1)

    def apply(self, model, context, group, hparams):  # type: ignore[override]
        # fgsm_eps travels alongside lr/epochs in the lookup table; stash it for
        # compute_loss, which only receives the batch.
        self._epsilon = float(hparams.get("fgsm_eps", 0.1))
        return super().apply(model, context, group, hparams)


class NegGradPlus(GradientOperatorBase):
    """NegGrad+ -- one joint step balancing forgetting against retention.

    .. math::

        \\mathcal{L} = \\alpha \\, \\mathrm{CE}(f(x_r), y_r)
                     - (1 - \\alpha) \\, \\mathrm{CE}(f(x_f), y_f)

    Descend on the retain set and *ascend* on the forget set **simultaneously**,
    in a single backward pass.

    Reference: Kurmanji et al. (2023), *Towards Unbounded Machine Unlearning*
    (the SCRUB paper, where NegGrad+ is the strong combined baseline). Verified
    against ``kairanzhao/RUM``, ``unlearn/neggrad.py::negative_grad``:

    .. code-block:: python

        for ((input, target), (del_input, del_target)) in zip(r_loader, cycle(f_loader)):
            r_loss = criterion(model(input), target)
            del_loss = criterion(model(del_input), del_target)
            loss = args.alpha * r_loss - (1 - args.alpha) * del_loss
            loss.backward(); optimizer.step()

    **Faithful.** Note what the reference confirms: the retain loader drives the
    epoch and the forget loader is *cycled*, and there is exactly **one**
    backward and **one** optimiser step per iteration.

    Why this is not "GA then FT"
    ----------------------------
    Sequential ascent-then-descent applies two separate updates, each following
    its own gradient. The joint form takes a single step along
    ``alpha * g_retain - (1 - alpha) * g_forget``, so where the two objectives
    disagree the components **cancel before the step is taken**. The operator
    therefore moves only in directions that forget without contradicting
    retention -- which is precisely why it is a stronger baseline than either
    alone, and why it needs the ``joint_sources`` machinery rather than the
    sequential ``data_sources`` path RL uses.

    Expect a narrow useful range: Phase 6b showed the model has ~0.001 loss on
    both ``D_f`` and ``D_r``, so *both* terms of this loss are gradient-starved
    on a pristine group, exactly as GA and FT were.
    """

    name = "NEGGRAD_PLUS"
    requires = ("forget", "retain")
    #: Empty on purpose -- this operator uses the joint path, not the sequential one.
    data_sources: tuple[str, ...] = ()
    joint_sources = ("retain", "forget")

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha

    def apply(self, model, context, group, hparams):  # type: ignore[override]
        self.alpha = float(hparams.get("alpha", self.alpha))
        return super().apply(model, context, group, hparams)

    def compute_joint_loss(
        self,
        model: nn.Module,
        batches: dict[str, tuple[torch.Tensor, torch.Tensor]],
        context: OperatorContext,
        generator: torch.Generator,
    ) -> torch.Tensor:
        retain_images, retain_labels = batches["retain"]
        forget_images, forget_labels = batches["forget"]

        retain_loss = F.cross_entropy(model(retain_images), retain_labels)
        forget_loss = F.cross_entropy(model(forget_images), forget_labels)
        return self.alpha * retain_loss - (1.0 - self.alpha) * forget_loss

    def compute_loss(self, model, images, labels, context, generator, source):
        raise NotImplementedError(
            "NegGrad+ uses a joint loss over both loaders; see compute_joint_loss()"
        )


#: Operator name -> constructor, keyed by the names in the lookup table.
#:
#: BS, BE and AMUN are deliberately absent: they are declared in
#: ``configs/operators/lookup.yaml`` with their sources, and
#: ``registry.build_operator`` raises a clear NotImplementedError naming them.
#: Registering stubs here would let a chromosome select one and only fail deep
#: inside an SEC evaluation instead of at decode time.
# The gradient-free family is split across the two chromosome channels so the
# genome keeps its (b, g, s, d_g, d_s) shape and its length of 30. This channel
# carries the REMOVAL operators -- edits that take a connection out of service.
# See medus/operators/gradient_free.py for why the split is drawn here.
from medus.operators.gradient_free import (  # noqa: E402
    Mask, Prune, RandomPrune, Reinitialize, SignFlip,
)

GRADIENT_OPERATORS: dict[str, Any] = {
    "GA": GradientAscent,
    "FT": FineTune,
    # Composite (forget pass + retain pass). Implemented and runnable, but
    # `selectable: false` in the lookup table -- baseline/ablation only.
    "RL": RandomLabel,
    "BS": BoundaryShrink,
    "NEGGRAD_PLUS": NegGradPlus,
    "RL_FORGET": RandomLabelForget,
    # --- gradient-free removal channel (added 2026-08-25) ------------------
    "MASK": Mask,
    "PRUNE": Prune,
    "RANDOM_PRUNE": RandomPrune,
    "REINIT": Reinitialize,
    "SIGN_FLIP": SignFlip,
}
