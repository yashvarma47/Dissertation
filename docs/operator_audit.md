> **⚠️ Superseded as a decision record — kept as the evidence behind one.**
> This file is the *fact-gathering* inventory that preceded the supervisor's
> atomicity ruling; it deliberately applies no classification. The ruling itself,
> the resulting demotions, the old→new gene mapping and the final 5+5 library are
> in [`operator_method_audit.md`](operator_method_audit.md), which is the
> authoritative document. Where the two disagree on what is selectable, that one
> is correct.

# Unlearning technique audit — atomic operators vs composite methods

Factual inventory of every unlearning technique implemented in this repo, reported
against the supervisor's definition:

> **Operator** = a single atomic action that can be applied to one layer of the
> network with a small intensity parameter (e.g. gradient ascent step, L1 penalty,
> weight noise, Fisher update). Think "one pen".
>
> **Method** = a composite unlearning algorithm that combines multiple operators,
> has its own training loop, teacher-student setup, adversarial-example generation,
> or otherwise cannot be reduced to a single per-layer action (e.g. AMUN, SCRUB,
> full fine-tuning-as-algorithm).

**No classification is applied below — facts only.**

Nine unlearning techniques are implemented; three more (BE, AMUN, FF) are declared
in the lookup table with no code.

---

## Section 0 — Shared infrastructure (read this first)

Six of the nine techniques do not contain their own loop. They subclass
`GradientOperatorBase` and inherit **one shared training loop**, so the same loop
code is the answer to "does it have its own training loop" for GA, FT, RL, BS,
NegGrad+ and L1-Sparse. Pasting it once here rather than six times.

**File:** `src/medus/operators/base.py:339`

```python
    def apply(
        self,
        model: nn.Module,
        context: OperatorContext,
        group: LayerGroup,
        hparams: dict[str, Any],
    ) -> OperatorResult:
        started = time.perf_counter()
        epochs = int(hparams.get("epochs", 1))
        lr = float(hparams["lr"])

        # Seeded per (operator, group) so label resampling in RL is reproducible
        # yet different across groups rather than repeating the same draw.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_seed(context.seed, self.name, group.name))

        result = OperatorResult(
            operator=self.name, group=group.name, hparams=dict(hparams)
        )

        with restrict_to_group(model, context.registry, group) as group_parameters:
            if not group_parameters:
                result.wall_time = time.perf_counter() - started
                result.extra["skipped"] = "group has no parameters"
                return result

            before = parameter_snapshot(group_parameters)
            self._group_parameters = group_parameters
            self.prepare(model, context, group, hparams, group_parameters)
            optimizer = torch.optim.SGD(group_parameters, lr=lr)

            total_loss = 0.0
            steps = 0
            for _ in range(epochs):
                if self.joint_sources:
                    steps, total_loss, result.diverged = self._run_joint_epoch(
                        model, context, generator, optimizer, steps, total_loss
                    )
                    if result.diverged:
                        break
                    continue

                for source in self.data_sources:
                    loader = context.loader_for(source)
                    for batch_index, (images, labels) in enumerate(loader):
                        if (
                            context.batch_cap is not None
                            and batch_index >= context.batch_cap
                        ):
                            break

                        images = images.to(context.device, non_blocking=True)
                        labels = labels.to(context.device, non_blocking=True)

                        optimizer.zero_grad(set_to_none=True)
                        loss = self.compute_loss(
                            model, images, labels, context, generator, source
                        )

                        if not torch.isfinite(loss):
                            # Gradient ascent at a high intensity can genuinely
                            # diverge. That is a legitimate (very poor)
                            # chromosome, not a crash: stop this operator, flag
                            # it, and let the SEC score the damage.
                            result.diverged = True
                            break

                        loss.backward()
                        optimizer.step()

                        total_loss += float(loss.item())
                        steps += 1

                    if result.diverged:
                        break

                if result.diverged:
                    break

            result.steps = steps
            result.mean_loss = total_loss / steps if steps else float("nan")
            result.parameter_delta_norm = delta_norm(before, group_parameters)
            self.cleanup()

        result.wall_time = time.perf_counter() - started
        return result
```

Three facts from this loop that apply to all six inheritors:

- **`epochs` is never hardcoded.** It is read from `hparams`, which the registry
  resolves from `configs/operators/lookup.yaml` per intensity level. Current values
  range 1–5 depending on operator and level.
- **`batch_cap` truncates every epoch.** Set to 8 in all calibration runs, so an
  "epoch" is 8 batches, not a full pass.
- **The optimiser is plain SGD over `group_parameters` only** — no momentum, no
  weight decay, no scheduler.

The layer restriction for **all nine** techniques comes from this context manager,
`src/medus/operators/base.py:138`:

```python
@contextmanager
def restrict_to_group(
    model: nn.Module, registry: LayerGroupRegistry, group: LayerGroup
) -> Iterator[list[nn.Parameter]]:
    previous_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    previous_training = {name: module.training for name, module in model.named_modules()}

    group_parameter_names = set(group.parameter_names)
    group_module_names = set(group.module_names)

    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in group_parameter_names)

        for name, module in model.named_modules():
            in_group = any(
                name == module_name or name.startswith(f"{module_name}.")
                for module_name in group_module_names
            )
            module.train(in_group)

        yield [
            parameter
            for name, parameter in model.named_parameters()
            if name in group_parameter_names
        ]
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(previous_requires_grad[name])
        for name, module in model.named_modules():
            module.train(previous_training[name])
```

Every `apply()` signature takes a single `group: LayerGroup`. **No operator accepts
a list or mask of groups** — the granularity is exactly one group per call, and the
chromosome issues one call per group.

---

## 1. GA

**File:** `src/medus/operators/gradient.py:62`

```python
class GradientAscent(GradientOperatorBase):
    """GA -- maximise the loss on the forget set.
    ...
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
```

**What it does:** Descends the negated cross-entropy over `D_f` with the original
labels, i.e. SGD steps that increase loss on the forget samples.

**Parameters exposed:** `lr`, `epochs` (both from lookup). Plus `batch_cap` from
context.

**Own training loop:** Yes — the inherited loop. Epochs from config (levels use 1
or 3), not hardcoded.

**Teacher / adversarial generation / second network:** No.

**Layer-subset capable:** Yes, one group per call.

**Single step or iterates:** Iterates — `epochs × min(len(forget_loader),
batch_cap)` optimiser steps.

---

## 2. FT

**File:** `src/medus/operators/gradient.py:98`

```python
class FineTune(GradientOperatorBase):
    """FT -- fine-tune on the retain set.
    ...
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
```

**What it does:** Standard supervised SGD on `D_r` with true labels; never touches
`D_f`.

**Parameters exposed:** `lr`, `epochs`. Plus `batch_cap`.

**Own training loop:** Yes — inherited. Epochs from config (levels use 1 or 5).

**Teacher / adversarial / second network:** No.

**Layer-subset capable:** Yes.

**Single step or iterates:** Iterates.

---

## 3. RL

**File:** `src/medus/operators/gradient.py:133`

```python
class RandomLabel(GradientOperatorBase):
    """RL -- random labelling of the forget set, then a normal retain pass.
    ...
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
```

**What it does:** Each epoch runs two sequential passes — over `D_f` with labels
resampled uniformly per batch, then over `D_r` with true labels — taking an
optimiser step per batch in both.

**Parameters exposed:** `lr`, `epochs` (lookup); `guarantee_wrong` (constructor
only, default `False`, **not** reachable from the chromosome —
`registry.build_operator` calls `table[name]()` with no arguments).

**Own training loop:** Yes — inherited, but note it consumes **two loaders per
epoch**, which is the `data_sources` tuple, not extra loop code.

**Teacher / adversarial / second network:** No.

**Layer-subset capable:** Yes.

**Single step or iterates:** Iterates — `epochs × (forget batches + retain
batches)`, each capped at `batch_cap`.

---

## 4. BS

**File:** `src/medus/operators/gradient.py:227`

```python
class BoundaryShrink(GradientOperatorBase):
    """BS -- fine-tune on ``D_f`` with FGSM-derived *nearest wrong* labels.
    ...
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
```

**What it does:** Per batch, takes one FGSM step in pixel space against a frozen
copy of the model, reads the frozen model's argmax on the perturbed input as the
target label, then fine-tunes the live model on `D_f` toward those labels.

**Parameters exposed:** `lr`, `epochs`, `fgsm_eps` (all from lookup; `fgsm_eps`
defaults to 0.1 if absent).

**Own training loop:** Yes — inherited. Epochs from config (all levels currently 1).

**Teacher / adversarial / second network:** **Yes to two of three.** It deep-copies
the whole model in `prepare()` (`copy.deepcopy(model)`, ~45 MB for ResNet-18,
frozen, eval mode) and generates adversarial examples inline per batch — one extra
forward+backward for the FGSM direction, plus one extra forward to read the label.
The copy is never updated and is discarded in `cleanup()`.

**Layer-subset capable:** Yes for *updates* — the optimiser still covers only the
group. But the frozen copy and the FGSM pass involve **the whole network** in the
forward direction.

**Single step or iterates:** Iterates.

---

## 5. NegGrad+

**File:** `src/medus/operators/gradient.py:333`

```python
class NegGradPlus(GradientOperatorBase):
    """NegGrad+ -- one joint step balancing forgetting against retention.
    ...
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
```

It takes a **different branch** of the shared loop, `src/medus/operators/base.py:426`:

```python
    def _run_joint_epoch(
        self,
        model: nn.Module,
        context: OperatorContext,
        generator: torch.Generator,
        optimizer: torch.optim.Optimizer,
        steps: int,
        total_loss: float,
    ) -> tuple[int, float, bool]:
        """One epoch of joint-loss steps over several loaders simultaneously.

        The first joint source drives the epoch length and the rest are cycled,
        so a small forget set is reused against a larger retain set rather than
        truncating it -- the reference's ``zip(r_loader, cycle(f_loader))``.
        """
        primary, *others = self.joint_sources
        iterators = [context.loader_for(primary)] + [
            itertools.cycle(context.loader_for(name)) for name in others
        ]

        for batch_index, combined in enumerate(zip(*iterators)):
            if context.batch_cap is not None and batch_index >= context.batch_cap:
                break

            batches = {
                name: (
                    images.to(context.device, non_blocking=True),
                    labels.to(context.device, non_blocking=True),
                )
                for name, (images, labels) in zip(self.joint_sources, combined)
            }

            optimizer.zero_grad(set_to_none=True)
            loss = self.compute_joint_loss(model, batches, context, generator)

            if not torch.isfinite(loss):
                return steps, total_loss, True

            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        return steps, total_loss, False
```

**What it does:** Forms `α·CE(retain) − (1−α)·CE(forget)` from one batch of each
loader and takes a single backward + optimiser step per iteration; the retain
loader drives epoch length and the forget loader is cycled.

**Parameters exposed:** `alpha`, `lr`, `epochs` (all from lookup; `alpha` also a
constructor default of 0.5, overwritten by `hparams` on every `apply`).

**Own training loop:** Yes — inherited, joint branch. Epochs from config (all
levels currently 1).

**Teacher / adversarial / second network:** No. Two forward passes per step, both
on the **same** live model.

**Layer-subset capable:** Yes.

**Single step or iterates:** Iterates — one joint step per batch pair, capped at
`batch_cap`.

---

## 6. L1-Sparse

**File:** `src/medus/operators/smoothing.py:162`

```python
class L1Sparse(GradientOperatorBase):
    """L1-sparse -- fine-tune on ``D_r`` with an L1 penalty on the group's weights.
    ...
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
```

**What it does:** Fine-tunes on `D_r` with an added `α · ‖θ_group‖₁` term, so every
step also moves each weight toward zero by `lr·α`.

**Parameters exposed:** `alpha`, `lr`, `epochs`.

**Own training loop:** Yes — inherited (it subclasses `GradientOperatorBase`
despite being on the smoothing channel). Epochs from config (all levels currently 1).

**Teacher / adversarial / second network:** No.

**Layer-subset capable:** Yes — and the penalty itself is scoped to the group.

**Single step or iterates:** Iterates.

---

## 7. SalUn

**File:** `src/medus/operators/smoothing.py:257`

```python
class SalUn(UnlearningOperator):
    """SalUn -- keep only the *salient* part of the preceding gradient update.
    ...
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
```

**What it does:** Accumulates `−CE` gradients over the forget loader to rank the
group's weights by saliency, then reverts the least-salient `1 − mask_ratio`
fraction to a pre-operator snapshot, leaving the salient fraction as the preceding
gradient operator left them.

**Parameters exposed:** `mask_ratio` only.

**Own training loop:** No optimiser and no parameter updates from gradients. It
does run **one bounded pass over the forget loader** (`batch_cap` batches) doing
forward+backward purely to accumulate saliency. No epoch parameter exists.

**Teacher / adversarial / second network:** No. But it has an **external state
dependency**: `context.group_snapshots[group.name]`, written by the SEC before the
group is first touched (`OperatorContext.take_snapshot`, `base.py:88`). Without
that snapshot it returns early as a no-op.

**Layer-subset capable:** Yes. Saliency ranking pools the group's parameters
together, not the whole network.

**Single step or iterates:** **Both, in different senses.** The parameter write is
a single vectorised operation per tensor; the saliency estimate iterates over up to
`batch_cap` batches beforehand.

---

## 8. Wfisher

**File:** `src/medus/operators/smoothing.py:451`

```python
class Wfisher(UnlearningOperator):
    """Wfisher / IU -- one WoodFisher-corrected influence update.
    ...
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
```

**What it does:** Computes sample-weighted mean gradients over `D_f` and `D_r`,
forms `v = ḡ_f − ḡ_r`, passes `v` through a WoodFisher inverse-Hessian recursion
built from retain gradients, and adds `α·WF(v)` to the group's weights directly.

**Parameters exposed:** `alpha` only. No `lr`, no `epochs`.

**Own training loop:** No optimiser, no gradient descent. It makes **three bounded
passes over data**: forget mean-gradient, retain mean-gradient, and the WoodFisher
recursion over the retain loader — each capped at `batch_cap`.

**Teacher / adversarial / second network:** No. It does allocate two flat vectors
the size of the group (~34 MB each for `layer4`).

**Layer-subset capable:** Yes — gradients, the recursion and the perturbation are
all confined to the group's flattened parameters.

**Single step or iterates:** **One parameter write**, preceded by three iterative
data passes. `result.steps` counts parameter *tensors written*, not gradient steps.

---

## 9. WNOISE

**File:** `src/medus/operators/smoothing.py:44`

```python
class WeightNoise(UnlearningOperator):
    """Add **relative** isotropic Gaussian noise to one layer group's parameters.
    ...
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
```

**What it does:** Adds `ε·σ·std(θ)` Gaussian noise to each parameter tensor in the
group, with `std` computed per tensor so `σ` is dimensionless.

**Parameters exposed:** `sigma` only.

**Own training loop:** No. No optimiser, no loss, no gradients.

**Teacher / adversarial / second network:** No. **Touches no data at all** —
`requires = ()`.

**Layer-subset capable:** Yes.

**Single step or iterates:** Single update. The only loop is over the group's
parameter *tensors* (one write each), not over data or steps.

---

## Declared but not implemented

These three appear in `configs/operators/lookup.yaml` with reference sources and
placeholder intensity ladders, but have **no code**. They are absent from
`GRADIENT_OPERATORS` / `SMOOTHING_OPERATORS` by design, so
`registry.build_operator` raises `NotImplementedError` at decode time rather than
failing inside an SEC evaluation.

| Name | Lookup ID | Declared reference |
|---|---|---|
| **BE** (Boundary Expand) | `gradient/4` | Unlearn-Saliency `boundary_ex.py` |
| **AMUN** | `gradient/5` | Ali-E/AMUN `AMUN_all_in_one.py`, `pgdl2_modified.py` |
| **FF** (Fisher Forgetting) | `smoothing/3` | Unlearn-Saliency `fisher.py` |

Two other things absent from the repo that you may be expecting in the inventory:
there is **no retraining baseline implemented** — `experiments/train_original.py`
trains `M_original` on all 50,000 samples *including* `D_f`, and its own docstring
says it is not a retrained reference; the retrained-on-`D_r` model is deferred to a
Chapter 5 comparison. And **SCRUB and EWC are not implemented** — they appear only
as pending candidates in `docs/operator_source_inventory.md` with no lookup-table
ID assigned.

---

## Two facts likely to matter for classification

Neither is visible in any single file.

**`epochs` is a config value, not a code property.** Nothing is hardcoded — GA
level 3 runs 3 epochs and FT levels 3–4 run 5 epochs purely because `lookup.yaml`
says so. If the "own training loop" test is about *whether the loop exists*, all
six `GradientOperatorBase` subclasses have one identically. If it's about *how many
steps*, that's a config question with a current answer of 1–5 epochs × 8 batches.

**Two techniques have dependencies outside their own `apply()`.** BS constructs a
frozen full-model copy inside itself. SalUn does not — it reads a snapshot the
*SEC* took before the group was touched, which means SalUn's behaviour depends on
what ran before it in the chromosome, and it degrades to a documented no-op when
nothing did.
