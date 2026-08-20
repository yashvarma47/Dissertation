# Operator source-code inventory

Provenance record for every unlearning operator in MED-US: what is implemented
and verified, what is a pending candidate, and exactly where each one's source
code lives.

**Why this file exists.** GA, FT and RL were originally written from the method
definitions in the papers, but their docstrings claimed they were *"ported from
the reference implementations"*. They were not — no reference source had been
opened at that point, only GitHub directory listings. Phase 5c downloaded the
actual source files, verified each implementation against them, corrected one
real behavioural error in RL, and rewrote every provenance claim to be accurate.

**Reference sources** live in `reference_external/` (gitignored). They are read
for verification only: never vendored, never modified, never submitted as part
of this dissertation. No reference method body is copied into `src/medus/`.

**Selectability rule (revised in Phase 6e).** Being implemented and verified is
now *necessary but not sufficient*. A selectable operator must also be
**atomic** — a single layer-wise action. `ChromosomeBounds.from_registry` builds
its gene ranges from `registry.selectable_operator_ids`, which reads the
`selectable:` field of the lookup table, so three classes of entry are excluded:
unported operators (sections 2-3 below), and the two **composite methods** `RL`
and `L1_SPARSE`, which remain implemented and runnable as published baselines but
can never appear in a chromosome. The full audit, including the old-to-new gene
mapping, is in [`operator_method_audit.md`](operator_method_audit.md). Tests
enforce the agreement between table and reality
(`test_implemented_operators_are_not_marked_pending`,
`test_unimplemented_operators_are_marked_pending`,
`test_every_selectable_operator_is_atomic`,
`test_known_composite_methods_are_not_selectable`).

## Provenance vocabulary

| Status | Meaning |
|---|---|
| `adapted` | The reference method body was actually used as the basis of our code. **Nothing currently claims this.** |
| `reimplemented-verified` | Written from the method definition, then checked line-by-line against the downloaded reference source. Deviations recorded. |
| `original` | No external source. A MED-US baseline. |
| `adapted-atomic` | The **single atomic action** was extracted from a larger published method. The method itself is not what the entry runs, and is not selectable. |
| `pending` | Declared with its source, not implemented, not selectable. |

---

## ⚠️ Citation corrections

Two attributions in the supervisor-supplied source table do not match the
literature. Checked before writing them into a dissertation artefact:

| Claim in the supplied table | Correction |
|---|---|
| Gradient Ascent — *Cao & Yang, 2015* | Cao & Yang (2015) formalised **machine unlearning** in the statistical-query setting but did **not** introduce gradient ascent. GA first appears as **NegGrad** in Golatkar et al. (2020), and is refined by **Graves et al. (2021)** and **Thudi et al. (2022)**. The SalUn/Unlearn-Saliency codebase we verified against cites Thudi et al. (2022). Cite Cao & Yang only for the unlearning problem definition. |
| NegGrad+ — *Jin et al., 2024* | NegGrad+ is introduced in **Kurmanji et al. (2023)**, *"Towards Unbounded Machine Unlearning"* ([arXiv:2302.09880](https://arxiv.org/pdf/2302.09880)) — the **same paper as SCRUB**, where it serves as the strong combined baseline. |

Neither affects any code; both matter for the dissertation's reference list.

---

## 1. The selectable operator library — 5 gradient + 5 smoothing

**Target met.** Every entry below is atomic and selectable:
**GA, FT, BS, NegGrad+, RL-Forget** (gradient) and
**SalUn, Wfisher, WNOISE, L1-Shrink, EWC-PB** (smoothing).

> **Gene values are not lookup IDs.** Selectable operators are non-contiguous —
> gradient `(0, 1, 3, 6, 7)`, smoothing `(1, 2, 4, 5, 6)` — because the gaps hold
> unported entries *and* demoted composite methods. Genes index into the
> *selectable-ID tuple*. The Phase 6e cleanup shifted several gene values (full
> mapping in [`operator_method_audit.md`](operator_method_audit.md)); seven tests
> caught it immediately, which is exactly what the indirection is for. Never
> hardcode a gene value; resolve it via
> `bounds.smoothing_operator_ids.index(lookup_id)`.

| Operator | Family | MED-US ID | Paper | Reference repo | Reference file | Source opened? | Status | Provenance |
|---|---|---|---|---|---|---|---|---|
| **GA** — Gradient Ascent | gradient | `gradient/0` | Golatkar et al. 2020 (as NegGrad); Graves et al. 2021; Thudi et al. 2022 | [OPTML-Group/Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) | `Classification/unlearn/GA.py::GA` | **yes, read in full** | implemented | `reimplemented-verified` |
| **FT** — Fine-Tuning on retain | gradient | `gradient/1` | Warnecke et al. 2021 | [OPTML-Group/Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) | `Classification/unlearn/FT.py::FT_iter` | **yes, read in full** | implemented | `reimplemented-verified` |
| **RL-Forget** — Random-Label Forget Update | gradient | `gradient/7` | Golatkar et al. 2020 | [OPTML-Group/Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) | `Classification/unlearn/RL.py::RL` (first pass only) | **yes, read in full** | implemented | `adapted-atomic` **(atomic half of RL — see §3c)** |
| **BS** — Boundary Shrink | gradient | `gradient/3` | Chen et al. 2023 | [OPTML-Group/Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) | `Classification/unlearn/boundary_sh.py` | **yes, read in full** | implemented | `reimplemented-verified` |
| **NegGrad+** | gradient | `gradient/6` | Kurmanji et al. 2023 ([arXiv:2302.09880](https://arxiv.org/pdf/2302.09880)) | [kairanzhao/RUM](https://github.com/kairanzhao/RUM) | `unlearn/neggrad.py::negative_grad` | **yes, read in full** | implemented | `reimplemented-verified` |
| **SalUn** — saliency mask | smoothing | `smoothing/1` | Fan et al. 2023 | [Ali-E/AMUN](https://github.com/Ali-E/AMUN) + Unlearn-Saliency | `generate_mask.py::save_gradient_ratio`; `_restore_masked_params` | **yes, read in full** | implemented | `reimplemented-verified` **(structural adaptation — see §4)** |
| **Wfisher** — influence unlearning | smoothing | `smoothing/2` | Liu et al. 2024 | [OPTML-Group/Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) | `Classification/unlearn/Wfisher.py` | **yes, read in full** | implemented | `reimplemented-verified` |
| **L1-Shrink** — L1 Shrinkage Update | smoothing | `smoothing/5` | Liu et al. 2024 (penalty only) | — | — | n/a — closed form, no source used | implemented | `adapted-atomic` **(proximal L1 step — see §3c)** |
| **EWC-PB** — Fisher-Weighted Pull-Back | smoothing | `smoothing/6` | Kirkpatrick et al. 2017 (penalty only) | — | — | n/a — closed form, no source used | implemented | `adapted-atomic` **(single step of the EWC penalty — see §3c)** |
| **WNOISE** — relative Weight Noise | smoothing | `smoothing/4` | — | — | — | n/a | implemented | `original` |

### 1b. Implemented but NOT selectable — composite baseline references

Runnable so published-baseline numbers can still be reported; excluded from the
search space because each bundles **two** atomic actions behind one gene value.

| Operator | Family | MED-US ID | The two actions it bundles | Atomic replacement |
|---|---|---|---|---|
| **RL** — Random Labels + retain pass | gradient | `gradient/2` | random-label update on `D_f`, **then** true-label update on `D_r` | `RL-Forget` (`gradient/7`); the retain half is `FT` |
| **L1-Sparse** — FT + L1 penalty | smoothing | `smoothing/0` | retain-set gradient descent, **plus** an L1 penalty | `L1-Shrink` (`smoothing/5`); the retain half is `FT` |

Both stay `reimplemented-verified`: they are faithful to their references. The
problem is not fidelity, it is that a *method* is not an *operator*.

Verification detail, including the RL correction and all recorded deviations, is
in [section 4](#4-verification-detail-for-the-implemented-operators).

---

## 2. Pending candidate gradient operators

None are selectable. Difficulty is an estimate of porting effort on the 4 GB
GTX 1650.

| Operator | Family | MED-US ID | Paper | Source code | File path if known | Opened? | Status | Expected difficulty |
|---|---|---|---|---|---|---|---|---|
| ~~Boundary Shrink~~ | — | — | — | — | — | — | **✅ implemented in Wave 1** — see section 1 | — |
| **Boundary Expand** | gradient | `gradient/4` | Chen et al. 2023 | [Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) | `Classification/unlearn/boundary_ex.py` | downloaded, not read | pending | **Medium.** Reference temporarily widens the classifier by one class, which conflicts with MED-US's fixed layer-group registry — the `fc` group's shape would change mid-strategy. Needs a design decision before porting. |
| **AMUN adversarial** | gradient | `gradient/5` | Ebrahimpour-Boroojeny et al. ICML 2025 | [Ali-E/AMUN](https://github.com/Ali-E/AMUN) | `AMUN_all_in_one.py`, `pgdl2_modified.py` | partially — CLI/args only, not the method body | pending | **High.** PGD-L2 adversarial example generation is far too slow to run per chromosome; must be generated once per (model, forget split) and cached to disk. The caching layer is the real work, not the operator. |
| **NegGrad+** | gradient | *unassigned* | **Kurmanji et al. 2023** (not Jin et al. 2024 — see corrections) | [RUM](https://github.com/kairanzhao/RUM) (flag `NG`) · [SCRUB](https://github.com/meghdadk/SCRUB) · [ReGUn](https://github.com/jmirlach/ReGUn) | RUM: method flag `NG` | no | pending | **Low.** GA on `D_f` + gradient descent on `D_r`, combined with a weight α. MED-US can already approximate this by placing GA and FT on the same group, but a dedicated operator would make α an explicit, searchable parameter rather than an emergent side effect of two genes. |
| **SCRUB** | gradient | *unassigned* | Kurmanji et al. 2023, [arXiv:2302.09880](https://arxiv.org/pdf/2302.09880) | [meghdadk/SCRUB](https://github.com/meghdadk/SCRUB) · also in [RUM](https://github.com/kairanzhao/RUM), [torchunlearn](https://github.com/Harry24k/machine-unlearning-pytorch), [OngWinKent/MachineUnlearning](https://github.com/OngWinKent/MachineUnlearning), [ReGUn](https://github.com/jmirlach/ReGUn) | `scrub.py` | no | pending | **High — feasibility risk.** Teacher–student KL distillation needs a frozen copy of the original model resident alongside the student. That roughly **doubles SEC memory**; ResNet-18 peaked at 2.9 GB of 4.0 GB during training, so this needs measuring before it is promised. Also alternates max/min phases, which does not map cleanly onto the single-pass operator interface. |
| **Fisher Forgetting** | gradient *(filed under smoothing in MED-US)* | `smoothing/3` | Golatkar et al. 2020 | [AdityaGolatkar/SelectiveForgetting](https://github.com/AdityaGolatkar/SelectiveForgetting) *(original)* · [Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) · [torchunlearn](https://github.com/Harry24k/machine-unlearning-pytorch) (`FisherForget`) | `Classification/unlearn/fisher.py`; torchunlearn `FisherForget` | downloaded, not read | pending | **Medium–high.** Needs a diagonal Fisher estimate over `D_r` — an extra full pass with per-sample gradients. Listed under smoothing in MED-US because it perturbs weights rather than descending a loss. See also section 3. |

---

## 3. Pending candidate smoothing / regularisation operators

None are selectable.

| Operator | Family | MED-US ID | Paper | Source code | File path if known | Opened? | Status | Expected difficulty |
|---|---|---|---|---|---|---|---|---|
| ~~L1-Sparse / FT-prune~~ | — | — | — | — | — | — | **✅ implemented in Wave 1** — see section 1 | — |
| ~~SalUn mask~~ | — | — | Fan et al. 2023 | [Ali-E/AMUN](https://github.com/Ali-E/AMUN) (flag `salun`) · [Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) · [ReGUn](https://github.com/jmirlach/ReGUn) | `generate_mask.py` | no | pending | **Medium — structural mismatch.** In the reference, SalUn is a `mask` dict **threaded into** every gradient operator (`_apply_mask_to_grads`, `_restore_masked_params` appear inside `GA.py`, `FT.py`, `RL.py`). MED-US models it as a standalone smoothing operator applied *after* the gradient step. That is a real semantic difference and must be documented, not glossed over, when ported. |
| ~~Wfisher (Influence Unlearning)~~ | — | — | Liu et al. 2024 | [Unlearn-Saliency](https://github.com/OPTML-Group/Unlearn-Saliency) · [RUM](https://github.com/kairanzhao/RUM) (`Influence`) · [torchunlearn](https://github.com/Harry24k/machine-unlearning-pytorch) (`Influence`) | `Classification/unlearn/Wfisher.py` | downloaded, not read | pending | **High.** WoodFisher second-order update. **Must be ported, not reimplemented from the paper** — the Hessian approximation has implementation detail that cannot safely be guessed. This is the strongest argument for keeping `reference_external/`. |
| **Fisher noise / Fisher Forgetting** | smoothing | `smoothing/3` | Golatkar et al. 2020 | [AdityaGolatkar/SelectiveForgetting](https://github.com/AdityaGolatkar/SelectiveForgetting) *(original — the "scrubbing" method)* · [torchunlearn](https://github.com/Harry24k/machine-unlearning-pytorch) | `Classification/unlearn/fisher.py` | downloaded, not read | pending | **Medium–high.** The principled version of WNOISE: Fisher-weighted rather than isotropic noise. Once ported, WNOISE becomes its cheap ablation, which is a genuinely useful comparison for the dissertation. |
| ~~EWC-style penalty~~ → see `EWC-PB`, §3c | smoothing | `smoothing/6` | Kirkpatrick et al. 2017 | [moskomule/ewc.pytorch](https://github.com/moskomule/ewc.pytorch) *(clean standalone)* · [pettza/EWC](https://github.com/pettza/EWC) | — | no | pending | **Medium.** Needs a diagonal Fisher on `D_r`, so it shares that machinery with Fisher Forgetting — port them together. Note EWC is a *penalty added to a loss*, so it only has meaning alongside a gradient operator, unlike WNOISE which stands alone. |
| **Label smoothing** | smoothing | *unassigned* | Szegedy et al. 2016 | Native PyTorch: `nn.CrossEntropyLoss(label_smoothing=ε)` | — | n/a | pending | **Low to write, but interface mismatch.** It modifies a *loss*, not weights, so it does not fit the current `apply(model, ...) -> model` smoothing interface. Cleanest as a modifier on the gradient channel (an extra hyperparameter on GA/FT/RL) rather than a smoothing operator. Needs an interface decision first. |
| **Dropout / structured masking** | smoothing | *unassigned* | Srivastava et al. 2014 | Native PyTorch: `nn.Dropout(p)` | — | n/a | pending | **Low to write, but semantically awkward.** Dropout is a *training-time* regulariser; ResNet-18 has no dropout layers, so applying it means either inserting modules (changing the architecture the registry maps) or sampling a persistent weight mask (which is then closer to pruning than to dropout). Needs a decision on which is intended. |

### Cross-reference repositories

Multi-method repos useful for checking any port against a second independent
implementation — a cheap safeguard given that Phase 5c found a real error by
reading one reference:

| Repo | Methods | Link |
|---|---|---|
| torchunlearn (NeurIPS 2025) | GA, NegGrad, FisherForget, Influence, RandomLabel, L1Sparse, Finetune | https://github.com/Harry24k/machine-unlearning-pytorch |
| RUM (NeurIPS 2024) | Retrain, FT, NegGrad, NegGrad+, SCRUB, L1-Sparse, Influence | https://github.com/kairanzhao/RUM |
| OngWinKent/MachineUnlearning | GA, SCRUB, Fisher, NTK, Bad Teacher, Amnesiac, Boundary | https://github.com/OngWinKent/MachineUnlearning |
| ReGUn | NegGrad, NegGrad+, SCRUB, SalUn, L1-Sparse, SSD, AMUN | https://github.com/jmirlach/ReGUn |

### Note on the AMUN repository's baselines

The AMUN README lists method flags `FT`, `RL`, `GA`, `BS`, `salun`, `l1`. The
only unlearning branch found in `AMUN_all_in_one.py` when it was inspected was
`advonly` (AMUN's own method), so **where those baselines live in that repo has
not been verified**. The baseline implementations used for verification came
from `OPTML-Group/Unlearn-Saliency`, which is the upstream source AMUN's
baselines derive from. If AMUN's own copies are needed later (for exact
numerical comparability with the AMUN paper), their location must be established
first.

---

## 3b. Wave 2 structural note — SalUn

**SalUn is adapted as a MED-US post-gradient smoothing operator; this is a
structural adaptation, not a direct port.**

In the reference, SalUn is not a standalone transform at all: it is a `mask`
argument threaded *into* every gradient operator, applied to gradients each step
(`_apply_mask_to_grads`) and re-restoring masked coordinates after each step
(`_restore_masked_params`). MED-US instead applies it **once, after** the
gradient operator for the same layer group has finished, against a snapshot the
SEC takes before that group is first touched.

The end state coincides in the single-step case — masked coordinates finish at
`theta_before` either way — but the trajectories differ: the reference prevents
masked coordinates from ever moving, whereas MED-US lets them move and then puts
them back. With momentum disabled (as it is throughout MED-US) the two agree;
they would diverge under a stateful optimiser.

Mask construction itself is faithful to `generate_mask.py`: accumulate `-CE`
gradients over the forget loader, take `abs` **after** accumulating (per-batch
gradients can cancel, so the order matters), pool all of the group's parameters
together, and keep the top `mask_ratio` fraction.

## 3c. Phase 6e structural note — the atomic extractions

Three entries are marked `adapted-atomic`: the **single atomic action** was
extracted from a larger published method, and the method itself is not what the
entry runs. This is a stronger claim to check than `reimplemented-verified`,
because the thing MED-US runs is deliberately *not* the published thing. Each is
stated precisely below. The full audit is in
[`operator_method_audit.md`](operator_method_audit.md).

**RL-Forget (`gradient/7`).** The RL method performs two passes per epoch:
random labels over `D_f`, then true labels over `D_r`. `RL-Forget` is the first
pass alone. The second pass is not deleted — it is `FT` (`gradient/1`), which a
chromosome can place on the same group and dose independently. The composite
method stays available at `gradient/2` for baseline reporting. Label
distribution is unchanged from the reference: uniform over all `C` classes, so
~`1/C` of the draws coincide with the truth.

Removing the retain pass is not cosmetic: it moved the operator's usable
learning-rate range down by roughly 10× (composite RL is at `forget_acc` 0.9902
at `lr = 0.1`; `RL-Forget` is at 0.0254). See
[`intensity_calibration.md`](intensity_calibration.md).

**L1-Shrink (`smoothing/5`).** No reference source was used. The reference
`l1-sparse` method is `CE(f(x_r), y_r) + α‖θ‖₁` descended by SGD; the atomic
content of the *L1 half* is its proximal operator,
`θ ← sign(θ)·max(|θ| − λ, 0)`, which is written directly here from the penalty.
Two consequences worth noting: it needs no loader, optimiser or backward pass,
and it **cannot overshoot** — the reference's `−lr·α·sign(θ)` step drives weights
past zero once `lr·α` exceeds the weight scale, which is what made `L1_SPARSE`
collapse at high α rather than sparsify.

**EWC-PB (`smoothing/6`).** No reference source was used. EWC is a *training
method*: `(λ/2)·Σᵢ Fᵢ(θᵢ − θ*ᵢ)²` added to a task loss and trained for many
steps. Its atomic content is the Fisher-weighted quadratic pull towards an
anchor; one step of size λ on that penalty **alone** (task term removed) has the
closed form `θ ← θ − λ·F̂⊙(θ − θ_anchor)`, with no loop needed because there is
nothing to balance against. `F̂` is the diagonal **empirical** Fisher of `D_r`
(squared gradients of the CE loss), normalised by a high quantile of its own
values and clamped to `[0, 1]`. The empirical Fisher is the standard practical
approximation to the true Fisher, and is recorded here as an approximation.

Together with `SalUn`, this gives the smoothing channel two damage limiters that
weight by opposite quantities — forget-saliency versus retain-importance — and
both are inverted in direction relative to the gradient operators: higher
intensity means *less* forgetting. See §4 of
[`operator_method_audit.md`](operator_method_audit.md).

## 4. Verification detail for the implemented operators

Reference files read in full: `GA.py`, `FT.py`, `RL.py`, `impl.py`,
`__init__.py` (the last two for the optimiser/scheduler wrapper shared by all).
Also downloaded but not yet read: `boundary_sh.py`, `boundary_ex.py`,
`Wfisher.py`, `fisher.py`, `FT_prune.py`, `retrain.py`.

### Shared deviations (GA, FT and RL alike)

| # | Reference | MED-US | Why |
|---|---|---|---|
| 1 | `SGD(model.parameters(), ...)` — whole network | optimiser over the **active layer group only** | This is the project. Without it the chromosome would be meaningless. |
| 2 | SGD with `args.momentum`, `args.weight_decay` | plain SGD, no momentum, no weight decay | Momentum carries update history across the group boundary between successive operators in one chromosome, blurring which gene caused which change. Weight decay would shrink weights even at a no-op intensity. |
| 3 | `MultiStepLR` + optional warm-up over `args.unlearn_epochs` | constant lr per operator, 1–3 epochs | Intensity is expressed by the ordinal level, not a decay schedule; a scheduler has nothing to act on over 1–3 epochs. |
| 4 | optional SalUn `mask` threaded through every operator | not present | Modelled as a separate `SALUN` smoothing operator (pending). |

Deviations 2–4 are **reportable simplifications**, not oversights, and belong in
the methodology chapter.

### GA — faithful

```python
train_loader = data_loaders["forget"]
output_clean = model(image)
loss = -criterion(output_clean, target)
```
Original targets, forget set only, negated cross-entropy. **MED-US matches.**
The reference's `GA_l1` variant adds `args.alpha * l1_regularization(model)`;
that is a distinct method, represented in MED-US by the separate `L1_SPARSE`
smoothing operator rather than folded into GA.

### FT — faithful

```python
train_loader = data_loaders["retain"]
loss = criterion(output_clean, target)
if with_l1:
    loss = loss + current_alpha * l1_regularization(model)
```
Plain `FT` calls this with `with_l1=False`. Retain set only, standard
cross-entropy. **MED-US matches.**

### RL — corrected in Phase 5c ⚠️

```python
for i, (image, target) in enumerate(forget_loader):
    target = torch.randint(0, args.num_classes, target.shape).cuda()
    loss = criterion(output_clean, target); ... optimizer.step()

for i, (image, target) in enumerate(retain_loader):
    target = target.cuda()
    loss = criterion(output_clean, target); ... optimizer.step()
```

**(a) The retain pass was missing — corrected.** MED-US originally trained on
the forget set only, which made RL behave like a bounded variant of GA rather
than RL. The operator's own `requires = ("forget", "retain")` already
contradicted its code — an inconsistency no test caught, because none asserted
which loaders an operator used. `GradientOperatorBase` now supports ordered
multiple `data_sources`, and the declarations are themselves tested.

**(b) Uniform random labels — kept as in the reference.** The reference uses
plain `torch.randint(0, num_classes)`, so ~1/C of the "random" labels coincide
with the truth. MED-US had "improved" this by guaranteeing a wrong label. That
is a deviation from published behaviour, so the default now matches the
reference; the stricter variant survives as `RandomLabel(guarantee_wrong=True)`,
off by default.

**(c) Resampling frequency.** The reference resamples **per batch** for CIFAR-10
(the CIFAR-100 / TinyImageNet branch instead rewrites `dataset.targets` once per
epoch). MED-US follows the CIFAR-10 branch, since CIFAR-10 is the primary
dataset. Labels are drawn from a generator seeded by `(seed, "RL", group_name)`
rather than the ambient RNG, so evaluating the same chromosome twice gives
identical objectives; otherwise the NSGA-II fitness signal would carry label
noise.

---

## 5. Readiness for Phase 6

| Requirement | Status |
|---|---|
| GA verified against reference source | ✅ |
| FT verified against reference source | ✅ |
| RL verified against reference source | ✅ (one correction applied) |
| At least one smoothing operator available | ✅ WNOISE |
| Provenance wording accurate everywhere | ✅ |
| Pending operators recorded but not selectable | ✅ |
| Citation errors flagged | ✅ (GA, NegGrad+) |

Selectable operator set for the first SEC: **GA, FT, RL** (gradient) and
**WNOISE** (smoothing) — `gradient_operator_ids = (0, 1, 2)`,
`smoothing_operator_ids = (4,)`.
