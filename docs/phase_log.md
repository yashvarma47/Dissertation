# MED-US phase log

A running record of what was decided and built in each phase, kept so the
dissertation's methodology chapter can be written from primary notes rather than
reconstructed afterwards.

---

## Phase 1 — Research and repository inspection

**Findings**

* Working directory was empty; clean start, no prior code to reuse.
* Environment: Python 3.11.9, GTX 1650 (4 GB), no conda, no PyTorch installed.
* AMUN's repository is a **flat script layout**, not a package:
  `train_vanilla.py` → `forget_index_generate.py` → `AMUN_all_in_one.py` →
  `mia_evaluate.py` / `rmia_evaluate.py`. MED-US adopts the same *pipeline*
  but modularised into a proper package.
* **AMUN's repo implements only its own method** (`advonly`). The baseline
  operators MED-US needs come from the SalUn / Unlearn-Sparse line:
  `OPTML-Group/Unlearn-Saliency/Classification/unlearn/` provides `FT.py`,
  `GA.py`, `RL.py`, `boundary_sh.py`, `boundary_ex.py`, `Wfisher.py`,
  `fisher.py`, `FT_prune.py`.
* AMUN evaluation protocol: UA / RA / TA / MIA, summarised as **Avg. Gap**
  against a retrained reference model; forget fractions 10% and 50%;
  10 unlearning epochs; lr searched in `[1e-6, 1e-1]`.

**Decisions taken with the supervisor**

1. Chromosome components are **vectors of length `L`** (layer groups), `L = 6`.
2. `d_g`, `d_s` are **ordinal levels 0–5**, not continuous — mapped to concrete
   hyperparameters via the operator lookup table.
3. `b_i = 0` freezes a group and makes its other genes inert.
4. Fixed execution order: **gradient operator, then smoothing operator**.
5. `f3` uses the cheap **MIA AUC** inside the search; **RMIA is post-hoc only**,
   behind a pluggable interface so it can be swapped if the supervisor requires.

---

## Phase 2 — Scaffold and environment

**Built**

* `.venv/` with pinned dependencies; torch 2.5.1+cu121 from the CUDA wheel index.
* Full package skeleton under `src/medus/`, every subpackage carrying a
  docstring that states what it will contain and in which phase.
* `medus.utils.seeding` — `seed_everything`, `seed_worker`, `make_generator`,
  `derive_seed` (stable sub-seeds so different components do not share a stream).
* `medus.utils.device` — device resolution, environment snapshot, CUDA memory
  helpers.
* `medus.utils.config` — YAML loading with recursive `_base_` composition.
* Configs: `base`, `data/cifar10`, `data/tiny_imagenet`, `model/resnet18`,
  `model/vgg19`, `operators/lookup`, `evolution/nsga2`.
* `experiments/check_env.py` → writes `results/environment.json`.
* Tests: structure, environment/CUDA, seeding reproducibility, config contents.

**Notable design points**

* The operator lookup table is the *only* place where an ordinal intensity level
  becomes a real hyperparameter. Nothing else may hard-code learning rates.
* Config tests assert the supervisor's decisions directly (batch sizes, `L = 6`,
  six intensity levels, `privacy_metric = mia_auc`), so a later edit that
  contradicts the design fails a test instead of quietly entering an experiment.
* Operator IDs must be contiguous from 0, because they index genome genes directly.

**Deferred deliberately:** no training, no Tiny ImageNet, no VGG19, no NSGA-II.

---

## Phase 3 — Data, splits, and models

**Supervisor decision on `f1`.** The SEC does **not** use a retrained reference
model. The optimisation objective is the direct forget-set metric

```
obj1 = forget_acc = accuracy(M_unlearned, D_f)      # minimised
```

with `forget_loss` and `forgetting_score = 1 - forget_acc` logged alongside.
Minimising `forget_acc` avoids sign confusion inside NSGA-II, which minimises by
convention. The retrained reference model is deferred to a Chapter 5,
AMUN-style *Average Gap to Retraining* comparison: trained once per
dataset/model/split if compute allows, cached permanently, never inside a
chromosome evaluation.

**Built**

* `data/splits.py` — deterministic instance-level partition reproducing AMUN's
  seeded `np.random.choice`; AMUN-format CSV (`unlearn_idx`) plus a JSON
  provenance sidecar; `get_or_create_split` guarantees one stable `D_f` per
  (dataset, fraction, seed) and refuses to reuse a file sampled for a different
  fraction.
* `data/datasets.py` — CIFAR-10 with **separate augmented and clean transforms**.
  Objectives are measured on clean images: augmentation inside `f1` would make
  the same chromosome score differently across runs. Includes
  `eval_subset_size` (fixed seeded subsets of `D_r`/`D_T`) as the main SEC cost
  lever; `D_f` is never subsampled.
* `models/resnet18.py` — CIFAR ResNet-18, 11,173,962 parameters.
* `models/vgg19.py` — VGG19-BN adapted to 32×32, 20,040,522 parameters. Built
  and verified, **not trained**.
* `models/layer_groups.py` — the registry connecting chromosome gene `i` to real
  parameters, enforcing **disjointness** (no parameter in two groups) and
  **coverage** (no parameter unreachable by the search), and implementing the
  `b` gene via `requires_grad`.
* `models/checkpoint.py` — save/load with provenance metadata.
* `experiments/prepare_data.py`, `check_models.py`, `timed_epoch.py`.

**Measured results**

* CIFAR-10: 50 000 train / 10 000 test. Split at seed 1, 10%:
  |D_f| = 5 000, |D_r| = 45 000, verified disjoint and covering.
* Forward passes verified on CPU and CUDA at batch 128 for both architectures.
* **AMP disabled after measurement** — see `docs/environment.md`. fp16 on the
  GTX 1650 was 3× slower than fp32 *and* produced NaN activations in `layer4`.
* One timed epoch (fp32, batch 64): **97.9 s**, 511 samples/s, peak 2.9 GB of
  4.0 GB. 200 epochs projects to **≈5 h 26 m**.

**Bugs caught by the tests / checks**

* `torch.__version__` is a `TorchVersion` object, not `str`; storing it raw made
  checkpoints unloadable under `weights_only=True`.
* The fp16 NaN above, found only because the timed epoch was run and inspected
  rather than assumed to work.

**Deferred deliberately:** no full training, no VGG19 training, no Tiny ImageNet,
no NSGA-II.

**Open item:** verify the VGG19 `features.N` indices again if the architecture
is ever changed — they are currently validated against torchvision 0.20.1 by
`test_vgg19_block_boundaries_match_torchvision`.

---

## Phase 3b — Original-model training run

Started with supervisor approval: ResNet-18, CIFAR-10 **full** training set
(includes `D_f` — this is `M_original`, not a retrained reference), 200 epochs,
batch 64, fp32, `cuda:0`, SGD lr 0.1 / momentum 0.9 / wd 5e-4, ×0.1 every 40.

`experiments/train_original.py` provides latest/best/final checkpoints with
provenance, `--resume`, a per-epoch CSV log, milestone summaries at epochs
5/20/50/100/200, and explicit abort paths for non-finite loss and CUDA OOM.

**Completed in 4 h 43 m 02 s** (~79–84 s/epoch, peak 2.94 GB of 4.0 GB).

| metric | value |
|---|---|
| final test accuracy | **0.9472** |
| best test accuracy | 0.9479 (epoch 199) |
| final train accuracy | 0.9998 |

This matches the AMUN paper's ResNet-18 / CIFAR-10 baseline (~94–95%), so the
setup is sound to build the SEC on.

Verified on the actual splits with the final checkpoint:

| split | loss | accuracy |
|---|---|---|
| `D_f` (5 000) | 0.0010 | **1.0000** |
| `D_r` (45 000) | 0.0011 | 1.0000 |
| `D_T` (10 000) | 0.2008 | 0.9472 |

`D_f` accuracy of exactly 1.0 is the **precondition for the whole project**: the
model has fully memorised the forget set, so `f1 = forget_acc` starts at its
worst possible value (1.0) and any reduction is attributable to unlearning
rather than to the sample never having been learned.

**Windows gotcha:** any script that builds a loader with `num_workers > 0` must
guard its entry point with `if __name__ == "__main__":`. Windows spawns (rather
than forks) worker processes, so an unguarded script re-executes itself in every
worker and hangs. All scripts in `experiments/` are guarded.

---

## Phase 4 — Operators

**Built**

* `operators/base.py` — the `UnlearningOperator` interface,
  `OperatorContext` / `OperatorResult`, and `restrict_to_group`.
* `operators/gradient.py` — GA, FT, RL.
* `operators/registry.py` — the single place an ordinal level becomes real
  hyperparameters.

**The non-obvious correctness issue: BatchNorm leakage.**
Restricting an operator to a layer group needs *two* mechanisms, not one.
`requires_grad = False` stops gradients, but BatchNorm `running_mean` /
`running_var` are updated during the **forward** pass, with no optimiser and no
gradient involved. A gradient step on `layer4` would therefore silently shift
the BN statistics of every earlier layer, changing their behaviour even though
the chromosome said those groups were frozen. `restrict_to_group` puts every
module outside the active group into eval mode for the operator's duration,
which closes it. `test_batchnorm_statistics_outside_the_group_are_untouched`
guards this for every operator.

**Divergence policy.** GA at a high intensity can genuinely diverge. That is a
*bad chromosome*, not a crash: the operator stops, sets `diverged=True`, and
returns a result the SEC can score. Only non-finite losses trip it — a merely
enormous loss is left to the objectives to punish.

**Deferred:** BS, BE and AMUN (gradient) and all five smoothing operators are
declared in the lookup table with their sources but are deliberately *not*
registered, so selecting one fails at decode time with a clear message rather
than deep inside an SEC evaluation.

> **Superseded by Phase 5c.** The operators written here were described as
> "ported from the reference implementations". They were not — no reference
> source had been opened at that point. Phase 5c downloaded and read the real
> files, found a genuine error in RL, and corrected every provenance claim.

---

## Phase 5 — Chromosome + decoder

**Built**

* `chromosome/genome.py` — `ChromosomeBounds` and `Chromosome`: integer-coded
  genome, validation, `identity()`, `random()`, and the flat `5L` vector
  interface NSGA-II will operate on.
* `chromosome/decoder.py` — `decode()` producing an ordered `Action` list, plus
  the canonical form and cache key.
* `experiments/demo_chromosome.py` — prints bounds and three decoded examples.

**Design decisions**

*Bounds default to implemented operators only.* `ChromosomeBounds.from_registry`
exposes 3 gradient operators and 0 smoothing operators today, not the 6 + 5
declared in the lookup table. If the genome could select an unported operator, a
chromosome would fail *partway through* an SEC evaluation, after the expensive
work was already done. `implemented_only=False` gives the full space once the
remaining operators land. With no smoothing operator implemented, `d_s` is
pinned to `0` rather than left selectable-but-useless.

*Group-major action ordering.* Actions are emitted as all of group 0's, then all
of group 1's, and so on — following the "for each layer group `i`" phrasing.
The alternative (every gradient action across all groups, then every smoothing
action) would produce different results, since operators are applied
sequentially to a model each one changes. Worth confirming with the supervisor
if they intended family-major.

*Latent genes and the canonical key.* Genes of an inactive group are kept, not
zeroed, so a later mutation flipping `b_i` back on recovers a strategy the
population already found. The cost is that many genomes decode identically, so
`canonical_key()` hashes only what will actually execute — SHA-256 rather than
Python's per-process-salted `hash()`, so the cache survives a restart. At ~600
SEC calls of minutes each, that deduplication is a real saving.

*Gene-major flat vector.* `[b | g | s | d_g | d_s]`, so uniform crossover mixes
gene types across groups and the `b` mask stays contiguous.

**Measured search space:** L = 6, 3 gradient operators, 6 intensity levels
→ **2,176,782,336 genomes** (`2 x 3 x 6` per group, to the 6th power). Rising to
`2160^6 ≈ 1.0 x 10^20` once all 11 operators are ported.

**Tests:** 41 new, 212 total, all passing.

---

## Phase 5b — Smoothing channel + selectable-ID correction

**Decisions confirmed**

* **Group-major ordering** confirmed by the supervisor; already implemented.
  Family-major is explicitly rejected.
* The chromosome is **dual-channel**, so the SEC must not be entered with zero
  smoothing operators.

**Built**

* `operators/smoothing.py` — `WeightNoise` (WNOISE): isotropic Gaussian noise
  added to the parameters of the selected layer group only. No data, no
  gradients, no extra training, so it is cheap enough to run inside the SEC.
  Deterministic via `derive_seed(seed, "WNOISE", group_name)`; noise is drawn on
  CPU and moved to the parameter's device, because CUDA generators do not
  reproduce CPU draws.
* Sigma values fixed per supervisor decision: `0.0005 / 0.001 / 0.005 / 0.01 /
  0.02` for levels 1–5.

**Bug found and fixed while doing it.** `ChromosomeBounds` stored operator
*counts* and assumed implemented operators occupied IDs `0..n-1`. WNOISE is
smoothing ID **4** (IDs 0–3 are declared but unported), so a smoothing gene
value of `0` would have resolved to `L1_SPARSE` — an unimplemented operator —
and failed partway through an SEC evaluation. Bounds now carry explicit
**selectable-ID tuples** (`gradient_operator_ids=(0,1,2)`,
`smoothing_operator_ids=(4,)`) and genes index into them. This also keeps
lookup-table IDs stable as operators are ported, so decoded strategies recorded
in earlier results stay interpretable.

Buffers are deliberately untouched: BatchNorm `running_mean`/`running_var`
describe the data distribution rather than learned weights, so perturbing them
would inject damage the chromosome does not express.

**Search space** grew from 2,176,782,336 to **101,559,956,668,416** genomes
(`2 x 3 x 6 x 1 x 6 = 216` per group, to the 6th power).

**Tests:** 26 new (238 total), all passing.

---

## Phase 5c — Operator source verification and provenance correction

**Why.** Supervisor decision #7 was to *find/download the source code* of the
existing unlearning operators and use those in the lookup table. That step had
been skipped: GA, FT and RL were written from the method definitions, and their
docstrings then overstated this as *"ported from the reference
implementations"*. Only GitHub directory listings had been fetched, never a
method body.

**Done**

* Downloaded 11 reference files to `reference_external/Unlearn-Saliency/`
  (gitignored): `GA.py`, `FT.py`, `RL.py`, `impl.py`, `__init__.py`,
  `boundary_sh.py`, `boundary_ex.py`, `Wfisher.py`, `fisher.py`, `FT_prune.py`,
  `retrain.py`.
* Read `GA.py`, `FT.py`, `RL.py`, `impl.py`, `__init__.py` in full and compared
  each against our implementation.
* Created `docs/operator_source_inventory.md` — the full provenance table,
  covering implemented, pending and not-yet-planned operators (NegGrad+, SCRUB,
  EWC, label smoothing, dropout).
* Replaced `source:` with `reference:` + `provenance:` in
  `configs/operators/lookup.yaml`, and corrected the wording in
  `operators/gradient.py`, `operators/smoothing.py`, `operators/__init__.py`
  and `README.md`.

**Verification outcome**

| Operator | Result |
|---|---|
| GA | **faithful** — loss, data source and labels identical |
| FT | **faithful** — matches the `with_l1=False` path |
| RL | **one real error found and corrected** |

**The RL error.** The reference performs *two* passes per epoch: the forget set
with random labels, then the retain set with true labels. Our version used the
forget set only, which made RL behave like a bounded variant of GA rather than
RL. The operator's own `requires = ("forget", "retain")` already contradicted
its code — an internal inconsistency no test caught, because none asserted which
loaders an operator actually used. `GradientOperatorBase` now supports ordered
multiple `data_sources`, and there are tests on the declarations themselves.

**A deliberate non-"fix".** The reference draws random labels uniformly over all
`C` classes, so ~1/C coincide with the true label. Our version had "improved"
this by guaranteeing a wrong label. That is a deviation from published
behaviour, so the default now matches the reference; the stricter variant
survives as `RandomLabel(guarantee_wrong=True)`, off by default.

**Recorded simplifications** (all three operators, to appear in the methodology
chapter): group-scoped optimiser instead of whole-network; plain SGD instead of
SGD+momentum+weight-decay (momentum would carry update history across the group
boundary between successive operators in one chromosome); constant lr over 1-3
epochs instead of `MultiStepLR` + warm-up; SalUn masking modelled as a separate
smoothing operator rather than threaded through every gradient operator.

**Tests:** 6 new provenance/declaration tests, RL tests rewritten. 244 total,
all passing.

---

## Phase 6 — SEC

**Built:** `evaluation/metrics.py`, `evaluation/privacy.py`, `evaluation/sec.py`,
`configs/evaluation/sec_debug.yaml`, `experiments/run_single_sec.py`, and
`forget_subset_size` / `mia_nonmember_size` support in `data/datasets.py`.

**Three bugs found by running it, not by reasoning about it**

1. **Non-deterministic objectives.** Evaluating the same chromosome twice gave
   `obj3` values differing by ~1e-3. Each `DataLoader` holds one seeded
   generator and **every new iteration advances it**, so the second evaluation
   shuffled `D_f` differently, GA landed on slightly different weights, and the
   MIA AUC moved. `obj1`/`obj2` rounded to the same value, which is what made it
   easy to miss. Fixed by rewinding every loader's generator at the start of
   each evaluation; guarded by two tests, one on the objectives and a stronger
   one on the unlearned weights themselves.

2. **`obj2` was biased against a full-set reference.** `original_test_acc` was
   read from the checkpoint metadata (0.9479, full 10 000 test images) but
   `test_acc` was measured on a 1024-sample subset that scored 0.9502. The
   difference is subset noise, but it clamped `obj2` to 0 and would have hidden
   genuine utility loss. The SEC now measures its own baseline on the pristine
   model over the **same subsets** the objectives use.

3. **Windows dataloader workers dominated runtime.** With `num_workers=2` a
   single evaluation took 103 s, almost all of it spawning worker processes per
   loader iteration for a few hundred samples. `sec.num_workers: 0` cut it to
   **~3 s**.

**Design points**

* `D_T` is **partitioned**: the utility subset and the MIA non-member subset are
  disjoint by construction, so `f2` and `f3` never share a sample. Requesting
  the whole test set for utility raises rather than silently coupling them.
* A failed or diverged chromosome returns `status="failed"` with penalty
  objectives `(1.0, 1.0, 1.0)` — worst-case in every dimension, so it is
  dominated by any valid solution but is still a rankable point rather than a
  crash.
* `obj3 = 2 * |AUC - 0.5|` is symmetric on purpose: an AUC far *below* 0.5 is
  also a leak (the Streisand effect — over-aggressive unlearning makes `D_f`
  identifiable by how unusually badly it is fitted).
* Both MIA score types (`neg_loss`, `confidence`) are always computed and
  reported; the forward pass already happened, so the pair is free.

**Measured (debug subsets: |D_f| 512, |D_r| 1024, |D_T| 1024, 512 non-members,
`batch_cap` 8)**

| chromosome | obj1 | obj2 | obj3 | MIA AUC | runtime |
|---|---|---|---|---|---|
| identity | 1.0000 | 0.0000 | 0.1908 | 0.5954 | 3.0 s |
| GA[LOW] on layer4 | 1.0000 | 0.0000 | 0.1856 | 0.5928 | 4.1 s |
| WNOISE[MEDIUM] on fc | 1.0000 | 0.0000 | 0.1918 | 0.5959 | 3.2 s |

Full-loader identity (5000/5000/5000/5000): `forget_acc` 1.0000, `test_acc`
0.9478, `retain_acc` 1.0000, obj3 0.1699, 23.3 s.

**Open issue for Phase 7 — the intensity levels are too weak.** GA at LOW moved
`forget_acc` not at all (1.0000 → 1.0000) and `obj3` by 0.005. The provisional
learning rates in `configs/operators/lookup.yaml` were never calibrated; with
`batch_cap: 8` a LOW-intensity GA takes 8 steps at lr 1e-4 on one layer group,
which is far too little to unlearn anything. Before a population run, sweep each
operator alone across all five levels and rescale so the levels span from "no
measurable effect" to "utility destroyed". Otherwise most of the search space is
indistinguishable from the identity chromosome and NSGA-II has no gradient to
follow.

**Tests:** 71 new (316 total), all passing.

---

## Phase 6b — Operator intensity calibration

**116 SEC calls** (96 sweep + 20 verification), ~7 minutes, zero failures, zero
NaN. Full write-up in `docs/intensity_calibration.md`.

**The finding that drove everything.** The original model has ≈ zero loss on
both `D_f` (0.0009) and `D_r` (0.0010), so cross-entropy gradients are ≈ 0 and
**every loss-based operator is gradient-starved on an untouched model**. GA and
FT barely move the weights until the learning rate is large enough that a single
step overshoots and destroys the network — GA does nothing at lr 0.4 and
collapses the model at lr 0.5. There is almost no middle.

This is a property of unlearning a fully-memorised model, not a defect, and it
has two consequences worth carrying into the dissertation:

* it explains why RL and WNOISE behave well — RL's random labels are *wrong*, so
  its loss is high and its gradient healthy; WNOISE bypasses gradients entirely;
* it gives **sequencing within a chromosome** real meaning: GA and FT are inert
  on a pristine group but should bite after another operator has perturbed it.
  That is a mechanism MED-US can discover and a layer-uniform baseline cannot.

**Calibrated ladders applied** to `configs/operators/lookup.yaml`, replacing the
untested provisional values. RL is now strictly monotone in both objectives
across five levels; WNOISE spans `test_acc` 0.95 → 0.50; GA's levels 4-5 are
deliberately destructive Pareto endpoints. Old WNOISE level 5 (σ 0.02) turned
out to collapse `layer4` to chance and was removed.

**Open decision blocking full use of the `s` gene.** Absolute WNOISE sigma does
not transfer across layer groups: σ 0.0175 nearly destroys `layer4`, while σ 0.5
on `fc` still leaves `test_acc` at 0.88 — 30× the top of the ladder and barely
felt. Any single absolute ladder is either destructive on one group or inert on
another. Recommended fix is relative noise, `theta += eps * sigma * std(theta)`,
which is a change to the operator's *semantics* and so is flagged rather than
applied.

**Provenance:** "MED-US calibrated values, source-informed but empirically
adjusted on the SEC debug subset." The searched range follows AMUN's reported
`[1e-6, 1e-1]` band; the selected values are ours and were measured.

**Validity conditions:** the ladder holds only for `batch_cap: 8` (which
truncates every operator epoch and so partly substitutes for `epochs`) and was
calibrated on `layer4`.

**Tests:** 13 new (329 total). The ladder is pinned value-for-value, no level may
sit at a measured collapse threshold, and GA's epoch count is capped
independently of its learning rate.

---

## Phase 6c — Relative WNOISE

**Change.** `theta += eps * sigma * std(theta)`, with `std` computed per
parameter tensor. `sigma` is now dimensionless — "perturb each weight by
`sigma` standard deviations of its own tensor" — so one value means a
comparable perturbation in every layer group.

**Why.** Absolute noise could not function as a layer-wise gene: `sigma` 0.0175
nearly destroyed `layer4` while `sigma` 0.5 (30x larger) left `fc` at
`test_acc` 0.88. The same gene value meant something different in every
position, which defeats the point of a per-group encoding.

**Result — it worked between the convolutional groups.** 54 SEC calls over
`sigma` in [0.01, 3.0] x {`layer4`, `layer2`, `fc`}:

| sigma | `layer4` f_acc | `layer2` f_acc | `fc` f_acc |
|---|---|---|---|
| 0.75 | 1.0000 | 0.9512 | 1.0000 |
| 1.00 | 1.0000 | 0.5508 | 1.0000 |
| 1.50 | 0.9727 | 0.1309 | 1.0000 |
| 2.00 | 0.5117 | 0.0996 | 1.0000 |

The `layer4`/`layer2` mismatch fell from **>30x to ~1.7x**. `fc` stays inert at
every sigma up to 3.0 — not a scaling artefact: the trained model is so
confident (loss on `D_f` 0.0009) that the correct-class logit survives noise of
several times the classifier's own weight spread. Perturbing the final linear
layer alone cannot induce forgetting, which means **WNOISE on `fc` is
effectively a no-op gene**. Worth stating in the dissertation rather than
leaving a reader to infer it from a flat Pareto contribution.

**Calibrated ladder:** sigma = 0.5 / 0.75 / 1.0 / 1.5 / 2.0. It spans the
*union* of the groups' useful ranges rather than optimising either -- `layer2`
is graded at levels 1-3, `layer4` at levels 3-5. That is correct because `d_s`
is a per-group vector: one chromosome can use level 2 on `layer2` and level 5 on
`layer4`. A single ladder graded for every group simultaneously is not
achievable and not required.

**Implementation detail.** `std` uses `unbiased=False` so a single-element
tensor gives 0 rather than `nan`; tensors with zero or non-finite std are
skipped and counted. A test initially asserted that `fill_(0.3)` would be
skipped -- it is not, because fp32 accumulation leaves std ~1e-8, and the
correct behaviour there is to perturb *proportionally* (i.e. negligibly) rather
than skip. The test was wrong, not the operator.

**Provenance:** MED-US relative WeightNoise, empirically calibrated. No external
reference implementation exists for this operator and none is claimed.

**Tests:** 5 new (334 total), all passing. Checkpoint SHA-256 unchanged.

---

## Phase 6d (Wave 1) — Boundary Shrink and L1-Sparse

Operator library grew from 3+1 to **4 gradient + 2 smoothing**. Target agreed
with the supervisor is 5+5, with FT counted as a core gradient operator and AMUN
demoted to an optional G6.

**Built**

* `operators/gradient.py::BoundaryShrink` — FGSM-derived nearest-wrong labels
  from a frozen model copy.
* `operators/smoothing.py::L1Sparse` — FT plus an L1 penalty on the active
  group's weights.
* `GradientOperatorBase` gained `prepare()` / `cleanup()` hooks and exposes
  `self._group_parameters`; `OperatorContext` carries the normalisation
  statistics.

**Boundary Shrink — the normalisation trap.** The reference clamps to `[0, 1]`
and discretises to 8-bit, which is only meaningful for raw pixels; its pipeline
feeds unnormalised images and ours does not. Applying those steps to a
normalised tensor would clamp away real image content. The implementation
denormalises → perturbs → clamps → discretises → renormalises. The FGSM *sign*
needs no conversion: normalisation divides by a positive per-channel std, so
`sign(dL/dx_pixel) == sign(dL/dx_norm)`. The old provisional `fgsm_eps` of
0.5–8.0 was on entirely the wrong scale (the reference hard-codes 0.1 in pixel
units) and would have saturated the clamp.

BS bites ~40x earlier than GA (lr 0.01 vs 0.4), for the same reason RL does: its
labels are *wrong*, so the loss is high and the gradient healthy.

**L1-Sparse — a claim of mine that was wrong.** The first draft said restricting
the penalty to the active group prevents frozen groups from being shrunk. It
does not: `d/d(theta_group)` of the whole-model L1 is `sign(theta_group)`, the
same as the group-only L1, and other groups are frozen anyway. Both scopes give
**bit-identical** updates — verified, max abs difference 0.0. The restriction is
still correct, but for different reasons: it keeps the reported loss meaningful
(a whole-model penalty adds a large constant dominated by frozen groups) and
norms 8.4M rather than 11.2M parameters.

Also established: L1-Sparse's "collapse" above alpha 0.01 is **overshoot**, not
over-sparsification. The L1 gradient is `alpha * sign(theta)`, a constant
magnitude, so each step moves every weight by `lr * alpha` regardless of size;
once that exceeds the weights' own scale they are driven past zero and
oscillate, and the L1 norm *grows*.

**Gene values shifted.** Adding L1-Sparse at lookup ID 0 moved WNOISE's gene
from 0 to 1. Eight tests failed immediately, which is precisely what the
selectable-ID indirection introduced in Phase 5b exists to guarantee. All
hardcoded gene values in tests and scripts were replaced with
`bounds.smoothing_operator_ids.index(lookup_id)`.

**Calibration** (51 SEC calls, zero failures):

| | Level 1 | 3 | 5 |
|---|---|---|---|
| BS (lr, eps 0.1) | 0.005 | 0.01 | 0.03 |
| L1-Sparse (alpha, lr 0.1) | 0.001 | 0.003 | 0.007 |

Both monotone in `forget_acc` and `test_acc` on `layer4` **and** `layer2`.
L1-Sparse is gentler on `layer2` than `layer4` — the opposite ordering to
WNOISE, so the two smoothing operators genuinely cover different sensitivities.

**SEC behaviour.** BS[MEDIUM] on `layer4` returns
`obj1 0.7812 / obj2 0.2600 / obj3 0.1495`; L1-Sparse[MEDIUM] returns
`0.9980 / 0.0092 / 0.1452`. These are the **first chromosomes to move all three
objectives at once** — every previously calibrated operator left `obj1` at 1.0
and `obj2` at 0 at its middle levels. The search now has a real trade-off
surface to explore.

**Tests:** 25 new (354 total), all passing. Checkpoint SHA-256 unchanged.

---

## Phase 6d (Wave 2) — NegGrad+, SalUn, Wfisher

Library reached **5 gradient + 4 smoothing** operators (target 5 + 5).

**Sources newly downloaded and read:** `kairanzhao/RUM` →
`unlearn/neggrad.py`, and `Ali-E/AMUN` → `generate_mask.py`. Wfisher was
already on disk from Phase 5c.

**NegGrad+** — the reference confirms it is a *joint* loss,
`alpha * CE(retain) - (1 - alpha) * CE(forget)`, with **one** backward and
**one** optimiser step per iteration, zipping the retain loader against
`cycle(forget)`. This is not GA-then-FT: a single step along
`alpha*g_r - (1-alpha)*g_f` lets the two components cancel where the objectives
conflict, which sequential steps cannot do. `GradientOperatorBase` gained a
`joint_sources` / `compute_joint_loss` path for it.

**SalUn** — implemented as a documented **structural adaptation**: the reference
threads a mask *into* each gradient operator, MED-US applies it once afterwards
against a snapshot the SEC takes before the group is first touched. Behaves
*inversely* to every other operator: a lower `mask_ratio` reverts more
coordinates, so it trades forgetting back for utility. That makes it the only
operator that can move *up* the Pareto front, which is useful, but "higher
level" means "stronger restriction", not "more forgetting".

**Wfisher** — direct-write influence update. Two honest approximations: scope
restricted to the layer group, and the WoodFisher recursion run **batched and
`batch_cap`-bounded** rather than the reference's up-to-1000 single-sample
backward passes. The latter is a genuine coarsening, not a reformulation, and is
recorded as such.

**Calibration** (60 SEC calls, zero failures):

| | L1 | L3 | L5 |
|---|---|---|---|
| NegGrad+ (alpha, lr) | 0.5, 0.3 | 0.9, 1.0 | 0.5, 1.0 |
| SalUn (mask_ratio) | 0.9 | 0.5 | 0.1 |
| Wfisher (alpha) | 10 | 50 | 85 |

**Wfisher is the best-behaved operator in the library** — strictly monotone in
both objectives on `layer4` *and* `layer2`, spanning test accuracy 0.95 to 0.39
with no cliff, at the cost of two batched passes and no fine-tuning loop.

**Two findings worth carrying forward**

* **NegGrad+ is completely inert on `layer2`** (all five levels leave
  `forget_acc` at 1.0000). Its ladder is `layer4`-specific, mirroring
  WNOISE-on-`fc`. Two operators now carry no information in at least one gene
  position — a well-formed Pareto front should show the search learning to avoid
  those combinations.
* NegGrad+'s response is **locally non-monotone** in alpha (0.85 → 0.8535,
  0.8 → 0.9707, 0.7 → 0.5645), exactly the instability predicted from GA and FT
  being gradient-starved. The ladder uses only points monotone in sequence, and
  the instability is reported rather than smoothed over.

**Gene values shifted again** — NegGrad+ at lookup ID 6 and SalUn/Wfisher at 1/2
moved the selectable tuples to `(0,1,2,3,6)` and `(0,1,2,4)`. Seven tests failed
immediately and were corrected; the indirection continues to earn its keep.

**Tests:** 31 new (385 total), all passing. Checkpoint SHA-256 unchanged.

---

## Phase 6e — Atomicity cleanup: methods out, atomic operators in

**Supervisor decision.** The lookup table may contain only **atomic / basic
layer-wise operators** as selectable entries. Full methods (AMUN, SCRUB, Fisher
Forgetting, Boundary Expand, the full Fine-Tuning method, the full SalUn method,
composite RL, and any influence / distillation / Bayesian / certified method) are
**baseline / reference only**.

Full audit: [`operator_method_audit.md`](operator_method_audit.md).

### Audit outcome

| Verdict | Entries |
|---|---|
| Atomic, unchanged | `GA`, `FT`, `BS`, `NEGGRAD_PLUS`, `WNOISE` |
| Atomic action extracted from a method | `SALUN`, `WFISHER` (already), `RL_FORGET`, `L1_SHRINK`, `EWC_PB` (new) |
| **Composite → demoted** | `RL` (forget pass + retain pass), `L1_SPARSE` (retain CE + L1 penalty) |
| Full methods, unchanged | `BE`, `AMUN`, `FF` |

`BS` and `NEGGRAD_PLUS` were the two judgement calls and both **pass**: `BS`'s
frozen copy generates target labels and is never updated (explicitly permitted),
and `NEGGRAD_PLUS` reads two loaders but performs **one loss, one backward, one
step** — a single action, not a composition.

### Library: 5 + 5, all atomic

| Gene | Gradient (`g`) | Smoothing (`s`) |
|---|---|---|
| 0 | `GA` — Gradient Ascent Forget Update | `SALUN` — Saliency-Masked Restore Update |
| 1 | `FT` — Gradient Descent Retain Update | `WFISHER` — WoodFisher-Weighted Direct Update |
| 2 | `BS` — Boundary-Label Forget Update | `WNOISE` — Relative Weight Noise |
| 3 | `NEGGRAD_PLUS` — Joint Ascent–Descent Update | `L1_SHRINK` — L1 Shrinkage Update |
| 4 | `RL_FORGET` — Random-Label Forget Update | `EWC_PB` — Fisher-Weighted Pull-Back Update |

### No IDs were renumbered

Demoted entries keep their original lookup IDs; replacements were appended
(`gradient/7`, `smoothing/5`, `smoothing/6`). Selectable IDs moved from
`(0,1,2,3,6)` / `(0,1,2,4)` to `(0,1,3,6,7)` / `(1,2,4,5,6)`, which changes what
each **gene value** means. The explicit old→new mapping is in the audit document.
Nothing recorded is invalidated: no population search has run, and SEC result
files record the stable lookup ID and operator name, not the gene value.

Selectability is now a lookup-table field (`selectable:`) read by
`registry.selectable_operator_ids()`, the only source `ChromosomeBounds` builds
from. It raises if an entry is marked selectable without an implementation.

### The measurement that justifies the rule

Composite `RL` and atomic `RL_FORGET` differ only by the retain pass. On
`layer4`, at `lr = 0.1`: `RL` gives `forget_acc 0.9902 / test_acc 0.9248`;
`RL_FORGET` gives `0.0254 / 0.0439`. The retain pass was repairing collateral
damage every epoch — one gene value was buying a forgetting action **and** a
hidden utility repair that the search could not separate or dose. The usable
range moved down ~10× and the ladder was rebuilt from scratch.

`L1_SPARSE`'s Phase 6d "collapse" at high α was also re-diagnosed: it was
**overshoot**, a `−lr·α·sign(θ)` step driving weights past zero and flipping
their sign each step. The atomic replacement is the penalty's proximal operator,
which clamps at zero and cannot flip a sign.

### Recalibrated (only where behaviour changed)

79 SEC calls, **zero failures, zero NaN**. `RL_FORGET`, `L1_SHRINK` and `EWC_PB`
calibrated from scratch; all seven unchanged operators keep their ladders.
All three are strictly monotone on both `layer4` and `layer2`. Details in
[`intensity_calibration.md`](intensity_calibration.md).

### Direction warning for the dissertation

`SALUN` and `EWC_PB` are **damage limiters**: rising intensity means *less*
forgetting and *more* retained utility. Level 5 is "strongest protection", not
"most forgetting". They weight by opposite quantities — forget-saliency versus
retain-Fisher — and both are no-ops without a preceding gradient action on the
same group, which they report explicitly rather than skipping silently.

---

## Phase 7 — NSGA-II smoke test

Full write-up: [`phase7_nsga2_smoke.md`](phase7_nsga2_smoke.md).

Plumbing only, and labelled as such everywhere: 8 individuals x 2 generations
cannot say anything about the Pareto front. Built
`src/medus/evolutionary/{nsga2,population}.py` (NSGA-II written from scratch —
the genome is integer-coded with per-gene bounds, so SBX/polynomial mutation do
not apply), `configs/search/nsga2_smoke.yaml`, `experiments/run_nsga2_smoke.py`
and 27 unit tests on synthetic objectives.

**23 evaluations + 1 cache hit, 23 successes, 0 failures, 0 NaN.** All eleven
checks passed, including: gene indices resolve to `(0,1,3,6,7)` / `(1,2,4,5,6)`;
no non-selectable method reachable *or* executed; identity reproduces the
baseline exactly (`obj1 = 1.0`, `obj2 = 0.0`); checkpoint unchanged. All ten
selectable operators were exercised. Objective ranges: `obj1` 0.0156–1.0000,
`obj2` 0.0000–0.9784, `obj3` 0.0027–0.1628. Mean 6.88 s per individual
(range 2.99–15.85 s).

Four things to settle before scaling: the 5x runtime spread between individuals
makes a mean-based budget unreliable; the whole 8-individual population is a
single front, so rank does no work at this size; cache hit rate is near zero
early and should be measured rather than assumed; `obj2` is exactly 0 for
several individuals, collapsing its crowding range (guarded and tested).

Full NSGA-II search **not** started.

---

## Phase 7 (pilot) — NSGA-II 20 x 5

Full write-up: [`phase7_nsga2_pilot.md`](phase7_nsga2_pilot.md).

**120 slots = 100 evaluated + 20 cached (16.7%). 100 successes, 0 failures,
0 NaN.** 13.6 min wall clock, mean 8.17 s/individual (2.63-16.60 s). All eleven
checks passed; checkpoint unchanged. Every operator was selected at least 28
times, so none is dead.

**The finding: the objective space is degenerate.** Across all 120 evaluations
`corr(obj1, obj2) = -0.9992`, and `obj1 + obj2 = 0.992 +/- 0.017` for 100% of
individuals — i.e. `forget_acc ~= test_acc / 0.9502`. Nothing in the library
forgets `D_f` selectively: destroying the fit to `D_f` destroys general accuracy
by the same amount. That single fact explains zero balanced candidates (the
filter needs `obj1 + obj2 < 0.8`; the minimum observed is 0.955), the collapse to
one Pareto front from generation 1 (every point on a monotone 1-D curve is
non-dominated), and `corr(obj1, obj3) = 0.83`.

The search is working correctly — it traced the available curve end to end. The
cause is the setup: `D_f` is a random instance-level split, statistically
identical to `D_r`, both memorised to ~0.001 loss, so no layer-scoped
perturbation can separate them.

**Correction to the smoke-test note:** I predicted there that the single-front
collapse was a small-population artefact and that 20 individuals would fix it.
It did not. Population size was never the relevant variable.

**Recommendation: do not scale to 20 x 30 yet.** A longer run would trace the
same line more finely at 6x the cost. Settle first: (1) train the
retrained-without-`D_f` reference and check whether the gold standard also sits
at `forget_acc ~= test_acc` — if so, `obj1` must be redefined as the *gap to the
retrained model*; (2) raise `batch_cap` so `FT`/`NEGGRAD_PLUS` can actually
repair; (3) only then choose the population size.

Compute is not the constraint: 20 x 30 projects to ~84 min at the mean,
~172 min worst case.

---

## Phase 8 — Full NSGA-II search *(next)*

Not started. Planned: population 20 x 30 generations = 600 SEC calls against the
same atomic library, with the cost controls above decided first.

---

### Objective naming — important

**Objective naming — important.** For the identity chromosome the model is
unchanged, so `forget_acc = 1.0000`. That is the **worst** forgetting state, not
a good one: the model still fully remembers `D_f`. Naming to use throughout:

| name | identity value | meaning |
|---|---|---|
| `obj1` = `forget_acc` | 1.0000 | NSGA-II **minimisation** objective |
| `forgetting_score` = `1 - forget_acc` | 0.0000 | human-readable, higher is better |
| `forget_loss` | ~0.0010 | logged alongside |

Never describe the identity chromosome as "good forgetting" — it is the
baseline/worst forgetting state.

Planned: `evaluation/metrics.py` (UA/RA/TA by forward pass),
`evaluation/privacy.py` (pluggable `mia_auc`), and `evaluation/sec.py` — clone
`M_original`, execute the decoded strategy, evaluate, return `(f1, f2, f3)` with
`forget_loss` and `forgetting_score` logged alongside. First correctness check:
the identity chromosome must reproduce the original model's objectives exactly
(`f1 = 1.0000`, `f2` from TA `0.9472`).
