# MED-US: Multi-Objective Evolutionary Design of Unlearning Strategies

MSc Computer Science with AI dissertation, University of Nottingham.

MED-US searches for **layer-wise instance-level machine unlearning strategies**
using a multi-objective evolutionary algorithm (NSGA-II). Rather than applying a
single unlearning method uniformly to a whole network, MED-US treats *which
operator to apply, to which layer group, at what intensity* as a decision
variable and searches the resulting space against three competing objectives.

The experimental architecture follows the AMUN paper (Ebrahimpour-Boroojeny et
al., *Not All Wrong is Bad: Using Adversarial Examples for Unlearning*,
ICML 2025).

---

## Problem setup

Given a model trained on a dataset `D`, an instance-level split gives:

| Set | Meaning |
|-----|---------|
| `D_f` | **forget set** — a random subset of *training instances* to be unlearned |
| `D_r` | **retain set** — `D \ D_f` |
| `D_T` | **test set** — held-out data, used for utility and for the MIA |

This is *instance* unlearning: `D_f` is a random subset of samples, **not** an
entire class.

## The chromosome

A candidate unlearning strategy is encoded as

```
x = (b, g, s, d_g, d_s)
```

where every component is an **integer vector of length `L`**, the number of
layer groups in the model (`L = 6` in the first implementation).

| Gene | Meaning | Range |
|------|---------|-------|
| `b_i`   | is layer group `i` active? | `{0, 1}` |
| `g_i`   | which gradient operator to use on group `i` | operator ID |
| `s_i`   | which smoothing operator to use on group `i` | operator ID |
| `d_g,i` | intensity of the gradient operator | `0..5` (ordinal) |
| `d_s,i` | intensity of the smoothing operator | `0..5` (ordinal) |

Intensities are **ordinal levels, not continuous values**:

| Level | 0 | 1 | 2 | 3 | 4 | 5 |
|-------|---|---|---|---|---|---|
| Meaning | OFF | Very Low | Low | Medium | High | Very High |

Each level is mapped to concrete hyperparameters (learning rate, unlearning
epochs, mask ratio, noise σ, penalty strength) through the lookup table in
[`configs/operators/lookup.yaml`](configs/operators/lookup.yaml).

### Decoding rules

For each layer group `i`:

* `b_i = 0` → the group is **frozen/inactive**; `g_i`, `s_i`, `d_g,i`, `d_s,i` are ignored.
* `b_i = 1` and `d_g,i > 0` → apply gradient operator `g_i` at intensity `d_g,i`.
* `b_i = 1` and `d_s,i > 0` → apply smoothing operator `s_i` at intensity `d_s,i`.
* Execution order is fixed: **gradient first, then smoothing**.
* `d_g,i = 0` skips the gradient step; `d_s,i = 0` skips the smoothing step.

### Layer groups (`L = 6`)

| `i` | ResNet-18 | VGG19 |
|-----|-----------|-------|
| 0 | `stem` (conv1 + bn1) | features block 1 |
| 1 | `layer1` | features block 2 |
| 2 | `layer2` | features block 3 |
| 3 | `layer3` | features block 4 |
| 4 | `layer4` | features block 5 |
| 5 | `fc` | classifier |

## Objectives

All three are **minimised**, and all are computed by **forward passes only**
after the strategy has been executed.

| | Objective | Definition |
|---|-----------|------------|
| `f1` | forgetting efficacy | `forget_acc = accuracy(M_unlearned, D_f)` — lower is better |
| `f2` | utility preservation | utility lost on `D_r` / `D_T` |
| `f3` | privacy leakage | `\|MIA AUC − 0.5\|` — 0 means the attack is at chance |

`f1` deliberately does **not** require a retrained reference model inside the
search loop — that would cost a second 200-epoch run and is reserved for the
final AMUN-style *Average Gap to Retraining* comparison. `forget_loss` and
`forgetting_score = 1 − forget_acc` are logged alongside for reporting.

`f3` uses the cheap AMUN-style logit/loss-based MIA during the search. Full RMIA
(≈128 shadow models) is far too expensive per chromosome on a 4 GB GPU and is
reserved as an **optional post-hoc validation of the final Pareto front**. The
privacy module is pluggable, so swapping the back-end does not change the SEC
interface.

## Operator lookup table

**The atomicity rule.** A *selectable* operator is a single atomic layer-wise
action: one loss and one update loop, or one direct parameter write. Published
**methods** — which compose several atomic actions or wrap one in a whole
training procedure — are baseline/reference material and can never appear in a
chromosome. The full audit is in
[`docs/operator_method_audit.md`](docs/operator_method_audit.md).

### Selectable library — 5 gradient + 5 smoothing ✅ target met

| Gene | ID | Gradient operator | Single atomic action | Provenance |
|---|---|---|---|---|
| 0 | 0 | **GA** — Gradient Ascent Forget Update | one update loop on `D_f` descending `-CE` | verified against `GA.py` |
| 1 | 1 | **FT** — Gradient Descent Retain Update | one update loop on `D_r` descending `CE` | verified against `FT.py::FT_iter` |
| 2 | 3 | **BS** — Boundary-Label Forget Update | one update loop on `D_f` towards FGSM nearest-wrong labels | verified against `boundary_sh.py` |
| 3 | 6 | **NEGGRAD_PLUS** — Joint Ascent–Descent Update | one combined loss, **one** backward | verified against `neggrad.py` |
| 4 | 7 | **RL_FORGET** — Random-Label Forget Update | one update loop on `D_f` with random labels | atomic half of `RL.py::RL` |

| Gene | ID | Smoothing operator | Single atomic action | Provenance |
|---|---|---|---|---|
| 0 | 1 | **SALUN** — Saliency-Masked Restore Update | one masked parameter write | atomic action of SalUn |
| 1 | 2 | **WFISHER** — WoodFisher-Weighted Direct Update | one second-order influence write | verified against `Wfisher.py` |
| 2 | 4 | **WNOISE** — Relative Weight Noise | one relative noise write | MED-US original |
| 3 | 5 | **L1_SHRINK** — L1 Shrinkage Update | one soft-thresholding write | proximal L1 step, closed form |
| 4 | 6 | **EWC_PB** — Fisher-Weighted Pull-Back Update | one Fisher-weighted pull-back write | single step of the EWC penalty |

### Not selectable — baseline / reference only

| ID | Entry | Why |
|---|---|---|
| g2 | RL — random labels **+ retain pass** | composite: two atomic actions. Implemented and runnable as a published baseline. |
| g4 | BE — Boundary Expand | multi-stage method (widens the classifier, trains, removes) |
| g5 | AMUN — adversarial fine-tuning | full pipeline (PGD-L2 generation + fine-tuning) |
| s0 | ℓ1-sparse — retain CE **+ L1 penalty** | composite: a gradient-descent step hidden inside the smoothing channel. Runnable as a baseline. |
| s3 | FF — Fisher Forgetting | full-model method; its atomic content is covered by `WFISHER` and `EWC_PB` |

Also out of scope entirely: SCRUB and every other teacher–student method, and any
influence / distillation / Bayesian / certified method. `NEGGRAD_PLUS` is the
extracted NegGrad+ **update**, not SCRUB.

⚠️ **Gene values are not lookup IDs.** Selectable IDs are non-contiguous —
gradient `(0,1,3,6,7)`, smoothing `(1,2,4,5,6)` — because the gaps hold both
unported entries and demoted composite methods. `ChromosomeBounds` carries
explicit selectable-ID tuples and genes index *into* them. Never hardcode a gene
value; use `bounds.smoothing_operator_ids.index(lookup_id)`.

Every operator has intensity levels **0–5**, where `0 = OFF` is a verified no-op
that never indexes the lookup table.

### Provenance

Three distinct claims are made, and they are not interchangeable:

* `reimplemented-verified` — written from the method definition, then checked
  line-by-line against the published reference source, downloaded to
  `reference_external/` (gitignored) and read. **Not ports:** no reference method
  body is copied, and the reference operators act on the whole network through
  one global optimiser whereas MED-US confines each to a single layer group.
* `adapted-atomic` — the **single atomic action** was extracted from a larger
  method. The method itself is not what the entry runs (`RL_FORGET`, `SALUN`,
  `L1_SHRINK`, `EWC_PB`).
* `original` — no external source (`WNOISE`).

Every source file opened, every comparison, and every recorded deviation —
including the RL correction found during verification — is documented in
[`docs/operator_source_inventory.md`](docs/operator_source_inventory.md), along
with source-code links for every pending candidate operator and two citation
corrections.

## Implementation philosophy

Deliberately incremental — **the SEC must work perfectly for one chromosome
before anything is scaled up**:

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | Research + repository inspection | ✅ done |
| 2 | Scaffold, pinned environment, seeding, device check | ✅ done |
| 3 | CIFAR-10 data, `D_f`/`D_r`/`D_T` split, ResNet-18, VGG19, checkpoints | ✅ done |
| 3b | Original model trained — **94.72% test acc**, 100% on `D_f` | ✅ done |
| 4 | Unlearning operators (GA, FT, RL) | ✅ done |
| 5 | Chromosome encoding + decoder | ✅ done |
| 5b | Smoothing channel opened — WNOISE operator | ✅ done |
| 5c | Operator source verification + provenance correction | ✅ done |
| 6 | **SEC** — evaluate one chromosome → `(f1, f2, f3)` | ✅ done |
| 6b | Operator intensity calibration | ✅ done |
| 6c | Relative WNOISE + recalibration | ✅ done |
| 6d | Wave 1 operator expansion — Boundary Shrink, L1-Sparse | ✅ done |
| 6d | Wave 2 operator expansion — NegGrad+, SalUn, Wfisher | ✅ done |
| 6e | Atomicity cleanup — methods demoted, atomic 5+5 library | ✅ done |
| 7 | Population evaluation with caching | ⬜ next |
| 7 | NSGA-II smoke test (8 x 2, plumbing only) | ✅ done |
| 7 | NSGA-II pilot (20 x 5) | ✅ done |
| 8 | Full NSGA-II search | ⬜ |
| 9 | Scale-up: VGG19, then Tiny ImageNet | ⬜ |

Workflow for each phase: **RESEARCH → DESIGN → IMPLEMENT → TEST**.

## Setup

Requires Python 3.11 and an NVIDIA GPU with CUDA 12.1-capable drivers.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify the environment:

```powershell
.venv\Scripts\python.exe experiments/check_env.py
.venv\Scripts\python.exe -m pytest
```

`check_env.py` writes `results/environment.json` for the reproducibility
appendix.

## Hardware constraints

Development hardware is a single **NVIDIA GTX 1650 (Turing, sm_75, 4 GB VRAM)**.
That budget drives several design decisions and is documented in
[`docs/environment.md`](docs/environment.md).

| Dataset | debug | train | eval |
|---------|-------|-------|------|
| CIFAR-10 | 32 | 64 | 128 |
| Tiny ImageNet | 16 | 32 | 64 |

Compute budget is the main project risk: NSGA-II at population 20 × 30
generations is 600 SEC calls. Objective caching, short unlearning schedules, and
forward-pass-only evaluation are therefore mandatory rather than optional.

## Repository layout

```
src/medus/
  data/          datasets and the D_f / D_r / D_T splits
  models/        ResNet-18, VGG19, layer-group registry
  operators/     unlearning operators (gradient + smoothing)
  chromosome/    encoding and decoding to layer-wise actions
  evaluation/    metrics, privacy/MIA, and the SEC
  evolutionary/  population handling and NSGA-II
  utils/         seeding, device, config
configs/         composable YAML configs (data / model / operators / evolution)
experiments/     runnable entry-point scripts
results/         splits, checkpoints, SEC outputs (CSV/JSON)
tests/           smoke tests, added after every major component
docs/            design notes and provenance
```

## Reproducibility

* All randomness flows through `medus.utils.seeding.seed_everything`.
* SEC evaluations run with deterministic torch algorithms enabled.
* Forget-set indices are written to `results/splits/*.csv` in the same
  single-column format AMUN's `--unlearn_indices` expects, so splits remain
  comparable with the reference implementation.
* Every result is written as CSV/JSON for later dissertation tables.

## References

* Ebrahimpour-Boroojeny et al. *Not All Wrong is Bad: Using Adversarial Examples for Unlearning*. ICML 2025. [[paper]](https://proceedings.mlr.press/v267/ebrahimpour-boroojeny25a.html) [[code]](https://github.com/Ali-E/AMUN)
* Fan et al. *SalUn: Weight Saliency Unlearning*. [[code]](https://github.com/OPTML-Group/Unlearn-Saliency)
* Liu et al. *Model Sparsity Can Simplify Machine Unlearning*. [[code]](https://github.com/OPTML-Group/Unlearn-Sparse)
* Deb et al. *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II*. IEEE TEC, 2002.
