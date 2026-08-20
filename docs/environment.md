# Environment and hardware constraints

## Target machine

| | |
|---|---|
| OS | Windows 11 |
| Python | 3.11.9 (venv at `.venv/`, never the global interpreter) |
| GPU | NVIDIA GeForce GTX 1650 |
| Architecture | Turing, compute capability **7.5** (sm_75) |
| VRAM | **4 GB** |
| Driver | 592.82 |

## Pinned stack

| Package | Version | Why pinned |
|---|---|---|
| torch | 2.5.1+cu121 | cu121 wheels support sm_75; 2.5.x is the last line with stable Windows cu121 builds |
| torchvision | 0.20.1 | must match torch 2.5.1 exactly |
| numpy | 2.1.3 | torch 2.5.1 is not built against numpy 2.3+ |
| pandas | 2.2.3 | pandas 3.0 is too new for the rest of the stack |
| scikit-learn | 1.5.2 | attack model for the MIA-based `f3` |
| pymoo | 0.6.1.3 | Phase 8 only — reference NSGA-II for validation |

The global Python install carries numpy 2.4.2 and pandas 3.0.0, which are
incompatible with this torch build. **This is why everything lives in `.venv/`.**

### Installation order matters

```powershell
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Installing `requirements.txt` first lets pip resolve a **CPU-only** torch from
PyPI. That failure is silent — everything still runs, just ~50× slower — so
`tests/test_environment.py::test_cuda_expected_on_this_machine` fails loudly if
it happens.

## Consequences of the 4 GB budget

**1. Batch sizes.**

| Dataset | debug | train | eval |
|---|---|---|---|
| CIFAR-10 | 32 | 64 | 128 |
| Tiny ImageNet | 16 | 32 | 64 |

Eval batches are larger because forward-pass-only evaluation stores no
activations for backward.

**2. AMP is OFF — measured, not assumed.** The GTX 1650 (TU117) is the one
Turing part *without* tensor cores, so fp16 has no fast path. Measured with
ResNet-18 / CIFAR-10 at batch 64:

| precision | throughput | epoch time | loss |
|---|---|---|---|
| fp32 | 511 samples/s | 98 s | finite, decreasing |
| fp16 AMP | 165 samples/s | 302 s | **NaN** (originates in `layer4`) |

fp16 was 3× slower *and* numerically broken. bf16 autocast stays finite but
Turing has no native bf16 support, so it offers no benefit either.
`device.amp` is therefore `false` in `configs/base.yaml`, guarded by
`test_amp_is_disabled_on_this_hardware` and
`test_fp32_training_step_is_numerically_finite`.

Peak memory in fp32 is **2.9 GB of 4.0 GB** at batch 64 — the configured batch
sizes fit, but with little headroom.

### Measured training budget (ResNet-18, CIFAR-10, fp32, batch 64)

One timed epoch: **97.9 s**, 511 samples/s.

| epochs | projected wall-clock |
|---|---|
| 20 | 33 min |
| 50 | 1 h 22 m |
| 100 | 2 h 43 m |
| **200** (AMUN schedule) | **5 h 26 m** |

Excludes per-epoch evaluation and checkpoint I/O; add ~10–20%.

**3. RMIA is out of the search loop.** It needs ~128 shadow models. That is
infeasible per chromosome here, hence the cheap MIA for `f3` and RMIA only as
post-hoc validation of the final Pareto front.

**4. Compute budget is the main project risk.** NSGA-II at population 20 × 30
generations = **600 SEC calls**. Planned mitigations, all designed in from the
start rather than retrofitted:

- cache the retrained reference model **once per forget split**, never per chromosome;
- cap unlearning inside the SEC at ~1–3 epochs per operator;
- evaluate `f2`/`f3` on **fixed subsets** of `D_r` / `D_T`, not the full sets;
- cache objectives keyed by the **canonical decoded strategy**, so genomes that
  decode identically (e.g. differing only in genes masked off by `b`) are
  evaluated once;
- generate AMUN adversarial examples once per (model, split) and cache to disk;
- free CUDA memory between evaluations (`medus.utils.device.empty_cache`).

**5. VGG19 and Tiny ImageNet are deferred to Phase 9.** Whether they fit in 4 GB
is an open question, and the answer is itself a reportable result.

## Determinism

`seed_everything(seed, deterministic=True)` seeds `random`, `numpy` and `torch`
(CPU + CUDA), forces deterministic cuDNN, and enables
`torch.use_deterministic_algorithms(warn_only=True)`.
`CUBLAS_WORKSPACE_CONFIG=:4096:8` is set at import time in
`medus.utils.seeding`, because it must be set before the CUDA context exists.

`warn_only=True` is deliberate: a few CUDA kernels have no deterministic
implementation, and a hard crash mid-run would be worse than a warning. Any such
warning must be recorded in the dissertation's reproducibility section.

Policy: **deterministic inside the SEC** (identical chromosome → identical
objectives), optionally **non-deterministic for the 200-epoch training runs**
(throughput), since the resulting checkpoint is then fixed on disk.
