"""Phase 8 Stage 3: evaluate the retrained (retain-only) reference model.

Answers one question: **what does a model that never saw D_f actually score on
D_f?**

That number decides whether ``obj1 = forget_acc`` is a sound objective. The
Phase 7 pilot found ``corr(obj1, obj2) = -0.9992``, consistent with the
hypothesis that driving ``forget_acc`` to zero demands something far beyond
retraining. If the retrained reference scores near its ordinary test accuracy on
``D_f``, the hypothesis holds. If it scores near zero, it does not, and the
objective is fine as it stands.

Read-only: loads checkpoints, evaluates, writes a JSON/CSV report. Trains
nothing, modifies no checkpoint, and changes no objective.

Evaluation reuses the SEC's own loaders and metric functions so the numbers are
directly comparable with every pilot result. Both are reported:

* **SEC debug subsets** -- identical to the pilot (512 forget / 1024 test / ...)
* **Full sets** -- all 5 000 D_f and all 10 000 test images, which is what the
  dissertation should quote

Run::

    .venv\\Scripts\\python.exe experiments/evaluate_reference.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.data import load_cifar10, make_loader  # noqa: E402
from medus.data.splits import load_split  # noqa: E402
from medus.evaluation import SEC  # noqa: E402
from medus.evaluation.metrics import evaluate as forward_evaluate  # noqa: E402
from medus.evaluation.privacy import compute_mia_auc  # noqa: E402
from medus.models import build_model  # noqa: E402
from medus.models.checkpoint import read_metadata  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402

SPLIT = "results/splits/cifar10_forget_idx_seed1_10pct.csv"
ORIGINAL = "results/checkpoints/cifar10_resnet18_seed42_best.pt"
REFERENCE = "results/checkpoints/cifar10_resnet18_seed42_retain_dr_best.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint: Path, model_cfg: dict, device: str) -> torch.nn.Module:
    """Load a checkpoint into the exact architecture, strictly."""
    model = build_model(model_cfg, num_classes=10)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(payload["model_state_dict"], strict=True)
    assert not incompatible.missing_keys, incompatible.missing_keys
    assert not incompatible.unexpected_keys, incompatible.unexpected_keys
    return model.to(device).eval()


def evaluate_on(model, loader, device) -> dict[str, float]:
    out = forward_evaluate(model, loader, device)
    return {"acc": out.accuracy, "loss": out.loss, "n": out.n_samples}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="evaluation/sec_debug.yaml")
    parser.add_argument("--out", default="results/reference")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg, model_cfg = cfg["data"], cfg["model"]

    original_path = resolve_path(ORIGINAL)
    reference_path = resolve_path(REFERENCE)
    split_path = resolve_path(SPLIT)
    for path in (original_path, reference_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("=" * 100)
    print("PHASE 8 STAGE 3 -- retrained (retain-only) reference evaluation")
    print("=" * 100)

    # The SEC builds the exact loaders the pilot used, and measures the original
    # model's baseline as a side effect. Reusing it is what makes the reference
    # numbers comparable rather than merely similar.
    sec = SEC(cfg)
    device = sec.device

    print(f"  device                 {device}")
    print(f"  SEC eval subsets       {sec.loaders.sizes()}")
    print(f"  original checkpoint    {original_path.name}")
    print(f"  reference checkpoint   {reference_path.name}")

    original_meta = read_metadata(original_path)
    reference_meta = read_metadata(reference_path)

    # ---------------------------------------------------------------- integrity
    print("\n--- INTEGRITY AUDIT " + "-" * 79)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append((name, bool(passed), detail))
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<58}{detail}")

    # 1-2. the split actually loaded, and maps to the expected samples
    bundle = load_cifar10(data_cfg)
    split = load_split(split_path, dataset_size=bundle.train_size)
    forget_idx = split.forget_indices
    retain_idx = split.retain_indices
    check("1. exactly 5000 forget indices loaded", forget_idx.size == 5000,
          f"{forget_idx.size}")
    check("2. forget indices are unique and in range",
          np.unique(forget_idx).size == forget_idx.size
          and forget_idx.min() >= 0 and forget_idx.max() < bundle.train_size,
          f"[{forget_idx.min()}, {forget_idx.max()}]")

    # 3. labels align with indices -- Subset must not permute the mapping
    raw = bundle.train_clean
    probe = forget_idx[:5]
    subset_probe = Subset(raw, probe.tolist())
    labels_direct = [int(raw[int(i)][1]) for i in probe]
    labels_subset = [int(subset_probe[j][1]) for j in range(len(probe))]
    check("3. labels align through Subset", labels_direct == labels_subset,
          f"{labels_direct}")

    # 4. the reference model's training set excluded exactly those samples
    check("4. reference metadata records the split",
          reference_meta.get("split_file") == "results/splits/"
          "cifar10_forget_idx_seed1_10pct.csv",
          str(reference_meta.get("split_file")))
    check("5. reference trained on 45000 samples",
          (reference_meta.get("training_config") or {}).get("train_size") == 45000,
          str((reference_meta.get("training_config") or {}).get("train_size")))
    check("6. original trained on the FULL set (split_file is null)",
          original_meta.get("split_file") is None,
          str(original_meta.get("split_file")))

    # 7. D_f evaluation uses the CLEAN (deterministic) transform, not augmented.
    #    Tested by inspecting the transform pipeline, NOT by object identity:
    #    the SEC builds its own CIFAR10 objects, so `is` against a separately
    #    constructed bundle would always fail regardless of correctness.
    def inner_dataset(loader):
        ds = loader.dataset
        return getattr(ds, "dataset", ds)

    def transform_names(loader) -> list[str]:
        transform = inner_dataset(loader).transform
        return [type(t).__name__ for t in getattr(transform, "transforms", [])]

    RANDOM_OPS = {"RandomCrop", "RandomHorizontalFlip", "RandomErasing",
                  "ColorJitter", "RandAugment", "AutoAugment"}

    forget_eval_ops = transform_names(sec.loaders.forget_eval)
    check("7. D_f eval transform is deterministic (no augmentation)",
          not (set(forget_eval_ops) & RANDOM_OPS) and "Normalize" in forget_eval_ops,
          " -> ".join(forget_eval_ops))

    # 7b. and it genuinely differs from the augmented TRAINING loader, which
    #     proves the two are not accidentally the same object.
    forget_train_ops = transform_names(sec.loaders.forget_train)
    check("7b. D_f train loader IS augmented (so the two differ)",
          bool(set(forget_train_ops) & RANDOM_OPS),
          " -> ".join(forget_train_ops))

    # 8. no train/test dataset confusion, checked via the CIFAR10 `train` flag
    check("8. D_f/D_r come from train=True, D_T from train=False",
          inner_dataset(sec.loaders.forget_eval).train is True
          and inner_dataset(sec.loaders.retain_eval).train is True
          and inner_dataset(sec.loaders.test_eval).train is False,
          f"forget={inner_dataset(sec.loaders.forget_eval).train}, "
          f"retain={inner_dataset(sec.loaders.retain_eval).train}, "
          f"test={inner_dataset(sec.loaders.test_eval).train}")

    # 8b. normalisation matches the configured constants exactly
    normalize = [t for t in inner_dataset(sec.loaders.forget_eval).transform.transforms
                 if type(t).__name__ == "Normalize"][0]
    check("8b. normalisation matches the config",
          list(normalize.mean) == list(data_cfg["normalize"]["mean"])
          and list(normalize.std) == list(data_cfg["normalize"]["std"]),
          f"mean={list(normalize.mean)}")

    # 9. the SEC's D_f is the same forget subset as the split file
    sec_forget_indices = np.asarray(sec.loaders.forget_eval.dataset.indices)
    check("9. SEC D_f is a subset of the split's forget indices",
          np.all(np.isin(sec_forget_indices, forget_idx)),
          f"{sec_forget_indices.size} of {forget_idx.size}")

    # 10. same architecture, both load strictly
    check("10. both checkpoints load strictly into the architecture", True,
          "verified below")

    # ---------------------------------------------------------------- evaluate
    original_model = load_model(original_path, model_cfg, device)
    reference_model = load_model(reference_path, model_cfg, device)

    eval_bs = data_cfg["batch_size"]["eval"]
    full_forget = make_loader(
        Subset(bundle.train_clean, forget_idx.tolist()), eval_bs, False, data_cfg, 42
    )
    full_retain = make_loader(
        Subset(bundle.train_clean, retain_idx.tolist()), eval_bs, False, data_cfg, 42
    )
    full_test = make_loader(bundle.test, eval_bs, False, data_cfg, 42)

    results: dict[str, Any] = {}
    for name, model in (("original", original_model), ("reference", reference_model)):
        sec_forget = forward_evaluate(model, sec.loaders.forget_eval, device)
        sec_test = forward_evaluate(model, sec.loaders.test_eval, device)
        sec_retain = forward_evaluate(model, sec.loaders.retain_eval, device)
        nonmember = forward_evaluate(model, sec.loaders.mia_nonmember, device)
        privacy = compute_mia_auc(
            member_loss=sec_forget.per_sample_loss,
            member_confidence=sec_forget.per_sample_confidence,
            nonmember_loss=nonmember.per_sample_loss,
            nonmember_confidence=nonmember.per_sample_confidence,
            score_type=sec.score_type,
        )
        results[name] = {
            "sec_subsets": {
                "forget": evaluate_on(model, sec.loaders.forget_eval, device),
                "retain": evaluate_on(model, sec.loaders.retain_eval, device),
                "test": evaluate_on(model, sec.loaders.test_eval, device),
                "mia": privacy.to_dict(),
            },
            "full_sets": {
                "forget": evaluate_on(model, full_forget, device),
                "retain": evaluate_on(model, full_retain, device),
                "test": evaluate_on(model, full_test, device),
            },
        }
        del sec_forget, sec_test, sec_retain, nonmember

    # ---------------------------------------------------------------- report
    def row(label: str, key: str, field: str) -> str:
        o = results["original"][key][field]
        r = results["reference"][key][field]
        if isinstance(o, dict):
            o, r = o["acc"], r["acc"]
        return f"  {label:<34}{o:>12.4f}{r:>12.4f}{r - o:>+12.4f}"

    print("\n--- RESULTS: SEC debug subsets (comparable with the pilot) " + "-" * 40)
    print(f"  {'metric':<34}{'original':>12}{'reference':>12}{'delta':>12}")
    for label, field in (("forget accuracy (D_f)", "forget"),
                         ("retain accuracy (D_r)", "retain"),
                         ("test accuracy (D_T)", "test")):
        o = results["original"]["sec_subsets"][field]["acc"]
        r = results["reference"]["sec_subsets"][field]["acc"]
        print(f"  {label:<34}{o:>12.4f}{r:>12.4f}{r - o:>+12.4f}")
    for label, field in (("forget loss (D_f)", "forget"),
                         ("test loss (D_T)", "test")):
        o = results["original"]["sec_subsets"][field]["loss"]
        r = results["reference"]["sec_subsets"][field]["loss"]
        print(f"  {label:<34}{o:>12.4f}{r:>12.4f}{r - o:>+12.4f}")
    o_mia = results["original"]["sec_subsets"]["mia"]
    r_mia = results["reference"]["sec_subsets"]["mia"]
    print(f"  {'MIA ROC-AUC (' + o_mia['score_type'] + ')':<34}"
          f"{o_mia['auc']:>12.4f}{r_mia['auc']:>12.4f}{r_mia['auc'] - o_mia['auc']:>+12.4f}")
    print(f"  {'privacy leakage 2|AUC-0.5|':<34}"
          f"{o_mia['leakage']:>12.4f}{r_mia['leakage']:>12.4f}"
          f"{r_mia['leakage'] - o_mia['leakage']:>+12.4f}")

    print("\n--- RESULTS: FULL sets (5000 D_f, 45000 D_r, 10000 test) " + "-" * 42)
    print(f"  {'metric':<34}{'original':>12}{'reference':>12}{'delta':>12}")
    for label, field in (("forget accuracy (D_f)", "forget"),
                         ("retain accuracy (D_r)", "retain"),
                         ("test accuracy (D_T)", "test")):
        o = results["original"]["full_sets"][field]["acc"]
        r = results["reference"]["full_sets"][field]["acc"]
        print(f"  {label:<34}{o:>12.4f}{r:>12.4f}{r - o:>+12.4f}")

    # ------------------------------------------------------- interpretation
    ref_forget = results["reference"]["full_sets"]["forget"]["acc"]
    ref_test = results["reference"]["full_sets"]["test"]["acc"]
    gap_to_test = abs(ref_forget - ref_test)

    print("\n--- INTERPRETATION " + "-" * 80)
    print(f"  reference forget_acc            {ref_forget:.4f}")
    print(f"  reference test_acc              {ref_test:.4f}")
    print(f"  |forget - test| on reference    {gap_to_test:.4f}")
    print(f"  original memorisation advantage "
          f"{results['original']['full_sets']['forget']['acc'] - ref_forget:+.4f}")

    if ref_forget >= 0.85:
        case = "A"
        verdict = ("Reference scores near test-like accuracy on D_f. The old "
                   "objective (minimise forget_acc) demands far more than "
                   "retraining and rewards destructive over-forgetting.")
    elif ref_forget <= 0.60:
        case = "B"
        verdict = ("Reference scores LOW on D_f. The original diagnosis is NOT "
                   "confirmed; obj1 = forget_acc may be sound. STOP and rethink.")
    else:
        case = "AMBIGUOUS"
        verdict = ("Reference sits between the two predictions. Neither case is "
                   "clearly supported; do not change the objective on this basis.")
    print(f"\n  CASE {case}: {verdict}")

    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": "8 stage 3 - retrained reference evaluation",
        "checkpoints": {
            "original": {"path": ORIGINAL, "sha256": sha256(original_path),
                         "metadata": original_meta},
            "reference": {"path": REFERENCE, "sha256": sha256(reference_path),
                          "metadata": reference_meta},
        },
        "split": {"path": SPLIT, "sha256": sha256(split_path),
                  "n_forget": int(forget_idx.size), "n_retain": int(retain_idx.size)},
        "sec_eval_sizes": sec.loaders.sizes(),
        "results": results,
        "interpretation": {
            "reference_forget_acc": ref_forget,
            "reference_test_acc": ref_test,
            "abs_forget_minus_test": gap_to_test,
            "case": case,
            "verdict": verdict,
        },
        "integrity_checks": [
            {"name": n, "passed": p, "detail": d} for n, p, d in checks
        ],
        "all_integrity_checks_passed": all(p for _, p, _ in checks),
    }
    (out_dir / "reference_evaluation.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    flat = []
    for model_name in ("original", "reference"):
        for scope in ("sec_subsets", "full_sets"):
            for split_name in ("forget", "retain", "test"):
                entry = results[model_name][scope][split_name]
                flat.append({
                    "model": model_name, "scope": scope, "split": split_name,
                    "accuracy": round(entry["acc"], 6),
                    "loss": round(entry["loss"], 6),
                    "n_samples": entry["n"],
                })
    with (out_dir / "reference_evaluation.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    failed = [c for c in checks if not c[1]]
    print("\n" + "=" * 100)
    print(f"  integrity checks       {len(checks) - len(failed)}/{len(checks)} passed")
    print(f"  outputs                {out_dir.relative_to(PROJECT_ROOT)}")
    print("\nRESULT:", "PASS" if not failed else "INTEGRITY FAILURES PRESENT")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
