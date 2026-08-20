"""Phase 6: run the SEC on single hand-written chromosomes.

Evaluates three chromosomes against the trained CIFAR-10 ResNet-18 and writes
one JSON per evaluation plus a CSV summary:

``identity``  every group inactive -- must leave the model bit-for-bit unchanged
``ga``        GA at LOW intensity on ``layer4`` only
``wnoise``    WNOISE at MEDIUM intensity on ``fc`` only

Run from the project root::

    .venv\\Scripts\\python.exe experiments/run_single_sec.py
    .venv\\Scripts\\python.exe experiments/run_single_sec.py --which ga --overwrite
    .venv\\Scripts\\python.exe experiments/run_single_sec.py --full-identity

The checkpoint's SHA-256 is recorded before and after the run and compared, to
prove ``theta_original`` was never modified.

No population, no NSGA-II, no training.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medus.chromosome import Chromosome, decode  # noqa: E402
from medus.evaluation import SEC, SECResult, append_summary, save_result  # noqa: E402
from medus.utils.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="evaluation/sec_debug.yaml")
    parser.add_argument(
        "--which",
        default="all",
        choices=["all", "identity", "ga", "wnoise", "bs", "l1_shrink",
                 "rl_forget", "neggrad_plus", "wfisher", "salun", "ewc_pb"],
        help="which chromosome(s) to evaluate",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing result JSONs instead of refusing",
    )
    parser.add_argument(
        "--full-identity",
        action="store_true",
        help="also evaluate identity on the FULL loaders (no subsets)",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_chromosomes(sec: SEC) -> dict[str, Chromosome]:
    """The three hand-written chromosomes, built against the live registry."""
    bounds = sec.bounds
    names = sec.registry.names
    layer4 = names.index("layer4")
    fc = names.index("fc")

    identity = Chromosome.identity(bounds)

    # GA (gradient id 0 -> gene 0) at LOW intensity on layer4, no smoothing.
    ga = Chromosome.identity(bounds)
    ga.b[layer4] = 1
    ga.g[layer4] = 0
    ga.d_g[layer4] = 2  # LOW

    # Gene values are resolved from the selectable-ID tuple, never hardcoded:
    # they shift whenever the selectable set changes (the Phase 6e atomicity
    # cleanup demoted composite RL and L1_SPARSE, moving every gene after them).
    wnoise_gene = bounds.smoothing_operator_ids.index(4)
    l1_shrink_gene = bounds.smoothing_operator_ids.index(5)
    bs_gene = bounds.gradient_operator_ids.index(3)
    rl_forget_gene = bounds.gradient_operator_ids.index(7)

    wnoise = Chromosome.identity(bounds)
    wnoise.b[fc] = 1
    wnoise.s[fc] = wnoise_gene
    wnoise.d_s[fc] = 3  # MEDIUM

    # Boundary-Label Forget Update at MEDIUM on layer4.
    bs = Chromosome.identity(bounds)
    bs.b[layer4] = 1
    bs.g[layer4] = bs_gene
    bs.d_g[layer4] = 3

    # Atomic L1 Shrinkage at MEDIUM on layer4 (direct soft-threshold write).
    l1_shrink = Chromosome.identity(bounds)
    l1_shrink.b[layer4] = 1
    l1_shrink.s[layer4] = l1_shrink_gene
    l1_shrink.d_s[layer4] = 3

    # Atomic Random-Label Forget Update at MEDIUM on layer4 (forget set only).
    rl_forget = Chromosome.identity(bounds)
    rl_forget.b[layer4] = 1
    rl_forget.g[layer4] = rl_forget_gene
    rl_forget.d_g[layer4] = 3

    # NegGrad+ at MEDIUM on layer4 (joint retain-descent / forget-ascent).
    neggrad = Chromosome.identity(bounds)
    neggrad.b[layer4] = 1
    neggrad.g[layer4] = bounds.gradient_operator_ids.index(6)
    neggrad.d_g[layer4] = 3

    # Wfisher at MEDIUM on layer4 (direct WoodFisher influence update).
    wfisher = Chromosome.identity(bounds)
    wfisher.b[layer4] = 1
    wfisher.s[layer4] = bounds.smoothing_operator_ids.index(2)
    wfisher.d_s[layer4] = 3

    # SalUn must follow a gradient operator on the same group -- it restores the
    # non-salient part of *that operator's* update, so alone it is a no-op.
    salun = Chromosome.identity(bounds)
    salun.b[layer4] = 1
    salun.g[layer4] = rl_forget_gene
    salun.d_g[layer4] = 4                                    # HIGH
    salun.s[layer4] = bounds.smoothing_operator_ids.index(1)
    salun.d_s[layer4] = 3                                    # MEDIUM

    # EWC_PB is the other damage limiter and needs an anchor for the same
    # reason: without a preceding gradient action there is nothing to pull back.
    ewc_pb = Chromosome.identity(bounds)
    ewc_pb.b[layer4] = 1
    ewc_pb.g[layer4] = rl_forget_gene
    ewc_pb.d_g[layer4] = 4                                   # HIGH
    ewc_pb.s[layer4] = bounds.smoothing_operator_ids.index(6)
    ewc_pb.d_s[layer4] = 3                                   # MEDIUM

    return {
        "identity": identity,
        "ga": ga,
        "wnoise": wnoise,
        "bs": bs,
        "l1_shrink": l1_shrink,
        "rl_forget": rl_forget,
        "neggrad_plus": neggrad,
        "wfisher": wfisher,
        "salun": salun,
        "ewc_pb": ewc_pb,
    }


def report(name: str, chromosome: Chromosome, result: SECResult, sec: SEC) -> None:
    print("\n" + "=" * 72)
    print(f"  SEC: {name}    [{result.status}]")
    print("=" * 72)
    print(f"    b     {chromosome.b.tolist()}")
    print(f"    g     {chromosome.g.tolist()}   d_g {chromosome.d_g.tolist()}")
    print(f"    s     {chromosome.s.tolist()}   d_s {chromosome.d_s.tolist()}")

    strategy = decode(chromosome, sec.registry.names)
    print()
    for line in strategy.describe().splitlines():
        print(f"    {line}")

    if result.status != "ok":
        print(f"\n    ERROR: {result.error}")
        print(f"    objectives (penalty)   {result.objectives}")
        return

    print(f"\n    {'OBJECTIVES (all minimised)':<34}")
    print(f"      obj1 forget_acc            {result.obj1:.4f}")
    print(f"      obj2 utility_loss_norm     {result.obj2:.4f}")
    print(f"      obj3 privacy_leakage       {result.obj3:.4f}")
    print(f"    diagnostics")
    print(f"      forget_acc / loss          {result.forget_acc:.4f} / {result.forget_loss:.4f}")
    print(f"      forgetting_score           {result.forgetting_score:.4f}  (1 - forget_acc)")
    print(f"      retain_acc / loss          {result.retain_acc:.4f} / {result.retain_loss:.4f}")
    print(f"      test_acc / loss            {result.test_acc:.4f} / {result.test_loss:.4f}")
    print(f"      original_test_acc          {result.original_test_acc:.4f}")
    print(f"      mia_auc ({result.mia_detail['score_type']})".ljust(33)
          + f"  {result.mia_auc:.4f}")
    print(f"      mia_auc by score type      {result.mia_detail['auc_by_score_type']}")
    print(f"      eval sizes                 {result.eval_sizes}")
    print(f"      runtime                    {result.runtime_seconds:.2f} s")


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    checkpoint_path = resolve_path(cfg["sec"]["checkpoint"])
    if not checkpoint_path.is_file():
        print(f"ERROR: checkpoint not found: {checkpoint_path}")
        return 1
    hash_before = sha256(checkpoint_path)

    print("=" * 72)
    print("MED-US Solution Evaluation Component (SEC)")
    print("=" * 72)
    print(f"  config                 {args.config}")
    print(f"  checkpoint             {cfg['sec']['checkpoint']}")
    print(f"  checkpoint sha256      {hash_before[:16]}...")

    sec = SEC(cfg)
    print(f"  device                 {sec.device}")
    print(f"  checkpoint epoch       {sec.checkpoint_metadata.get('epoch')} "
          f"(full-test-set acc {sec.checkpoint_metadata.get('metrics', {}).get('test_acc')})")
    print(f"  baseline on subsets    {({k: round(v, 4) for k, v in sec.baseline.items()})}")
    print(f"  original_test_acc      {sec.original_test_acc:.4f}  (measured on the "
          f"SEC's own test subset)")
    print(f"  layer groups (L)       {len(sec.registry)}  {sec.registry.names}")
    print(f"  eval sizes             {sec.loaders.sizes()}")
    print(f"  batch_cap              {sec.batch_cap}")
    print(f"  privacy metric         {sec.privacy_metric_name} ({sec.score_type})")

    chromosomes = build_chromosomes(sec)
    selected = chromosomes if args.which == "all" else {args.which: chromosomes[args.which]}

    results_dir = Path(cfg["sec"]["results_dir"])
    summary_csv = cfg["sec"]["summary_csv"]
    failures: list[str] = []

    for name, chromosome in selected.items():
        result = sec.evaluate(chromosome)
        report(name, chromosome, result, sec)

        if name == "identity":
            pristine = sec.is_pristine()
            print(f"      model unchanged            {pristine}")
            if not pristine:
                failures.append("identity chromosome modified the model")

        json_path = save_result(
            result, results_dir / f"sec_{name}_debug.json", overwrite=args.overwrite
        )
        append_summary(result, summary_csv)
        print(f"      saved                      {json_path.relative_to(PROJECT_ROOT)}")

        if result.status != "ok":
            failures.append(f"{name}: {result.status}")

    # --- optional full-loader identity ---------------------------------
    if args.full_identity:
        print("\n" + "=" * 72)
        print("  Full-loader identity evaluation (no subsets)")
        print("=" * 72)
        # The 10 000 test images must be PARTITIONED: f2 and f3 may not share a
        # sample, so giving the whole test set to utility would leave no
        # non-members for the MIA. 5000/5000 also balances the attack against
        # the 5000 members of D_f.
        full_cfg = load_config(args.config)
        full_cfg["sec"]["forget_subset_size"] = None   # all 5000 of D_f
        full_cfg["sec"]["eval_subset_size"] = 5000     # utility half of D_T
        full_cfg["sec"]["mia_nonmember_size"] = 5000   # non-member half of D_T
        full_sec = SEC(full_cfg)
        full_result = full_sec.evaluate(Chromosome.identity(full_sec.bounds))
        print(f"    eval sizes             {full_result.eval_sizes}")
        print(f"    forget_acc             {full_result.forget_acc:.4f}")
        print(f"    test_acc               {full_result.test_acc:.4f}")
        print(f"    retain_acc             {full_result.retain_acc:.4f}")
        print(f"    obj1 / obj2 / obj3     {full_result.obj1:.4f} / "
              f"{full_result.obj2:.4f} / {full_result.obj3:.4f}")
        print(f"    runtime                {full_result.runtime_seconds:.2f} s")
        save_result(
            full_result, results_dir / "sec_identity_full.json", overwrite=args.overwrite
        )
        append_summary(full_result, summary_csv)

    # --- checkpoint integrity ------------------------------------------
    hash_after = sha256(checkpoint_path)
    unchanged = hash_before == hash_after
    print("\n" + "=" * 72)
    print(f"  checkpoint sha256 after  {hash_after[:16]}...")
    print(f"  CHECKPOINT UNCHANGED     {unchanged}")
    if not unchanged:
        failures.append("checkpoint file was modified")

    print(f"  summary csv              {summary_csv}")

    if failures:
        print("\nRESULT: FAIL")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("\nRESULT: PASS -- SEC works. No population, no NSGA-II.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
