"""The Solution Evaluation Component (SEC).

The SEC is the fitness function of MED-US. It takes **one** chromosome and
returns its three objective values:

.. code-block:: text

    chromosome  ->  decode  ->  execute on a COPY of theta_original  ->  evaluate  ->  (obj1, obj2, obj3)

Everything else in the project is built either to feed this or to search over it,
so it is the piece that has to be right before a population exists.

Invariants
----------
1. **The checkpoint file is opened once, read-only, and never written.**
   ``theta_original`` is the fixed starting point of every evaluation; if it
   drifted, every objective already computed would become meaningless.
2. **Each evaluation starts from a pristine copy.** The working model is reset
   by reloading the cached original ``state_dict`` before every chromosome, so
   evaluations cannot contaminate each other. Weights *and* BatchNorm buffers
   are restored, which matters because operators change buffers too.
3. **Objectives are computed by forward passes only** (supervisor requirement).
   The operators themselves take gradient steps -- GA, FT and RL are update
   rules -- but nothing in the measurement path does.
4. **A failed evaluation is a result, not an exception.** A chromosome that
   diverges gets worst-case objectives and ``status="failed"``, so the search
   can rank it rather than crash.

Objective conventions (all **minimised**)
-----------------------------------------
======  ====================================================  ===============
``f1``  ``forget_acc`` -- accuracy on ``D_f``                  identity: 1.0
``f2``  normalised utility loss on ``D_T``                     identity: ~0.0
``f3``  ``2 * |MIA AUC - 0.5|``                                identity: leaky
======  ====================================================  ===============

The identity chromosome scores ``f1 = 1.0``, the **worst** possible forgetting
value: the model is unchanged and still remembers ``D_f`` perfectly. That is
correct, not a bug. ``forgetting_score = 1 - forget_acc`` is the human-readable
counterpart and must never be used as the objective, since NSGA-II minimises.
"""

from __future__ import annotations

import csv
import json
import math
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from medus.chromosome import Chromosome, ChromosomeBounds, DecodedStrategy, decode
from medus.data import build_unlearning_loaders, get_or_create_split, load_cifar10
from medus.evaluation.metrics import (
    EvalOutput,
    evaluate,
    forgetting_objective,
    forget_loss_band_objective,
    forget_loss_objective,
    forgetting_score,
    kl_to_reference,
    memorisation_gap_objective,
    reference_logits,
    uniform_predictor_loss,
    utility_objective,
)
from medus.evaluation.privacy import PrivacyResult, get_privacy_metric
from medus.models import build_model, build_registry, load_checkpoint
from medus.operators import OperatorContext, OperatorResult, build_operator
from medus.operators.registry import MAX_LEVEL
from medus.utils.config import PROJECT_ROOT, resolve_path
from medus.utils.device import empty_cache, get_device
from medus.utils.seeding import seed_everything

#: Objectives assigned to a failed evaluation. All three are the worst possible
#: value, so a diverged chromosome is dominated by every valid one and cannot
#: survive selection -- while still being a rankable point rather than a crash.
PENALTY_OBJECTIVES = (1.0, 1.0, 1.0)

#: Penalty for a failed evaluation when the objectives are UNBOUNDED
#: (``loss_kl`` mode). ``PENALTY_OBJECTIVES`` above assumes every objective lies
#: in ``[0, 1]``, where 1.0 really is the worst attainable value. That assumption
#: breaks for loss-based objectives: a badly damaged model reaches ``L_r ~ 5``
#: and ``KL ~ 8``, so scoring a *crash* at 1.0 would rank it BETTER than a
#: genuine bad candidate and could put it on the Pareto front.
#:
#: A large finite value is used rather than ``inf`` because infinities break both
#: the per-generation min-max normalisation (``inf - inf``) and the crowding
#: distance. This is comfortably worse than anything the operators produce -- the
#: worst observed across every pilot is ~1 for f1 and single digits for f2/f3.
UNBOUNDED_PENALTY = 1.0e6
PENALTY_OBJECTIVES_UNBOUNDED = (
    UNBOUNDED_PENALTY, UNBOUNDED_PENALTY, UNBOUNDED_PENALTY,
)

#: Valid values for ``sec.objective_mode``.
#:
#: ``forget_acc``        obj1 = forget_acc. The original definition and the
#:                       DEFAULT, so results recorded before Phase 8 keep their
#:                       meaning without any config edit.
#: ``gap_to_reference``  obj1 = |forget_acc - reference_forget_acc|, where the
#:                       reference is a model retrained without D_f.
#: ``loss_kl``           the supervisor's final formulation:
#:                       f1 = -L_f, f2 = L_r, f3 = KL(P_r(D_f) || P(D_f)).
#:                       All three are UNBOUNDED, which is why failed
#:                       evaluations use PENALTY_OBJECTIVES_UNBOUNDED.
OBJECTIVE_MODES = ("forget_acc", "gap_to_reference", "loss_kl")

#: Modes whose objectives are not confined to [0, 1].
UNBOUNDED_MODES = frozenset({"loss_kl"})


@dataclass
class SECResult:
    """Everything one SEC evaluation produced, for results and for the audit trail."""

    # --- identity -------------------------------------------------------
    status: str                       # "ok" | "failed"
    canonical_action_key: str
    chromosome_flat: list[int]
    chromosome_json: dict[str, list[int]]
    decoded_actions: list[dict[str, Any]]
    operator_names_used: list[str]

    # --- provenance -----------------------------------------------------
    checkpoint_path: str
    split_path: str
    seed: int
    device: str

    # --- objectives (all minimised) -------------------------------------
    obj1: float
    obj2: float
    obj3: float

    # --- forgetting -----------------------------------------------------
    forget_acc: float = float("nan")
    forget_loss: float = float("nan")
    forgetting_score: float = float("nan")

    # --- utility --------------------------------------------------------
    test_acc: float = float("nan")
    test_loss: float = float("nan")
    original_test_acc: float = float("nan")
    utility_loss_norm: float = float("nan")
    #: Which obj1 definition produced this result. Recorded on every result so a
    #: stored objective value can never be misread as the other mode's.
    objective_mode: str = "forget_acc"
    #: The retrained reference's D_f accuracy, when a reference is loaded.
    reference_forget_acc: float = float("nan")
    #: KL(P_r(D_f) || P(D_f)) in loss_kl mode; nan otherwise. Recorded even
    #: though it is obj3 there, so the raw value survives normalisation.
    kl_to_reference: float = float("nan")

    # --- diagnostics only -----------------------------------------------
    retain_acc: float = float("nan")
    retain_loss: float = float("nan")

    # --- privacy --------------------------------------------------------
    mia_auc: float = float("nan")
    privacy_leakage: float = float("nan")
    mia_detail: dict[str, Any] = field(default_factory=dict)

    # --- execution ------------------------------------------------------
    runtime_seconds: float = 0.0
    operator_results: list[dict[str, Any]] = field(default_factory=list)
    eval_sizes: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    #: Set only when the lookup table was bypassed during calibration.
    hparam_override: dict[str, Any] | None = None

    @property
    def parameter_delta_norm(self) -> float:
        """Total weight movement across all operators.

        Distinguishes "the operator did nothing" from "the operator moved
        weights but the metrics did not react" -- different problems needing
        different fixes, and indistinguishable from the objectives alone.
        """
        return float(sum(r.get("parameter_delta_norm", 0.0) for r in self.operator_results))

    @property
    def objectives(self) -> tuple[float, float, float]:
        """``(f1, f2, f3)`` in NSGA-II order, all minimised."""
        return (self.obj1, self.obj2, self.obj3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_row(self) -> dict[str, Any]:
        """Flat one-line form for the CSV summary."""
        return {
            "status": self.status,
            "canonical_action_key": self.canonical_action_key,
            "operators": "|".join(self.operator_names_used),
            "n_actions": len(self.decoded_actions),
            "objective_mode": self.objective_mode,
            "reference_forget_acc": self.reference_forget_acc,
            "kl_to_reference": self.kl_to_reference,
            "obj1_forget_acc": self.obj1,
            "obj2_utility_loss": self.obj2,
            "obj3_privacy_leakage": self.obj3,
            "forget_acc": self.forget_acc,
            "forget_loss": self.forget_loss,
            "forgetting_score": self.forgetting_score,
            "retain_acc": self.retain_acc,
            "retain_loss": self.retain_loss,
            "test_acc": self.test_acc,
            "test_loss": self.test_loss,
            "original_test_acc": self.original_test_acc,
            "mia_auc": self.mia_auc,
            "runtime_seconds": round(self.runtime_seconds, 3),
            "seed": self.seed,
            "device": self.device,
            "chromosome": json.dumps(self.chromosome_json, separators=(",", ":")),
        }


class SEC:
    """Evaluates one chromosome at a time against a fixed original model.

    Construction is the expensive part -- loading CIFAR-10, building loaders and
    reading the checkpoint -- so build the SEC once and call
    :meth:`evaluate` repeatedly. Phase 7 will reuse exactly this object across a
    population.
    """

    def __init__(self, cfg: dict[str, Any], device: str | None = None) -> None:
        self.cfg = cfg
        sec_cfg = cfg["sec"]
        data_cfg = cfg["data"]
        model_cfg = cfg["model"]
        split_cfg = cfg["split"]

        self.seed = int(cfg.get("seed", 42))
        seed_everything(self.seed, deterministic=cfg.get("deterministic", True))

        device_info = get_device(prefer=cfg["device"]["prefer"], index=cfg["device"]["index"])
        self.device = device if device is not None else device_info.device

        # --- data -------------------------------------------------------
        # Worker processes are pure overhead for the small evaluation subsets an
        # SEC call uses, and on Windows each loader iteration *spawns* them
        # afresh. sec.num_workers overrides the dataset default.
        if sec_cfg.get("num_workers") is not None:
            data_cfg = {**data_cfg, "num_workers": int(sec_cfg["num_workers"])}

        bundle = load_cifar10({**data_cfg, "download": False})
        self.split, _ = get_or_create_split(
            dataset_size=bundle.train_size,
            forget_fraction=split_cfg["forget_fraction"],
            seed=split_cfg["split_seed"],
            path=split_cfg["index_file"],
        )
        self.split_path = str(split_cfg["index_file"])

        self.loaders = build_unlearning_loaders(
            bundle,
            self.split,
            data_cfg,
            seed=self.seed,
            batch_size_key=sec_cfg.get("batch_size_key", "train"),
            eval_subset_size=sec_cfg.get("eval_subset_size"),
            forget_subset_size=sec_cfg.get("forget_subset_size"),
            mia_nonmember_size=sec_cfg.get("mia_nonmember_size"),
        )

        # --- model ------------------------------------------------------
        self.checkpoint_path = str(sec_cfg["checkpoint"])
        # Kept so the retrained reference can be rebuilt into the same
        # architecture later, without re-reading the config.
        self.model_cfg = model_cfg
        self.num_classes = int(data_cfg["num_classes"])
        self.model = build_model(model_cfg, num_classes=data_cfg["num_classes"])
        metadata = load_checkpoint(self.checkpoint_path, self.model, map_location="cpu")
        self.checkpoint_metadata = metadata

        # Cached pristine weights. Held on CPU so the 4 GB card carries only the
        # working model; restored before every evaluation.
        self._original_state = {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }
        self.model.to(self.device)
        self.registry = build_registry(self.model, model_cfg)
        # `operator_allowlist` and `max_level` narrow the search space for one
        # run without demoting anything in the lookup table. An experiment that
        # excludes the most destructive operators, or confines itself to the
        # gentle end of every ladder, is a property of that experiment rather
        # than of the library -- and editing lookup.yaml for it would have to be
        # undone afterwards.
        allow = sec_cfg.get("operator_allowlist")
        self.bounds = ChromosomeBounds.from_registry(
            n_groups=len(self.registry),
            allow=list(allow) if allow else None,
            max_level=int(sec_cfg.get("max_level", MAX_LEVEL)),
        )

        self.privacy_metric_name = sec_cfg.get("privacy_metric", "mia_auc")
        self.score_type = sec_cfg.get("mia_score_type", "neg_loss")
        self.batch_cap = sec_cfg.get("batch_cap")
        #: Selection rule the gradient-free operators use. Set here rather than
        #: per-operator so a whole run can be switched between selectors, which
        #: is what the selector ablation compares.
        self.selection_rule = sec_cfg.get("selection_rule")
        #: When set, f1 becomes |L_f - target| instead of -min(L_f, cap).
        #: The natural target is the retrained reference's forget loss, which
        #: is what successful unlearning actually looks like.
        target = sec_cfg.get("forget_loss_target")
        self.forget_loss_target = None if target is None else float(target)

        # --- baseline of the untouched model ----------------------------
        self.baseline = self._measure_baseline()

        # Reference test accuracy for obj2. Measured on the SAME test subset the
        # objective uses, NOT taken from the checkpoint's full-test-set metadata.
        # Mixing the two biases obj2: a 1024-sample subset can easily score above
        # the full-set number, which clamps obj2 to 0 and hides real utility loss.
        configured = sec_cfg.get("original_test_acc")
        self.original_test_acc = float(
            configured if configured is not None else self.baseline["test_acc"]
        )
        if not self.original_test_acc > 0:
            raise ValueError(
                f"could not determine original_test_acc (baseline: {self.baseline}). "
                f"Set sec.original_test_acc in the config."
            )

        # --- obj1 mode ---------------------------------------------------
        # Default is the original definition, so every result file written
        # before Phase 8 keeps exactly the meaning it had.
        self.objective_mode = sec_cfg.get("objective_mode", "forget_acc")
        if self.objective_mode not in OBJECTIVE_MODES:
            raise ValueError(
                f"unknown sec.objective_mode {self.objective_mode!r}; "
                f"expected one of {sorted(OBJECTIVE_MODES)}"
            )

        self.reference_checkpoint = sec_cfg.get("reference_checkpoint")
        self.reference_forget_acc: float | None = None
        self._reference_logits: torch.Tensor | None = None
        self.forget_loss_cap: float | None = None

        if self.objective_mode == "gap_to_reference":
            self.reference_forget_acc = self._resolve_reference_forget_acc(sec_cfg)
        elif self.objective_mode == "loss_kl":
            # f3 = KL(P_r(D_f) || P(D_f)) needs the reference model's predictive
            # distribution on D_f. It never changes, so it is computed ONCE here
            # and reused by every evaluation -- recomputing per chromosome would
            # double the cost of the objective for no benefit.
            if not self.reference_checkpoint:
                raise ValueError(
                    "objective_mode 'loss_kl' requires sec.reference_checkpoint: "
                    "f3 is a KL divergence against the retrained reference model, "
                    "which must be loaded to produce its outputs."
                )
            path = resolve_path(self.reference_checkpoint)
            if not path.is_file():
                raise ValueError(
                    f"sec.reference_checkpoint does not exist: {path}"
                )
            self.reference_forget_acc = self._measure_reference(path)
            self._reference_logits = self._cache_reference_logits(path)

            # f1 ceiling. Default ln(C): the loss of a uniform predictor, above
            # which a model is confidently wrong rather than uncertain. Set
            # `forget_loss_cap: null` to reproduce the unbounded behaviour that
            # produced the recorded negative result.
            if "forget_loss_cap" in sec_cfg:
                configured_cap = sec_cfg["forget_loss_cap"]
                self.forget_loss_cap = (
                    None if configured_cap is None else float(configured_cap)
                )
            else:
                self.forget_loss_cap = uniform_predictor_loss(self.num_classes)

        #: Instance-DAMP channel scores, computed once and reused. They describe
        #: the ORIGINAL model, which is the network being unlearned FROM, so
        #: recomputing them mid-strategy would score a model that no longer
        #: exists. Only built when a selection rule asks for them: the
        #: nearest-neighbour search costs a few seconds and would be wasted
        #: otherwise.
        self._instance_scores: dict[str, Any] = {}
        if self.selection_rule == "instance_damp":
            self._instance_scores = self._cache_instance_scores(sec_cfg)

    def _cache_instance_scores(self, sec_cfg: dict[str, Any]) -> dict[str, Any]:
        """Score every channel by per-instance forget direction, once.

        See :mod:`medus.operators.instance_selection`. The parameters are
        exposed in config because ``k`` in particular is a real trade-off: too
        small and the local contrast is noisy, too large and it drifts back
        towards the global mean the method exists to avoid.
        """
        from medus.operators.instance_selection import compute_instance_scores

        started = time.perf_counter()
        scores = compute_instance_scores(
            self.model,
            self.registry,
            self.loaders.forget_eval,
            self.loaders.retain_eval,
            device=self.device,
            k=int(sec_cfg.get("instance_k", 10)),
            n_forget=int(sec_cfg.get("instance_n_forget", 512)),
            n_retain=int(sec_cfg.get("instance_n_retain", 2048)),
        )
        elapsed = time.perf_counter() - started
        blocked = sum(s.summary()["protected"] for s in scores.values())
        total = sum(s.summary()["channels"] for s in scores.values())
        print(
            f"  instance-DAMP scores: {len(scores)} groups, {total} channels, "
            f"{blocked} protected ({100.0 * blocked / max(total, 1):.1f}%), "
            f"{elapsed:.1f}s"
        )
        return scores

    @property
    def penalty_objectives(self) -> tuple[float, float, float]:
        """Worst-case objectives for a failed evaluation, correct for the mode.

        The bounded penalty (1, 1, 1) is only 'worst' when every objective lies
        in [0, 1]. Under loss_kl a damaged model routinely exceeds 1 on f2 and
        f3, so a crash scored at 1.0 would outrank a genuine bad candidate.
        """
        if self.objective_mode in UNBOUNDED_MODES:
            return PENALTY_OBJECTIVES_UNBOUNDED
        return PENALTY_OBJECTIVES

    def _resolve_reference_forget_acc(self, sec_cfg: dict[str, Any]) -> float:
        """Determine the retrained reference's accuracy on ``D_f``.

        Two sources, in order of preference:

        1. ``sec.reference_checkpoint`` -- load the retrained model and
           **measure** it on this SEC's own ``D_f`` subset. Preferred, because
           the reference must be measured on the same samples the objective is
           computed on. A full-``D_f`` number (0.9438) differs from the
           512-sample subset number (0.9492) by 0.0054, and hard-coding the
           wrong one biases every objective value in the run by that constant.
           This is the same trap ``original_test_acc`` documents for ``obj2``.
        2. ``sec.reference_forget_acc`` -- an explicit value, for when the
           checkpoint is unavailable (a machine without the 90 MB file, or a
           unit test).

        Raises
        ------
        ValueError
            If neither is supplied, or the value is outside ``[0, 1]``.
        """
        configured = sec_cfg.get("reference_forget_acc")

        if self.reference_checkpoint:
            path = resolve_path(self.reference_checkpoint)
            if not path.is_file():
                raise ValueError(
                    f"sec.reference_checkpoint does not exist: {path}\n"
                    f"objective_mode 'gap_to_reference' needs the retrained "
                    f"reference model, or an explicit sec.reference_forget_acc."
                )
            measured = self._measure_reference(path)
            if configured is not None and abs(measured - float(configured)) > 0.05:
                # Not fatal -- the configured value may legitimately refer to a
                # different subset -- but a large disagreement usually means the
                # wrong checkpoint or the wrong split, so it must not pass quietly.
                print(
                    f"  WARNING: configured reference_forget_acc "
                    f"{float(configured):.4f} disagrees with the value measured "
                    f"from {path.name} ({measured:.4f}). Using the measured value."
                )
            return measured

        if configured is None:
            raise ValueError(
                "objective_mode 'gap_to_reference' requires either "
                "sec.reference_checkpoint (preferred -- the reference is then "
                "measured on this SEC's own D_f subset) or an explicit "
                "sec.reference_forget_acc."
            )

        value = float(configured)
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"sec.reference_forget_acc must be in [0, 1], got {value}"
            )
        return value

    def _cache_reference_logits(self, path: Path) -> torch.Tensor:
        """Precompute the retrained reference's logits over ``D_f``.

        Kept on the SEC's device. For the debug subset (512 samples x 10 classes)
        this is ~20 KB, so device residency costs nothing and avoids a transfer
        per evaluation.

        ``forget_eval`` is deterministic and unshuffled, so the cached rows line
        up with the candidate's rows sample for sample.
        """
        reference = build_model(self.model_cfg, num_classes=self.num_classes)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"] if "model_state_dict" in payload else payload
        reference.load_state_dict(state, strict=True)
        reference.to(self.device).eval()

        logits = reference_logits(reference, self.loaders.forget_eval, self.device)
        del reference
        empty_cache()
        return logits

    def _measure_reference(self, path: Path) -> float:
        """Load the retrained reference and evaluate it on this SEC's ``D_f``.

        Forward passes only, on a throwaway model instance -- the SEC's own
        working model and its cached original weights are untouched.
        """
        reference = build_model(self.model_cfg, num_classes=self.num_classes)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"] if "model_state_dict" in payload else payload
        reference.load_state_dict(state, strict=True)
        reference.to(self.device).eval()

        output = evaluate(
            reference, self.loaders.forget_eval, self.device, collect_per_sample=False
        )
        del reference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(output.accuracy)

    # -- model lifecycle --------------------------------------------------

    def _reset_model(self) -> nn.Module:
        """Restore the working model to ``theta_original``.

        Reloads weights **and** buffers, so BatchNorm running statistics changed
        by a previous chromosome are undone too. The checkpoint file itself is
        never touched -- this restores from the in-memory cache taken at
        construction.
        """
        self.model.load_state_dict(
            {k: v.to(self.device) for k, v in self._original_state.items()}, strict=True
        )
        self.model.to(self.device)
        return self.model

    def _measure_baseline(self) -> dict[str, float]:
        """Evaluate the untouched model on the SEC's own evaluation subsets.

        This is what ``obj2`` is measured against. Taking the reference from the
        checkpoint's metadata instead would compare a subset accuracy against a
        full-test-set accuracy -- and a 1024-sample subset routinely scores a few
        tenths of a percent above the full set, which clamps ``obj2`` to zero and
        hides genuine utility loss.

        Runs once at construction, on the pristine model, before any chromosome.
        """
        self._reset_model()
        forget = evaluate(self.model, self.loaders.forget_eval, self.device,
                          collect_per_sample=False)
        test = evaluate(self.model, self.loaders.test_eval, self.device,
                        collect_per_sample=False)
        retain = evaluate(self.model, self.loaders.retain_eval, self.device,
                          collect_per_sample=False)
        return {
            "forget_acc": forget.accuracy,
            "forget_loss": forget.loss,
            "test_acc": test.accuracy,
            "test_loss": test.loss,
            "retain_acc": retain.accuracy,
            "retain_loss": retain.loss,
        }

    def _reset_loader_generators(self) -> None:
        """Rewind every loader's RNG so shuffling repeats across evaluations.

        A ``DataLoader`` is constructed with one seeded ``torch.Generator``, and
        **each new iteration advances it**. Without this reset, the second
        evaluation of a chromosome sees a different batch order from the first,
        the gradient operators land on slightly different weights, and the
        objectives differ -- measured at ~1e-3 on ``obj3``, which is enough to
        make NSGA-II selection partly noise.

        Cheap to do and easy to miss, since ``obj1`` and ``obj2`` often round to
        the same value while ``obj3`` quietly moves.
        """
        loaders = [
            self.loaders.forget_train,
            self.loaders.retain_train,
            self.loaders.forget_eval,
            self.loaders.retain_eval,
            self.loaders.test_eval,
            self.loaders.mia_nonmember,
        ]
        for loader in loaders:
            if loader is not None and loader.generator is not None:
                loader.generator.manual_seed(self.seed)

    def is_pristine(self) -> bool:
        """``True`` if the working model currently equals ``theta_original``.

        Used by tests to prove the identity chromosome changed nothing.
        """
        current = self.model.state_dict()
        return all(
            torch.equal(current[name].cpu(), tensor)
            for name, tensor in self._original_state.items()
        )

    # -- evaluation -------------------------------------------------------

    def evaluate(
        self,
        chromosome: Chromosome,
        override_hparams: dict[str, Any] | None = None,
    ) -> SECResult:
        """Evaluate one chromosome and return its objectives and diagnostics.

        Parameters
        ----------
        override_hparams:
            **Calibration only.** Replaces the hyperparameters of every decoded
            action, bypassing the ordinal level -> hyperparameter mapping in the
            lookup table. This exists so the intensity ladder can be probed
            beyond its current values without editing the config mid-sweep;
            ``None`` (the default) is the only setting a search should ever use.
            The override is recorded in the result so a swept row can never be
            mistaken for a normal evaluation.
        """
        started = time.perf_counter()

        # Reseed per evaluation so operator randomness (RL labels, WNOISE draws)
        # depends only on the seed and the chromosome, never on how many
        # evaluations happened to run before this one.
        seed_everything(self.seed, deterministic=self.cfg.get("deterministic", True))
        self._reset_loader_generators()

        strategy = decode(chromosome, self.registry.names)
        model = self._reset_model()

        base = dict(
            canonical_action_key=strategy.canonical_key(),
            chromosome_flat=[int(v) for v in chromosome.to_vector()],
            chromosome_json=chromosome.to_dict(),
            decoded_actions=[a.to_dict() for a in strategy.actions],
            operator_names_used=sorted({a.operator_name for a in strategy.actions}),
            checkpoint_path=self.checkpoint_path,
            split_path=self.split_path,
            seed=self.seed,
            device=self.device,
            original_test_acc=self.original_test_acc,
        )

        if override_hparams is not None:
            base["hparam_override"] = dict(override_hparams)

        try:
            operator_results = self._execute(model, strategy, override_hparams)
        except Exception as exc:  # noqa: BLE001 - any operator failure is a result
            return SECResult(
                status="failed",
                obj1=self.penalty_objectives[0],
                obj2=self.penalty_objectives[1],
                obj3=self.penalty_objectives[2],
                runtime_seconds=time.perf_counter() - started,
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
                **base,
            )

        diverged = [r for r in operator_results if r.diverged]
        if diverged:
            return SECResult(
                status="failed",
                obj1=self.penalty_objectives[0],
                obj2=self.penalty_objectives[1],
                obj3=self.penalty_objectives[2],
                runtime_seconds=time.perf_counter() - started,
                operator_results=[r.to_dict() for r in operator_results],
                error=(
                    "non-finite loss during "
                    + ", ".join(f"{r.operator} on {r.group}" for r in diverged)
                    + " -- chromosome diverged, assigned penalty objectives"
                ),
                **base,
            )

        try:
            result = self._measure(model, base, operator_results, started)
        except Exception as exc:  # noqa: BLE001
            return SECResult(
                status="failed",
                obj1=self.penalty_objectives[0],
                obj2=self.penalty_objectives[1],
                obj3=self.penalty_objectives[2],
                runtime_seconds=time.perf_counter() - started,
                operator_results=[r.to_dict() for r in operator_results],
                error=f"evaluation failed: {type(exc).__name__}: {exc}",
                **base,
            )

        empty_cache()
        return result

    def _execute(
        self,
        model: nn.Module,
        strategy: DecodedStrategy,
        override_hparams: dict[str, Any] | None = None,
    ) -> list[OperatorResult]:
        """Apply the decoded actions in order, group-major, to ``model`` in place."""
        normalize = self.cfg["data"]["normalize"]
        context = OperatorContext(
            loaders=self.loaders,
            registry=self.registry,
            device=self.device,
            num_classes=self.cfg["data"]["num_classes"],
            seed=self.seed,
            batch_cap=self.batch_cap,
            # Boundary Shrink needs these to move FGSM perturbations back into
            # pixel space, where epsilon and clamp(0, 1) are meaningful.
            normalize_mean=tuple(normalize["mean"]),
            normalize_std=tuple(normalize["std"]),
            # Computed once at construction; see _cache_instance_scores.
            instance_scores=self._instance_scores,
            selection_rule=self.selection_rule,
        )

        results: list[OperatorResult] = []
        for action in strategy.actions:
            operator = build_operator(action.family, action.operator_id)
            group = self.registry[action.group_index]

            # Snapshot a group's weights the first time this strategy touches
            # it, before anything modifies them. SalUn restores non-salient
            # coordinates to these values; taking it here (rather than inside
            # the operator) is what lets a smoothing operator see the state
            # from before the gradient operator that preceded it.
            if group.name not in context.group_snapshots:
                context.take_snapshot(model, group)

            hparams = self._resolve_hparams(action, override_hparams)
            results.append(operator.apply(model, context, group, hparams))
        return results

    @staticmethod
    def _resolve_hparams(
        action: Any, override: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Pick the hyperparameters for one action, honouring a calibration override.

        ``override`` may be either a flat hyperparameter dict applied to every
        action, or a per-family map ``{"gradient": {...}, "smoothing": {...}}``
        so that a paired chromosome can hold one action fixed while the other is
        swept. The two forms are distinguished by their keys, which cannot
        collide: no real hyperparameter is named ``gradient`` or ``smoothing``.
        """
        if override is None:
            return action.hparams
        if set(override) <= {"gradient", "smoothing"}:
            return dict(override.get(action.family, action.hparams))
        return dict(override)

    def _measure(
        self,
        model: nn.Module,
        base: dict[str, Any],
        operator_results: list[OperatorResult],
        started: float,
    ) -> SECResult:
        """Forward-pass evaluation of the unlearned model, and the objectives."""
        forget: EvalOutput = evaluate(model, self.loaders.forget_eval, self.device)
        test: EvalOutput = evaluate(model, self.loaders.test_eval, self.device)
        retain: EvalOutput = evaluate(
            model, self.loaders.retain_eval, self.device, collect_per_sample=False
        )

        if self.objective_mode == "loss_kl":
            # f1 = -min(L_f, cap); see forget_loss_objective for why the cap.
            # Supervisor's final formulation. All three are UNBOUNDED.
            #   f1 = -L_f   maximise forget loss
            #   f2 =  L_r   minimise retain loss  (test loss reported separately)
            #   f3 = KL(P_r(D_f) || P(D_f))
            if self.forget_loss_target is not None:
                # v2b: aim AT the retrained reference rather than at the
                # ceiling. Overshooting is penalised the same as undershooting,
                # so the search has no incentive to destroy the model.
                obj1 = forget_loss_band_objective(
                    forget.loss, self.forget_loss_target
                )
            else:
                obj1 = forget_loss_objective(forget.loss, self.forget_loss_cap)
            obj2 = float(retain.loss)
            obj3_value = kl_to_reference(
                model, self.loaders.forget_eval, self._reference_logits, self.device
            )
        elif self.objective_mode == "gap_to_reference":
            obj1 = memorisation_gap_objective(
                forget.accuracy, self.reference_forget_acc
            )
            obj2 = utility_objective(test.accuracy, self.original_test_acc)
            obj3_value = None
        else:
            obj1 = forgetting_objective(forget.accuracy)
            obj2 = utility_objective(test.accuracy, self.original_test_acc)
            obj3_value = None

        # An objective that is not a real number cannot be ranked: every
        # comparison against nan is False, so a nan individual is neither
        # dominated nor dominating, and it would poison the min-max
        # normalisation for the whole generation. This is a genuine failure and
        # must be scored with the penalty vector, NOT let through as "ok".
        #
        # Distinct from the MIA case below: here the objectives themselves are
        # unavailable, so there is nothing to keep.
        for name, value in (("f1", obj1), ("f2", obj2),
                            ("f3", obj3_value if obj3_value is not None else 0.0)):
            if not math.isfinite(value):
                raise ValueError(
                    f"objective {name} is not finite ({value}); the model is "
                    f"numerically destroyed. forget_loss={forget.loss}, "
                    f"retain_loss={retain.loss}"
                )

        # Whether the MIA is load-bearing depends on the mode. In forget_acc and
        # gap_to_reference it IS obj3, so a failure to compute it is a failure of
        # the evaluation. In loss_kl obj3 is the KL divergence and the MIA is a
        # reported diagnostic only -- so a candidate whose f1/f2/f3 all computed
        # fine must not be thrown away just because the attack could not be run.
        #
        # This is not hypothetical: the first loss_kl pilot lost an individual to
        #   "all 'neg_loss' scores were non-finite; the model is too damaged for
        #    a membership attack to be meaningful"
        # even though its three objectives were all available.
        mia_is_objective = obj3_value is None
        if mia_is_objective:
            privacy = self._privacy(model, forget)
            mia_error: str | None = None
        else:
            try:
                privacy = self._privacy(model, forget)
                mia_error = None
            except (ValueError, RuntimeError) as exc:
                # Recorded, not swallowed: the diagnostic is nan and the reason
                # travels with the result, so "no MIA here" is never mistaken
                # for "MIA was 0".
                privacy = None
                mia_error = f"{type(exc).__name__}: {exc}"

        return SECResult(
            status="ok",
            obj1=obj1,
            obj2=obj2,
            obj3=privacy.leakage if obj3_value is None else obj3_value,
            forget_acc=forget.accuracy,
            forget_loss=forget.loss,
            forgetting_score=forgetting_score(forget.accuracy),
            test_acc=test.accuracy,
            test_loss=test.loss,
            utility_loss_norm=(
                utility_objective(test.accuracy, self.original_test_acc)
                if self.objective_mode == "loss_kl" else obj2
            ),
            kl_to_reference=(
                float(obj3_value) if obj3_value is not None else float("nan")
            ),
            objective_mode=self.objective_mode,
            reference_forget_acc=(
                float(self.reference_forget_acc)
                if self.reference_forget_acc is not None
                else float("nan")
            ),
            retain_acc=retain.accuracy,
            retain_loss=retain.loss,
            mia_auc=privacy.auc if privacy is not None else float("nan"),
            privacy_leakage=(
                privacy.leakage if privacy is not None else float("nan")
            ),
            mia_detail=(
                privacy.to_dict() if privacy is not None
                else {"unavailable": mia_error}
            ),
            runtime_seconds=time.perf_counter() - started,
            operator_results=[r.to_dict() for r in operator_results],
            eval_sizes=self.loaders.sizes(),
            **base,
        )

    def _privacy(self, model: nn.Module, forget: EvalOutput) -> PrivacyResult:
        """Run the membership inference attack: ``D_f`` versus held-out non-members."""
        if self.loaders.mia_nonmember is None:
            raise ValueError(
                "no MIA non-member loader was built; set sec.mia_nonmember_size "
                "in the config"
            )
        nonmember = evaluate(model, self.loaders.mia_nonmember, self.device)
        metric = get_privacy_metric(self.privacy_metric_name)
        return metric(
            member_loss=forget.per_sample_loss,
            member_confidence=forget.per_sample_confidence,
            nonmember_loss=nonmember.per_sample_loss,
            nonmember_confidence=nonmember.per_sample_confidence,
            score_type=self.score_type,
        )


# -- persistence ----------------------------------------------------------

def save_result(
    result: SECResult, path: str | Path, overwrite: bool = False
) -> Path:
    """Write one SEC result as JSON.

    Refuses to overwrite by default: SEC results are experimental records, and
    silently replacing one loses evidence. Pass ``overwrite=True`` deliberately.

    Raises
    ------
    FileExistsError
        If the target exists and ``overwrite`` is ``False``.
    """
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists. SEC results are not overwritten by "
            f"default; pass --overwrite (or overwrite=True) if that is intended."
        )
    target.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return target


def append_summary(result: SECResult, path: str | Path) -> Path:
    """Append one row to the CSV summary, writing the header if the file is new.

    Append-only: the summary accumulates across runs and is never rewritten.
    """
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    row = result.to_row()
    is_new = not target.exists()
    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return target
