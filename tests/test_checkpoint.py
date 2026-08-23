"""Tests for search checkpointing -- the resume path for a 9.6-hour run.

A checkpoint is only worth having if a resumed run is *equivalent* to an
uninterrupted one rather than merely functional. That distinction drives every
test here: it is not enough that ``load_state`` returns something, the restored
RNG must produce the same draws, the restored history must still contain the
pre-resume generations, and a config that changes what an objective MEANS must
be refused rather than silently continued.

The resume path was also exercised end to end through the CLI (a 4x3 run
stopped after generation 1 and resumed, matching the uninterrupted run exactly).
That check does not survive as regression coverage, which is what this file is
for. Nothing here touches a model, a checkpoint file or the GPU: the state is
built by hand, so the whole module runs in well under a second.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from medus.chromosome import Chromosome, ChromosomeBounds
from medus.evolutionary import (
    CHECKPOINT_VERSION,
    PopulationEvaluator,
    ResumeMismatch,
    SearchState,
    assert_compatible,
    build_fingerprint,
    load_state,
    record_from_dict,
    restore_population,
    save_state,
)
from medus.evolutionary.population import EvaluationRecord

L = 6
GROUP_NAMES = ["stem", "layer1", "layer2", "layer3", "layer4", "fc"]


@pytest.fixture()
def bounds() -> ChromosomeBounds:
    return ChromosomeBounds.from_registry(n_groups=L, implemented_only=True)


@pytest.fixture()
def fingerprint() -> dict:
    """A fingerprint matching the real 50 x 100 run's settings."""
    return {
        "objective_mode": "loss_kl",
        "forget_loss_cap": 2.302585092994046,  # ln(10)
        "reference_checkpoint": "results/checkpoints/cifar10_resnet18_seed42_retain_dr_final.pt",
        "population_size": 50,
        "generations": 100,
        "seed": 42,
        "crossover_probability": 0.9,
        "mutation_probability": 0.1,
        "p_active": 0.5,
        "normalise_objectives": True,
    }


def make_state(bounds: ChromosomeBounds, fingerprint: dict, *, generation: int = 3) -> SearchState:
    """A populated, realistic state -- not an empty shell.

    Every field is given a distinguishable value so a round-trip that drops or
    reorders one is detectable, rather than passing because both sides are empty.
    """
    rng = np.random.default_rng(42)
    population = [
        Chromosome.random(bounds, rng).to_vector().tolist() for _ in range(4)
    ]
    objectives = [
        (-0.5, 0.10, 0.20),
        (-1.5, 0.30, 0.40),
        (-2.0, 0.55, 0.60),
        (1.0e6, 1.0e6, 1.0e6),  # a penalty row, which must survive verbatim
    ]
    records = [
        EvaluationRecord(
            generation=g,
            individual=i,
            canonical_key=f"key-{g}-{i}",
            cached=bool(i % 2),
            status="ok",
            obj1=-float(i),
            obj2=float(i) / 10,
            obj3=float(i) / 100,
            runtime_seconds=8.15,
            n_actions=i + 1,
            operators="GA|SALUN",
            chromosome=population[i],
            active_groups="stem|fc",
        ).__dict__
        for g in range(generation)
        for i in range(2)
    ]
    history = [
        {
            "generation": g,
            "evaluated": 4,
            "cache_hits": 1,
            "failures": 0,
            "wall_time": 32.5,
            "n_fronts": 2,
            "front_sizes": [3, 1],
            "best_f1_forget": -2.0,
            "worst_f1_forget": -0.5,
        }
        for g in range(generation)
    ]
    return SearchState(
        version=CHECKPOINT_VERSION,
        generation=generation,
        population=population,
        objectives=objectives,
        rng_state=rng.bit_generator.state,
        history=history,
        records=records,
        cache={"key-a": (-1.0, 0.2, 0.3), "key-b": (-2.0, 0.4, 0.5)},
        cached_status={"key-a": "ok", "key-b": "failed"},
        counters={"generation": generation, "evaluated": 6, "cache_hits": 2, "failures": 1},
        fingerprint=fingerprint,
        results_dir="results/nsga2/full",
        elapsed_seconds=1234.5,
    )


# -- round trip -------------------------------------------------------------


class TestRoundTrip:
    def test_every_field_survives_save_and_load(self, tmp_path, bounds, fingerprint):
        state = make_state(bounds, fingerprint)
        path = save_state(tmp_path / "search_state.pkl", state)
        loaded = load_state(path)

        assert loaded.version == state.version
        assert loaded.generation == state.generation
        assert loaded.population == state.population
        assert loaded.objectives == state.objectives
        assert loaded.history == state.history
        assert loaded.records == state.records
        assert loaded.cache == state.cache
        assert loaded.cached_status == state.cached_status
        assert loaded.counters == state.counters
        assert loaded.fingerprint == state.fingerprint
        assert loaded.results_dir == state.results_dir
        assert loaded.elapsed_seconds == pytest.approx(state.elapsed_seconds)

    def test_penalty_objectives_are_not_rounded_away(self, tmp_path, bounds, fingerprint):
        """1e6 rows must come back as 1e6.

        In an unbounded mode a penalty row is the marker for a crashed
        evaluation. If a round trip degraded it, a crash would re-enter the
        front looking like a merely-bad result.
        """
        state = make_state(bounds, fingerprint)
        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        assert loaded.objectives[-1] == (1.0e6, 1.0e6, 1.0e6)

    def test_json_sidecar_is_readable_without_unpickling(self, tmp_path, bounds, fingerprint):
        import json

        state = make_state(bounds, fingerprint)
        path = save_state(tmp_path / "search_state.pkl", state)
        summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

        assert summary["generation"] == 3
        assert summary["population_size"] == 4
        assert summary["evaluations_recorded"] == len(state.records)
        assert summary["cache_entries"] == 2
        assert summary["fingerprint"]["objective_mode"] == "loss_kl"

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_state(tmp_path / "nothing.pkl")

    def test_parent_directory_is_created(self, tmp_path, bounds, fingerprint):
        target = tmp_path / "deep" / "nested" / "search_state.pkl"
        save_state(target, make_state(bounds, fingerprint))
        assert target.is_file()


# -- the .prev fallback -----------------------------------------------------


class TestPreviousCheckpointFallback:
    """A process killed *during* a write must not destroy the run it protects."""

    def test_second_save_moves_the_first_to_prev(self, tmp_path, bounds, fingerprint):
        path = tmp_path / "search_state.pkl"
        save_state(path, make_state(bounds, fingerprint, generation=1))
        save_state(path, make_state(bounds, fingerprint, generation=2))

        previous = path.with_suffix(path.suffix + ".prev")
        assert previous.is_file()
        assert load_state(path).generation == 2
        assert pickle.loads(previous.read_bytes())["generation"] == 1

    def test_truncated_checkpoint_falls_back_to_prev(self, tmp_path, bounds, fingerprint, capsys):
        path = tmp_path / "search_state.pkl"
        save_state(path, make_state(bounds, fingerprint, generation=1))
        save_state(path, make_state(bounds, fingerprint, generation=2))

        # Simulate a kill mid-write: the newest file exists but is half-written.
        full = path.read_bytes()
        path.write_bytes(full[: len(full) // 2])

        loaded = load_state(path)
        assert loaded.generation == 1, "should have fallen back to the previous checkpoint"

        out = capsys.readouterr().out
        assert "unreadable" in out and "fallback" in out, (
            "a silent fallback would hide the loss of a generation's work"
        )

    def test_empty_checkpoint_falls_back_to_prev(self, tmp_path, bounds, fingerprint):
        path = tmp_path / "search_state.pkl"
        save_state(path, make_state(bounds, fingerprint, generation=1))
        save_state(path, make_state(bounds, fingerprint, generation=2))
        path.write_bytes(b"")

        assert load_state(path).generation == 1

    def test_both_corrupted_raises_rather_than_returning_junk(self, tmp_path, bounds, fingerprint):
        path = tmp_path / "search_state.pkl"
        save_state(path, make_state(bounds, fingerprint, generation=1))
        save_state(path, make_state(bounds, fingerprint, generation=2))
        path.write_bytes(b"garbage")
        path.with_suffix(path.suffix + ".prev").write_bytes(b"garbage")

        with pytest.raises(ResumeMismatch, match="unreadable"):
            load_state(path)

    def test_a_failed_write_leaves_no_temp_files(self, tmp_path, bounds, fingerprint):
        """An unpicklable payload must not litter .tmp files next to the state."""
        state = make_state(bounds, fingerprint)
        state.cache = {"bad": lambda: None}  # type: ignore[dict-item]

        with pytest.raises(BaseException):
            save_state(tmp_path / "search_state.pkl", state)

        assert not list(tmp_path.glob("*.tmp"))

    def test_version_mismatch_is_refused(self, tmp_path, bounds, fingerprint):
        path = tmp_path / "search_state.pkl"
        state = make_state(bounds, fingerprint)
        state.version = CHECKPOINT_VERSION + 1
        save_state(path, state)

        with pytest.raises(ResumeMismatch, match="different layout"):
            load_state(path)


# -- the config fingerprint -------------------------------------------------


class TestFingerprintGuard:
    def test_identical_config_is_accepted(self, bounds, fingerprint):
        assert_compatible(make_state(bounds, fingerprint), dict(fingerprint))

    @pytest.mark.parametrize(
        "key, changed",
        [
            ("objective_mode", "forget_acc"),
            ("forget_loss_cap", None),
            ("reference_checkpoint", "results/checkpoints/other.pt"),
            ("population_size", 20),
            ("generations", 5),
            ("seed", 7),
            ("crossover_probability", 0.5),
            ("mutation_probability", 0.5),
            ("p_active", 0.9),
            ("normalise_objectives", False),
        ],
    )
    def test_each_fingerprint_key_is_actually_checked(self, bounds, fingerprint, key, changed):
        """Every key in FINGERPRINT_KEYS must be load-bearing.

        A key listed but never compared would give false confidence -- the guard
        would appear to cover a setting it silently ignores.
        """
        requested = dict(fingerprint)
        requested[key] = changed

        with pytest.raises(ResumeMismatch, match="refusing to resume"):
            assert_compatible(make_state(bounds, fingerprint), requested)

    def test_the_error_names_the_offending_keys_and_both_values(self, bounds, fingerprint):
        requested = dict(fingerprint)
        requested["objective_mode"] = "forget_acc"
        requested["population_size"] = 20

        with pytest.raises(ResumeMismatch) as excinfo:
            assert_compatible(make_state(bounds, fingerprint), requested)

        message = str(excinfo.value)
        assert "objective_mode" in message and "population_size" in message
        assert "'loss_kl'" in message and "'forget_acc'" in message
        assert "50" in message and "20" in message

    def test_build_fingerprint_pulls_from_both_config_sections(self):
        search_cfg = {
            "population_size": 50,
            "generations": 100,
            "seed": 42,
            "crossover_probability": 0.9,
            "mutation_probability": 0.1,
            "p_active": 0.5,
            "normalise_objectives": True,
            "unrelated_key": "ignored",
        }
        sec_cfg = {
            "objective_mode": "loss_kl",
            "forget_loss_cap": 2.302585092994046,
            "reference_checkpoint": "ref.pt",
            "batch_size": 128,  # not fingerprinted: it cannot change a meaning
        }
        got = build_fingerprint(search_cfg, sec_cfg)

        assert got["objective_mode"] == "loss_kl"
        assert got["population_size"] == 50
        assert "unrelated_key" not in got
        assert "batch_size" not in got

    def test_absent_keys_compare_as_none_rather_than_raising(self):
        """A sparse config must produce a comparable fingerprint, not a KeyError."""
        got = build_fingerprint({}, {})
        assert got["objective_mode"] is None
        assert got["forget_loss_cap"] is None


# -- RNG state --------------------------------------------------------------


class TestRNGRestoration:
    """Without the generator state, ``seed: 42`` stops meaning anything."""

    def test_restored_generator_continues_the_same_stream(self, tmp_path, bounds, fingerprint):
        rng = np.random.default_rng(42)
        rng.integers(0, 100, size=50)  # advance it well past its seeded start

        state = make_state(bounds, fingerprint)
        state.rng_state = rng.bit_generator.state
        expected = rng.integers(0, 100, size=20).tolist()

        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        restored = np.random.default_rng()
        restored.bit_generator.state = loaded.rng_state

        assert restored.integers(0, 100, size=20).tolist() == expected

    def test_a_freshly_seeded_generator_would_NOT_match(self, bounds, fingerprint):
        """The negative control: this is the bug the rng_state field prevents.

        If this ever passes, the test above proves nothing -- it would mean the
        saved state happened to coincide with a fresh seeding.
        """
        rng = np.random.default_rng(42)
        rng.integers(0, 100, size=50)
        expected = rng.integers(0, 100, size=20).tolist()

        naive = np.random.default_rng(42)  # what a resume without rng_state does
        assert naive.integers(0, 100, size=20).tolist() != expected

    def test_restored_generator_produces_identical_chromosomes(
        self, tmp_path, bounds, fingerprint
    ):
        """The stream matters because offspring are drawn from it."""
        rng = np.random.default_rng(42)
        [Chromosome.random(bounds, rng) for _ in range(4)]

        state = make_state(bounds, fingerprint)
        state.rng_state = rng.bit_generator.state
        expected = [Chromosome.random(bounds, rng).to_vector().tolist() for _ in range(4)]

        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        restored = np.random.default_rng()
        restored.bit_generator.state = loaded.rng_state
        got = [Chromosome.random(bounds, restored).to_vector().tolist() for _ in range(4)]

        assert got == expected


# -- population, history and cache ------------------------------------------


class TestPopulationRestoration:
    def test_chromosomes_round_trip_through_gene_vectors(self, tmp_path, bounds, fingerprint):
        state = make_state(bounds, fingerprint)
        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        restored = restore_population(loaded, bounds)

        assert len(restored) == 4
        assert all(isinstance(c, Chromosome) for c in restored)
        for chromosome, vector in zip(restored, state.population):
            assert chromosome.to_vector().tolist() == vector

    def test_restored_chromosomes_decode_identically(self, tmp_path, bounds, fingerprint):
        """Gene equality is not the point -- decoding to the same strategy is."""
        from medus.chromosome import decode

        state = make_state(bounds, fingerprint)
        original = [Chromosome.from_vector(np.array(v), bounds) for v in state.population]

        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        for before, after in zip(original, restore_population(loaded, bounds)):
            assert (
                decode(after, GROUP_NAMES).canonical_key()
                == decode(before, GROUP_NAMES).canonical_key()
            )


class TestHistoryRestoration:
    def test_generation_records_rebuild_from_their_dict_form(self, tmp_path, bounds, fingerprint):
        state = make_state(bounds, fingerprint)
        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        records = [record_from_dict(row) for row in loaded.history]

        assert [r.generation for r in records] == [0, 1, 2]
        assert records[0].evaluated == 4
        assert records[0].cache_hits == 1
        assert records[0].front_sizes == [3, 1]
        assert records[0].best_per_objective["f1_forget"] == -2.0
        assert records[0].worst_per_objective["f1_forget"] == -0.5

    def test_pipe_joined_front_sizes_are_parsed_back(self):
        """History read back from CSV arrives as a string, not a list."""
        record = record_from_dict({"generation": 0, "front_sizes": "3|1|2"})
        assert record.front_sizes == [3, 1, 2]

    def test_pre_resume_generations_are_not_lost(self, tmp_path, bounds, fingerprint):
        """The whole point of saving records: the final CSV must be complete.

        A resume that kept only post-resume rows would silently corrupt every
        runtime statistic and the selectivity analysis computed from them.
        """
        state = make_state(bounds, fingerprint)
        loaded = load_state(save_state(tmp_path / "s.pkl", state))

        generations = sorted({row["generation"] for row in loaded.records})
        assert generations == [0, 1, 2]
        assert len(loaded.records) == 6


class TestEvaluatorCacheRestoration:
    def test_export_import_restores_cache_records_and_counters(self):
        evaluator = PopulationEvaluator(sec=None, cache_objectives=True)  # type: ignore[arg-type]
        evaluator.generation = 3
        evaluator.evaluated = 11
        evaluator.cache_hits = 2
        evaluator.failures = 1
        evaluator._cache = {"key-a": (-1.0, 0.2, 0.3)}
        evaluator._cached_status = {"key-a": "ok"}
        evaluator.records = [
            EvaluationRecord(
                generation=0,
                individual=0,
                canonical_key="key-a",
                cached=False,
                status="ok",
                obj1=-1.0,
                obj2=0.2,
                obj3=0.3,
                runtime_seconds=8.0,
                n_actions=2,
                operators="GA|SALUN",
                chromosome=[0] * (5 * L),
            )
        ]

        fresh = PopulationEvaluator(sec=None, cache_objectives=True)  # type: ignore[arg-type]
        fresh.import_state(evaluator.export_state())

        assert fresh._cache == evaluator._cache
        assert fresh._cached_status == evaluator._cached_status
        assert fresh.records == evaluator.records
        assert (fresh.generation, fresh.evaluated, fresh.cache_hits, fresh.failures) == (3, 11, 2, 1)

    def test_state_survives_a_pickle_round_trip(self, tmp_path, bounds, fingerprint):
        """The evaluator's state travels inside the checkpoint, so it must
        survive the same trip the checkpoint takes."""
        evaluator = PopulationEvaluator(sec=None, cache_objectives=True)  # type: ignore[arg-type]
        evaluator._cache = {"key-a": (-1.0, 0.2, 0.3), "key-b": (-2.0, 0.4, 0.5)}
        evaluator._cached_status = {"key-a": "ok", "key-b": "failed"}
        evaluator.cache_hits = 7

        exported = evaluator.export_state()
        state = make_state(bounds, fingerprint)
        state.cache = exported["cache"]
        state.cached_status = exported["cached_status"]
        state.records = exported["records"]
        state.counters = exported["counters"]

        loaded = load_state(save_state(tmp_path / "s.pkl", state))
        fresh = PopulationEvaluator(sec=None, cache_objectives=True)  # type: ignore[arg-type]
        fresh.import_state(
            {
                "cache": loaded.cache,
                "cached_status": loaded.cached_status,
                "records": loaded.records,
                "counters": loaded.counters,
            }
        )

        assert fresh._cache == evaluator._cache
        assert fresh._cached_status == evaluator._cached_status
        assert fresh.cache_hits == 7

    def test_import_of_an_empty_state_is_harmless(self):
        """Losing the cache costs GPU time but must never be an error."""
        evaluator = PopulationEvaluator(sec=None, cache_objectives=True)  # type: ignore[arg-type]
        evaluator.import_state({})

        assert evaluator._cache == {}
        assert evaluator.records == []
        assert (evaluator.generation, evaluator.evaluated) == (0, 0)
