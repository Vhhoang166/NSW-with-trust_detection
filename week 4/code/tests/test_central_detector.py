"""Week 4 contracts and regression checks against bundled frozen Week 4 fixtures."""
from __future__ import annotations

import ast
import csv
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from NSW_FrankWolfe import (
    AttackType, CentralTrustDetector, ExperimentConfig, GATE_MODES,
    NSWTrustworthySim, trusted_online_allocation,
)
from NSW_FrankWolfe_experiment import parse_args, run_experiments
from validate_outputs import validate_output
from ast_fingerprint import AST_HASH_FORMAT, ast_sha256


def baseline_fixture():
    return json.loads((CODE_DIR / "tests" / "fixtures" / "week4_baseline.json").read_text())


class CentralDetectorTests(unittest.TestCase):
    def test_all_agents_observed_and_beta_is_raw_sum(self):
        detector = CentralTrustDetector(14, .25, .1)
        samples = np.random.default_rng(5).uniform(0, 1, (80, 14))
        for values in samples:
            detector.update_round(values)
        self.assertEqual(detector.rounds_observed, 80)
        self.assertEqual(set(detector.beta), set(range(14)))
        for j in range(14):
            np.testing.assert_array_equal(detector.observations[j], samples[:, j])
            self.assertAlmostEqual(detector.beta[j], math.fsum(samples[:, j]), 12)
        self.assertTrue(all(rate is None for rate in detector.attack_rate_estimates.values()))

    def test_strict_gap_rule_and_flags_can_clear(self):
        detector = CentralTrustDetector(2, 0., .1)
        detector.update_round(np.array([1., 0.]))
        self.assertEqual(detector.flagged_agents, {1})
        self.assertEqual(detector.beta_gap(1), 1.)
        detector.update_round(np.array([0., 1.]))
        self.assertEqual(detector.flagged_agents, set())

    def test_threshold_matches_documented_round_index(self):
        detector = CentralTrustDetector(14, .25, .1)
        for k in (1, 2, 20, 2000):
            self.assertAlmostEqual(detector.threshold(k - 1),
                                   .25 * math.sqrt(1.1 * k * math.log(k + 1)))

    def test_bad_round_rejected_before_any_state_mutation(self):
        detector = CentralTrustDetector(2, .25, .1)
        detector.update_round(np.array([.4, .7]))
        for bad in ([.1], [.1, .2, .3], [[.1, .2]], [np.nan, .2],
                    [.1, np.inf], [-.1, .5], [.1, 1.1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                detector.update_round(bad)
            self.assertEqual(detector.beta, {0: .4, 1: .7})
            self.assertEqual(detector.rounds_observed, 1)
            self.assertEqual(detector.observations, {0: [.4], 1: [.7]})

    def test_replaying_observations_reproduces_inference_without_labels(self):
        sim = NSWTrustworthySim(ExperimentConfig(n_rounds=90))
        sim.run()
        replay = CentralTrustDetector(sim.n, sim.cfg.xi_0, sim.cfg.epsilon)
        for t in range(90):
            replay.update_round(np.array([
                sim.detector.observations[j][t] for j in range(sim.n)
            ]))
            self.assertEqual(replay.flagged_agents, set(sim.history[t]["detected"]))
        self.assertEqual(replay.beta, sim.detector.beta)
        self.assertEqual(list(inspect.signature(replay.update_round).parameters),
                         ["observations"])
        self.assertFalse(hasattr(replay, "attack_counts"))


class SimulationTests(unittest.TestCase):
    def test_exactly_one_generator_call_per_agent_per_round(self):
        sim = NSWTrustworthySim(ExperimentConfig(n_rounds=30))
        with patch.object(sim, "_trust_observation", wraps=sim._trust_observation) as generate:
            sim.run()
        self.assertEqual(generate.call_count, 30 * 14)
        self.assertEqual([call.args[0] for call in generate.call_args_list],
                         list(range(14)) * 30)
        np.testing.assert_array_equal(sim.observation_counts, np.full(14, 30))
        self.assertFalse(hasattr(sim, "detectors"))
        self.assertFalse(hasattr(sim, "last_votes"))

    def test_excluded_agents_keep_receiving_observations_and_zero_allocation(self):
        sim = NSWTrustworthySim(ExperimentConfig(
            n_rounds=30, base_attack_prob=1., trust_std=0., xi_0=0.,
        ))
        for t in range(30):
            row = sim.step(t)
            self.assertEqual(set(row["excluded"]), sim.mal_set)
            self.assertEqual(set(row["detected"]), sim.mal_set)
            self.assertEqual(float(sim.last_allocation[sim.mal_ids].sum()), 0.)
            self.assertEqual(float(sim.last_set_aside[sim.mal_ids].sum()), 0.)
            self.assertEqual(float(sim.last_greedy[sim.mal_ids].sum()), 0.)
            self.assertAlmostEqual(sim.last_allocation.sum(), 1.)
            self.assertTrue(np.all(sim.last_allocation >= 0.))
        sim.validate_observation_history()
        self.assertTrue(all(len(v) == 30 for v in sim.detector.observations.values()))

    def test_no_attacks_equal_trust_has_no_flags(self):
        sim = NSWTrustworthySim(ExperimentConfig(
            n_rounds=40, base_attack_prob=0., trust_std=0.,
        ))
        sim.run()
        self.assertTrue(all(not row["detected"] for row in sim.history))
        self.assertTrue(all(not row["attacking"] for row in sim.ground_truth_trace))

    def test_ground_truth_is_actual_prefix_fraction_and_never_an_estimate(self):
        sim = NSWTrustworthySim(ExperimentConfig(n_rounds=80))
        sim.run()
        counts = np.zeros(14, dtype=int)
        for row in sim.ground_truth_trace:
            j = row["agent_id"]
            counts[j] += int(row["attacking"])
            self.assertEqual(row["true_attack_probability"], .75 if j >= 10 else 0.)
            self.assertEqual(row["realized_attack_fraction"], counts[j] / row["round"])
        self.assertTrue(all(rate is None for rate in sim.detector.attack_rate_estimates.values()))

    def test_paired_allocation_controls_share_observations_and_attack_draws(self):
        sims = [NSWTrustworthySim(ExperimentConfig(n_rounds=40, gate_mode=mode))
                for mode in ("none", "detector", "oracle")]
        for sim in sims:
            sim.run()
        for sim in sims[1:]:
            self.assertEqual(sims[0].observation_trace, sim.observation_trace)
            self.assertEqual(
                [{key: value for key, value in row.items() if key != "true_greedy_utility"}
                 for row in sims[0].ground_truth_trace],
                [{key: value for key, value in row.items() if key != "true_greedy_utility"}
                 for row in sim.ground_truth_trace],
            )
            for m in sim.mal_ids:
                self.assertEqual(sims[0].mal_agents[m].attack_history,
                                 sim.mal_agents[m].attack_history)

    def test_truthful_control_has_zero_attack_probability_and_fraction(self):
        sim = NSWTrustworthySim(ExperimentConfig(n_rounds=20, gate_mode="truthful"))
        sim.run()
        self.assertTrue(all(not row["attacking"] and row["true_attack_probability"] == 0.
                            and row["realized_attack_fraction"] == 0.
                            for row in sim.ground_truth_trace))

    def test_reproducible_same_seed(self):
        a = NSWTrustworthySim(ExperimentConfig(n_rounds=30, seed=55))
        b = NSWTrustworthySim(ExperimentConfig(n_rounds=30, seed=55))
        a.run(); b.run()
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.observation_trace, b.observation_trace)
        self.assertEqual(a.agent_trace, b.agent_trace)

    def test_rounds_cannot_be_skipped_or_repeated_and_run_resumes(self):
        sim = NSWTrustworthySim(ExperimentConfig(n_rounds=3))
        with self.assertRaises(ValueError):
            sim.step(1)
        sim.step(0)
        with self.assertRaises(ValueError):
            sim.step(0)
        sim.run()
        sim.run()
        self.assertEqual(len(sim.observation_trace), 3 * 14)
        with self.assertRaises(ValueError):
            sim.step(3)

    def test_empty_eligible_set_holds_whole_budget(self):
        allocation, set_aside, greedy = trusted_online_allocation(
            np.ones(14), [], np.ones(14), np.zeros(14)
        )
        for vector in (allocation, set_aside, greedy):
            np.testing.assert_array_equal(vector, np.zeros(14))

    def test_non_byzantine_scenarios_are_deferred(self):
        for attack in (AttackType.BURST, AttackType.REPUTATION_POISON,
                       AttackType.TRUST_MIMICRY, AttackType.COMPOUND):
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                ExperimentConfig(attack_type=attack)


class FrozenWeek4RegressionTests(unittest.TestCase):
    def test_valuation_allocation_and_attacker_code_is_unchanged(self):
        fixture = baseline_fixture()
        self.assertEqual(fixture["ast_hash_format"], AST_HASH_FORMAT)
        expected = fixture["ast_sha256"]
        tree = ast.parse((CODE_DIR / "NSW_FrankWolfe.py").read_text())
        actual = {node.name: ast_sha256(node)
                  for node in tree.body if getattr(node, "name", None) in expected}
        self.assertEqual(actual, expected)

    def test_frozen_defaults_retained(self):
        # Enum str values serialize as strings in the fixture.
        actual = json.loads(json.dumps(vars(ExperimentConfig())))
        self.assertEqual(actual, baseline_fixture()["defaults"])

    def test_unchanged_allocation_controls_match_frozen_rounds(self):
        for mode, expected in baseline_fixture()["controls"].items():
            with self.subTest(mode=mode):
                sim = NSWTrustworthySim(ExperimentConfig(n_rounds=40, gate_mode=mode))
                np.testing.assert_allclose(sim.true_vals, expected["true_vals"], rtol=0, atol=1e-14)
                np.testing.assert_allclose(sim.predicted_totals, expected["predicted_totals"], rtol=0, atol=1e-14)
                for t, row in enumerate(expected["rounds"]):
                    sim.step(t)
                    for key in ("last_reports", "last_allocation", "true_utilities"):
                        np.testing.assert_allclose(getattr(sim, key), row[key], rtol=1e-12, atol=1e-14)


class RunnerTests(unittest.TestCase):
    def test_default_runner_is_byzantine_and_separate_week4_outputs(self):
        args = parse_args([])
        self.assertEqual(args.attacks, ["byzantine"])
        self.assertEqual(args.rounds, 2000)
        self.assertEqual(args.trials, 10)
        self.assertEqual(args.modes, list(GATE_MODES))
        self.assertEqual(args.output_dir.parent, CODE_DIR.parent / "visualization")
        self.assertEqual(args.output_dir.name, "outputs_central_byzantine")

    def test_exported_csv_invariants_and_truth_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            run_experiments(16, 2, [AttackType.BYZANTINE], list(GATE_MODES), output)
            tables = {}
            for name in ("observations", "ground_truth", "agent_trace"):
                with (output / f"{name}.csv").open() as handle:
                    tables[name] = list(csv.DictReader(handle))
                self.assertEqual(len(tables[name]), 16 * 14 * 2 * 4)
                keys = [(r["gate_mode"], r["trial"], r["seed"], r["round"], r["agent_id"])
                        for r in tables[name]]
                self.assertEqual(len(set(keys)), len(keys))
            self.assertTrue({"trial", "seed", "round", "agent_id", "trust_observation",
                             "cumulative_trust"}.issubset(tables["observations"][0]))
            self.assertFalse({"attacking", "true_attack_probability", "realized_attack_fraction",
                              "is_malicious", "true_valuation"} & tables["observations"][0].keys())
            self.assertFalse({"votes_post", "votes_required"} & tables["agent_trace"][0].keys())
            sums, counts = {}, {}
            for row in tables["observations"]:
                key = (row["gate_mode"], row["trial"], row["agent_id"])
                sums[key] = sums.get(key, 0.) + float(row["trust_observation"])
                counts[key] = counts.get(key, 0) + 1
                self.assertAlmostEqual(float(row["cumulative_trust"]), sums[key], 12)
            self.assertEqual(set(counts.values()), {16})
            round_allocations = {}
            for row in tables["agent_trace"]:
                allocation = float(row["allocation_round"])
                self.assertGreaterEqual(allocation, 0.)
                self.assertAlmostEqual(allocation, float(row["set_aside_allocation_round"])
                                       + float(row["greedy_allocation_round"]), 12)
                if row["excluded"] == "True":
                    self.assertEqual(allocation, 0.)
                key = (row["gate_mode"], row["trial"], row["round"])
                round_allocations[key] = round_allocations.get(key, 0.) + allocation
            for allocation in round_allocations.values():
                self.assertAlmostEqual(allocation, 1., 12)
            metadata = json.loads((output / "run_metadata.json").read_text())
            self.assertEqual(metadata["week"], 4)
            self.assertEqual(metadata["status"], "complete")
            self.assertFalse(metadata["ground_truth_is_estimator_input"])
            checked = validate_output(output)
            self.assertEqual(checked["rows_per_agent_table"], 16 * 14 * 2 * 4)
            self.assertEqual(checked["excluded_nonzero_allocation_rows"], 0)
            # A missing exported observation must not pass the independent audit.
            path = output / "observations.csv"
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n")
            with self.assertRaises(ValueError):
                validate_output(output)


if __name__ == "__main__":
    unittest.main()
