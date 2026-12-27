from __future__ import annotations
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from trust_mpe import estimate_no_attack_proportion, estimate_attack_rate, RateEstimate
from trust_calibration import (generate_calibration, HistogramAcceptance, oracle_acceptance,
                               clipped_normal_density_or_mass)
from rate_detector import RateInference
from NSW_FrankWolfe import CentralTrustDetector, NSWTrustworthySim, ExperimentConfig
from calibrate_thresholds import calibrate_thresholds
from vendor.sumpe.sumpe import rejection_sample


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.f = np.linspace(.1, .8, 100)
        self.h = np.linspace(.2, .9, 120)

    def test_negative_prior_convention_and_targets(self):
        with patch("trust_mpe.tice_wrapper", return_value=.25) as wrapper:
            self.assertEqual(estimate_no_attack_proportion(self.f, self.h), .75)
        data, target = wrapper.call_args.args
        np.testing.assert_array_equal(data[:, 0], np.concatenate([self.h, self.f]))
        np.testing.assert_array_equal(target, [0]*120+[1]*100)

    def test_correction_before_complement_and_H_unchanged(self):
        f, h = self.f.copy(), self.h.copy()
        with patch("trust_mpe.estimate_no_attack_proportion", return_value=.8) as base:
            result = estimate_attack_rate(f, h, "sumpe_estimated",
                                          acceptance_probability=np.full(100, .5), seed=6)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.c_hat, result.n_retained/100)
        self.assertAlmostEqual(result.attack_rate_estimate, 1-result.c_hat*.8)
        self.assertNotAlmostEqual(result.attack_rate_estimate, result.c_hat*(1-.8))
        np.testing.assert_array_equal(base.call_args.args[1], self.h)
        np.testing.assert_array_equal(f, self.f)
        np.testing.assert_array_equal(h, self.h)

    def test_global_numpy_state_restored(self):
        np.random.seed(96)
        state = np.random.get_state()
        estimate_no_attack_proportion(self.f, self.h, seed=10)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])

    def test_all_acceptance_one_equals_original(self):
        a = estimate_attack_rate(self.f, self.h, seed=9)
        b = estimate_attack_rate(self.f, self.h, "sumpe_estimated",
                                acceptance_probability=np.ones(100), seed=9)
        self.assertEqual(a.status, "ok")
        self.assertEqual(a.attack_rate_estimate, b.attack_rate_estimate)
        self.assertEqual(b.c_hat, 1.)

    def test_seeded_suMPE_is_reproducible(self):
        results = [estimate_attack_rate(self.f, self.h, "sumpe_estimated",
                        acceptance_probability=np.full(100, .7), seed=41) for _ in range(2)]
        first, second = (r.to_dict() for r in results)
        first.pop("elapsed_seconds"); second.pop("elapsed_seconds")
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "ok")

    def test_no_retained_is_failure_not_zero_rate(self):
        result = estimate_attack_rate(self.f, self.h, "sumpe_oracle",
                                      acceptance_probability=np.zeros(100))
        self.assertEqual(result.status, "no_retained_samples")
        self.assertIsNone(result.attack_rate_estimate)
        self.assertTrue(result.error)

    def test_small_retention_or_estimator_failure_is_explicit(self):
        with patch("trust_mpe.estimate_no_attack_proportion", side_effect=ValueError("baseline failed")):
            result = estimate_attack_rate(self.f, self.h)
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.attack_rate_estimate)
        self.assertIn("baseline failed", result.error)

    def test_beta_sequence_cannot_be_used_as_raw_trust(self):
        result = estimate_attack_rate(np.cumsum(self.f), self.h)
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.attack_rate_estimate)


class AcceptanceTests(unittest.TestCase):
    def test_oracle_endpoint_atoms_and_interior(self):
        x, p = np.array([0., .6, 1.]), .75
        alpha = oracle_acceptance(x, p, .63, .52, .14)
        h0, g0 = ndtr(-.63/.14), ndtr(-.52/.14)
        h1, g1 = ndtr((.63-1)/.14), ndtr((.52-1)/.14)
        self.assertAlmostEqual(alpha[0], (1-p)*h0/((1-p)*h0+p*g0))
        self.assertAlmostEqual(alpha[-1], (1-p)*h1/((1-p)*h1+p*g1))
        self.assertFalse(np.allclose(alpha, x))
        np.testing.assert_array_equal(oracle_acceptance(x, 0, .63, .52, .14), np.ones(3))
        np.testing.assert_array_equal(oracle_acceptance(x, 1, .63, .52, .14), np.zeros(3))

    def test_population_oracle_retained_H_and_corrected_rate(self):
        for p in (.1, .5, .75):
            def retained_mass(x):
                h = clipped_normal_density_or_mass(x, .63, .14)
                g = clipped_normal_density_or_mass(x, .52, .14)
                a = oracle_acceptance([x], p, .63, .52, .14)[0]
                self.assertAlmostEqual(float(a*((1-p)*h+p*g)), float((1-p)*h), 12)
                return float(a*((1-p)*h+p*g))
            c = quad(retained_mass, 0, 1)[0]+retained_mass(0)+retained_mass(1)
            self.assertAlmostEqual(c, 1-p, 10)
            self.assertAlmostEqual(1-c*1., p, 10)  # F_tilde=H => maximum kappa=1.

    def test_learned_target_prior_adjustment_not_balanced_source_posterior(self):
        h = np.array([.8]*800+[.2]*200)
        g = np.array([.8]*200+[.2]*800)
        model = HistogramAcceptance(h, g, smoothing=.01)
        f = np.array([.8]*350+[.2]*650)
        alpha, p = model.posterior(f)
        self.assertAlmostEqual(p, .75, places=3)
        self.assertAlmostEqual(alpha[0], (.25*.8)/(.25*.8+.75*.2), places=3)
        self.assertAlmostEqual(alpha[-1], (.25*.2)/(.25*.2+.75*.8), places=3)
        self.assertGreater(abs(alpha[0]-.8), .1)

    def test_reference_has_independent_reproducible_stream(self):
        a = generate_calibration(seed=42, size=1000)
        b = generate_calibration(seed=42, size=1000)
        self.assertEqual(a.hashes(), b.hashes())
        self.assertNotEqual(a.hashes()["reference"], a.hashes()["labeled_no_attack"])
        evaluation = NSWTrustworthySim(ExperimentConfig(seed=42, n_rounds=72, base_attack_prob=0))
        evaluation.run()
        values = np.array([row["trust_observation"] for row in evaluation.observation_trace])[:1000]
        self.assertFalse(np.array_equal(a.reference, values))

    def test_oracle_sampling_preserves_full_history(self):
        rng = np.random.default_rng(6)
        p = .75
        attack = rng.random(50000) < p
        f = np.clip(rng.normal(np.where(attack, .52, .63), .14), 0, 1)
        original = f.copy()
        alpha = oracle_acceptance(f, p, .63, .52, .14)
        kept, mask, c = rejection_sample(f, alpha, rng=np.random.default_rng(7))
        self.assertLess(abs(c-(1-p)), .01)
        self.assertLess(abs(float(kept.mean())-.63), .01)
        np.testing.assert_array_equal(f, original)
        self.assertEqual(len(kept), int(mask.sum()))


class CheckpointTests(unittest.TestCase):
    def test_warmup_checkpoints_per_agent_and_held_estimate(self):
        engine = RateInference(np.linspace(.1,.9,100), "original_mpe", .3,
                               warmup=30, interval=10)
        detector = CentralTrustDetector(2, .25, .1, engine)
        def estimate(history, j, k):
            self.assertEqual(len(history), k)
            self.assertEqual(history, ([.2]*k if j == 0 else [.8]*k))
            p = (.7 if j == 0 else .1) if k == 30 else (.05 if j == 0 else .9)
            return RateEstimate("original_mpe", "ok", k, 100, attack_rate_estimate=p)
        with patch.object(engine, "estimate", side_effect=estimate) as infer:
            for _ in range(29): detector.update_round([.2,.8])
            self.assertFalse(detector.flagged_agents)
            self.assertIsNone(detector.attack_rate_estimates[0])
            detector.update_round([.2,.8])
            self.assertEqual(detector.flagged_agents, {0})
            self.assertEqual(detector.detected(29), {0})
            for _ in range(9): detector.update_round([.2,.8])
            self.assertEqual(infer.call_count, 2)
            self.assertEqual(detector.rate_estimate_round, {0:30,1:30})
            detector.update_round([.2,.8])
            self.assertEqual(infer.call_count, 4)
            self.assertEqual(detector.flagged_agents, {1})
        self.assertEqual(len(detector.observations[0]), 40)
        self.assertAlmostEqual(detector.beta[0], 8.)

    def test_failed_checkpoint_holds_previous_decision_and_marks_stale(self):
        engine = RateInference(np.linspace(.1,.9,100), "original_mpe", .3,
                               warmup=30, interval=10)
        detector = CentralTrustDetector(1, .25, .1, engine)
        with patch.object(engine, "estimate", return_value=RateEstimate(
                "original_mpe", "ok", 30, 100, attack_rate_estimate=.8)):
            for _ in range(30): detector.update_round([.6])
        with patch.object(engine, "estimate", return_value=RateEstimate(
                "original_mpe", "failed", 40, 100, error="failed test")):
            for _ in range(10): detector.update_round([.6])
        self.assertEqual(detector.flagged_agents, {0})
        self.assertEqual(detector.attack_rate_estimates[0], .8)
        self.assertEqual(detector.rate_status[0], "failed")
        self.assertEqual(detector.rate_estimate_round[0], 30)
        self.assertEqual(engine.records[-1]["decision_status"], "held_after_failure")
        self.assertIsNone(engine.records[-1]["attack_rate_estimate"])
        self.assertAlmostEqual(detector.beta[0], 24.)

    def test_estimated_inference_does_not_call_oracle(self):
        c = generate_calibration(size=1000)
        engine = RateInference(c.reference, "sumpe_estimated", .3, learned=c.learned_acceptance())
        with patch("rate_detector.oracle_acceptance", side_effect=AssertionError("oracle leakage")):
            result = engine.estimate(c.labeled_no_attack[:200], 0, 200)
        self.assertEqual(result.status, "ok")
        self.assertIsNone(engine.oracle_parameters)

    def test_allocation_comparison_has_paired_raw_streams_and_budget(self):
        c = generate_calibration(size=1000)
        sims = []
        for mode in ("none", "detector", "original_mpe", "sumpe_estimated", "oracle"):
            engine = RateInference(c.reference, mode, .3, learned=c.learned_acceptance()) \
                if mode in ("original_mpe", "sumpe_estimated") else None
            sim = NSWTrustworthySim(ExperimentConfig(n_rounds=210, gate_mode=mode), engine)
            sim.run()
            sims.append(sim)
            for t in range(210):
                traces = sim.agent_trace[14*t:14*(t+1)]
                self.assertAlmostEqual(math.fsum(r["allocation_round"] for r in traces), 1.)
                self.assertTrue(all(r["allocation_round"] == 0 for r in traces if r["excluded"]))
            self.assertTrue(all(len(values)==210 for values in sim.detector.observations.values()))
        for sim in sims[1:]:
            self.assertEqual(sim.observation_trace, sims[0].observation_trace)
        self.assertEqual(len(sims[2].detector.rate_inference.records), 14)
        self.assertEqual(len(sims[3].detector.rate_inference.records), 14)

    def test_calibration_thresholds_positive_fixed_and_evaluation_free(self):
        c = generate_calibration(size=1000)
        with tempfile.TemporaryDirectory() as temp:
            selected = calibrate_thresholds(c, temp, trials=2, warmup=200)
        self.assertFalse(selected["evaluation_data_used"])
        self.assertTrue(all(0 < t < 1 for t in selected["thresholds"].values()))
        self.assertTrue(all(d["calibration_fpr"] <= .05 for d in selected["diagnostics"].values()))


if __name__ == "__main__":
    unittest.main()
