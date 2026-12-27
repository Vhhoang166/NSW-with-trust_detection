import unittest

import numpy as np

import week9_core as core
from week9_core import (BIN_COUNT, METHODS, OBSERVERS, attack_posterior, bin_indices, calibration_masses,
                        cdf_estimate_unclipped, cdf_feature, combine, cumulative_average, exact_mass,
                        fisher_information, generate, histogram_mle, one_score_gradient, phase_schedule,
                        ring_weights, run_methods, strongly_connected)


def fixed(rates, rounds):
    return np.repeat(np.asarray(rates, dtype=float)[:, None], rounds, axis=1)


ALL = np.ones((2, OBSERVERS), dtype=bool)


class NetworkTests(unittest.TestCase):
    def test_ring_and_combine(self):
        weights = ring_weights(OBSERVERS)
        np.testing.assert_allclose(weights.sum(0), 1)
        np.testing.assert_allclose(weights.sum(1), 1)
        self.assertTrue(strongly_connected(weights))
        values = np.array([.1, .2, .3, .4, .5])
        np.testing.assert_allclose(combine(values, weights), values @ weights.T)
        missing = np.array([np.nan, .2, np.nan, np.nan, np.nan])
        result = combine(missing, weights)
        np.testing.assert_allclose(result[[0, 1, 2]], .2)
        self.assertTrue(np.isnan(result[[3, 4]]).all())


class ModelTests(unittest.TestCase):
    def test_schedule_masses_and_mle(self):
        schedule = phase_schedule((.8, .2, .5), 2000)
        self.assertEqual([int((schedule == v).sum()) for v in (.8, .2, .5)], [667, 667, 666])
        self.assertAlmostEqual(cumulative_average(schedule)[-1], .5)
        for mean in (.63, .52):
            self.assertAlmostEqual(exact_mass(mean).sum(), 1, places=12)
        estimates = histogram_mle(np.array([[0, 10], [10, 0], [5, 5]], float), np.array([.2, .8]), np.array([.8, .2]))
        np.testing.assert_allclose(estimates, [0, 1, .5], atol=1e-10)

    def test_cdf_estimate_is_a_running_mean(self):
        rng = np.random.default_rng(3)
        cal_h = np.clip(rng.normal(.63, .14, 4000), 0, 1)
        cal_g = np.clip(rng.normal(.52, .14, 4000), 0, 1)
        scores = np.clip(rng.normal(.6, .14, 50), 0, 1)
        features = [cdf_feature(s, cal_h, cal_g) for s in scores]
        recursive = 0.0
        for t, feature in enumerate(features, start=1):
            recursive = (1 - 1 / t) * recursive + feature / t
            self.assertAlmostEqual(recursive, cdf_estimate_unclipped(scores[:t], cal_h, cal_g), places=10)

    def test_mean_sumpe_acceptance_equals_one_minus_mle(self):
        rng = np.random.default_rng(4)
        masses = calibration_masses(np.clip(rng.normal(.63, .14, 4000), 0, 1),
                                    np.clip(rng.normal(.52, .14, 4000), 0, 1))
        scores = np.clip(np.where(rng.random(3000) < .3, .52, .63) + .14 * rng.normal(size=3000), 0, 1)
        bins = bin_indices(scores)
        rate = float(histogram_mle(np.bincount(bins, minlength=BIN_COUNT).astype(float), *masses))
        self.assertTrue(0 < rate < 1)
        acceptance = 1 - attack_posterior(bins, rate, masses[0][None].repeat(len(bins), 0),
                                          masses[1][None].repeat(len(bins), 0))
        self.assertAlmostEqual(acceptance.mean(), 1 - rate, places=8)

    def test_newton_step_uses_gradient_over_information(self):
        h, g = np.array([.2, .8]), np.array([.8, .2])
        rate = np.array(.5)
        self.assertAlmostEqual(float(fisher_information(rate, h, g)), (.6 ** 2 / .5) * 2)
        self.assertAlmostEqual(float(one_score_gradient(np.array(0), rate, h, g)), .6 / .5)


class SimulationTests(unittest.TestCase):
    def test_week8_streams_and_methods(self):
        data = generate(fixed((0, .3), 12), ALL, 2, 42)
        self.assertFalse(data["actions"][:, 0].any())
        self.assertTrue((data["actions"] == data["actions"][:, :, :1]).all())
        np.testing.assert_array_equal(data["masses"][:, 0], data["masses"][:, 3])
        results = run_methods(data, ring_weights(OBSERVERS), methods=("local", "week8_share", "central"))
        prefix = np.bincount(bin_indices(data["scores"][1, 1, 2]), minlength=BIN_COUNT).astype(float)
        local = histogram_mle(prefix, data["masses"][1, 2, 0], data["masses"][1, 2, 1])
        self.assertAlmostEqual(results["final"][0, 1, 1, 2], float(local))
        np.testing.assert_allclose(results["final"][1], results["final"][0] @ ring_weights(OBSERVERS).T)
        pooled = np.bincount(bin_indices(data["scores"][0, 1].ravel()), minlength=BIN_COUNT).astype(float)
        self.assertAlmostEqual(results["final"][2, 0, 1, 0],
                               float(histogram_mle(pooled, *data["pooled_masses"][0])))

    def test_diagnostic_modes(self):
        independent = generate(fixed((.3, .3), 200), ALL, 1, 7, actions_mode="independent")
        self.assertFalse((independent["actions"] == independent["actions"][:, :, :1]).all())
        per_observer = generate(fixed((.3, .3), 5), ALL, 1, 7, calibration_mode="per_observer")
        self.assertFalse(np.allclose(per_observer["masses"][0, 0], per_observer["masses"][0, 1]))
        exact = generate(fixed((.3, .3), 5), ALL, 1, 7, calibration_mode="exact")
        np.testing.assert_allclose(exact["masses"][0, 2, 1], exact_mass(.52))

    def test_step_size_one_reduces_smoothing_to_week8(self):
        METHODS["test_smooth_eta_1"] = ("smooth", 1.0)
        try:
            data = generate(fixed((0, .3), 30), ALL, 2, 5)
            results = run_methods(data, ring_weights(OBSERVERS), methods=("week8_share", "test_smooth_eta_1"))
            np.testing.assert_allclose(results["trajectory"][0], results["trajectory"][1], atol=1e-7)
        finally:
            del METHODS["test_smooth_eta_1"]

    def test_count_sharing_preserves_total_counts_and_reaches_non_observers(self):
        observe = np.zeros((2, OBSERVERS), dtype=bool)
        observe[0, [0, 1]] = True
        observe[1] = True
        data = generate(fixed((.3, .3), 40), observe, 1, 9)
        results = run_methods(data, ring_weights(OBSERVERS), methods=("local", "count_share", "smooth_1_over_t"))
        self.assertTrue(np.isnan(results["final"][0, 0, 0, 2:]).all())
        self.assertFalse(np.isnan(results["final"][1:]).any())
        self.assertTrue(np.isnan(results["mae_pbar_non_observers"][0, 1]).all())


class CountConsensusAlgebra(unittest.TestCase):
    def test_average_of_shared_counts_equals_pooled_average(self):
        weights = ring_weights(OBSERVERS)
        rng = np.random.default_rng(1)
        counts = np.zeros((OBSERVERS, 4))
        pooled = np.zeros(4)
        for _ in range(25):
            new = np.eye(4)[rng.integers(0, 4, OBSERVERS)]
            counts = weights @ (counts + new)
            pooled += new.sum(0)
        np.testing.assert_allclose(counts.sum(0), pooled)


if __name__ == "__main__":
    unittest.main()
