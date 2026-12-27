import unittest

import numpy as np

from consensus_experiment import (
    BIN_COUNT, OBSERVERS, bin_indices, calibration, histogram_mle,
    ring_weights, sharing_path, simulate, strongly_connected, summarize,
)


class ConsensusTests(unittest.TestCase):
    def test_ring_has_two_neighbors_and_self(self):
        weights = ring_weights(OBSERVERS)
        np.testing.assert_array_equal(np.flatnonzero(weights[0]), [0, 1, 4])
        np.testing.assert_allclose(weights.sum(axis=0), 1)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertTrue(strongly_connected(weights))
        self.assertFalse(strongly_connected(np.eye(OBSERVERS)))

    def test_mle_fits_boundaries_and_interior(self):
        no_attack_mass = np.array([.2, .8])
        attack_mass = np.array([.8, .2])
        estimates = histogram_mle(np.array([[0, 10], [10, 0], [5, 5]]), no_attack_mass, attack_mass)
        np.testing.assert_allclose(estimates, [0, 1, .5], atol=1e-12)

    def test_each_round_uses_own_prefix_then_shares_simultaneously(self):
        data = simulate(9, 2, 42)
        no_attack_mass, attack_mass = calibration(*data["calibration_scores"][0])
        prefix = data["scores"][0, 1, 0, :4]
        counts = np.bincount(bin_indices(prefix), minlength=BIN_COUNT)
        self.assertAlmostEqual(data["local"][0, 1, 0, 3], histogram_mle(counts, no_attack_mass, attack_mass))
        np.testing.assert_allclose(data["shared"][0, 1, 0],
                                   data["local"][0, 1, [4, 0, 1]].mean(axis=0))
        self.assertFalse(data["actions"][:, 0].any())

    def test_agreement_is_not_accuracy_at_zero_rate(self):
        metrics = summarize(simulate(30, 2, 92))
        self.assertTrue(np.all(metrics["shared_spread"] <= metrics["local_spread"] + 1e-14))
        np.testing.assert_allclose(metrics["local_mean"], metrics["shared_mean"], atol=1e-14)
        np.testing.assert_allclose(metrics["local_mae"][0], metrics["shared_mae"][0], atol=1e-14)


    def test_repeated_sharing_uses_last_share_and_preserves_means(self):
        weights = ring_weights(OBSERVERS)
        initial = np.array([[.1, .2, .3, .0, .1], [.5, .3, .1, .4, .2]])
        path = sharing_path(initial, weights, 10)
        np.testing.assert_array_equal(path[..., 0], initial)
        np.testing.assert_allclose(path[..., 1], initial @ weights.T)
        np.testing.assert_allclose(path[..., 2], path[..., 1] @ weights.T)
        np.testing.assert_allclose(path.mean(axis=1), np.broadcast_to(initial.mean(axis=1, keepdims=True), (2, 11)))
        self.assertTrue(np.all(np.diff(np.ptp(path, axis=1), axis=-1) <= 1e-14))
        self.assertTrue(np.all(np.ptp(path[..., -1], axis=1) < .002))


if __name__ == "__main__":
    unittest.main()
