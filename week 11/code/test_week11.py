import unittest

import numpy as np

import week11_correction as correction
from week11_core import (BLOCK, EPSILON, MEAN_ATTACK, MEAN_NO_ATTACK, NetworkStep, ScoreStream, exact_mass,
                         histogram_mle, long_run_estimates, make_network, one_hop_ceiling, pair_masks,
                         recorded_rounds, simulate)
from week11_experiment import SEED, networks


def tiny_line():
    # M1 - T1 - T2 - T3 ; M1 is seen only by T1.
    return make_network("line", ["T1", "T2", "T3"], ["M1"], [("M1", "T1"), ("T1", "T2"), ("T2", "T3")], {"M1": 0.4},
                        {"T1": (0, 0), "T2": (1, 0), "T3": (2, 0), "M1": (-1, 0)})


class Week11Tests(unittest.TestCase):
    def test_first_block_is_the_week10_data(self):
        """Final beliefs of Week 10 (trial 0, network A, relay + detect, round 2,000), copied from its saved file."""
        result = simulate(networks()["A"], [0], SEED, BLOCK, [("relay", "detect")], (BLOCK,))
        np.testing.assert_allclose(result["beliefs"][0, 0, 0, 0, 1:], WEEK10_T1, atol=1e-12)

    def test_groups_of_trials_do_not_change_the_result(self):
        net, combo = networks()["A"], [("relay", "detect")]
        both = simulate(net, [3, 4], SEED, BLOCK, combo)["accuracy"]
        alone = simulate(net, [4], SEED, BLOCK, combo)["accuracy"]
        np.testing.assert_array_equal(both[:, 1], alone[:, 0])

    def test_recorded_rounds(self):
        record = recorded_rounds(20000)
        self.assertEqual((record[0], record[-1]), (1, 20000))
        self.assertTrue(np.isin([100, 2000, 10000], record).all())

    def test_one_hop_ceiling_by_hand(self):
        # 9 pairs. T3 is three hops from M1 and T1/T3 reach each other through T2: only T3 -> M1 never gets a value.
        self.assertAlmostEqual(one_hop_ceiling(tiny_line()), 8 / 9)

    def test_one_hop_never_fills_more_than_the_ceiling(self):
        net = networks()["A"]
        result = simulate(net, [0, 1], SEED, BLOCK, [("one_hop", "oracle")])
        np.testing.assert_allclose(1 - result["undecided"][0, :, -1], one_hop_ceiling(net))

    def test_long_run_estimate_is_exact_with_perfect_calibration(self):
        net = networks()["A"]
        masses = np.broadcast_to(np.stack([exact_mass(MEAN_NO_ATTACK), exact_mass(MEAN_ATTACK)]), (1, 9, 2, 34))
        own = long_run_estimates(net, masses)[0]
        o, d = np.nonzero(net["adjacency"] & ~net["malicious"][:, None])
        np.testing.assert_allclose(own[o, d], net["rates"][d], atol=1e-6)

    def test_long_run_estimate_matches_a_very_long_history(self):
        net = tiny_line()
        stream = ScoreStream(net, [0], 1)
        rng = np.random.default_rng(5)
        t1, m1 = 0, 3
        n = 4_000_000
        attack = rng.random(n) < 0.4
        from week11_core import BIN_COUNT, TRUST_SD, bin_indices
        scores = np.clip(np.where(attack, MEAN_ATTACK, MEAN_NO_ATTACK) + TRUST_SD * rng.normal(size=n), 0, 1)
        counts = np.bincount(bin_indices(scores), minlength=BIN_COUNT).astype(float)
        finite = histogram_mle(counts, *stream.masses[0, t1])
        self.assertAlmostEqual(float(finite), float(long_run_estimates(net, stream.masses)[0, t1, m1]), places=2)

    def test_direct_estimates_are_never_replaced(self):
        net = networks()["B"]
        result = simulate(net, [0], SEED, BLOCK, [("relay_closer", "none")], (BLOCK,))
        direct = pair_masks(net)["direct"]
        np.testing.assert_array_equal(result["beliefs"][0, 0, 0][direct], result["own"][0, 0][direct])

    def test_oracle_keeps_exactly_the_honest_neighbors(self):
        net = networks()["C"]
        step = NetworkStep(net)
        keep = step.keep(np.zeros((1, 18, 18)), "oracle")[0]
        expected = net["adjacency"] & ~net["malicious"][:, None] & ~net["malicious"][None, :]
        np.testing.assert_array_equal(keep, expected)


    def test_fixes_do_not_touch_own_estimates_and_only_start_later(self):
        net = networks()["A"]
        combos = [("relay", "check"), ("relay", "check", "restart"), ("relay", "check", "forget")]
        result = simulate(net, [0, 1, 2], SEED, BLOCK, combos, (BLOCK,))
        direct = pair_masks(net)["direct"]
        for c in (1, 2):
            np.testing.assert_array_equal(result["beliefs"][0, 0][:, direct], result["beliefs"][0, c][:, direct])
        early = result["rounds"] <= 100          # the first restart happens at the start of round 101
        np.testing.assert_array_equal(result["accuracy"][0][:, early], result["accuracy"][1][:, early])
        self.assertEqual(list(result["combos"]), ["relay|check", "relay|check|restart", "relay|check|forget"])

    def test_restart_is_refused_with_smoothing(self):
        with self.assertRaises(ValueError):
            simulate(networks()["A"], [0], SEED, BLOCK, [("relay_smooth_0.05", "detect", "restart")])


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        # T1 is linked to T2 and M1; T3 is far from T1 (two hops, through T2 or through M1).
        self.net = make_network("fork", ["T1", "T2", "T3"], ["M1"],
                                [("T1", "T2"), ("T2", "T3"), ("T1", "M1"), ("M1", "T3")], {"M1": 0.4},
                                {k: (0, 0) for k in ("T1", "T2", "T3", "M1")})
        self.own = np.where(self.net["adjacency"] & ~self.net["malicious"][:, None], 0.0, np.nan)[None]
        self.lie = NetworkStep(self.net).lie[None, None, :]
        self.all = (self.net["adjacency"] & ~self.net["malicious"][:, None])[None]

    def run_store(self, kind, keeps):
        store = correction.Store(kind, self.net, 1)
        path = []
        for keep in keeps:
            store.step(self.own, keep, self.lie)
            path.append((store.value[0, 0, 2], store.share[0, 0, 2]))        # T1 about T3 (honest, rate 0)
        return np.array(path)

    def test_memory_removes_the_past_of_a_dropped_liar_at_once(self):
        dropped = self.all.copy()
        dropped[0, 0, 3] = False
        keeps = [self.all] * 20 + [dropped]
        self.assertAlmostEqual(self.run_store("memory", keeps)[-2, 0], 0.25)       # half truth, half lie
        np.testing.assert_allclose(self.run_store("memory", keeps)[-1], 0, atol=1e-12)
        self.assertGreater(self.run_store("smooth", keeps)[-1, 0], 0.2)            # still inside the mixed value

    def test_memory_is_reversible(self):
        # Dropping honest T2 by mistake for some rounds leaves no trace once T2 is trusted again.
        mistake = self.all.copy()
        mistake[0, 0, 1] = False
        with_mistake = self.run_store("memory", [self.all] * 10 + [mistake] * 10 + [self.all])
        without = self.run_store("memory", [self.all] * 21)
        np.testing.assert_allclose(with_mistake[-1], without[-1], atol=1e-12)

    def test_relay_store_equals_the_main_simulator(self):
        net = networks()["A"]
        ours = correction.simulate(net, [0, 1], SEED, BLOCK)
        core = simulate(net, [0, 1], SEED, BLOCK, [("relay", "detect"), ("relay_smooth_0.05", "detect")])
        np.testing.assert_array_equal(ours["accuracy"][:2], core["accuracy"])
        # The traced split adds up to the whole lie share.
        np.testing.assert_allclose(ours["split"].sum(0)[0], ours["lie_share"][0], atol=1e-12)


# What T1 believes about T2, T3, T4, M1, ..., M5 at round 2,000 (Week 10, fixed_A.npz, relay|detect, trial 0).
WEEK10_T1 = [0.000735606914076925, 0.0, 0.013357323810388434, 0.08631193778821028, 0.22648265336689333, 0.30700808603751284, 0.3926034314158128, 0.5128137636988013]

if __name__ == "__main__":
    unittest.main()
