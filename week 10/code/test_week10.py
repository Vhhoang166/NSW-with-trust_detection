import unittest

import numpy as np

from week10_core import (EPSILON, allowed_sources, belief_distances, distances, exact_mass, generate, histogram_mle,
                         make_network, random_network, ring_network, sharing_weights, simulate,
                         whiteboard_network)


def tiny_line():
    # M1 - T1 - T2 - T3 ; M1 is seen only by T1, so T3 must learn about M1 through T2.
    return make_network("line", ["T1", "T2", "T3"], ["M1"],
                        [("M1", "T1"), ("T1", "T2"), ("T2", "T3")], {"M1": 0.4},
                        {"T1": (0, 0), "T2": (1, 0), "T3": (2, 0), "M1": (-1, 0)})


class Week10Tests(unittest.TestCase):
    def test_example_networks_meet_assumptions(self):
        for network in (whiteboard_network(), ring_network(), random_network()):
            self.assertTrue((network["adjacency"] == network["adjacency"].T).all())

    def test_assumptions_are_enforced(self):
        with self.assertRaises(ValueError):   # A3: M1 has no legitimate neighbor
            make_network("bad", ["T1", "T2"], ["M1", "M2"], [("T1", "T2"), ("M1", "M2"), ("M2", "T1")],
                         {"M1": 0.2}, {k: (0, 0) for k in ("T1", "T2", "M1", "M2")})
        with self.assertRaises(ValueError):   # A2: T1 and T2 only connect through M1
            make_network("bad", ["T1", "T2"], ["M1"], [("T1", "M1"), ("M1", "T2")],
                         {"M1": 0.2}, {k: (0, 0) for k in ("T1", "T2", "M1")})

    def test_distances(self):
        dist = distances(tiny_line()["adjacency"])
        self.assertEqual(dist[2, 3], 3)        # T3 to M1
        self.assertEqual(dist[0, 1], 1)

    def test_mle_recovers_exact_mixture(self):
        h, g = exact_mass(0.63), exact_mass(0.52)
        counts = 1e6 * (0.7 * h + 0.3 * g)
        self.assertAlmostEqual(float(histogram_mle(counts, h, g)), 0.3, places=4)

    def test_weights_sum_to_one_and_respect_trust(self):
        network = whiteboard_network()
        size = len(network["adjacency"])
        allowed = allowed_sources(network, "relay")
        rng = np.random.default_rng(0)
        keep = rng.random((3, size, size)) < 0.6
        defined = rng.random((3, size, size)) < 0.8
        previous = rng.random((3, size, size)) < 0.5
        for eta in (1.0, 0.05):
            own_prev, w_msg = sharing_weights(keep, allowed, defined, previous, "relay", eta)
            total = own_prev + w_msg.sum(axis=2)
            self.assertTrue(np.allclose(total[total > 0], 1.0))
            self.assertTrue((w_msg[~np.broadcast_to(keep[..., None], w_msg.shape)] == 0).all())

    def test_direct_observers_use_only_their_own_estimate(self):
        network = whiteboard_network()
        data = generate(network, np.repeat(network["rates"][:, None], 50, 1), 3, 1)
        result, examples = simulate(network, data, example_agent=0, example_rounds=(50,))
        neighbors = network["adjacency"][0]
        for key, ex in examples.items():
            self.assertTrue(np.allclose(ex["value"][neighbors], ex["own"][neighbors]))
            self.assertTrue((ex["w_msg"][:, neighbors] == 0).all())
            self.assertTrue((ex["w_own"][neighbors] == 1).all())

    def test_far_agent_learns_through_relay_but_not_one_hop(self):
        network = tiny_line()
        data = generate(network, np.repeat(network["rates"][:, None], 300, 1), 4, 2)
        result, _ = simulate(network, data, rules=("one_hop", "relay"), trusts=("oracle",), trajectory=True)
        combos = list(result["combos"])
        t3, m1 = 2, 3
        self.assertTrue(np.isnan(result["paths"][combos.index("one_hop|oracle"), t3, m1, -1]))
        self.assertTrue(np.isfinite(result["paths"][combos.index("relay|oracle"), t3, m1, -1]))

    def test_closer_rule_copies_the_source_with_delay(self):
        network = tiny_line()
        data = generate(network, np.repeat(network["rates"][:, None], 40, 1), 1, 3)
        result, _ = simulate(network, data, rules=("relay_closer",), trusts=("oracle",), trajectory=True)
        path = result["paths"][0]
        # T1 sees M1. With the closer rule T2 listens only to T1 (same round, T1 sends its new
        # estimate) and T3 only to T2 (T2's value from the previous round).
        self.assertTrue(np.allclose(path[1, 3, :], path[0, 3, :]))
        self.assertTrue(np.allclose(path[2, 3, 1:], path[0, 3, :-1]))

    def test_oracle_ignores_lies(self):
        network = ring_network()
        data = generate(network, np.repeat(network["rates"][:, None], 30, 1), 2, 4)
        result, _ = simulate(network, data, rules=("relay",), trusts=("oracle",))
        self.assertEqual(result["liar_kept"][0, -1], 0.0)
        self.assertEqual(result["honest_dropped"][0, -1], 0.0)

    def test_belief_distances_avoid_agents_believed_malicious(self):
        network = ring_network()
        labels, adjacency = network["labels"], network["adjacency"]
        t2, t3, m2, m4 = (labels.index(x) for x in ("T2", "T3", "M2", "M4"))
        blocked = np.zeros((1, len(labels), len(labels)), dtype=bool)
        free = belief_distances(adjacency, blocked)[0]
        self.assertEqual(free[t3, t3, m4], 2)                  # T3 - M2 - M4
        blocked[0, :, m2] = True                               # everyone believes M2 is malicious
        avoid = belief_distances(adjacency, blocked)[0]
        self.assertEqual(avoid[t3, t3, m4], 5)                 # T3 - T4 - T5 - T6 - T7 - M4
        self.assertEqual(avoid[t3, m2, m4], 1)                 # M2 itself can still be an endpoint
        self.assertEqual(avoid[t2, t2, m4], 4)                 # T2 - T1 - T8 - T7 - M4

    def test_closer_rule_reaches_targets_behind_a_malicious_shortcut(self):
        network = ring_network()
        data = generate(network, np.repeat(network["rates"][:, None], 400, 1), 4, 5)
        result, _ = simulate(network, data, rules=("relay_closer",), trusts=("oracle",))
        labels = network["labels"]
        final = result["final"][0]
        m4 = labels.index("M4")
        error = np.abs(final[:, [labels.index(x) for x in ("T2", "T3", "T4")], m4] - 0.4)
        self.assertLess(float(error.mean()), 0.1)

    def test_message_check_drops_a_framing_liar(self):
        network = whiteboard_network()
        data = generate(network, np.repeat(network["rates"][:, None], 300, 1), 4, 6)
        result, _ = simulate(network, data, rules=("relay",), trusts=("detect", "check"))
        combos = list(result["combos"])
        self.assertLessEqual(result["liar_kept"][combos.index("relay|check"), -1],
                             result["liar_kept"][combos.index("relay|detect"), -1])
        self.assertEqual(result["liar_kept"][combos.index("relay|check"), -1], 0.0)

    def test_exact_inputs_remove_statistical_error_but_keep_trust_decisions(self):
        network = whiteboard_network()
        data = generate(network, np.repeat(network["rates"][:, None], 60, 1), 3, 8)
        normal, _ = simulate(network, data, rules=("relay",), trusts=("detect", "oracle"))
        exact, _ = simulate(network, data, rules=("relay",), trusts=("detect", "oracle"), exact_inputs=True)
        np.testing.assert_array_equal(normal["honest_dropped"], exact["honest_dropped"])
        np.testing.assert_array_equal(normal["liar_kept"], exact["liar_kept"])
        self.assertEqual(exact["stat_part"][-1], 0.0)
        oracle = list(exact["combos"]).index("relay|oracle")
        self.assertLess(exact["consensus_part"][oracle, -1], 1e-9)       # true inputs + honest relay: no error
        self.assertEqual(exact["accuracy"][oracle, -1], 1.0)

    def test_labels_do_not_depend_on_epsilon(self):
        network = random_network()
        data = generate(network, np.repeat(network["rates"][:, None], 40, 1), 2, 9)
        result, _ = simulate(network, data, rules=("relay",), trusts=("oracle",), epsilon=0.10,
                             exact_inputs=True)
        # M1 (8%) and M2 (10%) stay malicious; with threshold 10% they are missed, honest agents are not accused.
        self.assertGreater(result["miss"][0, -1], 0.0)
        self.assertEqual(result["false_accuse"][0, -1], 0.0)

    def test_detection_uses_epsilon(self):
        self.assertEqual(EPSILON, 0.05)

    def test_same_seed_same_result(self):
        network = whiteboard_network()
        schedule = np.repeat(network["rates"][:, None], 20, 1)
        a = simulate(network, generate(network, schedule, 2, 9))[0]["final"]
        b = simulate(network, generate(network, schedule, 2, 9))[0]["final"]
        self.assertTrue(np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1)))


if __name__ == "__main__":
    unittest.main()
