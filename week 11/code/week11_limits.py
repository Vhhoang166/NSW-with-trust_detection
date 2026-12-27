"""Long-run estimate: where does each method seem to end up?

Every own estimate is replaced by its limit (long_run_estimates), so the trust scores have no
noise left; only the calibration error of each agent stays. Then the network runs until its
values settle, in two ways:
  keep     start from the beliefs at the last simulated round, old lies included;
  erase    start with no far values at all.
The trust information is the same in both, so any difference comes from the past alone.

Only the own estimates are true limits. The network part is a finite run (SETTLE rounds, mean of the
last AVERAGE), not a proof of convergence. --settle N repeats it with N rounds and only prints.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from week11_core import EPSILON, NetworkStep, long_run_estimates, pair_masks
from week11_experiment import ROOT, load_groups, networks

SETTLE, AVERAGE = 200, 20       # rounds to run; the result is the mean over the last AVERAGE rounds
COMBOS = [f"relay|{t}" for t in ("oracle", "detect", "check", "none")] + [
    "relay_closer|detect", "relay_closer|check", "one_hop|oracle", "one_hop|detect"]


def settle(network, own, beliefs, combo, rounds=SETTLE):
    """Share of correct decisions per trial, mean over the last AVERAGE of the given rounds."""
    step, receiver = NetworkStep(network), pair_masks(network)["receiver"]
    correct = []
    for n in range(rounds):
        beliefs, _ = step(own, beliefs, *combo.split("|"))
        if n >= rounds - AVERAGE:
            good = ~np.isnan(beliefs) & ((beliefs > EPSILON) == network["malicious"][None, None, :])
            correct.append(good[:, receiver].mean(1))
    return np.mean(correct, axis=0)


def run(key, results, rounds=SETTLE):
    network = networks()[key]
    data = load_groups(results, "long", key)
    own = long_run_estimates(network, data["masses"])
    malicious, direct = network["malicious"], pair_masks(network)["direct"]
    out = dict(honest_links_dropped=(own[:, direct & ~malicious] > EPSILON).mean(),
               liar_links_kept=(own[:, direct & malicious] <= EPSILON).mean())
    for combo in COMBOS:
        last = data["beliefs"][-1, data["index"][combo]]
        out[combo + "|keep"] = settle(network, own, last, combo, rounds)
        out[combo + "|erase"] = settle(network, own, np.full_like(last, np.nan), combo, rounds)
    if rounds == SETTLE:
        np.savez_compressed(results/f"limits_{key}.npz", **out)
    return "\n".join([key] + [f"  {c}: keep {100*out[c + '|keep'].mean():.2f}, erase {100*out[c + '|erase'].mean():.2f}"
                              for c in COMBOS]
                     + [f"  honest links dropped {100*out['honest_links_dropped']:.2f}%, liar links kept "
                        f"{100*out['liar_links_kept']:.2f}%"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"visualization"/"results")
    parser.add_argument("--settle", type=int, default=SETTLE)
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        for text in pool.map(run, "ABC", [args.results]*3, [args.settle]*3):
            print(text)
