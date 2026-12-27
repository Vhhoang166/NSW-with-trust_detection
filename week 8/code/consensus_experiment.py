"""Collect trust scores, fit locally, and average with ring neighbors."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RATES = np.array([0.0, 0.30])
OBSERVERS = 5
MEAN_NO_ATTACK, MEAN_ATTACK, TRUST_SD = 0.63, 0.52, 0.14
EDGES = np.linspace(0, 1, 33)
BIN_COUNT = len(EDGES) + 1
CALIBRATION_SIZE, SMOOTHING = 4000, 0.5


def ring_weights(size):
    if size < 3:
        raise ValueError("A ring requires at least three observers.")
    weights = np.zeros((size, size))
    observer = np.arange(size)
    for offset in (-1, 0, 1):
        weights[observer, (observer + offset) % size] = 1 / 3
    return weights


def strongly_connected(weights):
    edges = weights.T > 0
    reachable = np.eye(len(edges), dtype=bool)
    for _ in range(len(edges) - 1):
        reachable |= reachable @ edges
    return bool(reachable.all())


def sharing_path(initial, weights, steps):
    """Apply synchronous sharing to frozen local estimates, without refitting."""
    estimates = [np.asarray(initial, dtype=float)]
    for _ in range(steps):
        estimates.append(estimates[-1] @ weights.T)
    return np.stack(estimates, axis=-1)


def bin_indices(scores):
    interior = np.clip(np.searchsorted(EDGES, scores, side="right") - 1, 0, len(EDGES) - 2) + 1
    return np.where(scores == 0, 0, np.where(scores == 1, len(EDGES), interior))


def calibration(calibration_h, calibration_g):
    masses = []
    cdfs = []
    for samples in (calibration_h, calibration_g):
        counts = np.bincount(bin_indices(samples), minlength=BIN_COUNT)
        masses.append((counts + SMOOTHING) / (len(samples) + SMOOTHING * BIN_COUNT))
        cdfs.append(np.cumsum(counts) / len(samples))
    separation = np.max(np.abs(cdfs[0] - cdfs[1]))
    uncertainty = sum(np.sqrt(np.log(4 / 0.01) / (2 * len(samples)))
                      for samples in (calibration_h, calibration_g))
    if separation <= uncertainty:
        raise ValueError("Calibration does not support separation of H and G.")
    return tuple(masses)


def histogram_mle(counts, no_attack_mass, attack_mass):
    """Fit a bin mixture weight in [0, 1] for each observer's own prefix."""
    difference = attack_mass - no_attack_mass

    def score(weight):
        return np.sum(counts * difference / (no_attack_mass + weight[..., None] * difference), axis=-1)

    lower = np.zeros(counts.shape[:-1])
    upper = np.ones_like(lower)
    at_zero, at_one = score(lower) <= 0, score(upper) >= 0
    for _ in range(40):
        middle = (lower + upper) / 2
        increasing = score(middle) > 0
        lower = np.where(increasing, middle, lower)
        upper = np.where(increasing, upper, middle)
    return np.where(at_zero, 0.0, np.where(at_one, 1.0, (lower + upper) / 2))


def simulate(rounds, trials, seed):
    if rounds < 1 or trials < 1 or seed < 0:
        raise ValueError("Use positive rounds/trials and a nonnegative seed.")
    shape = (trials, len(RATES), OBSERVERS, rounds)
    scores, local, shared = (np.empty(shape) for _ in range(3))
    actions = np.empty((trials, len(RATES), rounds), dtype=bool)
    calibration_scores = np.empty((trials, 2, CALIBRATION_SIZE))
    masses = np.empty((trials, 2, BIN_COUNT))
    for trial in range(trials):
        cal_rng, action_rng, noise_rng = map(
            np.random.default_rng, np.random.SeedSequence([seed, trial]).spawn(3)
        )
        for index, mean in enumerate((MEAN_NO_ATTACK, MEAN_ATTACK)):
            calibration_scores[trial, index] = np.clip(cal_rng.normal(mean, TRUST_SD, CALIBRATION_SIZE), 0, 1)
        masses[trial] = calibration(*calibration_scores[trial])
        actions[trial] = action_rng.random((len(RATES), rounds)) < RATES[:, None]
        means = np.where(actions[trial], MEAN_ATTACK, MEAN_NO_ATTACK)
        scores[trial] = np.clip(means[:, None, :] + TRUST_SD * noise_rng.normal(size=shape[1:]), 0, 1)

    weights = ring_weights(OBSERVERS)
    assert strongly_connected(weights)
    counts = np.zeros((*shape[:-1], BIN_COUNT), dtype=np.int64)
    trial_idx, object_idx, observer_idx = np.ogrid[:trials, :len(RATES), :OBSERVERS]
    no_attack_mass = masses[:, 0, None, None, :]
    attack_mass = masses[:, 1, None, None, :]
    for step in range(rounds):
        current_bins = bin_indices(scores[..., step])
        counts[trial_idx, object_idx, observer_idx, current_bins] += 1
        local[..., step] = histogram_mle(counts, no_attack_mass, attack_mass)
        shared[..., step] = local[..., step] @ weights.T

    return dict(scores=scores, actions=actions, calibration_scores=calibration_scores, weights=weights,
                rates=RATES, local=local, shared=shared)


def summarize(data):
    truth = data["rates"][None, :, None, None]
    results = {}
    for stage in ("local", "shared"):
        estimates = data[stage]
        results[f"{stage}_spread"] = estimates.std(axis=2).mean(axis=0)
        results[f"{stage}_mae"] = np.abs(estimates - truth).mean(axis=(0, 2))
        results[f"{stage}_mean"] = estimates.mean(axis=(0, 2))
    return results


def run(output, rounds, trials, seed):
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new --output directory.")
    data = simulate(rounds, trials, seed)
    summary = summarize(data)
    np.testing.assert_allclose(data["local"].mean(axis=2), data["shared"].mean(axis=2), atol=1e-14, rtol=0)
    assert np.all(data["shared"].std(axis=2) <= data["local"].std(axis=2) + 1e-14)
    truth = RATES[None, :, None, None]
    assert np.all(np.abs(data["shared"]-truth).mean(axis=2) <=
                  np.abs(data["local"]-truth).mean(axis=2) + 1e-14)
    output.mkdir(parents=True)
    np.savez_compressed(output/"observations_and_estimates.npz", **data)
    with (output/"summary_by_round.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("object", "true_rate", "round", *summary))
        for obj, rate in enumerate(RATES):
            for step in range(rounds):
                writer.writerow((obj + 1, rate, step + 1, *(metric[obj, step] for metric in summary.values())))
    files = ("observations_and_estimates.npz", "summary_by_round.csv")
    meta = dict(rounds=rounds, trials=trials, seed=seed, observers=OBSERVERS, true_rates=RATES.tolist(),
                means=[MEAN_NO_ATTACK, MEAN_ATTACK], trust_sd=TRUST_SD, calibration_per_class=CALIBRATION_SIZE,
                estimator="histogram_mle", successful_local_estimates=int(data["local"].size),
                strongly_connected=strongly_connected(data["weights"]), weights=data["weights"].tolist(),
                sha256={name: hashlib.sha256((output/name).read_bytes()).hexdigest() for name in files})
    (output/"metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    for index, rate in enumerate(RATES):
        print(f"p={rate:.0%}:", {key: round(value[index, -1], 6) for key, value in summary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"visualization/results")
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    run(args.output, args.rounds, args.trials, args.seed)
