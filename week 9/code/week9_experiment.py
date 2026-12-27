"""Run all Week 9 experiments and save raw results, summaries and metadata.

Experiments (each with the same per-trial seeds, so conditions are paired):
  fixed_*               two targets with fixed rates 0% and 30%; every observer
                        scores both (Week 8 setup). Four diagnostic variants
                        change only calibration and/or attack-action sharing.
  changing_rate         0% target and a 0.8 -> 0.2 -> 0.5 target (Week 7 schedule).
  partial_observation   five targets (0, 15, 30, 45, 60%); target m is scored
                        only by observers m and m+1, so every observer sees two.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from week9_core import (BIN_COUNT, CALIBRATION_SIZE, MEAN_ATTACK, MEAN_NO_ATTACK, METHODS, OBSERVERS,
                        TRUST_SD, generate, phase_schedule, ring_weights, run_methods, strongly_connected)


ROOT = Path(__file__).resolve().parents[1]
FIXED_RATES = (0.0, 0.30)
PARTIAL_RATES = (0.0, 0.15, 0.30, 0.45, 0.60)
CHANGING_PHASES = (0.8, 0.2, 0.5)
WEEK8_TRIALS = 20
# Week 8 report, Table 1 (final round, 20 trials, percentage points): local/shared MAE.
WEEK8_REFERENCE = {"local": (1.516, 2.679), "week8_share": (1.516, 2.080)}


def experiments(rounds):
    all_observe = np.ones((2, OBSERVERS), dtype=bool)
    fixed = np.repeat(np.array(FIXED_RATES)[:, None], rounds, axis=1)
    partial_observe = np.zeros((len(PARTIAL_RATES), OBSERVERS), dtype=bool)
    for target in range(len(PARTIAL_RATES)):
        partial_observe[target, [target, (target + 1) % OBSERVERS]] = True
    return {
        "fixed_baseline": dict(schedule=fixed, observe=all_observe),
        "fixed_per_observer_calibration": dict(schedule=fixed, observe=all_observe, calibration_mode="per_observer"),
        "fixed_exact_calibration": dict(schedule=fixed, observe=all_observe, calibration_mode="exact"),
        "fixed_independent_actions": dict(schedule=fixed, observe=all_observe, actions_mode="independent"),
        "fixed_exact_calibration_independent_actions": dict(
            schedule=fixed, observe=all_observe, calibration_mode="exact", actions_mode="independent"),
        "changing_rate": dict(schedule=np.stack([np.zeros(rounds), phase_schedule(CHANGING_PHASES, rounds)]),
                              observe=all_observe),
        "partial_observation": dict(schedule=np.repeat(np.array(PARTIAL_RATES)[:, None], rounds, axis=1),
                                    observe=partial_observe),
    }


def run_one(job):
    name, config, trials, seed, output = job
    started = time.perf_counter()
    data = generate(config["schedule"], config["observe"], trials, seed,
                    config.get("calibration_mode", "shared"), config.get("actions_mode", "shared"))
    weights = ring_weights(OBSERVERS)
    results = run_methods(data, weights)
    np.savez_compressed(output/f"{name}.npz", schedule=data["schedule"], observe=data["observe"],
                        weights=weights, **results)
    return name, time.perf_counter() - started


def write_summary(output, names, rounds):
    rows = []
    for name in names:
        with np.load(output/f"{name}.npz") as saved:
            methods = list(saved["methods"])
            schedule = saved["schedule"]
            for index, method in enumerate(methods):
                for target in range(schedule.shape[0]):
                    final = saved["final"][index, :, target]
                    rows.append(dict(
                        experiment=name, method=method, target=target + 1,
                        final_true_rate=schedule[target, -1], rounds=rounds,
                        mae_pbar_pp=100 * saved["mae_pbar"][index, target, -1],
                        mae_pcur_pp=100 * saved["mae_pcur"][index, target, -1],
                        mae_observers_pp=100 * saved["mae_pbar_observers"][index, target, -1],
                        mae_non_observers_pp=100 * saved["mae_pbar_non_observers"][index, target, -1],
                        spread_pp=100 * saved["spread"][index, target, -1],
                        mean_estimate=float(np.nanmean(final)),
                        sd_of_agent_mean_across_trials_pp=100 * float(np.nanstd(np.nanmean(final, axis=-1), ddof=1)),
                    ))
    with (output/"final_round_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def week8_check(output):
    """The first 20 trials of fixed_baseline must reproduce Week 8's Table 1."""
    with np.load(output/"fixed_baseline.npz") as saved:
        methods = list(saved["methods"])
        result = {}
        for method, expected in WEEK8_REFERENCE.items():
            final = saved["final"][methods.index(method), :WEEK8_TRIALS]
            observed = [round(100 * float(np.abs(final[:, target] - rate).mean()), 3)
                        for target, rate in enumerate(FIXED_RATES)]
            result[method] = dict(expected_pp=list(expected), observed_pp=observed,
                                  match=bool(np.allclose(observed, expected, atol=6e-4)))
    return result


def main(output, rounds, trials, seed, workers):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    assert strongly_connected(ring_weights(OBSERVERS))
    configs = experiments(rounds)
    jobs = [(name, config, trials, seed, output) for name, config in configs.items()]
    timings = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, seconds in pool.map(run_one, jobs):
            timings[name] = round(seconds, 1)
            print(f"{name}: {seconds:.1f} s", flush=True)
    write_summary(output, list(configs), rounds)
    check = week8_check(output) if trials >= WEEK8_TRIALS and rounds == 2000 else "not applicable"
    files = sorted(path.name for path in output.iterdir() if path.suffix in (".npz", ".csv"))
    meta = dict(
        week=9, rounds=rounds, trials=trials, seed=seed, observers=OBSERVERS,
        trust_means=dict(no_attack=MEAN_NO_ATTACK, attack=MEAN_ATTACK), trust_sd=TRUST_SD,
        calibration_per_class=CALIBRATION_SIZE, histogram_bins=BIN_COUNT, weights="two-way ring, 1/3 each",
        fixed_rates=FIXED_RATES, changing_phases=CHANGING_PHASES, partial_rates=PARTIAL_RATES,
        partial_observation="target m scored by observers m and m+1 (mod 5)",
        methods={name: dict(family=family, parameter=parameter) for name, (family, parameter) in METHODS.items()},
        experiments={name: dict(calibration_mode=config.get("calibration_mode", "shared"),
                                actions_mode=config.get("actions_mode", "shared"),
                                observe=config["observe"].astype(int).tolist(),
                                final_rates=config["schedule"][:, -1].tolist())
                     for name, config in configs.items()},
        week8_reproduction=check, seconds=timings,
        python=platform.python_version(), numpy=np.__version__,
        source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(Path(__file__).parent.glob("*.py"))},
        sha256={name: hashlib.sha256((output/name).read_bytes()).hexdigest() for name in files},
    )
    (output/"metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Week 8 reproduction:", json.dumps(check))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT/"visualization/results")
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.output, args.rounds, args.trials, args.seed, args.workers)
