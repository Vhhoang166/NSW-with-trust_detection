"""Run the Week 10 experiment for 20,000 rounds and save raw results and metadata.

  long      every sharing rule x trust mode of Week 10;
  restart   the same scores, but old far values are forgotten or rebuilt (see simulate()).

Trials are split into small groups that run in parallel; every group writes one
file (<experiment>_<network>_<group>.npz), so an interrupted run can simply be started again.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from week11_core import (BLOCK, CALIBRATION_SIZE, DISCREPANCY, EPSILON, MEAN_ATTACK, MEAN_NO_ATTACK, RESTART_EVERY, RULES, TRUST_SD,
                         TRUSTS, random_network, ring_network, simulate, whiteboard_network)


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261214             # the Week 10 seed: the first 2,000 rounds are the Week 10 data
COMBOS = dict(
    long=[(rule, trust) for rule in RULES for trust in TRUSTS],
    restart=[(rule, trust, fix) for rule in ("relay", "relay_closer") for trust in ("detect", "check")
             for fix in ("forget", "restart")])


def networks():
    return {"A": whiteboard_network(), "B": ring_network(), "C": random_network()}


def run_group(experiment, key, group, numbers, seed, rounds, snapshots, output):
    started = time.perf_counter()
    result = simulate(networks()[key], numbers, seed, rounds, COMBOS[experiment], snapshots)
    path = output/f"{experiment}_{key}_{group:02d}.npz"
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, trials=np.array(numbers), seed=seed, **result)
    temporary.rename(path)
    return path.name, time.perf_counter() - started


def load_groups(results, experiment, key):
    """Join the trial groups of one network."""
    files = sorted(results.glob(f"{experiment}_{key}_[0-9][0-9].npz"))
    parts = [dict(np.load(f)) for f in files]
    trials = json.loads((results/"settings.json").read_text())["trials"]
    data = {name: parts[0][name] for name in ("rounds", "snapshots", "combos")}
    axis = {"beliefs": 2, "own": 1, "masses": 0}
    for name in parts[0]:
        if name not in data and name not in ("trials", "seed"):
            data[name] = np.concatenate([p[name] for p in parts], axis=axis.get(name, 1))
    assert data["accuracy"].shape[1] == trials, "some groups are missing"
    data["index"] = {str(c): i for i, c in enumerate(data["combos"])}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=20000)
    parser.add_argument("--group", type=int, default=10, help="trials per file")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT/"visualization"/"results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = dict(trials=args.trials, rounds=args.rounds, group=args.group, seed=SEED)
    settings_file = args.output/"settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise SystemExit(f"{args.output} holds a run with other settings; choose a new folder.")
    settings_file.write_text(json.dumps(settings))
    snapshots = tuple(r for r in (BLOCK, 10000, args.rounds) if r <= args.rounds)
    snapshots = tuple(dict.fromkeys(snapshots))
    jobs = []
    for experiment, key in [(e, k) for e in COMBOS for k in ("C", "B", "A")]:
        for group, first in enumerate(range(0, args.trials, args.group)):
            if not (args.output/f"{experiment}_{key}_{group:02d}.npz").exists():
                jobs.append((experiment, key, group, list(range(first, min(first + args.group, args.trials))), SEED, args.rounds,
                             snapshots, args.output))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, job in enumerate(as_completed([pool.submit(run_group, *job) for job in jobs]), 1):
            name, seconds = job.result()
            print(f"[{n}/{len(jobs)}] {name}: {seconds:.0f}s, total {time.perf_counter() - started:.0f}s", flush=True)
    metadata = dict(
        **settings, snapshots=snapshots, epsilon=EPSILON, discrepancy=DISCREPANCY, restart_every=RESTART_EVERY,
        rules={k: list(v) for k, v in RULES.items()}, trusts=list(TRUSTS),
        trust_model=dict(mean_no_attack=MEAN_NO_ATTACK, mean_attack=MEAN_ATTACK, sd=TRUST_SD,
                         calibration_per_class=CALIBRATION_SIZE),
        python=platform.python_version(), numpy=np.__version__,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*_[ABC]_[0-9][0-9].npz"))})
    (args.output/"metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
