"""Run all Week 10 experiments and save raw results and metadata.

  fixed_<network>     three example networks, fixed attack rates; every sharing
                      rule x trust mode runs on the same simulated data.
  epsilon_<value>     network C, relay sharing, detection threshold varied.
  sleeper_forget_<f>  network A; M1 behaves for 1,000 rounds, then attacks 30%
                      of the time. Counts are kept (f = 1) or forgotten (f < 1).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import pickle
import time

import numpy as np

from week10_core import (CALIBRATION_SIZE, DISCREPANCY, EPSILON, LIE_ABOUT_LEGIT, LIE_ABOUT_MALICIOUS, MEAN_ATTACK,
                         MEAN_NO_ATTACK, RULES, TRUST_SD, TRUSTS, generate, random_network, ring_network,
                         simulate, whiteboard_network)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROUNDS = (1, 10, 100, 2000)
EPSILON_SWEEP = (0.03, 0.08, 0.10)
FORGET = (1.0, 0.995, 0.99)
SLEEPER_SWITCH, SLEEPER_RATE = 1000, 0.30


def networks():
    return {"A": whiteboard_network(), "B": ring_network(), "C": random_network()}


def jobs(rounds):
    nets = networks()
    fixed = {key: np.repeat(net["rates"][:, None], rounds, axis=1) for key, net in nets.items()}
    out = []
    for key in nets:
        out.append((f"fixed_{key}", key, fixed[key], dict(trajectory=key in ("A", "B"),
                                                          example_agent=0 if key == "A" else None,
                                                          example_rounds=EXAMPLE_ROUNDS)))
    for key in nets:
        out.append((f"exact_{key}", key, fixed[key], dict(trusts=("detect", "check", "oracle", "none"), exact_inputs=True,
                                                          trajectory=key == "A")))
    for eps in EPSILON_SWEEP:
        out.append((f"epsilon_{eps:.2f}", "C", fixed["C"], dict(rules=("relay",), trusts=("detect", "check"),
                                                                 epsilon=eps)))
    sleeper = fixed["A"].copy()
    m1 = nets["A"]["labels"].index("M1")
    sleeper[m1] = np.where(np.arange(rounds) < min(SLEEPER_SWITCH, rounds // 2), 0.0, SLEEPER_RATE)
    for forget in FORGET:
        out.append((f"sleeper_forget_{forget:g}", "A", sleeper,
                    dict(rules=("relay", "relay_smooth_0.05"), trusts=("detect", "check"), forget=forget,
                         trajectory=True)))
    return out


def run_one(job):
    name, key, schedule, options, trials, seed, output = job
    started = time.perf_counter()
    network = networks()[key]
    data = generate(network, schedule, trials, seed)
    result, examples = simulate(network, data, **options)
    np.savez_compressed(output/f"{name}.npz", adjacency=network["adjacency"], malicious=network["malicious"],
                        labels=np.array(network["labels"]), positions=network["positions"], **result)
    if examples:
        with open(output/f"{name}_weights.pkl", "wb") as handle:
            pickle.dump(examples, handle)
    return name, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT/"visualization"/"results")
    parser.add_argument("--only", default=None,
                        help="rerun only jobs whose name starts with this text (overwrites them; keeps the rest)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.only is None and any(args.output.iterdir()):
        raise SystemExit(f"{args.output} is not empty; choose a new folder.")
    selected = [job for job in jobs(args.rounds) if args.only is None or job[0].startswith(args.only)]
    work = [(*job, args.trials, args.seed, args.output) for job in selected]
    started = time.perf_counter()
    timings = {}
    previous = {}
    if args.only is not None and (args.output/"metadata.json").exists():
        previous = json.loads((args.output/"metadata.json").read_text())
        for key in ("trials", "rounds", "seed"):
            if previous.get(key) != getattr(args, key):
                raise SystemExit(f"--only must use the same {key} as the saved run ({previous.get(key)}).")
        timings.update(previous.get("timings_seconds", {}))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, seconds in pool.map(run_one, work):
            timings[name] = round(seconds, 1)
            print(f"{name}: {seconds:.1f}s", flush=True)
    nets = networks()
    metadata = dict(
        trials=args.trials, rounds=args.rounds, seed=args.seed, epsilon=EPSILON, discrepancy=DISCREPANCY,
        epsilon_sweep=EPSILON_SWEEP, forget=FORGET, sleeper=dict(agent="M1", switch=SLEEPER_SWITCH,
                                                                   rate=SLEEPER_RATE),
        trust_model=dict(mean_no_attack=MEAN_NO_ATTACK, mean_attack=MEAN_ATTACK, sd=TRUST_SD,
                         calibration_per_class=CALIBRATION_SIZE, calibration="own sample per agent"),
        lies=dict(about_legitimate=LIE_ABOUT_LEGIT, about_malicious=LIE_ABOUT_MALICIOUS),
        rules={k: list(v) for k, v in RULES.items()}, trusts=list(TRUSTS),
        networks={key: dict(labels=net["labels"], malicious=net["malicious"].tolist(),
                            rates=net["rates"].tolist(),
                            edges=[(net["labels"][a], net["labels"][b]) for a, b in zip(*np.nonzero(np.triu(net["adjacency"])))])
                  for key, net in nets.items()},
        timings_seconds=timings,
        total_seconds=round(sum(timings.values()) if previous else time.perf_counter() - started, 1),
        python=platform.python_version(), numpy=np.__version__,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.npz"))},
    )
    (args.output/"metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
