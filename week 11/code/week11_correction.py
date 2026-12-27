"""A first small test: can an agent take back what it learned from a neighbor it later drops?

Trust mode is always "detect" (keep neighbor j only while r_ij <= epsilon). We compare how a
far target's value is stored:
  relay     eta = 1: the value is rebuilt every round from the neighbors kept now;
  smooth    eta = 0.05: one mixed value; the past of all neighbors is blended into it;
  memory    eta = 0.05, but one smoothed value PER NEIGHBOR; the agent's value is the mean over
            the neighbors kept now. Dropping j takes out all of j's past at once, and taking
            j back restores it. (Inspired by the per-neighbor running sums of Hadjicostis and
            Dominguez-Garcia, arXiv:2309.00920. Their method is for average consensus and has a
            proof; this version for attack-rate estimates is ours and has none.)
  closer    eta = 1 with the "closer neighbors" sharing rule of Week 10 (nothing is stored either).
If no neighbor is kept, all of them hold their last value.

For every value we also follow which share of it comes from messages of malicious agents,
directly or passed on by honest agents ("lie share"). The agents do not know this number.
For relay and closer we also split it by the way it reached the value in this round:
from a liar that is still kept, held from before (no neighbor kept), or passed on by an
honest neighbor.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from week11_core import (BIN_COUNT, BLOCK, EPSILON, NetworkStep, ScoreStream, histogram_mle, pair_masks,
                         recorded_rounds)
from week11_experiment import ROOT, SEED, networks

ETA = 0.05
STORES = ("relay", "smooth", "memory", "closer")
WAYS = ("from a kept liar", "held from before", "passed on by honest agents")


def mean_over(sources, values):
    """Mean of values[t,(i,)j,k] over the kept senders j; nan if there is none."""
    count = sources.sum(axis=2)
    total = np.where(sources, np.nan_to_num(values), 0).sum(axis=2)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def blend(old, new, eta):
    """(1-eta) old + eta new; the new value if there is no old one, the old value if there is no new one."""
    return np.where(np.isnan(new), old, np.where(np.isnan(old), new, (1 - eta) * old + eta * new))


class Store:
    """Smoothed far values, in one mixed value or one per neighbor. State: the value and its lie share."""

    def __init__(self, kind, network, trials):
        self.kind = kind
        self.adjacency, self.malicious = network["adjacency"], network["malicious"]
        self.size = len(self.adjacency)
        self.direct = self.adjacency & ~self.malicious[:, None]
        self.value = np.full((trials, self.size, self.size), np.nan)
        self.share = np.full_like(self.value, np.nan)
        if kind == "memory":
            self.log_value = np.full((trials,) + (self.size,) * 3, np.nan)
            self.log_share = np.full_like(self.log_value, np.nan)

    def step(self, own, keep, lie):
        diagonal = np.arange(self.size)
        results = []
        for name, direct_value, lie_value in (("value", own, lie), ("share", np.where(np.isnan(own), np.nan, 0.0), 1.0)):
            old = getattr(self, name)
            messages = np.where(self.adjacency[None], direct_value, old)
            messages[:, self.malicious, :] = lie_value
            messages[:, diagonal, diagonal] = np.nan
            received = np.where(self.adjacency[None, :, :, None], messages[:, None], np.nan)     # [t, i, j, k]
            if self.kind == "memory":
                log = blend(getattr(self, "log_" + name), received, ETA)
                setattr(self, "log_" + name, log)
                fresh = mean_over(keep[..., None] & ~np.isnan(log), log)
                new = np.where(np.isnan(fresh), old, fresh)
            else:
                fresh = mean_over(keep[..., None] & ~np.isnan(received), received)
                new = blend(old, fresh, ETA)
            new = np.where(self.direct[None], direct_value, new)
            new[:, self.malicious, :] = np.nan
            new[:, diagonal, diagonal] = np.nan
            results.append(new)
        self.value, self.share = results


class TracedRule:
    """A sharing rule of the main simulator, with the lie share and its split followed next to the value."""

    def __init__(self, rule, network, trials, step_network):
        self.rule, self.step_network = rule, step_network
        self.adjacency, self.malicious = network["adjacency"], network["malicious"]
        self.direct = self.adjacency & ~self.malicious[:, None]
        size = len(self.adjacency)
        self.value = np.full((trials, size, size), np.nan)
        self.share = np.zeros((trials, size, size))
        self.split = np.zeros((len(WAYS), trials, size, size))

    def step(self, own, keep, lie):
        self.value, _ = self.step_network(own, self.value, self.rule, "detect", keep)
        held, messages = self.step_network.weights
        sent = np.where(self.adjacency[None], 0.0, self.share)              # a direct estimate contains no lie
        split = np.stack([messages[:, :, self.malicious].sum(axis=2), held * self.share,
                          np.einsum("tijk,tjk->tik", messages[:, :, ~self.malicious], sent[:, ~self.malicious])])
        self.split = np.where(self.direct[None, None], 0.0, split)
        self.share = self.split.sum(axis=0)


def simulate(network, trial_numbers, seed, rounds):
    malicious, size = network["malicious"], len(network["adjacency"])
    stream, step_network = ScoreStream(network, trial_numbers, seed), NetworkStep(network)
    observer, observed, trials = stream.observer, stream.observed, len(trial_numbers)
    h, g = stream.masses[:, observer, 0, :], stream.masses[:, observer, 1, :]
    masks = pair_masks(network)
    record = recorded_rounds(rounds)
    where = {int(r): n for n, r in enumerate(record)}
    out = {key: np.full((len(STORES), trials, len(record)), np.nan) for key in ("accuracy", "error_far", "lie_share")}
    split = np.full((len(WAYS), 2, trials, len(record)), np.nan)              # relay, closer
    traced = {"relay": "relay", "closer": "relay_closer"}
    stores = [TracedRule(traced[kind], network, trials, step_network) if kind in traced
              else Store(kind, network, trials) for kind in STORES]
    counts = np.zeros((trials, len(observer), BIN_COUNT))
    trial_idx, pair_idx = np.arange(trials)[:, None], np.arange(len(observer))[None, :]
    for step in range(rounds):
        if step % BLOCK == 0:
            bins = stream.next_block()
        counts[trial_idx, pair_idx, bins[:, :, step % BLOCK]] += 1.0
        own = np.full((trials, size, size), np.nan)
        own[:, observer, observed] = histogram_mle(counts, h, g)
        keep = step_network.keep(own, "detect")
        for s, store in enumerate(stores):
            store.step(own, keep, step_network.lie[None, None, :])
            n = where.get(step + 1)
            if n is None:
                continue
            known = ~np.isnan(store.value)
            correct = known & ((store.value > EPSILON) == malicious[None, None, :])
            out["accuracy"][s, :, n] = correct[:, masks["receiver"]].mean(1)
            far = known[:, masks["far"]]
            total = np.where(far.any(1), far.sum(1), np.nan)
            error = np.abs(store.value - network["rates"][None, None, :])[:, masks["far"]]
            out["error_far"][s, :, n] = np.where(far, error, 0).sum(1) / total
            out["lie_share"][s, :, n] = np.where(far, store.share[:, masks["far"]], 0).sum(1) / total
            if STORES[s] in traced:
                split[:, list(traced).index(STORES[s]), :, n] = (
                    np.where(far, store.split[:, :, masks["far"]], 0).sum(2) / total)
    return dict(rounds=record, stores=np.array(STORES), split=split, **out)


def run(job):
    key, numbers, rounds = job
    return key, simulate(networks()[key], numbers, SEED, rounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT/"visualization"/"results")
    args = parser.parse_args()
    jobs = [(key, list(range(first, min(first + 10, args.trials))), args.rounds)
            for key in "CBA" for first in range(0, args.trials, 10)]
    parts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, result in pool.map(run, jobs):            # keeps the trial order
            parts.setdefault(key, []).append(result)
    for key, results in parts.items():
        merged = {name: np.concatenate([r[name] for r in results], axis=1)
                  for name in ("accuracy", "error_far", "lie_share")}
        merged["split"] = np.concatenate([r["split"] for r in results], axis=2)
        np.savez_compressed(args.output/f"correction_{key}.npz", rounds=results[0]["rounds"],
                            stores=results[0]["stores"], **merged)


if __name__ == "__main__":
    main()
