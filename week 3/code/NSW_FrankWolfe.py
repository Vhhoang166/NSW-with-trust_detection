#!/usr/bin/env python3
"""Week 3: protected Algorithm 1 detectors and Frank-Wolfe offline NSW.

Standalone revision of the Week 1 NSW_Moradi_FrankWolfe experiment.

Threat model
------------
Each agent controls only its own valuation report. Every agent has an
independent protected detector. Detector observations, calculations, and
authenticated outputs cannot be changed by its host agent. A separate,
noisy verification channel has lower expected trust for an actively false
report. This channel is an explicit modeling assumption, not a sensor
implementation. Its signal depends on the attack flag, not distortion size.

The allocator sees submitted reports and protected detector votes, never
true valuations. True valuations are used only to score utility and the
clairvoyant offline benchmark. Prediction totals are synthetic forecasts
generated from future true values for controlled stress tests; they are
not a deployed historical predictor. The attacker is allowed to inspect
all protected beta gaps as a strong, full-information stress test.

Each round verifies reports, votes, and then allocates. If no agent remains
eligible, the budget is held for that round. The current eligible set
receives an equal set-aside; the greedy baseline uses the original, fixed
population size. No paper guarantee is asserted for this changing-set
extension.

Four paired allocation modes use the same seed: no gate, Algorithm 1 gate,
oracle gate, and truthful reports from all agents with no gate. The oracle
knows malicious identities only as an evaluation control. The companion
NSW_FrankWolfe_experiment.py runs the experiments and plots.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class AttackType(str, Enum):
    BYZANTINE = "byzantine"
    BURST = "burst"
    REPUTATION_POISON = "reputation_poison"
    TRUST_MIMICRY = "trust_mimicry"
    COMPOUND = "compound"


FOCUSED_ATTACKS = (
    AttackType.BYZANTINE,
    AttackType.BURST,
    AttackType.REPUTATION_POISON,
    AttackType.TRUST_MIMICRY,
)
GATE_MODES = ("none", "detector", "oracle", "truthful")
DISTORTION = {
    AttackType.BYZANTINE: (0.05, 9.0),
    AttackType.BURST: (0.02, 10.0),
    AttackType.REPUTATION_POISON: (0.40, 2.50),
    AttackType.TRUST_MIMICRY: (0.40, 2.50),
}


@dataclass(frozen=True)
class ExperimentConfig:
    n_legitimate: int = 10
    n_malicious: int = 4
    n_rounds: int = 2000
    n_trials: int = 10
    attack_type: AttackType = AttackType.BYZANTINE
    gate_mode: str = "detector"
    seed: int = 42
    base_attack_prob: float = 0.75
    trust_legitimate: float = 0.63
    trust_malicious_attack: float = 0.52
    trust_malicious_no_attack: float = 0.63
    trust_std: float = 0.14
    xi_0: float = 0.25
    epsilon: float = 0.10
    allocation_alpha: float = 0.50
    poison_warmup_rounds: int = 50
    mimicry_margin: float = 0.02
    coalition_sync_every: int = 10
    coalition_amplify: float = 9.0
    valuation_model: str = "lognormal"
    valuation_scale: float = 14.0
    prediction_scenario: str = "mild_noise"

    def __post_init__(self) -> None:
        if self.n_legitimate < 1 or self.n_malicious < 0 or self.n_rounds < 1:
            raise ValueError("Need at least one legitimate agent and one round")
        if self.n_trials < 1 or self.gate_mode not in GATE_MODES:
            raise ValueError("Invalid trial count or gate mode")
        if not 0 <= self.allocation_alpha <= 1 or self.valuation_scale <= 0:
            raise ValueError("Invalid allocation alpha or valuation scale")
        if self.coalition_sync_every < 1:
            raise ValueError("coalition_sync_every must be positive")

    @property
    def n_agents(self) -> int:
        return self.n_legitimate + self.n_malicious


def seeded_rng(seed: int, stream: int, agent: int = 0) -> np.random.Generator:
    """Separate valuation, trust, attack, prediction, and coalition streams."""
    return np.random.default_rng(np.random.SeedSequence([seed, stream, agent]))


def generate_valuations(cfg: ExperimentConfig) -> np.ndarray:
    rng = seeded_rng(cfg.seed, 1)
    shape = (cfg.n_agents, cfg.n_rounds)
    if cfg.valuation_model == "lognormal":
        raw = rng.lognormal(mean=0.0, sigma=0.80, size=shape)
    elif cfg.valuation_model == "pareto":
        raw = rng.pareto(a=2.0, size=shape) + 1.0
    else:
        raise ValueError("valuation_model must be lognormal or pareto")
    # A fixed divisor keeps legitimate values unchanged when malicious count
    # changes under the same seed. Budget remains exactly 1 per round.
    return raw / cfg.valuation_scale


def generate_predictions(cfg: ExperimentConfig, true_vals: np.ndarray) -> np.ndarray:
    """Synthetic total-value predictions; their future-data origin is explicit."""
    rng = seeded_rng(cfg.seed, 4)
    totals = true_vals.sum(axis=1)
    scenario = cfg.prediction_scenario
    if scenario == "ideal":
        predicted = totals.copy()
    elif scenario == "mild_noise":
        predicted = totals * rng.uniform(0.7, 1.3, cfg.n_agents)
    elif scenario == "severe_over":
        predicted = totals * 10.0
    elif scenario == "severe_under":
        predicted = totals * 0.1
    elif scenario == "asymmetric_outlier":
        predicted = totals.copy()
        idx = int(rng.integers(cfg.n_agents))
        predicted[idx] *= 1000.0
    elif scenario == "adversarial":
        predicted = np.sort(totals)[::-1]
    elif scenario == "random_permutation":
        predicted = totals[rng.permutation(cfg.n_agents)]
    elif scenario == "half_over_half_under":
        predicted = totals.copy()
        group = rng.permutation(cfg.n_agents)
        predicted[group[:cfg.n_agents // 2]] *= 2.0
        predicted[group[cfg.n_agents // 2:]] *= 0.5
    else:
        raise ValueError(f"Unknown prediction scenario: {scenario}")
    return np.maximum(predicted, 1e-10)


class TrustDetector:
    """Protected observer: cumulative trust for every other agent."""

    def __init__(self, agent_id: int, n_agents: int, xi_0: float, epsilon: float):
        self.id = agent_id
        self.beta = {j: 0.0 for j in range(n_agents) if j != agent_id}
        self.xi_0 = xi_0
        self.epsilon = epsilon

    def threshold(self, t: int) -> float:
        return self.xi_0 * math.sqrt(
            (1.0 + self.epsilon) * (t + 1) * math.log(t + 2)
        )

    def update(self, subject: int, observation: float) -> None:
        self.beta[subject] += observation

    def detected(self, t: int) -> set[int]:
        if not self.beta:
            return set()
        maximum = max(self.beta.values())
        cutoff = self.threshold(t)
        return {j for j, value in self.beta.items() if maximum - value > cutoff}

    def beta_gap(self, subject: int) -> float:
        if subject == self.id or not self.beta:
            return 0.0
        return max(self.beta.values()) - self.beta[subject]


def majority_vote(detectors: dict[int, TrustDetector], n_agents: int, t: int
                  ) -> tuple[set[int], dict[int, int]]:
    """For 14 agents, each subject has 13 eligible votes and needs 7."""
    votes = {j: 0 for j in range(n_agents)}
    for detector in detectors.values():
        for subject in detector.detected(t):
            votes[subject] += 1
    flagged = {
        subject for subject, count in votes.items()
        if count > (n_agents - 1) / 2.0
    }
    return flagged, votes


class MaliciousAgent:
    """Week 1 attack timing and distortion, with final actions logged in step."""

    def __init__(self, agent_id: int, cfg: ExperimentConfig,
                 sub_type: Optional[AttackType] = None):
        self.id = agent_id
        self.cfg = cfg
        self.sub_type = sub_type
        self.rng = seeded_rng(cfg.seed, 3, agent_id)
        self.attack_history: list[bool] = []
        self.distortion_history: list[float] = []

    def decide(self, t: int, global_gap: float, xi_t: float,
               sync: bool) -> tuple[bool, float]:
        kind = self.cfg.attack_type
        if kind == AttackType.COMPOUND:
            kind = self.sub_type or AttackType.BYZANTINE
        if kind == AttackType.BYZANTINE:
            prob = self.cfg.base_attack_prob
            bounds = DISTORTION[kind]
        elif kind == AttackType.BURST:
            burst = t % 10 < 3
            prob = 0.95 if burst else 0.08
            bounds = (0.02, 10.0) if burst else (0.88, 1.12)
        elif kind == AttackType.REPUTATION_POISON:
            if t < self.cfg.poison_warmup_rounds:
                prob, bounds = 0.01, (0.98, 1.02)
            else:
                safe = global_gap < xi_t - self.cfg.mimicry_margin
                prob = 0.80 if safe else 0.03
                bounds = DISTORTION[kind]
        else:
            safe = global_gap < xi_t - self.cfg.mimicry_margin
            prob = 0.75 if safe else 0.03
            bounds = DISTORTION[AttackType.TRUST_MIMICRY]
        if self.cfg.attack_type == AttackType.COMPOUND and sync:
            prob = 0.97
        attacking = bool(self.rng.random() < prob)
        factor = float(self.rng.uniform(*bounds)) if attacking else 1.0
        return attacking, factor

    def record(self, attacking: bool, factor: float) -> None:
        self.attack_history.append(attacking)
        self.distortion_history.append(factor)


def compute_nsw(utilities: np.ndarray) -> float:
    if len(utilities) == 0 or np.any(utilities <= 0):
        return 0.0
    return float(np.exp(np.log(utilities).mean()))


FW_MAX_ITERATIONS = 1000
FW_TOLERANCE = 1e-6
_OFFLINE_CACHE: dict[tuple[tuple[int, int], bytes], tuple[
    float, np.ndarray, np.ndarray, dict[str, float]
]] = {}


def frank_wolfe_offline_nsw(
    v_true: np.ndarray, legit_mask: np.ndarray,
    max_iterations: int = FW_MAX_ITERATIONS, tolerance: float = FW_TOLERANCE,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    """Week 1 full-horizon offline benchmark, with convergence diagnostics."""
    started = time.perf_counter()
    values = np.asarray(v_true[np.asarray(legit_mask, dtype=bool), :], dtype=float)
    n_agents, n_rounds = values.shape
    if n_agents == 0 or n_rounds == 0:
        raise ValueError("Frank-Wolfe needs legitimate agents and rounds")
    allocation = np.full((n_agents, n_rounds), 1.0 / n_agents)
    utilities = np.maximum((values * allocation).sum(axis=1), 1e-15)
    rounds = np.arange(n_rounds)
    gap = float("inf")
    iteration = 0
    for iteration in range(1, max_iterations + 1):
        scores = values / utilities[:, None]
        winners = np.argmax(scores, axis=0)
        oracle = np.zeros_like(allocation)
        oracle[winners, rounds] = 1.0
        oracle_utilities = np.bincount(
            winners, weights=values[winners, rounds], minlength=n_agents
        ).astype(float)
        gap = float(scores[winners, rounds].sum() - n_agents)
        if gap <= tolerance:
            break
        direction = oracle_utilities - utilities

        def derivative(step: float) -> float:
            candidate = np.maximum(utilities + step * direction, 1e-15)
            return float(np.sum(direction / candidate))

        if derivative(0.0) <= 0.0:
            break
        upper = 1.0 - 1e-12
        if derivative(upper) >= 0.0:
            step = upper
        else:
            lower = 0.0
            for _ in range(40):
                midpoint = (lower + upper) / 2.0
                if derivative(midpoint) > 0.0:
                    lower = midpoint
                else:
                    upper = midpoint
            step = (lower + upper) / 2.0
        allocation += step * (oracle - allocation)
        utilities = np.maximum(utilities + step * direction, 1e-15)
    diagnostics = {
        "iterations": float(iteration),
        "final_gap_sum_log": gap,
        "elapsed_seconds": time.perf_counter() - started,
        "converged": float(gap <= tolerance),
    }
    return compute_nsw(utilities), utilities, allocation, diagnostics


def offline_optimal_nsw(v_true: np.ndarray, legit_mask: np.ndarray
                        ) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    values = np.ascontiguousarray(v_true[np.asarray(legit_mask, dtype=bool), :])
    key = (values.shape, values.tobytes())
    if key not in _OFFLINE_CACHE:
        _OFFLINE_CACHE[key] = frank_wolfe_offline_nsw(v_true, legit_mask)
    return _OFFLINE_CACHE[key]


def compute_allocation_min_price_sec74(
    predicted_util: np.ndarray, values_round: np.ndarray, budget: float
) -> np.ndarray:
    """Week 1 Section 7.4 water-filling allocation for the greedy budget."""
    n_agents = predicted_util.size
    allocation = np.zeros(n_agents)
    if n_agents == 0 or budget <= 0:
        return allocation
    u = np.maximum(predicted_util.astype(float), 1e-10)
    v = np.maximum(values_round.astype(float), 0.0)
    positive = v > 1e-12
    if not np.any(positive):
        allocation[:] = budget / n_agents
        return allocation
    order = np.argsort(-(v / u))
    u_sorted = u[order].copy()
    v_sorted = v[order].copy()
    n_pos = int(positive.sum())
    z_sorted = np.zeros(n_pos)
    remaining = float(budget)
    if n_pos == 1:
        z_sorted[0] = remaining
    else:
        for i in range(n_pos - 1):
            ratio = v_sorted[i + 1] / u_sorted[i + 1]
            if ratio <= 0:
                continue
            delta = max(0.0, 1.0 / ratio - u_sorted[i] / v_sorted[i])
            needed = (i + 1) * delta
            if needed <= 0:
                continue
            if needed <= remaining:
                z_sorted[:i + 1] += delta
                u_sorted[:i + 1] += v_sorted[:i + 1] * delta
                remaining -= needed
            else:
                z_sorted[:i + 1] += remaining / (i + 1)
                remaining = 0.0
                break
        if remaining > 0:
            z_sorted += remaining / n_pos
    allocation[order[:n_pos]] = z_sorted
    if allocation.sum() > 0:
        allocation *= budget / allocation.sum()
    return allocation


def trusted_online_allocation(
    reports: np.ndarray, trusted_ids: list[int], predicted_totals: np.ndarray,
    reported_greedy_utility: np.ndarray, budget: float = 1.0,
    alpha: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate among eligible agents; hold budget if nobody is eligible."""
    n_total = len(reports)
    set_aside = np.zeros(n_total)
    greedy = np.zeros(n_total)
    if not trusted_ids:
        return np.zeros(n_total), set_aside, greedy
    eligible = np.asarray(trusted_ids, dtype=int)
    set_aside[eligible] = alpha * budget / len(eligible)
    # The promised-share baseline remains tied to the initial population.
    predicted_utility = np.maximum(
        reported_greedy_utility[eligible] + alpha * predicted_totals[eligible] / n_total,
        1e-10,
    )
    greedy[eligible] = compute_allocation_min_price_sec74(
        predicted_utility, reports[eligible], (1.0 - alpha) * budget
    )
    allocation = set_aside + greedy
    return allocation, set_aside, greedy


class NSWTrustworthySim:
    """Paired Week 3 simulation with protected votes and a strict gate."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.n = cfg.n_agents
        self.legit_ids = list(range(cfg.n_legitimate))
        self.mal_ids = list(range(cfg.n_legitimate, self.n))
        self.legit_set = set(self.legit_ids)
        self.mal_set = set(self.mal_ids)
        self.true_vals = generate_valuations(cfg)
        self.predicted_totals = generate_predictions(cfg, self.true_vals)
        self.trust_rng = seeded_rng(cfg.seed, 2)
        self.coalition_rng = seeded_rng(cfg.seed, 6)
        subtype_rng = seeded_rng(cfg.seed, 5)
        subtypes = (
            AttackType.BYZANTINE, AttackType.BURST, AttackType.TRUST_MIMICRY
        )
        self.mal_agents = {
            m: MaliciousAgent(
                m, cfg,
                sub_type=subtypes[int(subtype_rng.integers(len(subtypes)))]
                if cfg.attack_type == AttackType.COMPOUND else None,
            )
            for m in self.mal_ids
        }
        # Every host receives a protected detector, including malicious hosts.
        self.detectors = {
            i: TrustDetector(i, self.n, cfg.xi_0, cfg.epsilon)
            for i in range(self.n)
        }
        self.observation_counts = np.zeros((self.n, self.n), dtype=int)
        self.true_utilities = np.zeros(self.n)
        self.reported_greedy_utility = np.zeros(self.n)
        self.true_greedy_utility = np.zeros(self.n)
        self.cumulative_malicious_allocation = 0.0
        self.cumulative_false_exclusion_agent_rounds = 0
        self.cumulative_false_exclusion_utility_proxy = 0.0
        self.cumulative_held_budget = 0.0
        self.history: list[dict] = []
        self.agent_trace: list[dict] = []
        self.last_reports = np.zeros(self.n)
        self.last_allocation = np.zeros(self.n)
        self.last_set_aside = np.zeros(self.n)
        self.last_greedy = np.zeros(self.n)
        self.last_votes = {j: 0 for j in range(self.n)}
        self.pre_attack_gap_max: dict[int, float] = {}
        self.pre_attack_gap_median: dict[int, float] = {}
        mask = np.array([j in self.legit_set for j in range(self.n)])
        self.offline_nsw, _, _, self.offline_diagnostics = offline_optimal_nsw(
            self.true_vals, mask
        )

    def _beta_gap_summary(self, subject: int) -> tuple[float, float]:
        gaps = [
            detector.beta_gap(subject)
            for observer, detector in self.detectors.items()
            if observer != subject
        ]
        if not gaps:
            return 0.0, 0.0
        return float(max(gaps)), float(np.median(gaps))

    def _trust_observation(self, subject: int, attacking: bool) -> float:
        if subject in self.legit_set:
            mean = self.cfg.trust_legitimate
        elif attacking:
            mean = self.cfg.trust_malicious_attack
        else:
            mean = self.cfg.trust_malicious_no_attack
        return float(np.clip(
            self.trust_rng.normal(mean, self.cfg.trust_std), 0.0, 1.0
        ))

    def _reports_and_attacks(self, t: int) -> tuple[np.ndarray, dict[int, bool]]:
        reports = self.true_vals[:, t].copy()
        attacks: dict[int, bool] = {}
        if self.cfg.gate_mode == "truthful":
            for m, attacker in self.mal_agents.items():
                attacks[m] = False
                attacker.record(False, 1.0)
            return reports, attacks
        sync = (
            self.cfg.attack_type == AttackType.COMPOUND
            and t % self.cfg.coalition_sync_every == 0
        )
        xi_t = self.detectors[0].threshold(t)
        for m, attacker in self.mal_agents.items():
            gap_max, gap_median = self._beta_gap_summary(m)
            self.pre_attack_gap_max[m] = gap_max
            self.pre_attack_gap_median[m] = gap_median
            attacking, factor = attacker.decide(
                t, gap_max, xi_t, sync
            )
            if sync:
                # The coalition coordinates its own reports only. These are
                # the final actions and therefore the actions stored in history.
                attacking = True
                factor = float(
                    self.cfg.coalition_amplify
                    * self.coalition_rng.uniform(0.8, 1.2)
                )
            if attacking:
                reports[m] = self.true_vals[m, t] * factor
            attacks[m] = attacking
            attacker.record(attacking, factor if attacking else 1.0)
        return reports, attacks

    def _update_detectors(self, t: int, attacks: dict[int, bool]) -> None:
        for observer, detector in self.detectors.items():
            for subject in range(self.n):
                if subject == observer:
                    continue
                observation = self._trust_observation(
                    subject, attacks.get(subject, False)
                )
                detector.update(subject, observation)
                self.observation_counts[observer, subject] += 1

    def step(self, t: int) -> dict:
        cfg = self.cfg
        reports, attacks = self._reports_and_attacks(t)
        self._update_detectors(t, attacks)
        detected, votes = majority_vote(self.detectors, self.n, t)
        if cfg.gate_mode in ("none", "truthful"):
            excluded = set()
        elif cfg.gate_mode == "oracle":
            excluded = self.mal_set.copy()
        else:
            excluded = detected.copy()
        trusted = [j for j in range(self.n) if j not in excluded]
        alloc, set_aside, greedy = trusted_online_allocation(
            reports, trusted, self.predicted_totals,
            self.reported_greedy_utility, alpha=cfg.allocation_alpha,
        )
        if not np.allclose(alloc, set_aside + greedy, atol=1e-10):
            raise AssertionError("Allocation components do not sum")
        if np.any(alloc[list(excluded)] > 1e-12):
            raise AssertionError("An excluded agent received allocation")
        if not np.isclose(alloc.sum(), 1.0 if trusted else 0.0, atol=1e-9):
            raise AssertionError("Allocation does not match hold policy")

        false_excluded = excluded & self.legit_set
        self.cumulative_false_exclusion_agent_rounds += len(false_excluded)
        if false_excluded:
            # Direct one-round opportunity cost from falsely excluding a
            # legitimate agent, holding reports and allocator state fixed.
            restored = sorted(set(trusted) | false_excluded)
            counterfactual, _, _ = trusted_online_allocation(
                reports, restored, self.predicted_totals,
                self.reported_greedy_utility, alpha=cfg.allocation_alpha,
            )
            false_ids = list(false_excluded)
            self.cumulative_false_exclusion_utility_proxy += float(
                np.sum(
                    np.maximum(counterfactual[false_ids] - alloc[false_ids], 0.0)
                    * self.true_vals[false_ids, t]
                )
            )

        # Only true utility is scored using private true valuations. Future
        # allocation state is updated using the reports the allocator saw.
        self.true_utilities += self.true_vals[:, t] * alloc
        self.reported_greedy_utility += reports * greedy
        self.true_greedy_utility += self.true_vals[:, t] * greedy
        self.cumulative_malicious_allocation += float(alloc[self.mal_ids].sum())
        self.cumulative_held_budget += max(0.0, 1.0 - float(alloc.sum()))
        nsw = compute_nsw(self.true_utilities[self.legit_ids])
        exact_labels = detected == self.mal_set
        row = {
            "round": t + 1,
            "online_nsw": nsw,
            "nsw_ratio": nsw / self.offline_nsw if self.offline_nsw > 0 else 0.0,
            "offline_nsw_full_horizon": self.offline_nsw,
            "detection_rate": len(detected & self.mal_set)
            / max(len(self.mal_ids), 1),
            "false_positive_rate": len(detected & self.legit_set)
            / len(self.legit_ids),
            "exact_labels": exact_labels,
            "detected": frozenset(detected),
            "excluded": frozenset(excluded),
            "malicious_allocation": self.cumulative_malicious_allocation,
            "malicious_allocation_round": float(alloc[self.mal_ids].sum()),
            "false_exclusion_agent_rounds":
                self.cumulative_false_exclusion_agent_rounds,
            "false_exclusion_utility_proxy":
                self.cumulative_false_exclusion_utility_proxy,
            "held_budget": self.cumulative_held_budget,
            "attacking_count": sum(attacks.values()),
            "minimum_legitimate_utility": float(
                self.true_utilities[self.legit_ids].min()
            ),
        }
        self.history.append(row)
        self.last_reports = reports
        self.last_allocation = alloc
        self.last_set_aside = set_aside
        self.last_greedy = greedy
        self.last_votes = votes
        if cfg.gate_mode == "detector":
            for m in self.mal_ids:
                self.agent_trace.append({
                    "round": t + 1,
                    "agent_id": m,
                    "beta_gap_max_pre": self.pre_attack_gap_max[m],
                    "beta_gap_median_pre": self.pre_attack_gap_median[m],
                    "xi_t": self.detectors[0].threshold(t),
                    "votes_post": votes[m],
                    "votes_required": (self.n - 1) // 2 + 1,
                    "attacking": attacks[m],
                    "true_valuation": float(self.true_vals[m, t]),
                    "reported_valuation": float(reports[m]),
                    "greedy_allocation_round": float(greedy[m]),
                    "reported_greedy_utility": float(
                        self.reported_greedy_utility[m]
                    ),
                    "true_greedy_utility": float(self.true_greedy_utility[m]),
                })
        return row

    def run(self) -> list[dict]:
        for t in range(self.cfg.n_rounds):
            self.step(t)
        return self.history


def detection_milestones(history: list[dict]) -> tuple[
    Optional[int], Optional[int], bool
]:
    """First all-malicious flag and earliest exact-label suffix, if any."""
    first_all = next(
        (row["round"] for row in history if row["detection_rate"] == 1.0),
        None,
    )
    stable: Optional[int] = None
    for row in reversed(history):
        if not row["exact_labels"]:
            break
        stable = row["round"]
    return first_all, stable, stable is not None
