#!/usr/bin/env python3
"""Week 4.5 Part 2: per-agent raw-history MPE/SuMPE rates, Byzantine only.

Derived from Week 4; valuations, reports, attackers and allocation are retained.
One central detector observes every agent once per round and always keeps beta
and the complete history. The simulator knows attack flags to create samples;
original/estimated inference receives raw observations and independent confirmed
calibration only. Estimated acceptance uses labeled H/G histograms and a target
prior fitted separately on each agent's history. It is a heuristic, not a
certified posterior upper bound. SuMPE corrects kappa BEFORE taking 1-kappa.

Cumulative trust remains a control. Rate gates warm up, update at checkpoints,
and retain the last successful estimate/decision between checkpoints and on
explicitly logged failure. Oracle SuMPE may be configured as a benchmark using
true priors/distributions; it is not an unknown-rate learned detector. Identity
oracle and truthful controls retain their evaluation roles. Prediction totals
still use future true values as in Week 4, and no NSW guarantee is asserted for
changing eligibility.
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
)
GATE_MODES = ("none", "detector", "original_mpe", "sumpe_estimated",
              "em_only", "sumpe_oracle", "oracle", "truthful")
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
    gate_start_round: int = 1
    acceptable_true_rate: float = .2

    def __post_init__(self) -> None:
        if self.gate_start_round < 1 or not 0 <= self.acceptable_true_rate < 1:
            raise ValueError("Invalid gate start or evaluation rate boundary")
        if self.n_legitimate < 1 or self.n_malicious < 0 or self.n_rounds < 1:
            raise ValueError("Need at least one legitimate agent and one round")
        if self.n_trials < 1 or self.gate_mode not in GATE_MODES:
            raise ValueError("Invalid trial count or gate mode")
        if not 0 <= self.allocation_alpha <= 1 or self.valuation_scale <= 0:
            raise ValueError("Invalid allocation alpha or valuation scale")
        if self.coalition_sync_every < 1:
            raise ValueError("coalition_sync_every must be positive")
        if self.attack_type != AttackType.BYZANTINE:
            raise ValueError("Week 4.5 supports Byzantine only")
        if not 0 <= self.base_attack_prob <= 1:
            raise ValueError("base_attack_prob must be a probability")
        if not all(0 <= value <= 1 for value in (
            self.trust_legitimate, self.trust_malicious_attack,
            self.trust_malicious_no_attack,
        )) or not math.isfinite(self.trust_std) or self.trust_std < 0:
            raise ValueError("Invalid trust observation parameters")
        if not math.isfinite(self.xi_0) or self.xi_0 < 0 \
                or not math.isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("Invalid cumulative-trust threshold parameters")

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


class CentralTrustDetector:
    """Observation-only baseline: one beta/history for every agent.

    No attack flags, true probabilities, private valuations or malicious
    identities enter this API. update_round accepts a complete vector of
    observations and rejects malformed rounds before changing any state.
    """

    def __init__(self, n_agents: int, xi_0: float, epsilon: float, rate_inference=None):
        if n_agents < 1 or not math.isfinite(xi_0) or xi_0 < 0 \
                or not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("Invalid central detector parameters")
        self.n_agents = n_agents
        self.beta = {j: 0.0 for j in range(n_agents)}
        self.observations: dict[int, list[float]] = {
            j: [] for j in range(n_agents)
        }
        # Each rate uses this agent's RAW history, never beta or pooled F.
        self.attack_rate_estimates: dict[int, Optional[float]] = {
            j: None for j in range(n_agents)
        }
        self.flagged_agents: set[int] = set()
        self.rounds_observed = 0
        self.rate_inference = rate_inference
        self.rate_status = {j: "warmup" if rate_inference else "not_applicable"
                            for j in range(n_agents)}
        self.rate_estimate_round = {j: None for j in range(n_agents)}
        self.primary_rate_estimates = {j: None for j in range(n_agents)}
        self.primary_rate_estimate_round = {j: None for j in range(n_agents)}
        self.rate_decision_method = {j: None for j in range(n_agents)}
        self.rate_decision_threshold = {j: rate_inference.threshold if rate_inference else None
                                        for j in range(n_agents)}
        self.xi_0 = xi_0
        self.epsilon = epsilon

    def threshold(self, t: int) -> float:
        return self.xi_0 * math.sqrt(
            (1.0 + self.epsilon) * (t + 1) * math.log(t + 2)
        )

    def update_round(self, observations: np.ndarray) -> None:
        values = np.asarray(observations, dtype=float)
        if values.shape != (self.n_agents,) or not np.isfinite(values).all() \
                or np.any((values < 0) | (values > 1)):
            raise ValueError("Need one finite observation in [0,1] per agent")
        for subject, value in enumerate(values):
            observation = float(value)
            self.observations[subject].append(observation)
            self.beta[subject] += observation
        self.rounds_observed += 1
        # Preserve Week 3's zero-based t: after k completed observations,
        # xi = xi_0 * sqrt((1+epsilon)*k*log(k+1)).
        if self.rate_inference is None:
            self.flagged_agents = self.detected(self.rounds_observed - 1)
        elif self.rate_inference.is_checkpoint(self.rounds_observed):
            for j in range(self.n_agents):
                result = self.rate_inference.estimate(
                    self.observations[j], j, self.rounds_observed
                )
                self.rate_status[j] = result.status
                if result.status == "ok":
                    self.primary_rate_estimates[j] = result.attack_rate_estimate
                    self.primary_rate_estimate_round[j] = self.rounds_observed
                    self.attack_rate_estimates[j] = result.attack_rate_estimate
                    self.rate_estimate_round[j] = self.rounds_observed
                    self.rate_decision_method[j] = result.method
                    self.rate_decision_threshold[j] = self.rate_inference.threshold
                    decision_status = "updated"
                elif result.fallback_method is not None:
                    self.attack_rate_estimates[j] = result.fallback_attack_rate
                    self.rate_estimate_round[j] = self.rounds_observed
                    self.rate_decision_method[j] = result.fallback_method
                    self.rate_decision_threshold[j] = result.fallback_threshold
                    decision_status = "fallback_em"
                else:
                    decision_status = "held_after_failure"
                if decision_status != "held_after_failure":
                    if self.attack_rate_estimates[j] > self.rate_decision_threshold[j]:
                        self.flagged_agents.add(j)
                    else:
                        self.flagged_agents.discard(j)
                # Other failures hold the last valid decision, including an
                # earlier EM fallback. Primary SuMPE estimates remain separate.
                self.rate_inference.records.append({
                    "round": self.rounds_observed, "agent_id": j,
                    "decision_threshold": self.rate_decision_threshold[j],
                    "decision_method": self.rate_decision_method[j],
                    "decision_status": decision_status,
                    "decision_rate_used": self.attack_rate_estimates[j],
                    "decision_estimate_round": self.rate_estimate_round[j],
                    "last_valid_primary_rate": self.primary_rate_estimates[j],
                    "last_valid_primary_round": self.primary_rate_estimate_round[j],
                    "flagged": j in self.flagged_agents, **result.to_dict(),
                })

    def detected(self, t: int) -> set[int]:
        if self.rate_inference is not None:
            return self.flagged_agents.copy()
        if not self.beta:
            return set()
        maximum = max(self.beta.values())
        cutoff = self.threshold(t)
        return {j for j, value in self.beta.items() if maximum - value > cutoff}

    def beta_gap(self, subject: int) -> float:
        return max(self.beta.values()) - self.beta[subject]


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
    """One central detector; cumulative or checkpoint-rate gate."""

    def __init__(self, cfg: ExperimentConfig, rate_inference=None):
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
        if cfg.gate_mode in ("original_mpe", "sumpe_estimated", "em_only", "sumpe_oracle"):
            if rate_inference is None or rate_inference.method != cfg.gate_mode:
                raise ValueError("A rate gate requires its matching calibrated inference engine")
        elif rate_inference is not None:
            raise ValueError("Cumulative/no-gate controls must not receive a rate engine")
        self.detector = CentralTrustDetector(self.n, cfg.xi_0, cfg.epsilon, rate_inference)
        self.observation_counts = np.zeros(self.n, dtype=int)
        self.attack_counts = np.zeros(self.n, dtype=int)
        self.true_utilities = np.zeros(self.n)
        self.reported_greedy_utility = np.zeros(self.n)
        self.true_greedy_utility = np.zeros(self.n)
        self.cumulative_malicious_allocation = 0.0
        self.cumulative_false_exclusion_agent_rounds = 0
        self.cumulative_rate_negative_exclusion_agent_rounds = 0
        self.cumulative_false_exclusion_utility_proxy = 0.0
        self.cumulative_held_budget = 0.0
        self.history: list[dict] = []
        self.agent_trace: list[dict] = []
        self.observation_trace: list[dict] = []
        self.ground_truth_trace: list[dict] = []
        self.last_reports = np.zeros(self.n)
        self.last_allocation = np.zeros(self.n)
        self.last_set_aside = np.zeros(self.n)
        self.last_greedy = np.zeros(self.n)
        self.last_observations = np.zeros(self.n)
        self.last_flagged: set[int] = set()
        mask = np.array([j in self.legit_set for j in range(self.n)])
        self.offline_nsw, _, _, self.offline_diagnostics = offline_optimal_nsw(
            self.true_vals, mask
        )

    def _trust_observation(self, subject: int, attacking: bool) -> float:
        """Simulator channel: attack flags select H_no_attack or G_attack.

        This function is outside the detector. Preserve Week 3's clipped
        Gaussian distributions, including the separate legitimate mean.
        """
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
        xi_t = self.detector.threshold(t)
        for m, attacker in self.mal_agents.items():
            attacking, factor = attacker.decide(
                t, self.detector.beta_gap(m), xi_t, sync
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

    def _update_detector(self, attacks: dict[int, bool]) -> np.ndarray:
        # Exactly n generator calls, including flagged/excluded agents.
        observations = np.asarray([
            self._trust_observation(subject, attacks.get(subject, False))
            for subject in range(self.n)
        ])
        # Inference receives only the observation vector.
        self.detector.update_round(observations)
        self.observation_counts += 1
        return observations

    def step(self, t: int) -> dict:
        cfg = self.cfg
        if t != len(self.history) or not 0 <= t < cfg.n_rounds:
            raise ValueError("Rounds must run once each, in order, within the horizon")
        pre_gaps = {j: self.detector.beta_gap(j) for j in range(self.n)}
        reports, attacks = self._reports_and_attacks(t)
        observations = self._update_detector(attacks)
        detected = self.detector.flagged_agents.copy()
        if cfg.gate_mode in ("none", "truthful") or t + 1 < cfg.gate_start_round:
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
        rate_positives = self.mal_set if cfg.base_attack_prob > cfg.acceptable_true_rate \
            and cfg.gate_mode != "truthful" else set()
        rate_negatives = set(range(self.n)) - rate_positives
        self.cumulative_rate_negative_exclusion_agent_rounds += len(excluded & rate_negatives)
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
            "rate_positive_detection_rate": len(detected & rate_positives) / max(len(rate_positives), 1),
            "rate_negative_false_positive_rate": len(detected & rate_negatives) / max(len(rate_negatives), 1),
            "rate_negative_exclusion_agent_rounds": self.cumulative_rate_negative_exclusion_agent_rounds,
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
        self.last_observations = observations.copy()
        self.last_flagged = detected
        for j in range(self.n):
            attacking = bool(attacks.get(j, False))
            self.attack_counts[j] += int(attacking)
            self.observation_trace.append({
                "round": t + 1,
                "agent_id": j,
                "trust_observation": float(observations[j]),
                "cumulative_trust": self.detector.beta[j],
            })
            self.ground_truth_trace.append({
                "round": t + 1,
                "agent_id": j,
                "is_malicious": j in self.mal_set,
                "attacking": attacking,
                "true_attack_probability": cfg.base_attack_prob
                    if j in self.mal_set and cfg.gate_mode != "truthful" else 0.0,
                "realized_attack_fraction": float(self.attack_counts[j] / (t + 1)),
                "true_valuation": float(self.true_vals[j, t]),
                "true_greedy_utility": float(self.true_greedy_utility[j]),
            })
            self.agent_trace.append({
                "round": t + 1,
                "agent_id": j,
                "beta_gap_pre": pre_gaps[j],
                "beta_gap_post": self.detector.beta_gap(j),
                "cumulative_trust": self.detector.beta[j],
                "xi_t": self.detector.threshold(t),
                "flagged": j in detected,
                "excluded": j in excluded,
                "allocation_round": float(alloc[j]),
                "set_aside_allocation_round": float(set_aside[j]),
                "greedy_allocation_round": float(greedy[j]),
                "reported_valuation": float(reports[j]),
                "reported_greedy_utility": float(self.reported_greedy_utility[j]),
                "estimated_attack_rate": self.detector.attack_rate_estimates[j],
                "rate_status": self.detector.rate_status[j],
                "rate_estimate_round": self.detector.rate_estimate_round[j],
                "rate_threshold": self.detector.rate_decision_threshold[j],
                "rate_decision_method": self.detector.rate_decision_method[j],
                "last_valid_primary_rate": self.detector.primary_rate_estimates[j],
                "last_valid_primary_round": self.detector.primary_rate_estimate_round[j],
            })
        return row

    def run(self) -> list[dict]:
        for t in range(len(self.history), self.cfg.n_rounds):
            self.step(t)
        self.validate_observation_history()
        return self.history

    def validate_observation_history(self) -> None:
        """Raw history and beta remain complete, independent of labels or subsampling."""
        rounds = len(self.history)
        if not np.all(self.observation_counts == rounds) \
                or self.detector.rounds_observed != rounds:
            raise AssertionError("Each agent must have one observation per round")
        for j, observations in self.detector.observations.items():
            if len(observations) != rounds:
                raise AssertionError("An agent has missing or duplicate observations")
            if not np.isclose(self.detector.beta[j], math.fsum(observations),
                              rtol=1e-12, atol=1e-12):
                raise AssertionError("Cumulative trust does not equal raw observation sum")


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
