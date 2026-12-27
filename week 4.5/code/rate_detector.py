"""Checkpoint inference on separate per-agent raw histories."""
from __future__ import annotations
from dataclasses import replace
import time
import numpy as np
from trust_calibration import oracle_acceptance
from trust_mpe import estimate_attack_rate, RateEstimate

RATE_METHODS = ("original_mpe", "sumpe_estimated", "em_only", "sumpe_oracle")
LOW_RETENTION_STATUSES = ("no_retained_samples", "insufficient_retained_samples")


class RateInference:
    def __init__(self, reference, method, threshold, *, learned=None,
                 oracle_parameters=None, warmup=200, interval=50, seed=0,
                 fallback_threshold=None):
        if method not in RATE_METHODS or not 0 < threshold < 1:
            raise ValueError("Need a supported method and a positive rate threshold")
        if warmup < 30 or interval < 1:
            raise ValueError("Invalid rate-estimation schedule")
        if method in ("sumpe_estimated", "em_only") and learned is None:
            raise ValueError("Estimated acceptance needs labeled calibration")
        if method == "sumpe_oracle" and oracle_parameters is None:
            raise ValueError("Oracle SuMPE is an explicitly configured benchmark")
        self.reference = np.asarray(reference).copy()
        self.reference.setflags(write=False)
        self.method, self.threshold = method, threshold
        self.learned, self.oracle_parameters = learned, oracle_parameters
        if fallback_threshold is not None and not 0 < fallback_threshold < 1:
            raise ValueError("Invalid independently calibrated fallback threshold")
        self.fallback_threshold = fallback_threshold
        self.warmup, self.interval, self.seed = warmup, interval, seed
        self.records: list[dict] = []

    def is_checkpoint(self, round_number):
        return round_number >= self.warmup and (round_number-self.warmup) % self.interval == 0

    def estimate(self, observations, agent, round_number):
        started = time.perf_counter()
        # Inference seed never depends on gate mode or ground truth.
        seed = int(np.random.SeedSequence([self.seed, 71, agent, round_number])
                   .generate_state(1)[0])
        acceptance = prior = None
        try:
            if self.method in ("sumpe_estimated", "em_only"):
                acceptance, prior = self.learned.posterior(observations)
                if self.method == "em_only":
                    return RateEstimate(method="em_only", status="ok",
                        n_mixture=len(observations), n_reference=len(self.reference),
                        attack_rate_estimate=prior, acceptance_prior_estimate=prior,
                        elapsed_seconds=time.perf_counter()-started)
            elif self.method == "sumpe_oracle":
                parameters = self.oracle_parameters
                acceptance = oracle_acceptance(
                    observations, parameters["rates"][agent],
                    parameters["no_attack_mean"], parameters["attack_mean"], parameters["std"],
                )
            result = estimate_attack_rate(observations, self.reference, self.method,
                                        acceptance_probability=acceptance, seed=seed,
                                        acceptance_prior_estimate=prior)
            if self.method == "sumpe_estimated" and result.status in LOW_RETENTION_STATUSES \
                    and prior is not None and self.fallback_threshold is not None:
                # Preserve SuMPE rate=None and its failure. EM drives a separate
                # decision; no acceptance floor, redraw or invented SuMPE rate.
                result = replace(result, fallback_method="em_only_fallback",
                                 fallback_attack_rate=prior,
                                 fallback_threshold=self.fallback_threshold)
            return result
        except (ValueError, RuntimeError, FloatingPointError) as error:
            return RateEstimate(method=self.method, status=getattr(error, "status", "failed"), n_mixture=len(observations),
                                n_reference=len(self.reference), error=str(error))
