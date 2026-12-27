"""Normalize TIcE conventions and implement Algorithm 1 on per-agent raw F.

Vendored function modules only; no experiment script is imported.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import time
import numpy as np
from vendor.sumpe.TIcE import tice_wrapper
from vendor.sumpe.sumpe import rejection_sample, corrected_estimate


def raw_samples(values, name: str, minimum: int = 30) -> np.ndarray:
    samples = np.asarray(values, dtype=float)
    if samples.ndim != 1 or len(samples) < minimum:
        raise ValueError(f"{name} needs at least {minimum} raw one-dimensional observations")
    if not np.isfinite(samples).all() or np.any((samples < 0) | (samples > 1)):
        raise ValueError(f"{name} observations must be finite in [0,1]")
    return samples


def estimate_no_attack_proportion(mixture, reference, seed: int = 0) -> float:
    """H target=0, F target=1; TIcE negative prior -> kappa_H=1-alpha.

    The legacy wrapper draws folds with NumPy's global RNG. Restore its state
    even on failure so inference never changes evaluation observation/attack
    streams. This adapter is intentionally serial.
    """
    f = raw_samples(mixture, "F")
    h = raw_samples(reference, "H")
    data = np.concatenate([h, f])[:, None]
    target = np.concatenate([np.zeros(len(h), dtype=int), np.ones(len(f), dtype=int)])
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        alpha_negative = float(tice_wrapper(data, target, k=10, n_folds=10,
                                           delta=.2, maxSplits=500, n_splits=40))
    finally:
        np.random.set_state(state)
    kappa = 1. - alpha_negative
    if not np.isfinite(kappa) or not 0 <= kappa <= 1:
        raise ValueError("TIcE returned an invalid no-attack proportion")
    return kappa


@dataclass(frozen=True)
class RateEstimate:
    method: str
    status: str
    n_mixture: int
    n_reference: int
    n_retained: int | None = None
    c_hat: float | None = None
    kappa_retained: float | None = None
    kappa_estimate: float | None = None
    attack_rate_estimate: float | None = None
    acceptance_min: float | None = None
    acceptance_mean: float | None = None
    acceptance_max: float | None = None
    acceptance_prior_estimate: float | None = None
    fallback_method: str | None = None
    fallback_attack_rate: float | None = None
    fallback_threshold: float | None = None
    elapsed_seconds: float = 0.
    error: str = ""

    def to_dict(self):
        return asdict(self)


def estimate_attack_rate(mixture, reference, method="original_mpe", *,
                         acceptance_probability=None, seed=0,
                         acceptance_prior_estimate=None) -> RateEstimate:
    """Failures stay explicit with rate=None; never synthesize a zero rate."""
    if method not in ("original_mpe", "sumpe_oracle", "sumpe_estimated"):
        raise ValueError("Unknown trust MPE method")
    started = time.perf_counter()
    details = dict(method=method, n_mixture=len(mixture), n_reference=len(reference),
                   acceptance_prior_estimate=acceptance_prior_estimate)
    try:
        f = raw_samples(mixture, "F")
        h = raw_samples(reference, "H")
        if method == "original_mpe":
            retained, c_hat = f, 1.
        else:
            if acceptance_probability is None:
                raise ValueError("SuMPE requires an explicit posterior-based acceptance function")
            acceptance = np.asarray(acceptance_probability, dtype=float)
            if acceptance.shape != f.shape or not np.isfinite(acceptance).all() \
                    or np.any((acceptance < 0) | (acceptance > 1)):
                raise ValueError("Invalid acceptance probabilities")
            details.update(acceptance_min=float(acceptance.min()),
                           acceptance_mean=float(acceptance.mean()),
                           acceptance_max=float(acceptance.max()))
            try:
                retained, _, c_hat = rejection_sample(f, acceptance, rng=np.random.default_rng(seed))
            except ValueError as error:
                if "retained no mixture" in str(error):
                    details.update(n_retained=0, c_hat=0.)
                raise
        details.update(n_retained=len(retained), c_hat=c_hat)
        if len(retained) < 30:
            return RateEstimate(status="insufficient_retained_samples",
                                error="TIcE requires at least 30 retained samples",
                                elapsed_seconds=time.perf_counter()-started, **details)
        kappa_retained = estimate_no_attack_proportion(retained, h, seed=seed)
        # Correction BEFORE complement. H and the full observation history
        # are unchanged; retained is only an estimator input.
        kappa = float(corrected_estimate(kappa_retained, c_hat))
        details.update(kappa_retained=kappa_retained, kappa_estimate=kappa,
                       attack_rate_estimate=1. - kappa)
        return RateEstimate(status="ok", elapsed_seconds=time.perf_counter()-started, **details)
    except (ValueError, RuntimeError, FloatingPointError, ZeroDivisionError) as error:
        status = "no_retained_samples" if "retained no mixture" in str(error) else "failed"
        return RateEstimate(status=status, error=f"{type(error).__name__}: {error}",
                            elapsed_seconds=time.perf_counter()-started, **details)
