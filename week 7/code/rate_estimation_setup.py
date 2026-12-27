"""Week 7: four cases crossing changing rates with correlated observation noise.

The Week 5 estimators are frozen copies. Only simulation, targets and the
external uncertainty policy change. Truth is never an estimator input.
"""
from __future__ import annotations
import numpy as np
from week5_estimators import (SCENARIOS, HistogramAcceptance, CalibratedCDF,
    empirical_cdf, dkw_radius, invert_cdf_constraints, estimate_methods, sha)

REGIMES = ('fixed_iid', 'varying_independent', 'fixed_ar1', 'varying_ar1')
METHODS = ('original_mpe', 'sumpe_estimated', 'histogram_mle', 'cdf_calibrated')
PROFILE = (.8, .2, .5)


def rng(seed, phase, scenario, history, role):
    return np.random.default_rng(np.random.SeedSequence([seed, phase, scenario, history, role]))


def probability_schedule(n):
    if n < 3:
        raise ValueError('At least three observations are needed for three phases')
    return np.concatenate([np.full(len(part), p)
        for part, p in zip(np.array_split(np.arange(n), 3), PROFILE)])


def stationary_ar1(innovations, rho):
    e = np.asarray(innovations, dtype=float)
    if e.ndim != 1 or not len(e) or not np.isfinite(e).all() or not 0 <= rho < 1:
        raise ValueError('Finite innovations and 0 <= rho < 1 are required')
    z = np.empty_like(e)
    z[0] = e[0]  # N(0,1) initialization, NOT zero: stationary from the start.
    scale = np.sqrt(1-rho*rho)
    for k in range(1, len(e)):
        z[k] = rho*z[k-1] + scale*e[k]
    return z


def independent_observations(regime, rho):
    if regime not in REGIMES:
        raise ValueError('Unknown regime')
    return regime not in ('fixed_ar1', 'varying_ar1') or rho == 0


def generate_block(seed, phase, scenario_index, history, n=2000, m=4000, rho=.8):
    """One independent block, four paired regimes; no shared streams across blocks.

    Dependence is in the Gaussian observation noise, NOT the attack labels.
    All cases preserve the same marginal H/G laws and clipping as Week 5.
    """
    if n < 50 or m < 30 or not 0 <= rho < 1:
        raise ValueError('Require n>=50, m>=30, and 0<=rho<1')
    s = SCENARIOS[scenario_index]
    def normal(role, count, mean):
        return np.clip(rng(seed, phase, scenario_index, history, role).normal(mean, s.sigma, count), 0, 1)
    arrays = {'reference': normal(11, m, s.mu_h), 'cal_h': normal(12, m, s.mu_h),
              'cal_g': normal(13, m, s.mu_g)}
    uniforms = rng(seed, phase, scenario_index, history, 14).random(n)
    innovations = rng(seed, phase, scenario_index, history, 15).normal(size=n)
    varying = probability_schedule(n)
    matched_p = float(varying.mean())
    dependent = stationary_ar1(innovations, rho)
    for regime in REGIMES:
        p = varying if regime in ('varying_independent', 'varying_ar1') else np.full(n, matched_p)
        labels = uniforms < p
        noise = dependent if regime in ('fixed_ar1', 'varying_ar1') else innovations
        observation = np.clip(np.where(labels, s.mu_g, s.mu_h) + s.sigma*noise, 0, 1)
        for key, values in {'p_t': p, 'labels': labels, 'noise': noise,
                'mixture': observation, 'target_pbar': np.cumsum(p)/np.arange(1, n+1),
                'realized_rate': np.cumsum(labels)/np.arange(1, n+1)}.items():
            arrays[f'{regime}__{key}'] = values
    return arrays


def checkpoints(n, stride=100):
    if n < 50 or stride < 1:
        raise ValueError('Invalid checkpoint configuration')
    p = probability_schedule(n)
    starts = np.flatnonzero(np.diff(p)) + 2  # one-based first observation in a new phase
    return sorted({50, n, *range(100, n+1, stride),
                   *(int(t) for start in starts for t in [start-1, start] if 50 <= t <= n)})


def external_sets(model, mixture, independent):
    """A common valid finite-grid bound for independent, possibly non-i.i.d. data.

    K thresholds, total delta=.05: evaluation Hoeffding + union bound delta/3;
    calibration H/G DKW delta/3 each. At a fixed prefix, E[Fhat] is the
    mixture CDF at pbar. No dependence guarantee is claimed or manufactured.
    The Week 5 iid-DKW set is saved separately for diagnostic comparisons.
    """
    f = empirical_cdf(mixture, model.grid)
    delta = model.alpha
    eh, eg = dkw_radius(model.mh, delta/3), dkw_radius(model.mg, delta/3)
    low, high, status = invert_cdf_constraints(f, model.h, model.g,
        dkw_radius(len(mixture), delta/3), eh, eg)
    result = {'diagnostic_iid_low': low, 'diagnostic_iid_high': high,
              'diagnostic_iid_status': status}
    if independent:
        ef = float(np.sqrt(np.log(6*len(model.grid)/delta)/(2*len(mixture))))
        lo, hi, state = invert_cdf_constraints(f, model.h, model.g, ef, eh, eg)
        result.update(rate_ci_low=lo, rate_ci_high=hi, rate_ci_status=state,
            rate_ci_method='external_grid_Hoeffding_DKW', rate_ci_guarantee=True)
    else:
        result.update(rate_ci_low=None, rate_ci_high=None,
            rate_ci_status='not_available_dependent_observations',
            rate_ci_method='none', rate_ci_guarantee=False)
    return result


def estimate_prefix(mixture, reference, histogram, cdf, seed, independent):
    # The inherited function receives raw observations and calibration ONLY.
    rows = estimate_methods(mixture, reference, histogram, cdf, seed, oracle=None)
    intervals = external_sets(cdf, mixture, independent)
    for row in rows:
        row.update(intervals)
        row['own_method_ci_available'] = False
    return rows


def autocorrelation(values, lag):
    a = np.asarray(values, dtype=float)
    if not 0 <= lag < len(a):
        raise ValueError('Invalid lag')
    a = a-a.mean()
    denominator = float(a@a)
    if denominator == 0:
        return None
    return 1. if lag == 0 else float(a[:-lag]@a[lag:]/denominator)
