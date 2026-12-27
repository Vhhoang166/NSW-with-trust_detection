"""Week 9 core: trust-score simulation, local estimators and sharing rules.

Standalone: nothing is imported from other weeks. The observation model,
histogram binning, smoothing, calibration size and separation check are the
same as Week 8, so the Week 8 local estimates are reproduced exactly when the
same seed and setup are used.

Array convention: trial, target (observed agent m), observer (agent i), ...
"""

import math

import numpy as np


MEAN_NO_ATTACK, MEAN_ATTACK, TRUST_SD = 0.63, 0.52, 0.14
OBSERVERS = 5
EDGES = np.linspace(0, 1, 33)
BIN_COUNT = len(EDGES) + 1
CALIBRATION_SIZE, SMOOTHING = 4000, 0.5
CDF_GRID = np.linspace(0, 1, 65)
OEM_START = 0.5


# ---------------------------------------------------------------- network

def ring_weights(size):
    """Two-way ring; each observer gives 1/3 to itself and each neighbor."""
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


def combine(values, weights):
    """One sharing step x_i <- sum_j w_ij x_j over the last axis.

    Observers without a value yet (NaN) are skipped and the remaining weights
    are renormalized. With no missing values this is exactly values @ W.T.
    """
    present = ~np.isnan(values)
    numerator = np.where(present, values, 0.0) @ weights.T
    denominator = present.astype(float) @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1), np.nan)


# ---------------------------------------------------------------- schedules

def phase_schedule(values, rounds):
    """Consecutive, almost equal phases (667/667/666 for three phases of 2,000)."""
    chunks = np.array_split(np.arange(rounds), len(values))
    return np.concatenate([np.full(len(chunk), value, dtype=float) for chunk, value in zip(chunks, values)])


def cumulative_average(schedule):
    """pbar_t = (1/t) sum_{s<=t} p_s along the last axis (t is 1-indexed)."""
    schedule = np.asarray(schedule, dtype=float)
    return np.cumsum(schedule, axis=-1) / np.arange(1, schedule.shape[-1] + 1)


# ---------------------------------------------------------------- histogram model

def bin_indices(scores):
    scores = np.asarray(scores)
    interior = np.clip(np.searchsorted(EDGES, scores, side="right") - 1, 0, len(EDGES) - 2) + 1
    return np.where(scores == 0, 0, np.where(scores == 1, len(EDGES), interior))


def histogram_mass(samples):
    counts = np.bincount(bin_indices(samples), minlength=BIN_COUNT)
    return (counts + SMOOTHING) / (len(samples) + SMOOTHING * BIN_COUNT)


def check_separation(calibration_h, calibration_g):
    """Week 8 check: the empirical CDF gap must exceed two DKW radii (alpha=0.01)."""
    cdfs = [np.cumsum(np.bincount(bin_indices(s), minlength=BIN_COUNT)) / len(s)
            for s in (calibration_h, calibration_g)]
    separation = np.max(np.abs(cdfs[0] - cdfs[1]))
    uncertainty = sum(np.sqrt(np.log(4 / 0.01) / (2 * len(s))) for s in (calibration_h, calibration_g))
    if separation <= uncertainty:
        raise ValueError("Calibration does not support separation of H and G.")


def calibration_masses(calibration_h, calibration_g):
    check_separation(calibration_h, calibration_g)
    return np.stack([histogram_mass(calibration_h), histogram_mass(calibration_g)])


def exact_mass(mean, sd=TRUST_SD):
    """Bin probabilities of clip(N(mean, sd^2), 0, 1): atoms at 0 and 1 plus 32 interior bins."""
    phi = np.array([0.5 * (1 + math.erf((edge - mean) / (sd * math.sqrt(2)))) for edge in EDGES])
    return np.concatenate([[phi[0]], np.diff(phi), [1 - phi[-1]]])


def histogram_mle(counts, no_attack_mass, attack_mass):
    """Maximize sum_b c_b log((1-r) h_b + r g_b) over r in [0,1] (Week 8 bisection).

    Counts may be fractional (shared, averaged or discounted counts); the
    maximizer only depends on their proportions.
    """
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


def _at_bin(mass, bins):
    return np.take_along_axis(mass, bins[..., None], axis=-1)[..., 0]


def attack_posterior(bins, rate, no_attack_mass, attack_mass):
    """E-step: P(attack | score in bin b) = r g_b / ((1-r) h_b + r g_b)."""
    h, g = _at_bin(no_attack_mass, bins), _at_bin(attack_mass, bins)
    return rate * g / ((1 - rate) * h + rate * g)


def one_score_gradient(bins, rate, no_attack_mass, attack_mass):
    """Derivative of log((1-r) h_b + r g_b) for the newest score: (g_b - h_b) / m_b(r)."""
    h, g = _at_bin(no_attack_mass, bins), _at_bin(attack_mass, bins)
    return (g - h) / ((1 - rate) * h + rate * g)


def fisher_information(rate, no_attack_mass, attack_mass):
    """Information per score about r: I(r) = sum_b (g_b - h_b)^2 / ((1-r) h_b + r g_b)."""
    difference = attack_mass - no_attack_mass
    return np.sum(difference ** 2 / (no_attack_mass + rate[..., None] * difference), axis=-1)


# ---------------------------------------------------------------- calibrated CDF (equations section)

def empirical_cdf(samples, grid=CDF_GRID):
    samples = np.sort(np.asarray(samples, dtype=float))
    return np.searchsorted(samples, grid, side="right") / len(samples)


def cdf_direction(calibration_h, calibration_g, grid=CDF_GRID):
    h_cdf, g_cdf = empirical_cdf(calibration_h, grid), empirical_cdf(calibration_g, grid)
    return h_cdf, g_cdf - h_cdf


def cdf_estimate_unclipped(scores, calibration_h, calibration_g, grid=CDF_GRID):
    """Least squares fit of Fhat = Hhat + r (Ghat - Hhat): <d, Fhat - Hhat> / <d, d>."""
    h_cdf, d = cdf_direction(calibration_h, calibration_g, grid)
    return float(np.dot(d, empirical_cdf(scores, grid) - h_cdf) / np.dot(d, d))


def cdf_feature(score, calibration_h, calibration_g, grid=CDF_GRID):
    """phi(alpha) = <d, 1{alpha <= x} - Hhat> / <d, d>; the unclipped CDF estimate is its running mean."""
    h_cdf, d = cdf_direction(calibration_h, calibration_g, grid)
    return float(np.dot(d, (score <= grid).astype(float) - h_cdf) / np.dot(d, d))


# ---------------------------------------------------------------- simulation

def generate(schedule, observe, trials, seed, calibration_mode="shared", actions_mode="shared"):
    """Draw calibration samples, attack actions and trust scores.

    schedule: (targets, rounds) generating attack probabilities p_m(t).
    observe:  (targets, observers) bool, True if observer i scores target m.
    calibration_mode: 'shared' (Week 8: one labeled sample used by all observers),
        'per_observer' (independent labeled sample for each observer) or
        'exact' (true clipped-Gaussian bin probabilities; diagnostic only).
    actions_mode: 'shared' (Week 8: one attack decision per target and round,
        seen by every observer) or 'independent' (diagnostic only).
    """
    schedule = np.asarray(schedule, dtype=float)
    observe = np.asarray(observe, dtype=bool)
    targets, rounds = schedule.shape
    observers = observe.shape[1]
    if trials < 1 or rounds < 1 or seed < 0:
        raise ValueError("Use positive trials/rounds and a nonnegative seed.")
    if calibration_mode not in ("shared", "per_observer", "exact") or actions_mode not in ("shared", "independent"):
        raise ValueError("Unknown calibration or actions mode.")
    scores = np.empty((trials, targets, observers, rounds))
    actions = np.empty((trials, targets, observers, rounds), dtype=bool)
    masses = np.empty((trials, observers, 2, BIN_COUNT))
    pooled = np.empty((trials, 2, BIN_COUNT))
    exact = np.stack([exact_mass(MEAN_NO_ATTACK), exact_mass(MEAN_ATTACK)])
    for trial in range(trials):
        # The first three streams are exactly Week 8's (SeedSequence children 0, 1, 2).
        cal_rng, action_rng, noise_rng, observer_cal_rng, observer_action_rng = map(
            np.random.default_rng, np.random.SeedSequence([seed, trial]).spawn(5))
        shared_cal = [np.clip(cal_rng.normal(mean, TRUST_SD, CALIBRATION_SIZE), 0, 1)
                      for mean in (MEAN_NO_ATTACK, MEAN_ATTACK)]
        shared_actions = action_rng.random((targets, rounds)) < schedule
        noise = noise_rng.normal(size=(targets, observers, rounds))
        if calibration_mode == "shared":
            masses[trial] = calibration_masses(*shared_cal)
            pooled[trial] = masses[trial, 0]
        elif calibration_mode == "per_observer":
            samples = np.clip(observer_cal_rng.normal(
                np.array([MEAN_NO_ATTACK, MEAN_ATTACK])[None, :, None], TRUST_SD,
                (observers, 2, CALIBRATION_SIZE)), 0, 1)
            masses[trial] = [calibration_masses(*samples[i]) for i in range(observers)]
            pooled[trial] = calibration_masses(samples[:, 0].ravel(), samples[:, 1].ravel())
        else:
            masses[trial] = exact
            pooled[trial] = exact
        if actions_mode == "shared":
            actions[trial] = shared_actions[:, None, :]
        else:
            actions[trial] = observer_action_rng.random((targets, observers, rounds)) < schedule[:, None, :]
        scores[trial] = np.clip(np.where(actions[trial], MEAN_ATTACK, MEAN_NO_ATTACK) + TRUST_SD * noise, 0, 1)
    return dict(scores=scores, actions=actions, masses=masses, pooled_masses=pooled,
                schedule=schedule, observe=observe)


# ---------------------------------------------------------------- methods

def step_size(round_number, floor):
    """eta_t = 1/t (decreasing) or max(1/t, floor) (constant after a short start)."""
    return max(1.0 / round_number, floor)


METHODS = {
    # name: (family, parameter)
    "local": ("local", None),                 # own-history histogram MLE (Week 8 local)
    "week8_share": ("week8", None),           # one sharing step of local estimates, no memory (Week 8 Part A)
    "smooth_1_over_t": ("smooth", 0.0),       # professor: smooth own estimate, then share; eta_t = 1/t
    "smooth_const_0.05": ("smooth", 0.05),
    "smooth_const_0.01": ("smooth", 0.01),
    "online_em_1_over_t": ("online_em", 0.0),  # smooth the one-score posterior instead of the estimate
    "online_em_const_0.01": ("online_em", 0.01),
    "online_newton_1_over_t": ("online_newton", 0.0),  # one-score gradient scaled by 1/I(r)
    "online_newton_const_0.01": ("online_newton", 0.01),
    "count_share": ("count", 1.0),            # share bin counts, then fit (no forgetting)
    "count_share_forget_0.99": ("count", 0.99),
    "central": ("central", 1.0),              # benchmark: one fit on all observers' scores
    "central_forget_0.99": ("central", 0.99),
}


def run_methods(data, weights, methods=tuple(METHODS), trajectory_trial=0):
    """Run every method round by round and return errors, spreads and final estimates.

    Every method sees only trust scores and labeled calibration. The schedule
    is used afterwards, for evaluation only.
    """
    scores, observe = data["scores"], data["observe"]
    trials, targets, observers, rounds = scores.shape
    schedule = data["schedule"]
    references = {"pbar": cumulative_average(schedule), "pcur": schedule}
    observed = np.broadcast_to(observe[None], (trials, targets, observers))
    h = np.broadcast_to(data["masses"][:, None, :, 0, :], (trials, targets, observers, BIN_COUNT))
    g = np.broadcast_to(data["masses"][:, None, :, 1, :], (trials, targets, observers, BIN_COUNT))
    pooled_h = data["pooled_masses"][:, None, 0, :]
    pooled_g = data["pooled_masses"][:, None, 1, :]

    local_counts = np.zeros((trials, targets, observers, BIN_COUNT))
    shared_counts = {name: np.zeros_like(local_counts) for name in methods if METHODS[name][0] == "count"}
    central_counts = {name: np.zeros((trials, targets, BIN_COUNT)) for name in methods if METHODS[name][0] == "central"}
    state = {name: np.full((trials, targets, observers), np.nan) for name in methods
             if METHODS[name][0] in ("smooth", "online_em", "online_newton")}

    shape = (len(methods), targets, rounds)
    out = {key: np.full(shape, np.nan) for key in ("mae_pbar", "mae_pcur", "mae_pbar_observers",
                                                    "mae_pbar_non_observers", "spread", "mean_estimate")}
    trajectory = np.full((len(methods), targets, observers, rounds), np.nan, dtype=np.float32)
    final = np.full((len(methods), trials, targets, observers), np.nan)

    trial_idx, target_idx, observer_idx = np.ogrid[:trials, :targets, :observers]
    non_observed = ~observed
    for step in range(rounds):
        t = step + 1
        bins = bin_indices(scores[..., step])
        innovation = np.zeros_like(local_counts)
        innovation[trial_idx, target_idx, observer_idx, bins] = 1.0
        innovation *= observed[..., None]
        local_counts += innovation
        local = np.where(observed, histogram_mle(local_counts, h, g), np.nan)

        for index, name in enumerate(methods):
            family, parameter = METHODS[name]
            if family == "local":
                estimate = local
            elif family == "week8":
                estimate = combine(local, weights)
            elif family == "smooth":
                eta = step_size(t, parameter)
                previous = state[name]
                own = np.where(np.isnan(previous), local, (1 - eta) * previous + eta * local)
                state[name] = estimate = combine(np.where(observed, own, previous), weights)
            elif family == "online_em":
                eta = step_size(t, parameter)
                previous = state[name]
                prior = np.where(np.isnan(previous), OEM_START, previous)
                own = (1 - eta) * prior + eta * attack_posterior(bins, prior, h, g)
                state[name] = estimate = combine(np.where(observed, own, previous), weights)
            elif family == "online_newton":
                eta = step_size(t, parameter)
                previous = state[name]
                prior = np.where(np.isnan(previous), OEM_START, previous)
                own = np.clip(prior + eta * one_score_gradient(bins, prior, h, g)
                              / fisher_information(prior, h, g), 0, 1)
                state[name] = estimate = combine(np.where(observed, own, previous), weights)
            elif family == "count":
                counts = shared_counts[name]
                counts[:] = np.einsum("ij,tmjb->tmib", weights, parameter * counts + innovation)
                estimate = np.where(counts.sum(-1) > 0, histogram_mle(counts, h, g), np.nan)
            else:
                counts = central_counts[name]
                counts[:] = parameter * counts + innovation.sum(axis=2)
                pooled_fit = np.where(counts.sum(-1) > 0, histogram_mle(counts, pooled_h, pooled_g), np.nan)
                estimate = np.broadcast_to(pooled_fit[..., None], (trials, targets, observers))

            with np.errstate(all="ignore"), _quiet():
                for key, reference in references.items():
                    error = np.abs(estimate - reference[None, :, step, None])
                    out[f"mae_{key}"][index, :, step] = np.nanmean(np.nanmean(error, axis=2), axis=0)
                    if key == "pbar":
                        out["mae_pbar_observers"][index, :, step] = np.nanmean(
                            np.nanmean(np.where(observed, error, np.nan), axis=2), axis=0)
                        out["mae_pbar_non_observers"][index, :, step] = np.nanmean(
                            np.nanmean(np.where(non_observed, error, np.nan), axis=2), axis=0)
                out["spread"][index, :, step] = np.nanmean(np.nanmax(estimate, axis=2) - np.nanmin(estimate, axis=2), axis=0)
                out["mean_estimate"][index, :, step] = np.nanmean(np.nanmean(estimate, axis=2), axis=0)
            trajectory[index, ..., step] = estimate[trajectory_trial]
            if step == rounds - 1:
                final[index] = estimate
    return dict(methods=np.array(methods), final=final, trajectory=trajectory, **out,
                pbar=references["pbar"], pcur=references["pcur"],
                realized_fraction=data["actions"][:, :, 0, :].mean(axis=-1))


class _quiet:
    """Silence 'Mean of empty slice' warnings for observers without estimates."""

    def __enter__(self):
        import warnings
        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        return self._catch.__exit__(*exc)
