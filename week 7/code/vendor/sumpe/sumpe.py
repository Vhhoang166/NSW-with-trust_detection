"""Algorithm 1/4 and Eq. (9)--(11) of Zhu et al. (ICML 2023).

The population guarantees require a valid posterior upper bound. Estimated
posteriors and interpolated spectra do not automatically satisfy that assumption.
"""
import numpy as np
from scipy.signal import find_peaks


def rejection_sample(mixture, acceptance, rng=None):
    """Algorithm 4: independently accept x_i iff U_i <= alpha(x_i).

    Returns the retained mixture, its mask and c_hat = n_retained/n_original.
    No redraw is performed when all samples are rejected (that would condition
    the experiment on a different random event).
    """
    mixture = np.asarray(mixture)
    if not len(mixture):
        raise ValueError("The original mixture must be nonempty")
    alpha = np.asarray(acceptance, dtype=float)
    if alpha.shape != (len(mixture),) or not np.isfinite(alpha).all():
        raise ValueError("Need one finite acceptance probability per mixture sample")
    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Acceptance probabilities must lie in [0, 1]")
    uniform = (np.random if rng is None else rng).uniform(0, 1, len(mixture))
    mask = (uniform <= alpha) & (alpha > 0)
    if not mask.any():
        raise ValueError("Rejection sampling retained no mixture samples; increase sample size")
    return mixture[mask], mask, float(mask.mean())


def subsample_pu(data, target, posterior, region=None, lower=0., upper=1.):
    """Keep H intact; use alpha=posterior on A and alpha=1 outside A.

    target=0 labels H, target=1 labels F (the legacy repository convention).
    With lower>0, A also requires posterior>lower, as in Sec. 6.3/6.4.
    With lower=0, zeros on A are rejected, consistent with Algorithm 4.
    """
    data, target = np.asarray(data), np.asarray(target)
    if target.shape != (len(data),) or not np.isin(target, [0, 1]).all():
        raise ValueError("PU targets must be 0 (H) or 1 (F)")
    mixture_mask = target == 1
    posterior = np.asarray(posterior, dtype=float)
    if posterior.shape != target.shape:
        raise ValueError("Posterior and target must have the same length")
    region = np.ones(len(data), dtype=bool) if region is None else np.asarray(region, dtype=bool)
    if region.shape != target.shape:
        raise ValueError("Region mask must have the same length as target")
    p = posterior[mixture_mask]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Mixture posterior estimates must be in [0, 1]")
    eligible = region[mixture_mask] & (p <= upper)
    if lower > 0:
        eligible &= p > lower
    alpha = np.where(eligible, p, 1.)
    _, retained, c_hat = rejection_sample(data[mixture_mask], alpha)
    mask = np.ones(len(data), dtype=bool)
    mask[mixture_mask] = retained
    return mask, c_hat


def corrected_estimate(base_estimate, c_hat):
    """Algorithm 1, line 6. The factor is measured only on F, never H+F."""
    base_estimate = np.asarray(base_estimate, dtype=float)
    if not np.isfinite(base_estimate).all() or not 0 < c_hat <= 1:
        raise ValueError("Invalid estimate or retention fraction")
    return c_hat * base_estimate


def nuclear_acceptance(component_hist, mixture_hist, count_threshold=5):
    """Eq. (9)/(18), Appendix B.3: interpolate background across main H peak.

    Practical choice left unspecified by the paper: A is the contiguous region
    with H count >= threshold containing the highest-energy dominant peak.
    Sidebands are the
    nearest bins on either side with H count < threshold and F count > threshold.
    Alpha=1 everywhere outside this peak interval. Sparse/missing sidebands cause
    an explicit failure, never an oracle or silent whole-spectrum fallback.
    """
    h, f = np.asarray(component_hist, dtype=float), np.asarray(mixture_hist, dtype=float)
    if h.ndim != 1 or h.shape != f.shape or np.any(h < 0) or np.any(f < 0):
        raise ValueError("Need equally sized nonnegative channel histograms")
    if not np.isfinite(h).all() or not np.isfinite(f).all() or h.max() < count_threshold:
        raise ValueError("Insufficient component counts to locate the full-energy peak")
    # Cs spectra can have a strong low-energy X-ray peak as well as the
    # full-energy peak. The latter is the higher-energy dominant peak, not
    # necessarily the single largest noisy histogram bin (notably Su2022).
    smoothed = np.convolve(h, np.array([1., 2., 3., 2., 1.])/9, mode='same')
    peaks, _ = find_peaks(smoothed, height=.5*smoothed.max(), prominence=.1*smoothed.max())
    peak = int(peaks[-1]) if len(peaks) else int(h.argmax())
    if h[peak] < count_threshold:
        raise ValueError("Too few counts at the detected full-energy peak")
    support = h >= count_threshold
    left = right = peak
    while left > 0 and support[left-1]:
        left -= 1
    while right+1 < len(h) and support[right+1]:
        right += 1
    sideband = (~support) & (f > count_threshold)
    lo, hi = np.flatnonzero(sideband[:left]), np.flatnonzero(sideband[right+1:])+right+1
    if not len(lo) or not len(hi):
        raise ValueError("No reliable background sidebands bracketing the main peak")
    anchors = (int(lo[-1]), int(hi[0]))
    channels = np.arange(left, right+1)
    rho = np.interp(channels, anchors, f[list(anchors)])
    alpha = np.ones(len(h))
    observed = f[channels] > 0
    alpha[channels[observed]] = np.clip(1-rho[observed]/f[channels[observed]], 0, 1)
    return alpha, {"peak": peak, "A": [left, right], "sidebands": list(anchors),
                   "count_threshold": count_threshold,
                   "peak_selector": "highest-energy peak; smoothed height>=0.5 max, prominence>=0.1 max"}
