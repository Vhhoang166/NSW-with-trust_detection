"""Independent reference/calibration and two explicitly different acceptances."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from trust_mpe import raw_samples


class InsufficientSeparation(ValueError):
    """Labeled calibration has no statistically supported H/G separation."""
    status = "insufficient_separation"


def independent_rng(seed: int, stream: int, index: int = 0):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, index]))


def clipped_normal_samples(rng, size, mean, std):
    return np.clip(rng.normal(mean, std, size), 0., 1.)


def clipped_normal_density_or_mass(values, mean, std):
    """Mixed measure: Lebesgue density in (0,1), atoms at 0 and 1."""
    x = np.asarray(values, dtype=float)
    if std <= 0:
        raise ValueError("Oracle posterior requires positive trust_std")
    result = np.exp(-.5*((x-mean)/std)**2) / (std*np.sqrt(2*np.pi))
    result = np.where(x == 0., ndtr(-mean/std), result)
    result = np.where(x == 1., ndtr((mean-1)/std), result)
    return result


def oracle_acceptance(values, true_attack_rate, no_attack_mean, attack_mean, std):
    """Benchmark ONLY: requires true simulator rate and conditional laws."""
    x = raw_samples(values, "F", minimum=1)
    p = float(true_attack_rate)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid oracle attack rate")
    h = clipped_normal_density_or_mass(x, no_attack_mean, std)
    g = clipped_normal_density_or_mass(x, attack_mean, std)
    denominator = (1-p)*h + p*g
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("Undefined oracle posterior")
    return (1-p)*h / denominator


class HistogramAcceptance:
    """Estimated/heuristic, under labeled H/G calibration + label shift.

    Learn bin masses from independent class-conditional calibration samples.
    The target prior is estimated separately from each raw F using EM; a
    balanced source classifier posterior is NEVER reused as a target posterior.
    No true target prior, attack flags, identities or simulator means enter here.
    The learned posterior is not a certified upper bound.
    """
    def __init__(self, no_attack_samples, attack_samples, bins=32, smoothing=.5,
                 separation_alpha=.01):
        h = raw_samples(no_attack_samples, "labeled calibration H")
        g = raw_samples(attack_samples, "labeled calibration G")
        if bins < 2 or smoothing <= 0 or not 0 < separation_alpha < 1:
            raise ValueError("Invalid histogram calibration parameters")
        self.edges = np.linspace(0, 1, bins+1)
        # Endpoint atoms get dedicated bins so clipped observations are modeled
        # as masses, rather than being mistaken for interior densities.
        self.h = self._mass(h, smoothing)
        self.g = self._mass(g, smoothing)
        # DKW bounds apply to arbitrary CDFs, including clipping atoms. A raw
        # histogram L1 threshold confuses finite-sample noise with separation.
        # Check the binned laws actually used by EM. Distinct raw distributions
        # falling in the same bin cannot identify a prior in this model either.
        hi, gi = self.indices(h), self.indices(g)
        support = np.unique(np.concatenate([hi, gi]))
        hc = np.searchsorted(np.sort(hi), support, side="right") / len(h)
        gc = np.searchsorted(np.sort(gi), support, side="right") / len(g)
        distance = float(np.max(np.abs(hc-gc)))
        uncertainty = float(np.sqrt(np.log(4/separation_alpha)/(2*len(h)))
                            + np.sqrt(np.log(4/separation_alpha)/(2*len(g))))
        self.separation = {"method": "two one-sample DKW bounds plus union bound",
                           "representation": "histogram bin index; includes dedicated endpoint atoms",
                           "alpha": separation_alpha, "empirical_cdf_distance": distance,
                           "sampling_uncertainty": uncertainty,
                           "population_cdf_distance_lower_bound": max(0., distance-uncertainty),
                           "histogram_l1_diagnostic_only": float(np.abs(self.h-self.g).sum())}
        self.identifiable = distance > uncertainty
        self.status = "ok" if self.identifiable else "insufficient_separation"

    def indices(self, values):
        x = np.asarray(values)
        interior = np.clip(np.searchsorted(self.edges, x, side="right")-1,
                           0, len(self.edges)-2) + 1
        return np.where(x == 0, 0, np.where(x == 1, len(self.edges), interior))

    def _mass(self, samples, smoothing):
        count = np.bincount(self.indices(samples), minlength=len(self.edges)+1)
        return (count+smoothing)/(len(samples)+smoothing*len(count))

    def posterior(self, mixture):
        if not self.identifiable:
            raise InsufficientSeparation("No supported H/G separation; target rate is not identifiable from this calibration")
        x = raw_samples(mixture, "F")
        index = self.indices(x)
        counts = np.bincount(index, minlength=len(self.h)).astype(float)
        # Boundary ML solutions (rather than an arbitrary nonzero prior floor).
        if np.sum(counts*(self.g-self.h)/self.h) <= 0:
            p = 0.
        elif np.sum(counts*(self.g-self.h)/self.g) >= 0:
            p = 1.
        else:
            p = .5
            for _ in range(5000):
                responsibility = p*self.g / ((1-p)*self.h+p*self.g)
                new_p = float(np.dot(counts, responsibility)/len(x))
                if abs(new_p-p) < 1e-9:
                    p = new_p
                    break
                p = new_p
            else:
                # Near-boundary mixtures can make EM arbitrarily slow.
                # Refine the SAME concave bin-likelihood optimum, not a true
                # prior or heuristic zero. Boundary scores above guarantee a
                # root here; if optimization fails, propagate the failure.
                def score(prior):
                    return float(np.sum(counts*(self.g-self.h) /
                                        ((1-prior)*self.h+prior*self.g)))
                p = float(brentq(score, 0., 1., xtol=1e-12))
        h, g = self.h[index], self.g[index]
        acceptance = (1-p)*h / ((1-p)*h+p*g)
        return acceptance, p


@dataclass(frozen=True)
class CalibrationData:
    reference: np.ndarray
    labeled_no_attack: np.ndarray
    labeled_attack: np.ndarray
    seed: int

    def learned_acceptance(self):
        return HistogramAcceptance(self.labeled_no_attack, self.labeled_attack)

    def hashes(self):
        return {name: hashlib.sha256(getattr(self, name).tobytes()).hexdigest()
                for name in ("reference", "labeled_no_attack", "labeled_attack")}


def generate_calibration(seed=2026045, size=4000, no_attack_mean=.63,
                         attack_mean=.52, std=.14):
    """Simulator setup only; streams 41/42/43 never reuse evaluation stream 2."""
    if size < 30 or std <= 0:
        raise ValueError("Calibration needs >=30 samples and a positive std")
    return CalibrationData(
        reference=clipped_normal_samples(independent_rng(seed, 41), size, no_attack_mean, std),
        labeled_no_attack=clipped_normal_samples(independent_rng(seed, 42), size, no_attack_mean, std),
        labeled_attack=clipped_normal_samples(independent_rng(seed, 43), size, attack_mean, std),
        seed=seed,
    )
