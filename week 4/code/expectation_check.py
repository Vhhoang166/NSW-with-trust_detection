"""Observation-only Monte Carlo check of the unchanged Week 4 core channel.

Calls the actual Byzantine attacker and _trust_observation, without allocation
or inference. These independent histories are model diagnostics, not additional
NSW performance trials. All means below are conditional means AFTER clipping.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from project_paths import default_output_dir
import numpy as np
from scipy.stats import norm, t
from NSW_FrankWolfe import ExperimentConfig, MaliciousAgent, NSWTrustworthySim, seeded_rng
from statistics_utils import CI_METADATA


def clipped_normal_moments(mean: float, std: float) -> tuple[float, float]:
    if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
        raise ValueError("Mean and standard deviation must be finite, std >= 0")
    if std == 0:
        return float(np.clip(mean, 0., 1.)), 0.
    a, b = -mean/std, (1.-mean)/std
    pa, pb = norm.pdf(a), norm.pdf(b)
    # sf avoids cancellation in the probability mass clipped to one.
    mass = norm.cdf(b)-norm.cdf(a)
    upper = norm.sf(b)
    first = mean*mass + std*(pa-pb) + upper
    ap = a*pa if math.isfinite(a) else 0.
    bp = b*pb if math.isfinite(b) else 0.
    second = (mean*mean+std*std)*mass + 2*mean*std*(pa-pb) + std*std*(ap-bp) + upper
    return float(first), float(max(0., second-first*first))


def mixture_moments(cfg: ExperimentConfig):
    el, vl = clipped_normal_moments(cfg.trust_malicious_no_attack, cfg.trust_std)
    em, vm = clipped_normal_moments(cfg.trust_malicious_attack, cfg.trust_std)
    p = cfg.base_attack_prob
    mean = (1.-p)*el+p*em
    variance = (1.-p)*vl+p*vm+p*(1.-p)*(el-em)**2
    return el, em, mean, variance


def observation_channel(cfg):
    # Deliberately avoid constructing an allocation simulation / offline solve.
    # Only state required by the unchanged core observation generator is set.
    channel = NSWTrustworthySim.__new__(NSWTrustworthySim)
    channel.cfg = cfg
    channel.legit_set = set(range(cfg.n_legitimate))
    channel.trust_rng = seeded_rng(cfg.seed, 2)
    return channel


def sample_beta_histories(cfg, trials: int, seed: int):
    if trials < 1:
        raise ValueError("trials must be positive")
    observations = np.empty((2, trials, cfg.n_rounds))
    attacks = 0
    for trial in range(trials):
        current = replace(cfg, seed=seed+13*trial)
        channel = observation_channel(current)
        attacker = MaliciousAgent(cfg.n_legitimate, current)
        for k in range(cfg.n_rounds):
            attacking, _ = attacker.decide(k, 0., 0., False)
            attacks += int(attacking)
            observations[0, trial, k] = channel._trust_observation(0, False)
            observations[1, trial, k] = channel._trust_observation(cfg.n_legitimate, attacking)
        if (trial+1) % 100 == 0:
            print(f"Expectation diagnostic: {trial+1}/{trials} independent histories", flush=True)
    return observations, attacks


def run_expectation_check(output_dir: Path, cfg=None, trials=1000, seed=1729, histogram_samples=30000):
    if cfg is None:
        cfg = ExperimentConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Import plotting only here, retaining a lightweight analytical API for tests.
    from NSW_FrankWolfe_experiment import plt
    el, em, mixture_mean, mixture_variance = mixture_moments(cfg)
    legitimate_mean, legitimate_variance = clipped_normal_moments(cfg.trust_legitimate, cfg.trust_std)
    observations, attack_count = sample_beta_histories(cfg, trials, seed)
    channel = observation_channel(replace(cfg, seed=seed+104729))
    no_attack = np.array([channel._trust_observation(cfg.n_legitimate, False) for _ in range(histogram_samples)])
    attack = np.array([channel._trust_observation(cfg.n_legitimate, True) for _ in range(histogram_samples)])
    mixture = observations[1].ravel()
    bins = np.linspace(0., 1., 51)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    counts = []
    for values, label, color, expected in (
        (no_attack, 'No attack H', '#1565c0', el),
        (attack, 'Attack G', '#c62828', em),
        (mixture, f'Mixture p={cfg.base_attack_prob:g}', '#2e7d32', mixture_mean),
    ):
        ax.hist(values, bins=bins, density=True, histtype='step', lw=1.7, color=color,
                label=f'{label}; clipped mean={expected:.6f}; N={len(values):,}')
        ax.axvline(expected, color=color, alpha=.4, linestyle=':')
        counts.append(np.histogram(values, bins=bins)[0])
    ax.set(xlabel='Raw trust observation (clipped to [0,1])', ylabel='Density', title='Week 4 observation channel: conditional and mixture distributions')
    ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(output_dir/'09_observation_histograms.png', dpi=170); plt.close(fig)
    with (output_dir/'observation_histogram.csv').open('w', newline='') as f:
        writer=csv.writer(f); writer.writerow(['bin_left','bin_right','no_attack_count','attack_count','mixture_count'])
        for i in range(len(bins)-1): writer.writerow([bins[i],bins[i+1],*[int(c[i]) for c in counts]])
    beta = np.concatenate((np.zeros((2, trials, 1)), observations.cumsum(axis=2)), axis=2)
    rounds = np.arange(cfg.n_rounds+1)
    beta_means = beta.mean(axis=1)
    beta_sd = beta.std(axis=1, ddof=1) if trials > 1 else np.full_like(beta_means,np.nan)
    ci = t.ppf(.975, trials-1)*beta_sd/math.sqrt(trials) if trials>1 else beta_sd
    slopes = (legitimate_mean, mixture_mean)
    variances = (legitimate_variance, mixture_variance)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    checks = {}
    for i, (ax, role, color) in enumerate(zip(axes, ('legitimate','malicious'), ('#1565c0','#c62828'))):
        theory = rounds*slopes[i]
        ax.plot(rounds, beta_means[i], color=color, label='Empirical mean beta')
        if trials>1: ax.fill_between(rounds,beta_means[i]-ci[i],beta_means[i]+ci[i],color=color,alpha=.15,label='Pointwise 95% Student-t CI')
        ax.plot(rounds, theory, '--', color='#222222', lw=1.2, label='Theoretical expected beta')
        ax.set(xlabel='Completed rounds',ylabel='Cumulative trust beta',title=role.title())
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        sem = math.sqrt(cfg.n_rounds*variances[i]/trials)
        residual = float(beta_means[i,-1]-theory[-1])
        checks[role] = {'empirical_final_beta':float(beta_means[i,-1]),'theoretical_final_beta':float(theory[-1]),'theoretical_standard_error_of_mean':sem,'residual':residual,'residual_in_standard_errors':residual/sem if sem>0 else None,'within_5_theoretical_standard_errors':abs(residual)<=5*sem+1e-10}
    policy = 'pointwise 95% Student-t CI' if trials>1 else 'observed histories only; no CI'
    fig.suptitle(f'Week 4 expectation check: {trials:,} independent observation histories; {policy}\nE[beta_M(T)] = T [(1-p) E_L + p E_M]; conditional means after clipping',fontsize=11)
    fig.tight_layout(); fig.savefig(output_dir/'10_expected_beta.png',dpi=170); plt.close(fig)
    with (output_dir/'expected_beta.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['round','histories','legitimate_beta_mean','legitimate_beta_ci95','legitimate_beta_theory','malicious_beta_mean','malicious_beta_ci95','malicious_beta_theory'])
        for k in rounds: writer.writerow([k,trials,beta_means[0,k],ci[0,k] if trials>1 else '',k*slopes[0],beta_means[1,k],ci[1,k] if trials>1 else '',k*slopes[1]])
    report = {'kind':'observation-only Monte Carlo; actual core generator and Byzantine attacker; no allocation or estimator changes', 'rounds':cfg.n_rounds,'independent_histories':trials,'seed':seed,'seed_stride':13,'true_attack_probability':cfg.base_attack_prob,'realized_attack_fraction':attack_count/(trials*cfg.n_rounds),'clipped_E_L':el,'clipped_E_M':em,'clipped_legitimate_mean':legitimate_mean,'mixture_mean':mixture_mean,'confidence_intervals':CI_METADATA,'checks':checks,'core_sha256':hashlib.sha256(Path(__file__).with_name('NSW_FrankWolfe.py').read_bytes()).hexdigest()}
    (output_dir/'expectation_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=default_output_dir('outputs_central_byzantine'))
    parser.add_argument('--rounds',type=int,default=2000)
    parser.add_argument('--trials',type=int,default=1000)
    args=parser.parse_args()
    if args.rounds<1 or args.trials<1:parser.error('rounds and trials must be positive')
    result=run_expectation_check(args.output_dir,ExperimentConfig(n_rounds=args.rounds),args.trials)
    print(json.dumps(result['checks'],indent=2))
