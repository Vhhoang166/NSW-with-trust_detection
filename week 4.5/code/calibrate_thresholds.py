"""Freeze thresholds using independent calibration histories at multiple sizes."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from rate_detector import RATE_METHODS, RateInference, LOW_RETENTION_STATUSES
from trust_calibration import independent_rng, clipped_normal_samples


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def decision_flags(rows, tau, fallback_tau=None):
    """Apply the same held-decision policy through each calibration history."""
    held = {}
    flags = []
    for row in rows:
        key = (row["case"], row["trial"])
        flag = held.get(key, False)
        if row["status"] == "ok":
            flag = row["attack_rate_estimate"] > tau
        elif row["method"] == "sumpe_estimated" and row["status"] in LOW_RETENTION_STATUSES \
                and fallback_tau is not None and row["acceptance_prior_estimate"] is not None:
            flag = row["acceptance_prior_estimate"] > fallback_tau
        held[key] = flag
        flags.append(bool(flag))
    return flags


def threshold_metrics(rows, tau, fallback_tau=None):
    flags = decision_flags(rows, tau, fallback_tau)
    positives, negatives, ever = [], [], {}
    for row, flag in zip(rows, flags):
        (positives if row["label_rate_above_acceptable"] else negatives).append(flag)
        if not row["label_rate_above_acceptable"]:
            key = (row["case"], row["trial"])
            ever[key] = ever.get(key, False) or flag
    return float(np.mean(positives)), float(np.mean(negatives)), float(np.mean(list(ever.values()))), sum(ever.values()), len(ever)


def calibrate_thresholds(calibration, output, *, trials=8, warmup=200,
                         checkpoint_sizes=None, no_attack_mean=.63, attack_mean=.52, std=.14,
                         acceptable_true_rate=.2, max_fpr=.05):
    """Streams 51(training) / 52(fallback training), disjoint from evaluation.

    Fallback EM has its own calibration histories and artifact entry. The
    learned pipeline threshold includes fallback decisions when scoring FPR.
    Empirical ever-flag FPR, not a population guarantee, is constrained.
    """
    if trials < 1 or not 0 <= acceptable_true_rate < 1 or not 0 <= max_fpr < 1:
        raise ValueError("Invalid calibration parameters")
    checkpoints = tuple(sorted(set(checkpoint_sizes or (warmup,))))
    if min(checkpoints) < warmup or warmup < 30:
        raise ValueError("Calibration checkpoints must be >= warmup >= 30")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    model = calibration.learned_acceptance()
    if not model.identifiable:
        raise ValueError("insufficient_separation: cannot calibrate learned rate thresholds")
    rows = []
    rates = (0., .1, .2, .3, .75, .95, 1.)
    for case, p in enumerate(rates):
        for trial in range(trials):
            index = case*trials+trial
            for stream in (51, 52):
                rng = independent_rng(calibration.seed, stream, index)
                attack = rng.random(max(checkpoints)) < p
                h = clipped_normal_samples(rng, max(checkpoints), no_attack_mean, std)
                g = clipped_normal_samples(rng, max(checkpoints), attack_mean, std)
                mixture = np.where(attack, g, h)
                methods = RATE_METHODS if stream == 51 else ("em_only",)
                for k in checkpoints:
                    for method in methods:
                        engine = RateInference(calibration.reference, method, .5, learned=model,
                            oracle_parameters={"rates": [p], "no_attack_mean": no_attack_mean,
                                               "attack_mean": attack_mean, "std": std}
                                               if method == "sumpe_oracle" else None,
                            warmup=warmup, seed=calibration.seed+index)
                        result = engine.estimate(mixture[:k], 0, k).to_dict()
                        if stream == 52:
                            result["method"] = "em_only_fallback"
                        rows.append({"case":case,"trial":trial+1,"round":k,"stream":stream,
                                     "true_attack_rate":p,"label_rate_above_acceptable":p>acceptable_true_rate,
                                     **result})
    thresholds, diagnostics = {}, {}
    # Freeze fallback first, then score the complete learned decision policy.
    for method in ("em_only_fallback", *RATE_METHODS):
        subset = [row for row in rows if row["method"] == method]
        for label in (True, False):
            if not any(row["status"] == "ok" for row in subset if row["label_rate_above_acceptable"] == label):
                raise ValueError(f"Insufficient successful threshold calibration for {method}")
        candidates=[]
        fallback_tau = thresholds.get("em_only_fallback") if method == "sumpe_estimated" else None
        for tau in np.linspace(.05,.95,91):
            tpr,fpr,ever_fpr,_,_=threshold_metrics(subset,tau,fallback_tau)
            if ever_fpr <= max_fpr:
                candidates.append((tpr,-ever_fpr,-fpr,-float(tau)))
        if not candidates:
            raise ValueError(f"No threshold meets empirical ever-flag FPR constraint for {method}")
        tpr,_,_,neg_tau=max(candidates);tau=-neg_tau;thresholds[method]=tau
        _,fpr,ever_fpr,false_histories,n_negative=threshold_metrics(subset,tau,fallback_tau)
        upper = 1. if false_histories == n_negative else float(beta.ppf(.975,false_histories+1,n_negative-false_histories))
        diagnostics[method]={"calibration_tpr":tpr,"calibration_fpr":fpr,"calibration_ever_fpr":ever_fpr,
            "negative_histories":n_negative,"false_positive_histories":int(false_histories),
            "ever_fpr_binomial_upper95_descriptive":upper,
            "successful_estimates":sum(row['status']=='ok' for row in subset),
            "failed_estimates":sum(row['status']!='ok' for row in subset),
            "coverage":sum(row['status']=='ok' for row in subset)/len(subset)}
    write_rows(output/'threshold_trials.csv',rows)
    payload={"status":"complete","thresholds":thresholds,"calibration_seed":calibration.seed,
        "warmup":warmup,"checkpoint_sizes":list(checkpoints),"trials_per_rate":trials,
        "calibration_rates":list(rates),"acceptable_true_rate":acceptable_true_rate,
        "max_calibration_fpr":max_fpr,"selection":"maximize checkpoint TPR subject to empirical ever-flag FPR constraint; tie-break ever FPR, checkpoint FPR, then tau",
        "evaluation_data_used":False,"diagnostics":diagnostics,
        "fallback_calibration_stream":52,"primary_calibration_stream":51,
        "population_or_horizon_fpr_guarantee":False,
        "binomial_interval_warning":"descriptive after threshold selection; not a post-selection confidence guarantee",
        "reference_hashes":calibration.hashes(),"separation":model.separation,
        "metric_policy":"low-retention learned failures use calibrated EM decisions; other failures hold last valid decision",
        "learned_acceptance_guarantee":"heuristic; no certified posterior upper bound"}
    (output/'thresholds.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload
