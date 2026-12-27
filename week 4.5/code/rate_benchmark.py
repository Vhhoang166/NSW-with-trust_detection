"""Independent raw-history rate comparison with explicit primary/fallback metrics."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from calibrate_thresholds import write_rows
from rate_detector import RATE_METHODS, RateInference
from trust_calibration import independent_rng, clipped_normal_samples
from NSW_FrankWolfe import CentralTrustDetector
from statistics_utils import mean_ci


def run_rate_benchmark(calibration, thresholds, output, *, trials=5,
                       checkpoints=(200,400,800), seed=880045,
                       no_attack_mean=.63, attack_mean=.52, std=.14,
                       acceptable_true_rate=.2, rates=(0.,.1,.2,.25,.5,.75,.95,1.)):
    if trials < 1 or not checkpoints or min(checkpoints) < 30:
        raise ValueError("Need positive trials and checkpoints >=30")
    checkpoints=tuple(sorted(set(checkpoints)))
    output=Path(output);model=calibration.learned_acceptance();rows=[]
    for trial in range(trials):
        for agent,p in enumerate(rates):
            rng=independent_rng(seed,61,trial*len(rates)+agent)
            size=max(checkpoints);attacking=rng.random(size)<p
            h=clipped_normal_samples(rng,size,no_attack_mean,std)
            g=clipped_normal_samples(rng,size,attack_mean,std)
            mixture=np.where(attacking,g,h)
            for method in RATE_METHODS:
                engine=RateInference(calibration.reference,method,thresholds[method],learned=model,
                    oracle_parameters={"rates":[p],"no_attack_mean":no_attack_mean,
                                       "attack_mean":attack_mean,"std":std}
                                       if method=='sumpe_oracle' else None,
                    warmup=min(checkpoints),seed=seed+trial,
                    fallback_threshold=thresholds.get('em_only_fallback') if method=='sumpe_estimated' else None)
                # Benchmark sizes may be irregular; all methods share exactly
                # these prefixes. Use the actual central held-decision policy.
                engine.is_checkpoint=lambda k:k in checkpoints
                detector=CentralTrustDetector(1,.25,.1,engine)
                for x in mixture:detector.update_round([x])
                for record in engine.records:
                    k=record['round'];primary=record['attack_rate_estimate'];effective=record['decision_rate_used']
                    rows.append({'trial':trial+1,'seed':seed+trial,'benchmark_agent_id':agent,
                        'true_attack_rate':p,'realized_attack_fraction':float(attacking[:k].mean()),
                        'threshold':thresholds[method],'absolute_rate_error':abs(primary-p) if primary is not None else None,
                        'decision_absolute_rate_error':abs(effective-p) if effective is not None else None,
                        'em_prior_absolute_error':abs(record['acceptance_prior_estimate']-p)
                            if record['acceptance_prior_estimate'] is not None else None, **record})
    write_rows(output/'rate_estimates.csv',rows)
    summary=[];case_summary=[]
    for k in checkpoints:
        for method in RATE_METHODS:
            group=[r for r in rows if r['round']==k and r['method']==method]
            good=[r for r in group if r['status']=='ok'];usable=[r for r in group if r['decision_rate_used'] is not None]
            negatives=[r for r in group if r['true_attack_rate']<=acceptable_true_rate]
            positives=[r for r in group if r['true_attack_rate']>acceptable_true_rate]
            legitimate=[r for r in group if r['true_attack_rate']==0]
            em_errors=[r['em_prior_absolute_error'] for r in group if r['em_prior_absolute_error'] is not None]
            summary.append({'round':k,'method':method,'successful':len(good),'failed':len(group)-len(good),
                'coverage':len(good)/len(group),'decision_coverage':len(usable)/len(group),
                'fallback_count':sum(r['decision_status']=='fallback_em' for r in group),
                'rate_mae':float(np.mean([r['absolute_rate_error'] for r in good])) if good else None,
                'decision_mae':float(np.mean([r['decision_absolute_rate_error'] for r in usable])) if usable else None,
                'em_prior_mae':float(np.mean(em_errors)) if em_errors else None,
                'detection_rate_above_acceptable':float(np.mean([r['flagged'] for r in positives])) if positives else None,
                'fpr_at_or_below_acceptable':float(np.mean([r['flagged'] for r in negatives])) if negatives else None,
                'fpr_no_attack':float(np.mean([r['flagged'] for r in legitimate])) if legitimate else None,
                'mean_seconds_per_estimate':float(np.mean([r['elapsed_seconds'] for r in group]))})
            for p in rates:
                cells=[r for r in group if r['true_attack_rate']==p]
                errors=[r['decision_absolute_rate_error'] for r in cells if r['decision_absolute_rate_error'] is not None]
                mean,width=mean_ci(errors) if errors else (None,None)
                case_summary.append({'round':k,'method':method,'true_attack_rate':p,'trials':len(cells),
                    'primary_coverage':sum(r['status']=='ok' for r in cells)/len(cells),
                    'decision_coverage':len(errors)/len(cells),
                    'flagged_count':sum(r['flagged'] for r in cells),
                    'flagged_fraction':sum(r['flagged'] for r in cells)/len(cells),
                    'fallback_count':sum(r['decision_status']=='fallback_em' for r in cells),
                    'decision_mae':mean,'decision_mae_ci95':width if width is not None and np.isfinite(width) else None})
    write_rows(output/'rate_summary.csv',summary);write_rows(output/'case_summary.csv',case_summary)
    (output/'metadata.json').write_text(json.dumps({'week':'4.5','phase':'rate_before_nsw','status':'complete',
        'seed':seed,'trials':trials,'rates':list(rates),'checkpoints':list(checkpoints),'rows':len(rows),
        'thresholds':thresholds,'oracle_is_benchmark_only':True,'reference_hashes':calibration.hashes(),
        'acceptable_true_rate':acceptable_true_rate,'positive_definition':'p > acceptable_true_rate',
        'metric_policy':'primary MAE conditional on primary success; effective-decision MAE includes explicitly labeled EM fallback and held decisions; failures stay in coverage/DR denominators',
        'learned_acceptance':'labeled H/G histogram + EM, heuristic; no certified upper bound'},indent=2)+'\n')
    return summary
