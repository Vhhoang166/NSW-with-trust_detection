"""Run all four Week 7 cases; no allocation, detection or Markov-label inference."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import t, beta
from rate_estimation_setup import (SCENARIOS, REGIMES, METHODS, rng, generate_block,
    checkpoints, independent_observations, external_sets, estimate_prefix,
    HistogramAcceptance, CalibratedCDF, sha, autocorrelation)

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ('scenario', 'regime', 'n_observations', 'method'))
        groups.setdefault(key, []).append(r)
    result = []
    for (scenario, regime, n, method), group in sorted(groups.items()):
        good = [r for r in group if r['status'] == 'ok' and r['attack_rate_estimate'] is not None]
        a = np.array([r['attack_rate_estimate'] for r in good])
        errors = np.array([r['signed_error'] for r in good])
        target = float(group[0]['target_pbar'])
        assert all(abs(r['target_pbar']-target) < 1e-12 for r in group)
        sd = float(a.std(ddof=1)) if len(a) > 1 else None
        mean = float(a.mean()) if len(a) else None
        half = float(t.ppf(.975,len(a)-1)*sd/np.sqrt(len(a))) if sd is not None else None
        result.append(dict(scenario=scenario, regime=regime, n_observations=n, method=method,
            attempted=len(group), successful=len(good), failures=len(group)-len(good),
            target_pbar=target, estimated_rate_mean=mean, estimated_rate_sd=sd,
            signed_bias=float(errors.mean()) if len(a) else None,
            mae=float(abs(errors).mean()) if len(a) else None,
            rmse=float(np.sqrt((errors**2).mean())) if len(a) else None,
            mean_output_ci_low=None if half is None else mean-half,
            mean_output_ci_high=None if half is None else mean+half,
            mean_realized_rate=float(np.mean([r['realized_rate'] for r in group])),
            uncertainty_meaning='Student-t mean-output interval conditional on success, NOT one history pbar',
            conditioning='error statistics conditional on success; failures retained'))
    return result


def run_block(task):
    seed, si, history, n, m, rho, counts = task
    arrays = generate_block(seed, 0, si, history, n, m, rho)
    hist = HistogramAcceptance(arrays['cal_h'], arrays['cal_g'])
    cdf = CalibratedCDF(arrays['cal_h'], arrays['cal_g'])
    rows, provenance = [], []
    for ri, regime in enumerate(REGIMES):
        independent = independent_observations(regime, rho)
        for count in counts:
            # Labels and targets are read ONLY after observation-only inference.
            inference_seed = int(rng(seed,0,si,history,1000+ri*n+count).integers(0,2**31-5))
            estimates = estimate_prefix(arrays[regime+'__mixture'][:count], arrays['reference'],
                hist, cdf, inference_seed, independent)
            target = float(arrays[regime+'__target_pbar'][count-1])
            realized = float(arrays[regime+'__realized_rate'][count-1])
            for row in estimates:
                estimate = row['attack_rate_estimate']
                row.update(scenario=SCENARIOS[si].name, scenario_index=si, regime=regime,
                    history=history, paired_block=f'{si}:{history}', n_observations=count,
                    p_t=float(arrays[regime+'__p_t'][count-1]), target_pbar=target,
                    realized_rate=realized, observations_independent=independent,
                    signed_error=None if estimate is None else estimate-target,
                    absolute_error=None if estimate is None else abs(estimate-target),
                    rate_ci_covers_target=row['rate_ci_status']=='ok' and row['rate_ci_low']<=target<=row['rate_ci_high'],
                    diagnostic_iid_covers_target=row['diagnostic_iid_status']=='ok' and row['diagnostic_iid_low']<=target<=row['diagnostic_iid_high'],
                    diagnostic_iid_has_guarantee=regime=='fixed_iid' or (regime=='fixed_ar1' and rho==0))
                rows.append(row)
        provenance.append(dict(scenario=SCENARIOS[si].name, regime=regime, history=history,
            paired_block=f'{si}:{history}', seed_coordinates=[seed,0,si,history],
            sample_hashes={key:sha(arrays[key]) for key in ['reference','cal_h','cal_g',
                regime+'__labels',regime+'__mixture',regime+'__noise']},
            observation_lag1=autocorrelation(arrays[regime+'__mixture'],1),
            noise_lag1=autocorrelation(arrays[regime+'__noise'],1),
            label_lag1=autocorrelation(arrays[regime+'__labels'],1)))
    return rows, provenance, arrays, si, history


def binomial_interval(k, n):
    return (0. if k==0 else float(beta.ppf(.025,k,n-k+1)),
            1. if k==n else float(beta.ppf(.975,k+1,n-k)))


def validate_coverage(seed, scenario_indices, repeats, n, m, rho):
    counts = sorted({k for k in (100,500,n) if k <= n})
    groups = {}
    for si in scenario_indices:
        for history in range(repeats):
            arrays = generate_block(seed,1,si,history,n,m,rho)
            cdf = CalibratedCDF(arrays['cal_h'],arrays['cal_g'])
            for regime in REGIMES:
                for count in counts:
                    independent = independent_observations(regime,rho)
                    sets = external_sets(cdf,arrays[regime+'__mixture'][:count],independent)
                    target = arrays[regime+'__target_pbar'][count-1]
                    for kind, prefix in [('primary','rate_ci'),('iid_diagnostic','diagnostic_iid')]:
                        key = (SCENARIOS[si].name,regime,count,kind)
                        group = groups.setdefault(key,[])
                        lo, hi, status = sets[prefix+'_low'],sets[prefix+'_high'],sets[prefix+'_status']
                        available = not status.startswith('not_available')
                        group.append((available, status=='ok' and lo<=target<=hi,
                                      None if status!='ok' else hi-lo))
        print(f'Coverage: {SCENARIOS[si].name}, {repeats} independent paired validation blocks',flush=True)
    rows = []
    for (scenario,regime,count,kind), group in sorted(groups.items()):
        available = sum(x[0] for x in group)
        covered = sum(x[1] for x in group)
        widths = [x[2] for x in group if x[2] is not None]
        lo, hi = binomial_interval(covered,len(group)) if available else (None,None)
        rows.append(dict(scenario=scenario,regime=regime,n_observations=count,interval_kind=kind,
            independent_histories=len(group),available_intervals=available,covered=covered,
            empty_intervals=sum(x[0] and x[2] is None for x in group),
            empirical_coverage=covered/len(group) if available else None,
            coverage_mc_ci_low=lo,coverage_mc_ci_high=hi,
            mean_width=float(np.mean(widths)) if widths else None,
            theoretical_guarantee=(independent_observations(regime,rho) if kind=='primary'
                else regime=='fixed_iid' or (regime=='fixed_ar1' and rho==0)),
            meaning='pointwise target pbar; binomial CI is for Monte Carlo coverage, not pbar'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=int,default=20)
    parser.add_argument('--observations',type=int,default=2000)
    parser.add_argument('--calibration-size',type=int,default=4000)
    parser.add_argument('--rho',type=float,default=.8)
    parser.add_argument('--checkpoint-step',type=int,default=100)
    parser.add_argument('--coverage-trials',type=int,default=200)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=20261102)
    parser.add_argument('--smoke',action='store_true',help='2 histories, one scenario, 300 observations; not the main result')
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--report-dir',type=Path,default=None)
    args = parser.parse_args()
    if args.smoke:
        args.trials,args.observations,args.coverage_trials = 2,300,10
    if min(args.trials,args.coverage_trials,args.workers)<1 or args.observations<50 \
            or args.calibration_size<30 or not 0<=args.rho<1 or args.checkpoint_step<1:
        parser.error('Invalid counts, calibration size, or rho')
    out = (args.output_dir or ROOT/'visualization'/('smoke_test' if args.smoke else 'four_cases')).resolve()
    report = (args.report_dir or ROOT/'document'/('smoke_test' if args.smoke else '.')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metadata.json').exists():
        parser.error('Refusing to overwrite recorded results; use a fresh --output-dir')
    (out/'histories').mkdir()
    scenario_indices = [0] if args.smoke else list(range(len(SCENARIOS)))
    counts = checkpoints(args.observations,args.checkpoint_step)
    source = Path(__file__).parent
    meta = dict(status='running',week=7,started_at=datetime.now().astimezone().isoformat(),
        configuration={**vars(args),'output_dir':str(out),'report_dir':str(report)},
        scenarios=[SCENARIOS[i].__dict__ for i in scenario_indices],regimes=REGIMES,methods=METHODS,
        checkpoints=counts,phase_means=[.8,.2,.5],
        target='pbar(n)=sum(p_t)/n; generating probability, not realized attack fraction',
        dependence='stationary AR(1) Gaussian observation noise; attack labels stay independent',
        pairing='reference, calibration, label uniforms, and noise innovations shared within each scenario/history block',
        independent_main_blocks=len(scenario_indices)*args.trials,
        case_histories=len(scenario_indices)*args.trials*len(REGIMES),
        run_type='smoke_test' if args.smoke else 'main_experiment',
        sources_sha256={str(p.relative_to(source)):file_hash(p) for p in source.rglob('*')
            if p.is_file() and p.suffix in ('.py','.txt','.json') and '__pycache__' not in p.parts
            and p.name not in ('generate_report.py','build_report_pdf.py')},
        python=sys.version)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    start=time.perf_counter(); rows=[]; provenance=[]
    tasks=[(args.seed,si,h,args.observations,args.calibration_size,args.rho,counts)
        for si in scenario_indices for h in range(args.trials)]
    print(f'{len(tasks)} independent paired blocks; {len(tasks)*len(REGIMES)} case-histories; {len(counts)} checkpoints',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index,result in enumerate(executor.map(run_block,tasks),1):
            block_rows, prov, arrays, si, history = result
            rows.extend(block_rows); provenance.extend(prov)
            np.savez_compressed(out/'histories'/f's{si}_h{history}.npz',**arrays)
            if index%5==0 or index==len(tasks):
                print(f'Completed {index}/{len(tasks)} paired blocks; elapsed {time.perf_counter()-start:.1f}s',flush=True)
    rows.sort(key=lambda r:(r['scenario'],r['regime'],r['history'],r['n_observations'],r['method']))
    summary=summarize(rows)
    coverage=validate_coverage(args.seed,scenario_indices,args.coverage_trials,
        args.observations,args.calibration_size,args.rho)
    write_csv(out/'rate_estimates.csv',rows)
    write_csv(out/'rate_summary.csv',summary)
    write_csv(out/'estimation_failures.csv',[r for r in rows if r['status']!='ok'])
    write_csv(out/'coverage_validation.csv',coverage)
    (out/'history_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    meta.update(status='complete',elapsed_seconds=time.perf_counter()-start,
        estimate_rows=len(rows),failed_estimates=sum(r['status']!='ok' for r in rows))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f'Complete: {meta["elapsed_seconds"]:.1f}s, {meta["failed_estimates"]}/{len(rows)} failed estimates',flush=True)
    print('Generate figures and LaTeX separately with generate_report.py.',flush=True)


if __name__=='__main__':
    main()
