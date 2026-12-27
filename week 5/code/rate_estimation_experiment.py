"""Run the isolated Week 5 rate experiment, then generate its English report."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
from scipy.stats import beta, t
from rate_estimation import (SCENARIOS,RATES,METHODS,TICE_CHECKPOINTS,sample_history,
    HistogramAcceptance,CalibratedCDF,estimate_methods,sha,rng)

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path,rows):
    rows=list(rows)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def run_history(task):
    seed,si,pi,trial,n,m,checkpoints,tice=task
    scenario=SCENARIOS[si];p=RATES[pi]
    arrays=sample_history(seed,si,pi,trial,p,scenario,n,m)
    model=HistogramAcceptance(arrays['cal_h'],arrays['cal_g'])
    cdf=CalibratedCDF(arrays['cal_h'],arrays['cal_g'])
    inference_seed=int(rng(seed,si,pi,trial,18).integers(0,2**31-5))
    rows=[]
    for k in checkpoints:
        x=arrays['mixture'][:k]
        for row in estimate_methods(x,arrays['reference'],model,cdf,inference_seed,
                include_tice=k in tice,oracle=(p,scenario)):
            estimate=row['attack_rate_estimate']
            low,high=row['rate_ci_low'],row['rate_ci_high']
            row.update(scenario=scenario.name,true_rate=p,history=trial,n_observations=k,
                signed_error=None if estimate is None else estimate-p,
                absolute_error=None if estimate is None else abs(estimate-p),
                squared_error=None if estimate is None else (estimate-p)**2,
                realized_attack_fraction=float(arrays['labels'][:k].mean()),
                rate_ci_covers_true=low<=p<=high if low is not None else False)
            rows.append(row)
    hashes={key:sha(arrays[key]) for key in arrays}
    assert len(set(hashes.values()))==len(hashes),'Unexpected shared sampling arrays'
    meta=dict(scenario=scenario.name,true_rate=p,history=trial,seed=seed,
              seed_coordinates=[seed,si,pi,trial],stream_roles={
                  'reference_H':11,'calibration_H':12,'calibration_G':13,
                  'evaluation_attack_flags':14,'evaluation_H':15,'evaluation_G':16,'inference':18},
              n_reference=m,n_calibration_H=m,n_calibration_G=m,
              sample_hashes=hashes,calibration_separation=model.separation)
    examples=arrays if p==.75 and trial==0 else None
    return rows,meta,examples


def summarize(rows):
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ['scenario','true_rate','n_observations','method'])
        groups.setdefault(key,[]).append(row)
    result=[]
    for (scenario,p,n,method),group in sorted(groups.items()):
        good=[r for r in group if r['status']=='ok' and r['attack_rate_estimate'] is not None]
        a=np.array([r['attack_rate_estimate'] for r in good],dtype=float)
        count=len(a);mean=float(a.mean()) if count else None
        sd=float(a.std(ddof=1)) if count>1 else None
        half=float(t.ppf(.975,count-1)*sd/np.sqrt(count)) if count>1 else None
        valid=[r for r in group if r['rate_ci_status']=='ok']
        widths=[r['rate_ci_high']-r['rate_ci_low'] for r in valid]
        r=dict(scenario=scenario,true_rate=p,n_observations=n,method=method,
            histories=len(group),successful=count,failures=len(group)-count,
            estimated_rate_mean=mean,estimated_rate_sd=sd,
            signed_bias=None if not count else float((a-p).mean()),
            mae=None if not count else float(abs(a-p).mean()),
            rmse=None if not count else float(np.sqrt(((a-p)**2).mean())),
            estimate_q025=None if not count else float(np.quantile(a,.025)),
            estimate_q975=None if not count else float(np.quantile(a,.975)),
            mean_estimate_ci95_low=None if half is None else mean-half,
            mean_estimate_ci95_high=None if half is None else mean+half,
            rate_interval_mean_width=None if not widths else float(np.mean(widths)),
            rate_interval_coverage_all_histories=sum(r['rate_ci_covers_true'] for r in group)/len(group),
            rate_interval_empty_count=len(group)-len(valid),
            mean_seconds=float(np.mean([r['elapsed_seconds'] for r in group])),
            summary_conditioning='estimator statistics conditional on success; failures retained separately',
            mean_ci_meaning='approximate Student-t CI for mean estimator output, NOT single-history p',
            rate_ci_meaning='external pointwise CDF-DKW confidence set for one history p; unconditional over fresh calibration')
        result.append(r)
    return result


def binomial_exact_interval(success,total,alpha=.05):
    return (0. if success==0 else float(beta.ppf(alpha/2,success,total-success+1)),
            1. if success==total else float(beta.ppf(1-alpha/2,success+1,total-success)))


def coverage_validation(seed,repeats,m,n,output):
    """Independent from the main histories; never reuse trajectory prefixes as trials."""
    counts=sorted(set(k for k in [100,500,n] if k<=n))
    result=[]
    for si,scenario in enumerate(SCENARIOS):
        for pi,p in enumerate(RATES):
            stats={k:dict(covered=0,empty=0,widths=[]) for k in counts}
            for trial in range(repeats):
                a=sample_history(seed,si,pi,trial,p,scenario,n,m)
                model=CalibratedCDF(a['cal_h'],a['cal_g'])
                for k in counts:
                    r=model.evaluate(a['mixture'][:k]);s=stats[k]
                    if r['ci_status']=='ok':
                        s['covered']+=int(r['ci_low']<=p<=r['ci_high'])
                        s['widths'].append(r['ci_high']-r['ci_low'])
                    else:
                        s['empty']+=1
            for k,s in stats.items():
                lo,hi=binomial_exact_interval(s['covered'],repeats)
                result.append(dict(scenario=scenario.name,true_rate=p,n_observations=k,
                    independent_histories=repeats,covered=s['covered'],empty=s['empty'],
                    empirical_coverage=s['covered']/repeats,
                    coverage_mc_ci95_low=lo,coverage_mc_ci95_high=hi,
                    mean_width=float(np.mean(s['widths'])) if s['widths'] else None,
                    interval_target='single-history true p; pointwise in n'))
            print(f'Coverage checked: {scenario.name}, p={p}, {repeats} fresh histories',flush=True)
    write_csv(output/'interval_coverage_validation.csv',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=int,default=20)
    parser.add_argument('--max-observations',type=int,default=2000)
    parser.add_argument('--calibration-size',type=int,default=4000)
    parser.add_argument('--coverage-trials',type=int,default=500)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=20261017)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'visualization/rate_estimation')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'document')
    parser.add_argument('--no-report',action='store_true')
    args=parser.parse_args()
    if min(args.trials,args.workers,args.coverage_trials)<1 or args.max_observations<50 or args.calibration_size<30:
        parser.error('Positive counts, >=50 observations, and >=30 calibration samples are required')
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'metadata.json').exists():
        parser.error('Output already has metadata; choose a new --output-dir to preserve previous runs')
    checkpoints=sorted(set(range(50,args.max_observations+1,25))|
        set(k for k in TICE_CHECKPOINTS if k<=args.max_observations)|{args.max_observations})
    tice=sorted(set(k for k in TICE_CHECKPOINTS if k<=args.max_observations)|{args.max_observations})
    sources={str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.rglob('*') if p.is_file() and p.suffix in ['.py','.txt'] and '.venv' not in p.parts}
    meta=dict(week=5,status='running',started_at=datetime.now().astimezone().isoformat(),
        configuration={**vars(args),'output_dir':str(out),'report_dir':str(args.report_dir)},
        scenarios=[asdict(s) for s in SCENARIOS],true_rates=RATES,methods=METHODS,
        fast_checkpoints=checkpoints,tice_checkpoints=tice,sources_sha256=sources,
        python=sys.version,platform=platform.platform(),
        model='F=(1-p)H+pG; clipped normal conditionals, iid Bernoulli(p) attack labels',
        estimator_visibility='non-oracle methods receive raw F, reference H, labeled calibration H/G only',
        oracle_warning='sumpe_oracle uses true p and conditional laws; diagnostic ONLY, not evidence of learning p',
        uncertainty='pointwise CDF-DKW set derived separately, not a native SuMPE CI; no anytime claim')
    started=time.perf_counter();(out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    tasks=[(args.seed,si,pi,trial,args.max_observations,args.calibration_size,checkpoints,tice)
        for si in range(len(SCENARIOS)) for pi in range(len(RATES)) for trial in range(args.trials)]
    all_rows=[];histories=[];examples={}
    print(f'{len(tasks)} independent histories; {len(checkpoints)} fast and {len(tice)} TIcE checkpoints; {args.workers} workers',flush=True)
    with (out/'progress.jsonl').open('w') as journal:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs=[executor.submit(run_history,task) for task in tasks]
            for index,future in enumerate(as_completed(jobs),1):
                rows,h,example=future.result();all_rows.extend(rows);histories.append(h)
                journal.write(json.dumps({'completed':index,'history':h,'result_rows':len(rows)})+'\n');journal.flush()
                if example is not None:
                    for name,array in example.items():examples[h['scenario']+'__'+name]=array
                if index%10==0 or index==len(tasks):
                    print(f'Completed {index}/{len(tasks)} histories; elapsed {time.perf_counter()-started:.1f}s',flush=True)
    all_rows.sort(key=lambda r:(r['scenario'],r['true_rate'],r['history'],r['n_observations'],r['method']))
    summaries=summarize(all_rows)
    write_csv(out/'rate_estimates.csv',all_rows);write_csv(out/'rate_summary.csv',summaries)
    write_csv(out/'estimation_failures.csv',[r for r in all_rows if r['status']!='ok'])
    (out/'history_provenance.json').write_text(json.dumps(histories,indent=2)+'\n')
    np.savez_compressed(out/'illustrative_histories.npz',**examples)
    coverage=coverage_validation(args.seed+9000001,args.coverage_trials,
        args.calibration_size,args.max_observations,out)
    meta.update(status='complete',elapsed_seconds=time.perf_counter()-started,
        histories=len(tasks),estimate_rows=len(all_rows),failed_estimates=sum(r['status']!='ok' for r in all_rows),
        coverage_rows=len(coverage),finished_at=datetime.now().astimezone().isoformat())
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    # One immutable data payload supports figure/report regeneration without simulation.
    (out/'report_data.json').write_text(json.dumps(dict(metadata=meta,summary=summaries,coverage=coverage),indent=2)+'\n')
    print(f'Experiment complete in {meta["elapsed_seconds"]:.1f}s',flush=True)
    if not args.no_report:
        from rate_estimation_report import generate_report
        generate_report(out,args.report_dir)


if __name__=='__main__':
    main()
