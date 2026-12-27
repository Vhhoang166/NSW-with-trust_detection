"""Week 6 extension: stationary Markov attack labels with independent trust noise.

The original three-case experiment is read, never rerun or overwritten. New
Markov histories share its calibration, innovations and uniform streams. The
same four frozen marginal estimators are used, without transition information.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
from datetime import datetime
import hashlib
import json
import time
import numpy as np
from rate_estimation_setup import (SCENARIOS, METHODS, rng, generate_block,
    estimate_prefix, external_sets, HistogramAcceptance, CalibratedCDF,
    autocorrelation)
from rate_estimation_experiment import summarize, write_csv, binomial_interval
from validate_outputs import compare_raw_array

ROOT=Path(__file__).resolve().parents[1]
REGIME='fixed_markov_labels'


def stationary_markov_labels(uniforms, p11=.9, p01=.1):
    """Start at pi1=p01/(1-p11+p01), then use one fresh uniform per transition."""
    u=np.asarray(uniforms,dtype=float)
    if u.ndim!=1 or not len(u) or not np.isfinite(u).all() or np.any((u<0)|(u>=1)):
        raise ValueError('Require finite uniforms in [0,1)')
    if not 0<p11<1 or not 0<p01<1:
        raise ValueError('Require transition probabilities strictly between zero and one')
    pi=p01/(1-p11+p01)
    conditional=np.empty(len(u));labels=np.empty(len(u),dtype=bool)
    conditional[0]=pi;labels[0]=u[0]<pi
    for k in range(1,len(u)):
        conditional[k]=p11 if labels[k-1] else p01
        labels[k]=u[k]<conditional[k]
    return labels,conditional,pi


def generate_markov_block(seed,phase,si,h,n,m):
    # Preserve the original paired calibration/noise; never alter its saved data.
    paired=generate_block(seed,phase,si,h,n,m,.8)
    labels,conditional,pi=stationary_markov_labels(rng(seed,phase,si,h,14).random(n))
    s=SCENARIOS[si];noise=paired['fixed_iid__noise']
    return dict(reference=paired['reference'],cal_h=paired['cal_h'],cal_g=paired['cal_g'],
        labels=labels,conditional_attack_probability=conditional,
        p_t=np.full(n,pi),target_pbar=np.full(n,pi),
        realized_rate=np.cumsum(labels)/np.arange(1,n+1),noise=noise,
        mixture=np.clip(np.where(labels,s.mu_g,s.mu_h)+s.sigma*noise,0,1))


def run_block(task):
    seed,si,h,n,m,counts=task
    a=generate_markov_block(seed,0,si,h,n,m)
    hist=HistogramAcceptance(a['cal_h'],a['cal_g']);cdf=CalibratedCDF(a['cal_h'],a['cal_g'])
    rows=[]
    for count in counts:
        # ri=3 reserves a new inference stream; old ri=0,1,2 remain unchanged.
        inference_seed=int(rng(seed,0,si,h,1000+3*n+count).integers(0,2**31-5))
        estimates=estimate_prefix(a['mixture'][:count],a['reference'],hist,cdf,inference_seed,False)
        target=float(a['target_pbar'][count-1])
        for r in estimates:
            estimate=r['attack_rate_estimate']
            r.update(scenario=SCENARIOS[si].name,scenario_index=si,regime=REGIME,
                history=h,paired_block=f'{si}:{h}',n_observations=count,
                p_t=float(a['p_t'][count-1]),target_pbar=target,
                conditional_attack_probability=float(a['conditional_attack_probability'][count-1]),
                realized_rate=float(a['realized_rate'][count-1]),observations_independent=False,
                signed_error=None if estimate is None else estimate-target,
                absolute_error=None if estimate is None else abs(estimate-target),
                rate_ci_covers_target=False,diagnostic_iid_has_guarantee=False,
                diagnostic_iid_covers_target=r['diagnostic_iid_status']=='ok' and r['diagnostic_iid_low']<=target<=r['diagnostic_iid_high'])
            rows.append(r)
    return rows,a,si,h


def coverage(seed,indices,repeats,n,m):
    groups={}
    for si in indices:
        for h in range(repeats):
            a=generate_markov_block(seed,1,si,h,n,m)
            cdf=CalibratedCDF(a['cal_h'],a['cal_g'])
            for count in sorted({k for k in (100,500,n) if k<=n}):
                r=external_sets(cdf,a['mixture'][:count],False)
                lo,hi,status=r['diagnostic_iid_low'],r['diagnostic_iid_high'],r['diagnostic_iid_status']
                target=float(a['target_pbar'][count-1])
                groups.setdefault((si,count),[]).append((status=='ok' and lo<=target<=hi,
                    None if status!='ok' else hi-lo))
    rows=[]
    for (si,count),group in sorted(groups.items()):
        covered=sum(x[0] for x in group);widths=[x[1] for x in group if x[1] is not None]
        lo,hi=binomial_interval(covered,len(group))
        rows.append(dict(scenario=SCENARIOS[si].name,regime=REGIME,n_observations=count,
            interval_kind='iid_diagnostic',independent_histories=len(group),covered=covered,
            empty_intervals=len(group)-len(widths),empirical_coverage=covered/len(group),
            coverage_mc_ci_low=lo,coverage_mc_ci_high=hi,
            mean_width=float(np.mean(widths)) if widths else None,theoretical_guarantee=False))
    return rows


def read_rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(output):
    output=Path(output);meta=json.loads((output/'metadata.json').read_text());cfg=meta['configuration']
    assert meta['status']=='complete'
    for name,value in meta['sources_sha256'].items():
        assert digest(Path(__file__).parent/name)==value,name
    original=ROOT/cfg['baseline_relative_path']
    for name,value in meta['baseline_inputs_sha256'].items():assert digest(original/name)==value,name
    blocks={};models={}
    for si in meta['scenario_indices']:
        for h in range(cfg['trials']):
            a=dict(np.load(output/'histories'/f's{si}_h{h}.npz'))
            regenerated=generate_markov_block(cfg['seed'],0,si,h,cfg['observations'],cfg['calibration_size'])
            assert a.keys()==regenerated.keys()
            for k in a:compare_raw_array('markov__'+k,a[k],regenerated[k])
            # Check the label decisions independently from the generator recurrence.
            u=rng(cfg['seed'],0,si,h,14).random(cfg['observations'])
            expected=np.r_[.5,np.where(a['labels'][:-1],.9,.1)]
            np.testing.assert_array_equal(a['labels'],u<expected)
            np.testing.assert_allclose(a['conditional_attack_probability'],expected,atol=1e-15,rtol=0)
            np.testing.assert_allclose(a['p_t'],.5,atol=1e-15,rtol=0)
            np.testing.assert_allclose(a['target_pbar'],.5,atol=1e-15,rtol=0)
            np.testing.assert_allclose(a['realized_rate'],np.cumsum(a['labels'])/np.arange(1,len(u)+1),atol=1e-15,rtol=0)
            blocks[si,h]=a;models[si,h]=CalibratedCDF(a['cal_h'],a['cal_g'])
    raw=read_rows(output/'rate_estimates.csv');rows=[];seen=set();intervals={}
    failure_rows=read_rows(output/'estimation_failures.csv')
    assert failure_rows==[r for r in raw if r['status']!='ok']
    for r in raw:
        row=dict(r)
        for k in ['scenario_index','history','n_observations']:
            row[k]=int(r[k]);assert str(row[k])==r[k]
        for k in ['target_pbar','realized_rate','attack_rate_estimate','signed_error','absolute_error']:
            row[k]=float(r[k]) if r[k] else None
        si,h,n=row['scenario_index'],row['history'],row['n_observations'];a=blocks[si,h]
        key=si,h,n,r['method'];assert key not in seen;seen.add(key)
        assert r['method'] in METHODS and r['regime']==REGIME and r['scenario']==SCENARIOS[si].name
        assert abs(row['target_pbar']-.5)<1e-15
        assert row['realized_rate']==float(a['labels'][:n].mean())
        assert r['rate_ci_guarantee']=='False' and r['rate_ci_status']=='not_available_dependent_observations'
        assert r['diagnostic_iid_has_guarantee']=='False'
        ikey=si,h,n
        if ikey not in intervals:intervals[ikey]=external_sets(models[si,h],a['mixture'][:n],False)
        for k,v in intervals[ikey].items():
            if v is None:assert r[k]==''
            elif isinstance(v,float):assert abs(float(r[k])-v)<1e-12
            else:assert r[k]==str(v)
        if r['status']=='ok':
            assert 0<=row['attack_rate_estimate']<=1
            assert abs(row['signed_error']-(row['attack_rate_estimate']-row['target_pbar']))<1e-12
            assert abs(row['absolute_error']-abs(row['signed_error']))<1e-12
        else:assert row['attack_rate_estimate'] is None and row['signed_error'] is None and row['absolute_error'] is None
        rows.append(row)
    expected_keys={(si,h,n,method) for si in meta['scenario_indices'] for h in range(cfg['trials'])
        for n in meta['checkpoints'] for method in METHODS}
    assert seen==expected_keys
    def compare_records(calculated,saved):
        assert len(calculated)==len(saved)
        for x,y in zip(calculated,saved):
            for k,v in x.items():
                if v is None:assert y[k]==''
                elif isinstance(v,(str,bool,int)):assert str(v)==y[k],(k,v,y[k])
                else:assert abs(v-float(y[k]))<1e-10,(k,v,y[k])
    compare_records(summarize(rows),read_rows(output/'rate_summary.csv'))
    compare_records(coverage(cfg['seed'],meta['scenario_indices'],cfg['coverage_trials'],
        cfg['observations'],cfg['calibration_size']),read_rows(output/'coverage_validation.csv'))
    result=dict(status='passed',independent_blocks=len(blocks),estimate_rows=len(rows),
        failed_estimates=len(failure_rows),coverage_replayed=True,primary_dependent_interval='unavailable',
        exact_labels_and_counts=True,raw_float_atol=1e-14,raw_float_rtol=1e-13)
    (output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-dir',type=Path,default=ROOT/'visualization/time_average_estimation')
    p.add_argument('--output-dir',type=Path,default=ROOT/'visualization/markov_attack_labels')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--validate',action='store_true',help='audit saved extension without rerunning inference')
    args=p.parse_args()
    if args.validate:return validate(args.output_dir)
    if args.workers<1:p.error('Require workers>=1')
    baseline=args.baseline_dir.resolve();original=json.loads((baseline/'metadata.json').read_text())
    assert original['status']=='complete'
    cfg=original['configuration'];out=args.output_dir.resolve()
    if out.exists():p.error('Refusing to overwrite an existing extension directory')
    out.mkdir(parents=True);(out/'histories').mkdir()
    indices=[next(i for i,s in enumerate(SCENARIOS) if s.name==x['name']) for x in original['scenarios']]
    source=Path(__file__).parent
    source_files=['markov_attack_experiment.py','rate_estimation_setup.py','rate_estimation_experiment.py',
        'validate_outputs.py','week5_estimators.py','trust_mpe.py','trust_calibration.py']
    source_files += [str(x.relative_to(source)) for x in (source/'vendor').rglob('*.py')]
    meta=dict(status='running',run_type='markov_attack_labels_extension',
        started_at=datetime.now().astimezone().isoformat(),
        configuration={k:cfg[k] for k in ['seed','trials','observations','calibration_size','coverage_trials']},
        scenario_indices=indices,checkpoints=original['checkpoints'],
        transition=dict(p11=.9,p01=.1,stationary_attack_probability=.5),
        target='unconditional stationary attack probability 0.5; NOT average conditional transition probability',
        noise='independent standard Gaussian innovations, matched to original iid control',
        primary_confidence_set='unavailable under dependent labels',
        baseline_inputs_sha256={name:digest(baseline/name) for name in ['metadata.json','rate_summary.csv','rate_estimates.csv','coverage_validation.csv']},
        sources_sha256={name:digest(source/name) for name in source_files})
    meta['configuration']['baseline_relative_path']=str(baseline.relative_to(ROOT))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    tasks=[(cfg['seed'],si,h,cfg['observations'],cfg['calibration_size'],original['checkpoints'])
        for si in indices for h in range(cfg['trials'])]
    start=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k,(group,a,si,h) in enumerate(pool.map(run_block,tasks),1):
            rows.extend(group);np.savez_compressed(out/'histories'/f's{si}_h{h}.npz',**a)
            if k%10==0:print(f'Markov: {k}/{len(tasks)} blocks, {time.perf_counter()-start:.1f}s',flush=True)
    rows.sort(key=lambda r:(r['scenario'],r['regime'],r['history'],r['n_observations'],r['method']))
    summary=summarize(rows)
    write_csv(out/'rate_estimates.csv',rows);write_csv(out/'rate_summary.csv',summary)
    write_csv(out/'estimation_failures.csv',[r for r in rows if r['status']!='ok'])
    write_csv(out/'coverage_validation.csv',coverage(cfg['seed'],indices,cfg['coverage_trials'],cfg['observations'],cfg['calibration_size']))
    # Keep reused results explicit; the controls are not independent new trials.
    old=read_rows(baseline/'rate_summary.csv')
    combined=[r for r in old if r['regime'] in ('fixed_iid','fixed_ar1')]+summary
    write_csv(out/'comparison_summary.csv',combined)
    meta.update(status='complete',elapsed_seconds=time.perf_counter()-start,independent_blocks=len(tasks),
        estimate_rows=len(rows),failed_estimates=sum(r['status']!='ok' for r in rows))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f'Markov complete: {meta["elapsed_seconds"]:.1f}s; {meta["failed_estimates"]} failures',flush=True)
    validate(out)


if __name__=='__main__':main()
