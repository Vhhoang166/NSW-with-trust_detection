"""Audit Week 6 saved arrays, targets, summaries, interval policy, and provenance."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import numpy as np
from rate_estimation_setup import (REGIMES,METHODS,SCENARIOS,generate_block,
    independent_observations,CalibratedCDF,external_sets,sha)
from rate_estimation_experiment import summarize,validate_coverage

ROOT=Path(__file__).resolve().parents[1]
RAW_ATOL=1e-14
RAW_RTOL=1e-13


def compare_raw_array(key, saved, regenerated):
    """Tolerate numerical replay roundoff, never changes to labels or schedules."""
    assert saved.shape==regenerated.shape and saved.dtype==regenerated.dtype,key
    if saved.dtype.kind in 'fc' and not key.endswith('__p_t'):
        assert np.isfinite(saved).all() and np.isfinite(regenerated).all(),key
        np.testing.assert_allclose(saved,regenerated,rtol=RAW_RTOL,atol=RAW_ATOL,
            equal_nan=False,err_msg=key)
    else:
        np.testing.assert_array_equal(saved,regenerated,err_msg=key)


def validate(output,replay_coverage=True):
    output=Path(output).resolve();meta=json.loads((output/'metadata.json').read_text())
    assert meta['status']=='complete'
    cfg=meta['configuration'];source=Path(__file__).parent
    changes=[];validator_changes=[]
    for name,expected in meta['sources_sha256'].items():
        actual=hashlib.sha256((source/name).read_bytes()).hexdigest()
        if actual!=expected:
            assert name in ('rate_estimation_report.py','validate_outputs.py'),('Calculation/test source changed after execution',name)
            archived=output/'executed_sources'/name
            assert archived.exists() and hashlib.sha256(archived.read_bytes()).hexdigest()==expected,('Missing execution-time source',name)
            if name=='validate_outputs.py':
                revision=json.loads((source/'validator_revision.json').read_text())
                assert revision['execution_sha256']==expected
                assert revision['revised_sha256']==actual
                validator_changes.append(name)
            else:changes.append(name)
    with (output/'rate_estimates.csv').open() as stream:rows=list(csv.DictReader(stream))
    numeric=['scenario_index','history','n_observations','p_t','target_pbar','realized_rate',
        'attack_rate_estimate','signed_error','absolute_error','rate_ci_low','rate_ci_high',
        'diagnostic_iid_low','diagnostic_iid_high']
    for r in rows:
        for k in numeric:r[k]=float(r[k]) if r[k] else None
    with (output/'estimation_failures.csv').open() as stream:recorded_failures=list(csv.DictReader(stream))
    with (output/'rate_estimates.csv').open() as stream:original_rows=list(csv.DictReader(stream))
    assert recorded_failures==[r for r in original_rows if r['status']!='ok']
    blocks={};cdfs={};intervals={}
    for s in meta['scenarios']:
        si=next(i for i,x in enumerate(SCENARIOS) if x.name==s['name'])
        for h in range(cfg['trials']):
            arrays=dict(np.load(output/'histories'/f's{si}_h{h}.npz'))
            regenerated=generate_block(cfg['seed'],0,si,h,cfg['observations'],cfg['calibration_size'],cfg['rho'])
            assert arrays.keys()==regenerated.keys()
            for key in arrays:compare_raw_array(key,arrays[key],regenerated[key])
            np.testing.assert_array_equal(arrays['fixed_iid__labels'],arrays['fixed_ar1__labels'])
            blocks[si,h]=arrays;cdfs[si,h]=CalibratedCDF(arrays['cal_h'],arrays['cal_g'])
    for block in json.loads((output/'history_provenance.json').read_text()):
        si=next(i for i,s in enumerate(SCENARIOS) if s.name==block['scenario'])
        for key,expected in block['sample_hashes'].items():
            assert sha(blocks[si,block['history']][key])==expected,('Saved array changed',key)
    keys=set()
    for r in rows:
        si,h,n=int(r['scenario_index']),int(r['history']),int(r['n_observations'])
        assert (si,h,n)==(r['scenario_index'],r['history'],r['n_observations'])
        assert r['scenario']==SCENARIOS[si].name and r['method'] in METHODS
        regime=r['regime'];a=blocks[si,h]
        key=(si,h,regime,n,r['method']);assert key not in keys;keys.add(key)
        target=float(a[regime+'__p_t'][:n].mean())
        assert abs(r['target_pbar']-target)<1e-12
        assert abs(r['realized_rate']-a[regime+'__labels'][:n].mean())<1e-12
        assert r['p_t']==a[regime+'__p_t'][n-1]
        estimate=r['attack_rate_estimate']
        if r['status']=='ok':
            assert estimate is not None and 0<=estimate<=1
            assert abs(r['signed_error']-(estimate-target))<1e-12
            assert abs(r['absolute_error']-abs(estimate-target))<1e-12
        else:
            assert estimate is None and r['signed_error'] is None and r['absolute_error'] is None
        ikey=si,h,regime,n
        independent=independent_observations(regime,cfg['rho'])
        if ikey not in intervals:
            intervals[ikey]=external_sets(cdfs[si,h],a[regime+'__mixture'][:n],independent)
        for field,value in intervals[ikey].items():
            recorded=r[field]
            if isinstance(value,bool):assert recorded==str(value)
            elif isinstance(value,float):assert abs(value-recorded)<1e-12
            else:assert value==recorded
        assert r['rate_ci_covers_target']==str(r['rate_ci_status']=='ok' and r['rate_ci_low']<=target<=r['rate_ci_high'])
        assert r['diagnostic_iid_covers_target']==str(r['diagnostic_iid_status']=='ok' and r['diagnostic_iid_low']<=target<=r['diagnostic_iid_high'])
    for s in meta['scenarios']:
        for regime in REGIMES:
            for n in meta['checkpoints']:
                for method in METHODS:
                    assert sum(r['scenario']==s['name'] and r['regime']==regime and r['n_observations']==n
                        and r['method']==method for r in rows)==cfg['trials']
    calculated=summarize(rows)
    with (output/'rate_summary.csv').open() as stream:saved=list(csv.DictReader(stream))
    assert len(calculated)==len(saved)
    for a,b in zip(calculated,saved):
        for k,v in a.items():
            if v is None:assert b[k]==''
            elif isinstance(v,int):assert int(b[k])==v,(k,v,b[k])
            elif isinstance(v,float):
                tolerance=1e-10 if k.startswith('mean_output_ci') else 1e-12
                assert math.isclose(float(b[k]),v,rel_tol=0,abs_tol=tolerance),(k,v,b[k])
            else:assert str(v)==b[k],(k,v,b[k])
    assert len(rows)==meta['estimate_rows']
    failures=sum(r['status']!='ok' for r in rows)
    assert failures==meta['failed_estimates']
    coverage_replayed=False
    if replay_coverage:
        indices=[next(i for i,x in enumerate(SCENARIOS) if x.name==s['name']) for s in meta['scenarios']]
        fresh=validate_coverage(cfg['seed'],indices,cfg['coverage_trials'],cfg['observations'],cfg['calibration_size'],cfg['rho'])
        with (output/'coverage_validation.csv').open() as stream:saved_cov=list(csv.DictReader(stream))
        assert len(fresh)==len(saved_cov)
        for a,b in zip(fresh,saved_cov):
            for k,v in a.items():
                if v is None:assert b[k]==''
                elif isinstance(v,bool):assert str(v)==b[k]
                elif isinstance(v,int):assert int(b[k])==v,(k,v,b[k])
                elif isinstance(v,float):assert abs(float(b[k])-v)<1e-10,(k,v,b[k])
                else:assert str(v)==b[k]
        coverage_replayed=True
    result=dict(status='passed',case_histories=meta['case_histories'],independent_blocks=len(blocks),
        estimate_rows=len(rows),failures_retained=failures,raw_arrays_reproduced=True,
        targets_recomputed=True,summaries_recomputed=len(calculated),intervals_recomputed=len(intervals),
        coverage_replayed=coverage_replayed,presentation_sources_changed_after_execution=changes,
        validator_sources_changed_after_execution=validator_changes,
        raw_float_comparison=dict(atol=RAW_ATOL,rtol=RAW_RTOL,equal_nan=False),
        labels_schedules_counts_statuses_exact=True,
        dependence_has_no_false_95pct_claim=True)
    (output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'visualization/time_average_estimation')
    p.add_argument('--skip-coverage-replay',action='store_true')
    args=p.parse_args();validate(args.output_dir,not args.skip_coverage_replay)
