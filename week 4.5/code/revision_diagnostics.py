"""Focused trust-only controls and summaries; no full NSW rerun required."""
from __future__ import annotations
import argparse
import csv
import json
import math
from dataclasses import fields, replace
from pathlib import Path
from project_paths import default_output_dir
import numpy as np
from scipy.stats import norm, t
from calibrate_thresholds import write_rows
from trust_calibration import generate_calibration,independent_rng,clipped_normal_samples
from rate_detector import RateInference
from NSW_FrankWolfe import ExperimentConfig,AttackType,NSWTrustworthySim,MaliciousAgent,seeded_rng
from statistics_utils import mean_ci


def unidentifiable_control(output, thresholds, trials=20, size=4000, seed=992045):
    rows=[]
    for trial in range(trials):
        calibration=generate_calibration(seed+trial*17,size,no_attack_mean=.63,attack_mean=.63)
        model=calibration.learned_acceptance()
        for case,p in enumerate((0.,.75,.95,1.)):
            rng=independent_rng(seed,62,trial*4+case)
            labels=rng.random(200)<p
            h=clipped_normal_samples(rng,200,.63,.14)
            g=clipped_normal_samples(rng,200,.63,.14)
            mixture=np.where(labels,g,h)
            for method in ('em_only','sumpe_estimated'):
                engine=RateInference(calibration.reference,method,thresholds[method],learned=model,
                    fallback_threshold=thresholds['em_only_fallback'] if method=='sumpe_estimated' else None)
                result=engine.estimate(mixture,0,200)
                rows.append({'trial':trial+1,'control':'H=G','true_attack_probability':p,
                    'identifiable':model.identifiable,'histogram_l1':model.separation['histogram_l1_diagnostic_only'],
                    'cdf_distance':model.separation['empirical_cdf_distance'],
                    'uncertainty':model.separation['sampling_uncertainty'],**result.to_dict()})
    write_rows(output/'unidentifiable_control.csv',rows)
    result={'independent_calibrations':trials,'rows':len(rows),
            'learned_models_rejected':len({r['trial'] for r in rows if not r['identifiable']}),
            'primary_rates_reported':sum(r['attack_rate_estimate'] is not None for r in rows),
            'fallback_rates_reported':sum(r['fallback_attack_rate'] is not None for r in rows),
            'statuses':sorted({r['status'] for r in rows}),
            'scope':'EM and learned SuMPE; H-only MPE has no labeled G separation check or true-p identification guarantee'}
    (output/'unidentifiable_control.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def clipped_moments(mu,sigma):
    if not math.isfinite(mu) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Need finite mean and std >= 0")
    if sigma==0:return float(np.clip(mu,0,1)),0.
    a,b=-mu/sigma,(1-mu)/sigma
    pa,pb=norm.pdf(a),norm.pdf(b);mass=norm.cdf(b)-norm.cdf(a);upper=norm.sf(b)
    mean=mu*mass+sigma*(pa-pb)+upper
    second=(mu*mu+sigma*sigma)*mass+2*mu*sigma*(pa-pb)+sigma*sigma*(a*pa-b*pb)+upper
    return float(mean),float(max(0,second-mean*mean))


def expectation_diagnostic(output, rounds=None, trials=1000, seed=172945):
    from NSW_FrankWolfe_experiment import plt
    if trials<2:
        raise ValueError("Expectation mean diagnostic requires >=2 histories")
    saved=json.loads((output/'run_metadata.json').read_text())['configurations'][0]
    data={k:v for k,v in saved.items() if k in {f.name for f in fields(ExperimentConfig)}}
    data['attack_type']=AttackType(data['attack_type'])
    if rounds is not None:data['n_rounds']=rounds
    cfg=ExperimentConfig(**data);rounds=cfg.n_rounds
    observations=np.empty((2,trials,rounds))
    for trial in range(trials):
        current=replace(cfg,seed=seed+13*trial)
        channel=NSWTrustworthySim.__new__(NSWTrustworthySim)
        channel.cfg=current;channel.legit_set=set(range(current.n_legitimate));channel.trust_rng=seeded_rng(current.seed,2)
        attacker=MaliciousAgent(current.n_legitimate,current)
        for k in range(rounds):
            attacking,_=attacker.decide(k,0.,0.,False)
            observations[0,trial,k]=channel._trust_observation(0,False)
            observations[1,trial,k]=channel._trust_observation(current.n_legitimate,attacking)
    no_attack=np.array([channel._trust_observation(current.n_legitimate,False) for _ in range(30000)])
    attack=np.array([channel._trust_observation(current.n_legitimate,True) for _ in range(30000)])
    el,vl=clipped_moments(cfg.trust_malicious_no_attack,cfg.trust_std)
    em,vm=clipped_moments(cfg.trust_malicious_attack,cfg.trust_std)
    leg,vleg=clipped_moments(cfg.trust_legitimate,cfg.trust_std)
    p=cfg.base_attack_prob;mix=(1-p)*el+p*em;variance=(1-p)*vl+p*vm+p*(1-p)*(el-em)**2
    bins=np.linspace(0,1,51);counts=[]
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    for x,label,color,mu in ((no_attack,'No attack H','#1565c0',el),(attack,'Attack G','#c62828',em),
                            (observations[1].ravel(),f'Mixture p={p:g}','#2e7d32',mix)):
        ax.hist(x,bins=bins,density=True,histtype='step',lw=1.5,color=color,label=f'{label}; clipped mean={mu:.6f}; N={len(x):,}')
        counts.append(np.histogram(x,bins=bins)[0])
    ax.set(xlabel='Raw clipped trust observation',ylabel='Density',title='Week 4.5 observation law; evaluation-only diagnostic')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/'12_observation_histogram.png',dpi=170);plt.close(fig)
    write_rows(output/'observation_histogram.csv',[{'bin_left':bins[i],'bin_right':bins[i+1],
        'no_attack_count':int(counts[0][i]),'attack_count':int(counts[1][i]),'mixture_count':int(counts[2][i])} for i in range(50)])
    beta=np.concatenate((np.zeros((2,trials,1)),observations.cumsum(axis=2)),axis=2)
    means=beta.mean(axis=1);width=t.ppf(.975,trials-1)*beta.std(axis=1,ddof=1)/math.sqrt(trials)
    k=np.arange(rounds+1);checks={}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for i,(ax,label,color,mu,var) in enumerate(zip(axes,('Legitimate','Malicious'),('#1565c0','#c62828'),(leg,mix),(vleg,variance))):
        ax.plot(k,means[i],color=color,label='Empirical mean beta')
        ax.fill_between(k,means[i]-width[i],means[i]+width[i],color=color,alpha=.15,label='Pointwise 95% Student-t CI')
        ax.plot(k,k*mu,'--',color='black',label='Theoretical expected beta')
        ax.set(xlabel='Completed rounds',ylabel='Cumulative trust beta',title=label);ax.legend(fontsize=8);ax.grid(alpha=.2)
        sem=math.sqrt(rounds*var/trials);residual=float(means[i,-1]-rounds*mu)
        checks[label.lower()]={'theoretical_beta':rounds*mu,'empirical_mean_beta':float(means[i,-1]),'theoretical_sem':sem,'residual_in_sem':residual/sem}
    fig.suptitle(f'Week 4.5 beta expectation: {trials:,} independent observation histories\nE[beta_M(T)] = T [(1-p) E_L + p E_M]; means after clipping',fontsize=11)
    fig.tight_layout();fig.savefig(output/'13_expected_beta.png',dpi=170);plt.close(fig)
    write_rows(output/'expected_beta.csv',[{'round':int(j),'histories':trials,
        'legitimate_mean_beta':means[0,j],'legitimate_ci95':width[0,j],'legitimate_theory':j*leg,
        'malicious_mean_beta':means[1,j],'malicious_ci95':width[1,j],'malicious_theory':j*mix} for j in k])
    result={'kind':'actual core observation channel and Byzantine attacker; no allocation/inference changes',
            'trials':trials,'rounds':rounds,'seed':seed,'true_attack_probability':p,'E_L_clipped':el,'E_M_clipped':em,'checks':checks}
    (output/'expectation_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def summarize_comparisons(output):
    from NSW_FrankWolfe_experiment import plt,MODE_COLOURS
    summaries=[]
    for scenario,d in [('end_to_end',output),('matched_warmup',output/'matched_warmup')]:
        with (d/'trial_summary.csv').open() as f:rows=list(csv.DictReader(f))
        for mode in dict.fromkeys(r['gate_mode'] for r in rows):
            cells=[r for r in rows if r['gate_mode']==mode]
            mean,width=mean_ci([float(r['nsw_ratio']) for r in cells])
            summaries.append({'scenario':scenario,'gate_mode':mode,'trials':len(cells),'mean_nsw_ratio':mean,
                'nsw_ratio_ci95':width if np.isfinite(width) else None,'mean_identity_false_exclusion_agent_rounds':float(np.mean([float(r['false_exclusion_agent_rounds']) for r in cells])),
                'mean_rate_negative_exclusion_agent_rounds':float(np.mean([float(r['rate_negative_exclusion_agent_rounds']) for r in cells])),
                'mean_final_identity_fpr':float(np.mean([float(r['false_positive_rate']) for r in cells])),
                'mean_final_rate_negative_fpr':float(np.mean([float(r['rate_negative_false_positive_rate']) for r in cells])),
                'total_primary_failures':sum(int(r['rate_failures']) for r in cells),
                'total_em_fallback_decisions':sum(int(r['em_fallback_decisions']) for r in cells)})
    write_rows(output/'latency_comparison.csv',summaries)
    modes=list(dict.fromkeys(r['gate_mode'] for r in summaries));fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,scenario in zip(axes,('end_to_end','matched_warmup')):
        cells=[r for r in summaries if r['scenario']==scenario]
        errors=[r['nsw_ratio_ci95'] if r['nsw_ratio_ci95'] is not None else np.nan for r in cells]
        ax.bar(np.arange(len(cells)),[r['mean_nsw_ratio'] for r in cells],
            yerr=errors if np.isfinite(errors).any() else None,capsize=3,color=[MODE_COLOURS[r['gate_mode']] for r in cells])
        ax.set_xticks(np.arange(len(cells)));ax.set_xticklabels([r['gate_mode'].replace('_','\n') for r in cells],fontsize=8)
        ax.set(title=scenario.replace('_',' '),ylabel='Final online / offline NSW');ax.grid(axis='y',alpha=.2)
    counts=sorted({r['trials'] for r in summaries})
    caption='observed values only; no CI' if counts==[1] else 'pointwise 95% Student-t CI'
    count_text=','.join(map(str,counts))
    fig.suptitle(f'Week 4.5 gate latency comparison; n={count_text} trials/group; {caption}')
    fig.tight_layout();fig.savefig(output/'14_matched_gate_start.png',dpi=170);plt.close(fig)
    return summaries


def negative_exposure_summary(output):
    boundary=json.loads((output/'rate_benchmark'/'metadata.json').read_text())['acceptable_true_rate']
    with (output/'rate_benchmark'/'rate_estimates.csv').open() as f:rows=list(csv.DictReader(f))
    by_history={}
    for r in rows:
        if float(r['true_attack_rate'])<=boundary:
            key=(r['method'],r['true_attack_rate'],r['trial'])
            by_history.setdefault(key,[]).append(r)
    exposures=[]
    for (method,p,trial),cells in by_history.items():
        cells.sort(key=lambda r:int(r['round']));total=0;previous=None
        for r in cells:
            k=int(r['round']);flag=r['flagged']=='True'
            if previous is not None:
                total+=(k-previous[0])*int(previous[1])
            # Include allocation at the current checkpoint, without counting it
            # twice when advancing to the next prefix.
            exposures.append({'method':method,'true_attack_rate':float(p),'trial':int(trial),'round':k,
                'flagged':flag,'cumulative_negative_agent_rounds':total+int(flag)})
            previous=(k,flag)
    write_rows(output/'rate_benchmark'/'negative_exposure_by_history.csv',exposures)
    summary=[]
    for method in dict.fromkeys(r['method'] for r in exposures):
        for p in sorted({r['true_attack_rate'] for r in exposures}):
            for k in sorted({r['round'] for r in exposures}):
                cells=[r for r in exposures if r['method']==method and r['true_attack_rate']==p and r['round']==k]
                mean,width=mean_ci([r['cumulative_negative_agent_rounds'] for r in cells])
                summary.append({'method':method,'true_attack_rate':p,'acceptable_true_rate':boundary,'round':k,'histories':len(cells),
                    'fpr_at_checkpoint':sum(r['flagged'] for r in cells)/len(cells),
                    'mean_cumulative_negative_agent_rounds':mean,'ci95':width if np.isfinite(width) else None})
    write_rows(output/'rate_benchmark'/'negative_exposure_summary.csv',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=default_output_dir('outputs_revision_checks'))
    args=parser.parse_args();out=args.output_dir
    thresholds=json.loads((out/'calibration'/'thresholds.json').read_text())['thresholds']
    summary=unidentifiable_control(out,thresholds)
    beta_check=expectation_diagnostic(out)
    comparison=summarize_comparisons(out)
    negative_exposure_summary(out)
    print(json.dumps({'unidentifiable':summary,'expectation':beta_check,'comparison':comparison},indent=2))
