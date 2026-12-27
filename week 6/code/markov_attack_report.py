"""Report the saved Markov-label extension; no experiment is executed here."""
from pathlib import Path
import argparse
import base64
import hashlib
import html
import json
import numpy as np
from rate_estimation_report import csv_rows,NUMERIC,MAIN,LABEL,COLORS,plt,fmt,write_csv
from rate_estimation_setup import SCENARIOS,autocorrelation

ROOT=Path(__file__).resolve().parents[1]
REGIMES=('fixed_iid','fixed_ar1','fixed_markov_labels')
NAMES={'fixed_iid':'Independent control','fixed_ar1':'AR(1) trust noise',
    'fixed_markov_labels':'Markov attack labels'}
CASE_COLORS=('#3268a8','#b16b31','#7653a1')


def table(rows):
    keys=list(rows[0]);head=''.join(f'<th>{html.escape(k)}</th>' for k in keys)
    cells=['<tr>'+''.join('<td>'+html.escape(fmt(v) if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows]
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+''.join(cells)+'</tbody></table></div>'


def generate(output,report_dir):
    output=Path(output).resolve();report_dir=Path(report_dir).resolve();report_dir.mkdir(parents=True,exist_ok=True)
    meta=json.loads((output/'metadata.json').read_text());assert meta['status']=='complete'
    baseline=ROOT/meta['configuration']['baseline_relative_path'];n=meta['configuration']['observations']
    trials=meta['configuration']['trials']
    num={'n_observations','attempted','successful','failures','target_pbar','estimated_rate_mean',
        'estimated_rate_sd','signed_bias','mae','rmse','mean_output_ci_low','mean_output_ci_high'}
    summary=csv_rows(output/'comparison_summary.csv',num)
    raw=csv_rows(baseline/'rate_estimates.csv',NUMERIC)+csv_rows(output/'rate_estimates.csv',NUMERIC)
    coverage=csv_rows(output/'coverage_validation.csv',{'n_observations','empirical_coverage'})
    figures=output.parent/'markov_figures';figures.mkdir(exist_ok=True)
    paths=[]
    def save(fig,name,caption):
        fig.savefig(figures/(name+'.png'),dpi=170,bbox_inches='tight')
        fig.savefig(figures/(name+'.svg'),bbox_inches='tight',metadata={'Date':None});plt.close(fig)
        data=base64.b64encode((figures/(name+'.svg')).read_bytes()).decode();paths.append(name)
        return f'<figure><img src="data:image/svg+xml;base64,{data}" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>'
    def load(si,h,regime):
        if regime=='fixed_markov_labels':return dict(np.load(output/'histories'/f's{si}_h{h}.npz'))
        with np.load(baseline/'histories'/f's{si}_h{h}.npz') as a:
            return {key:a[regime+'__'+key] for key in ['mixture','noise','labels','realized_rate']}
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True,sharey=True,layout='constrained')
    for ax,regime in zip(axes,REGIMES):
        a=load(0,0,regime);t=np.arange(1,n+1)
        ax.axhline(.5,color='#126852',lw=2,label='Stationary marginal target = 0.5')
        ax.plot(t,a['realized_rate'],color='black',ls=':',lw=1,label='Realized attack fraction')
        for method in MAIN:
            group=sorted([r for r in raw if r['scenario']=='current_gap' and r['regime']==regime
                and r['history']==0 and r['method']==method],key=lambda r:r['n_observations'])
            ax.plot([r['n_observations'] for r in group],
                [np.nan if r['attack_rate_estimate'] is None else r['attack_rate_estimate'] for r in group],
                'o-',ms=3,lw=1.2,color=COLORS[method],label=LABEL[method])
        ax.set(title=NAMES[regime],ylabel='Attack rate',ylim=(-.03,1.03),xlim=(1,n));ax.grid(alpha=.17)
    axes[-1].set_xlabel('Observations in prefix');h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=3,fontsize=9)
    f1=save(fig,'01_markov_target_and_estimates',
        'Figure 1. Current-gap setup, preselected history 0 in all cases. The target is the stationary marginal rate 0.5, '
        'not the conditional 0.9/0.1 transition probability or the realized attack fraction. Gaps are failures. '
        'No dependent-case confidence band is asserted.')
    fig,axes=plt.subplots(1,len(meta['scenario_indices']),figsize=(14,4.5),layout='constrained',squeeze=False,sharey=True)
    for ax,si in zip(axes[0],meta['scenario_indices']):
        for regime,color in zip(REGIMES,CASE_COLORS):
            group=sorted([r for r in summary if r['scenario']==SCENARIOS[si].name and r['regime']==regime
                and r['method']=='sumpe_estimated'],key=lambda r:r['n_observations'])
            ax.plot([r['n_observations'] for r in group],[np.nan if r['mae'] is None else r['mae'] for r in group],
                'o-',ms=3,lw=1.3,color=color,label=NAMES[regime])
        ax.set(title=f'H/G means {SCENARIOS[si].mu_h:.2f}/{SCENARIOS[si].mu_g:.2f}',xlabel='Observations',ylabel='SuMPE MAE',ylim=(0,None));ax.grid(alpha=.17)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=3)
    f2=save(fig,'02_markov_mae_over_observations',
        'Figure 2. SuMPE MAE relative to the stationary marginal target, conditional on successful estimates. '
        'Each checkpoint has 20 attempted independent histories per case. The control and AR(1) results are reused from the original run.')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');acf_rows=[]
    for ax,key,title in zip(axes,['noise','labels'],['Latent observation noise','Attack actions']):
        for regime,color in zip(REGIMES,CASE_COLORS):
            curves=[]
            for history in range(trials):
                a=load(0,history,regime)
                curves.append([autocorrelation(a[key],lag) for lag in range(21)])
            means=np.array(curves,dtype=float).mean(axis=0)
            ax.plot(range(21),means,'o-',ms=3,label=NAMES[regime],color=color)
            acf_rows.extend(dict(case=regime,component=key,lag=lag,mean_sample_acf=float(value)) for lag,value in enumerate(means))
        ax.set(title=title,xlabel='Lag',ylabel='Mean sample ACF',ylim=(-.1,1.03));ax.grid(alpha=.17)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=3)
    f3=save(fig,'03_markov_dependence_location',
        'Figure 3. Mean sample ACF over the 20 current-gap histories. AR(1) dependence is in trust noise; '
        'Markov dependence is in labels. Both latent models have lag-one parameter 0.8, but this does not match their observed trust correlations or effective sample sizes.')
    write_csv(output/'dependence_diagnostics.csv',acf_rows)
    final=[r for r in summary if r['n_observations']==n]
    final_table=[]
    for r in final:
        if r['method'] not in MAIN:continue
        final_table.append({'H/G case':r['scenario'],'Case':NAMES[r['regime']],'Method':LABEL[r['method']],
            'Mean':r['estimated_rate_mean'],'Bias':r['signed_bias'],'MAE':r['mae'],'SD':r['estimated_rate_sd'],
            'Success / attempted':f"{int(r['successful'])}/{int(r['attempted'])}"})
    focus=[]
    for regime in REGIMES:
        r=next(r for r in final if r['scenario']=='current_gap' and r['regime']==regime and r['method']=='sumpe_estimated')
        focus.append({'Case':NAMES[regime],'SuMPE mean':r['estimated_rate_mean'],'MAE':r['mae'],
            'SD':r['estimated_rate_sd'],'Success / attempted':f"{int(r['successful'])}/{int(r['attempted'])}"})
    covtable=[{'H/G case':r['scenario'],'Observations':int(r['n_observations']),
        'Covered / attempted':f"{r['covered']}/{r['independent_histories']}",
        'Old iid-DKW diagnostic coverage':f"{100*r['empirical_coverage']:.1f}%"} for r in coverage]
    failures=csv_rows(output/'estimation_failures.csv')
    statuses={status:sum(r['status']==status for r in failures) for status in sorted({r['status'] for r in failures})}
    ranges=sorted({int(r['n_observations']) for r in failures})
    fail_note=f"{len(failures)} of {len(csv_rows(output/'rate_estimates.csv')):,} new checkpoint estimates failed; statuses: {statuses}. Failure checkpoints: {ranges}."
    body=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Week 6: Markov attack labels</title><style>
body{{font:16px/1.65 system-ui,sans-serif;background:#f4f6f7;color:#243443;margin:0}}main{{max-width:1100px;padding:32px;margin:28px auto;background:white}}h1,h2{{font-family:Georgia,serif}}h2{{margin-top:36px}}img{{width:100%;height:auto}}figure{{margin:25px 0}}figcaption{{font-size:14px;color:#485965}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf2f5}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{main{{margin:0;padding:18px}}}}</style></head><body><main>
<h1>Week 6 extension: dependence in attack actions</h1><p>This separate experiment adds persistent attack labels to the original Week 6 study. The original run is retained; its independent control and AR(1) results are reused for comparison.</p>
<h2>1. What changes?</h2><p>Attack state A(t) follows a two-state Markov chain with P(attack next | attack now)=0.9 and P(attack next | no attack now)=0.1. It starts with A(1)~Bernoulli(0.5). The stationary marginal attack probability is 0.5 at every time, since 0.5×0.9+0.5×0.1=0.5. Conditional attack probabilities depend on the previous label; they are not the estimation target.</p>
<p>The target is the cumulative average of the unconditional marginal probabilities, hence 0.5 at every prefix. We also record the conditional transition probability and realized attack fraction separately. Observation noise stays independent N(0,1); alpha(t)=clip(mu(A(t))+0.14 epsilon(t),0,1). Reference H and labeled calibration H/G remain independent of evaluation. H/G means are 0.63/0.52, 0.70/0.30 and 0.80/0.30, unchanged from the original run.</p>
<p>There are {trials} independent paired blocks per distribution pair and {n:,} observations per history. Calibration samples contain {meta['configuration']['calibration_size']:,} observations per class. The Markov case uses the same reference, calibration, uniform stream and independent noise as its existing iid control; label sequences differ because uniforms are passed through the Markov recurrence. Blocks, not prefixes or paired cases, are the independent replications.</p>
<p>All four frozen estimators are unchanged. Estimated SuMPE, histogram MLE and calibrated CDF use labeled H/G calibration; original MPE uses only F and reference H. No estimator receives labels, transition probabilities or true rates. The histogram likelihood is a marginal/composite comparator under dependence, not the Markov joint likelihood.</p>
<h2>2. Current-gap results</h2><p>At {n:,} observations, target 0.5:</p>{table(focus)}
<p>In this setting, persistent attack actions increase SuMPE error and variability relative to the independent control. AR(1) noise has a larger effect here. That ordering is not universal: the mechanisms respond differently to H/G separation, as Figure 2 and the full table show. Their common latent lag-one parameter 0.8 does not make their observed dependence strengths equal.</p>{f2}
<p>{html.escape(fail_note)} Failed outputs remain missing and are included in the denominators; no fallback is inserted. Final per-method successes appear in the appendix table. Means and errors are conditional on success. Twenty histories support an initial comparison, not strong tail claims.</p>
<h2>3. Uncertainty</h2><p>No primary single-history confidence set is claimed for dependent Markov labels. The old iid-DKW calculation is saved only as a diagnostic and tested on {meta['configuration']['coverage_trials']} fresh independent validation blocks per distribution pair. Its coverage is:</p>{table(covtable)}
<p>For the current-gap case this diagnostic covers 199/200 histories at each checkpoint. Under wider separation it undercovers, including 145/200 (72.5%) at n=100 in the 0.80/0.30 case. High measured coverage in one setting does not restore the missing independence assumption or provide a general 95% guarantee. Monte Carlo binomial intervals in the CSV describe uncertainty about coverage, not an individual agent's rate.</p>
<h2>4. Where is the dependence?</h2>{f3}<p>The two dependence models preserve the same one-observation mixture law F=0.5H+0.5G. Their joint distributions differ. This isolates two plausible mechanisms without assuming the estimator's i.i.d. guarantees survive either one. Changing rate and dependence together remain untested.</p>
<details><summary><b>Appendix: history 0 and all final results</b></summary>{f1}{table(final_table)}</details>
<h2>Reproduction</h2><p>The Markov extension took {meta['elapsed_seconds']:.1f} seconds, excluding report generation and audits. Its raw arrays, all checkpoint estimates, failures, summaries and coverage records are separate from the original dataset. To audit saved results: <code>python3 markov_attack_experiment.py --validate</code>. To regenerate this report: <code>python3 markov_attack_report.py</code>. A new inference run requires a fresh output directory.</p>
<p>Stationarity reference: <a href="https://www.stat.berkeley.edu/users/aldous/RWG/Book_Ralph/Ch2.S1.html">Aldous and Fill, Reversible Markov Chains, Chapter 2</a>. The specific transition model and experiment design are proposed extensions, not additional requirements attributed to the professor.</p>
<p><a href="../Week6_Time_Average_Estimation_Report.html">Original Week 6 report</a></p></main></body></html>'''
    path=report_dir/'Week6_Markov_Attack_Labels_Report.html';path.write_text(body)
    manifest=dict(generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),figures=paths,
        inputs_sha256={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in
            ['metadata.json','rate_estimates.csv','comparison_summary.csv','coverage_validation.csv']})
    (report_dir/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(path)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'visualization/markov_attack_labels')
    p.add_argument('--report-dir',type=Path,default=ROOT/'document/markov_attack_labels')
    a=p.parse_args();generate(a.output_dir,a.report_dir)
