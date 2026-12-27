"""Generate Week 6 figures and an English report from saved results only."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'week6-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'week6-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rate_estimation_setup import REGIMES, autocorrelation

ROOT=Path(__file__).resolve().parents[1]
MAIN=('sumpe_estimated','histogram_mle','cdf_calibrated')
LABEL={'sumpe_estimated':'Estimated SuMPE','histogram_mle':'Histogram MLE',
       'cdf_calibrated':'Calibrated CDF','original_mpe':'Original MPE'}
COLORS={'sumpe_estimated':'#7853a4','histogram_mle':'#3268a8','cdf_calibrated':'#cb7831'}
REGIME={'fixed_iid':'Fixed rate, independent','varying_independent':'Changing rate, independent',
        'fixed_ar1':'Fixed rate, AR(1) observations'}
NUMERIC={'n_observations','history','scenario_index','p_t','target_pbar','realized_rate',
    'attack_rate_estimate','signed_error','absolute_error','rate_ci_low','rate_ci_high',
    'diagnostic_iid_low','diagnostic_iid_high'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path',
    'svg.hashsalt':'week6-time-average','figure.facecolor':'white'})


def csv_rows(path, numeric=None):
    with Path(path).open() as stream:
        rows=list(csv.DictReader(stream))
    if numeric is not None:
        for r in rows:
            for k in numeric:
                if k in r:r[k]=float(r[k]) if r[k] else None
    return rows


def write_csv(path,rows):
    rows=list(rows)
    with Path(path).open('w',newline='') as stream:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def fmt(x, digits=4):
    return 'Unavailable' if x is None else f'{x:.{digits}f}'


def generate_report(output, report_dir):
    output,report_dir=Path(output).resolve(),Path(report_dir).resolve()
    meta=json.loads((output/'metadata.json').read_text())
    if meta['status']!='complete':raise ValueError('Experiment is not complete')
    report_dir.mkdir(parents=True,exist_ok=True)
    viz=output.parent
    figures=viz/('smoke_figures' if meta['run_type']=='smoke_test' else 'figures')
    figures.mkdir(exist_ok=True)
    raw=csv_rows(output/'rate_estimates.csv',NUMERIC)
    summary=csv_rows(output/'rate_summary.csv')
    for r in summary:
        for k,v in list(r.items()):
            if k not in ('scenario','regime','method','uncertainty_meaning','conditioning'):
                r[k]=float(v) if v else None
    coverage=csv_rows(output/'coverage_validation.csv',{'n_observations','empirical_coverage','mean_width'})
    scenarios=meta['scenarios']; horizon=meta['configuration']['observations']
    trials=meta['configuration']['trials'];rho=meta['configuration']['rho']
    paths=[]
    def save(fig,name,caption):
        fig.savefig(figures/(name+'.png'),dpi=170,bbox_inches='tight')
        fig.savefig(figures/(name+'.svg'),bbox_inches='tight',metadata={'Date':None})
        plt.close(fig)
        payload=base64.b64encode((figures/(name+'.svg')).read_bytes()).decode()
        paths.append(name)
        return f'<figure><img src="data:image/svg+xml;base64,{payload}" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>'
    def grid(ax):
        ax.grid(alpha=.17);ax.set_axisbelow(True)
    def table(rows):
        keys=list(rows[0])
        head='<tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'
        cells=[]
        for r in rows:
            cells.append('<tr>'+''.join('<td>'+html.escape(fmt(r[k]) if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>')
        return '<div class="scroll"><table><thead>'+head+'</thead><tbody>'+''.join(cells)+'</tbody></table></div>'

    # One prespecified current-gap history. Inference sees prefixes, not p_t.
    arrays=np.load(output/'histories/s0_h0.npz')
    fig,axes=plt.subplots(3,1,figsize=(12,11),layout='constrained',sharex=True)
    timeline=[]
    for ax,regime in zip(axes,REGIMES):
        t=np.arange(1,horizon+1)
        ax.step(t,arrays[regime+'__p_t'],where='post',color='#777777',lw=1,label='Instantaneous p(t)')
        ax.plot(t,arrays[regime+'__target_pbar'],color='#126852',lw=2.2,label='Target: cumulative mean pbar')
        ax.plot(t,arrays[regime+'__realized_rate'],color='black',ls=':',alpha=.65,lw=1,label='Realized attack fraction')
        for method in MAIN:
            group=sorted([r for r in raw if r['scenario']=='current_gap' and r['regime']==regime
                and r['history']==0 and r['method']==method],key=lambda r:r['n_observations'])
            ax.plot([r['n_observations'] for r in group],
                [np.nan if r['attack_rate_estimate'] is None else r['attack_rate_estimate'] for r in group],
                'o-',ms=3,lw=1.3,color=COLORS[method],label=LABEL[method])
            if method=='cdf_calibrated' and group[0]['rate_ci_guarantee']=='True':
                ax.fill_between([r['n_observations'] for r in group],
                    [np.nan if r['rate_ci_low'] is None else r['rate_ci_low'] for r in group],
                    [np.nan if r['rate_ci_high'] is None else r['rate_ci_high'] for r in group],
                    alpha=.12,color='#126852',label='External pointwise 95% set')
            for r in group:
                timeline.append({k:r[k] for k in ('regime','n_observations','method','p_t','target_pbar',
                    'realized_rate','attack_rate_estimate','rate_ci_low','rate_ci_high','rate_ci_status','status')})
        if regime=='fixed_ar1' and rho>0:
            ax.text(.99,.03,'No validated single-history interval under dependence',transform=ax.transAxes,
                ha='right',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        ax.set(title=REGIME[regime],ylabel='Attack rate',ylim=(-.03,1.03),xlim=(1,horizon));grid(ax)
    axes[-1].set_xlabel('Observations in the prefix')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=9)
    f1=save(fig,'01_target_and_estimate_paths',
        'Figure 1. Current-gap setup, history 0 in every case. The green line is the estimation target, not the instantaneous rate. '
        'Shading is an external fixed-checkpoint confidence set for independent observations only. Gaps are failures. '
        'All curves use the same preselected history index; estimates are not inserted at zero observations.')
    write_csv(output/'history0_checkpoint_examples.csv',timeline)

    fig,axes=plt.subplots(len(scenarios),3,figsize=(14,3.3*len(scenarios)+.8),layout='constrained',squeeze=False,sharey='row')
    for si,s in enumerate(scenarios):
        for ri,regime in enumerate(REGIMES):
            ax=axes[si,ri]
            for method in MAIN:
                group=sorted([r for r in summary if r['scenario']==s['name'] and r['regime']==regime and r['method']==method],key=lambda r:r['n_observations'])
                ax.plot([r['n_observations'] for r in group],[np.nan if r['mae'] is None else r['mae'] for r in group],
                    'o-',ms=2.5,lw=1.2,color=COLORS[method],label=LABEL[method])
            ax.set(title=f"H/G: {s['mu_h']:.2f}/{s['mu_g']:.2f}\n{REGIME[regime]}",
                xlabel='Observations',ylabel='MAE relative to pbar',ylim=(0,None));grid(ax)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=3)
    f2=save(fig,'02_error_over_observations',
        'Figure 2. Mean absolute error against the cumulative generating target, not p(t) or the realized attack fraction. '
        'Every point summarizes independent histories at that checkpoint, conditional on estimator success; failures are retained in the tables.')

    final=[r for r in summary if r['n_observations']==horizon]
    fig,axes=plt.subplots(1,len(scenarios),figsize=(5*len(scenarios),4.7),layout='constrained',squeeze=False,sharey=True)
    for ax,s in zip(axes[0],scenarios):
        for mi,method in enumerate(MAIN):
            group=[next(r for r in final if r['scenario']==s['name'] and r['regime']==regime and r['method']==method) for regime in REGIMES]
            ax.errorbar(np.arange(3)+(mi-1)*.14,
                [np.nan if r['estimated_rate_mean'] is None else r['estimated_rate_mean'] for r in group],
                yerr=[np.nan if r['estimated_rate_sd'] is None else r['estimated_rate_sd'] for r in group],
                fmt='o',capsize=3,color=COLORS[method],label=LABEL[method])
        targets=[next(r['target_pbar'] for r in final if r['scenario']==s['name'] and r['regime']==regime) for regime in REGIMES]
        ax.plot(range(3),targets,'k--',label='Target pbar')
        ax.set(xticks=range(3),xticklabels=['Fixed iid','Changing\nindependent','Fixed AR(1)'],
            title=f"H/G: {s['mu_h']:.2f}/{s['mu_g']:.2f}",ylabel='Final mean estimate +/- SD');grid(ax)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=4,fontsize=9)
    f3=save(fig,'03_final_estimates',
        'Figure 3. Final means and between-history SD, not confidence intervals for pbar. '
        'The changing-rate case is independent but NOT identically distributed. Final generating targets are matched across cases.')

    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    lags=np.arange(min(31,horizon))
    for regime,color in [('fixed_iid','#3268a8'),('fixed_ar1','#7853a4')]:
        for ax,key in zip(axes,['noise','mixture']):
            ax.plot(lags,[autocorrelation(arrays[regime+'__'+key],int(lag)) for lag in lags],
                'o-',ms=2.5,color=color,label=REGIME[regime])
    axes[0].plot(lags,rho**lags,'k:',label='AR(1) population noise ACF')
    axes[1].plot(lags,[autocorrelation(arrays['fixed_iid__labels'],int(lag)) for lag in lags],
        color='#888888',ls=':',label='Attack labels (identical in both cases)')
    for ax,title in zip(axes,['Latent observation noise','Observed trust values']):
        ax.axhline(0,color='black',lw=.7);ax.set(title=title,xlabel='Lag',ylabel='Sample autocorrelation');grid(ax);ax.legend(fontsize=8)
    f4=save(fig,'04_dependence_check',
        'Figure 4. Dependence check for current-gap history 0. AR(1) noise has population correlation rho^lag; '
        'trust-value correlation is different because labels and clipping also affect observations. '
        'Attack labels are independent and are exactly matched between these two cases. '
        'The changing-rate case is excluded: a changing mean can create a misleading sample ACF even with independent observations.')

    counts=sorted({int(r['n_observations']) for r in coverage})
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    matrix_rows=[(s['name'],regime) for s in scenarios for regime in REGIMES]
    for ax,kind,title in zip(axes,['primary','iid_diagnostic'],
            ['Primary set: guarantee only with independence','Week 5 iid-DKW: diagnostic outside iid']):
        matrix=np.array([[next(r['empirical_coverage'] for r in coverage if r['scenario']==s and r['regime']==regime
            and r['interval_kind']==kind and r['n_observations']==n) for n in counts] for s,regime in matrix_rows],dtype=float)
        cmap=plt.get_cmap('YlGn').copy();cmap.set_bad('#eeeeee')
        im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap=cmap,aspect='auto')
        ax.set(title=title,xticks=range(len(counts)),xticklabels=counts,xlabel='Observations',
            yticks=range(len(matrix_rows)),yticklabels=[f'{s} / {regime}' for s,regime in matrix_rows])
        for i in range(len(matrix_rows)):
            for j in range(len(counts)):
                value=matrix[i,j]
                ax.text(j,i,'Not available' if np.isnan(value) else f'{100*value:.1f}%',ha='center',va='center',
                    fontsize=8,color='white' if value>.8 else 'black')
        fig.colorbar(im,ax=ax,shrink=.8)
    f5=save(fig,'05_uncertainty_coverage',
        'Figure 5. Separate validation histories. Primary confidence sets use a finite-grid Hoeffding bound for evaluation '
        'and DKW bounds for independent calibration. No such set is supplied for dependent observations. '
        'The old iid-DKW construction is evaluated as a diagnostic; a measured coverage percentage is not a new guarantee. '
        'Prefixes and paired cases are not pooled as independent replications.')

    # A legible current-gap extract for the four-page PDF; full coverage stays above.
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    short_names=['Independent','Changing rate','AR(1) noise']
    for ax,kind,title in zip(axes,['primary','iid_diagnostic'],['Primary confidence set','Old iid-DKW diagnostic']):
        matrix=np.array([[next(r['empirical_coverage'] for r in coverage if r['scenario']=='current_gap'
            and r['regime']==regime and r['interval_kind']==kind and r['n_observations']==count)
            for count in counts] for regime in REGIMES],dtype=float)
        cmap=plt.get_cmap('YlGn').copy();cmap.set_bad('#eeeeee')
        ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap=cmap,aspect='auto')
        ax.set(title=title,xticks=range(len(counts)),xticklabels=counts,xlabel='Observations',
            yticks=range(3),yticklabels=short_names)
        ax.tick_params(labelsize=12)
        for i in range(3):
            for j in range(len(counts)):
                value=matrix[i,j]
                ax.text(j,i,'Unavailable' if np.isnan(value) else f'{100*value:.1f}%',
                    ha='center',va='center',fontsize=12,color='white' if value>.8 else 'black')
    save(fig,'06_meeting_coverage_current_gap','Current-gap coverage extract for the meeting brief; 200 independent validation blocks per cell.')

    final_table=[]
    for r in final:
        if r['method'] not in MAIN:continue
        final_table.append({'H/G means':next(f"{s['mu_h']:.2f}/{s['mu_g']:.2f}" for s in scenarios if s['name']==r['scenario']),
            'Case':REGIME[r['regime']],'Method':LABEL[r['method']],'Target pbar':r['target_pbar'],
            'Mean estimate':r['estimated_rate_mean'],'Bias':r['signed_bias'],'SD':r['estimated_rate_sd'],
            'MAE':r['mae'],'Successful / attempted':f"{int(r['successful'])}/{int(r['attempted'])}",
            'Approx. 95% mean-output CI':f"[{fmt(r['mean_output_ci_low'])}, {fmt(r['mean_output_ci_high'])}]"})
    write_csv(output/'final_results.csv',final_table)
    # One table per case at the final checkpoint; never substitute a comparator for a failure.
    individual=[]
    for r in raw:
        if r['scenario']=='current_gap' and r['history']==0 and r['n_observations']==horizon and r['method'] in MAIN:
            individual.append({'Case':REGIME[r['regime']],'Method':LABEL[r['method']],
                'Target pbar':r['target_pbar'],'Realized attack fraction':r['realized_rate'],
                'Estimate':'Failed' if r['attack_rate_estimate'] is None else r['attack_rate_estimate'],
                'External set':f"[{fmt(r['rate_ci_low'])}, {fmt(r['rate_ci_high'])}]" if r['rate_ci_status']=='ok' else r['rate_ci_status']})
    write_csv(output/'individual_history0_final.csv',individual)
    focus={regime:next(r for r in final if r['scenario']=='current_gap' and r['regime']==regime and r['method']=='sumpe_estimated') for regime in REGIMES}
    focus_table=[{'Case':REGIME[regime],'Target':r['target_pbar'],
        'SuMPE mean':r['estimated_rate_mean'],'MAE':r['mae'],'SD':r['estimated_rate_sd'],
        'Successful / attempted':f"{int(r['successful'])}/{int(r['attempted'])}"}
        for regime,r in focus.items()]
    baseline,dependent=focus['fixed_iid'],focus['fixed_ar1']
    interpretation=(f"The mean alone does not describe precision. In the current-gap case, SuMPE's MAE is "
        f"{fmt(dependent['mae'])} with AR(1) observations versus {fmt(baseline['mae'])} in the independent control; "
        f"its SD is {fmt(dependent['estimated_rate_sd'])} versus {fmt(baseline['estimated_rate_sd'])}. "
        "These are observed differences for this dependence model, not a general result for every dependent process.")
    diagnostic=[r for r in coverage if r['scenario']=='current_gap' and r['regime']=='fixed_ar1' and r['interval_kind']=='iid_diagnostic']
    diagnostic_text='; '.join(f"n={int(r['n_observations']):,}: {100*r['empirical_coverage']:.1f}% ({r['covered']}/{r['independent_histories']})" for r in diagnostic)
    status_note='This is a small smoke test, not the 20-history main experiment.' if meta['run_type']=='smoke_test' else ''
    body=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Week 6: Time-average attack-rate estimation</title><style>
body{{font:16px/1.65 system-ui,sans-serif;color:#243443;background:#f4f6f7;margin:0}}main{{max-width:1160px;margin:30px auto;background:white;padding:36px;border:1px solid #dbe2e6}}h1,h2{{font-family:Georgia,serif}}h2{{margin-top:45px;border-bottom:1px solid #ddd;padding-bottom:8px}}img{{width:100%;height:auto}}figure{{margin:24px 0}}figcaption,.note{{font-size:14px;color:#485965}}.note{{background:#eef4f7;padding:15px}}.formula{{font:20px Georgia,serif;padding:18px;background:#f3f6f8;text-align:center}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{padding:9px;border-bottom:1px solid #dce4e8;text-align:right;white-space:nowrap}}th{{background:#edf2f5}}td:first-child,th:first-child{{text-align:left}}a{{color:#236999}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{main{{padding:18px;margin:0}}}}@media print{{main{{border:0;margin:0;padding:0}}figure{{break-inside:avoid}}}}</style></head><body><main>
<h1>Week 6: Estimating the average attack rate</h1><p>Changing probabilities and dependent observations, tested separately from the allocation game.</p><p>{status_note}</p>
<div class="note"><b>Three findings.</b> When the attack probability changes, these pooled estimators target the cumulative average pbar(n), not the current p(t). With correlated trust noise, SuMPE's final mean stays close to 0.5, but MAE rises from {fmt(baseline['mae'])} to {fmt(dependent['mae'])} and SD from {fmt(baseline['estimated_rate_sd'])} to {fmt(dependent['estimated_rate_sd'])}. The old i.i.d. confidence set undercovers at some checkpoints; no validated single-history confidence set is supplied for the dependent case.</div>
<h2>1. Question and target</h2><p>Week 5 tested fixed attack probabilities with i.i.d. observations. Here the target at each checkpoint is the average of the generating probabilities used so far:</p>
<div class="formula">pbar(n) = (p₁ + … + pₙ) / n</div><p>This differs from both the instantaneous p(t) and the realized attack fraction Abar(n) = sum(Aₜ)/n. The realized fraction is recorded as a diagnostic, not used as the error target. Each history represents one agent, not the full game.</p>
<h2>2. Three controlled cases</h2><ul><li><b>Fixed rate, independent:</b> a fresh control using the Week 5 observation laws and estimators. Its fixed probability matches the changing schedule's final average (0.5 for the default horizon).</li><li><b>Changing rate, independent:</b> p(t) is 0.8, then 0.2, then 0.5 over three nearly equal phases. Attack indicators and Gaussian noise remain independent. Samples are independent but not identically distributed.</li><li><b>Fixed rate, dependent observations:</b> labels stay independent Bernoulli(p). Gaussian trust noise follows Z₁~N(0,1), Zₜ={rho}Zₜ₋₁+sqrt(1−{rho}²)εₜ. This stationary initialization preserves the marginal N(0,1) noise law. Observations are clip(μ₍Aₜ₎+0.14Zₜ,0,1).</li></ul>
<p>The AR(1) choice is a proposed first dependence model, not a specification from the professor. It tests correlated observations, not persistent attack labels. The three H/G mean pairs remain 0.63/0.52, 0.70/0.30, and 0.80/0.30 in the main run. The dependence model does not widen the trust gap.</p>
<p>There are {trials} independent history blocks per distribution pair, with fresh reference H and labeled calibration H/G, each of size {meta['configuration']['calibration_size']:,}. Within a block, cases share calibration, label uniforms, and noise innovations for a paired comparison. The fixed-independent and dependent cases have exactly the same attack labels. Thus {meta['case_histories']} case-histories come from {meta['independent_main_blocks']} independent blocks, not {meta['case_histories']} independent replications.</p>
<p>Estimated SuMPE, histogram MLE, and calibrated CDF use labeled H/G calibration. Original MPE uses only F and reference H and is retained in the full CSV, not the primary figures. No method receives true probabilities or evaluation labels. Histogram MLE under dependence is a marginal/composite-likelihood comparator, not a fitted joint time-series likelihood. No oracle, detection gate, fallback, or allocation is run.</p>
<h2>3. What is the estimator following?</h2>{f1}<p>All estimates use the complete observed prefix. They are evaluated against pbar(n), not as rolling estimates of the current p(t). The three phases are fixed in advance. A trend in sample ACF alone would not establish stochastic dependence in the changing-rate case.</p>
<h2>4. Results across histories</h2><p>Current-gap setup (H/G means 0.63/0.52), {horizon:,} observations per history:</p>{table(focus_table)}<p>{interpretation}</p><p>MAE is the average absolute error relative to the generating target; SD describes variation in estimates across histories. These summaries are conditional on successful estimates. In the main run, all methods succeed in all {trials} histories per final cell; earlier failures remain in the saved CSV and are not replaced. With {trials} histories per cell, tail behavior remains poorly determined.</p>
<h2>5. Uncertainty and its limits</h2><p>For both independent cases, an external fixed-grid confidence set is constructed using Hoeffding's bound for independent bounded indicators. Identical distributions are not required. DKW bounds are used only for the two i.i.d. calibration samples. This construction targets pbar(n), with at least 95% coverage at each fixed checkpoint under the stated assumptions. It is not a native SuMPE interval or an anytime-valid band.</p>
<p>For dependent observations, that proof no longer applies. The primary single-history interval is deliberately left unavailable. The Week 5 iid-DKW set is retained separately as a diagnostic, without importing its 95% guarantee into either the non-i.i.d. or dependent case. Coverage is checked on {meta['configuration']['coverage_trials']} new independent history blocks per distribution pair, separately at each checkpoint and case. The exact binomial intervals in the CSV quantify Monte Carlo uncertainty about coverage, not uncertainty about an agent's rate.</p>{f5}
<p>For current-gap AR(1) observations, the old iid-DKW diagnostic has observed coverage {diagnostic_text}. Its low early-sample coverage shows why the iid guarantee must not be carried over. Higher measured coverage at a later checkpoint does not validate it for every n or dependence model.</p><p>A Student-t interval for mean estimator output across independent histories is different again: it does not target one history's true pbar and does not remove bias. SuMPE's i.i.d. theory is not established for either extension; fitting its acceptance on the evaluation prefix remains an additional caveat inherited from Week 5.</p>
<h2>6. What this establishes</h2><p>The independent changing-rate case estimates a cumulative average rather than tracking abrupt changes in p(t). Dependence can leave the aggregate mean near its target while making individual histories considerably less accurate. Uncertainty needs a dependence-aware justification before a 95% claim can be made.</p><p>This first dataset contains three cases. A <a href="markov_attack_labels/Week6_Markov_Attack_Labels_Report.html">separate Markov-label extension</a> tests persistence in attacker actions with independent noise; it does not replace this run. Combined changing-rate/dependent cases, detection and allocation are outside the present study.</p>
<details><summary><b>Appendix: all methods, distribution pairs and technical checks</b></summary>
<h2>A. Full results</h2><p>Error bars in Figure 3 show SD, not a confidence interval for the target. Mean-output intervals in the table describe averages across independent histories, conditional on success.</p>{f3}{table(final_table)}{f2}<h3>One history, not an average</h3>{table(individual)}
<h2>B. Dependence mechanism</h2>{f4}<p>Correlation comes from the observation noise. Given an attack state, the marginal trust distribution is still H or G, so calibration continues to match. The latent correlation parameter is not the observed trust ACF or an empirically estimated effective sample size. The results test this specified observation process only.</p>
<h2>C. Reproducibility</h2><p>The validator uses small numerical tolerances for floating-point replay while keeping labels, probability schedules, counts and statuses exact. Historical execution metadata and the execution-time validator are retained. See <code>VALIDATION_REPORT.md</code> for the change record; the original experiment was not rerun.</p>
<p>Saved outputs include individual checkpoint estimates, complete failure records, summaries, paired-block sampling provenance, raw per-block NPZ arrays, and held-out coverage checks. Runtime: {meta['elapsed_seconds']:.1f} seconds. Report generation reads these files and does not rerun inference.</p>
<p>From <code>week 6/code</code>: <code>python3 rate_estimation_experiment.py</code>. For figures/report only: <code>python3 rate_estimation_report.py</code>. Existing result folders are never overwritten.</p>
<p>Sources: <a href="https://proceedings.mlr.press/v202/zhu23c.html">Zhu et al. (2023), SuMPE</a>; <a href="https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf">Hoeffding (1963), independent bounded sums</a>; <a href="https://online.stat.psu.edu/stat510/Lesson01">Penn State STAT 510, stationary AR(1)</a>. The finite-grid uncertainty construction is derived for this experiment in <code>Week6_Experimental_Protocol.md</code>.</p>
</details></main></body></html>'''
    path=report_dir/'Week6_Time_Average_Estimation_Report.html'
    path.write_text(body,encoding='utf-8')
    manifest=dict(run_type=meta['run_type'],figures=paths,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs_sha256={name:hashlib.sha256((output/name).read_bytes()).hexdigest()
            for name in ['metadata.json','rate_estimates.csv','rate_summary.csv','coverage_validation.csv']})
    (report_dir/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Report: {path}',flush=True)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'visualization/time_average_estimation')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'document')
    a=parser.parse_args();generate_report(a.output_dir,a.report_dir)
