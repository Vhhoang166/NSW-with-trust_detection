"""Generate Week 5 figures and an English HTML report from saved results only."""
from __future__ import annotations
import argparse
import base64
import csv
import html
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'week5-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'week5-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from rate_estimation import SCENARIOS, RATES, clipped_moments
from rate_estimation_experiment import write_csv

ROOT=Path(__file__).resolve().parents[1]
MAIN=('original_mpe','sumpe_estimated','histogram_mle','cdf_calibrated')
LABELS={'original_mpe':'Original TIcE-MPE','sumpe_estimated':'Estimated SuMPE-TIcE',
        'histogram_mle':'Calibrated histogram MLE','cdf_calibrated':'Calibrated CDF',
        'sumpe_oracle':'Oracle SuMPE (diagnostic only)'}
COLORS={'original_mpe':'#c88235','sumpe_estimated':'#8563a9',
        'histogram_mle':'#356baf','cdf_calibrated':'#118678','sumpe_oracle':'#b44855'}
CASE_LABELS={'current_gap':'Current: 0.63 / 0.52','separated_070':'Separated: 0.70 / 0.30',
             'separated_080':'Separated: 0.80 / 0.30'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','axes.titlepad':12,
    'svg.fonttype':'path','svg.hashsalt':'week5-rate-estimation',
    'figure.facecolor':'white','savefig.facecolor':'white'})


def fmt(value,digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def generate_report(output,report_dir):
    output,report_dir=Path(output).resolve(),Path(report_dir).resolve()
    report_dir.mkdir(parents=True,exist_ok=True)
    visualization_dir=report_dir.parent/'visualization'
    (visualization_dir/'figures').mkdir(parents=True,exist_ok=True)
    (visualization_dir/'tables').mkdir(exist_ok=True)
    data=json.loads((output/'report_data.json').read_text())
    meta,summary,coverage=data['metadata'],data['summary'],data['coverage']
    assert meta['status']=='complete'
    with (output/'rate_estimates.csv').open() as stream:
        raw=list(csv.DictReader(stream))
    for row in raw:
        for key in ['true_rate','n_observations','history','attack_rate_estimate',
                    'rate_ci_low','rate_ci_high','absolute_error','c_hat','n_retained']:
            if key in row:row[key]=float(row[key]) if row[key] else None
    max_n=meta['configuration']['max_observations'];trials=meta['configuration']['trials']
    figs=[];tables=[]

    def figure(fig,name,caption):
        fig.savefig(visualization_dir/'figures'/f'{name}.svg',bbox_inches='tight',metadata={'Date':None})
        fig.savefig(visualization_dir/'figures'/f'{name}.png',dpi=170,bbox_inches='tight')
        plt.close(fig)
        payload=base64.b64encode((visualization_dir/'figures'/f'{name}.svg').read_bytes()).decode()
        number=len(figs)+1;figs.append(dict(name=name,caption=caption))
        return f'<figure id="figure-{number}"><img class="zoomable" loading="lazy" src="data:image/svg+xml;base64,{payload}" alt="Figure {number}: {html.escape(caption)}"><figcaption><b>Figure {number}.</b> {caption}</figcaption></figure>'

    def table(rows,name,caption,search=False):
        rows=list(rows);write_csv(visualization_dir/'tables'/f'{name}.csv',rows)
        tables.append(dict(name=name,rows=len(rows),caption=caption))
        if not rows:return '<p>No records.</p>'
        keys=list(rows[0]);payload=base64.b64encode((visualization_dir/'tables'/f'{name}.csv').read_bytes()).decode()
        markup='<table><thead><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in keys)+'</tr></thead><tbody>'
        for row in rows:
            cells=[]
            for k in keys:
                v=row.get(k)
                text=fmt(v,4) if isinstance(v,float) else ('—' if v is None else str(v))
                cells.append('<td>'+html.escape(text)+'</td>')
            markup+='<tr>'+''.join(cells)+'</tr>'
        markup+='</tbody></table>'
        searchbox='<input class="table-filter" placeholder="Filter table rows…" aria-label="Filter table">' if search else ''
        return f'<div class="table-block"><div class="table-heading"><b>Table {len(tables)}. {caption}</b><a download="{name}.csv" href="data:text/csv;base64,{payload}">Download CSV</a></div>{searchbox}<div class="table-scroll">{markup}</div></div>'

    def grid(ax):
        ax.grid(alpha=.16);ax.set_axisbelow(True)

    # 1: Actual reference/calibration observations and the theoretical laws.
    examples=np.load(output/'illustrative_histories.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    moments=[]
    for col,scenario in enumerate(SCENARIOS):
        x=np.linspace(.0001,.9999,800);p=.75
        h=np.exp(-.5*((x-scenario.mu_h)/scenario.sigma)**2)/(scenario.sigma*np.sqrt(2*np.pi))
        g=np.exp(-.5*((x-scenario.mu_g)/scenario.sigma)**2)/(scenario.sigma*np.sqrt(2*np.pi))
        ax=axes[0,col]
        ax.plot(x,h,label='H: no attack',color='#356baf')
        ax.plot(x,g,label='G: attack',color='#c88235')
        ax.plot(x,(1-p)*h+p*g,label='F: p=0.75',color='#118678',lw=2)
        ax.set(title=CASE_LABELS[scenario.name],xlabel='Trust observation',ylabel='Interior density',xlim=(0,1))
        ax.text(.03,.94,f'Latent Gaussian SD = {scenario.sigma:.2f}',transform=ax.transAxes,va='top',fontsize=9,
                bbox={'facecolor':'white','alpha':.9,'edgecolor':'none','pad':3})
        grid(ax)
        if col==0:ax.legend(fontsize=8)
        ax=axes[1,col]
        for kind,label,color in [('cal_h','H calibration','#356baf'),('cal_g','G calibration','#c88235'),('mixture','F, history 0','#118678')]:
            samples=examples[scenario.name+'__'+kind]
            ax.hist(samples,bins=np.linspace(0,1,41),density=True,histtype='step',lw=1.4,label=label,color=color)
        ax.set(xlabel='Trust observation',ylabel='Histogram density',title='Recorded independent samples; p=0.75',xlim=(0,1));grid(ax)
        if col==0:ax.legend(fontsize=8)
        for kind,mean in [('H',scenario.mu_h),('G',scenario.mu_g)]:
            actual_mean,actual_sd=clipped_moments(mean,scenario.sigma)
            moments.append({'Scenario':scenario.name,'Component':kind,'Gaussian mean parameter':mean,
                'Gaussian SD parameter':scenario.sigma,'Actual clipped mean':actual_mean,
                'Actual clipped SD':actual_sd,'Mass at 0':float(ndtr(-mean/scenario.sigma)),
                'Mass at 1':float(ndtr((mean-1)/scenario.sigma))})
    f1=figure(fig,'01_distributions','Top: model densities on (0,1). Clipping also creates atoms at 0 and 1, listed in Table 1; these are not continuous-density peaks. Bottom: independent calibration and evaluation histograms for the fixed illustrative history 0 at p=0.75. Mixtures are not forced to have two modes.')
    t_moments=table(moments,'01_distribution_parameters','Distribution parameters and actual moments after clipping')

    # 2: True rate -> average estimated rate, error bars are between-history SD.
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,scenario in zip(axes,SCENARIOS):
        for mi,method in enumerate(MAIN):
            group=sorted([r for r in summary if r['scenario']==scenario.name and r['method']==method and r['n_observations']==max_n],key=lambda r:r['true_rate'])
            x=np.array([r['true_rate'] for r in group]);y=np.array([r['estimated_rate_mean'] if r['estimated_rate_mean'] is not None else np.nan for r in group])
            sd=np.array([r['estimated_rate_sd'] if r['estimated_rate_sd'] is not None else np.nan for r in group])
            ax.errorbar(x+(mi-1.5)*.007,y,yerr=sd,fmt='o-',ms=3,lw=1.2,capsize=2,color=COLORS[method],label=LABELS[method])
        endpoint=next(r for r in summary if r['scenario']==scenario.name and r['method']=='sumpe_estimated' and r['true_rate']==1 and r['n_observations']==max_n)
        endpoint_label=f"SuMPE at p=1: {endpoint['successful']}/{endpoint['histories']} successful"
        if endpoint['successful']:
            ax.annotate(endpoint_label,xy=(1-.0035,endpoint['estimated_rate_mean']),
                xytext=(.08,.84),textcoords='axes fraction',fontsize=8,color=COLORS['sumpe_estimated'],
                arrowprops=dict(arrowstyle='->',color=COLORS['sumpe_estimated']),
                bbox=dict(facecolor='white',edgecolor='#ddd',alpha=.95,pad=3))
        else:
            ax.text(.08,.84,endpoint_label+'; no mean',transform=ax.transAxes,fontsize=8,
                color=COLORS['sumpe_estimated'],bbox=dict(facecolor='white',edgecolor='#ddd',alpha=.95,pad=3))
        ax.plot([0,1],[0,1],'k--',lw=1,label='True rate')
        ax.set(title=CASE_LABELS[scenario.name],xlabel='True attack rate p',ylabel='Mean estimated rate ± 1 SD',xlim=(-.035,1.035),ylim=(-.1,1.1));grid(ax)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=9)
    f2=figure(fig,'02_true_vs_estimated',f'Final calibration curves at n={max_n:,}. Points are means over successful histories only (up to {trials} attempted), conditional on estimator success; error bars are ±1 sample SD, NOT confidence intervals for one agent. At p=1, SuMPE success is 6/20, 0/20, 0/20 in panel order; the current-gap endpoint averages only six successes, not all 20 histories. Oracle results are excluded from this main comparison.')

    def final_table_row(r):
        return {'Scenario':r['scenario'],'True p':r['true_rate'],'Observations':r['n_observations'],
            'Estimator':LABELS[r['method']],'Mean estimate':r['estimated_rate_mean'],
            'Signed bias':r['signed_bias'],'MAE':r['mae'],'RMSE':r['rmse'],
            'Between-history SD':r['estimated_rate_sd'],
            '95% CI for mean OUTPUT':f"[{fmt(r['mean_estimate_ci95_low'])}, {fmt(r['mean_estimate_ci95_high'])}]",
            'Mean external single-history interval width':r['rate_interval_mean_width'],
            'Failures / attempted':f"{r['failures']} / {r['histories']}"}
    final_main=[final_table_row(r) for r in summary if r['n_observations']==max_n and r['method'] in MAIN]
    t_final=table(final_main,'02_final_rate_estimates',f'True rate to estimated rate at n={max_n:,}; means across {trials} histories',True)

    # 3: A single nested history, never treated as independent replicates.
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for rowindex,p in enumerate([.5,.75]):
        for col,scenario in enumerate(SCENARIOS):
            ax=axes[rowindex,col]
            for method in MAIN:
                group=sorted([r for r in raw if r['scenario']==scenario.name and r['true_rate']==p and r['history']==0 and r['method']==method],key=lambda r:r['n_observations'])
                x=np.array([r['n_observations'] for r in group]);y=np.array([r['attack_rate_estimate'] if r['attack_rate_estimate'] is not None else np.nan for r in group])
                ax.plot(x,y,'o-' if method in MAIN[:2] else '-',ms=2.5,lw=1.3,color=COLORS[method],label=LABELS[method])
                if method=='cdf_calibrated':
                    lo=np.array([r['rate_ci_low'] if r['rate_ci_low'] is not None else np.nan for r in group])
                    hi=np.array([r['rate_ci_high'] if r['rate_ci_high'] is not None else np.nan for r in group])
                    ax.fill_between(x,lo,hi,color=COLORS[method],alpha=.13,label='External 95% CDF-DKW set')
            ax.axhline(p,color='black',ls='--',lw=1.3,label='True p')
            ax.set(title=f'{CASE_LABELS[scenario.name]}; p={p}',xlabel='Observations in one history',ylabel='Estimated attack rate',ylim=(-.03,1.03),xlim=(40,max_n));grid(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=9)
    f3=figure(fig,'03_single_history_trajectories','One preselected history (history 0), not the best-performing trial. The true p is constant. Each point reuses the earlier observations and adds new ones. Shading is the external pointwise 95% CDF-DKW confidence set for p, not a SuMPE-specific interval and not an anytime-valid confidence sequence. Missing estimates are not filled or carried forward.')
    selected_n={k for k in [100,500,1000,max_n] if k<=max_n}
    single=[]
    for r in raw:
        if r['history']==0 and r['true_rate'] in [.5,.75] and r['n_observations'] in selected_n and r['method'] in MAIN:
            single.append({'Scenario':r['scenario'],'True p':r['true_rate'],'Observations':int(r['n_observations']),
                'History':0,'Estimator':LABELS[r['method']],'Estimate':r['attack_rate_estimate'],
                'Absolute error':r['absolute_error'],
                'External 95% interval for p':f"[{fmt(r['rate_ci_low'])}, {fmt(r['rate_ci_high'])}]",
                'Interval meaning':'CDF-DKW; one history p, not mean output; shared across methods',
                'Status':r['status']})
    t_single=table(single,'03_single_history_rates','Individual-history estimates and pointwise intervals at selected observation counts',True)

    # 4: Accuracy as samples accumulate, evaluated separately at each n.
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for ri,p in enumerate([.5,.75]):
        for col,scenario in enumerate(SCENARIOS):
            ax=axes[ri,col]
            for method in MAIN:
                group=sorted([r for r in summary if r['scenario']==scenario.name and r['true_rate']==p and r['method']==method],key=lambda r:r['n_observations'])
                ax.plot([r['n_observations'] for r in group],
                    [r['mae'] if r['mae'] is not None else np.nan for r in group],
                    'o-' if method in MAIN[:2] else '-',ms=2.5,lw=1.3,color=COLORS[method],label=LABELS[method])
            ax.set(title=f'{CASE_LABELS[scenario.name]}; p={p}',xlabel='Observations per history',ylabel='MAE across successful histories',ylim=(0,None));grid(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=2,fontsize=9)
    f4=figure(fig,'04_error_vs_observations',f'MAE at each observation count, calculated across the {trials} independent histories at that count. Prefixes at different n are dependent and are not pooled to inflate the trial count. Curves need not improve monotonically, and calibration size remains fixed.')

    # 5: Width of a single-history interval, not uncertainty of the mean output.
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    for ax,scenario in zip(axes,SCENARIOS):
        for p,color in [(.5,'#356baf'),(.75,'#118678')]:
            group=sorted([r for r in summary if r['scenario']==scenario.name and r['true_rate']==p and r['method']=='cdf_calibrated'],key=lambda r:r['n_observations'])
            ax.plot([r['n_observations'] for r in group],[r['rate_interval_mean_width'] for r in group],color=color,label=f'p={p}')
        ax.set(title=CASE_LABELS[scenario.name],xlabel='Observations per history',ylabel='Mean single-history interval width',ylim=(0,1.03));grid(ax);ax.legend()
    f5=figure(fig,'05_rate_interval_width','Width of the external pointwise 95% confidence set for one history, averaged across fresh independent histories. Smaller widths indicate greater precision. The interval includes uncertainty from finite labeled H/G calibration. Calibration size remains fixed at 4,000 per component, so increasing evaluation n alone does not remove all uncertainty.')

    # 6: Separate held-out Monte Carlo coverage check.
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    final_cov=[r for r in coverage if r['n_observations']==max_n]
    cov_matrix=np.array([[next(r['empirical_coverage'] for r in final_cov if r['scenario']==s.name and r['true_rate']==p) for p in RATES] for s in SCENARIOS])
    width_matrix=np.array([[next(r['mean_width'] for r in final_cov if r['scenario']==s.name and r['true_rate']==p) for p in RATES] for s in SCENARIOS])
    for ax,matrix,title,cmap,limits in [(axes[0],cov_matrix,'Empirical coverage of true p','YlGn',(.9,1)),(axes[1],width_matrix,'Mean interval width','Blues',(0,1))]:
        im=ax.imshow(matrix,vmin=limits[0],vmax=limits[1],cmap=cmap,aspect='auto')
        ax.set(xticks=range(len(RATES)),xticklabels=RATES,yticks=range(3),yticklabels=[CASE_LABELS[s.name] for s in SCENARIOS],xlabel='True p',title=title)
        for i in range(3):
            for j in range(len(RATES)):
                text=f'{100*matrix[i,j]:.1f}%' if ax is axes[0] else f'{matrix[i,j]:.3f}'
                ax.text(j,i,text,ha='center',va='center',fontsize=9,color='white' if (ax is axes[0] and matrix[i,j]>.975) or (ax is axes[1] and matrix[i,j]>.65) else '#203646')
        fig.colorbar(im,ax=ax,shrink=.8)
    f6=figure(fig,'06_interval_coverage',f'Independent coverage validation at n={max_n:,}, using {meta["configuration"]["coverage_trials"]} new histories per scenario/rate cell. The nominal target is at least 95%, not exactly 95%. High coverage can reflect conservatism; it must be read together with interval width. The adjacent table also gives exact binomial Monte Carlo intervals for the measured coverage.')
    cov_table=[{'Scenario':r['scenario'],'True p':r['true_rate'],'Observations':r['n_observations'],
        'Independent validation histories':r['independent_histories'],'Covered':r['covered'],
        'Empirical coverage':r['empirical_coverage'],
        '95% Monte Carlo CI for coverage':f"[{fmt(r['coverage_mc_ci95_low'],4)}, {fmt(r['coverage_mc_ci95_high'],4)}]",
        'Mean rate interval width':r['mean_width'],'Empty intervals':r['empty']} for r in coverage]
    t_coverage=table(cov_table,'04_interval_coverage_validation','Held-out interval coverage and exact binomial uncertainty',True)

    # 7: Oracle diagnostics are isolated from the main answer.
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    for ax,scenario in zip(axes,SCENARIOS):
        for method in ['original_mpe','sumpe_estimated','sumpe_oracle']:
            group=sorted([r for r in summary if r['scenario']==scenario.name and r['method']==method and r['n_observations']==max_n],key=lambda r:r['true_rate'])
            ax.plot([r['true_rate'] for r in group],[r['estimated_rate_mean'] if r['estimated_rate_mean'] is not None else np.nan for r in group],'o-',color=COLORS[method],label=LABELS[method],ms=4)
        ax.plot([0,1],[0,1],'k--',lw=1)
        ax.set(title=CASE_LABELS[scenario.name],xlabel='True p',ylabel='Mean estimate (successes only)',ylim=(-.03,1.03));grid(ax)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=9)
    f7=figure(fig,'07_oracle_diagnostic','Oracle acceptance is constructed using true p and the simulator laws. It is an upper-information diagnostic, not evidence that an estimator inferred an unknown rate. At p=1 its acceptance is identically zero, leaving no F samples; these failures remain missing and are not replaced with the known answer.')
    failure_groups={}
    for r in raw:
        if r['status']!='ok':
            key=(r['scenario'],r['true_rate'],r['method'],r['status'],r['error'])
            failure_groups[key]=failure_groups.get(key,0)+1
    failure_table=[{'Scenario':s,'True p':p,'Method':LABELS[m],'Status':status,'Failure reason':error,
                    'Failed checkpoint estimates':count} for (s,p,m,status,error),count in sorted(failure_groups.items())]
    t_failures=table(failure_table,'05_failure_reasons','All failure categories; counts are checkpoint estimates, not independent histories',True)
    t_oracle=table([final_table_row(r) for r in summary if r['n_observations']==max_n and r['method']=='sumpe_oracle'],
        '06_oracle_diagnostics','Oracle-only final results, excluded from the main comparison',True)
    t_all=table([final_table_row(r) for r in summary],'07_all_checkpoint_summaries','All scenario/rate/checkpoint/method summaries',True)

    selected_final=[r for r in summary if r['true_rate']==.75 and r['n_observations']==max_n and r['method'] in MAIN]
    headline=[]
    for scenario in SCENARIOS:
        group=[r for r in selected_final if r['scenario']==scenario.name]
        mle=next(r for r in group if r['method']=='histogram_mle')
        su=next(r for r in group if r['method']=='sumpe_estimated')
        cdf=next(r for r in group if r['method']=='cdf_calibrated')
        headline.append(f'<li><b>{CASE_LABELS[scenario.name]}</b>, true p=0.75: calibrated histogram MLE mean {fmt(mle["estimated_rate_mean"],4)} (MAE {fmt(mle["mae"],4)}, SD {fmt(mle["estimated_rate_sd"],4)}); estimated SuMPE mean {fmt(su["estimated_rate_mean"],4)} (MAE {fmt(su["mae"],4)}, failures {su["failures"]}/{su["histories"]}). Mean single-history interval width: {fmt(cdf["rate_interval_mean_width"],4)}.</li>')
    focus=next(r for r in summary if r['scenario']=='current_gap' and r['true_rate']==.75 and r['n_observations']==max_n and r['method']=='sumpe_estimated')
    individual=next(r for r in raw if r['scenario']=='current_gap' and r['true_rate']==.75 and r['history']==0 and r['n_observations']==max_n and r['method']=='sumpe_estimated')
    interval_example=f"""<div class="finding" id="interval-example"><h3>Concrete example: two different interval targets</h3><p>Current gap (0.63/0.52), true p=0.75, n={max_n:,}:</p><ul><li>SuMPE mean over {focus['successful']} independent histories: <b>{fmt(focus['estimated_rate_mean'],4)}</b>; approximate 95% CI for that mean output: <b>[{fmt(focus['mean_estimate_ci95_low'],4)}, {fmt(focus['mean_estimate_ci95_high'],4)}]</b>.</li><li>SuMPE estimate of history 0 alone: <b>{fmt(individual['attack_rate_estimate'],4)}</b>; external pointwise 95% CDF-DKW confidence set for that history's true p: <b>[{fmt(individual['rate_ci_low'],4)}, {fmt(individual['rate_ci_high'],4)}]</b>.</li></ul><p><b>The average estimate is close to the true rate, but uncertainty for one history remains substantially wider.</b> The latter set is added independently of SuMPE; it is NOT a confidence interval returned by SuMPE. The first interval targets mean estimator output, not one history's p.</p></div>"""
    widths=[next(r['rate_interval_mean_width'] for r in summary if r['scenario']==s.name and r['true_rate']==.75 and r['n_observations']==max_n and r['method']=='cdf_calibrated') for s in SCENARIOS]
    biases=[next(r['estimated_rate_mean'] for r in summary if r['scenario']==s.name and r['true_rate']==.5 and r['n_observations']==max_n and r['method']=='sumpe_estimated') for s in SCENARIOS]
    separation_finding=f"""<div class="finding"><b>What changing the means achieves.</b> At p=0.75 and n={max_n:,}, mean external interval width falls from {' → '.join(fmt(x,4) for x in widths)} as the cases move from 0.63/0.52 to 0.70/0.30 and 0.80/0.30. At p=0.50, SuMPE means are {', '.join(fmt(x,4) for x in biases)}, respectively: all remain above 0.50. Greater separation improves observed precision, but does not remove all bias in this pipeline.</div>"""
    endpoint_warning='<div class="note"><b>Boundary warning beside Figure 2:</b> at p=1 and n=2,000, estimated SuMPE succeeds in <b>6/20</b> histories for 0.63/0.52 and <b>0/20</b> for each separated case. The point near 0.96 is a mean of only six successes; it does not represent all 20 attempts. No mean is drawn when all attempts fail.</div>'
    coverage_min=min(r['empirical_coverage'] for r in coverage)
    rows_fail=meta['failed_estimates']
    counts=meta['configuration']['coverage_trials']
    source_manifest=dict(experiment_sources_sha256=meta['sources_sha256'],
        report_generator_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={p.name:__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in [output/'rate_estimates.csv',output/'report_data.json']},
        figures=figs,tables=tables)
    (report_dir/'report_manifest.json').write_text(json.dumps(source_manifest,indent=2)+'\n')

    css='''
    :root{--ink:#203646;--muted:#526574;--teal:#118678;--line:#d9e4e7;--wash:#f3f6f6}
    *{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:20px}body{margin:0;background:var(--wash);color:var(--ink);font:16px/1.75 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}a{color:#126c80;text-underline-offset:3px}header{background:#173242;color:#fff;padding:48px max(28px,calc((100vw - 1450px)/2));border-bottom:5px solid var(--teal)}header p{color:#c7dce4;max-width:950px}h1{font:normal clamp(32px,4vw,50px)/1.15 Georgia,serif;margin:12px 0 20px}.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:2px;color:#a4d4cf}.meta{font-size:13px}.layout{max-width:1500px;margin:auto;padding:30px 25px 70px;display:grid;grid-template-columns:210px minmax(0,1fr);gap:30px}nav{position:sticky;top:20px;align-self:start;font-size:13px}nav a{display:block;padding:7px 10px;text-decoration:none;border-left:2px solid var(--line);color:var(--muted)}nav a:hover{color:var(--teal);background:#e8f1ef}main{min-width:0;background:white;padding:35px 40px;border:1px solid var(--line);border-radius:8px}section{margin-bottom:45px}h2{font:normal 28px/1.35 Georgia,serif;border-bottom:1px solid var(--line);padding-bottom:14px}h2 small{font:12px Arial,sans-serif;display:block;text-transform:uppercase;letter-spacing:1px;color:var(--teal);margin-bottom:9px}h3{font-size:19px;margin-top:28px}p{margin:13px 0}li{margin:8px 0}.lead{font-size:19px}.finding,.note{padding:16px 20px;margin:20px 0;background:#edf7f4;border-left:4px solid var(--teal)}.note{background:#f8f1e8;border-color:#bd8954}.formula{padding:18px 20px;margin:20px 0;background:#f1f5f7;text-align:center;border:1px solid var(--line);font:19px/1.9 Georgia,serif;overflow-x:auto}.small{font-size:13px;color:var(--muted)}code{background:#eff4f5;border-radius:3px;padding:2px 4px;font:12px ui-monospace,monospace;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f7;padding:18px;border-radius:5px;font:12px/1.7 ui-monospace,monospace}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}.card{padding:18px;background:#f8fbfa;border:1px solid var(--line);border-radius:6px}.card b{display:block;font:29px Georgia,serif;color:var(--teal)}.card span{font-size:12px;color:var(--muted)}figure{margin:28px 0;border:1px solid var(--line);border-radius:6px;overflow:hidden}figure img{width:100%;height:auto;display:block;padding:10px;cursor:zoom-in}figcaption{background:#f7faf9;border-top:1px solid var(--line);padding:14px 18px;font-size:13px;line-height:1.7}.table-block{margin:26px 0}.table-heading{display:flex;justify-content:space-between;gap:15px;font-size:13px;margin-bottom:10px}.table-heading a{font-size:12px;white-space:nowrap}.table-scroll{overflow:auto;max-height:600px;border:1px solid var(--line);border-radius:5px}table{border-collapse:collapse;width:100%;font-size:12px;line-height:1.55}th{background:#e9f0f2;padding:10px 12px;text-align:left;position:sticky;top:0;min-width:88px;vertical-align:bottom}td{padding:9px 12px;vertical-align:top;border-bottom:1px solid #e7eef0;font-variant-numeric:tabular-nums}tbody tr:nth-child(even){background:#f7fafa}tbody tr:hover{background:#eaf5f2}.table-filter{padding:9px 12px;width:min(360px,100%);margin:0 0 10px;border:1px solid #cbd9df;border-radius:4px;font:13px inherit}details{padding:14px 18px;margin:22px 0;border:1px solid var(--line);border-radius:5px}summary{cursor:pointer;font-weight:600}button{cursor:pointer;padding:8px 12px;background:#fff;border:1px solid var(--line);border-radius:5px;color:var(--ink)}#lightbox{position:fixed;inset:0;background:#10202be8;display:none;overflow:auto;padding:45px 25px;z-index:100}#lightbox.open{display:flex}#lightbox img{width:min(1500px,100%);height:auto;object-fit:contain;margin:auto;background:#fff}#close-zoom{position:fixed;top:12px;right:20px}footer{border-top:1px solid var(--line);padding-top:20px;font-size:12px;color:var(--muted)}
    @media(max-width:1000px){.layout{display:block;padding:18px 12px}nav{position:static;display:flex;flex-wrap:wrap;margin-bottom:20px}nav a{font-size:12px}main{padding:25px}header{padding:32px 25px}}@media(max-width:550px){body{font-size:15px}main{padding:20px 14px}.cards{grid-template-columns:1fr}h2{font-size:24px}.formula{font-size:17px;padding:12px}}
    @media print{body{background:#fff;font-size:11pt}nav,button,.table-filter,.table-heading a{display:none}.layout{display:block;padding:0}main{padding:0;border:0}header{background:#fff;color:var(--ink);padding:15px 0}header p{color:var(--muted)}figure{break-inside:avoid}h2,h3{break-after:avoid}.table-scroll{max-height:none;overflow:visible}table{font-size:8pt}th,td{min-width:0;padding:5px}.data-appendix{display:none}}
    '''
    body=f'''
    <header><div class="eyebrow">Week 5 · Estimation before allocation</div><h1>Can We Estimate an Agent's Attack Rate?</h1><p>True versus estimated rates, uncertainty for one history, and the effect of collecting more observations. An isolated experiment using F=(1−p)H+pG. Revised presentation and standalone validation; original experiment data retained.</p><div class="meta">English report · Experiment seed {meta['configuration']['seed']} · {meta['histories']} independent main histories · No detection thresholds, fallback decisions, or allocation runs</div></header>
    <div class="layout"><nav aria-label="Contents"><a href="#answer">1. Main answer</a><a href="#setup">2. Setup and one trial</a><a href="#distribution">3. Distributions</a><a href="#rates">4. True → estimated rate</a><a href="#learning">5. Estimates over observations</a><a href="#uncertainty">6. Confidence intervals</a><a href="#assumptions">7. Independence and paper</a><a href="#failures">8. Failures and oracle</a><a href="#reproduce">9. Reproduce and data</a><button onclick="window.print()">Print / Save PDF</button></nav><main>
    <section id="answer"><h2><small>01 · Main answer</small>If the true attack rate is 0.75, do we estimate approximately 0.75?</h2><p class="lead">The answer depends on both the estimator and the separation between attack and no-attack observations. These experiments estimate a probability, not an agent label.</p><div class="cards"><div class="card"><b>{trials}</b><span>Independent histories per scenario and true rate</span></div><div class="card"><b>{max_n:,}</b><span>Maximum evaluation observations per history</span></div><div class="card"><b>{counts:,}</b><span>Additional histories per cell for coverage validation</span></div></div><ul>{''.join(headline)}</ul><p>All numbers above are <b>means over independent histories at the final observation count</b>, not the estimate of one agent. Tables below distinguish mean-output intervals from intervals for a single history's true p.</p>{interval_example}<p>The calibrated histogram MLE estimates the same mixture weight as the previous EM-only method; this implementation finds the likelihood optimum directly. The calibrated CDF point estimator supplies a point estimate; a separate CDF-DKW construction supplies uncertainty.</p><div class="note">No result is forced toward the true rate. Failed SuMPE estimates remain failed; histogram MLE is a separate comparator, never a fallback. The oracle receives the true p and cannot establish unknown-rate estimation accuracy.</div></section>
    <section id="setup"><h2><small>02 · Setup</small>An observation-only experiment</h2><div class="formula">Aₜ ∼ Bernoulli(p), independent across t<br>Xₜ | Aₜ=0 ∼ H;&nbsp; Xₜ | Aₜ=1 ∼ G<br>F=(1−p)H+pG;&nbsp; κ<sub>H</sub>=1−p;&nbsp; p̂=1−κ̂<sub>H</sub></div><p>The true-rate grid is <b>{', '.join(str(p) for p in RATES)}</b>, including the explicitly requested examples 0.5 and 0.75. Three cases use Gaussian mean parameters (0.63,0.52), (0.70,0.30), and (0.80,0.30), all with Gaussian SD 0.14. Samples are clipped to [0,1], as in Week 4.5. These means are observation-model parameters, not attack probabilities.</p><h3>One independent history</h3><ol><li>Draw a fresh reference H sample of 4,000 observations.</li><li>Draw fresh labeled calibration H and G samples, each with 4,000 observations, using separate random streams.</li><li>Generate up to {max_n:,} independent Bernoulli attack indicators and independent conditional observations. Counts are <em>not</em> forced to equal np. The realized attack fraction is saved only as an evaluation diagnostic.</li><li>At each checkpoint, give the estimator only the observed prefix and its permitted reference/calibration data. Non-oracle methods never receive true p, evaluation attack flags, simulator means, or agent identity.</li><li>Save estimates, errors relative to the generating p, timing, retention counts, interval endpoints, and explicit failure statuses. All methods share the same prefix within a history.</li></ol><p>Repeat this complete process {trials} times independently for each scenario/rate cell, including fresh calibration each time. This includes calibration variability in the reported SD. A deployment reusing one fixed calibration would have a different conditional uncertainty interpretation.</p><h3>Compared estimators and their information</h3><ul><li><b>Original TIcE-MPE:</b> uses F and reference H; outputs p̂=1−κ̂<sub>H</sub>.</li><li><b>Estimated SuMPE-TIcE:</b> uses the same F/reference H plus independently labeled calibration H/G. The 32-bin model has dedicated clipping-atom bins and smoothing 0.5. The target prior maximizes its concave histogram likelihood; this is the same optimum as Week 4.5's EM, found directly by a score root. Its estimated H posterior defines acceptance. The final rate is <b>1−ĉκ̂(F̃|H)</b>, not ĉ(1−κ̂).</li><li><b>Calibrated histogram MLE:</b> reports that histogram target-prior estimate directly, as a separate comparator.</li><li><b>Calibrated CDF:</b> fits p by least squares to F̂≈Ĥ+p(Ĝ−Ĥ) on 65 fixed thresholds, with a supported-separation check. The CDF-DKW confidence set is a separate uncertainty construction, not the least-squares point estimator or a native SuMPE interval.</li><li><b>Oracle SuMPE:</b> receives true p and true conditional laws. It is reported only in the diagnostic appendix.</li></ul><p class="small">The learned/calibrated methods use labeled G information unavailable to Original MPE. Their comparison measures performance under different stated information regimes, not a claim that an estimator improves using exactly the same inputs. TIcE settings are unchanged: k=10, 10 folds, delta=0.2, maxSplits=500, n_splits=40. Its internal delta is not a reported 95% interval for attack rate.</p></section>
    <section id="distribution"><h2><small>03 · Observation distributions</small>How much do H, G, and F overlap?</h2>{f1}{t_moments}<p>Clipping changes actual means and SDs slightly and creates discrete probability masses at the endpoints. The table distinguishes the Gaussian generation parameters from the moments of observations actually seen. A wider H/G gap gives more information about mixture weight, but a mixture need not be bimodal for its rate to be estimable.</p></section>
    <section id="rates"><h2><small>04 · True rate to estimate</small>Final accuracy and uncertainty across independent histories</h2>{f2}{endpoint_warning}<p><b>Interpretation:</b> each mean is calculated from successful histories at the indicated p and n. Signed bias is mean(p̂−p); MAE is mean|p̂−p|; RMSE is √mean(p̂−p)²; SD measures between-history dispersion. A failure is not a zero estimate. The approximate Student-t interval targets the mean output of the estimator over repeated histories, <b>not the true p of one agent</b>. The interval-width column instead summarizes the separately constructed single-history CDF-DKW set. With only 20 histories per cell, and sometimes only a few successes, these summaries do not support strong claims about tail behavior or precise mean-output coverage.</p>{separation_finding}{t_final}</section>
    <section id="learning"><h2><small>05 · More observations</small>Evolution of estimates along one history</h2><p>Fast calibrated estimates are evaluated every 25 observations from 50 to {max_n:,}. TIcE/SuMPE use {len(meta['tice_checkpoints'])} checkpoints: {', '.join(map(str,meta['tice_checkpoints']))}. No estimate is inserted at n=0, where there are no observations.</p>{f3}<details><summary>Individual-history table at selected checkpoints</summary>{t_single}</details><h3>Accuracy across histories as n grows</h3>{f4}<p>Growing n reduces evaluation-sampling noise, but does not by itself fix calibration error, a misspecified likelihood, an invalid posterior upper bound, or finite-sample TIcE bias. Neither an individual trajectory nor average MAE is required to move monotonically toward truth.</p></section>
    <section id="uncertainty"><h2><small>06 · Uncertainty</small>Three quantities that must not be confused</h2><ol><li><b>Between-history SD:</b> variation of p̂ over independent repeated experiments; it is not a confidence interval.</li><li><b>Approximate CI for mean output:</b> mean(p̂) ± t<sub>0.975,R−1</sub> SD/√R, with R successful independent histories. It targets E[p̂] under this protocol and does not remove estimator bias. At boundaries or small R its approximation can be poor. A zero observed SD does not imply zero uncertainty about p.</li><li><b>External confidence set for one history's p:</b> obtained by inverting CDF concentration inequalities. It is not a native SuMPE interval, and it need not be centered on any method's point estimate.</li></ol><h3>What the paper provides</h3><p>Algorithm 1 uses i.i.d. F and H samples. Theorem 4.1 provides a high-probability asymptotic rate involving an unspecified constant C, under posterior-bound and minimum-attainment assumptions. It does not give an immediately computable 95% interval for this finite-sample TIcE adapter. A bound on the retention constant c alone is not an interval for attack rate p.</p><h3>Added construction: a finite-sample CDF-DKW confidence set</h3><p>Let F̂, Ĥ, and Ĝ be empirical CDFs from evaluation F and the two independent labeled calibration samples. At a fixed n, allocate error probability δ/3 to each sample, with δ=0.05. Set ε<sub>S</sub>=√[log(6/δ)/(2n<sub>S</sub>)]. The DKW inequality and a union bound give simultaneous CDF error bounds with probability at least 1−δ.</p><div class="formula">Cₙ = &#123;q∈[0,1]: for every fixed threshold x,<br>|F̂(x)−Ĥ(x)−q[Ĝ(x)−Ĥ(x)]|<br>≤ ε<sub>F</sub>+(1−q)ε<sub>H</sub>+qε<sub>G</sub>&#125;.</div><p>On those three CDF events, substitute the true mixture identity F=(1−p)H+pG and apply the triangle inequality: true p belongs to Cₙ. Intersecting these linear constraints yields an interval, possibly empty. The implementation uses 65 fixed thresholds; restricting the constraints to a finite grid preserves coverage and can make the set wider. DKW permits discrete atoms, so clipping does not invalidate it. The interval incorporates finite H/G calibration uncertainty and does not use true p to construct its endpoints.</p><p><b>Scope:</b> this is a pointwise-in-n, unconditional-over-calibration guarantee under stationary i.i.d. observations and matching H/G calibration laws. It is not guaranteed simultaneously over a repeatedly inspected history. Empty sets are reported, not converted into [0,1]. Same-history checkpoints are not independent replications.</p>{f5}<h3>Independent coverage validation</h3><p>At each scenario/rate cell, {counts} additional independent histories use a seed namespace distinct from the main experiment. Coverage is checked separately at n=100, 500, and {max_n:,}. Minimum measured coverage across those cells is <b>{100*coverage_min:.1f}%</b>. The exact binomial interval in the table measures Monte Carlo uncertainty about coverage, not uncertainty about an agent's p. The theorem supplies the guarantee; simulation checks the implementation, not a proof of universal validity.</p>{f6}<details><summary>All coverage checks, widths, and Monte Carlo intervals</summary>{t_coverage}</details></section>
    <section id="assumptions"><h2><small>07 · Assumptions</small>Do observations have to be independent?</h2><p><b>For the paper's setup, they are i.i.d., not merely independent.</b> Algorithm 1 and Appendix A.5 specify i.i.d. samples from F and H. Within this Week 5 simulation, p is fixed, attack indicators are independent Bernoulli(p), and conditional observations are independent draws from stationary H/G. Marginal observations are therefore i.i.d. F. Reference H, calibration H, calibration G, and evaluation use disjoint SeedSequence roles (11–16); inference uses a separate role. Seeds and sample hashes are saved per history.</p><p>The full Week 4.5 game does not automatically meet this condition. Burst timing changes attack probabilities by round; mimicry and poisoning depend on accumulated detector state. Independent Gaussian noise conditional on attack does not make that adaptive sequence i.i.d. from one fixed F. Week 5 intentionally removes those mechanisms to test estimation first.</p><p>Estimated SuMPE acceptance is learned partly from the same F prefix through target-prior fitting. Conditional on that data-adaptive fit, the retained data do not automatically inherit the paper's fixed-acceptance i.i.d. argument. Moreover, the estimated posterior is not certified to upper-bound the true posterior. Results are empirical tests of this implementation, not an automatic application of Theorem 4.1. The external CDF interval avoids this acceptance issue because it does not use SuMPE's retained samples.</p><h3>What can be concluded relative to the paper?</h3><p>Writing κ=1−p aligns the notation. The code preserves H, subsamples only F, and complements only after the c correction. But the paper's recovery guarantee is conditional on valid posterior upper bounds and identifiability. The calibrated MLE/CDF methods additionally assume labeled H/G calibration transfers to evaluation (class-conditional stationarity / label shift). Those are stronger inputs than F and H alone.</p><p>With clipping and positive Gaussian densities, both H and G have positive mass/density across the common bounded support, including endpoint atoms. Thus strict irreducibility is not automatically available; κ(G|H)&gt;0 and Original MPE can asymptotically underestimate p by estimating 1−κ(F|H). Wider separation makes this bias term smaller but does not create a general finite-n guarantee. No sample-size sweep of growing calibration is performed here, so remaining error at large n must not be interpreted as proof of inconsistency or as the paper's asymptotic limit.</p></section>
    <section id="failures"><h2><small>08 · Complete accounting</small>Failures, boundaries, and oracle diagnostics</h2><p>The run records <b>{meta['estimate_rows']:,}</b> attempted checkpoint estimates, including <b>{rows_fail:,}</b> failures. Checkpoints are correlated within a history, so these are workload counts, not independent trial counts. Every summary retains its attempted/successful/failed denominators. Retention failures remain missing; no previous estimate is carried forward and no EM fallback substitutes a successful value.</p>{t_failures}<p>At p=1, oracle no-attack posterior acceptance is exactly zero. The SuMPE/TIcE pipeline cannot run on zero retained mixture observations, even though the oracle construction itself used the known answer. Near p=1, random retention can also leave fewer than 30 observations. Estimated SuMPE can reach a boundary likelihood solution with zero acceptance. These are genuine pipeline failures, not silently returned rates of 0 or 1.</p>{f7}<details><summary>Oracle-only final rate table</summary>{t_oracle}</details></section>
    <section id="reproduce"><h2><small>09 · Reproducibility</small>Code, outputs, and the three meeting deliverables</h2><p>The meeting deliverables are the H/G/F distributions, true-versus-estimated tables with clearly defined uncertainty, and the estimate-versus-observation-count plots. Detection flags, thresholds, fallback performance, game dynamics, and NSW are intentionally absent.</p><p><b>Conclusion:</b> the tables directly quantify how close each method gets to p=0.5 and 0.75, its bias and variability, and its failures. The calibrated methods test what is possible with independently labeled H/G observations. SuMPE's performance must be judged from its recorded estimates rather than inferred from oracle inputs or the paper's conditional theorem. This is an estimation benchmark, not a claim of perfect malicious-agent identification.</p><pre>cd "/Users/tam1611/Desktop/Sarper Aydin/NSW-with-trust_detection/week 5/code"
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 rate_estimation_experiment.py

# Validate the included saved results (no experiment rerun):
python3 validate_outputs.py

# Regenerate figures and the HTML report WITHOUT rerunning the experiment:
python3 rate_estimation_report.py</pre><p class="small">The experiment refuses to overwrite an output directory containing metadata. For a rerun, pass a fresh <code>--output-dir</code> and, if desired, a new <code>--report-dir</code>. Existing Week 1–4.5 source and results are not modified.</p><details class="data-appendix"><summary>All checkpoint summaries ({len(summary):,} rows)</summary>{t_all}</details><h3>Files and provenance</h3><p>The standalone ZIP carries its own executed-source snapshots and file-integrity manifest; it does not require the repository-root migration record. Historical execution hashes remain unchanged. The current runner hash differs because directory defaults were relocated; validation compares its calculation AST with the archived executed runner and checks all other execution-source hashes exactly. The active report manifest records this revised generator; the previous manifest is preserved separately. Thus <b>not all current source hashes equal their historical execution hashes</b>. Student-t mean-output endpoints allow absolute roundoff of 1e-10; other statistics retain 1e-12, and counts/hashes remain exact.</p><ul><li><code>week 5/visualization/rate_estimation/rate_estimates.csv</code>: all individual checkpoint estimates and explicit failures.</li><li><code>rate_summary.csv</code>: per-scenario/p/n/method summaries and both uncertainty interpretations.</li><li><code>estimation_failures.csv</code>: every failed attempt, including its reason.</li><li><code>interval_coverage_validation.csv</code>: independent coverage checks.</li><li><code>history_provenance.json</code> and <code>metadata.json</code>: configuration, disjoint RNG coordinates, sample hashes, and execution source hashes.</li><li><code>illustrative_histories.npz</code>: actual arrays for the prespecified illustrative p=0.75, history 0 in each scenario.</li><li><a href="report_manifest.json">Report manifest</a>: hashes of input results and the report generator. Separate SVG/PNG figures and CSV tables are in the sibling visualization folder.</li></ul><h3>References</h3><ol><li>Zhu et al. (2023), <a href="https://proceedings.mlr.press/v202/zhu23c.html">Mixture Proportion Estimation Beyond Irreducibility</a>. Local PDF: Algorithm 1, Theorems 3.2 and 4.1, Corollary 3.3, Appendix A.5. The report paraphrases the checked local version.</li><li>Massart (1990), <a href="https://doi.org/10.1214/aop/1176990746">The Tight Constant in the Dvoretzky–Kiefer–Wolfowitz Inequality</a>. The CDF confidence set above is a separate construction by inversion of three DKW bounds; it is not attributed to the SuMPE paper.</li></ol></section><footer>Week 5 · English report · Existing Week 1–4.5 code preserved · No allocation experiment run · Figures embedded for offline viewing; click to enlarge.</footer>
    </main></div><div id="lightbox" role="dialog" aria-modal="true" aria-label="Enlarged figure"><button id="close-zoom">Close (Esc)</button><img alt="Enlarged figure"></div>
    <script>document.querySelectorAll('.table-filter').forEach(input=>input.addEventListener('input',()=>{{const q=input.value.toLowerCase();input.parentElement.querySelectorAll('tbody tr').forEach(row=>row.hidden=!row.textContent.toLowerCase().includes(q))}}));const box=document.getElementById('lightbox'),zoom=box.querySelector('img');document.querySelectorAll('.zoomable').forEach(img=>img.addEventListener('click',()=>{{zoom.src=img.src;zoom.alt=img.alt;box.classList.add('open')}}));function closeZoom(){{box.classList.remove('open')}}document.getElementById('close-zoom').addEventListener('click',closeZoom);document.addEventListener('keydown',e=>{{if(e.key==='Escape')closeZoom()}});box.addEventListener('click',e=>{{if(e.target===box)closeZoom()}});</script>
    '''
    report='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Week 5 — Attack-Rate Estimation</title><style>'+css+'</style></head><body>'+body+'</body></html>'
    path=report_dir/'Week5_Attack_Rate_Estimation_Report.html';path.write_text(report,encoding='utf-8')
    assert len(figs)==7 and len(tables)==7
    print(f'Report: {path}; {len(figs)} figures, {len(tables)} CSV tables',flush=True)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'visualization/rate_estimation')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'document')
    args=parser.parse_args();generate_report(args.output_dir,args.report_dir)
