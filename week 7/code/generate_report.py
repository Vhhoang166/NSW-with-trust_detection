"""Generate Week 7 figures, tables and one LaTeX report from saved output only."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'week7-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'week7-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import t as student_t
from rate_estimation_setup import REGIMES,SCENARIOS,autocorrelation
from rate_estimation_experiment import write_csv

ROOT=Path(__file__).resolve().parents[1]
METHODS=('sumpe_estimated','histogram_mle','cdf_calibrated')
METHOD_NAME={'sumpe_estimated':'Estimated SuMPE','histogram_mle':'Histogram MLE',
    'cdf_calibrated':'Calibrated CDF','original_mpe':'Original MPE'}
SHORT_METHOD={'sumpe_estimated':'SuMPE','histogram_mle':'Hist. MLE','cdf_calibrated':'CDF','original_mpe':'Original MPE'}
CASE={r:f'Case {i+1}' for i,r in enumerate(REGIMES)}
CASE_NAME={'fixed_iid':'1. Fixed rate, independent noise',
    'varying_independent':'2. Changing rate, independent noise',
    'fixed_ar1':'3. Fixed rate, AR(1) noise',
    'varying_ar1':'4. Changing rate, AR(1) noise'}
METHOD_COLORS=['#7653a1','#3268a8','#bc7027']
CASE_COLORS=['#3268a8','#1e855d','#bd712b','#7653a1']
CONTRASTS=(('fixed_ar1','fixed_iid'),('varying_ar1','varying_independent'),
    ('varying_independent','fixed_iid'),('varying_ar1','fixed_ar1'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
    'axes.spines.right':False,'svg.fonttype':'path','svg.hashsalt':'week7-four-cases'})


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open() as f:rows=list(csv.DictReader(f))
    numeric={'scenario_index','history','n_observations','p_t','target_pbar','realized_rate',
        'attack_rate_estimate','signed_error','absolute_error','rate_ci_low','rate_ci_high',
        'attempted','successful','failures','estimated_rate_mean','estimated_rate_sd','mae','signed_bias'}
    for r in rows:
        for k in numeric:
            if k in r:r[k]=float(r[k]) if r[k] else None
    return rows


def fmt(x):return '--' if x is None else f'{x:.4f}'


def table_rows(rows,method_column=False,describe_case=False):
    result=[]
    for r in rows:
        regime=r['regime']
        label=CASE_NAME[regime].replace('. ',' --- ',1).replace(', ',' + ',1) if describe_case else CASE[regime]
        cells=[label]
        if method_column:cells.append(SHORT_METHOD[r['method']])
        cells += [fmt(r[k]) for k in ['estimated_rate_mean','mae','estimated_rate_sd']]
        cells.append(f"{int(r['successful'])}/{int(r['attempted'])}")
        result.append(' & '.join(cells)+r' \\')
    return '\n'.join(result)


def paired_error_rows(raw):
    rows=[]
    for method in METHODS:
        errors={regime:{} for regime in REGIMES}
        for row in raw:
            if row['scenario']!='current_gap' or row['method']!=method or row['n_observations']!=2000:
                continue
            group=errors[row['regime']]
            block=row['paired_block']
            if block in group or row['status']!='ok' or row['absolute_error'] is None:
                raise ValueError('Expected one successful final estimate per paired block and case')
            group[block]=row['absolute_error']
        for case,control in CONTRASTS:
            if len(errors[case])!=20 or errors[case].keys()!=errors[control].keys():
                raise ValueError('The current-gap comparison requires 20 matched final histories')
            differences=np.array([errors[case][block]-errors[control][block] for block in sorted(errors[case])])
            mean=differences.mean()
            radius=student_t.ppf(.975,len(differences)-1)*differences.std(ddof=1)/np.sqrt(len(differences))
            contrast=f'{CASE[case]} $-$ {CASE[control]}'
            interval=f'$[{mean-radius:.4f},\\ {mean+radius:.4f}]$'
            rows.append(f'{METHOD_NAME[method]} & {contrast} & ${mean:.4f}$ & {interval} '+r'\\')
    return '\n'.join(rows)


def generate(output,project):
    output,project=Path(output).resolve(),Path(project).resolve()
    meta=json.loads((output/'metadata.json').read_text());assert meta['status']=='complete'
    cfg=meta['configuration']
    if cfg['observations']!=2000 or cfg['trials']!=20 or cfg['rho']!=.8 or len(meta['scenarios'])!=3:
        raise ValueError('This report template describes the prescribed 20-history, 2,000-observation, rho=0.8 main run.')
    figures=ROOT/'visualization/figures';figures.mkdir(exist_ok=True)
    images=project/'images';images.mkdir(parents=True,exist_ok=True)
    raw=read(output/'rate_estimates.csv');summary=read(output/'rate_summary.csv')
    final=[r for r in summary if r['n_observations']==2000]
    assets=[]
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=190,bbox_inches='tight')
        fig.savefig(figures/(name+'.svg'),bbox_inches='tight',metadata={'Date':None});plt.close(fig)
        shutil.copy2(figures/(name+'.png'),images/(name+'.png'));assets.append(name)
    a=dict(np.load(output/'histories/s0_h0.npz'));t=np.arange(1,2001)
    fig,axes=plt.subplots(4,1,figsize=(11,12),sharex=True,sharey=True,layout='constrained')
    for ax,regime in zip(axes,REGIMES):
        ax.step(t,a[regime+'__p_t'],where='post',color='#454545',ls='--',lw=1.3,
            zorder=3,label='Attack chance this round')
        ax.plot(t,a[regime+'__target_pbar'],color='#126852',lw=2.2,label='Average attack chance so far (target)')
        ax.plot(t,a[regime+'__realized_rate'],color='black',ls=':',lw=.8,label='Fraction of rounds with an attack')
        if regime in ('varying_independent','varying_ar1'):
            ax.text(.02,.96,'Attack chance and target overlap in phases 1 and 3',transform=ax.transAxes,
                va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        for method,color in zip(METHODS,METHOD_COLORS):
            group=sorted([r for r in raw if r['scenario']=='current_gap' and r['regime']==regime
                and r['history']==0 and r['method']==method],key=lambda r:r['n_observations'])
            ax.plot([r['n_observations'] for r in group],
                [np.nan if r['attack_rate_estimate'] is None else r['attack_rate_estimate'] for r in group],
                'o-',ms=2.8,lw=1.2,label=METHOD_NAME[method],color=color)
            if method=='cdf_calibrated' and regime in REGIMES[:2]:
                ax.fill_between([r['n_observations'] for r in group],
                    [np.nan if r['rate_ci_low'] is None else r['rate_ci_low'] for r in group],
                    [np.nan if r['rate_ci_high'] is None else r['rate_ci_high'] for r in group],
                    color='#126852',alpha=.11,label='External pointwise 95% set')
        if regime in REGIMES[2:]:
            ax.text(.99,.03,'Dependent noise: no validated confidence set',transform=ax.transAxes,
                ha='right',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        ax.set(title=CASE_NAME[regime],ylabel='Attack rate',ylim=(-.03,1.03),xlim=(1,2000));ax.grid(alpha=.15)
    axes[-1].set_xlabel('Observations in the prefix')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=2,fontsize=11)
    save(fig,'01_four_case_paths')

    metric_labels={'mae':'Mean absolute\nerror','estimated_rate_sd':'SD across\nhistories',
        'successful':'Successful\nhistories'}
    fig,panels=plt.subplots(3,1,figsize=(11,4.6),layout='constrained',
        height_ratios=[1,1,0.8],sharex=True)
    axes=dict(zip(metric_labels,panels))
    fig.suptitle('Error among successful estimates only',fontsize=15,fontweight='bold')
    for regime,color in zip(REGIMES,CASE_COLORS):
        group=sorted([r for r in summary if r['scenario']=='current_gap' and r['regime']==regime
            and r['method']=='sumpe_estimated'],key=lambda r:r['n_observations'])
        checkpoints=[r['n_observations'] for r in group]
        for metric,ax in axes.items():
            values=[r[metric] if r[metric] is not None and (metric=='successful' or r['successful']>=5)
                else np.nan for r in group]
            ax.plot(checkpoints,values,'o-',ms=3,lw=1.3,color=color,label=CASE[regime])
    for metric,ax in axes.items():
        ax.set(ylim=(0,None))
        ax.set_ylabel(metric_labels[metric],rotation=0,ha='right',va='center',labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(alpha=.15)
    fig.align_ylabels(panels)
    axes['successful'].set(xlabel='Observations',xticks=[50,*range(250,2001,250)],yticks=[0,10,20],ylim=(-1,21))
    h,l=axes['mae'].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncols=4)
    save(fig,'02_error_and_variation')

    def acf_curves(include_markov=False):
        fig,axes=plt.subplots(1,2,figsize=(11,3.9),layout='constrained')
        curves=[('fixed_iid','Independent noise / labels',CASE_COLORS[0]),
                ('fixed_ar1','AR(1) noise, independent labels',CASE_COLORS[2])]
        if include_markov:curves.append(('markov','Markov labels, independent noise',CASE_COLORS[3]))
        diagnostics=[]
        for ax,key,title in zip(axes,['noise','labels'],['How related is the noise across rounds?',
            'How related are attack actions across rounds?']):
            for regime,label,color in curves:
                # Fixed-rate main labels are exactly shared: show one curve, not two identical ones.
                if key=='labels' and regime=='fixed_ar1' and not include_markov:continue
                values=[]
                for history in range(20):
                    if regime=='markov':
                        with np.load(ROOT/'visualization/supplementary_markov/histories'/f's0_h{history}.npz') as z:v=z[key]
                    else:
                        with np.load(output/'histories'/f's0_h{history}.npz') as z:v=z[regime+'__'+key]
                    values.append([autocorrelation(v,lag) for lag in range(21)])
                mean=np.array(values,dtype=float).mean(axis=0)
                plotted_label='Independent labels (Cases 1 and 3)' if key=='labels' and not include_markov else label
                ax.plot(range(21),mean,'o-',ms=3,lw=1.3,label=plotted_label,color=color)
                diagnostics += [dict(component=key,regime=regime,lag=lag,mean_acf=float(value)) for lag,value in enumerate(mean)]
            ax.set(title=title,xlabel='Rounds apart',ylabel='Mean sample correlation',ylim=(-.1,1.03));ax.grid(alpha=.15)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
            ax.legend(fontsize=8,loc='upper right')
        return fig,diagnostics
    fig,diagnostics=acf_curves();save(fig,'03_noise_and_attack_labels')
    write_csv(output/'dependence_diagnostics.csv',diagnostics)
    fig,markov_diagnostics=acf_curves(True);save(fig,'S1_markov_dependence')
    write_csv(output/'markov_dependence_diagnostics.csv',markov_diagnostics)

    focus={regime:next(r for r in final if r['scenario']=='current_gap' and r['regime']==regime
        and r['method']=='sumpe_estimated') for regime in REGIMES}
    combined=[next(r for r in final if r['scenario']=='current_gap' and r['regime']=='varying_ar1'
        and r['method']==method) for method in METHODS]
    method_rows='\n'.join(' & '.join([METHOD_NAME[r['method']],*[fmt(r[k]) for k in
        ['estimated_rate_mean','mae','estimated_rate_sd']],f"{int(r['successful'])}/{int(r['attempted'])}"])+r' \\' for r in combined)
    failure_rows=read(output/'estimation_failures.csv')
    bycase=[dict(case=CASE[regime],regime=regime,failed_estimates=sum(r['regime']==regime for r in failure_rows)) for regime in REGIMES]
    write_csv(output/'failures_by_case.csv',bycase)
    failure_text=(f"The run retains all {len(raw):,} checkpoint estimates, including {len(failure_rows)} SuMPE failures. "
        "Errors and SD use successful outputs; failures are counted, not replaced. "
        "The full failure records remain available.")
    supp_tables={}
    for scenario in ['separated_070','separated_080']:
        group=[next(r for r in final if r['scenario']==scenario and r['regime']==regime and r['method']==method)
            for regime in REGIMES for method in (*METHODS,'original_mpe')]
        supp_tables[scenario]=table_rows(group,True)
    markov=read(ROOT/'visualization/supplementary_markov/rate_summary.csv')
    mr=next(r for r in markov if r['scenario']=='current_gap' and r['method']=='sumpe_estimated' and r['n_observations']==2000)
    markov_row=' & '.join(['Markov attack labels',*[fmt(mr[k]) for k in ['estimated_rate_mean','mae','estimated_rate_sd']],
        f"{int(mr['successful'])}/{int(mr['attempted'])}"])+r' \\'
    other_rows=table_rows([focus['fixed_iid'],focus['fixed_ar1']])+'\n'+markov_row
    full_final=[dict(scenario=r['scenario'],case=CASE[r['regime']],method=METHOD_NAME[r['method']],
        target=r['target_pbar'],mean=r['estimated_rate_mean'],mae=r['mae'],sd=r['estimated_rate_sd'],
        successful=int(r['successful']),attempted=int(r['attempted'])) for r in final]
    write_csv(output/'final_results.csv',full_final)
    text=TEMPLATE
    replacements={'@@MAIN_ROWS@@':table_rows([focus[r] for r in REGIMES],describe_case=True),'@@METHOD_ROWS@@':method_rows,
        '@@PAIRED_ROWS@@':paired_error_rows(raw),'@@FAILURES@@':failure_text,
        '@@COMBINED_MEAN@@':fmt(focus['varying_ar1']['estimated_rate_mean']),
        '@@SEP070@@':supp_tables['separated_070'],'@@SEP080@@':supp_tables['separated_080'],
        '@@MARKOV@@':other_rows}
    early=[next(r for r in summary if r['scenario']=='current_gap' and r['regime']==regime
        and r['method']=='sumpe_estimated' and r['n_observations']==100) for regime in REGIMES]
    replacements['@@EARLY_COUNTS@@']=', '.join(f"{int(r['successful'])}/{int(r['attempted'])}" for r in early)
    original=next(r for r in final if r['scenario']=='current_gap' and r['regime']=='varying_ar1' and r['method']=='original_mpe')
    replacements['@@ORIGINAL_MPE@@']=(f"For reference, original MPE in the current-gap combined case has mean {fmt(original['estimated_rate_mean'])}, "
        f"MAE {fmt(original['mae'])}, SD {fmt(original['estimated_rate_sd'])}, and "
        f"{int(original['successful'])}/{int(original['attempted'])} successful outputs. "
        "The near-target mean statement in the main text concerns the three calibrated methods, not this reference-only comparator.")
    for k,v in replacements.items():text=text.replace(k,v)
    assert '@@' not in text
    (project/'main.tex').write_text(text)
    manifest=dict(generator_sha256=digest(Path(__file__)),
        input_sha256={name:digest(output/name) for name in ['metadata.json','rate_estimates.csv','rate_summary.csv','coverage_validation.csv']},
        assets=assets,tex_sha256=digest(project/'main.tex'),
        table1_csv_rows=[{k:focus[r][k] for k in ['regime','estimated_rate_mean','mae','estimated_rate_sd','successful','attempted']} for r in REGIMES])
    (project/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(project/'main.tex')


TEMPLATE=r'''\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=22mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,xcolor}
\usepackage[colorlinks=true,urlcolor=teal,linkcolor=teal,citecolor=teal]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{1em}
\renewcommand{\arraystretch}{1.13}
\newcommand{\captionof}[2]{\refstepcounter{#1}\par\vspace{3pt}%
 {\small\raggedright\textbf{\csname #1name\endcsname~\csname the#1\endcsname.} #2\par}}
\hypersetup{pdftitle={Week 7: Average attack rates with changing probabilities and correlated noise},pdfauthor={}}
\begin{document}
\raggedright
{\LARGE\bfseries Week 7: Estimating the average attack rate\par}
{\small Progress report \quad$\vert$\quad 18 November 2026\par}

\section*{Aim}
Can we estimate the average attack probability when the attack chance
changes and trust noise is correlated across rounds? In Case 4 with the
original trust-score means, the average SuMPE estimate after 2,000 observations
was @@COMBINED_MEAN@@ versus a target of 0.50, but individual estimates still varied.

\section*{Four controlled cases}
AR(1) stands for first-order autoregressive. Here it means that each
round's trust noise carries over part of the previous round's noise and
adds fresh random noise.
\begin{center}
\begin{tabular}{@{}lll@{}}
\toprule Attack probability & Independent noise & AR(1) noise \\
\midrule
Fixed at 0.5 & Case 1 & Case 3 \\
Changing: $0.8\to0.2\to0.5$ & Case 2 & Case 4 \\
\bottomrule
\end{tabular}
\end{center}
Case 4 takes the probability schedule from Case 2 and the noise process
from Case 3. The chance of an attack changes, but attack actions are still
drawn independently of each other and of the noise.

We use $H$ for the distribution of trust scores without an attack and $G$
for the distribution of trust scores during an attack. Each history has
2,000 trust observations from one agent. We generate 20 independent
blocks per $H/G$ pair; the four cases are paired within each block.

\section*{One model for all four cases}
Let $A_t=1$ mean an attack in round $t$, and let $p_t$ be its probability.
For the changing-rate cases, the three phases last 667, 667 and 666 rounds.
\[
A_t\sim\operatorname{Bernoulli}(p_t),\qquad Z_1\sim N(0,1),\qquad
Z_t=\rho Z_{t-1}+\sqrt{1-\rho^2}\,\epsilon_t,\quad
\epsilon_t\overset{\mathrm{iid}}{\sim}N(0,1)\quad(t\ge2).
\]
The noise $Z_t$ is independent of the attack labels. We use $\rho=0$
for independent noise and $\rho=0.8$ for AR(1), giving $0.6\epsilon_t$
as the fresh noise term. The noise variance is one in both cases \cite{ar1}.
\[
\alpha_t=\operatorname{clip}(\mu_{A_t}+0.14Z_t,0,1),
\qquad \mu_0=\mu_H,\quad\mu_1=\mu_G.
\]
The pairs $(\mu_H,\mu_G)$ are $(0.63,0.52)$, $(0.70,0.30)$ and $(0.80,0.30)$,
with means specified before clipping. SuMPE \cite{sumpe}, histogram MLE and
calibrated CDF use labeled $H/G$ calibration. Original MPE uses only the
mixture and reference $H$. The reference and calibration samples each have
4,000 scores and are separate from evaluation. No method sees the true
rates or evaluation labels.

\clearpage
\section*{1. The target is a cumulative average}
At checkpoint $n$, the target is the average probability used so far:
\[
\bar p_n=\frac{1}{n}\sum_{t=1}^n p_t.
\]
This differs from the current probability $p_t$ and the realized attack
fraction $n^{-1}\sum_{t=1}^n A_t$. The final target is 0.5 in all four cases.
\begin{center}
\includegraphics[width=0.96\linewidth]{images/01_four_case_paths.png}
\captionof{figure}{Current-gap setup, history 0 in every case. The panels
show $p_t$, the cumulative target, the realized attack fraction and three
estimates. Shading is an external pointwise confidence set for independent
observations only. Cases 3 and 4 have no confidence shading. Gaps are failures.}
\end{center}
At each checkpoint, we use all trust observations collected so far. We evaluate them against
$\bar p_n$, not against the jumps in $p_t$. The same history index was
chosen in advance for all panels.

\clearpage
\section*{2. Accuracy across histories}
{\small\textbf{Estimated SuMPE; $H/G$ means 0.63/0.52; 2,000 observations;
20 histories per case. Target: 0.5.}\par}
\begin{center}
\begin{tabular}{@{}lrrrr@{}}
\toprule Case & Mean estimate & MAE & SD & Successful \\
\midrule
@@MAIN_ROWS@@
\bottomrule
\end{tabular}
\captionof{table}{Final estimated SuMPE results for the four main cases.}
\end{center}
MAE is the mean absolute error from $\bar p_n$. SD measures variation
between histories. A mean close to 0.5 can therefore hide substantial
individual-history error.

At 2,000 observations, correlated noise showed a clearer effect on error
than the change in attack probability. With AR(1) noise already present,
we did not find a clear difference in final error between the fixed and
changing rates. Supplement C gives the paired comparisons by method.

{\small\textbf{Case 4; $H/G$ means 0.63/0.52; 2,000 observations; 20 histories.}\par}
\begin{center}
\begin{tabular}{@{}lrrrr@{}}
\toprule Method & Mean estimate & MAE & SD & Successful \\
\midrule
@@METHOD_ROWS@@
\bottomrule
\end{tabular}
\captionof{table}{The three calibrated estimators in the combined case.
They receive the same observations and calibration samples.}
\end{center}
\begin{center}
\includegraphics[width=\linewidth]{images/02_error_and_variation.png}
\captionof{figure}{Estimated SuMPE in the current-gap setup. MAE and SD are
shown only when at least five histories had successful estimates. The
bottom panel shows all success counts; at $n=100$, Cases 1--4 had
@@EARLY_COUNTS@@ successful estimates, respectively.}
\end{center}
{\small @@FAILURES@@\par}

\clearpage
\section*{3. Where is dependence introduced?}
\begin{center}
\includegraphics[width=\linewidth]{images/03_noise_and_attack_labels.png}
\captionof{figure}{\textbf{Left:} With AR(1), noise is more strongly related
between nearby rounds. \textbf{Right:} Attack actions in Cases 1 and 3 show
little correlation between rounds. In Case 3, the dependence comes from
the noise, not the attack actions.
``Rounds apart'' is the distance between the rounds being compared.
A value near zero means little correlation at that distance.
Curves average 20 current-gap histories.}
\end{center}
The fixed-probability control and AR(1) case have exactly the same attack
labels, so the right panel shows one shared curve. Their noise differs,
which explains the two curves on the left.

Case 4 uses exactly the same AR(1) noise as Case 3 and exactly the same
attack labels as Case 2. Its labels remain independent, even though their
probabilities change. We do not use the raw sample correlation of changing-rate
labels as evidence of dependence: a changing mean can itself create a pattern
in that plot. AR(1) correlation and lag are described in \cite{ar1}.

\section*{4. Uncertainty and interpretation}
For the independent cases, the external confidence set combines a finite-grid
Hoeffding bound \cite{hoeffding} for evaluation with DKW bounds \cite{massart}
for independent calibration. This construction targets $\bar p_n$ at each
fixed checkpoint. It allows independent, non-identically distributed
evaluation observations. It is not an interval returned by SuMPE or a band
that is guaranteed to cover at all checkpoints at once.

That independence argument does not apply to Cases 3 and 4. We leave their
primary confidence sets unavailable and do not add a new 95\% claim.
The old i.i.d.-DKW calculation is stored only as a diagnostic. Intervals
for mean output across independent histories are a different quantity:
they do not give uncertainty about one agent's rate or remove bias.

The calibrated methods' mean estimates remain close to the target in these experiments,
but the table and error curves show the limits of that statement.
Correlated noise can affect individual-history accuracy much more than
the final mean suggests.
The numerical comparison concerns these distributions, this schedule and
this dependence model; it does not establish convergence or a universal
ordering of the four cases. Twenty histories are an initial study, not
a strong test of rare errors. No allocation game or adaptive attack is run.

\clearpage
\begin{thebibliography}{9}
\small
\bibitem{sumpe} Yilun Zhu, Aaron Fjeldsted, Darren Holland, George Landon,
Azaree Lintereur, and Clayton Scott (2023).
Mixture Proportion Estimation Beyond Irreducibility.
In \emph{Proceedings of the 40th International Conference on Machine Learning},
\emph{Proceedings of Machine Learning Research}, 202, pp.~42962--42982.
\url{https://proceedings.mlr.press/v202/zhu23c.html}.

\bibitem{hoeffding} Wassily Hoeffding (1963).
Probability Inequalities for Sums of Bounded Random Variables.
\emph{Journal of the American Statistical Association}, 58(301), pp.~13--30.
\url{https://doi.org/10.1080/01621459.1963.10500830}.

\bibitem{massart} Pascal Massart (1990).
The Tight Constant in the Dvoretzky--Kiefer--Wolfowitz Inequality.
\emph{The Annals of Probability}, 18(3), pp.~1269--1283.
\url{https://doi.org/10.1214/aop/1176990746}.

\bibitem{ar1} The Pennsylvania State University, Department of Statistics (n.d.).
Time Series Basics, Section 1.2: Sample ACF and Properties of AR(1) Model.
\emph{STAT 510: Applied Time Series Analysis}, online course notes.
\url{https://online.stat.psu.edu/stat510/Lesson01}.
Accessed 16 November 2026.

\bibitem{markov} David Aldous and James Allen Fill (2002; recompiled 2014).
\emph{Reversible Markov Chains and Random Walks on Graphs}.
Unfinished monograph, Chapter 2, General Markov Chains.
\url{https://www.stat.berkeley.edu/~aldous/RWG/book.html}.
\end{thebibliography}

\clearpage
\appendix
\section*{Supplement A. Other distribution pairs}
All entries use 2,000 observations and 20 attempted histories per cell;
the final target is 0.5. Error summaries are conditional on success.
SuMPE, histogram MLE and CDF use labeled calibration. Original MPE uses
only the mixture and reference $H$, so its calibration information differs.
@@ORIGINAL_MPE@@

\begingroup\small
\textbf{$H/G$ mean parameters 0.70/0.30.}
\begin{center}
\begin{tabular}{@{}llrrrr@{}}
\toprule Case & Method & Mean & MAE & SD & Successful \\
\midrule
@@SEP070@@
\bottomrule
\end{tabular}
\end{center}
\textbf{$H/G$ mean parameters 0.80/0.30.}
\begin{center}
\begin{tabular}{@{}llrrrr@{}}
\toprule Case & Method & Mean & MAE & SD & Successful \\
\midrule
@@SEP080@@
\bottomrule
\end{tabular}
\end{center}
\endgroup
Changing the separation can change the relative error of the four cases.
The current-gap comparison alone should not be treated as a general ranking.

\clearpage
\section*{Supplement B. Markov attack labels}
This is the separate Week 6 extension, not the fourth main case.
Here $P(A_t=1\mid A_{t-1}=1)=0.9$ and
$P(A_t=1\mid A_{t-1}=0)=0.1$, with
$A_1\sim\operatorname{Bernoulli}(0.5)$ and independent observation noise.
Stationary initialization keeps the marginal attack probability at 0.5
\cite{markov}. The conditional transition probabilities are not the target.

The Markov data below are reused from Week 6; no new Markov-label experiment
was run for Week 7. The independent and AR(1) controls use the matched Week 7
replications. All rows describe estimated SuMPE, $H/G$ means 0.63/0.52,
2,000 observations and 20 histories.
\begin{center}
\begin{tabular}{@{}lrrrr@{}}
\toprule Case & Mean estimate & MAE & SD & Successful \\
\midrule
@@MARKOV@@
\bottomrule
\end{tabular}
\end{center}
\begin{center}
\includegraphics[width=\linewidth]{images/S1_markov_dependence.png}
\captionof{figure}{Supplementary mechanism check. Left: noise correlation.
Right: correlation of attack actions. A value near zero means little
correlation at that distance. Markov labels show persistence in actions,
whereas AR(1) introduces persistence in noise. Neither panel measures
estimation accuracy.}
\end{center}
Matching the underlying lag-one correlation at 0.8 does not match the
correlation in trust observations or their effective sample sizes.
No primary dependent-sample confidence set is claimed for either model.
The Markov extension is useful context, but it does not replace the combined
changing-probability/AR(1)-noise experiment.

\clearpage
\section*{Supplement C. Paired differences in final error}
Each comparison uses the same 20 paired histories at 2,000 observations
with $H/G$ means 0.63/0.52. For each pair, we subtract the second case's
absolute error from the first case's absolute error. A positive mean
difference means more error in the first case.

\begin{center}
\begin{tabular}{@{}llrr@{}}
\toprule Method & Comparison & Mean difference & Paired 95\% interval \\
\midrule
@@PAIRED_ROWS@@
\bottomrule
\end{tabular}
\captionof{table}{Differences in mean absolute error. The paired Student-$t$
intervals are approximate and are reported separately for each comparison.}
\end{center}

For SuMPE, Case 4 had lower observed MAE than Case 3, but the interval
allows either a decrease or an increase in mean error. Comparing Cases 4
and 2 gives clearer evidence of higher error for histogram MLE and calibrated
CDF; the corresponding SuMPE interval includes zero.

These intervals describe differences in average error across independent
paired blocks. They are not confidence sets for an individual agent's
attack probability. We still do not have a validated confidence set for
the attack rate in Cases 3 and 4.
\end{document}
'''


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'visualization/four_cases')
    p.add_argument('--project-dir',type=Path,default=ROOT/'document/Week7_Main_Report_LaTeX')
    a=p.parse_args();generate(a.output_dir,a.project_dir)
