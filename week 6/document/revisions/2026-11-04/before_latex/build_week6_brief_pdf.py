"""Create a four-page meeting brief from recorded Week 6 results and figures.

Requires reportlab (presentation only). No estimator is executed.
"""
from pathlib import Path
import csv
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'document/Week6_Meeting_Brief.pdf'
W=A4[0]-100


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def build():
    base=ROOT/'visualization/time_average_estimation'
    markov=ROOT/'visualization/markov_attack_labels'
    summary=read(base/'rate_summary.csv')
    extension=read(markov/'rate_summary.csv')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Body6',fontName='Times-Roman',fontSize=10.5,leading=13.5,spaceAfter=7))
    styles.add(ParagraphStyle(name='Caption6',fontName='Helvetica',fontSize=8.3,leading=10,textColor=colors.HexColor('#465763'),spaceAfter=8))
    styles.add(ParagraphStyle(name='Title6',fontName='Times-Bold',fontSize=24,leading=28,spaceAfter=12))
    styles.add(ParagraphStyle(name='HeadingWeek6',fontName='Times-Bold',fontSize=16,leading=19,spaceAfter=8))
    story=[]
    def p(text):story.append(Paragraph(text,styles['Body6']))
    def heading(text):story.append(Paragraph(text,styles['HeadingWeek6']))
    def figure(name,caption,width=W):
        image=Image(str(ROOT/'visualization'/name));image.drawHeight*=width/image.drawWidth;image.drawWidth=width
        story.append(image);story.append(Spacer(1,7));story.append(Paragraph(caption,styles['Caption6']))
    def results(cases,include_extension=False):
        data=[['Case','Mean','MAE','SD','Successes']]
        for regime,name in cases:
            rows=extension if regime=='fixed_markov_labels' else summary
            r=next(r for r in rows if r['scenario']=='current_gap' and r['regime']==regime
                and r['method']=='sumpe_estimated' and r['n_observations']=='2000')
            data.append([name,*[f"{float(r[k]):.4f}" for k in ['estimated_rate_mean','mae','estimated_rate_sd']],
                f"{r['successful']}/{r['attempted']}"])
        t=Table(data,colWidths=[W-230,57,57,57,59],hAlign='LEFT')
        t.setStyle(TableStyle([('FONT',(0,0),(-1,0),'Helvetica-Bold',9),('FONT',(0,1),(-1,-1),'Helvetica',9),
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf0f3')),('LINEBELOW',(0,0),(-1,0),.5,colors.gray),
            ('BOTTOMPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),9),
            ('ALIGN',(1,0),(-1,-1),'RIGHT'),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#dddddd'))]))
        story.append(t);story.append(Spacer(1,12))

    story.append(Paragraph('Week 6<br/>Estimating the average attack rate',styles['Title6']))
    p('Progress report | 4 November 2026')
    heading('Question and main findings')
    p('Week 5 established a fixed-rate, independent-sample baseline. Week 6 asks whether the same estimators can recover an average attack rate when probabilities change or observations depend on the past. Each history is one agent; no allocation game or detector is run.')
    p('<b>Changing rate.</b> Estimates use the complete observed prefix and target its cumulative average probability, not the current probability. A sudden change in attack behavior is therefore not expected to produce an immediate matching jump in the estimate.')
    p('<b>Dependent trust noise.</b> In the current-gap setup, SuMPE\'s final mean remains near the target 0.5, but its MAE rises from 0.0281 to 0.0629 and its SD from 0.0328 to 0.0820. A mean close to the target can conceal much less precise individual histories.')
    p('<b>Uncertainty.</b> The old i.i.d. confidence set undercovers at some dependent-sample checkpoints. A valid single-history confidence set for either dependent model has not been established.')
    heading('Controlled setup')
    p('The one-observation mixture is F = (1 - p)H + pG. H is trust without an attack; G is trust during an attack. Observations are clipped to [0, 1]. Gaussian means H/G are 0.63/0.52, 0.70/0.30 and 0.80/0.30, with standard deviation 0.14 before clipping.')
    p('The original study has three cases: fixed independent rate 0.5; independent labels with a prespecified 0.8, 0.2, 0.5 probability schedule; and fixed rate 0.5 with stationary AR(1) Gaussian trust noise (correlation parameter 0.8). The AR(1) case retains independent attack labels.')
    p('Each case has 20 independent histories per distribution pair, up to 2,000 observations. Cases within a block share calibration and random streams for comparison, so the 180 original case-histories are 60 independent blocks. Reference H and labeled calibration H/G each contain 4,000 observations and are independent of evaluation.')
    p('Estimated SuMPE, histogram MLE and calibrated CDF use labeled H/G calibration. Original MPE uses only the mixture and reference H. No method sees evaluation labels or true rates. Point-estimator code is unchanged from Week 5.')
    story.append(PageBreak())

    heading('1. The target is the cumulative average')
    p('At prefix n, the target is pbar(n) = [p(1) + ... + p(n)] / n. It differs from both the instantaneous probability p(n) and the realized fraction of attack labels. For 2,000 observations the three phases contain 667, 667 and 666 samples, giving final average 0.5.')
    figure('figures/01_target_and_estimate_paths.png',
        'Figure 1. Current-gap setup, history 0 in every case. The green curve is the cumulative target; the gray curve is the instantaneous probability. Dotted black is the realized attack fraction. Shading is an external pointwise confidence set for independent observations only. Missing estimates are failures.',width=W-12)
    p('The changing-rate observations remain independent, although they are not identically distributed. Changing p alone does not establish dependence. All estimates pool the full prefix; this study does not test rolling or instantaneous-rate tracking.')
    story.append(PageBreak())

    heading('2. Mean accuracy and individual precision')
    p('Current-gap setup (H/G means 0.63/0.52), 2,000 observations, generating target 0.5. Each row summarizes 20 histories:')
    results([('fixed_iid','Fixed rate, independent'),('varying_independent','Changing rate, independent'),('fixed_ar1','AR(1) trust noise')])
    p('MAE is the mean absolute error against pbar(n); SD measures variation of estimates across histories. Dependence roughly doubles MAE here, even though the mean stays close to 0.5. This finding concerns the specified model, not every dependent process.')
    p('The original run retains all 18,000 estimates, including 243 SuMPE failures at early prefixes (50-500 observations). Every method succeeds in all 20 histories per final cell. Error summaries are conditional on success; no fallback replaces failures.')
    heading('3. What can be said about uncertainty?')
    p('For independent evaluation data, a fixed-grid Hoeffding bound and independent calibration DKW bounds give an external pointwise 95% confidence set for pbar(n). Identical evaluation distributions are not required. This is not a native SuMPE interval or a band valid simultaneously over all checkpoints.')
    figure('figures/06_meeting_coverage_current_gap.png',
        'Figure 5 (current-gap extract). Coverage on 200 fresh independent validation blocks per cell. The primary set is unavailable under dependence. The old i.i.d.-DKW set is diagnostic outside its assumptions. Full results for all H/G pairs are in the HTML report.')
    p('For current-gap AR(1) observations, the old i.i.d. set covers 167/200 histories at n=100 (83.5%) and 176/200 at n=500 (88.0%); at n=2,000 it covers 195/200 (97.5%). The later result does not restore a guarantee lost when independence fails.')
    p('A mean-output interval across independent histories is a different quantity: it is not a confidence set for one history\'s attack rate and does not remove bias. The paper\'s i.i.d. guarantees have not been proved for these extensions.')
    story.append(PageBreak())

    heading('4. Separate extension: persistent attack actions')
    p('The added case moves dependence from trust noise to attacker behavior. P(A(t)=1 | A(t-1)=1)=0.9 and P(A(t)=1 | A(t-1)=0)=0.1. Starting A(1) at Bernoulli(0.5) makes the marginal attack probability 0.5 at every time. Noise is independent, with the same H/G laws and calibration as before.')
    p('The target remains the marginal rate 0.5. Conditional transition probabilities 0.9/0.1 and the realized attack fraction are logged separately. The Markov case is paired with the existing control using the same calibration, uniform stream and independent noise. Original controls were reused, not rerun.')
    results([('fixed_iid','Independent control'),('fixed_ar1','AR(1) trust noise'),('fixed_markov_labels','Markov attack labels')])
    p('In the current-gap setting, Markov labels increase MAE and SD relative to independence, with a smaller effect than AR(1) noise. That ranking is not universal across the separation cases. Equal latent lag-one parameter 0.8 does not imply equal observed correlations or effective sample sizes.')
    figure('markov_figures/03_markov_dependence_location.png',
        'Extension diagnostic. Mean sample ACF over the 20 current-gap histories. Dependence is in noise for the AR(1) case and in actions for the Markov case.')
    p('No primary dependent-sample confidence set is claimed. The old i.i.d. diagnostic covers 199/200 histories at each tested current-gap checkpoint, but only 145/200 (72.5%) at n=100 with H/G means 0.80/0.30. Good empirical coverage in one setting is not a general 95% guarantee.')
    p('The extension adds 6,000 checkpoint estimates from 60 paired blocks. All 49 failures remain explicit; final SuMPE success is 20/20 in every distribution case. Changing rate and dependence together, dependent-sample interval design, and allocation remain future questions.')
    story.append(Paragraph('Reproducibility: 27 tests pass. The original output audit and separate Markov audit pass, including coverage replay. Floating replay uses atol=1e-14 and rtol=1e-13; labels, schedules, counts and statuses stay exact. Original metadata and execution-time sources are retained. Detailed methods, all estimators, failures and references are in the accompanying HTML reports and protocol.',styles['Caption6']))
    story.append(Paragraph('References: Zhu et al., ICML 2023, proceedings.mlr.press/v202/zhu23c.html; Hoeffding, JASA 1963, doi:10.1080/01621459.1963.10500830; Aldous and Fill, Reversible Markov Chains, Chapter 2, stat.berkeley.edu/users/aldous/RWG/Book_Ralph/Ch2.S1.html.',styles['Caption6']))
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#ccd6dc'));canvas.line(50,43,A4[0]-50,43)
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#536571'))
        canvas.drawString(50,30,'Week 6 | Attack-rate estimation')
        canvas.drawRightString(A4[0]-50,30,str(doc.page))
    doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=42,bottomMargin=55,
        title='Week 6: Estimating the average attack rate',author='',subject='Time-average estimation, dependence and Markov attack labels')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(OUT)


if __name__=='__main__':build()
