# Week 6: estimating a time-average attack rate

The experiment remains outside detection and allocation. A history represents
trust observations from one agent. This is an initial design for the two
extensions requested by the professor, not a full model of the original game.

## Question and target

At prefix length n, the target is

\[
\bar p_n=\frac{1}{n}\sum_{t=1}^{n}p_t.
\]

It is the average of the generating probabilities, not the instantaneous p_n
or the realized attack fraction (sum of attack labels divided by n). All three
are saved separately. Errors use pbar_n. No method receives p_t, pbar_n,
evaluation attack labels, or a simulator mean as inference input.

## Cases

1. **Fixed rate, independent observations.** A fresh matched control using
   Week 5's observation laws, estimator code, and information permissions.
   It is not a reproduction of Week 5's exact seeds or the p=0.75 cell.
2. **Changing rate, independent observations.** The schedule is 0.8, 0.2,
   then 0.5. Split the horizon into three almost equal consecutive phases.
   At n=2,000 the phase lengths are 667, 667, and 666; pbar_2000 is 0.5.
   At intermediate checkpoints, use a time-weighted average of all probabilities
   actually used so far, not an unweighted average of the phase values.
3. **Fixed rate, dependent observations.** Keep attack labels independent and
   use stationary Gaussian AR(1) observation noise, with default rho=0.8.

In the independent cases, A_t is an independent Bernoulli(p_t) draw and
Z_t are independent standard normal draws. In the dependent case,

\[
Z_1\sim N(0,1),\qquad
Z_t=\rho Z_{t-1}+\sqrt{1-\rho^2}\,\epsilon_t,
\quad \epsilon_t\overset{iid}{\sim}N(0,1).
\]

The initial distribution is stationary, not zero. Each Z_t remains N(0,1),
and latent-noise autocorrelation is rho^lag. Gaussian innovations and attack
labels use independent random streams. Observations are

\[
\alpha_t=\operatorname{clip}(\mu_{A_t}+0.14Z_t,0,1).
\]

Thus H/G marginal distributions remain unchanged. The same labeled calibration
is still appropriate. Dependence is in trust noise, **not persistent attack
actions**. Conditional distributions given the entire past need not be H/G;
the statement that calibration matches concerns class-conditional marginals.
This is a proposed observation-dependence model, not a model chosen by the
professor or fitted to real data. It does not test dependent attack labels,
adaptive attacks, or changing rates combined with dependence.

The fixed-rate cases use the schedule's final average. All final targets are
therefore matched; intermediate targets need not match. The three H/G mean
pairs stay 0.63/0.52, 0.70/0.30, and 0.80/0.30, with Gaussian SD 0.14 and
clipping to [0,1]. No trust gap is increased to obtain a favorable result.

## Histories and paired comparisons

Default: 20 independent blocks per distribution pair, each containing all
three cases. This gives 60 independent main blocks and 180 case-histories.
Every block has a new reference H sample and labeled calibration H/G, 4,000
observations each, independent of evaluation.

Within a block, cases share calibration, label uniforms, and Gaussian noise
innovations. The baseline and AR(1) cases have exactly the same attack labels.
This pairing controls extraneous simulation variation. Different blocks are
independent. Do not treat the 180 case-histories as 180 independent replications
or pool checkpoints from one history to increase the trial count.

The SeedSequence address is [seed, phase, distribution_index, history, role].
Main histories use phase=0 and coverage histories phase=1. Roles 11, 12, 13
generate reference/calibration; 14 generates attack uniforms; 15 generates
Gaussian innovations. Inference has separate regime/checkpoint roles.

## Estimators and scope of their inputs

Estimated SuMPE, histogram MLE, and calibrated CDF have the same labeled H/G
calibration access as Week 5. Original MPE sees F and reference H only and is
retained as a secondary comparator in the full CSV. No oracle is included.
The copied Week 5 modules and vendored functions are frozen and their original
hashes are recorded. No module is imported from a sibling week.

Every estimate uses the full observed prefix, without a sliding window or
forgetting factor. The estimators are being tested for **average-rate
estimation**, not instantaneous-rate tracking. For dependent data, histogram
likelihood is a marginal/composite likelihood, not the correct joint
likelihood of a fitted time-series model.

SuMPE failures remain missing with their actual status. No carried-forward
estimate, boundary replacement, or fallback is used. Summaries report attempted,
successful, and failed counts. Error summaries are conditional on success.

## Why an average rate remains a sensible pooled target

If H and G stay fixed, each marginal observation CDF is
F_t=(1-p_t)H+p_tG. Consequently,

\[
E[\widehat F_n(x)]
=\frac1n\sum_{t=1}^{n}F_t(x)
=(1-\bar p_n)H(x)+\bar p_nG(x).
\]

This identity holds whether or not the observations are independent. It
justifies evaluating pooled estimates against pbar_n, but does not establish
finite-sample accuracy or a concentration bound under dependence. Identifiability,
calibration, and the estimator's assumptions still matter. Week 6's empirical
test is not a proof that SuMPE's i.i.d. recovery theorem extends to these cases.

## Uncertainty for independent, possibly non-identical observations

Use the same primary construction for both independent cases, so their
interval widths are comparable. Let the fixed threshold grid have K=65 points
and delta=0.05. Each indicator 1{alpha_t<=x} is independent and bounded in [0,1],
even when its expectation changes. Hoeffding's inequality and a union bound
over the K thresholds give

\[
\epsilon_F=\sqrt{\frac{\log(6K/\delta)}{2n}}.
\]

The two independent i.i.d. calibration samples use DKW radii

\[
\epsilon_H=\sqrt{\frac{\log(6/\delta)}{2m_H}},\qquad
\epsilon_G=\sqrt{\frac{\log(6/\delta)}{2m_G}}.
\]

Allocate delta/3 to each of the three events. On their intersection, the true
pbar_n satisfies, at every fixed threshold,

\[
|\widehat F_n-\widehat H-q(\widehat G-\widehat H)|
\le\epsilon_F+(1-q)\epsilon_H+q\epsilon_G
\quad\text{when }q=\bar p_n.
\]

Intersect these linear inequalities with q in [0,1]. The resulting external
set has coverage at least 95% **at a fixed n**, under independence and matching
calibration laws. It is not a native SuMPE interval or an anytime guarantee.
Empty sets are retained and counted as noncoverage, not discarded.

## What is not claimed under dependence

Hoeffding's independent-sample argument no longer applies to correlated
observations. The primary single-history confidence interval is therefore
marked unavailable in that case, not replaced with an unproved interval.

The Week 5 i.i.d. DKW set is saved as a separate diagnostic for every case.
Its guarantee is retained only for actual i.i.d. data. It is not assigned a
95% guarantee for changing-rate or dependent observations. Its measured
coverage is an empirical check, not a repaired theoretical guarantee.

Default coverage validation uses 200 additional independent paired blocks per
distribution pair: 600 blocks and 1,800 case-histories. Check n=100, 500, and
2,000 separately. For every case/checkpoint, the denominator is the full 200
independent histories. Exact binomial intervals describe Monte Carlo uncertainty
in coverage. Cases are paired and prefixes overlap, so they cannot be pooled.

Point-estimate SD and approximate Student-t intervals for **mean estimator
output** remain meaningful across independent blocks in each case. They do
not quantify uncertainty about one agent's pbar, remove bias, or cure
conditioning on failures. Twenty histories do not establish tail behavior.

## Outputs and interpretation

- A plot of p_t, pbar_n, realized fraction, and estimates for preselected history 0.
- Error versus observation count and final means/SD across histories.
- Explicit failures and the full attempted denominator.
- ACF checks of latent noise, observed trust, and independent attack labels.
- Held-out primary coverage and the deliberately naive i.i.d. diagnostic.
- Raw arrays, source hashes, sampling coordinates, and reproducible validation.

Do not conclude that a changing mean demonstrates dependence, that an
average-rate estimator tracks current p_t, or that empirical coverage alone
establishes a universal confidence guarantee. No allocation/game result is
produced by this experiment.

## Sources

- Zhu et al. (2023), *Mixture Proportion Estimation Beyond Irreducibility*:
  https://proceedings.mlr.press/v202/zhu23c.html
- Hoeffding (1963), *Probability Inequalities for Sums of Bounded Random Variables*:
  https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf
- Penn State STAT 510, stationary AR(1) covariance/correlation:
  https://online.stat.psu.edu/stat510/Lesson01

The finite-grid combination and its application to pbar_n are derived above;
they are not attributed to the SuMPE paper.

## Separate extension added on 4 November 2026: Markov attack actions

This extension does not change or rerun the three-case dataset above. It adds
one case in `visualization/markov_attack_labels/` and reuses the original
independent control and AR(1) results as explicitly paired comparators.

Let A_t be a binary attack label with transition matrix (state order 0,1)

```
P = [[0.9, 0.1],
     [0.1, 0.9]].
```

Initialize A_1 ~ Bernoulli(0.5), independently of observation noise. Then
pi=(0.5,0.5) satisfies pi P=pi. Thus the unconditional marginal probability
P(A_t=1) is 0.5 at every t, while its conditional probability given A_(t-1)
is 0.9 or 0.1. The evaluation target remains the cumulative average of the
**unconditional marginals**, exactly 0.5. Do not substitute the realized
fraction or the path-dependent average of conditional transition probabilities.
Both are logged separately to avoid this ambiguity.

Trust observations use independent Gaussian noise and unchanged clipped H/G
laws. Calibrations/reference are fresh per block and independent of evaluation.
The extension reuses the original uniform stream for the Markov recurrence,
the original iid innovations for trust noise, and the same calibration. The
three compared cases within each block are paired, not independent samples.
Inference uses a new role namespace `1000 + 3*n + checkpoint`; original inference
streams and outputs are untouched. No method receives the transition model.

There are 20 histories per distribution pair, three distribution pairs and
25 original checkpoints. All four estimators and success/failure handling stay
unchanged. Errors target 0.5. Coverage checks use 200 held-out blocks per pair
in the phase-1 namespace, separately at n=100,500,2000. No independent-sample
confidence guarantee is imported into this case. The iid-DKW result is only
a diagnostic; the primary dependent-sample set remains unavailable.

The binary chain has theoretical label autocorrelation 0.8^k. The AR(1) noise
also has latent correlation parameter 0.8, but matching these latent parameters
does not match observed trust correlation or effective sample size. Consequently
error rankings are descriptive comparisons of these models, not a universal
ranking of action dependence versus noise dependence.

Stationarity reference: Aldous and Fill, *Reversible Markov Chains and Random
Walks on Graphs*, Chapter 2:
https://www.stat.berkeley.edu/users/aldous/RWG/Book_Ralph/Ch2.S1.html
