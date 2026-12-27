# Week 6: first results

The experiment separates changing probabilities from dependent observations.
It estimates the cumulative average of the generating probabilities, not
the instantaneous probability or the realized attack fraction.

The main run uses 20 independent paired blocks for each of three H/G mean
pairs. Each block contains the three cases, giving 180 case-histories in
60 independent blocks. Every history has 2,000 evaluation observations and
independent reference/calibration samples of 4,000 observations each.

## Current-gap case: H/G means 0.63/0.52

All three final generating targets are 0.5. The changing schedule is
0.8, then 0.2, then 0.5. The dependent case uses stationary AR(1) trust noise
with rho=0.8; attack labels remain independent.

| Case | SuMPE mean | Bias | MAE | SD | Final successes |
|---|---:|---:|---:|---:|---:|
| Fixed rate, independent | 0.5140 | 0.0140 | 0.0281 | 0.0328 | 20/20 |
| Changing rate, independent | 0.5210 | 0.0210 | 0.0359 | 0.0427 | 20/20 |
| Fixed rate, dependent observations | 0.5126 | 0.0126 | 0.0629 | 0.0820 | 20/20 |

In the changing-rate case, histogram MLE has mean 0.4974 and MAE 0.0233;
calibrated CDF has mean 0.4983 and MAE 0.0237. They recover the final average
closely in this experiment. SuMPE retains a small upward bias.

Under dependence, SuMPE's mean is still close to 0.5, but individual histories
vary much more. MAE and SD increase substantially relative to the matched
independent control. Looking only at the final mean would miss this loss
of precision. The figures also show how estimates change with additional
observations; the comparison target is pbar(n) at each checkpoint.

## Uncertainty

The independent cases use an external finite-grid Hoeffding/DKW confidence
set, derived in the protocol for independent observations that need not have
identical distributions. The dependent case is not given an unproved
single-history 95% interval.

The old Week 5 iid-DKW set is evaluated separately as a diagnostic. For the
current-gap AR(1) case, observed coverage in 200 fresh histories is:

| Observations | Covered / attempted | Observed coverage |
|---|---:|---:|
| 100 | 167/200 | 83.5% |
| 500 | 176/200 | 88.0% |
| 2,000 | 195/200 | 97.5% |

The early-sample results show that its iid coverage claim cannot simply be
retained. Coverage above 95% at the final checkpoint does not establish a
guarantee for other sample sizes or dependence models. The primary
independence-valid construction covers all 200 histories at each tested
independent-case cell, consistent with a conservative interval.

Intervals for mean estimator output across histories remain separate from
intervals for one history's true average rate. They do not correct bias.

## Failures and checks

The run records 18,000 checkpoint estimates. All 243 failures are SuMPE
failures at prefixes of 50-500 observations. Failed estimates remain missing;
no fallback or carried-forward estimate is inserted. All methods succeed in
all 20 histories at the final checkpoint in each case and distribution pair.

Twenty-seven unit tests pass. The output audit reproduces floating raw
arrays within small numerical tolerances for all 60 blocks, recomputes targets and realized fractions, checks
900 summaries and 4,500 shared interval calculations, and replays the separate
coverage experiment. Browser checks confirm five offline figures, two tables,
and desktop/mobile layouts without page overflow or JavaScript errors.
Labels, schedules, counts and statuses retain exact comparisons. The original
run was not rerun; metadata and data are unchanged, and the former validator
and audit remain archived. See `VALIDATION_REPORT.md` for the revision record.

The simulation and estimation run took about 171 seconds. This is one
piecewise-constant schedule and one dependence model, not evidence for all
time-varying or dependent attack processes. Dependence in attack labels is
tested in the separate extension below; changing rates with dependence remain untested.
No allocation, detector, or 14-agent game was run. Week 5 was not changed.

The full figures and tables are in `Week6_Time_Average_Estimation_Report.html`;
the assumptions and derivation are in `Week6_Experimental_Protocol.md`.

## Separate extension: Markov attack labels

P(attack next | attack now)=0.9 and P(attack next | no attack now)=0.1,
with stationary initialization at probability 0.5. Noise is independent and
H/G laws are unchanged. The estimation target is the stationary marginal rate,
not the realized fraction or the average of path-dependent transition probabilities.

At 2,000 observations in the current-gap case:

| Case | SuMPE mean | MAE | SD | Final successes |
|---|---:|---:|---:|---:|
| Independent control (reused) | 0.5140 | 0.0281 | 0.0328 | 20/20 |
| AR(1) trust noise (reused) | 0.5126 | 0.0629 | 0.0820 | 20/20 |
| Markov attack labels (new) | 0.5198 | 0.0457 | 0.0525 | 20/20 |

Dependence in actions also increases individual-history error here. This is
not a universal ranking: the mechanisms react differently to H/G separation,
and latent lag-one parameters do not match observed dependence strength.

The extension records 6,000 estimates and retains 49 failures. Its audit passes,
including raw-data replay, target/error and summary checks, and separate
coverage replay. The old iid-DKW diagnostic covers 199/200 current-gap histories
at each tested checkpoint, yet only 145/200 at n=100 for H/G=0.80/0.30. No
dependent-case 95% confidence set is asserted for either model.

The supporting HTML focuses on the three original findings, with detailed
results in an expandable appendix. The single report to send is
`Week6_Meeting_Brief.pdf`, now a four-page LaTeX report combining the main study
and Markov extension, with both tables labeled Estimated SuMPE and embedded
Latin Modern fonts. Its source is `Week6_Main_Report_LaTeX/main.tex`.
`markov_attack_labels/Week6_Markov_Attack_Labels_Report.html`
contains the separate extension figures, full results and failure information.
