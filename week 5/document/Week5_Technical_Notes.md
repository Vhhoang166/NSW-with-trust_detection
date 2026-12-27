# Week 5 technical notes

These notes accompany the shortened professor-facing LaTeX report, revised
October 21, 2026. The experiment and its numerical results are unchanged.
Supporting scientific figures, full tables, and the CDF-DKW derivation remain
in that report's appendices. This file holds implementation and audit details.

## Observation generation and checkpoints

The model is F=(1-p)H+pG. Within one history, attack indicators are independent
Bernoulli(p); conditional observations are independent Gaussian draws clipped
to [0,1], with SD 0.14. Actual attack counts are random, not forced to equal np.
Errors target generating p, not the realized attack fraction.

Every independent history regenerates reference H and labeled calibration H/G,
with 4,000 observations in each sample. Calibration and evaluation have disjoint
random-stream roles. Between-history variability therefore includes calibration
variability; deployment with a fixed reused calibration has a different
conditional uncertainty interpretation.

Fast calibrated methods use checkpoints every 25 observations from 50 to 2,000.
TIcE/SuMPE use 50, 75, 100, 150, 200, 300, 400, 500, 600, 800, 1,000, 1,500,
and 2,000. Prefixes overlap and are never counted as independent replications.

## Estimator implementation

- Original TIcE-MPE sees F and reference H only, estimates the maximal H
  component weight, and complements it to estimate the attack rate.
- Estimated SuMPE additionally uses labeled H/G calibration. A 32-bin
  histogram model includes dedicated clipping-atom bins and smoothing 0.5.
  The target prior maximizes the concave histogram likelihood. Direct
  score-root solving finds the same optimum as the preceding EM implementation.
  The resulting estimated no-attack posterior supplies acceptance probabilities.
- The histogram MLE reports that target-prior estimate directly. It is a
  comparator, never a fallback for failed SuMPE.
- Calibrated CDF point estimation fits Fhat approximately equal to
  Hhat+p(Ghat-Hhat) by least squares on 65 fixed thresholds, with a supported
  separation check. Its point estimate is distinct from the external CDF-DKW
  confidence set.
- Oracle SuMPE uses true p and simulator laws. Its appendix is diagnostic only,
  not evidence of learning an unknown probability.

For SuMPE, subsample only F; preserve reference H. With retention fraction
c_hat, the attack-rate estimate is **1-c_hat*kappa_retained**, not
c_hat*(1-kappa_retained). TIcE uses k=10, 10 folds, delta=0.2, maxSplits=500,
and n_splits=40. The internal delta is not a reported 95% attack-rate CI.
Fewer than 30 retained mixture observations is an explicit failure.

## Reproducibility and historical provenance

The frozen experiment uses seed 20261017 and two workers; recorded runtime
is about 283 seconds. No main experiment, coverage experiment, or allocation
simulation was rerun for the shortened report. Source and raw results remain
in the sibling code and visualization folders.

Historical execution hashes in metadata.json remain unchanged. All recorded
execution sources match exactly except rate_estimation_experiment.py, whose
directory root and output/report defaults changed. Its archived execution
snapshot matches the historical hash. The validator compares calculation ASTs
after ignoring only those three path settings. This is not a claim that all
current source hashes equal their historical execution hashes.

The active HTML report manifest identifies its generator; its previous manifest
and matching generator snapshot are retained in provenance_history. The HTML
remains the detailed report, rather than the newly shortened main narrative.
LaTeX figure copies and input-data hashes are checked separately.

The package carries its own executed-source snapshots and file-integrity
manifest; no repository-root migration file is needed. Checksums detect edits,
but are not signatures or external authentication. The earlier October 17 ZIP
is a historical snapshot; the progress-report package includes this revision.

Only Student-t mean-output interval endpoints allow absolute floating-point
tolerance 1e-10. Other summary statistics retain 1e-12; relative tolerance is
zero and counts/hashes are exact. This accommodates quantile roundoff without
changing any reported digits. The original 12 tests and six added validation
regression tests passed in the October 17 audit. The saved coverage check used
10,500 additional independent histories and achieved 99.4%-100% coverage across
63 case/rate/checkpoint cells; this is not an anytime guarantee.

For the full audit procedure and limitations, see VALIDATION_REPORT.md and
UNCERTAINTY_AND_ASSUMPTIONS.md. From the Week 5 code folder:

```bash
python3 validate_outputs.py
python3 -m unittest discover -s tests -v
```

Regenerating report assets or intentionally revising packaged documents requires
a refreshed package manifest. Never rebuild checksums merely to conceal an
unexpected integrity failure.
