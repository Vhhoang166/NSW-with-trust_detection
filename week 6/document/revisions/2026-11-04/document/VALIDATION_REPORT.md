# Week 6 validation

## Completed checks

- Seventeen unit tests pass, including time-weighted targets, phase boundaries,
  stationary AR(1) generation, zero-correlation equivalence, paired labels,
  independent random-stream namespaces, interval inversion/policy, failures,
  and the observation-only estimator interface.
- The main experiment contains 180 case-histories from 60 independent paired
  blocks. Each case/distribution cell has 20 attempted histories.
- All 18,000 checkpoint estimates are retained, including 243 explicit SuMPE
  failures at prefixes of 50-500 observations. No failure receives a numerical
  replacement from another method or an earlier checkpoint.
- Raw NPZ arrays reproduce exactly from recorded sampling coordinates for all
  60 main blocks. Calibration/reference streams are separate from evaluation;
  within-block case pairing is checked rather than mistaken for independence.
- Targets, instantaneous probabilities, realized fractions and errors are
  recomputed from raw arrays. Nine hundred summaries are recomputed from the
  raw CSV, with all attempted/successful/failed denominators checked.
- All 4,500 shared interval calculations are independently recomputed. Dependent
  observations have no primary single-history 95% confidence claim.
- The separate coverage simulation is replayed: 200 independent blocks per
  distribution pair, with three paired cases and three separate checkpoints.
  Coverage counts, interval widths, empty-set counts, and Monte Carlo intervals
  match the saved output. Prefixes and cases are not pooled as independent trials.
- Five scientific figures were visually checked. Browser checks confirm all
  embedded figures decode offline, two result tables, no desktop/mobile page
  overflow, and no JavaScript errors. See html_validation.json.

The raw results remain unchanged when figures and report text are regenerated.
Changing-rate independence is a property of the sampling construction, not an
inference drawn from the ACF. The dependent model starts in its stationary
distribution; its attack labels remain independent.

## Execution provenance

The point-estimator modules and vendored functions are exact copies from
Week 5. Their original file hashes are recorded in
`../code/baseline_provenance.json`. Week 6 has no runtime import from Week 5.

Historical execution hashes are stored in the main output metadata and are
not rewritten after presentation edits. After the run, only the report
renderer changed: shared y-axis scales and explanatory result text were added.
The exact renderer present at execution time is preserved under
`../visualization/time_average_estimation/executed_sources/`; its hash matches
the execution metadata. The active report manifest identifies the current
renderer. The validator explicitly reports this presentation-source change.
It does not claim that all current files equal their execution-time versions.

The audit checks floating-point summaries to absolute tolerance 1e-12, except
Student-t mean-output endpoints (1e-10). Coverage replay uses 1e-10 for numeric
roundoff. Counts and status labels are checked exactly.

## Limits

These checks do not prove SuMPE's i.i.d. theorem for changing or dependent
data, certify its learned acceptance as a posterior upper bound, or provide
a valid dependent-sample confidence set. The finite-grid Hoeffding/DKW proof
is specific to independent evaluation observations and matching i.i.d.
calibration. The dependent iid-DKW output is deliberately diagnostic only.
No allocation, detector, oracle estimator, or 14-agent game is run.
