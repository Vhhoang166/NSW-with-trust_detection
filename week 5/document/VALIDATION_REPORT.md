# Week 5 validation

## October 21 presentation-only revision

The open LaTeX report now has a 4-5-page main section followed by scientific
appendices; the built-in compiler checks this main-section page limit.
Implementation and provenance explanations moved to Week5_Technical_Notes.md.
The old source is preserved in provenance_history. Existing statistics, PNG
figures, experiment code, and the detailed HTML report are unchanged.
The new Week5_Progress_Report_Package.zip carries the current LaTeX revision;
Week5_Standalone_Reviewed.zip remains the October 17 historical snapshot.
No main or coverage simulation was rerun.

## Checks performed

- The original 12 statistical tests pass, covering deterministic independent stream roles,
  random rather than fixed attack counts, clipped moments, exact CDF inversion,
  unequal uncertainty radii, nonidentification, the histogram root/EM agreement,
  learned-method input visibility, explicit zero-retention failure, correction
  before complementation, preservation of NumPy global RNG state, failure
  denominators, and binomial coverage intervals.
- Six additional validation/provenance regression tests pass (18 total).
  They accept only negligible Student-t endpoint roundoff, reject material
  endpoint changes and changes to other statistics, verify path-only AST
  equivalence, and reject unrecorded source changes/missing executed snapshots.
- 82,740 attempted checkpoint estimates checked; 4,137 summaries independently
  recomputed from the raw CSV.
- All scenario/rate/method final cells contain 20 attempted histories.
- Successful estimates are finite and in [0,1]; signed and absolute errors
  recompute correctly against generating p.
- All 2,228 failed estimates remain explicit with no numeric rate substituted.
  Their counts include correlated checkpoints and are not independent trials.
- Confidence-set endpoints, coverage indicators, and empty-set handling checked.
- Calibration/reference/evaluation sample hashes and disjoint RNG roles checked
  for all 420 main histories; evaluation arrays are not reused across histories.
- Historical execution hashes remain immutable. All recorded sources match
  exactly except `rate_estimation_experiment.py`, whose directory root and
  CLI output/report defaults changed. Its archived executed snapshot matches
  the recorded execution hash; calculation ASTs match after ignoring ONLY
  those three path settings. This is not a claim that all current source
  hashes equal their historical execution hashes.
- The current report generator matches the active report manifest. The old
  report manifest and matching generator snapshot are preserved separately.
- LaTeX input-data and figure-copy hashes match the current HTML report assets.
- Additional interval validation: 10,500 independent histories, evaluated at
  three checkpoints (63 separate scenario/p/n coverage cells). These checkpoints
  are not pooled as independent trials. Measured coverage ranges from 99.4% to
  100%. Exact binomial intervals for coverage are in the output table.

## Failure interpretation

Most failures are at p=1 or small n, where rejection sampling leaves zero or
fewer than 30 F observations. At n=2,000, oracle SuMPE fails for all 60 p=1
histories. Estimated SuMPE fails for 54/60 p=1 histories, leaving only six
successful estimates across the three cases. Conditional means at this endpoint
must not be interpreted as reliable across-history performance.
The Figure 2 endpoint labels make the per-case denominator explicit: 6/20,
0/20, and 0/20 successful, respectively. The mean near 0.96 uses only six
successful attempts. No mean is imputed for either 0/20 case.

At p=0.75, n=2,000, estimated SuMPE succeeds in all 20 histories in each case.
No fallback estimates or carried-forward values are used anywhere in Week 5.

## Report verification

All seven figures were visually inspected. Browser checks verify offline image
decoding, seven tables and nine report sections, table filtering, figure zoom,
and desktop/mobile layouts without horizontal page overflow or JavaScript
errors. Check results are in `html_validation.json`.

The main text in both report types now includes the current-gap p=0.75,
n=2,000 example: mean output 0.7477 with approximate mean-output interval
[0.7307,0.7646], versus history-0 SuMPE estimate 0.7385 and external CDF-DKW
rate set [0.5574,0.9196]. The latter is not supplied by SuMPE.

## Standalone validation and numerical tolerance

The ZIP includes executed-source snapshots and an integrity manifest and
does not require the repository-root `FOLDER_MIGRATION.json`. The historical
migration record is retained locally only as background provenance.
Validation checks raw errors, recomputes all summaries, checks source history
and the active renderer manifest, and verifies the included file checksums.
Checksums provide file integrity, not external authentication or a signature.

Only `mean_estimate_ci95_low/high` use absolute tolerance 1e-10 to accommodate
cross-version Student-t quantile roundoff. Other floating-point statistics
retain absolute tolerance 1e-12; relative tolerance is zero. Counts, strings,
and hashes are exact. Differences of order 1e-12 do not affect reported digits.
The extracted ZIP was tested after renaming its top-level folder, with no
repository siblings or root migration file: the validator and all 18 tests
passed. This checks standalone operation with installed dependencies, not
operation without Python/NumPy/SciPy. Validation used Python 3.13.2, NumPy
2.3.4, and SciPy 1.16.3; the additional tolerance regression exercises
cross-version-sized roundoff, rather than claiming a second SciPy installation
was tested. The open LaTeX source compiled with the built-in compiler.

The audit output `visualization/rate_estimation/validation.json` is regenerable
and excluded from the immutable package checksum list; statistical raw data,
source, and reports are included.
No main or interval-coverage experiment was rerun for this revision.

## Scope

These checks validate the implemented experiment and result accounting. They
do not certify learned acceptance as a posterior upper bound, turn oracle
results into unknown-rate evidence, or extend i.i.d. intervals to adaptive
attack histories. No allocation simulation was run. Existing Week 1–4.5
Python source was checked against its pre-task hashes and preserved.
