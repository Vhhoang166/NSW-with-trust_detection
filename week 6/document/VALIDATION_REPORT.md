# Week 6 validation

## Completed checks

- Twenty-seven unit tests pass, including time-weighted targets, phase boundaries,
  stationary AR(1) generation, zero-correlation equivalence, paired labels,
  independent random-stream namespaces, interval inversion/policy, failures,
  and the observation-only estimator interface.
- The main experiment contains 180 case-histories from 60 independent paired
  blocks. Each case/distribution cell has 20 attempted histories.
- All 18,000 checkpoint estimates are retained, including 243 explicit SuMPE
  failures at prefixes of 50-500 observations. No failure receives a numerical
  replacement from another method or an earlier checkpoint.
- Raw floating NPZ arrays reproduce within atol=1e-14, rtol=1e-13 for all
  60 main blocks. Calibration/reference streams are separate from evaluation;
  within-block case pairing is checked rather than mistaken for independence.
  Attack labels and probability schedules are compared exactly, as are counts
  and string statuses. Saved sample hashes are also checked exactly against
  historical provenance; tolerance applies to numerical replay, not silent edits
  to recorded arrays. Nonfinite floating arrays are rejected.
- Targets, instantaneous probabilities, realized fractions and errors are
  recomputed from raw arrays. Nine hundred summaries are recomputed from the
  raw CSV, with all attempted/successful/failed denominators checked.
- All 4,500 shared interval calculations are independently recomputed. Dependent
  observations have no primary single-history 95% confidence claim.
- The separate coverage simulation is replayed: 200 independent blocks per
  distribution pair, with three paired cases and three separate checkpoints.
  Coverage counts, interval widths, empty-set counts, and Monte Carlo intervals
  match the saved output. Prefixes and cases are not pooled as independent trials.
- Scientific figures and the four-page meeting PDF were visually checked.
  Browser checks confirm all embedded figures decode offline, three result tables
  in each HTML report, no desktop/mobile page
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
not rewritten after edits. The current renderer has a shorter main narrative,
an expandable appendix, and a legible coverage extract for the meeting PDF.
The validator was revised on 4 November 2026 to accept platform roundoff and
to retain strict checks on labels, schedules, counts and statuses.
The exact renderer and validator present at original execution are preserved
under `../visualization/time_average_estimation/executed_sources/`; their hashes
match the unchanged execution metadata. `../code/validator_revision.json`
identifies the execution and revised validator hashes and the tolerance policy.
The validator explicitly reports both source changes. It does not claim that
all current files equal their execution-time versions.

The pre-revision validator, renderer, audit, manifests and validation document
are preserved in `revisions/2026-11-04/`. All 80 protected original-run data,
sampling-provenance and metadata files remain byte-identical. The original
experiment was not rerun. Historical validation claims are retained only as
history; the current audit uses the stated numerical tolerance.

The audit checks floating-point summaries to absolute tolerance 1e-12, except
Student-t mean-output endpoints (1e-10). Coverage replay uses 1e-10 for numeric
roundoff. Counts and status labels are checked exactly.

## Separate Markov extension

The extension adds stationary Markov labels (p11=0.9, p01=0.1, stationary
probability 0.5) with independent Gaussian noise. It reuses the original control
and AR(1) results for comparison. New data occupy a separate output folder.

Its 60 independent blocks produce 6,000 checkpoint estimates; 49 failures are
retained. The separate audit checks source hashes, exact label decisions,
stationary marginal targets, realized rates, all 300 summaries and 1,500 shared
interval calculations. Its coverage simulation is replayed using 200 fresh
blocks per distribution pair. No primary dependent-sample confidence set is
claimed. The report also retains unsuccessful-estimate denominators.

## LaTeX report revision

The canonical meeting PDF is now generated from
`Week6_Main_Report_LaTeX/main.tex`. It combines the original study and the
Markov-label extension into one four-page report. Both tables explicitly name
Estimated SuMPE and give the H/G mean parameters, 2,000 observations and 20
histories. Values were checked against both saved summary CSVs.

All PDF text fonts are embedded Latin Modern fonts. All four rendered pages
were inspected, including the words Week and SuMPE. The source compiles with
the desktop editor and the bundled Tectonic exporter. The previous PDF and
ReportLab exporter are archived under `revisions/2026-11-04/before_latex/`.
See `Week6_Main_Report_LaTeX/pdf_validation.json` for the PDF/source hashes and
font inventory. This revision changes presentation only; no experiment was run.

## Statistical limits

These checks do not prove SuMPE's i.i.d. theorem for changing or dependent
data, certify its learned acceptance as a posterior upper bound, or provide
a valid dependent-sample confidence set. The finite-grid Hoeffding/DKW proof
is specific to independent evaluation observations and matching i.i.d.
calibration. The dependent iid-DKW output is deliberately diagnostic only.
No allocation, detector, oracle estimator, or 14-agent game is run.
