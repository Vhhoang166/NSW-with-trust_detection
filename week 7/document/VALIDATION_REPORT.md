# Week 7 validation

- 29 tests pass, including all inherited regression checks and seven tests
  specific to the four-case design, the formal combined observation model,
  correct prefix targets, shared labels/noise, rho=0 reduction and CI policy.
- The separate smoke test passes: 8 case-histories, 192 estimates, 13 retained
  failures, 96 summaries and coverage replay.
- The full experiment has 60 independent paired blocks, 240 case-histories,
  24,000 checkpoint estimates and 1,200 summaries.
- Raw numerical arrays replay within atol=1e-14, rtol=1e-13. Labels and
  probability schedules are exact. All recorded sample hashes are exact.
- Case 4 has the same labels/schedule/targets as Case 2 and the same AR(1)
  noise as Case 3. These pairings are checked exactly.
- Targets, current probabilities, realized fractions and errors are
  recomputed. Every cell has 20 attempts and failures remain explicit.
- All 1,200 summaries and 6,000 shared external-set calculations are
  recomputed. Neither AR(1) case receives a primary 95% confidence set.
- The full held-out coverage experiment is replayed. Counts and statuses
  are exact, with small floating tolerances only for numerical values.
- The first three freshly rerun cases reproduce all 900 Week 6 summary rows
  exactly (maximum numerical difference zero). See `week6_comparison.json`.
- All 401 failures are SuMPE outputs: 356 insufficient-retained-sample and
  45 no-retained-sample failures, occurring at prefixes of 50-700 observations.
  All methods succeed in every final 20-history cell.

The calculation-source manifest is fixed at execution. Figure/report/PDF
generators are presentation files with a separate report manifest. The
frozen Week 5 estimator copies and the Week 6 source origins are recorded.
No runtime import from an older week is required.

The Markov-label supplement is explicitly reused Week 6 data, with its own
reuse manifest and origin audit. It is not a newly run Week 7 case.
These checks validate recorded computations, not convergence or the extension
of SuMPE's iid theory to correlated data. The learned acceptance is not
certified as an upper bound, and no dependent-sample CI is proved here.

The report has four main pages, a full References page with in-text citations,
and two supplementary pages. The final font/layout audit is stored in the
LaTeX project. The previous weeks' files are checked unchanged before publish.
