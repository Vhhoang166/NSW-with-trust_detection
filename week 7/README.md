# Week 7: changing attack probability with correlated noise

The report to send is `document/Week7_Main_Report.pdf`. Its editable source is
`document/Week7_Main_Report_LaTeX/main.tex`. The PDF contains four main pages,
a separate References section, and supplements for the other H/G pairs,
the previously run Markov-label extension and paired error comparisons.

The fourth main case combines the existing 0.8 -> 0.2 -> 0.5 schedule with
stationary AR(1) noise. Attack labels remain independent, and the label and
noise processes are independent of each other. Calibration, estimators,
20 histories per distribution pair and 2,000 observations are unchanged.

In the current-gap combined case, SuMPE's final mean is 0.5125 against
target 0.5, with MAE 0.0539 and SD 0.0639 (20/20 successful). Error is higher
than with changing rate alone but lower than with fixed-rate AR(1) noise in
this run. Both paired SuMPE intervals for those differences include zero.
The report shows how many histories contributed at each checkpoint.

- `code/`: standalone simulation, experiment runner, audit, figures and PDF export.
- `visualization/four_cases/`: the new four-case run, raw arrays and validation.
- `visualization/figures/`: PNG/SVG plots used in the report.
- `visualization/reference_week6/`: original summary/metadata used to check controls.
- `visualization/supplementary_markov/`: explicitly reused Week 6 data, not Case 4.
- `document/EXPERIMENTAL_PROTOCOL.md`: setup and interpretation details.
- `document/VALIDATION_REPORT.md`: completed checks and practical limits.

No allocation, detector, adaptive attack or random probability schedule is run.
Week 6 and the older weeks are unchanged.
