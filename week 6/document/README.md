# Week 6 documents

`Week6_Experimental_Protocol.md` defines the target, the three cases,
the proposed dependence model, pairing, and uncertainty assumptions.

`Week6_Results_Summary.md` gives the first numerical findings and limitations.
`VALIDATION_REPORT.md` records the checks and execution-source history.

`Week6_Meeting_Brief.pdf` is the single four-page report to send: target,
mean/MAE/SD, uncertainty limits, and the Markov extension. It is now generated
from `Week6_Main_Report_LaTeX/main.tex`, with embedded Latin Modern fonts.
Both result tables explicitly identify Estimated SuMPE and state the setup.
The older PDF/exporter are archived under `revisions/2026-11-04/before_latex/`.
The supporting main HTML keeps the three original findings in the foreground and all
other figures/tables in an expandable appendix. The Markov-label experiment
has its own report under `markov_attack_labels/`, with separate data and figures.
Pre-revision source/audit snapshots are under `revisions/2026-11-04/`.

After running the experiment, open
`Week6_Time_Average_Estimation_Report.html` for figures and results in English.
It embeds its figures and works offline. Individual data and tables are in
`../visualization/time_average_estimation/`, separate figures in
`../visualization/figures/`.

The full run is separate from any smoke test, whose files are in the
`smoke_test/` subfolders. Neither run uses allocation or detection.
