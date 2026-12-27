# Week 9: smoothing, sharing, and why the estimates can still be off

The report to send is `document/Week9_Main_Report.pdf` (editable source:
`document/Week9_Main_Report_LaTeX/main.tex`). It answers the questions from
the 1 December meeting:

1. **How each estimator updates when one score arrives** (histogram MLE,
   calibrated CDF, estimated SuMPE), each with a one-sentence plain-language
   summary. The calibrated CDF has the same weighted-average form as
   the proposed smoothing with step 1/t (but averages a new-score term); SuMPE equals the histogram MLE plus rejection noise and a TIcE factor
   (checked on the saved Week 7 estimates). The one-score versions (online EM,
   one-score Newton), Fisher information and SuMPE steps are in Appendix A.
   Method comparisons quote paired standard errors (same trials for every method).
2. **Why estimates can still miss the true rate.** Part of the remaining error is
   shared by all agents: one calibration sample, the same attack actions,
   and the 0 boundary. Sharing and smoothing remove only differences between
   agents. Without those, the error is close to a large-sample approximation
   for the current amount of data.
3. **The proposed smoothing then sharing**, with decreasing (1/t) and constant
   steps, compared with Week 8 and a new rule: share bin counts, then fit.
4. **Changing attack rate** (Week 7 schedule 0.8 -> 0.2 -> 0.5): when each
   step size works.
5. **Partial observation**: each target is scored by only two of five agents.

## Folders

- `code/week9_core.py`: simulation, estimators, sharing rules (standalone).
- `code/week9_experiment.py`: runs all seven experiments (paired seeds).
- `code/generate_figures.py`: figures, CSV tables and `results.tex` from saved results.
- `code/test_week9.py`: 10 unit tests.
- `code/build_report_pdf.py`: compiles the LaTeX report with Tectonic.
- `visualization/results/`: one NPZ per experiment, `final_round_summary.csv`,
  `metadata.json` (configuration, timings, SHA-256), `week7_sumpe_check.json`.
- `visualization/figures/`: PNG/SVG figures and the CSV tables behind Tables 1-4.

## Commands (from `week 9/`)

```sh
python3 -m pip install -r code/requirements.txt
python3 -m unittest discover -s code
python3 code/generate_figures.py
python3 code/build_report_pdf.py
```

These redraw from the saved run. A fresh run needs a new, empty output folder
(about 2 minutes with 7 workers):

```sh
python3 code/week9_experiment.py --output visualization/new_run
```

The saved run uses seed `20261119`, 100 trials and 2,000 rounds. Trial `k`
uses the same random streams as Week 8 trial `k`, so the first 20 trials of
`fixed_baseline` reproduce Week 8's Table 1 exactly (recorded in
`metadata.json` under `week8_reproduction`).

In each NPZ, `final` has dimensions method, trial, target, observer;
`trajectory` (trial 1 only) and the trial-averaged curves (`mae_pbar`,
`mae_pcur`, `spread`, `mean_estimate`, ...) have dimensions method, target,
(observer,) round. `pbar` is the average generating probability so far and
`pcur` the current one. The schedule and labels are used only for evaluation.
The "exact calibration" and "independent actions" experiments are diagnostics,
not realistic settings.

No allocation, detector or malicious messages are run yet; Weeks 1-8 are unchanged.
