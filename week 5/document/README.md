# Week 5: attack-rate estimation

Open **Week5_Attack_Rate_Estimation_Report.html** for the full English report.
It embeds seven scientific figures for offline viewing and seven downloadable
CSV tables. Separate SVG/PNG files are in `../visualization/figures/` and CSV tables in `../visualization/tables/`.

## Main experiment

- Model: `F=(1-p)H+pG`, with p constant within each history.
- True rates: 0, 0.2, 0.4, 0.5, 0.6, 0.75, 1.
- Gaussian mean parameters H/G: 0.63/0.52, 0.70/0.30, 0.80/0.30.
- Gaussian SD: 0.14; observations are clipped to [0,1].
- Twenty independent histories per scenario/rate cell; 420 main histories.
- Up to 2,000 evaluation observations, with independent reference H and
  labeled H/G calibration, 4,000 observations in each set per history.
- Calibrated methods every 25 observations from 50; TIcE/SuMPE at 13 checkpoints.
- No detection thresholds, fallback values, allocation, or NSW experiment.

## Direct answer at true p=0.75, n=2,000

| H/G means | Estimated SuMPE mean | Between-history SD | MAE | Failures |
|---|---:|---:|---:|---:|
| 0.63 / 0.52 | 0.7477 | 0.0362 | 0.0278 | 0/20 |
| 0.70 / 0.30 | 0.7656 | 0.0247 | 0.0207 | 0/20 |
| 0.80 / 0.30 | 0.7559 | 0.0135 | 0.0125 | 0/20 |

These are means over independent histories, not individual-agent estimates.
The report also contains the full true-rate grid, individual-history trajectories,
conditional-on-success error summaries, and complete failure accounting.

## Uncertainty

The SuMPE paper does not supply an immediately usable finite-sample 95% rate
interval for this TIcE implementation. The report distinguishes:

1. Between-history SD.
2. Approximate Student-t CI for the mean estimator OUTPUT over histories.
3. An added conservative, pointwise CDF-DKW confidence set for one history's p.

The added set uses independent labeled H/G calibration and assumes matching
stationary class-conditional laws. It is not a native SuMPE interval or an
anytime-valid sequence. Separate validation uses 500 fresh histories per
scenario/rate cell (10,500 total), checking n=100, 500, and 2,000. Observed
coverage is 99.4–100%, consistent with conservatism. The current-gap p=0.75
main experiment has mean interval width about 0.335, so a near-correct average
estimate must not be confused with a narrow interval for an individual history.

See **UNCERTAINTY_AND_ASSUMPTIONS.md** for the derivation and paper comparison.

## Files and commands

Source is in `../code/`; complete results are in
`../visualization/rate_estimation/`. The report can be regenerated without
running estimation again:

```bash
cd "/Users/tam1611/Desktop/Sarper Aydin/NSW-with-trust_detection/week 5/code"
python3 rate_estimation_report.py
```

Use Python 3.11+ with the listed requirements installed. For a separate setup:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python validate_outputs.py
```

The completed run took about 283 seconds using two workers. Running
`rate_estimation_experiment.py` again requires a fresh `--output-dir`; the
runner refuses to overwrite existing experiment metadata. All Week 1–4.5
source and outputs have been preserved.

## Reviewed HTML, LaTeX, and portable package

The open `Week5_Main_Report_LaTeX/main.tex` and the HTML report now give the
same prominent mean-output versus single-history interval example, explicit
SuMPE p=1 success counts beside Figure 2, and direct separation/bias findings.
The interval for history 0 is external CDF-DKW, not a native SuMPE interval.

`Week5_Standalone_Reviewed.zip` contains this entire week without a virtual
environment or caches. Its validator uses package-local executed-source
snapshots, not a missing repository-root migration record. The old generator
and manifest are preserved under `provenance_history/`; the active manifest
identifies the revised renderer. Historical execution hashes remain unchanged.
See `VALIDATION_REPORT.md` for tolerances, checks, and limitations. No main or
coverage experiment was rerun for this review.

## October 21: shorter professor-facing report

The LaTeX main section is now limited to 4-5 pages, with Figures 1-3,
a short result table, the two-interval example, and essential assumptions.
Scientific supporting material follows in appendices. Implementation and
provenance details are in `Week5_Technical_Notes.md`. The HTML remains the
earlier detailed report.

`Week5_Progress_Report_Package.zip` contains this current LaTeX revision.
The earlier `Week5_Standalone_Reviewed.zip` is retained unchanged as the
October 17 historical snapshot. No experiment code or raw results changed.
