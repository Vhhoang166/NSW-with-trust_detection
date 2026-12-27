# Week 6 code

This is a self-contained estimation experiment. It does not import a sibling
week, run the NSW game, or change Week 5. Its design is explained in
`../document/Week6_Experimental_Protocol.md`.

## Files

- `rate_estimation_setup.py`: simulation, targets, dependence and external sets.
- `rate_estimation_experiment.py`: paired histories, inference, summaries, coverage.
- `rate_estimation_report.py`: figures and English HTML from saved results.
- `validate_outputs.py`: audit raw arrays, true targets, errors and saved summaries.
- `validator_revision.json`: old/new validator hashes and floating replay policy.
- `markov_attack_experiment.py`: separate stationary Markov-label extension and audit.
- `markov_attack_report.py`: report and figures for that saved extension.
- `build_week6_brief_pdf.py`: exports the four-page main LaTeX report as the canonical PDF.
- `week5_estimators.py`, `trust_mpe.py`, `trust_calibration.py`, `vendor/`:
  frozen copies of Week 5 functions, not imports from Week 5.
- `tests/`: protocol and numerical regression tests.

## Run

From this folder, using Python 3.11+ with the requirements installed:

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 rate_estimation_experiment.py
python3 validate_outputs.py
```

Default: 20 independent paired blocks per distribution pair, 3 distribution
pairs, 3 cases, 2,000 observations, rho=0.8 and 200 separate coverage blocks
per distribution pair. Uses 2 workers. This is 180 case-histories, not 180
mutually independent replications. The per-cell trial count is 20.

To check the pipeline cheaply:

```bash
python3 rate_estimation_experiment.py --smoke
python3 validate_outputs.py --output-dir ../visualization/smoke_test
```

Smoke outputs are separately named and are not the main results.
Existing result metadata is never overwritten. For a new experiment, pass
fresh `--output-dir` and `--report-dir` paths. For example:

```bash
python3 rate_estimation_experiment.py --rho 0.5 \
  --output-dir ../visualization/rho_05 --report-dir ../document/rho_05
```

Figures/report only, without rerunning inference:

```bash
python3 rate_estimation_report.py
```

No per-history 95% confidence set is claimed for dependent data. The old
i.i.d. DKW construction is only a diagnostic outside the i.i.d. control.
Mean-output intervals across independent histories are a different quantity.

## Markov-label extension

```bash
python3 markov_attack_experiment.py
python3 markov_attack_experiment.py --validate
python3 markov_attack_report.py
```

The recorded extension already exists. The first command refuses to overwrite
it; for another run supply a fresh `--output-dir`. It inherits the original
run's sample sizes/checkpoints and keeps its control and AR(1) results intact.
Reports default to `../document/markov_attack_labels/` and data to
`../visualization/markov_attack_labels/`. For another output directory pass
the same `--output-dir` to the report command, with a fresh `--report-dir`.

For the meeting PDF, edit `../document/Week6_Main_Report_LaTeX/main.tex`, then
run `python3 build_week6_brief_pdf.py`. The exporter uses Tectonic, with the
app's bundled engine as the default on this Mac. Add `--allow-downloads` if a
fresh cache needs standard TeX fonts. PDF generation requires no inference.
This brief describes the recorded default 20-history,
2,000-observation experiment, not arbitrary future configurations.

The raw-array audit permits only numerical roundoff (atol=1e-14, rtol=1e-13).
Labels, probability schedules, counts and statuses remain exact. Original
execution sources and metadata remain available; validation changes do not
claim to be the code that originally produced the estimates.
