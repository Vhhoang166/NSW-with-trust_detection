# Week 7 code

This folder is self-contained. The Week 5 estimator implementation and vendor
files are frozen local copies inherited through Week 6; there is no runtime
import of another week. `week6_origin.json` records the original file hashes
before changes to the Week 7 simulator/runner/audit.

## Files

- `rate_estimation_setup.py`: four-case simulation, targets and external sets.
- `rate_estimation_experiment.py`: independent paired blocks, inference and summaries.
- `validate_outputs.py`: source/data integrity, replay, summaries and interval policy.
- `generate_report.py`: figures, table exports and LaTeX from saved results only.
- `build_report_pdf.py`: exports saved LaTeX, without inference or rewriting the source.
- `tests/`: 29 tests covering inherited behavior and the fourth case.

## Reproduce

From this folder with Python 3.11+ and requirements installed:

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 rate_estimation_experiment.py
python3 validate_outputs.py
python3 generate_report.py
python3 build_report_pdf.py
```

The recorded run already exists. The experiment refuses to overwrite its
metadata. For a fresh run, choose `--output-dir ../visualization/new_run`.
Pass the same output directory to the validator and report generator. The
report template describes the prescribed 20-history, 2,000-observation,
rho=0.8 setup with all three H/G pairs. For another report source folder,
pass `--project-dir` to the generator.

The default run uses 2 workers, seed 20261102, 20 histories per pair, 2,000
observations, calibration/reference samples of 4,000 each, and 200 held-out
coverage blocks per pair. It takes about five minutes on the measured Mac.

A small pipeline check is separate from the main experiment:

```bash
python3 rate_estimation_experiment.py --smoke
python3 validate_outputs.py --output-dir ../visualization/smoke_test
```

The existing smoke result also refuses to be overwritten. It has 2 histories,
300 observations and one H/G pair, and is not a substantive result.

## Reporting only

`generate_report.py` regenerates `main.tex` and figures from the recorded CSV/NPZ
files, so it overwrites manual edits to that generated source. To edit prose
without rebuilding data/figures, edit `main.tex` and run `build_report_pdf.py`.

PDF export uses the app's bundled Tectonic on this Mac, or Tectonic on PATH.
Use `--engine /path/to/tectonic` to select another executable. A fresh cache may
need `--allow-downloads` for standard TeX resources. No experiment is run by
either presentation command. Latin Modern fonts are embedded in the PDF.

Point-estimator source hashes remain tied to execution. Presentation files
are excluded from calculation-source hashes and have their own report manifest.
The audit uses raw floating tolerances atol=1e-14, rtol=1e-13; labels, schedules,
counts and statuses stay exact. No 95% confidence set is claimed for either
AR(1) case. The old iid-DKW result is saved only as a diagnostic there.
