# Week 5: attack-rate estimation before allocation

This folder is independent of the game/allocation runner. It imports neither
`NSW_FrankWolfe.py` nor any detector. Existing Week 1–4.5 code is unchanged.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 rate_estimation_experiment.py
```

The default run evaluates 20 independent histories per scenario/rate cell,
three separation cases, seven true rates, and at most 2,000 observations.
It uses two worker processes and a separate 500-history-per-cell interval
coverage experiment. The runner refuses to overwrite completed or partially
recorded experiment metadata. For another run, use a fresh `--output-dir`.

Outputs are under `../visualization/rate_estimation/` and the English report
under `../document/`, resolved relative to this code folder, not the shell
working directory.

## Regenerate figures/report without simulation

```bash
python3 rate_estimation_report.py
python3 validate_outputs.py
```

## Contents

- `rate_estimation.py`: simulation, raw estimators, and the CDF confidence set.
- `rate_estimation_experiment.py`: independent histories, summaries, coverage
  validation, and execution provenance.
- `rate_estimation_report.py`: figures and English HTML from saved results only.
- `validate_outputs.py`: independent result checks.
- `package_week5.py`: self-contained ZIP and SHA-256 integrity manifest.
- `tests/`: numerical, interface, independence-stream, and failure-accounting tests.
- `trust_mpe.py`, `trust_calibration.py`, and `vendor/`: copies of the existing
  Week 4.5 observation-estimation components, not imports from the old week.

Original MPE uses F and reference H. The learned/calibrated comparators also
use independently labeled H/G calibration and assume class-conditional
stationarity. Histogram MLE is a comparator, never a replacement for failed
SuMPE. The oracle uses the true rate and laws and is diagnostic only.

Intervals for an individual history's true p are a new, conservative,
pointwise CDF-DKW construction, not native SuMPE intervals. Student-t intervals
for the mean estimator output over repeated histories are different and are
labeled separately. See `../document/UNCERTAINTY_AND_ASSUMPTIONS.md`.

## Standalone review package

Extract `../document/Week5_Standalone_Reviewed.zip`, enter its `code/` folder,
install requirements, then run `python3 validate_outputs.py` and
`python3 -m unittest discover -s tests -v`. No repository-root migration file
or sibling weeks are needed; the extracted parent folder can be renamed.
The audit retains historical execution hashes. Only the runner's path settings
differ from the archived execution source; its calculation AST is checked.
The report generator is checked against the current report manifest.
Do not interpret a passing audit as equality of all historical/current hashes.

The manifest detects subsequent edits. SVG IDs and metadata are deterministic
so unchanged saved data and code regenerate identical report artifacts.
After intentional report edits, regenerate the report, synchronize LaTeX figure
copies/provenance, and build a new manifest with `python3 package_week5.py`.
Do not rebuild a manifest merely to bypass an unexpected integrity failure.
