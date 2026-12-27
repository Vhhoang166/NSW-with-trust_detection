# Week 6: time-average attack-rate estimation

The experiment separates three cases: fixed-rate independent observations,
changing-rate independent observations, and fixed-rate AR(1)-dependent trust
observations. Each history represents one agent. No allocation or detection
code is run.

- `code/`: standalone setup, experiment runner, report generator, and tests.
- `document/Week6_Experimental_Protocol.md`: target, proposed dependence model,
  paired design, and uncertainty assumptions.
- `document/Week6_Time_Average_Estimation_Report.html`: results and embedded figures.
- `document/Week6_Results_Summary.md`: concise numerical findings.
- `document/Week6_Meeting_Brief.pdf`: single four-page report to send.
- `document/Week6_Main_Report_LaTeX/main.tex`: its editable LaTeX source.
- `document/markov_attack_labels/`: separate Markov-label extension report.
- `visualization/time_average_estimation/`: raw arrays, estimates, summaries,
  failure records, coverage checks, and validation results.
- `visualization/figures/`: separate PNG/SVG figures.
- `visualization/markov_attack_labels/`: new Markov data and independent audit;
  `visualization/markov_figures/` contains its figures.

The target is the cumulative average of the generating probabilities, not
the instantaneous rate or the realized attack fraction. Dependent observations
are not assigned the independent-sample confidence guarantee.

From `code/`:

```bash
python3 -m unittest discover -s tests -v
python3 rate_estimation_experiment.py
python3 validate_outputs.py
```

To regenerate only figures and the report, use
`python3 rate_estimation_report.py`. Recorded result folders are not overwritten;
choose fresh output/report paths for another run. Smoke-test files are clearly
separate from the default 20-history experiment.

The original run is preserved. The updated validator permits floating-point
roundoff while keeping labels, schedules, counts and statuses exact; see
`document/VALIDATION_REPORT.md` and `code/validator_revision.json`.
The Markov extension adds dependence in attack actions with independent
noise, separately from the original AR(1) observation-noise experiment.
