# Week 11: longer runs, and correcting the past

The report to send is `document/Week11_Main_Report.pdf` (source:
`document/Week11_Main_Report_LaTeX/main.tex`). It follows the meeting after Week 10:

1. **Do the curves settle?** The fixed-rate experiment from Week 10, extended to 20,000 rounds. The first
   2,000 rounds are exactly the Week 10 data. The one-hop ceiling is computed from the graph;
   the long-run estimate fixes each agent's own estimates at their long-run values and runs the
   network 200 more rounds (a computation, not a proof of convergence).
2. **Where the past matters.** The message check gets stuck because honest agents hold old lies
   and drop each other. "Forget" tests this explanation. Also: rebuild every 100 rounds, and a trace
   of how lies stay inside the shared values (full numbers in `visualization/results/`).
3. **Literature on correcting past information** (first pass).

## Folders

- `code/week11_core.py`: model, networks, sharing rules, simulator, limits (standalone).
- `code/week11_experiment.py`: the two 20,000-round experiments (`long_*`, `restart_*`).
- `code/week11_limits.py`: long-run estimates (`limits_*`); `--settle 400` repeats them with more rounds.
- `code/week11_correction.py`: which part of a shared value comes from lies (`correction_*`, 2,000 rounds).
- `code/generate_figures.py`: figures and `results.tex` from the saved results.
- `code/test_week11.py`: unit tests. `code/build_report_pdf.py`: builds the PDF with Tectonic.
- `visualization/results/`, `visualization/figures/`: raw results and figures.

## Commands (from `week 11/code/`)

```sh
python3 -m unittest test_week11
python3 week11_experiment.py       # about 40 minutes with 7 workers; skips finished groups
python3 week11_limits.py
python3 week11_correction.py
python3 generate_figures.py
python3 build_report_pdf.py
```

Seed `20261214` (as Week 10), 100 trials. All methods run on the same scores, so they are paired.
