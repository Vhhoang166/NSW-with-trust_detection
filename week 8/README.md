# Week 8: Local estimation and neighbor averaging

The report to send is `document/Week8_Main_Report.pdf`. It summarizes the
three Week 7 methods, gives the per-round pseudocode, and answers the agreement
and accuracy questions separately. Week 8 runs only Histogram MLE; this
implementation uses the same binning, smoothing, calibration separation
check, and objective as Week 7 with cumulative counts and a batched solver.

- `code/`: experiment, figure generation, five unit tests, and PDF export.
- `visualization/results/`: raw data and estimates in NPZ, one summary row
  per object and round, and run metadata and checksums.
- `visualization/figures/`: PNG and SVG plots, plus `sharing_summary.csv`
  (mean max-minus-min disagreement and MAE by sharing step).
- `document/Week8_Main_Report_LaTeX/`: editable source and its assets.

From the Week 8 folder:

```sh
python3 -m pip install -r code/requirements.txt
python3 -m unittest discover -s code
python3 code/generate_figures.py
python3 code/build_report_pdf.py
```

These commands plot the saved run without running it again. The repeated
sharing comparison starts from the final-round local estimates and applies
ten sharing steps without collecting new scores. For a fresh
run, use a new output directory (the runner refuses to overwrite one):

```sh
python3 code/consensus_experiment.py --output visualization/new_run
```

The saved run uses seed `20261119`, 20 trials and 2,000 rounds. In the NPZ,
the score and estimate dimensions are trial, object, observer, round;
attack actions have no observer dimension. The averaging matrix has
receivers as rows and senders as columns. The simulator saves the truth
for evaluation only, and the two outside objects never act as senders.
