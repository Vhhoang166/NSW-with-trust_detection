# Week 5 main report (LaTeX)

Open this project folder in the built-in LaTeX editor. `main.tex` is the main
document, with an automatic PDF preview after compilation.

- `main.tex`: a professor-facing main report (4-5 pages), then clearly separated
  scientific appendices. The compiler checks the main-section length.
- `tables/`: table fragments taken from existing Week 5 results.
- `images/`: copies of the seven report PNG figures; Figure 2 explicitly labels
  the SuMPE p=1 successful/attempted counts.
- `provenance.json`: hashes of source result files and copied figures.

The project is self-contained. It does not import or run experiment code.
Both HTML and LaTeX were revised from the same frozen experiment outputs.
No main/coverage experiment was rerun. Calculation source is unchanged;
only runner directory defaults and validation/report packaging were revised.

## October 21 progress-report revision

The main text now follows objective, setup, final accuracy, observation growth,
and uncertainty/assumptions. Figures 1-3 and a short six-row result table remain
in the main text. MAE, interval width, coverage, oracle, full result tables, and
the CDF-DKW derivation are in the appendices.

Implementation settings and validation/provenance explanations are in
`../Week5_Technical_Notes.md`. The HTML remains the earlier detailed version;
neither its generator nor experiment code was changed for this revision.
The previous LaTeX source is preserved in
`../provenance_history/main_before_progress_revision.tex.txt`.
