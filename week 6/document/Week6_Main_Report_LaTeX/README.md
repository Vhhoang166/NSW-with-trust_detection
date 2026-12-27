# Week 6 main report

Edit `main.tex`. It combines the original study and the Markov-label extension
in a single four-page report. Both result tables identify Estimated SuMPE and
state the distribution parameters, observation count and number of histories.

The canonical PDF is `../Week6_Meeting_Brief.pdf`. From `../../code/`, export it:

```bash
python3 build_week6_brief_pdf.py
```

The exporter uses the app's bundled Tectonic, or Tectonic on PATH. On a fresh
TeX cache, add `--allow-downloads` to obtain standard font resources. No
simulation or estimator is run. Latin Modern fonts are embedded in the PDF;
body text is left aligned to avoid stretched spaces from full justification.

The three figures in `images/` are unchanged copies of the saved plots. Tables
were checked against the original and Markov summary CSVs. This is the report
to send; the HTML reports remain supporting material. The previous PDF and
ReportLab exporter are archived under `../revisions/2026-11-04/before_latex/`.
