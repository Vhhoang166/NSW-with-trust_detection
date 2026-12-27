# Week 7 report

`main.tex` is the source of the single report `../Week7_Main_Report.pdf`.
It has four main pages, a separate References page and two supplements.
Images are ordinary local files in `images/`; the project is portable.

To edit wording, change `main.tex` and run `python3 build_report_pdf.py` from
`../../code/`. To rebuild figures and tables from saved data, use
`generate_report.py` first; that command rewrites the generated TeX source.

The main study contains all four rate/noise combinations. Markov labels are
supplementary only. The report labels both result tables with their method
and setup, distinguishes the target from current and realized rates, explains
Figure 3's noise/labels/lag, and does not claim a dependent-data confidence set.
Latin Modern fonts are embedded, with left-aligned body text.
