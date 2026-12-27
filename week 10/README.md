# Week 10: many agents, many attackers - who is lying?

The report to send is `document/Week10_Main_Report.pdf` (editable source:
`document/Week10_Main_Report_LaTeX/main.tex`). It follows the last
meeting (after the Week 9 report) and its whiteboard:

1. **Answers to the meeting questions** about Week 9 (what MAE, "Own", "Central"
   mean; Week 8 vs Week 9 step by step; do the agents reach the same value?).
2. **New setting.** An undirected network of legitimate (T) and malicious (M)
   agents. An edge means two agents can talk and can observe each other.
   Assumptions from the whiteboard: everyone knows the graph (A1); the
   legitimate agents are connected (A2); every malicious agent has at least one
   legitimate neighbor (A3); if I observe an agent directly, I use only my own
   estimate of it (A4). Malicious agents also send false values.
3. **What each agent does each round** (pseudocode) and **example weight tables**
   for agent T1 in network A, so the procedure can be checked by hand.
4. **Three example networks** (whiteboard style, ring, random) and four sharing
   rules (one hop like Week 8, relay, relay with smoothing, relay from closer
   neighbors), each with four trust modes (detect with epsilon = 5%, detect +
   message check, oracle, trust everyone). Our two ideas are "relay from closer
   neighbors" (distance counted on paths that avoid agents believed malicious)
   and the "message check" (drop a neighbor whose messages differ by more than
   20 pp from what I see myself).
5. **Statistics vs consensus.** Every network is run twice on the same data:
   once with the estimated rates (MLE) and once where direct observers are given
   the TRUE rates (`exact_*` runs). Who is kept is decided from the MLE in both
   runs, so the trust decisions are identical; any error left with true inputs is
   added by the network. Labels are fixed (the M agents are malicious);
   epsilon is only the decision threshold.
6. **epsilon sweep** (3, 5, 8, 10%) on network C, with and without the message check.
7. **Scenario 2:** a malicious agent behaves for 1,000 rounds and then attacks
   30% of the time; keeping all scores vs forgetting (0.995, 0.99 per round).

## Folders

- `code/week10_core.py`: networks, assumption checks, simulation, sharing rules (standalone).
- `code/week10_experiment.py`: runs all experiments (paired seeds).
- `code/generate_figures.py`: figures and `results.tex` from saved results.
- `code/test_week10.py`: unit tests.
- `code/build_report_pdf.py`: compiles the LaTeX report with Tectonic.
- `visualization/results/`: one NPZ per experiment, example weights (`fixed_A_weights.pkl`), `metadata.json`.
- `visualization/figures/`: PNG/SVG figures.

## Commands (from `week 10/`)

```sh
python3 -m pip install -r code/requirements.txt
python3 -m unittest discover -s code
python3 code/generate_figures.py
python3 code/build_report_pdf.py
```

A fresh run needs a new, empty output folder (a few minutes with 8 workers):

```sh
python3 code/week10_experiment.py --output visualization/new_run
```

To rerun only some jobs into the saved folder (same trials, rounds and seed),
e.g. the sleeper scenario:

```sh
python3 code/week10_experiment.py --only sleeper
```

The saved run uses seed `20261214`, 100 trials and 2,000 rounds. Every rule
and trust mode runs on the same simulated scores, so they are paired.
