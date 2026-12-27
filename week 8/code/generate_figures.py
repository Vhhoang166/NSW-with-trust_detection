"""Plot saved estimates and replay sharing without collecting new scores."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"week8-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from consensus_experiment import ROOT, sharing_path, summarize


SHARING_STEPS = 10
TABLE_STEPS = (0, 1, 2, 5, SHARING_STEPS)


def sharing_results(data, figures, images):
    path = sharing_path(data["local"][..., -1], data["weights"], SHARING_STEPS)
    np.testing.assert_allclose(path[..., 1], data["shared"][..., -1], atol=1e-14, rtol=0)
    ranges = np.ptp(path, axis=2).mean(axis=0)
    errors = np.abs(path-data["rates"][None, :, None, None]).mean(axis=(0, 2))
    steps = np.arange(SHARING_STEPS+1)
    with (figures/"sharing_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("true_rate", "sharing_steps", "mean_range_pp", "mae_pp"))
        for target, rate in enumerate(data["rates"]):
            for step in steps:
                writer.writerow((rate, step, 100*ranges[target, step], 100*errors[target, step]))

    fig, ax = plt.subplots(figsize=(6, 2.16), layout="constrained")
    for target, color, marker, style in ((0, "#245c99", "o", "-"), (1, "#ad3a3a", "s", "--")):
        ax.plot(steps, 100*ranges[target], color=color, marker=marker, ls=style, lw=1.6, ms=4,
                label=f"True rate {data['rates'][target]:.0%}")
    ax.set(xticks=steps, ylim=(0, None))
    ax.set_xlabel("Sharing steps (no new scores)", fontsize=12)
    ax.set_ylabel("Gap between agents (percentage points)", fontsize=12,
                  rotation=0, ha="left", va="bottom")
    ax.yaxis.set_label_coords(0, 1.04)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, fontsize=11)
    fig.savefig(figures/"sharing_steps.png", dpi=220, bbox_inches="tight")
    fig.savefig(figures/"sharing_steps.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    shutil.copyfile(figures/"sharing_steps.png", images/"sharing_steps.png")

    rows = []
    for step in TABLE_STEPS:
        values = 100*np.r_[ranges[:, step], errors[:, step]]
        rows.append(f"{step} & " + " & ".join(f"{value:.3f}" for value in values) + r" \\")
    return "\n".join(rows)


def generate(results, figures, document):
    metadata = json.loads((results/"metadata.json").read_text())
    with np.load(results/"observations_and_estimates.npz") as saved:
        data = {key: saved[key] for key in ("rates", "local", "shared", "weights")}
    summary = summarize(data)
    rounds = metadata["rounds"]
    first = 50 if rounds >= 100 else 1
    time = np.arange(first, rounds + 1)
    styles = ["#245c99", "#ad3a3a", "#198466", "#8651a4", "#ad690e"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.1), layout="constrained",
                             sharex=True, sharey="row")
    for row, (pair, rate) in enumerate(zip(axes, data["rates"])):
        upper = max(rate, *(data[key][0, row, :, first-1:].max() for key in ("local", "shared")))
        lower = min(rate, *(data[key][0, row, :, first-1:].min() for key in ("local", "shared")))
        for ax, key, title in zip(pair, ("local", "shared"), ("Before sharing", "After sharing")):
            for agent, (line, color) in enumerate(zip(data[key][0, row, :, first-1:], styles), start=1):
                ax.plot(time, line, color=color, lw=1.02, alpha=.9, label=f"Agent {agent}")
            ax.axhline(rate, ls="--", lw=1.45, color="#202020", zorder=5, label="True rate")
            ax.set(title=f"Target {row+1}: true rate {rate:.0%} | {title}",
                   ylim=(lower-.035, min(1.04, upper+.035)), xlim=(first, max(first+1, rounds)))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(alpha=.22)
            ax.spines[["right", "top"]].set_visible(False)
        pair[0].set_ylabel("Estimated attack rate")
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
    figures.mkdir(parents=True, exist_ok=True)
    document.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures/"before_after.png", dpi=220)
    fig.savefig(figures/"before_after.svg", metadata={"Date": None})
    plt.close(fig)
    images = document/"images"
    images.mkdir(exist_ok=True)
    shutil.copyfile(figures/"before_after.png", images/"before_after.png")

    rows = []
    notes = []
    final_ranges = [np.ptp(data[stage][..., -1], axis=-1).mean(axis=0)
                    for stage in ("local", "shared")]
    for index, rate in enumerate(data["rates"]):
        values = [100*stage[index] for stage in final_ranges]
        values.extend(100*summary[key][index, -1] for key in ("local_mae", "shared_mae"))
        rows.append(f"{rate:.0%}".replace("%", r"\%") +
                    " & " + " & ".join(f"{value:.3f}" for value in values) + r" \\")
        notes.append(values)
    macros = {
        "RoundCount": f"{rounds:,}", "TrialCount": str(metadata["trials"]),
        "PlotStart": str(first), "TableRows": "\n".join(rows),
        "ZeroLocalRange": f"{notes[0][0]:.3f}", "ZeroSharedRange": f"{notes[0][1]:.3f}",
        "ThirtyLocalRange": f"{notes[1][0]:.3f}", "ThirtySharedRange": f"{notes[1][1]:.3f}",
        "ZeroError": f"{notes[0][2]:.3f}",
        "ThirtyLocalError": f"{notes[1][2]:.3f}", "ThirtySharedError": f"{notes[1][3]:.3f}",
        "SharingRows": sharing_results(data, figures, images),
    }
    (document/"results.tex").write_text("\n".join(
        rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"visualization/results")
    parser.add_argument("--figures", type=Path, default=ROOT/"visualization/figures")
    parser.add_argument("--document", type=Path, default=ROOT/"document/Week8_Main_Report_LaTeX")
    args = parser.parse_args()
    generate(args.results, args.figures, args.document)
