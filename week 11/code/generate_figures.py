"""Figures and LaTeX numbers (results.tex) for the Week 11 report, from the saved results."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from week11_core import RESTART_EVERY, one_hop_ceiling
from week11_experiment import load_groups, networks

ROOT = Path(__file__).resolve().parents[1]
NET_TITLE = {"A": "Network A (small)", "B": "Network B (ring)", "C": "Network C (random)"}
LEGIT_COLOR, MAL_COLOR = "#245c99", "#b3392f"
# (combo, color, line style, label): the lines of Figure 2 and the rows of Table 1.
LINES = (("relay|oracle", "#202020", ":", "Relay, oracle"),
         ("relay_closer|detect", "#8e5bb5", "-", "Closer, detect"),
         ("relay|detect", "#245c99", "-", "Relay, detect"),
         ("relay|check", "#198466", "-", "Relay, detect + check"),
         ("relay|none", "#b3392f", "-", "Relay, trust everyone"),
         ("one_hop|oracle", "#8a8a8a", ":", "One hop, oracle"),
         ("one_hop|detect", "#8a8a8a", "-", "One hop, detect"))


def half_width(values):
    """95% interval half-width of a mean over trials."""
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def style(ax):
    ax.grid(alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)


def save(fig, figures, images, name):
    fig.savefig(figures/f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(figures/f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    shutil.copyfile(figures/f"{name}.png", images/f"{name}.png")


def pc(value, digits=1):
    return f"{100*value:.{digits}f}" if np.isfinite(value) else "--"


# ---------------------------------------------------------------- figures

# Drawing positions for network C (drawing only; the simulation does not use them),
# chosen so that no edge passes over a node and no two nodes are too close.
C_POSITIONS = {"T1": (-0.03, -2.33), "T2": (-0.96, 0.41), "T3": (0.96, 0.1), "T4": (0.82, 1.06),
               "T5": (-1.28, -1.51), "T6": (1.65, -0.56), "T7": (0.12, -0.4), "T8": (2.5, -0.66),
               "T9": (0.86, -1.1), "T10": (-0.46, 1.41), "T11": (-1.43, 1.38), "T12": (-0.01, 0.55),
               "M1": (-2.5, -0.8), "M2": (-1.11, -0.56), "M3": (-0.07, -1.36), "M4": (-0.75, 2.33),
               "M5": (-1.92, 0.39), "M6": (-2.4, 1.37)}


def figure_networks(nets, figures, images):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), gridspec_kw=dict(width_ratios=(1, 1, 1.35)))
    for ax, (key, net) in zip(axes, nets.items()):
        adjacency, malicious, pos = net["adjacency"], net["malicious"], net["positions"]
        if key == "C":
            pos = np.array([C_POSITIONS[label] for label in net["labels"]], dtype=float)
        for a, b in zip(*np.nonzero(np.triu(adjacency))):
            both_bad = malicious[a] and malicious[b]
            ax.plot(*pos[[a, b]].T, color=MAL_COLOR if both_bad else "#9a9a9a",
                    ls="--" if both_bad else "-", lw=1.2, zorder=1)
        for i, label in enumerate(net["labels"]):
            bad = malicious[i]
            ax.scatter(*pos[i], s=760 if bad else 520, marker="s" if bad else "o", color="white",
                       edgecolor=MAL_COLOR if bad else LEGIT_COLOR, lw=2, zorder=2)
            text = f"{label}\n{100*net['rates'][i]:.0f}%" if bad else label
            ax.text(*pos[i], text, ha="center", va="center", fontsize=7.5 if bad else 8, zorder=3,
                    color=MAL_COLOR if bad else LEGIT_COLOR, fontweight="bold", linespacing=1.0)
        ax.set_title(NET_TITLE[key], fontsize=11)
        ax.set_aspect("equal")
        ax.margins(0.15)
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=LEGIT_COLOR, mew=2, ms=11,
                          label="Legitimate agent (never attacks)"),
               plt.Line2D([], [], marker="s", ls="", mfc="white", mec=MAL_COLOR, mew=2, ms=11,
                          label="Malicious agent (with its attack rate)"),
               plt.Line2D([], [], color="#9a9a9a", label="Edge: talk to and observe each other"),
               plt.Line2D([], [], color=MAL_COLOR, ls="--", label="Edge between two malicious agents")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.04))
    save(fig, figures, images, "networks")


def curve(ax, data, combo, color, ls, label, lw=1.7):
    ax.plot(data["rounds"], 100*data["accuracy"][data["index"][combo]].mean(0), color=color, ls=ls, lw=lw, label=label)


def figure_long(data, nets, figures, images):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    for ax, key in zip(axes, data):
        for combo, color, ls, label in LINES:
            curve(ax, data[key], combo, color, ls, label)
        ax.axhline(100*one_hop_ceiling(nets[key]), color="#d98c3a", ls="--", lw=1.1,
                   label="One-hop coverage ceiling with honest sources")
        ax.axvline(2000, color="#7a7a7a", lw=.9, ls="--")
        ax.text(1850, 3, "Week 10\nstopped here", fontsize=7.5, color="#555", ha="right")
        ax.set_xscale("log")
        ax.set_xlim(10, 20000)
        ax.set_ylim(0, 101)
        ax.set_title(NET_TITLE[key], fontsize=11)
        ax.set_xlabel("Round (log scale)")
        style(ax)
    axes[0].set_ylabel("Correct decisions (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.13))
    save(fig, figures, images, "long_run")


def figure_restart(data, fixed, figures, images):
    lines = ((data, "relay|check", "#198466", "-", "Check, keep old values (Week 10)"),
             (fixed, "relay|check|forget", "#d98c3a", "-", "Check, forget when nobody is left"),
             (fixed, "relay|check|restart", "#b3392f", "-", "Check, rebuild every 100 rounds"),
             (data, "relay|detect", "#245c99", "-", "Detect, keep old values (Week 10)"),
             (fixed, "relay|detect|restart", "#245c99", "--", "Detect, rebuild every 100 rounds"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, key in zip(axes, data):
        for source, combo, color, ls, label in lines:
            d = source[key]
            pick = (d["rounds"] % 100 == 0) | (d["rounds"] < 100)       # full cycles only, so the lines are smooth
            ax.plot(d["rounds"][pick], 100*d["accuracy"][d["index"][combo]].mean(0)[pick], color=color, ls=ls, lw=1.6,
                    label=label)
        ax.set_xscale("log")
        ax.set_xlim(100, 20000)
        ax.set_ylim(30, 101)
        ax.set_title(NET_TITLE[key], fontsize=11)
        ax.set_xlabel("Round (log scale)")
        style(ax)
    axes[0].set_ylabel("Correct decisions (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.13))
    save(fig, figures, images, "restart")
    (images/"restart.png").unlink()          # extra figure, not used in the report


# ---------------------------------------------------------------- numbers for the report

TABLE_ROUNDS = (2000, 5000, 10000, 20000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"visualization"/"results")
    parser.add_argument("--figures", type=Path, default=ROOT/"visualization"/"figures")
    parser.add_argument("--document", type=Path, default=ROOT/"document"/"Week11_Main_Report_LaTeX")
    args = parser.parse_args()
    images = args.document/"images"
    images.mkdir(parents=True, exist_ok=True)
    nets = networks()
    data = {key: load_groups(args.results, "long", key) for key in nets}
    fixed = {key: load_groups(args.results, "restart", key) for key in nets}
    limits = {key: dict(np.load(args.results/f"limits_{key}.npz")) for key in nets}
    traces = {key: dict(np.load(args.results/f"correction_{key}.npz")) for key in nets}
    figure_networks(nets, args.figures, images)
    figure_long(data, nets, args.figures, images)
    figure_restart(data, fixed, args.figures, images)

    def at(d, name, combo, rounds):
        return d[name][d["index"][combo]][:, list(d["rounds"]).index(rounds)]

    macros = dict(TrialCount=str(data["A"]["accuracy"].shape[1]), RestartEvery=str(RESTART_EVERY))
    rows = []
    for key in nets:
        for n, (combo, *_, label) in enumerate(LINES):
            values = [pc(at(data[key], "accuracy", combo, r).mean()) for r in TABLE_ROUNDS]
            half = pc(half_width(at(data[key], "accuracy", combo, TABLE_ROUNDS[-1])))
            rows.append(" & ".join([key if n == 0 else "", label, *values[:-1], values[-1] + r"\,{\scriptsize$\pm$" + half + "}",
                                    pc(limits[key][combo + "|keep"].mean())]) + r" \\")
        if key != "C":
            rows.append(r"\addlinespace")
        macros[f"Ceiling{key}"] = pc(one_hop_ceiling(nets[key]))
        macros[f"NeverHop{key}"] = pc(1 - one_hop_ceiling(nets[key]))
        last = TABLE_ROUNDS[-1]
        answered = 1 - at(data[key], "undecided", "one_hop|detect", last)
        macros[f"HopAnswered{key}"] = pc((at(data[key], "accuracy", "one_hop|detect", last) / answered).mean())
        for name, field in (("HonestDropped", "honest_dropped"), ("LiarKept", "liar_kept")):
            for trust, short in (("detect", "Detect"), ("check", "Check")):
                for r, when in ((2000, "Early"), (last, "Late")):
                    macros[f"{name}{short}{when}{key}"] = pc(at(data[key], field, f"relay|{trust}", r).mean())
        for combo, short in (("relay|check", "Check"), ("relay|detect", "Detect")):
            for start in ("keep", "erase"):
                macros[f"Limit{short}{start.capitalize()}{key}"] = pc(limits[key][f"{combo}|{start}"].mean())
        macros[f"BadHonestLinks{key}"] = pc(limits[key]["honest_links_dropped"], 2)
        macros[f"BadLiarLinks{key}"] = pc(limits[key]["liar_links_kept"], 2)
        for combo, short in (("relay|detect", "Detect"), ("relay_closer|detect", "Closer"), ("relay|check", "Check")):
            for r, when in ((2000, "Early"), (last, "Late")):
                macros[f"Acc{short}{when}{key}"] = pc(at(data[key], "accuracy", combo, r).mean())
    macros["LongRows"] = "\n".join(rows)

    fix_rows = []
    for n, (trust, label) in enumerate((("check", "Detect + check"), ("detect", "Detect"))):
        for source, fix, what in ((data, "", "keep (Week 10)"), (fixed, "|forget", "forget")):
            cells = [pc(at(source[key], "accuracy", f"relay|{trust}{fix}", r).mean())
                     for key in nets for r in (2000, 20000)]
            fix_rows.append(" & ".join([label if not fix else "", what, *cells]) + r" \\")
        if n < 1:
            fix_rows.append(r"\addlinespace")
    macros["FixRows"] = "\n".join(fix_rows)
    for key in nets:
        # detect + check + forget minus detect alone; and the last quarter of the run (is the curve flat?)
        for r, when in ((2000, "Early"), (20000, "Late")):
            d = at(fixed[key], "accuracy", "relay|check|forget", r) - at(data[key], "accuracy", "relay|detect", r)
            macros[f"VsDetect{when}{key}"] = f"${100*d.mean():+.1f}\\pm{pc(half_width(d))}$"
        d = at(data[key], "accuracy", "relay|detect", 20000) - at(data[key], "accuracy", "relay|detect", 15000)
        macros[f"LastQuarter{key}"] = f"${100*d.mean():.1f}\\pm{pc(half_width(d))}$"
    for key in nets:        # paired differences, forget minus keep
        for trust, short in (("check", "Check"), ("detect", "Detect")):
            for r, when in ((2000, "Early"), (20000, "Late")):
                d = (at(fixed[key], "accuracy", f"relay|{trust}|forget", r)
                     - at(data[key], "accuracy", f"relay|{trust}", r))
                macros[f"Gain{short}{when}{key}"] = f"{100*d.mean():.1f}"
                macros[f"Loss{short}{when}{key}"] = f"{-100*d.mean():.1f}"
                macros[f"GainHalf{short}{when}{key}"] = pc(half_width(d))

    trace_rows = []
    for key in nets:
        t = traces[key]
        n = list(t["rounds"]).index(500)
        stores = list(t["stores"])
        split = 100*t["split"][:, 0, :, n].mean(1)
        total = 100*t["lie_share"][:, :, n].mean(1)
        trace_rows.append(" & ".join([key, *(f"{v:.1f}" for v in split),
                                      *(f"{total[stores.index(s)]:.1f}" for s in ("relay", "closer", "smooth", "memory"))])
                          + r" \\")
        macros[f"SecondHand{key}"] = f"{100*split[2]/split.sum():.0f}"
    macros["TraceRows"] = "\n".join(trace_rows)
    (args.document/"results.tex").write_text(
        "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))


if __name__ == "__main__":
    main()
