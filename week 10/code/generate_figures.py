"""Draw the Week 10 figures and write results.tex from the saved results."""

import argparse
import json
from pathlib import Path
import pickle
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from week10_core import EPSILON, RULES, ring_network

ROOT = Path(__file__).resolve().parents[1]
RULE_LABEL = {"one_hop": "One hop, not reused", "relay": "Relay, no smoothing",
              "relay_smooth_0.05": r"Relay, smoothing $\eta=0.05$", "relay_closer": "Relay from closer neighbors"}
RULE_SHORT = {"one_hop": "One hop", "relay": "Relay", "relay_smooth_0.05": r"Relay, $\eta=0.05$",
              "relay_closer": "Relay from closer"}
RULE_COLOR = {"one_hop": "#8a8a8a", "relay": "#245c99", "relay_smooth_0.05": "#d98c3a", "relay_closer": "#198466"}
TRUST_LABEL = {"detect": r"Detect: drop if $r_{ij}>5\%$", "check": "Detect + message check (our idea)",
               "oracle": "Oracle (knows the liars)", "none": "Trust everyone"}
TRUST_COLOR = {"detect": "#245c99", "check": "#198466", "oracle": "#202020", "none": "#b3392f"}
TRUST_SHORT = {"detect": "Detect", "check": "Detect + check", "oracle": "Oracle", "none": "Trust everyone"}
# Rows of Table 4 (true vs estimated inputs): our two ideas next to plain relay.
EXACT_TABLE_ROWS = (("relay|oracle", "Relay, oracle"), ("relay|detect", "Relay, detect"),
                    ("relay|check", "Relay, detect + check"), ("relay_closer|detect", "Closer, detect"),
                    ("relay_closer|check", "Closer, detect + check"), ("relay|none", "Relay, trust everyone"))
EXACT_FIGURE_LINES = (("relay|detect", "#245c99", "Relay, detect"), ("relay|check", "#198466", "Relay, detect + check"),
                      ("relay_closer|detect", "#8e5bb5", "Closer, detect"), ("relay|oracle", "#202020", "Relay, oracle"))
NET_TITLE = {"A": "Network A (small)", "B": "Network B (ring)", "C": "Network C (random)"}
LEGIT_COLOR, MAL_COLOR = "#245c99", "#b3392f"


def load(results, name):
    with np.load(results/f"{name}.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    data["index"] = {combo: i for i, combo in enumerate(data["combos"])}
    data["labels"] = list(data["labels"])
    return data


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
        if key == "B":      # drawing positions from the current code (M2, M4 moved off the T3-T7 line)
            ring = ring_network()
            assert list(ring["labels"]) == list(net["labels"])
            pos = ring["positions"]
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


def figure_accuracy(fixed, figures, images):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, (key, data) in zip(axes, fixed.items()):
        rounds = np.arange(1, data["accuracy"].shape[1] + 1)
        for trust in ("none", "detect", "check", "oracle"):
            ax.plot(rounds, 100*data["accuracy"][data["index"][f"relay|{trust}"]], color=TRUST_COLOR[trust],
                    ls=":" if trust == "oracle" else "-", lw=1.8, label=f"Relay; {TRUST_LABEL[trust]}")
        ax.plot(rounds, 100*data["accuracy"][data["index"]["one_hop|detect"]], color="#8a8a8a", lw=1.5,
                label="One hop; detect")
        ax.set_xscale("log")
        ax.set_ylim(0, 100)
        ax.set_title(NET_TITLE[key], fontsize=11)
        ax.set_xlabel("Round (log scale)")
        style(ax)
    axes[0].set_ylabel("Correct decisions (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.13))
    save(fig, figures, images, "accuracy_over_time")


def relayed_mask(d):
    """[i, k]: legitimate i, target k that i does not observe (k != i)."""
    size = len(d["labels"])
    legit = ~d["malicious"]
    return legit[:, None] & ~d["adjacency"] & ~np.eye(size, dtype=bool)


def relay_error_series(d, combo):
    """Mean |belief - true rate| over relayed pairs, per round (weights legit / malicious targets by count)."""
    mask = relayed_mask(d)
    n_legit = (mask & ~d["malicious"][None, :]).sum()
    n_mal = (mask & d["malicious"][None, :]).sum()
    i = d["index"][combo]
    return (n_legit*d["mae_relay_legit"][i] + n_mal*d["mae_relay_mal"][i]) / (n_legit + n_mal)


def relay_error_final(d, combo):
    final = d["final"][d["index"][combo]]
    truth = d["schedule"][:, -1]
    return np.nanmean(np.abs(final - truth[None, None, :])[:, relayed_mask(d)])


def figure_exact(fixed, exact, figures, images):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, key in zip(axes, fixed):
        rounds = np.arange(1, fixed[key]["accuracy"].shape[1] + 1)
        for combo, color, label in EXACT_FIGURE_LINES:
            ax.plot(rounds, 100*relay_error_series(fixed[key], combo), color=color, lw=1.4,
                    label=f"{label}, estimated inputs")
            ax.plot(rounds, 100*relay_error_series(exact[key], combo), color=color, lw=1.4,
                    ls="--", label=f"{label}, true inputs")
        ax.set_xscale("log")
        ax.set_ylim(-0.6, 25)
        ax.set_title(NET_TITLE[key], fontsize=11)
        ax.set_xlabel("Round (log scale)")
        style(ax)
    axes[0].set_ylabel("Error about agents I cannot see (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, -.16))
    save(fig, figures, images, "exact_inputs")


def figure_decomposition(fixed, figures, images):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    groups = list(fixed)
    bars = [("Direct observers\n(statistics only)", lambda d: np.nanmean([d["mae_direct_mal"][d["index"]["relay|detect"], -1]]),
             "#8a8a8a"),
            ("Others: statistical part\n(observers' average)", lambda d: d["stat_part"][-1], "#c9a227"),
            ("Others: consensus part,\noracle trust", lambda d: d["consensus_part"][d["index"]["relay|oracle"], -1], "#7fb3d5"),
            ("Others: consensus part,\ndetect + check", lambda d: d["consensus_part"][d["index"]["relay|check"], -1], "#198466"),
            ("Others: consensus part,\ndetect", lambda d: d["consensus_part"][d["index"]["relay|detect"], -1], "#245c99"),
            ("Others: consensus part,\ntrust everyone", lambda d: d["consensus_part"][d["index"]["relay|none"], -1], "#b3392f")]
    width = 0.14
    for b, (label, fn, color) in enumerate(bars):
        values = [100*fn(fixed[key]) for key in groups]
        x = np.arange(len(groups)) + (b - 2.5) * width
        ax.bar(x, values, width, color=color, label=label)
        for xi, v in zip(x, values):
            ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(groups)), [NET_TITLE[g] for g in groups])
    ax.set_ylabel("Mean absolute error at round 2,000 (pp)")
    style(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5)
    save(fig, figures, images, "error_parts")


def figure_example(data, figures, images, receiver="T4", target="T2"):
    labels = data["labels"]
    i, k = labels.index(receiver), labels.index(target)
    rounds = np.arange(1, data["paths"].shape[-1] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    for combo, color, ls, label in (("relay|none", "#b3392f", "-", "Relay, trust everyone"),
                                    ("relay|detect", "#245c99", "-", r"Relay, detect ($\varepsilon=5\%$)"),
                                    ("relay|check", "#198466", "-", "Relay, detect + message check"),
                                    ("relay_closer|detect", "#8e5bb5", "-", "Closer, detect"),
                                    ("relay_smooth_0.05|detect", "#d98c3a", "-", r"Relay, $\eta=0.05$, detect"),
                                    ("relay|oracle", "#202020", ":", "Relay, oracle trust")):
        ax.plot(rounds, 100*data["paths"][data["index"][combo], i, k], color=color, ls=ls, lw=1.4, label=label)
    ax.axhline(100*EPSILON, color="#7a7a7a", ls="--", lw=1)
    ax.text(rounds[-1], 100*EPSILON + 1, r"$\varepsilon=5\%$", ha="right", fontsize=8, color="#555")
    ax.set_xscale("log")
    ax.set_ylim(-2, 60)
    ax.set_title(f"What {receiver} believes about {target} (honest, true rate 0%)", fontsize=10.5)
    ax.set_xlabel("Round (log scale)")
    ax.set_ylabel("Estimated attack rate (%)")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    ax = axes[1]
    # Same receiver as the left panel: its own MLE of each neighbor (A4), which decides whom it listens to.
    neighbors = np.nonzero(data["adjacency"][i])[0]
    combo = data["index"]["relay|detect"]
    for j in neighbors:
        bad = data["malicious"][j]
        ax.plot(rounds, 100*data["paths"][combo, i, j], lw=1.3, color=MAL_COLOR if bad else LEGIT_COLOR,
                label=f"{labels[j]}" + (" (malicious)" if bad else " (honest)"))
    ax.axhline(100*EPSILON, color="#7a7a7a", ls="--", lw=1)
    ax.text(rounds[-1], 100*EPSILON + 1, r"$\varepsilon=5\%$", ha="right", fontsize=8, color="#555")
    ax.set_xscale("log")
    ax.set_ylim(-2, 80)
    ax.set_title(f"{receiver}'s own estimates of its neighbors (dropped if above 5%)", fontsize=10.5)
    ax.set_ylabel("Estimated attack rate (%)")
    ax.set_xlabel("Round (log scale)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    style(ax)
    save(fig, figures, images, "example_paths")


def figure_sleeper(sleepers, figures, images, switch):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    colors = {1.0: "#245c99", 0.995: "#d98c3a", 0.99: "#b3392f"}
    labels_f = {1.0: "Keep all scores", 0.995: "Forget, 0.995 per round", 0.99: "Forget, 0.99 per round"}
    for forget, data in sleepers.items():
        m1 = data["labels"].index("M1")
        rounds = np.arange(1, data["flag_fraction"].shape[-1] + 1)
        for combo, ls in (("relay|detect", "-"), ("relay_smooth_0.05|detect", ":")):
            if combo not in data["index"]:
                continue
            axes[0].plot(rounds, 100*data["flag_fraction"][data["index"][combo], m1], color=colors[forget], ls=ls,
                         lw=1.5, label=f"{labels_f[forget]}" + (r", relay $\eta=0.05$" if ls == ":" else ", relay"))
        for combo, ls, extra in (("relay|detect", "-", ", detect"), ("relay|check", "--", ", detect + check")):
            axes[1].plot(rounds, 100*data["false_accuse"][data["index"][combo]], color=colors[forget], lw=1.3, ls=ls,
                         label=labels_f[forget] + extra)
    axes[0].axvline(switch, color="#7a7a7a", ls="--", lw=1)
    axes[0].text(switch + 15, 4, "M1 starts\nattacking (30%)", fontsize=8, color="#555")
    axes[0].set_xlim(switch - 200, switch + 800)
    axes[0].set_ylim(0, 102)
    axes[0].set_title("Legitimate agents that flag M1 (%)", fontsize=10.5)
    axes[0].set_xlabel("Round")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.17))
    axes[1].set_xscale("log")
    axes[1].axvline(switch, color="#7a7a7a", ls="--", lw=1)
    axes[1].set_title("Honest agents wrongly flagged (%)", fontsize=10.5)
    axes[1].set_xlabel("Round (log scale)")
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.17))
    for ax in axes:
        style(ax)
    save(fig, figures, images, "sleeper")


# ---------------------------------------------------------------- tables and macros

FORGET_NAME = {1.0: "KeepAll", 0.995: "ForgetSlow", 0.99: "ForgetFast"}


def weight_table(examples, labels, adjacency, malicious, agent, combo, round_number):
    ex = examples[(*combo, round_number)]
    sources = [agent] + list(np.nonzero(adjacency[agent])[0])
    header = ["Target", "own new", "own old"] + [labels[j] for j in sources[1:]]
    rows = []
    for k in range(len(labels)):
        if k == agent:
            continue
        cells = [labels[k] + ("$^\\ast$" if adjacency[agent, k] else ""),
                 f"{ex['w_own'][k]:.2g}" if ex['w_own'][k] else "0", f"{ex['own_prev'][k]:.2g}" if ex['own_prev'][k] else "0"]
        cells += [f"{ex['w_msg'][j, k]:.2g}" if ex['w_msg'][j, k] else "0" for j in sources[1:]]
        value = ex["value"][k]
        cells.append(f"{100*value:.1f}" if np.isfinite(value) else "--")
        rows.append(" & ".join(cells) + r" \\")
    keep = {labels[j]: bool(ex["keep"][j]) for j in sources[1:]}
    own = {labels[j]: ex["own"][j] for j in sources[1:]}
    return header, rows, keep, own


def generate(results, figures, document):
    figures.mkdir(parents=True, exist_ok=True)
    images = document/"images"
    images.mkdir(parents=True, exist_ok=True)
    meta = json.loads((results/"metadata.json").read_text())
    fixed = {key: load(results, f"fixed_{key}") for key in ("A", "B", "C")}
    nets = {key: dict(adjacency=d["adjacency"], malicious=d["malicious"], positions=d["positions"],
                      labels=d["labels"], rates=d["schedule"][:, -1]) for key, d in fixed.items()}
    sleepers = {f: load(results, f"sleeper_forget_{f:g}") for f in meta["forget"]}
    exact = {key: load(results, f"exact_{key}") for key in ("A", "B", "C")}
    switch = meta["sleeper"]["switch"] if meta["rounds"] > 2 * meta["sleeper"]["switch"] - 1 else meta["rounds"] // 2

    figure_networks(nets, figures, images)
    figure_accuracy(fixed, figures, images)
    figure_decomposition(fixed, figures, images)
    figure_exact(fixed, exact, figures, images)
    figure_example(fixed["A"], figures, images)
    figure_sleeper(sleepers, figures, images, switch)

    macros = dict(TrialCount=str(meta["trials"]), RoundCount=f"{meta['rounds']:,}", Seed=str(meta["seed"]))
    lines = []

    # Network summary table.
    rows = []
    for key, net in nets.items():  # network summary
        adjacency, malicious = net["adjacency"], net["malicious"]
        legit = ~malicious
        observers = adjacency[np.ix_(malicious, legit)].sum(1)
        rows.append(f"{key} & {legit.sum()} & {malicious.sum()} & {adjacency.sum()//2} & "
                    f"{', '.join(f'{100*r:.0f}' for r in net['rates'][malicious])} & "
                    f"{', '.join(str(o) for o in observers)} \\\\")
    macros["NetworkRows"] = "\n".join(rows)

    # Weight example (agent T1, network A).
    with open(results/"fixed_A_weights.pkl", "rb") as handle:
        examples = pickle.load(handle)
    netA = nets["A"]
    rounds_available = sorted({key[2] for key in examples})
    for name, combo, rnd in (("WeightEarly", ("relay", "detect"), rounds_available[1] if len(rounds_available) > 1 else rounds_available[0]),
                             ("WeightLate", ("relay", "detect"), rounds_available[-1]),
                             ("WeightSmooth", ("relay_smooth_0.05", "detect"), rounds_available[-1]),
                             ("WeightCloser", ("relay_closer", "detect"), rounds_available[-1])):
        header, body, keep, own = weight_table(examples, netA["labels"], netA["adjacency"], netA["malicious"], 0, combo, rnd)
        macros[f"{name}Rows"] = "\n".join(body)
        macros[f"{name}Round"] = f"{rnd:,}"
        macros[f"{name}Keep"] = ", ".join(f"{k}: {'kept' if v else 'dropped'} ({100*own[k]:.1f}\\%)" for k, v in keep.items())
    macros["WeightHeader"] = " & ".join(header) + r" & value (\%) \\"

    # Final results by rule (detect) and network.
    final_rows = []
    for rule in RULES:
        cells = [RULE_SHORT[rule]]
        for key in fixed:
            d = fixed[key]
            cells += [pc(d["accuracy"][d["index"][f"{rule}|{trust}"], -1]) for trust in ("detect", "check", "oracle")]
        final_rows.append(" & ".join(cells) + r" \\")
    macros["RuleRows"] = "\n".join(final_rows)

    detail_rows = []
    for rule in RULES:
        d = fixed["C"]
        idx = d["index"][f"{rule}|check"]
        detail_rows.append(" & ".join([RULE_SHORT[rule], pc(d["false_accuse"][idx, -1]), pc(d["miss"][idx, -1]),
                                       pc(d["undecided"][idx, -1]), pc(d["mae_relay_legit"][idx, -1], 2),
                                       pc(d["mae_relay_mal"][idx, -1], 2), pc(d["spread_mal"][idx, -1], 2)]) + r" \\")
    macros["DetailRows"] = "\n".join(detail_rows)

    trust_rows = []
    for key in fixed:
        d = fixed[key]
        for trust in ("oracle", "check", "detect", "none"):
            idx = d["index"][f"relay|{trust}"]
            trust_rows.append(" & ".join([key if trust == "oracle" else "", TRUST_SHORT[trust],
                                          pc(d["honest_dropped"][idx, -1]), pc(d["liar_kept"][idx, -1]),
                                          pc(d["consensus_part"][idx, -1], 2), pc(d["false_accuse"][idx, -1]),
                                          pc(d["miss"][idx, -1]), pc(d["accuracy"][idx, -1])]) + r" \\")
        if key != "C":
            trust_rows.append(r"\addlinespace")
    macros["TrustRows"] = "\n".join(trust_rows)

    # True inputs vs estimated inputs: same data, same trust decisions, only the input values differ.
    exact_rows = []
    for key in fixed:
        d, e = fixed[key], exact[key]
        for n, (combo, label) in enumerate(EXACT_TABLE_ROWS):
            exact_rows.append(" & ".join([key if n == 0 else "", label,
                                          pc(relay_error_final(e, combo), 2), pc(relay_error_final(d, combo), 2),
                                          pc(e["accuracy"][e["index"][combo], -1]),
                                          pc(d["accuracy"][d["index"][combo], -1])]) + r" \\")
        for trust in ("oracle", "detect", "check", "none"):
            combo = f"relay|{trust}"
            name = "Check" if trust == "check" else TRUST_SHORT[trust].replace(' ', '')
            macros[f"ExactErr{name}{key}"] = pc(relay_error_final(e, combo), 2)
            macros[f"EstErr{name}{key}"] = pc(relay_error_final(d, combo), 2)
            macros[f"ExactAcc{name}{key}"] = pc(e["accuracy"][e["index"][combo], -1])
            macros[f"ExactHundred{name}{key}"] = pc(relay_error_series(e, combo)[99], 2)
            macros[f"EstHundred{name}{key}"] = pc(relay_error_series(d, combo)[99], 2)
        macros[f"ExactErrCloserCheck{key}"] = pc(relay_error_final(e, "relay_closer|check"), 2)
        for rule in ("relay_smooth_0.05", "relay_closer", "one_hop"):
            name = {"relay_smooth_0.05": "Smooth", "relay_closer": "Closer", "one_hop": "OneHop"}[rule]
            macros[f"ExactErr{name}{key}"] = pc(relay_error_final(e, f"{rule}|detect"), 2)
            macros[f"ExactErrOracle{name}{key}"] = pc(relay_error_final(e, f"{rule}|oracle"), 2)
        if key != "C":
            exact_rows.append(r"\addlinespace")
    macros["ExactRows"] = "\n".join(exact_rows)

    # Detection of neighbors at the end.
    for key, d in fixed.items():
        idx = d["index"]["relay|detect"]
        cidx = d["index"]["relay|check"]
        macros[f"HonestDropped{key}"] = pc(d["honest_dropped"][idx, -1])
        macros[f"LiarKept{key}"] = pc(d["liar_kept"][idx, -1])
        macros[f"HonestDroppedEarly{key}"] = pc(d["honest_dropped"][idx, 99])
        macros[f"LiarKeptCheck{key}"] = pc(d["liar_kept"][cidx, -1])
        macros[f"HonestDroppedCheck{key}"] = pc(d["honest_dropped"][cidx, -1])
        macros[f"AccCheck{key}"] = pc(d["accuracy"][cidx, -1])
        macros[f"FalseCheck{key}"] = pc(d["false_accuse"][cidx, -1])
        macros[f"MissCheck{key}"] = pc(d["miss"][cidx, -1])
        macros[f"ConsCheck{key}"] = pc(d["consensus_part"][cidx, -1], 2)
        macros[f"AccCloserCheck{key}"] = pc(d["accuracy"][d["index"]["relay_closer|check"], -1])
        macros[f"AccHundredCheck{key}"] = pc(d["accuracy"][cidx, 99])
        macros[f"AccHundred{key}"] = pc(d["accuracy"][idx, 99])
        macros[f"AccRelay{key}"] = pc(d["accuracy"][idx, -1])
        macros[f"AccOneHop{key}"] = pc(d["accuracy"][d["index"]["one_hop|detect"], -1])
        macros[f"UndOneHop{key}"] = pc(d["undecided"][d["index"]["one_hop|detect"], -1])
        macros[f"AccCloser{key}"] = pc(d["accuracy"][d["index"]["relay_closer|detect"], -1])
        macros[f"AccSmooth{key}"] = pc(d["accuracy"][d["index"]["relay_smooth_0.05|detect"], -1])
        macros[f"AccOracle{key}"] = pc(d["accuracy"][d["index"]["relay|oracle"], -1])
        macros[f"AccNone{key}"] = pc(d["accuracy"][d["index"]["relay|none"], -1])
        macros[f"FalseRelay{key}"] = pc(d["false_accuse"][idx, -1])
        macros[f"MissRelay{key}"] = pc(d["miss"][idx, -1])
        macros[f"FalseNone{key}"] = pc(d["false_accuse"][d["index"]["relay|none"], -1])
        macros[f"StatPart{key}"] = pc(d["stat_part"][-1], 2)
        macros[f"DirectMal{key}"] = pc(d["mae_direct_mal"][idx, -1], 2)
        macros[f"ConsOracle{key}"] = pc(d["consensus_part"][d["index"]["relay|oracle"], -1], 2)
        macros[f"ConsDetect{key}"] = pc(d["consensus_part"][idx, -1], 2)
        macros[f"ConsCloser{key}"] = pc(d["consensus_part"][d["index"]["relay_closer|detect"], -1], 2)
        macros[f"ConsNone{key}"] = pc(d["consensus_part"][d["index"]["relay|none"], -1], 2)
        macros[f"SpreadRelay{key}"] = pc(d["spread_mal"][idx, -1], 2)
        macros[f"SpreadSmooth{key}"] = pc(d["spread_mal"][d["index"]["relay_smooth_0.05|detect"], -1], 2)

    # Per-target accuracy in network C for the 8% agent.
    dC = fixed["C"]
    rates_C = nets["C"]["rates"]
    low = int(np.argmin(np.where(nets["C"]["malicious"], rates_C, np.inf)))
    macros["LowRateAgent"] = nets["C"]["labels"][low]
    macros["LowRateValue"] = f"{100*rates_C[low]:.0f}"
    macros["LowRateFlagged"] = pc(dC["flag_fraction"][dC["index"]["relay|detect"], low, -1])
    others = nets["C"]["malicious"].copy()
    others[low] = False
    macros["OtherMalFlagged"] = pc(dC["flag_fraction"][dC["index"]["relay|detect"]][others, -1].mean())

    # Epsilon sweep (network C, relay, detect).
    sweep_rows = []
    sweep = {meta["epsilon"]: dC}
    for eps in meta["epsilon_sweep"]:
        sweep[eps] = load(results, f"epsilon_{eps:.2f}")
    for eps in sorted(sweep):
        d = sweep[eps]
        cells = [f"{100*eps:.0f}\\%"]
        for trust in ("detect", "check"):
            idx = d["index"][f"relay|{trust}"]
            cells += [pc(d["honest_dropped"][idx, -1]), pc(d["liar_kept"][idx, -1]), pc(d["accuracy"][idx, -1])]
        sweep_rows.append(" & ".join(cells) + r" \\")
    macros["EpsilonRows"] = "\n".join(sweep_rows)

    # Sleeper: rounds after the switch until 50% / 90% of legitimate agents flag M1.
    sleeper_rows = []
    for forget, d in sleepers.items():
        m1 = d["labels"].index("M1")
        cells = [{1.0: "Keep all scores", 0.995: "Forget 0.995/round", 0.99: "Forget 0.99/round"}[forget]]
        for combo in ("relay|detect", "relay_smooth_0.05|detect", "relay|check"):
            curve = d["flag_fraction"][d["index"][combo], m1, switch:]
            for level in (0.5, 0.9):
                hit = np.nonzero(curve >= level)[0]
                cells.append(f"{hit[0]+1}" if len(hit) else "$>$" + str(len(curve)))
        window = slice(min(199, switch // 2), switch)
        before = d["false_accuse"][d["index"]["relay|detect"], window].mean()
        before_check = d["false_accuse"][d["index"]["relay|check"], window].mean()
        cells += [pc(before), pc(before_check)]
        macros[f"SleeperFalseCheck{FORGET_NAME[forget]}"] = pc(before_check)
        legit_rows = ~d["malicious"]
        end_belief = d["final"][d["index"]["relay|detect"]][:, legit_rows, m1]
        macros[f"SleeperEnd{FORGET_NAME[forget]}"] = pc(np.nanmean(end_belief))
        macros[f"SleeperKept{FORGET_NAME[forget]}"] = pc(d["liar_kept"][d["index"]["relay|detect"], window].mean())
        macros[f"SleeperKeptCheck{FORGET_NAME[forget]}"] = pc(d["liar_kept"][d["index"]["relay|check"], window].mean())
        sleeper_rows.append(" & ".join(cells) + r" \\")
        macros[f"SleeperFalse{FORGET_NAME[forget]}"] = pc(before)
    macros["SleeperRows"] = "\n".join(sleeper_rows)
    macros["SleeperSwitch"] = f"{switch:,}"

    tex = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
    (document/"results.tex").write_text(tex + "\n")
    return macros


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"visualization"/"results")
    parser.add_argument("--figures", type=Path, default=ROOT/"visualization"/"figures")
    parser.add_argument("--document", type=Path, default=ROOT/"document"/"Week10_Main_Report_LaTeX")
    args = parser.parse_args()
    generate(args.results, args.figures, args.document)
