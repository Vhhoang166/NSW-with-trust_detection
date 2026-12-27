#!/usr/bin/env python3
"""Run the Week 3 experiment, save CSV results, and generate figures.

NSW_FrankWolfe.py contains only the simulation setup and model functions.
This runner keeps new outputs separate from the earlier Week 3 results.
Use --figures-only to redraw plots from existing CSV files without rerunning.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from pathlib import Path
from typing import Optional

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nsw_matplotlib_cache")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from NSW_FrankWolfe import (
    AttackType,
    ExperimentConfig,
    FOCUSED_ATTACKS,
    GATE_MODES,
    NSWTrustworthySim,
    detection_milestones,
)


PROGRESS_METRICS = (
    "online_nsw",
    "nsw_ratio",
    "detection_rate",
    "false_positive_rate",
    "malicious_allocation",
    "false_exclusion_agent_rounds",
    "false_exclusion_utility_proxy",
    "held_budget",
    "minimum_legitimate_utility",
    "attacking_count",
)
TRACE_FIELDS = (
    "attack_type", "gate_mode", "trial", "seed", "round", "agent_id",
    "beta_gap_max_pre", "beta_gap_median_pre", "xi_t",
    "votes_post", "votes_required", "attacking", "true_valuation",
    "reported_valuation", "greedy_allocation_round",
    "reported_greedy_utility", "true_greedy_utility",
)
MODE_COLOURS = {
    "none": "#d32f2f",
    "detector": "#1565c0",
    "oracle": "#2e7d32",
    "truthful": "#6a1b9a",
}
ATTACK_COLOURS = {
    "byzantine": "#d32f2f",
    "burst": "#ef6c00",
    "reputation_poison": "#6a1b9a",
    "trust_mimicry": "#1565c0",
    "compound": "#00897b",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required experiment data is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_figure_trace(
    path: Path, seed: int, agent_id: Optional[int],
) -> list[dict]:
    """Stream the large trace CSV and keep one fixed seed and agent."""
    if not path.exists():
        raise FileNotFoundError(f"Required experiment data is missing: {path}")
    selected: list[dict] = []
    chosen_agent = agent_id
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["gate_mode"] != "detector" or int(row["seed"]) != seed:
                continue
            if chosen_agent is None:
                chosen_agent = int(row["agent_id"])
            if int(row["agent_id"]) == chosen_agent:
                selected.append(row)
    return selected


def run_experiments(
    rounds: int, trials: int, attacks: list[AttackType],
    modes: list[str], output_dir: Path,
) -> None:
    """Run paired modes with identical seeds and write aggregate + trace data."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_rows: list[dict] = []
    progress_rows: list[dict] = []
    with (output_dir / "agent_trace.csv").open(
        "w", newline="", encoding="utf-8"
    ) as trace_handle:
        trace_writer = csv.DictWriter(trace_handle, fieldnames=TRACE_FIELDS)
        trace_writer.writeheader()
        for attack in attacks:
            for mode in modes:
                histories: list[list[dict]] = []
                for trial in range(trials):
                    cfg = ExperimentConfig(
                        n_rounds=rounds,
                        n_trials=trials,
                        attack_type=attack,
                        gate_mode=mode,
                        seed=42 + trial * 13,
                        poison_warmup_rounds=min(50, max(1, rounds // 4)),
                    )
                    sim = NSWTrustworthySim(cfg)
                    history = sim.run()
                    histories.append(history)
                    for trace in sim.agent_trace:
                        trace_writer.writerow({
                            "attack_type": attack.value,
                            "gate_mode": mode,
                            "trial": trial + 1,
                            "seed": cfg.seed,
                            **trace,
                        })
                    first_all, stable, final_exact = detection_milestones(history)
                    last = history[-1]
                    trial_rows.append({
                        "attack_type": attack.value,
                        "gate_mode": mode,
                        "trial": trial + 1,
                        "seed": cfg.seed,
                        "rounds": rounds,
                        "online_nsw": last["online_nsw"],
                        "offline_nsw_full_horizon": sim.offline_nsw,
                        "nsw_ratio": last["nsw_ratio"],
                        "detection_rate": last["detection_rate"],
                        "false_positive_rate": last["false_positive_rate"],
                        "first_all_malicious_detected_round": first_all,
                        "stable_exact_labels_from_round": stable,
                        "final_exact_labels": final_exact,
                        "malicious_allocation": last["malicious_allocation"],
                        "false_exclusion_agent_rounds":
                            last["false_exclusion_agent_rounds"],
                        "false_exclusion_utility_proxy":
                            last["false_exclusion_utility_proxy"],
                        "held_budget": last["held_budget"],
                        "offline_fw_gap_sum_log":
                            sim.offline_diagnostics["final_gap_sum_log"],
                        "offline_fw_iterations":
                            int(sim.offline_diagnostics["iterations"]),
                        "offline_fw_converged":
                            bool(sim.offline_diagnostics["converged"]),
                    })
                for checkpoint in range(rounds + 1):
                    rows = (
                        [h[checkpoint - 1] for h in histories]
                        if checkpoint else []
                    )
                    output = {
                        "attack_type": attack.value,
                        "gate_mode": mode,
                        "round": checkpoint,
                        "trials": trials,
                    }
                    for metric in PROGRESS_METRICS:
                        values = (
                            np.asarray(
                                [row[metric] for row in rows], dtype=float
                            )
                            if rows else np.zeros(trials)
                        )
                        output[f"{metric}_mean"] = float(values.mean())
                        output[f"{metric}_ci95"] = float(
                            1.96 * values.std() / math.sqrt(trials)
                        )
                    offline = np.asarray([
                        h[-1]["offline_nsw_full_horizon"] for h in histories
                    ])
                    output["offline_nsw_full_horizon_mean"] = float(
                        offline.mean()
                    )
                    output["offline_nsw_full_horizon_ci95"] = float(
                        1.96 * offline.std() / math.sqrt(trials)
                    )
                    progress_rows.append(output)
                print(
                    f"{attack.value:18s} {mode:8s} "
                    f"NSW={np.mean([h[-1]['online_nsw'] for h in histories]):.4f}"
                )
    write_csv(output_dir / "trial_summary.csv", trial_rows)
    write_csv(output_dir / "online_progress.csv", progress_rows)
    pair_rows = []
    by_pair: dict[tuple[str, int], dict[str, dict]] = {}
    for row in trial_rows:
        by_pair.setdefault((row["attack_type"], row["trial"]), {})[
            row["gate_mode"]
        ] = row
    for (attack, trial), cells in by_pair.items():
        if not all(mode in cells for mode in GATE_MODES):
            continue
        none, detector, oracle, truthful = (
            cells[mode] for mode in GATE_MODES
        )
        pair_rows.append({
            "attack_type": attack,
            "trial": trial,
            "seed": detector["seed"],
            "nsw_no_gate": none["online_nsw"],
            "nsw_detector_gate": detector["online_nsw"],
            "nsw_oracle_gate": oracle["online_nsw"],
            "nsw_truthful_all_eligible": truthful["online_nsw"],
            "detector_minus_no_gate_nsw":
                detector["online_nsw"] - none["online_nsw"],
            "oracle_minus_detector_nsw":
                oracle["online_nsw"] - detector["online_nsw"],
            "truthful_minus_false_reports_nsw":
                truthful["online_nsw"] - none["online_nsw"],
            "malicious_allocation_no_gate": none["malicious_allocation"],
            "malicious_allocation_detector_gate":
                detector["malicious_allocation"],
            "malicious_allocation_oracle_gate":
                oracle["malicious_allocation"],
            "malicious_allocation_truthful":
                truthful["malicious_allocation"],
            "false_exclusion_agent_rounds_detector":
                detector["false_exclusion_agent_rounds"],
            "false_exclusion_utility_proxy_detector":
                detector["false_exclusion_utility_proxy"],
        })
    write_csv(output_dir / "paired_comparison.csv", pair_rows)


def _subset(rows: list[dict], **criteria: object) -> list[dict]:
    return [
        row for row in rows
        if all(str(row.get(key)) == str(value) for key, value in criteria.items())
    ]


def _float(row: dict, key: str) -> float:
    return float(row[key])


def _mean_ci(values: list[float]) -> tuple[float, float]:
    numbers = np.asarray(values, dtype=float)
    return (
        float(numbers.mean()),
        float(1.96 * numbers.std() / math.sqrt(len(numbers))),
    )


def _attack_axes(attacks: list[str], title: str):
    columns = math.ceil(len(attacks) / 2)
    fig, axes = plt.subplots(2, columns, figsize=(6.5 * columns, 8),
                            squeeze=False)
    fig.suptitle(title, fontsize=13)
    for ax in list(axes.flat)[len(attacks):]:
        ax.set_visible(False)
    return fig, list(axes.flat)


def figure_1_and_2(progress: list[dict], output_dir: Path) -> None:
    attacks = list(dict.fromkeys(row["attack_type"] for row in progress))
    specs = (
        ("nsw_ratio", "Online NSW / full-horizon legitimate offline NSW",
         "01_nsw_ratio_by_gate.png"),
        ("malicious_allocation",
         "Cumulative resource allocated to malicious agents",
         "02_malicious_allocation_by_gate.png"),
    )
    for metric, title, filename in specs:
        fig, axes = _attack_axes(attacks, title)
        for ax, attack in zip(axes, attacks):
            for mode in GATE_MODES:
                rows = _subset(progress, attack_type=attack, gate_mode=mode)
                if not rows:
                    continue
                x = np.asarray([_float(row, "round") for row in rows])
                mean = np.asarray([
                    _float(row, f"{metric}_mean") for row in rows
                ])
                ci = np.asarray([
                    _float(row, f"{metric}_ci95") for row in rows
                ])
                ax.plot(x, mean, color=MODE_COLOURS[mode], lw=1.5, label=mode)
                ax.fill_between(
                    x, mean - ci, mean + ci,
                    color=MODE_COLOURS[mode], alpha=0.10,
                )
            ax.set_title(attack.replace("_", " ").title())
            ax.set_xlabel("Completed rounds")
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=170)
        plt.close(fig)


def figure_3_detection(progress: list[dict], output_dir: Path) -> None:
    """One detector trace per attack, with DR/FPR rows and rounds 1-20 zoom."""
    attacks = list(dict.fromkeys(row["attack_type"] for row in progress))
    for attack in attacks:
        rows = _subset(progress, attack_type=attack, gate_mode="detector")
        if not rows:
            continue
        x = np.asarray([_float(row, "round") for row in rows])
        fig, axes = plt.subplots(2, 2, figsize=(13, 7))
        for row_index, (metric, label) in enumerate((
            ("detection_rate", "Detection rate"),
            ("false_positive_rate", "False-positive rate"),
        )):
            mean = np.asarray([
                _float(item, f"{metric}_mean") for item in rows
            ])
            ci = np.asarray([
                _float(item, f"{metric}_ci95") for item in rows
            ])
            for column in (0, 1):
                ax = axes[row_index, column]
                ax.plot(x, mean, color=MODE_COLOURS["detector"], lw=1.7)
                ax.fill_between(
                    x, np.maximum(mean - ci, 0), np.minimum(mean + ci, 1),
                    color=MODE_COLOURS["detector"], alpha=0.14,
                )
                ax.set_ylim(-0.03, 1.03)
                ax.set_ylabel(label)
                ax.set_xlabel("Completed rounds")
                ax.grid(alpha=0.25)
                if column == 1:
                    ax.set_xlim(0, min(20, x.max()))
                    ax.set_title("Rounds 0–20")
                else:
                    ax.set_title("Full horizon")
        fig.suptitle(
            f"Protected Algorithm 1: {attack.replace('_', ' ').title()} "
            "(same detector outputs across allocation modes)"
        )
        fig.tight_layout()
        fig.savefig(output_dir / f"03_detection_{attack}.png", dpi=170)
        plt.close(fig)


def figure_4_final_performance(trials: list[dict], output_dir: Path) -> None:
    attacks = list(dict.fromkeys(row["attack_type"] for row in trials))
    modes = ("none", "detector", "oracle")
    fig, ax = plt.subplots(figsize=(max(9, 2.1 * len(attacks)), 5.5))
    for mode_index, mode in enumerate(modes):
        means, errors = [], []
        for attack in attacks:
            values = [
                _float(row, "nsw_ratio")
                for row in _subset(trials, attack_type=attack, gate_mode=mode)
            ]
            if values:
                mean, ci = _mean_ci(values)
            else:
                mean, ci = np.nan, 0.0
            means.append(mean)
            errors.append(ci)
        x = np.arange(len(attacks)) + (mode_index - 1) * 0.23
        ax.bar(
            x, means, width=0.22, color=MODE_COLOURS[mode],
            label=mode, yerr=errors, capsize=3,
        )
    ax.set_xticks(np.arange(len(attacks)))
    ax.set_xticklabels([name.replace("_", "\n") for name in attacks])
    ax.set_ylabel("Final online / offline NSW")
    ax.set_title("Final allocation performance (95% CI across trials)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "04_final_allocation_performance.png", dpi=180)
    plt.close(fig)


def figure_5_milestones(trials: list[dict], output_dir: Path) -> None:
    attacks = list(dict.fromkeys(row["attack_type"] for row in trials))
    fig, axes = _attack_axes(
        attacks, "First full detection and stable exact-label suffix by trial"
    )
    for ax, attack in zip(axes, attacks):
        rows = _subset(trials, attack_type=attack, gate_mode="detector")
        if not rows:
            continue
        horizon = int(rows[0]["rounds"])
        for field, offset, marker, color, label in (
            ("first_all_malicious_detected_round", -0.10, "o",
             "#ef6c00", "First all malicious flagged"),
            ("stable_exact_labels_from_round", 0.10, "s",
             "#1565c0", "Stable exact labels"),
        ):
            x = np.asarray([int(row["trial"]) + offset for row in rows])
            y = np.asarray([
                int(row[field]) if row[field] else horizon + 1
                for row in rows
            ])
            censored = np.asarray([not row[field] for row in rows])
            ax.scatter(
                x[~censored], y[~censored], marker=marker, color=color,
                s=35, label=label,
            )
            if censored.any():
                ax.scatter(
                    x[censored], y[censored], marker="x", color=color, s=45,
                    label=f"{label}: not reached",
                )
        ax.axhline(horizon, ls=":", lw=1, color="gray")
        ax.set_title(attack.replace("_", " ").title())
        ax.set_xlabel("Trial")
        ax.set_ylabel("Round; above horizon = not reached")
        ax.set_xlim(0.5, len(rows) + 0.5)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "05_detection_milestones_by_trial.png", dpi=180)
    plt.close(fig)


def _same_seed_agent_traces(
    trace: list[dict], seed: int, agent_id: Optional[int],
) -> tuple[int, dict[str, list[dict]]]:
    selected = _subset(trace, seed=seed, gate_mode="detector")
    if not selected:
        return -1, {}
    if agent_id is None:
        agent_id = min(int(row["agent_id"]) for row in selected)
    selected = _subset(selected, agent_id=agent_id)
    attacks = (
        AttackType.BYZANTINE.value,
        AttackType.TRUST_MIMICRY.value,
        AttackType.REPUTATION_POISON.value,
    )
    return agent_id, {
        attack: _subset(selected, attack_type=attack) for attack in attacks
    }


def figure_6_mechanism(
    trace: list[dict], output_dir: Path, seed: int,
    agent_id: Optional[int],
) -> None:
    agent_id, groups = _same_seed_agent_traces(trace, seed, agent_id)
    if not groups or not groups[AttackType.BYZANTINE.value] \
            or not groups[AttackType.TRUST_MIMICRY.value]:
        print("Figure 6 skipped: matching Byzantine and Mimicry traces are absent.")
        return
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for attack, rows in groups.items():
        if not rows:
            continue
        rounds = np.asarray([_float(row, "round") for row in rows])
        color = ATTACK_COLOURS[attack]
        axes[0].plot(
            rounds, [_float(row, "beta_gap_max_pre") for row in rows],
            color=color, lw=1.5, label=f"{attack}: max gap",
        )
        axes[0].plot(
            rounds, [_float(row, "beta_gap_median_pre") for row in rows],
            color=color, lw=1, ls="--", alpha=0.8,
            label=f"{attack}: median gap",
        )
        axes[1].plot(
            rounds, [_float(row, "votes_post") for row in rows],
            color=color, lw=1.5, label=attack,
        )
    reference = next(rows for rows in groups.values() if rows)
    rounds = np.asarray([_float(row, "round") for row in reference])
    axes[0].plot(
        rounds, [_float(row, "xi_t") for row in reference],
        color="black", lw=1.5, ls=":", label="Threshold xi_t",
    )
    axes[1].axhline(
        _float(reference[0], "votes_required"), color="black", lw=1.5,
        ls=":", label="Majority threshold",
    )
    axes[0].set_ylabel("Pre-round beta gap")
    axes[1].set_ylabel("Detector votes after round")
    axes[1].set_xlabel("Completed rounds")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=3)
    fig.suptitle(
        f"Protected detector mechanism: agent {agent_id}, seed {seed}\n"
        "Top: gap attacker sees before its action; bottom: votes after "
        "current-round observations"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "06_beta_gap_threshold_votes.png", dpi=180)
    plt.close(fig)


def figure_7_truthful(trials: list[dict], output_dir: Path) -> None:
    attacks = list(dict.fromkeys(row["attack_type"] for row in trials))
    modes = ("none", "truthful", "detector", "oracle")
    fig, ax = plt.subplots(figsize=(max(10, 2.4 * len(attacks)), 6))
    for mode_index, mode in enumerate(modes):
        means, errors = [], []
        for attack in attacks:
            values = [
                _float(row, "nsw_ratio")
                for row in _subset(trials, attack_type=attack, gate_mode=mode)
            ]
            mean, ci = _mean_ci(values) if values else (np.nan, 0.0)
            means.append(mean)
            errors.append(ci)
        x = np.arange(len(attacks)) + (mode_index - 1.5) * 0.20
        ax.bar(
            x, means, width=0.19, color=MODE_COLOURS[mode],
            label=mode, yerr=errors, capsize=3,
        )
    ax.set_xticks(np.arange(len(attacks)))
    ax.set_xticklabels([attack.replace("_", "\n") for attack in attacks])
    ax.set_ylabel("Final online / offline NSW")
    ax.set_title(
        "Truthful-report control: none and truthful retain all agents; "
        "oracle excludes malicious agents"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "07_truthful_report_control.png", dpi=180)
    plt.close(fig)


def figure_8_reported_utility(
    trace: list[dict], output_dir: Path, seed: int,
    agent_id: Optional[int],
) -> None:
    agent_id, groups = _same_seed_agent_traces(trace, seed, agent_id)
    if not groups:
        print("Figure 8 skipped: matching agent traces are absent.")
        return
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for attack in (
        AttackType.BYZANTINE.value, AttackType.TRUST_MIMICRY.value,
    ):
        rows = groups.get(attack, [])
        if not rows:
            continue
        rounds = np.asarray([_float(row, "round") for row in rows])
        color = ATTACK_COLOURS[attack]
        axes[0].plot(
            rounds, [_float(row, "reported_greedy_utility") for row in rows],
            color=color, lw=1.5, label=f"{attack}: reported",
        )
        axes[0].plot(
            rounds, [_float(row, "true_greedy_utility") for row in rows],
            color=color, lw=1.2, ls="--", label=f"{attack}: true",
        )
        axes[1].plot(
            rounds, [_float(row, "greedy_allocation_round") for row in rows],
            color=color, lw=1.1, label=attack,
        )
    axes[0].set_ylabel("Cumulative greedy utility")
    axes[1].set_ylabel("Greedy allocation in round")
    axes[1].set_xlabel("Completed rounds")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Reported vs true greedy state: agent {agent_id}, seed {seed}"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "08_reported_vs_true_greedy_utility.png", dpi=180)
    plt.close(fig)


def generate_figures(
    output_dir: Path, figure_seed: int = 42,
    figure_agent: Optional[int] = None,
) -> None:
    trials = read_csv(output_dir / "trial_summary.csv")
    progress = read_csv(output_dir / "online_progress.csv")
    trace = read_figure_trace(
        output_dir / "agent_trace.csv", figure_seed, figure_agent
    )
    if not trials or not progress:
        raise ValueError("Trial and progress CSVs must contain rows")
    figure_1_and_2(progress, output_dir)
    figure_3_detection(progress, output_dir)
    figure_4_final_performance(trials, output_dir)
    figure_5_milestones(trials, output_dir)
    figure_6_mechanism(trace, output_dir, figure_seed, figure_agent)
    figure_7_truthful(trials, output_dir)
    figure_8_reported_utility(trace, output_dir, figure_seed, figure_agent)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument(
        "--quick", action="store_true",
        help="20 rounds and 1 trial for a local check",
    )
    parser.add_argument(
        "--attacks", nargs="+",
        choices=[attack.value for attack in AttackType],
        default=[attack.value for attack in FOCUSED_ATTACKS],
    )
    parser.add_argument(
        "--modes", nargs="+", choices=GATE_MODES,
        default=list(GATE_MODES),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "visualization" / "outputs_with_diagnostics",
    )
    parser.add_argument(
        "--figures-only", action="store_true",
        help="Use existing CSV files; skip the experiment",
    )
    parser.add_argument("--figure-seed", type=int, default=42)
    parser.add_argument("--figure-agent", type=int, default=None)
    args = parser.parse_args(argv)
    args.rounds = args.rounds if args.rounds is not None else (
        20 if args.quick else 2000
    )
    args.trials = args.trials if args.trials is not None else (
        1 if args.quick else 10
    )
    if args.rounds < 1 or args.trials < 1:
        parser.error("--rounds and --trials must be positive")
    return args


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    if not args.figures_only:
        attacks = [AttackType(value) for value in dict.fromkeys(args.attacks)]
        modes = list(dict.fromkeys(args.modes))
        print(
            f"Week 3: {args.rounds} rounds, {args.trials} trial(s), "
            f"{len(attacks)} attack(s), {len(modes)} control mode(s)"
        )
        run_experiments(args.rounds, args.trials, attacks, modes, output_dir)
    generate_figures(output_dir, args.figure_seed, args.figure_agent)
    print(f"Results and figures: {output_dir}")


if __name__ == "__main__":
    main()
