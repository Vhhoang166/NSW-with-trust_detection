#!/usr/bin/env python3
"""Run Week 4 Part 1: central cumulative-trust gate, Byzantine only.

NSW_FrankWolfe.py contains only the simulation setup and model functions.
Observations, central/allocation traces and evaluation ground truth are
written to separate CSVs. All runtime sources and test fixtures are local.
Use --figures-only to redraw plots from existing CSV files without rerunning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from project_paths import default_output_dir
from typing import Optional

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nsw_matplotlib_cache")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from statistics_utils import mean_ci, csv_half_width, CI_METADATA, ci_caption, refresh_legacy_intervals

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
    "beta_gap_pre", "beta_gap_post", "cumulative_trust", "xi_t",
    "flagged", "excluded", "allocation_round", "set_aside_allocation_round",
    "greedy_allocation_round", "reported_valuation", "reported_greedy_utility",
)
OBSERVATION_FIELDS = (
    "attack_type", "gate_mode", "trial", "seed", "round", "agent_id",
    "trust_observation", "cumulative_trust",
)
GROUND_TRUTH_FIELDS = (
    "attack_type", "gate_mode", "trial", "seed", "round", "agent_id",
    "is_malicious", "attacking", "true_attack_probability",
    "realized_attack_fraction", "true_valuation", "true_greedy_utility",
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
    """Run paired controls; never pass evaluation fields into the detector."""
    if not attacks or any(attack != AttackType.BYZANTINE for attack in attacks):
        raise ValueError("Week 4 Part 1 runs Byzantine only")
    if not modes or any(mode not in GATE_MODES for mode in modes):
        raise ValueError("Select at least one valid allocation mode")
    if rounds < 1 or trials < 1:
        raise ValueError("rounds and trials must be positive")
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_rows: list[dict] = []
    progress_rows: list[dict] = []
    configurations: list[dict] = []
    with ExitStack() as stack:
        writers = {}
        for filename, fields in (
            ("agent_trace.csv", TRACE_FIELDS),
            ("observations.csv", OBSERVATION_FIELDS),
            ("ground_truth.csv", GROUND_TRUTH_FIELDS),
        ):
            handle = stack.enter_context((output_dir / filename).open(
                "w", newline="", encoding="utf-8"
            ))
            writers[filename] = csv.DictWriter(handle, fieldnames=fields)
            writers[filename].writeheader()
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
                    configurations.append({"trial": trial + 1, **asdict(cfg)})
                    histories.append(history)
                    for filename, traces in (
                        ("agent_trace.csv", sim.agent_trace),
                        ("observations.csv", sim.observation_trace),
                        ("ground_truth.csv", sim.ground_truth_trace),
                    ):
                        if len(traces) != cfg.n_agents * rounds:
                            raise AssertionError("Need one logged row per agent per round")
                        for trace in traces:
                            writers[filename].writerow({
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
                        "detector_type": "central_cumulative_trust",
                        "n_legitimate": cfg.n_legitimate,
                        "n_malicious": cfg.n_malicious,
                        "observations_per_agent": rounds,
                        "total_observations": len(sim.observation_trace),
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
                        output[f"{metric}_ci95"] = csv_half_width(values)
                    offline = np.asarray([
                        h[-1]["offline_nsw_full_horizon"] for h in histories
                    ])
                    output["offline_nsw_full_horizon_mean"] = float(
                        offline.mean()
                    )
                    output["offline_nsw_full_horizon_ci95"] = csv_half_width(offline)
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
    code_dir = Path(__file__).resolve().parent
    sources = {}
    for path in list(code_dir.glob("*.py")) + list((code_dir / "vendor").rglob("*.py")):
        sources[str(path.relative_to(code_dir))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output_dir / "run_metadata.json").write_text(json.dumps({
        "week": 4, "part": 1, "status": "complete",
        "detector_type": "central_cumulative_trust",
        "rounds": rounds, "trials": trials,
        "attacks": [attack.value for attack in attacks], "modes": modes,
        "observations_per_round": ExperimentConfig().n_agents,
        "elapsed_seconds": time.perf_counter() - started,
        "configurations": configurations, "source_sha256": sources,
        "confidence_intervals": CI_METADATA,
        "ground_truth_is_estimator_input": False,
        "attack_rate_estimator": None,
    }, indent=2), encoding="utf-8")


def _subset(rows: list[dict], **criteria: object) -> list[dict]:
    return [
        row for row in rows
        if all(str(row.get(key)) == str(value) for key, value in criteria.items())
    ]


def _float(row: dict, key: str) -> float:
    return float(row[key]) if row[key] not in (None, "") else math.nan


def _mean_ci(values: list[float]) -> tuple[float, float]:
    return mean_ci(values)


def _attack_axes(attacks: list[str], title: str):
    columns = min(2, len(attacks))
    rows = math.ceil(len(attacks) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6.5 * columns, 4 * rows),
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
        fig, axes = _attack_axes(attacks, title + "\n" + ci_caption(progress))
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
            f"Week 4 central cumulative-trust baseline: {attack.title()} "
            "(one observation per agent per round)\n" + ci_caption(rows)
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
                mean, ci = np.nan, np.nan
            means.append(mean)
            errors.append(ci)
        x = np.arange(len(attacks)) + (mode_index - 1) * 0.23
        ax.bar(
            x, means, width=0.22, color=MODE_COLOURS[mode],
            label=mode, yerr=errors if np.isfinite(errors).any() else None, capsize=3,
        )
    ax.set_xticks(np.arange(len(attacks)))
    ax.set_xticklabels([name.replace("_", "\n") for name in attacks])
    ax.set_ylabel("Final online / offline NSW")
    ax.set_title("Final allocation performance\n" + ci_caption(trials))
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
    attacks = (AttackType.BYZANTINE.value,)
    return agent_id, {
        attack: _subset(selected, attack_type=attack) for attack in attacks
    }


def figure_6_mechanism(
    trace: list[dict], output_dir: Path, seed: int,
    agent_id: Optional[int],
) -> None:
    agent_id, groups = _same_seed_agent_traces(trace, seed, agent_id)
    rows = groups.get(AttackType.BYZANTINE.value, [])
    if not rows:
        print("Figure 6 skipped: selected central-detector trace is absent.")
        return
    rounds = np.asarray([_float(row, "round") for row in rows])
    beta = np.asarray([_float(row, "cumulative_trust") for row in rows])
    post_gap = np.asarray([_float(row, "beta_gap_post") for row in rows])
    flagged = np.asarray([str(row["flagged"]).lower() == "true" for row in rows])
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(rounds, beta, color="#1565c0", label="Agent cumulative trust beta")
    axes[0].plot(rounds, beta + post_gap, color="gray", ls="--",
                 label="Maximum beta across all agents")
    axes[1].plot(rounds, [_float(row, "beta_gap_pre") for row in rows],
                 color="#ef6c00", ls="--", lw=1, label="Gap before action")
    axes[1].plot(rounds, post_gap, color="#1565c0", lw=1.5,
                 label="Gap after current observation")
    axes[1].plot(rounds, [_float(row, "xi_t") for row in rows],
                 color="black", ls=":", lw=1.5, label="Threshold xi_t")
    if flagged.any():
        axes[1].scatter(rounds[flagged], post_gap[flagged], s=5,
                        color="#d32f2f", label="Flagged by central detector")
    axes[0].set_ylabel("Cumulative trust")
    axes[1].set_ylabel("Central beta gap")
    axes[1].set_xlabel("Completed rounds")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Week 4 central detector: agent {agent_id}, seed {seed}")
    fig.tight_layout()
    fig.savefig(output_dir / "06_central_beta_gap_threshold.png", dpi=180)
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
            label=mode, yerr=errors if np.isfinite(errors).any() else None, capsize=3,
        )
    ax.set_xticks(np.arange(len(attacks)))
    ax.set_xticklabels([attack.replace("_", "\n") for attack in attacks])
    ax.set_ylabel("Final online / offline NSW")
    ax.set_title(
        "Truthful-report control: none and truthful retain all agents; "
        "oracle excludes malicious agents\n" + ci_caption(trials)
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
    for attack in (AttackType.BYZANTINE.value,):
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
    refresh_legacy_intervals(output_dir)
    trials = read_csv(output_dir / "trial_summary.csv")
    progress = read_csv(output_dir / "online_progress.csv")
    if figure_agent is None:
        figure_agent = ExperimentConfig().n_legitimate
    trace = read_figure_trace(
        output_dir / "agent_trace.csv", figure_seed, figure_agent
    )
    # Evaluation-only join for reported-vs-true utility plots. It never enters
    # observations.csv or CentralTrustDetector.
    truth = read_figure_trace(
        output_dir / "ground_truth.csv", figure_seed, figure_agent
    )
    key_fields = ("attack_type", "gate_mode", "trial", "seed", "round", "agent_id")
    truth_by_key = {tuple(row[key] for key in key_fields): row for row in truth}
    trace = [{**row, "true_greedy_utility":
              truth_by_key[tuple(row[key] for key in key_fields)]["true_greedy_utility"]}
             for row in trace]
    if not trials or not progress:
        raise ValueError("Trial and progress CSVs must contain rows")
    figure_1_and_2(progress, output_dir)
    figure_3_detection(progress, output_dir)
    figure_4_final_performance(trials, output_dir)
    figure_cumulative_false_exclusions(progress, output_dir)
    figure_5_milestones(trials, output_dir)
    figure_6_mechanism(trace, output_dir, figure_seed, figure_agent)
    figure_7_truthful(trials, output_dir)
    figure_8_reported_utility(trace, output_dir, figure_seed, figure_agent)



def figure_cumulative_false_exclusions(progress: list[dict], output_dir: Path) -> None:
    rows = _subset(progress, attack_type="byzantine", gate_mode="detector")
    if not rows:
        return
    x = np.asarray([_float(row, "round") for row in rows])
    mean = np.asarray([_float(row, "false_exclusion_agent_rounds_mean") for row in rows])
    ci = np.asarray([_float(row, "false_exclusion_agent_rounds_ci95") for row in rows])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(x, mean, color=MODE_COLOURS["detector"], label="Mean cumulative false exclusions")
    ax.fill_between(x, np.maximum(0, mean-ci), mean+ci, alpha=.15, color=MODE_COLOURS["detector"])
    ax.set(xlabel="Completed rounds", ylabel="Legitimate agent-rounds excluded",
           title="Cumulative-trust baseline: early exclusions remain in cumulative cost\n" + ci_caption(rows))
    final_fpr = _float(rows[-1], "false_positive_rate_mean")
    ax.text(.98, .07, f"Final cumulative mean = {mean[-1]:.1f} agent-rounds/trial\nFinal FPR = {final_fpr:.3f}",
            transform=ax.transAxes, ha="right", fontsize=9)
    ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(output_dir / "11_cumulative_false_exclusions.png", dpi=170)
    plt.close(fig)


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
        choices=[attack.value for attack in FOCUSED_ATTACKS],
        default=[attack.value for attack in FOCUSED_ATTACKS],
    )
    parser.add_argument(
        "--modes", nargs="+", choices=GATE_MODES,
        default=list(GATE_MODES),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=default_output_dir("outputs_central_byzantine"),
    )
    parser.add_argument(
        "--figures-only", action="store_true",
        help="Use existing CSV files; skip the experiment",
    )
    parser.add_argument("--expectation-trials", type=int, default=None,
                        help="Independent observation-only histories (default 1000; quick 20)")
    parser.add_argument("--skip-expectation-check", action="store_true",
                        help="Skip the optional observation-only Monte Carlo figures")
    parser.add_argument("--figure-seed", type=int, default=42)
    parser.add_argument("--figure-agent", type=int, default=None)
    args = parser.parse_args(argv)
    args.rounds = args.rounds if args.rounds is not None else (
        20 if args.quick else 2000
    )
    args.trials = args.trials if args.trials is not None else (
        1 if args.quick else 10
    )
    args.expectation_trials = args.expectation_trials if args.expectation_trials is not None else (20 if args.quick else 1000)
    if args.expectation_trials < 1:
        parser.error("--expectation-trials must be positive")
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
            f"Week 4 Part 1: {args.rounds} rounds, {args.trials} trial(s), "
            f"{len(attacks)} attack(s), {len(modes)} control mode(s)"
        )
        run_experiments(args.rounds, args.trials, attacks, modes, output_dir)
    generate_figures(output_dir, args.figure_seed, args.figure_agent)
    if not args.skip_expectation_check:
        from expectation_check import run_expectation_check
        metadata = json.loads((output_dir / "run_metadata.json").read_text())
        configuration = dict(metadata["configurations"][0])
        # Stored experiment provenance includes trial/gate details; use only cfg fields.
        from dataclasses import fields
        configuration = {k:v for k,v in configuration.items() if k in {f.name for f in fields(ExperimentConfig)}}
        configuration["attack_type"] = AttackType(configuration["attack_type"])
        run_expectation_check(output_dir, ExperimentConfig(**configuration), args.expectation_trials)
    print(f"Results and figures: {output_dir}")


if __name__ == "__main__":
    main()
