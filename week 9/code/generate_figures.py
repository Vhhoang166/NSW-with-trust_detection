"""Make Week 9 figures, CSV tables and LaTeX macros from saved results (no rerun)."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"week9-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import warnings

import numpy as np

from week9_core import MEAN_ATTACK, MEAN_NO_ATTACK, exact_mass, fisher_information

warnings.filterwarnings("ignore", message="Mean of empty slice")

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"local": "#8a8a8a", "week8_share": "#245c99", "smooth_1_over_t": "#ad3a3a",
          "smooth_const_0.05": "#d98c3a", "smooth_const_0.01": "#ad690e",
          "online_em_1_over_t": "#b07cc6", "online_newton_1_over_t": "#8651a4",
          "online_newton_const_0.01": "#8651a4", "count_share": "#198466",
          "count_share_forget_0.99": "#198466", "central": "#202020", "central_forget_0.99": "#202020"}
LABELS = {
    "local": "Own history only",
    "week8_share": "Week 8: share once, not reused",
    "smooth_1_over_t": r"Smooth, then share, $\eta_t=1/t$",
    "smooth_const_0.05": r"Smooth, then share, $\eta=0.05$",
    "smooth_const_0.01": r"Smooth, then share, $\eta=0.01$",
    "online_em_1_over_t": r"Online EM, then share, $\eta_t=1/t$",
    "online_em_const_0.01": r"Online EM, then share, $\eta=0.01$",
    "online_newton_1_over_t": r"One-score Newton, then share, $\eta_t=1/t$",
    "online_newton_const_0.01": r"One-score Newton, then share, $\eta=0.01$",
    "count_share": "Share counts, then fit",
    "count_share_forget_0.99": "Share counts with forgetting 0.99",
    "central": "Central fit (yardstick)",
    "central_forget_0.99": "Central fit with forgetting 0.99",
}
DIAGNOSIS = [
    ("fixed_baseline", "Week 8 setup (same calibration, same attacks)"),
    ("fixed_per_observer_calibration", "Each agent has its own calibration"),
    ("fixed_independent_actions", "Each agent sees its own attacks"),
    ("fixed_exact_calibration", "Exact $H/G$ (no calibration error)"),
    ("fixed_exact_calibration_independent_actions", "Exact $H/G$ and own attacks"),
]
SMOOTHING_ROWS = ["local", "week8_share", "smooth_1_over_t", "smooth_const_0.05", "smooth_const_0.01",
                  "online_em_1_over_t", "online_newton_1_over_t", "count_share", "central"]
CHANGING_ROWS = ["week8_share", "smooth_1_over_t", "smooth_const_0.01", "online_newton_1_over_t",
                 "online_newton_const_0.01", "count_share", "count_share_forget_0.99", "central_forget_0.99"]
PARTIAL_ROWS = ["local", "week8_share", "smooth_1_over_t", "smooth_const_0.05", "online_newton_1_over_t",
                "count_share", "central"]


def load(results, name):
    with np.load(results/f"{name}.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    data["index"] = {method: i for i, method in enumerate(data["methods"])}
    return data


def pp(value):
    return f"{100*value:.2f}" if np.isfinite(value) else "--"


def style(ax):
    ax.grid(alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)


def save(fig, figures, images, name):
    fig.savefig(figures/f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(figures/f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    shutil.copyfile(figures/f"{name}.png", images/f"{name}.png")


def part_b_limit(data, target, rate, trials=None):
    """Mean over observers of the final local estimates = value repeated sharing converges to."""
    local = data["final"][data["index"]["local"], :trials, target]
    return float(np.abs(np.nanmean(local, axis=-1) - rate).mean())


def final_mae(data, method, target, rate):
    return float(np.nanmean(np.abs(data["final"][data["index"][method], :, target] - rate)))


def figure_error_over_time(base, figures, images):
    rounds = np.arange(1, base["mae_pbar"].shape[-1] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained", sharey=True)
    for target, ax in enumerate(axes):
        for method, ls in (("local", "-"), ("week8_share", "-"), ("count_share", "--"), ("central", ":")):
            ax.plot(rounds, 100*base["mae_pbar"][base["index"][method], target], color=COLORS[method],
                    ls=ls, lw=1.6, label=LABELS[method])
        anchor = 100*base["mae_pbar"][base["index"]["central"], target, 99]
        ax.plot(rounds[99:], anchor*np.sqrt(100/rounds[99:]), color="#c9a227", lw=1.2, ls="-.",
                label=r"Reference slope $\propto 1/\sqrt{t}$")
        ax.set(xscale="log", yscale="log", title=f"Target {target+1}: true rate {base['schedule'][target, 0]:.0%}",
               xlabel="Round $t$ (log scale)")
        style(ax)
    axes[0].set_ylabel("MAE (percentage points, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save(fig, figures, images, "error_over_time")


def figure_paths(base, figures, images):
    rounds = base["trajectory"].shape[-1]
    first = 50
    time = np.arange(first, rounds + 1)
    methods = ["week8_share", "smooth_1_over_t", "smooth_const_0.05", "count_share"]
    target = 1
    rate = base["schedule"][target, 0]
    lines = base["trajectory"][[base["index"][m] for m in methods], target, :, first-1:]
    lower, upper = min(rate, np.nanmin(lines)) - .01, max(rate, np.nanmax(lines)) + .01
    colors = ["#245c99", "#ad3a3a", "#198466", "#8651a4", "#ad690e"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.0), layout="constrained", sharex=True, sharey=True)
    for ax, method, values in zip(axes.flat, methods, lines):
        for agent, (line, color) in enumerate(zip(values, colors), start=1):
            ax.plot(time, line, color=color, lw=.95, alpha=.9, label=f"Agent {agent}")
        ax.axhline(rate, ls="--", lw=1.4, color="#202020", label="True rate")
        ax.set(title=LABELS[method], ylim=(lower, upper), xlim=(first, rounds))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Estimated attack rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
    save(fig, figures, images, "sharing_paths")


def figure_changing(changing, figures, images):
    target = 1
    rounds = np.arange(1, changing["mean_estimate"].shape[-1] + 1)
    panels = ((["week8_share", "smooth_1_over_t", "count_share"],
               "What has the attack rate been on average?\n(all scores kept, no forgetting)"),
              (["smooth_const_0.01", "online_newton_const_0.01", "count_share_forget_0.99"],
               "What is the attack rate now?\n(constant step, or less weight on older scores)"))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), layout="constrained", sharey=True)
    for ax, (methods, title) in zip(axes, panels):
        ax.plot(rounds, changing["pcur"][target], color="#9a9a9a", lw=2.2, label="Rate now $p_t$")
        ax.plot(rounds, changing["pbar"][target], color="#202020", ls="--", lw=1.4, label=r"Average so far $\bar p_t$")
        for method, ls in zip(methods, ("-", "-", "-")):
            ax.plot(rounds, changing["mean_estimate"][changing["index"][method], target], lw=1.5,
                    color=COLORS[method] if method != "smooth_const_0.01" else "#ad3a3a", label=LABELS[method])
        ax.set(title=title, xlabel="Round", ylim=(0, 1), xlim=(1, rounds[-1]))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
        style(ax)
    axes[0].set_ylabel("Mean estimate over trials")
    save(fig, figures, images, "changing_rate")


def figure_partial(partial, figures, images):
    methods = PARTIAL_ROWS
    observers = [np.nanmean(partial["mae_pbar_observers"][partial["index"][m], :, -1]) for m in methods]
    others = [np.nanmean(partial["mae_pbar_non_observers"][partial["index"][m], :, -1]) for m in methods]
    y = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(7.6, 3.2), layout="constrained")
    ax.barh(y - .19, 100*np.array(observers), height=.36, color="#245c99", label="Agents that score the target")
    ax.barh(y + .19, 100*np.nan_to_num(others), height=.36, color="#ad690e", label="Agents that do not")
    for method, value, row in zip(methods, others, y):
        reach = int(np.round((~np.isnan(partial["final"][partial["index"][method]])).sum(-1).mean()))
        if reach < partial["final"].shape[-1]:
            note = (f"non-scorers get no estimate (only {reach}/5 agents have one)" if not np.isfinite(value)
                    else f"only {reach}/5 agents get an estimate; MAE over those")
            ax.text(100*np.nan_to_num(value) + .08, row + .19, note, va="center", fontsize=8.5, color="#ad690e")
    ax.set(yticks=y, yticklabels=[LABELS[m] for m in methods], xlabel="MAE at round 2,000 (percentage points)")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    save(fig, figures, images, "partial_observation")


def generate(results, figures, document, week7_csv):
    figures.mkdir(parents=True, exist_ok=True)
    images = document/"images"
    images.mkdir(parents=True, exist_ok=True)
    meta = json.loads((results/"metadata.json").read_text())
    base = load(results, "fixed_baseline")
    changing = load(results, "changing_rate")
    partial = load(results, "partial_observation")
    rates = meta["fixed_rates"]
    macros = {"TrialCount": str(meta["trials"]), "RoundCount": f"{meta['rounds']:,}"}
    tables = {}

    # Week 8 reproduction (first 20 trials).
    w8 = meta["week8_reproduction"]
    macros["WeekEightMatch"] = ("yes" if isinstance(w8, dict) and all(v["match"] for v in w8.values())
                                else "not checked")

    # Diagnosis table.
    rows, csv_rows = [], []
    diag = {}
    for name, label in DIAGNOSIS:
        data = load(results, name)
        values = []
        for target, rate in enumerate(rates):
            values += [final_mae(data, "local", target, rate), part_b_limit(data, target, rate),
                       final_mae(data, "central", target, rate)]
        diag[name] = values
        rows.append(label + " & " + " & ".join(pp(v) for v in values) + r" \\")
        csv_rows.append([name] + [100*v for v in values])
    tables["diagnosis.csv"] = (["experiment", "local_0", "part_b_limit_0", "central_0",
                                "local_30", "part_b_limit_30", "central_30"], csv_rows)
    macros["DiagnosisRows"] = "\n".join(rows)
    b = diag["fixed_baseline"]
    macros.update(BasePartBZero=pp(b[1]), BaseCentralZero=pp(b[2]), BasePartBThirty=pp(b[4]),
                  BaseCentralThirty=pp(b[5]), BaseLocalThirty=pp(b[3]), BaseLocalZero=pp(b[0]),
                  ExactIndepCentralThirty=pp(diag["fixed_exact_calibration_independent_actions"][5]),
                  ExactIndepCentralZero=pp(diag["fixed_exact_calibration_independent_actions"][2]),
                  ExactIndepPartBZero=pp(diag["fixed_exact_calibration_independent_actions"][1]),
                  ExactCentralThirty=pp(diag["fixed_exact_calibration"][5]),
                  IndepCentralThirty=pp(diag["fixed_independent_actions"][5]),
                  PerObsCentralThirty=pp(diag["fixed_per_observer_calibration"][5]))
    info = float(fisher_information(np.array(rates[1]), exact_mass(MEAN_NO_ATTACK), exact_mass(MEAN_ATTACK)))
    floor = lambda n: np.sqrt(2/np.pi) / np.sqrt(n*info)
    macros.update(FisherInfo=f"{info:.3f}", CompleteInfo=f"{1/(rates[1]*(1-rates[1])):.2f}",
                  InfoFraction=f"{100*info*rates[1]*(1-rates[1]):.0f}",
                  CRLocal=pp(floor(meta["rounds"])), CRAll=pp(floor(meta["rounds"]*meta["observers"])),
                  ExactIndepLocalThirty=pp(diag["fixed_exact_calibration_independent_actions"][3]))
    realized = base["realized_fraction"][:, 1]
    macros["RealizedGap"] = pp(float(np.abs(realized - rates[1]).mean()))
    local_final = base["final"][base["index"]["local"], :, 1]
    macros["WithinSpreadThirty"] = pp(float(np.nanstd(local_final, axis=-1, ddof=1).mean()))
    macros["AcrossSDThirty"] = pp(float(np.std(np.nanmean(local_final, axis=-1) - rates[1], ddof=1)))
    macros["AtZeroShare"] = f"{100*float((base['final'][base['index']['local'], :, 0] == 0).mean()):.0f}"

    # Smoothing table (fixed baseline).
    rows, csv_rows = [], []
    for method in SMOOTHING_ROWS:
        i = base["index"][method]
        values = [base["mae_pbar"][i, 0, 199], base["mae_pbar"][i, 1, 199],
                  base["mae_pbar"][i, 0, -1], base["mae_pbar"][i, 1, -1],
                  base["spread"][i, 0, -1], base["spread"][i, 1, -1]]
        rows.append(LABELS[method] + " & " + " & ".join(pp(v) for v in values) + r" \\")
        csv_rows.append([method] + [100*v for v in values])
    tables["smoothing_fixed_rates.csv"] = (["method", "mae_0_t200", "mae_30_t200", "mae_0_t2000",
                                            "mae_30_t2000", "gap_0_t2000", "gap_30_t2000"], csv_rows)
    macros["SmoothingRows"] = "\n".join(rows)
    get = lambda m, k, t=-1, target=1: base[k][base["index"][m], target, t]
    macros.update(SmoothDecZero=pp(get("smooth_1_over_t", "mae_pbar", target=0)),
                  SmoothDecThirty=pp(get("smooth_1_over_t", "mae_pbar")),
                  SmoothDecZeroEarly=pp(get("smooth_1_over_t", "mae_pbar", 199, 0)),
                  OnlineEMZero=pp(get("online_em_1_over_t", "mae_pbar", target=0)),
                  OnlineEMThirty=pp(get("online_em_1_over_t", "mae_pbar")),
                  NewtonThirty=pp(get("online_newton_1_over_t", "mae_pbar")),
                  NewtonZero=pp(get("online_newton_1_over_t", "mae_pbar", target=0)),
                  CountZero=pp(get("count_share", "mae_pbar", target=0)),
                  CountThirty=pp(get("count_share", "mae_pbar")),
                  WeekEightThirty=pp(get("week8_share", "mae_pbar")),
                  WeekEightZero=pp(get("week8_share", "mae_pbar", target=0)),
                  CountThirtyEarly=pp(get("count_share", "mae_pbar", 9)),
                  CentralThirtyEarly=pp(get("central", "mae_pbar", 9)),
                  SmoothGapFinal=pp(get("smooth_const_0.05", "spread")),
                  SmoothGapMaxLate=pp(float(base["spread"][base["index"]["smooth_const_0.05"], 1, 199:].max())),
                  WeekEightGapFinal=pp(get("week8_share", "spread")),
                  SmoothMAEThirty=pp(get("smooth_const_0.05", "mae_pbar")))

    # Paired comparisons: same trials, so use the SE of per-trial differences.
    def paired(first, second, target):
        trial_mae = lambda m: np.abs(base["final"][base["index"][m], :, target] - rates[target]).mean(-1)
        diff = trial_mae(first) - trial_mae(second)
        return f"{100*diff.mean():+.2f}", f"{100*diff.std(ddof=1)/np.sqrt(len(diff)):.2f}"
    for key, args in (("PairSmooth", ("smooth_const_0.05", "week8_share", 1)),
                      ("PairSmoothDec", ("smooth_1_over_t", "week8_share", 0)),
                      ("PairCount", ("count_share", "week8_share", 0))):
        macros[f"{key}Diff"], macros[f"{key}SE"] = paired(*args)

    # Changing-rate table: errors against the current rate and the running average.
    checkpoints = (666, 1333, changing["pcur"].shape[-1] - 1)
    macros["ChangeCheckpoints"] = ", ".join(f"{c+1:,}" for c in checkpoints)
    rows, csv_rows = [], []
    for method in CHANGING_ROWS:
        i = changing["index"][method]
        cur = [changing["mae_pcur"][i, 1, c] for c in checkpoints]
        avg = [changing["mae_pbar"][i, 1, c] for c in checkpoints]
        rows.append(LABELS[method] + " & " + " & ".join(pp(v) for v in cur + avg) + r" \\")
        csv_rows.append([method] + [100*v for v in cur + avg])
    tables["changing_rate.csv"] = (["method"] + [f"mae_current_t{c+1}" for c in checkpoints]
                                   + [f"mae_average_t{c+1}" for c in checkpoints], csv_rows)
    macros["ChangingRows"] = "\n".join(rows)
    mid = checkpoints[1]
    pct = lambda value, digits=1: f"{100*value:.{digits}f}"
    macros.update(PbarMid=pct(changing["pbar"][1, mid], 0), PcurMid=pct(changing["pcur"][1, mid], 0),
                  SmoothDecMid=pct(changing["mean_estimate"][changing["index"]["smooth_1_over_t"], 1, mid]),
                  CountMid=pct(changing["mean_estimate"][changing["index"]["count_share"], 1, mid]),
                  ForgetMid=pct(changing["mean_estimate"][changing["index"]["count_share_forget_0.99"], 1, mid]),
                  SmoothDecFinalChange=pp(changing["mae_pbar"][changing["index"]["smooth_1_over_t"], 1, -1]))

    # Partial observation table (averaged over the five targets).
    rows, csv_rows = [], []
    early = 199
    for method in PARTIAL_ROWS:
        i = partial["index"][method]
        values = [np.nanmean(partial["mae_pbar_observers"][i, :, early]),
                  np.nanmean(partial["mae_pbar_non_observers"][i, :, early]),
                  np.nanmean(partial["mae_pbar_observers"][i, :, -1]),
                  np.nanmean(partial["mae_pbar_non_observers"][i, :, -1]),
                  np.nanmean(partial["spread"][i, :, -1])]
        rows.append(LABELS[method] + " & " + " & ".join(pp(v) for v in values) + r" \\")
        csv_rows.append([method] + [100*v for v in values])
    tables["partial_observation.csv"] = (["method", "mae_observers_t200", "mae_others_t200",
                                          "mae_observers_t2000", "mae_others_t2000", "gap_t2000"], csv_rows)
    macros["PartialRows"] = "\n".join(rows)
    pget = lambda m, k: pp(np.nanmean(partial[k][partial["index"][m], :, -1]))
    reached = lambda m: int(np.round((~np.isnan(partial["final"][partial["index"][m]])).sum(-1).mean()))
    macros.update(PartialWeekEightReach=str(reached("week8_share")), PartialCountReach=str(reached("count_share")),
                  PartialLocalReach=str(reached("local")))
    macros.update(PartialCountOthers=pget("count_share", "mae_pbar_non_observers"),
                  PartialCentral=pget("central", "mae_pbar_observers"),
                  PartialLocal=pget("local", "mae_pbar_observers"),
                  PartialSmoothOthers=pget("smooth_1_over_t", "mae_pbar_non_observers"),
                  PartialWeekEightOthers=pget("week8_share", "mae_pbar_non_observers"))

    # Week 7 SuMPE check: SuMPE = 1 - c_hat * kappa_retained with E[c_hat | data] = 1 - MLE.
    if week7_csv and Path(week7_csv).is_file():
        with open(week7_csv, newline="") as file:
            sumpe = [r for r in csv.DictReader(file) if r["method"] == "sumpe_estimated"
                     and r["status"] == "ok" and r["n_observations"] == "2000"]
        num = lambda key: np.array([float(r[key]) for r in sumpe])
        mle, est, c_hat, kappa = (num(k) for k in ("acceptance_prior_estimate", "attack_rate_estimate",
                                                    "c_hat", "kappa_retained"))
        check = dict(source=str(week7_csv), estimates=len(sumpe),
                     mean_acceptance_minus_one_minus_mle=float(np.mean(num("acceptance_mean") - (1 - mle))),
                     mean_one_minus_c_minus_mle_pp=100*float(np.mean(1 - c_hat - mle)),
                     sd_one_minus_c_minus_mle_pp=100*float(np.std(1 - c_hat - mle)),
                     mean_kappa_retained=float(kappa.mean()), share_kappa_below_one=float((kappa < 1).mean()),
                     mean_sumpe_minus_mle_pp=100*float(np.mean(est - mle)))
        (results/"week7_sumpe_check.json").write_text(json.dumps(check, indent=2) + "\n")
    else:
        check = json.loads((results/"week7_sumpe_check.json").read_text())
    macros.update(SumpeCount=str(check["estimates"]), SumpeOneMinusC=f"{check['sd_one_minus_c_minus_mle_pp']:.2f}",
                  SumpeKappa=f"{check['mean_kappa_retained']:.3f}",
                  SumpeKappaShare=f"{100*check['share_kappa_below_one']:.0f}",
                  SumpeGap=f"{check['mean_sumpe_minus_mle_pp']:.2f}")

    figure_error_over_time(base, figures, images)
    figure_paths(base, figures, images)
    figure_changing(changing, figures, images)
    figure_partial(partial, figures, images)
    for name, (header, rows_) in tables.items():
        with (figures/name).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows_)
    (document/"results.tex").write_text("\n".join(
        rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"visualization/results")
    parser.add_argument("--figures", type=Path, default=ROOT/"visualization/figures")
    parser.add_argument("--document", type=Path, default=ROOT/"document/Week9_Main_Report_LaTeX")
    parser.add_argument("--week7-csv", type=Path,
                        default=ROOT.parent/"week 7/visualization/four_cases/rate_estimates.csv",
                        help="Optional; if missing, the saved week7_sumpe_check.json is reused.")
    args = parser.parse_args()
    generate(args.results, args.figures, args.document, args.week7_csv)
