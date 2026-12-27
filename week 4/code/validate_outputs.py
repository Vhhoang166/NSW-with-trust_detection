"""Stream and independently validate the three Week 4 per-agent CSVs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from itertools import zip_longest
import json
import math
from pathlib import Path
from project_paths import default_output_dir

KEY_FIELDS = ("attack_type", "gate_mode", "trial", "seed", "round", "agent_id")
PRIVATE_FIELDS = {"attacking", "true_attack_probability", "realized_attack_fraction",
                  "is_malicious", "true_valuation", "true_greedy_utility"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def boolean(value: str) -> bool:
    require(value in ("True", "False"), "Invalid boolean in CSV")
    return value == "True"


def validate_output(output: Path) -> dict:
    metadata = json.loads((output / "run_metadata.json").read_text())
    require(metadata["week"] == 4 and metadata["status"] == "complete",
            "Expected a completed Week 4 run")
    configurations = {
        (cfg["attack_type"], cfg["gate_mode"], str(cfg["trial"]), str(cfg["seed"])): cfg
        for cfg in metadata["configurations"]
    }
    beta, counts, attack_counts, round_cells = {}, {}, {}, {}
    rows = completed_rounds = excluded_rows = 0
    max_beta_error = max_budget_error = 0.
    with ExitStack() as stack:
        readers = [csv.DictReader(stack.enter_context((output / name).open(newline="")))
                   for name in ("observations.csv", "agent_trace.csv", "ground_truth.csv")]
        require(not (PRIVATE_FIELDS & set(readers[0].fieldnames)),
                "Ground truth leaked into the observations table")
        require(not ({"votes_post", "votes_required"} & set(readers[1].fieldnames)),
                "Obsolete detector voting columns remain")
        for observation, trace, truth in zip_longest(*readers):
            require(all(row is not None for row in (observation, trace, truth)),
                    "The per-agent tables have different lengths")
            key = tuple(observation[field] for field in KEY_FIELDS)
            require(key == tuple(trace[field] for field in KEY_FIELDS)
                    == tuple(truth[field] for field in KEY_FIELDS),
                    "Observation/trace/truth keys do not align")
            run = key[:4]
            require(run in configurations, "CSV trial is absent from metadata")
            cfg = configurations[run]
            n = cfg["n_legitimate"] + cfg["n_malicious"]
            k, j = int(key[4]), int(key[5])
            require(0 <= j < n and 1 <= k <= cfg["n_rounds"], "Invalid agent/round")
            agent = run + (j,)
            require(k == counts.get(agent, 0) + 1,
                    "An agent has a skipped or duplicate observation")
            counts[agent] = k
            value = float(observation["trust_observation"])
            require(math.isfinite(value) and 0 <= value <= 1, "Invalid raw observation")
            beta[agent] = beta.get(agent, 0.) + value
            for row in (observation, trace):
                error = abs(float(row["cumulative_trust"]) - beta[agent])
                max_beta_error = max(max_beta_error, error)
                require(error <= 1e-10, "beta differs from the sum of raw observations")
            allocation = float(trace["allocation_round"])
            excluded = boolean(trace["excluded"])
            require(math.isfinite(allocation) and allocation >= 0, "Invalid allocation")
            require(not excluded or allocation == 0., "Excluded agent received allocation")
            excluded_rows += int(excluded)
            require(math.isclose(allocation, float(trace["set_aside_allocation_round"])
                                 + float(trace["greedy_allocation_round"]), abs_tol=1e-12),
                    "Allocation components do not sum")
            attacking = boolean(truth["attacking"])
            is_malicious = j >= cfg["n_legitimate"]
            require(boolean(truth["is_malicious"]) == is_malicious, "Invalid evaluation label")
            probability = cfg["base_attack_prob"] if is_malicious and run[1] != "truthful" else 0.
            require(float(truth["true_attack_probability"]) == probability,
                    "Wrong true Byzantine attack probability")
            require(not attacking or probability > 0, "Attack recorded for a non-attacking agent")
            attack_counts[agent] = attack_counts.get(agent, 0) + int(attacking)
            require(math.isclose(float(truth["realized_attack_fraction"]),
                                 attack_counts[agent] / k, abs_tol=1e-12),
                    "Realized attack fraction does not match the attack prefix")
            cells = round_cells.setdefault(run, [])
            require(j == len(cells), "Expected every round to contain agents 0..n-1 once")
            cells.append(trace)
            if len(cells) == n:
                max_beta = max(beta[run + (subject,)] for subject in range(n))
                cutoff = cfg["xi_0"] * math.sqrt((1 + cfg["epsilon"]) * k * math.log(k + 1))
                for subject, cell in enumerate(cells):
                    gap = max_beta - beta[run + (subject,)]
                    require(math.isclose(float(cell["beta_gap_post"]), gap, abs_tol=1e-10)
                            and math.isclose(float(cell["xi_t"]), cutoff, abs_tol=1e-10),
                            "Central gap or threshold mismatch")
                    flagged = boolean(cell["flagged"])
                    require(flagged == (gap > cutoff), "Flag does not match the cumulative-trust rule")
                    expected_exclusion = flagged if run[1] == "detector" else (
                        subject >= cfg["n_legitimate"] if run[1] == "oracle" else False
                    )
                    require(boolean(cell["excluded"]) == expected_exclusion, "Gate policy mismatch")
                expected_budget = 0. if all(boolean(cell["excluded"]) for cell in cells) else 1.
                error = abs(math.fsum(float(cell["allocation_round"]) for cell in cells) - expected_budget)
                max_budget_error = max(max_budget_error, error)
                require(error <= 1e-10, "Round allocation exceeds or misses its budget")
                cells.clear()
                completed_rounds += 1
            rows += 1
    expected_rows = expected_rounds = 0
    for run, cfg in configurations.items():
        n = cfg["n_legitimate"] + cfg["n_malicious"]
        for j in range(n):
            require(counts.get(run + (j,)) == cfg["n_rounds"],
                    "Each agent must have exactly T observations")
        require(not round_cells.get(run), "Partial final round")
        expected_rows += n * cfg["n_rounds"]
        expected_rounds += cfg["n_rounds"]
    require(rows == expected_rows and completed_rounds == expected_rounds,
            "Incomplete output grid")
    return {"status": "passed", "runs": len(configurations),
            "completed_rounds_across_runs": completed_rounds,
            "rows_per_agent_table": rows,
            "observations_per_agent_min": min(counts.values()),
            "observations_per_agent_max": max(counts.values()),
            "max_beta_sum_error": max_beta_error,
            "max_round_budget_error": max_budget_error,
            "excluded_agent_rounds_checked": excluded_rows,
            "excluded_nonzero_allocation_rows": 0,
            "ground_truth_columns_in_observations": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?",
                        default=default_output_dir("outputs_central_byzantine"))
    args = parser.parse_args()
    print(json.dumps(validate_output(args.output), indent=2))
