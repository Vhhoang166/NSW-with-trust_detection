"""Stream and independently validate the three Week 4 per-agent CSVs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import hashlib
from itertools import zip_longest
import json
import math
import struct
from pathlib import Path
from project_paths import default_output_dir

KEY_FIELDS = ("attack_type", "gate_mode", "trial", "seed", "round", "agent_id")
RATE_MODES = {"original_mpe", "sumpe_estimated", "em_only", "sumpe_oracle"}

PRIVATE_FIELDS = {"attacking", "true_attack_probability", "realized_attack_fraction",
                  "is_malicious", "true_valuation", "true_greedy_utility"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def boolean(value: str) -> bool:
    require(value in ("True", "False"), "Invalid boolean in CSV")
    return value == "True"


def rate_value(row, field):
    raw = row.get(field)
    if raw in (None, ""):
        return None
    value = float(raw)
    require(math.isfinite(value) and 0 <= value <= 1, f"Invalid rate/threshold in {field}")
    return value


def estimate_round(row, field):
    raw = row.get(field)
    return int(raw) if raw not in (None, "") else None


def same_rate(actual, expected, message):
    require((actual is None and expected is None) or
            (actual is not None and expected is not None and
             math.isclose(actual, expected, abs_tol=1e-12)), message)


def load_rate_grid(output, metadata, configurations):
    rate_runs = {run:cfg for run,cfg in configurations.items() if run[1] in RATE_MODES}
    expected = set()
    if rate_runs:
        warmup,interval = metadata["warmup"],metadata["estimate_every"]
        require(warmup >= 30 and interval >= 1, "Invalid metadata checkpoint schedule")
        for run,cfg in rate_runs.items():
            for k in range(warmup,cfg["n_rounds"]+1,interval):
                for j in range(cfg["n_legitimate"]+cfg["n_malicious"]):
                    expected.add(run+(str(k),str(j)))
    path = output / "rate_checkpoints.csv"
    require(not rate_runs or path.is_file(), "Required rate_checkpoints.csv is missing")
    records = {}
    if path.exists():
        with path.open(newline="") as handle:
            reader=csv.DictReader(handle)
            require(reader.fieldnames is not None, "Checkpoint CSV has no header")
            require(not (PRIVATE_FIELDS & set(reader.fieldnames)), "Ground truth leaked into checkpoints")
            required=set(KEY_FIELDS)|{"method","status","n_mixture","n_reference","attack_rate_estimate",
                "decision_rate_used","decision_estimate_round","decision_threshold","decision_status","flagged"}
            if metadata.get("rate_log_schema_version",1)>=2:
                required|={"fallback_method","fallback_attack_rate","fallback_threshold","decision_method",
                           "last_valid_primary_rate","last_valid_primary_round"}
            require(not rate_runs or required <= set(reader.fieldnames), "Checkpoint CSV missing required columns")
            for row in reader:
                key=tuple(row[field] for field in KEY_FIELDS)
                require(key in expected, "Checkpoint outside expected mode/trial/agent/schedule grid")
                require(key not in records, "Duplicate rate checkpoint")
                require(row["method"]==key[1], "Checkpoint method differs from gate mode")
                require(int(row["n_mixture"])==int(row["round"]), "Estimator F is not the complete raw history")
                require(int(row["n_reference"])>=30, "Insufficient reference H")
                if metadata.get("reference_size"):
                    require(int(row["n_reference"])==metadata["reference_size"], "Reference H was changed")
                primary=rate_value(row,"attack_rate_estimate")
                if row["status"]=="ok":
                    require(primary is not None, "Successful estimate has no rate")
                    if row["method"]=="em_only":
                        require(all(not row.get(f) for f in ("c_hat","kappa_retained","kappa_estimate","n_retained")),
                                "EM-only estimate incorrectly claims TIcE/SuMPE correction")
                        same_rate(primary,rate_value(row,"acceptance_prior_estimate"),"EM-only rate differs from EM prior")
                    else:
                        retained=int(row["n_retained"]);c=rate_value(row,"c_hat")
                        require(30<=retained<=int(row["n_mixture"]), "Invalid successful retained count")
                        same_rate(c,retained/int(row["n_mixture"]),"Retention denominator mismatch")
                        kr=rate_value(row,"kappa_retained");kp=rate_value(row,"kappa_estimate")
                        require(kr is not None and kp is not None, "Missing successful kappa")
                        same_rate(kp,c*kr,"SuMPE correction mismatch")
                        same_rate(primary,1-kp,"Attack complement taken before correction")
                        if row["method"]=="original_mpe":
                            require(retained==int(row["n_mixture"]), "Original MPE subsampled F")
                else:
                    require(primary is None,"Failure fabricated a primary attack rate")
                records[key]=row
    require(set(records)==expected, "Incomplete rate checkpoint grid")
    # Reconstruct both the primary estimator and the effective decision state.
    # This independently checks held values after failure and EM threshold changes.
    states={}
    for run,cfg in rate_runs.items():
        primary_tau=float(metadata["thresholds"][run[1]])
        for j in range(cfg["n_legitimate"]+cfg["n_malicious"]):
            state={"rate":None,"round":None,"method":None,"threshold":primary_tau,
                   "primary_rate":None,"primary_round":None,"flagged":False,"status":"warmup"}
            for k in range(metadata["warmup"],cfg["n_rounds"]+1,metadata["estimate_every"]):
                key=run+(str(k),str(j));row=records[key]
                primary=rate_value(row,"attack_rate_estimate")
                fallback=row.get("fallback_method")
                if row["status"]=="ok":
                    require(not fallback, "Successful primary estimate unexpectedly used fallback")
                    state.update(rate=primary,round=k,method=run[1],threshold=primary_tau,
                                 primary_rate=primary,primary_round=k)
                    decision_status="updated"
                elif fallback:
                    require(run[1]=="sumpe_estimated" and fallback=="em_only_fallback" and
                            row["status"] in ("no_retained_samples","insufficient_retained_samples"),
                            "Fallback used outside learned low-retention policy")
                    require(0<=int(row["n_retained"])<30,"Fallback did not have low retention")
                    fallback_rate=rate_value(row,"fallback_attack_rate")
                    require(fallback_rate is not None,"Fallback has no EM rate")
                    same_rate(fallback_rate,rate_value(row,"acceptance_prior_estimate"),"Fallback fabricated an EM rate")
                    tau=float(metadata["thresholds"]["em_only_fallback"])
                    same_rate(rate_value(row,"fallback_threshold"),tau,"Fallback threshold not independently calibrated")
                    state.update(rate=fallback_rate,round=k,method=fallback,threshold=tau)
                    decision_status="fallback_em"
                else:
                    require(rate_value(row,"fallback_attack_rate") is None and rate_value(row,"fallback_threshold") is None,
                            "Failure contains an unlabeled fallback")
                    decision_status="held_after_failure"
                state['status']=row['status']
                state['flagged']=state['rate'] is not None and state['rate']>state['threshold']
                require(row['decision_status']==decision_status,"Wrong checkpoint decision policy")
                same_rate(rate_value(row,'decision_rate_used'),state['rate'],"Last valid decision rate was not held")
                require(estimate_round(row,'decision_estimate_round')==state['round'],"Wrong held decision round")
                same_rate(rate_value(row,'decision_threshold'),state['threshold'],"Wrong effective decision threshold")
                require(boolean(row['flagged'])==state['flagged'],"Checkpoint flag differs from decision")
                if metadata.get('rate_log_schema_version',1)>=2:
                    require((row['decision_method'] or None)==state['method'],"Decision method was not held")
                    same_rate(rate_value(row,'last_valid_primary_rate'),state['primary_rate'],"Last valid primary estimate was not held")
                    require(estimate_round(row,'last_valid_primary_round')==state['primary_round'],"Wrong last valid primary round")
                states[key]=dict(state)
    return records,states,rate_runs


def validate_output(output: Path) -> dict:
    metadata = json.loads((output / "run_metadata.json").read_text())
    require(metadata["week"] in (4, "4.5") and metadata["status"] == "complete",
            "Expected a completed Week 4/4.5 run")
    configurations = {
        (cfg["attack_type"], cfg["gate_mode"], str(cfg["trial"]), str(cfg["seed"])): cfg
        for cfg in metadata["configurations"]
    }
    require(len(configurations)==len(metadata["configurations"]), "Duplicate run configuration")
    expected_runs={(attack,mode,str(trial)) for attack in metadata["attacks"]
                   for mode in metadata["modes"] for trial in range(1,metadata["trials"]+1)}
    require({run[:3] for run in configurations}==expected_runs,"Incomplete metadata run grid")
    checkpoints,checkpoint_states,rate_runs=load_rate_grid(output,metadata,configurations)
    current_states={}
    beta, counts, attack_counts, round_cells = {}, {}, {}, {}
    rows = completed_rounds = excluded_rows = 0
    observation_hashes = {}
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
            observation_hashes.setdefault(run, hashlib.sha256()).update(struct.pack("!d", value))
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
                    if run[1] in RATE_MODES:
                        agent_key=run+(str(subject),)
                        checkpoint_key=run+(str(k),str(subject))
                        if checkpoint_key in checkpoint_states:
                            current_states[agent_key]=checkpoint_states[checkpoint_key]
                        state=current_states.get(agent_key,{
                            "rate":None,"round":None,"method":None,"threshold":float(metadata["thresholds"][run[1]]),
                            "primary_rate":None,"primary_round":None,"flagged":False,"status":"warmup"})
                        same_rate(rate_value(cell,"estimated_attack_rate"),state['rate'],"Trace decision rate differs from checkpoint/held state")
                        require(estimate_round(cell,"rate_estimate_round")==state['round'],"Trace decision round differs from held state")
                        same_rate(rate_value(cell,"rate_threshold"),state['threshold'],"Trace decision threshold differs from held state")
                        require(cell['rate_status']==state['status'],"Trace status differs from latest checkpoint")
                        if metadata.get('rate_log_schema_version',1)>=2:
                            require((cell['rate_decision_method'] or None)==state['method'],"Trace effective method differs")
                            same_rate(rate_value(cell,'last_valid_primary_rate'),state['primary_rate'],"Trace primary rate differs")
                            require(estimate_round(cell,'last_valid_primary_round')==state['primary_round'],"Trace primary round differs")
                        expected_flag=state['flagged']
                    else:
                        expected_flag=gap>cutoff
                    require(flagged==expected_flag,"Flag does not match its detector rule")
                    active=k>=cfg.get('gate_start_round',1)
                    expected_exclusion=active and (flagged if run[1] in ({"detector"}|RATE_MODES) else (
                        subject>=cfg['n_legitimate'] if run[1]=='oracle' else False))
                    require(boolean(cell['excluded'])==expected_exclusion,"Gate start/policy mismatch")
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
    pairs = {}
    for run, digest in observation_hashes.items():
        if run[1] == "truthful":
            continue
        pairs.setdefault((run[0], run[2], run[3]), set()).add(digest.hexdigest())
    require(all(len(hashes) == 1 for hashes in pairs.values()),
            "Compared gates did not share the same observation stream")
    return {"status": "passed", "rate_checkpoint_rows": len(checkpoints),
            "rate_checkpoints_required": bool(rate_runs),
            "checkpoint_decisions_match_agent_trace": True, "runs": len(configurations),
            "paired_observation_streams_identical": True,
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
                        default=default_output_dir("outputs_week45"))
    args = parser.parse_args()
    print(json.dumps(validate_output(args.output), indent=2))
