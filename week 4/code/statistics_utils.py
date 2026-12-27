"""Local trial statistics; no sibling directory is required."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t

CI_METHOD = "student_t_sample_sd_ddof1"
CI_METADATA = {
    "method": CI_METHOD, "confidence": 0.95, "scope": "pointwise mean across independent trials",
    "ddof": 1, "single_trial": "observed value only; CI absent",
    "assumption": "Student-t mean interval; exact under normal independent trial outcomes; otherwise approximate",
}

def mean_ci(values):
    numbers = np.asarray(values, dtype=float)
    if numbers.ndim != 1 or len(numbers) == 0 or not np.isfinite(numbers).all():
        raise ValueError("Need a nonempty finite one-dimensional sample")
    mean = float(numbers.mean())
    if len(numbers) == 1:
        return mean, math.nan
    half_width = float(t.ppf(.975, len(numbers)-1) * numbers.std(ddof=1) / math.sqrt(len(numbers)))
    return mean, half_width

def csv_half_width(values):
    width = mean_ci(values)[1]
    return width if math.isfinite(width) else None

def ci_caption(rows):
    # Trial tables contain one row per trial; progress tables already store n.
    groups = {}
    for row in rows:
        key = (row.get("attack_type"), row.get("gate_mode"))
        if "trials" in row:
            groups[key] = int(row["trials"])
        else:
            groups[key] = groups.get(key, 0) + 1
    counts = sorted(set(groups.values()))
    count = ",".join(map(str, counts))
    if counts == [1]:
        return "n=1 trial per group; observed values only (no CI)"
    return f"n={count} trials per group; pointwise 95% Student-t CI (sample SD)"

def refresh_legacy_intervals(output_dir: Path):
    """Convert the known legacy 1.96 * population SD / sqrt(n) export once.

    Recovers sample SD algebraically, preserving every saved mean and raw
    simulation table. Historical run source hashes remain historical.
    Refuse unknown statistics conventions rather than guessing.
    """
    meta_path = output_dir / "run_metadata.json"
    metadata = json.loads(meta_path.read_text())
    previous = metadata.get("confidence_intervals")
    if previous and previous.get("method") == CI_METHOD:
        return False
    if previous:
        raise ValueError("Unknown existing CI convention; explicit migration required")
    path = output_dir / "online_progress.csv"
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    for row in rows:
        n = int(row["trials"])
        if n < 1:
            raise ValueError("Invalid trial count")
        factor = float(t.ppf(.975, n-1) / 1.96 * math.sqrt(n/(n-1))) if n > 1 else None
        for key in fields:
            if key.endswith("_ci95"):
                row[key] = repr(float(row[key])*factor) if factor is not None else ""
    # Preserve a recoverable copy of the legacy export, without requiring it.
    backup = output_dir / "online_progress_legacy_population_ci.csv"
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)
    metadata["confidence_intervals"] = CI_METADATA
    metadata["statistics_refresh"] = {
        "source_formula": "1.96 * population SD / sqrt(n)",
        "means_and_raw_simulation_tables_unchanged": True,
        "statistics_helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    meta_path.write_text(json.dumps(metadata, indent=2)+"\n")
    return True
