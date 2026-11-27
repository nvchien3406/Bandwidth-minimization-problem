"""Merge official 600-second BMP benchmark CSVs into one clean analysis dataset.

Supports the full unified 72-instance Harwell-Boeing suite (Table 6 + Table 7,
30 <= n <= 992, 16 configurations = 1,152 runs) as well as the legacy n < 400
subset (--scope lt400).

Original per-runner CSVs and SQLite checkpoints remain authoritative. Removing
machine/environment log columns from the presentation export does not imply a
single-machine study.
"""

import argparse
from collections import Counter
import csv
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_benchmarks import BENCHMARK_SUITE

SAT_SOLVERS = ("order-inc", "order-iter", "pairwise-inc", "pairwise-iter")
AMO_METHODS = ("pairwise", "sequential", "product")
BASELINES = ("cplex-cp", "cplex-mip", "gurobi", "cp-sat")
CONFIGS = [(s, a) for a in AMO_METHODS for s in SAT_SOLVERS] + [
    (s, "") for s in BASELINES
]

NON_NUMERIC_BW = {
    "",
    "TIMEOUT",
    "MEM_EXCEED",
    "MEM_LIMIT",
    "LIMIT",
    "ERROR",
    "INTERRUPTED",
}
VALID_STATUSES = {"OPTIMAL", "TIMEOUT", "MEM_LIMIT", "ERROR"}

FIELDS = [
    "Instance",
    "Table",
    "Size_Tier",
    "n",
    "m",
    "Components",
    "Max_Comp_n",
    "Paper_LB",
    "Paper_Best",
    "RCM_BW",
    "Solver",
    "AMO_Method",
    "Timeout_s",
    "Memory_Limit_GiB",
    "Status",
    "Bandwidth",
    "Eff_Bandwidth",
    "Beat_RCM",
    "Runtime_s",
    "Iterations",
    "Clauses",
    "Vars",
    "Constraints",
    "LB_Proven",
    "UB_Found",
    "Gap_Absolute",
    "Use_Components",
    "Threads",
    "Solution_Source",
    "Error",
]


def classify_size_tier(n_val: int) -> str:
    """Assign one of the four standardized vertex-count tiers."""
    if n_val < 100:
        return "Small (n<100)"
    if n_val < 200:
        return "Medium (100<=n<200)"
    if n_val < 400:
        return "Large (200<=n<400)"
    return "Very Large (n>=400)"


def load_graph_metadata(instance_names):
    """Compute exact RCM bandwidth and connected-component stats from data/*.mtx."""
    meta = {}
    try:
        from src.graph import GraphData
    except Exception:
        return meta

    suite_by_name = {entry["name"]: entry for entry in BENCHMARK_SUITE}
    for name in sorted(instance_names):
        entry = suite_by_name.get(name)
        rel_path = entry["file"] if entry else f"data/{name}.mtx"
        mtx_path = ROOT / rel_path
        if not mtx_path.is_file():
            continue
        graph = GraphData.from_mtx(str(mtx_path), name=name)
        comps = graph.get_connected_components()
        meta[name] = {
            "RCM_BW": int(graph.compute_rcm_ub()),
            "Components": len(comps),
            "Max_Comp_n": max(c.n for c in comps) if comps else graph.n,
        }
    return meta


def _read_assignment(path: Path):
    return {
        word
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        for word in line.split("#")[0].split()
    }


def _collect_sources(scope: str):
    """Return list of (assigned_names, csv_filename, solvers, amo, tier_tag)."""
    plan = []
    assigned_all = set()

    # Instances with n < 400 (42 matrices: 14 per person)
    assigned_lt400 = set()
    for person in (1, 2, 3):
        names = _read_assignment(ROOT / f"config/split42_person{person}.txt")
        if len(names) != 14 or (assigned_lt400 & names):
            raise ValueError(f"Invalid split42 assignment for person {person}")
        assigned_lt400.update(names)
        for amo in AMO_METHODS:
            plan.append(
                (names, f"split42_person{person}_{amo}_600.csv", SAT_SOLVERS, amo, "lt400")
            )
        plan.append(
            (names, f"baselines_person{person}_600.csv", BASELINES[:3], "", "lt400")
        )
        plan.append(
            (names, f"cpsat_person{person}_600.csv", ("cp-sat",), "", "lt400")
        )
    assigned_all.update(assigned_lt400)

    if scope == "all72":
        # Instances with n >= 400 (30 matrices: 10 per person)
        assigned_ge400 = set()
        for person in (1, 2, 3):
            names = _read_assignment(ROOT / f"config/table7_large_person{person}.txt")
            if len(names) != 10 or (assigned_ge400 & names) or (assigned_all & names):
                raise ValueError(
                    f"Invalid table7_large assignment for person {person}"
                )
            assigned_ge400.update(names)
            for amo in AMO_METHODS:
                plan.append(
                    (
                        names,
                        f"table7_large_person{person}_{amo}_600.csv",
                        SAT_SOLVERS,
                        amo,
                        "ge400",
                    )
                )
            plan.append(
                (
                    names,
                    f"table7_large_person{person}_baselines_600.csv",
                    BASELINES[:3],
                    "",
                    "ge400",
                )
            )
            plan.append(
                (
                    names,
                    f"table7_large_person{person}_cpsat_600.csv",
                    ("cp-sat",),
                    "",
                    "ge400",
                )
            )
        assigned_all.update(assigned_ge400)

    return assigned_all, plan


def _normalize_bandwidth(raw_value: str, key):
    value_str = (raw_value or "").strip()
    if value_str in NON_NUMERIC_BW:
        return ""
    value = float(value_str)
    if not math.isfinite(value) or value < 0 or not value.is_integer():
        raise ValueError(f"Invalid numeric bandwidth for {key}: {raw_value!r}")
    return str(int(value))


def merge(output: Path, scope: str = "all72"):
    if scope not in ("all72", "lt400"):
        raise ValueError(f"Unsupported scope: {scope}")

    assigned, plan = _collect_sources(scope)
    graph_meta = load_graph_metadata(assigned)

    rows_by_config = {}
    source_files = []
    total_raw_attempts = 0
    dropped_interrupted = 0
    missing_mem_cap_notes = []

    for names, filename, solvers, amo, tier_tag in plan:
        path = ROOT / "results" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing source CSV: {path}")
        source_files.append(path.resolve())

        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        total_raw_attempts += len(records)

        # 1) Deduplicate within each Job_ID by maximum Attempt
        latest_by_job = {}
        for record in records:
            if None in record or any(v is None for v in record.values()):
                raise ValueError(f"Malformed CSV row in {filename}")
            job_id = record.get("Job_ID", "").strip()
            if not job_id:
                raise ValueError(f"Missing Job_ID in {filename}")
            attempt = int(record["Attempt"])
            if job_id not in latest_by_job or attempt > int(
                latest_by_job[job_id]["Attempt"]
            ):
                latest_by_job[job_id] = record
            elif (
                attempt == int(latest_by_job[job_id]["Attempt"])
                and record != latest_by_job[job_id]
            ):
                raise ValueError(
                    f"Conflicting records for Job_ID={job_id} attempt {attempt}: {filename}"
                )

        # 2) Group by logical experiment key (Instance, Solver, AMO_Method)
        per_key = {}
        for record in latest_by_job.values():
            instance = record["Instance"].strip()
            solver = record["Solver"].strip()
            rec_amo = record.get("AMO_Method", "").strip()
            if (
                instance not in names
                or solver not in solvers
                or rec_amo != amo
                or float(record["Timeout_s"]) != 600.0
            ):
                raise ValueError(
                    f"Unexpected experiment configuration in {filename}: "
                    f"{instance}/{solver}/{rec_amo}"
                )
            if record.get("Strategy", "linear") != "linear":
                raise ValueError(f"Unexpected SAT strategy in {filename}")

            key = (instance, solver, amo)
            per_key.setdefault(key, []).append(record)

        for key, candidates in per_key.items():
            completed = [r for r in candidates if r.get("Status") != "INTERRUPTED"]
            interrupted = [r for r in candidates if r.get("Status") == "INTERRUPTED"]
            if not completed:
                raise ValueError(
                    f"Only INTERRUPTED records found for {key} in {filename}"
                )
            if len(completed) > 1:
                raise ValueError(
                    f"Multiple completed Job_IDs for {key} in {filename}; inspect source records"
                )
            dropped_interrupted += len(interrupted)
            record = completed[0]

            if key in rows_by_config:
                raise ValueError(
                    f"Duplicate completed record across files for {key}; inspect source records"
                )

            status = record.get("Status", "").strip()
            if status not in VALID_STATUSES:
                raise ValueError(
                    f"Unsupported status {status!r} for {key} in {filename}"
                )

            instance, solver, rec_amo = key
            n_val = int(record["n"])
            mem_cap = (record.get("Memory_Limit_GiB") or "").strip()
            if tier_tag == "ge400" and rec_amo != "" and not mem_cap:
                missing_mem_cap_notes.append((filename, instance, solver, rec_amo, status))

            bw_str = _normalize_bandwidth(record.get("Bandwidth", ""), key)
            ginfo = graph_meta.get(instance, {})
            rcm_bw = ginfo.get("RCM_BW")

            if rcm_bw is not None:
                if bw_str != "":
                    bw_int = int(bw_str)
                    eff_bw_str = str(min(bw_int, rcm_bw))
                    beat_rcm_str = "True" if bw_int < rcm_bw else "False"
                else:
                    eff_bw_str = str(rcm_bw)
                    beat_rcm_str = "False"
            else:
                eff_bw_str = bw_str
                beat_rcm_str = ""

            clean = {field: record.get(field, "") for field in FIELDS}
            clean["Instance"] = instance
            clean["Size_Tier"] = classify_size_tier(n_val)
            clean["Components"] = (
                str(ginfo["Components"]) if "Components" in ginfo else ""
            )
            clean["Max_Comp_n"] = (
                str(ginfo["Max_Comp_n"]) if "Max_Comp_n" in ginfo else ""
            )
            clean["RCM_BW"] = str(rcm_bw) if rcm_bw is not None else ""
            clean["Solver"] = solver
            clean["AMO_Method"] = rec_amo
            clean["Memory_Limit_GiB"] = mem_cap
            clean["Status"] = status
            clean["Bandwidth"] = bw_str
            clean["Eff_Bandwidth"] = eff_bw_str
            clean["Beat_RCM"] = beat_rcm_str
            rows_by_config[key] = clean

    if scope == "all72":
        expected_names = {entry["name"] for entry in BENCHMARK_SUITE}
    else:
        expected_names = {
            entry["name"] for entry in BENCHMARK_SUITE if entry["paper_n"] < 400
        }

    if assigned != expected_names:
        raise ValueError(
            f"Assignments do not match expected suite for scope={scope}: "
            f"missing={sorted(expected_names - assigned)}, "
            f"extra={sorted(assigned - expected_names)}"
        )

    expected_grid = {
        (name, solver, amo) for name in assigned for solver, amo in CONFIGS
    }
    if set(rows_by_config) != expected_grid:
        missing = expected_grid - set(rows_by_config)
        extra = set(rows_by_config) - expected_grid
        raise ValueError(
            f"Incomplete experiment grid: missing={len(missing)} ({sorted(missing)[:5]}), "
            f"extra={len(extra)} ({sorted(extra)[:5]})"
        )

    output = Path(output).resolve()
    if output in source_files:
        raise ValueError("Output must not overwrite an original raw result CSV")

    config_order = {cfg: idx for idx, cfg in enumerate(CONFIGS)}
    rows = sorted(
        rows_by_config.values(),
        key=lambda r: (
            int(r["Table"]),
            int(r["n"]),
            r["Instance"],
            config_order[(r["Solver"], r["AMO_Method"])],
        ),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(
        f"Scope: {scope} ({len(assigned)} instances x {len(CONFIGS)} configs = {len(rows)} rows)"
    )
    print(
        f"Input: {len(source_files)} raw CSVs, {total_raw_attempts} recorded rows "
        f"({dropped_interrupted} superseded INTERRUPTED job(s) filtered)"
    )
    print(
        f"Graph metadata: computed RCM_BW & Components for {len(graph_meta)}/{len(assigned)} instances"
    )
    print(f"Status summary: {dict(Counter(r['Status'] for r in rows))}")
    if missing_mem_cap_notes:
        print(
            f"Note: {len(missing_mem_cap_notes)} SAT run(s) with n>=400 have empty Memory_Limit_GiB "
            "(preserved as recorded):"
        )
        for fn, inst, sol, amo_m, st in missing_mem_cap_notes:
            print(f"  - {fn}: {inst} / {sol} / {amo_m} [{st}]")
    print(f"Saved: {output}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope",
        choices=("all72", "lt400"),
        default="all72",
        help="Merge all 72 Table 6/7 instances (default) or only the 42 n<400 subset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/results.csv",
        help="Destination CSV path (default: results/results.csv).",
    )
    args = parser.parse_args()
    merge(args.output, scope=args.scope)


if __name__ == "__main__":
    main()
