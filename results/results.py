"""CLI inspector for raw BMP benchmark CSVs and the unified 72-instance dataset."""

import argparse
from pathlib import Path
import sys

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RESULTS_DIR = Path(__file__).resolve().parent


def inspect_raw_csvs(person: str = "all", group: str = "all"):
    patterns = []
    persons = ["1", "2", "3"] if person == "all" else [person]
    groups = ["split42", "table7_large"] if group == "all" else [group]

    for p in persons:
        if "split42" in groups:
            patterns.extend([
                f"split42_person{p}_*_600.csv",
                f"baselines_person{p}_600.csv",
                f"cpsat_person{p}_600.csv",
            ])
        if "table7_large" in groups:
            patterns.append(f"table7_large_person{p}_*_600.csv")

    files = []
    seen = set()
    for pat in patterns:
        for path in sorted(RESULTS_DIR.glob(pat)):
            if path.name not in seen:
                seen.add(path.name)
                files.append(path)

    if not files:
        print("Khong tim thay file ket qua CSV phu hop trong thu muc results/.")
        return

    rows = []
    for csv_file in files:
        df = pd.read_csv(csv_file)
        if "Job_ID" in df.columns and "Attempt" in df.columns:
            latest = (
                df.sort_values("Attempt")
                .drop_duplicates(subset=["Job_ID"], keep="last")
            )
        else:
            latest = df
        counts = latest["Status"].value_counts().to_dict() if "Status" in latest else {}
        rows.append({
            "File": csv_file.name,
            "Raw_Rows": len(df),
            "Unique_Jobs": len(latest),
            "OPTIMAL": counts.get("OPTIMAL", 0),
            "TIMEOUT": counts.get("TIMEOUT", 0),
            "MEM_LIMIT": counts.get("MEM_LIMIT", 0),
            "ERROR": counts.get("ERROR", 0),
            "INTERRUPTED": counts.get("INTERRUPTED", 0),
        })

    summary = pd.DataFrame(rows)
    print(f"\n=== RAW BENCHMARK FILES ({len(summary)} CSVs) ===")
    print(summary.to_string(index=False))
    print(
        "\nTong unique jobs:",
        int(summary["Unique_Jobs"].sum()),
        "| OPTIMAL:",
        int(summary["OPTIMAL"].sum()),
        "| TIMEOUT:",
        int(summary["TIMEOUT"].sum()),
        "| MEM_LIMIT:",
        int(summary["MEM_LIMIT"].sum()),
        "| ERROR:",
        int(summary["ERROR"].sum()),
        "| INTERRUPTED:",
        int(summary["INTERRUPTED"].sum()),
    )


def inspect_merged(csv_path: Path):
    if not csv_path.is_file():
        print(f"Chua co file gop: {csv_path}. Chay `python merge_results.py` truoc.")
        return

    df = pd.read_csv(csv_path)
    df["AMO_Method"] = df["AMO_Method"].fillna("")
    df["Config"] = df.apply(
        lambda r: r["Solver"]
        if r["AMO_Method"] == ""
        else f"{r['Solver']}/{r['AMO_Method']}",
        axis=1,
    )
    for col in ("Bandwidth", "Eff_Bandwidth", "Paper_Best", "RCM_BW"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    n_inst = df["Instance"].nunique()
    print(f"\n=== MERGED DATASET: {csv_path.name} ({len(df)} rows, {n_inst} instances) ===")

    records = []
    for cfg, grp in df.groupby("Config", sort=False):
        eff_gap = grp["Eff_Bandwidth"] - grp["Paper_Best"]
        beat = (
            grp["Beat_RCM"].astype(str).eq("True").sum()
            if "Beat_RCM" in grp.columns
            else 0
        )
        match_best = int((grp["Eff_Bandwidth"] <= grp["Paper_Best"]).sum())
        records.append({
            "Config": cfg,
            "OPT": int(grp["Status"].eq("OPTIMAL").sum()),
            "TO": int(grp["Status"].eq("TIMEOUT").sum()),
            "MEM": int(grp["Status"].eq("MEM_LIMIT").sum()),
            "ERR": int(grp["Status"].eq("ERROR").sum()),
            "BeatRCM": int(beat),
            "MatchBest": match_best,
            "MeanEffGap": round(float(eff_gap.mean()), 2),
            "MedEffGap": round(float(eff_gap.median()), 1),
        })

    out = pd.DataFrame(records)
    print(out.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--person",
        choices=("all", "1", "2", "3"),
        default="all",
        help="Filter raw CSVs by contributor split.",
    )
    parser.add_argument(
        "--group",
        choices=("all", "split42", "table7_large"),
        default="all",
        help="Filter raw CSVs by size batch.",
    )
    parser.add_argument(
        "--merged",
        type=Path,
        default=RESULTS_DIR / "results.csv",
        help="Path to merged results CSV.",
    )
    parser.add_argument(
        "--merged-only",
        action="store_true",
        help="Display only the merged dataset summary.",
    )
    args = parser.parse_args()

    if not args.merged_only:
        inspect_raw_csvs(person=args.person, group=args.group)
    inspect_merged(args.merged)


if __name__ == "__main__":
    main()
