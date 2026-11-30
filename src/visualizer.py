"""Publication-grade BMP visualization and table generator powered by cnsplots.

Reads the unified 72-instance benchmark dataset (``results/results.csv``) and
Harwell-Boeing matrices (``data/*.mtx``) to generate the 5 English publication
figures (300-dpi PNG + vector PDF + SVG) and CSV/LaTeX tables aligned with
Research Questions RQ1--RQ3:

- Fig 1 (`fig1_bmp_principle`): Fixed 6-vertex/8-edge BMP labeling principle &
  `will57` sparsity bands (Original, RCM, and SAT Optimal).
- Fig 2 (`fig_rq1_cnf_speed`, RQ1): 1-step CNF clause scaling across 3 AMOs
  (30 <= n <= 992) & 3-AMO runtime crossover on `order-inc` and `order-iter`.
- Fig 3 (`fig_rq2_memory_5gib`, RQ2): Incremental vs Iterative clause
  accumulation, 5 GiB within-limit execution on 30 Very Large matrices, and
  32-instance status boundary map (343 <= n <= 992).
- Fig 4 (`fig_rq3_sat_iter_vs_inc`, RQ3 Part A): Head-to-head EffBW wins
  (Iterative vs. Incremental across 12 SAT configs) and OPT proof time (Sequential AMO).
- Fig 5 (`fig_rq3_best_sat_vs_cpilp`, RQ3 Part B): OPT proof cactus curve
  comparing `Order-Iter (Seq)` against 4 CP/ILP baselines across 72 matrices.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

import cnsplots as cns

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAT_SOLVERS = ("order-inc", "order-iter", "pairwise-inc", "pairwise-iter")
AMO_METHODS = ("pairwise", "sequential", "product")
ALL_FIVE_AMO = ("pairwise", "binary", "commander", "sequential", "product")
BASELINES = ("cp-sat", "cplex-cp", "gurobi", "cplex-mip")

SAT_CONFIGS_ORDER = [
    "order-iter/sequential",
    "order-iter/pairwise",
    "order-iter/product",
    "order-inc/sequential",
    "order-inc/product",
    "order-inc/pairwise",
    "pairwise-iter/pairwise",
    "pairwise-iter/product",
    "pairwise-iter/sequential",
    "pairwise-inc/sequential",
    "pairwise-inc/pairwise",
    "pairwise-inc/product",
]

CROSS_PARADIGM_CONFIGS = [
    "cp-sat",
    "cplex-cp",
    "gurobi",
    "cplex-mip",
    "order-iter/sequential",
    "order-iter/product",
    "order-inc/pairwise",
    "pairwise-iter/pairwise",
]

DISPLAY_NAMES = {
    "cp-sat": "OR-Tools CP-SAT",
    "cplex-cp": "CPLEX-CP",
    "gurobi": "Gurobi MIP",
    "cplex-mip": "CPLEX-MIP",
    "order-iter/sequential": "Order-Iter (Seq)",
    "order-iter/product": "Order-Iter (Prod)",
    "order-iter/pairwise": "Order-Iter (PW)",
    "order-inc/sequential": "Order-Inc (Seq)",
    "order-inc/product": "Order-Inc (Prod)",
    "order-inc/pairwise": "Order-Inc (PW)",
    "pairwise-iter/pairwise": "PW-Iter (PW)",
    "pairwise-iter/sequential": "PW-Iter (Seq)",
    "pairwise-iter/product": "PW-Iter (Prod)",
    "pairwise-inc/pairwise": "PW-Inc (PW)",
    "pairwise-inc/sequential": "PW-Inc (Seq)",
    "pairwise-inc/product": "PW-Inc (Prod)",
}

SHORT_NAMES = {
    "cp-sat": "CP-SAT",
    "cplex-cp": "CPX-CP",
    "gurobi": "Gurobi",
    "cplex-mip": "CPX-MIP",
    "order-iter/sequential": "Ord-Iter\nSeq",
    "order-iter/product": "Ord-Iter\nProd",
    "order-inc/pairwise": "Ord-Inc\nPW",
    "pairwise-iter/pairwise": "PW-Iter\nPW",
}

TIERS_EN = [
    "Small (n<100)",
    "Medium (100<=n<200)",
    "Large (200<=n<400)",
    "Very Large (n>=400)",
]

# Exact Okabe-Ito + complementary palette matching the original BMP report figures
PAL = {
    "orange": "#E69F00",      # Okabe-Ito amber/orange (BeatRCM, Order-Inc/Seq, Medium tier)
    "sky": "#56B4E9",         # Okabe-Ito sky blue (OPT, CP-SAT, RCM spy)
    "green": "#009E73",       # Okabe-Ito emerald green (MatchBest, CPLEX-CP, Order/Prod, OPT)
    "blue": "#0072B2",        # Okabe-Ito deep blue (Gurobi, Order+PW, PW-Iter/PW, Large tier)
    "vermilion": "#D55E00",   # Okabe-Ito vermilion (Order+Binary, Best SAT in 5d, Order-Iter/Prod)
    "pink": "#CC79A7",        # Okabe-Ito mauve/pink (Commander AMO)
    "crimson": "#C0392B",     # Highlight red (B=5 arc, envelope, OOM, Heap line, Very Large tier)
    "dark_red": "#922B21",    # Deep crimson (PW base bars, PW-Inc trend)
    "rose_light": "#E6B0AA",  # Pale rose (PW edge stacked bars)
    "blush": "#FADBD8",       # Light pink fill (toy arbitrary nodes)
    "mint_light": "#A3E4D7",  # Pale mint (Order edge stacked bars)
    "mint_pale": "#D1F2EB",   # Very pale mint (toy optimal nodes)
    "teal_dark": "#117A65",   # Dark teal text (toy optimal title/nodes)
    "slate": "#415161",       # Dark slate (Paper Best, CPLEX-MIP, PW+PW line)
    "slate_mid": "#5E6E7F",   # Mid slate (original matrix spy, arcs)
    "gray": "#95A5A6",        # Medium gray (CPLEX-MIP bars, TIMEOUT)
    "gray_light": "#BDC3C7",  # Light gray (RCM / SAT-0It bars, MEM_LIMIT diamonds)
    "dark": "#1A1A1A",
}


def configure_cns_style():
    """Apply Okabe-Ito publication styling powered by cnsplots."""
    cns.setup_matplotlib(
        color_cycle="OkabeIto",
        title_fontsize=10.2,
        title_fontweight="bold",
        legend_fontsize=7.6,
        axes_linewidth=0.8,
    )
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "axes.unicode_minus": False,
        "text.color": "#1A1A1A",
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.fontsize": 7.4,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#D5D8DC",
        "legend.framealpha": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.5,
        "grid.linestyle": ":",
        "axes.axisbelow": True,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_figure(fig: plt.Figure, fig_dir: Path, name: str, close: bool = True):
    """Export figure as 300-dpi PNG (with cnsplots Unicode fonts) plus vector PDF and SVG."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    cns.savefig(
        fig_dir / f"{name}.png",
        fig=fig,
        dpi=300,
        transparent=False,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    for ext in ("pdf", "svg"):
        fig.savefig(
            fig_dir / f"{name}.{ext}",
            dpi=300,
            facecolor="#FFFFFF",
            bbox_inches="tight",
            pad_inches=0.06,
        )
    if close:
        plt.close(fig)


def latex_escape(value) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def save_table(frame: pd.DataFrame, tab_dir: Path, name: str):
    """Save DataFrame as both UTF-8-SIG CSV and clean LaTeX tabular snippet."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        tab_dir / f"{name}.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6g",
    )
    cols = list(frame.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
        " & ".join(latex_escape(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for val in row:
            if pd.isna(val) or val == "":
                cells.append("--")
            elif isinstance(val, (float, np.floating)):
                cells.append(f"{val:.2f}")
            else:
                cells.append(latex_escape(val))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tab_dir / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# DATA LOADING & EXACT ANALYTICAL FORMULA COUNTERS (RQ1)
# =============================================================================

def load_results_df(csv_path: Path) -> pd.DataFrame:
    """Load unified results CSV and derive standardized evaluation columns."""
    df = pd.read_csv(csv_path)
    df["AMO_Method"] = df["AMO_Method"].fillna("").astype(str)
    df["Config"] = np.where(
        df["AMO_Method"].eq(""),
        df["Solver"],
        df["Solver"] + "/" + df["AMO_Method"],
    )
    numeric_cols = [
        "Table",
        "n",
        "m",
        "Components",
        "Max_Comp_n",
        "Paper_LB",
        "Paper_Best",
        "RCM_BW",
        "Timeout_s",
        "Memory_Limit_GiB",
        "Bandwidth",
        "Eff_Bandwidth",
        "Runtime_s",
        "Iterations",
        "Clauses",
        "Vars",
        "Constraints",
        "LB_Proven",
        "UB_Found",
        "Gap_Absolute",
        "Threads",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Has_BW"] = df["Bandwidth"].notna()
    df["Is_Optimal"] = df["Status"].eq("OPTIMAL")
    df["Beat_RCM_bool"] = df["Beat_RCM"].astype(str).eq("True")
    df["Match_Best"] = df["Eff_Bandwidth"].notna() & (
        df["Eff_Bandwidth"] <= df["Paper_Best"]
    )
    df["EffGap"] = df["Eff_Bandwidth"] - df["Paper_Best"]
    df["RelGap_pct"] = 100.0 * df["EffGap"] / df["Paper_Best"]
    df["RCMRed_pct"] = np.where(
        df["RCM_BW"].gt(0),
        100.0 * (df["RCM_BW"] - df["Eff_Bandwidth"]) / df["RCM_BW"],
        0.0,
    )
    df["Size_Tier"] = pd.Categorical(
        df["Size_Tier"], categories=TIERS_EN, ordered=True
    )
    return df


def exact_amo_group_counts(n: int, method: str) -> Tuple[int, int]:
    """Return exact (aux_vars_per_group, clauses_per_group) for one AMO(n) group."""
    if n <= 1:
        return 0, 0
    if method == "pairwise":
        return 0, n * (n - 1) // 2
    if method == "sequential":
        return n - 1, (3 * n - 4) if n > 2 else 1
    if method == "product":
        if n <= 3:
            return 0, n * (n - 1) // 2
        p = math.isqrt(n)
        q = math.ceil(n / p)
        return p + q, 2 * n + p * (p - 1) // 2 + q * (q - 1) // 2
    # Exact count for binary (PySAT bitwise) and commander (g=3) directly from module
    from src.cardinality import encode_amo

    lits = list(range(1, n + 1))
    clauses, top = encode_amo(lits, n, method=method)
    return top - n, len(clauses)


def compute_cnf_step_size(
    n: int, m: int, k: int, encoding: str, amo: str
) -> Tuple[int, int, int, int]:
    """Return (vars, base_clauses, edge_clauses, total_clauses) for 1 k-BMP step."""
    av, ac = exact_amo_group_counts(n, amo)
    if encoding == "pairwise":
        n_vars = n * n + 2 * n * av
        base_cls = n + 2 * n * ac
        edge_cls = m * (n - k - 1) * (n - k) if k < n - 1 else 0
    else:
        n_vars = (2 * n * n - n) + 2 * n * av
        base_cls = n + 2 * n * ac + 4 * n * (n - 1)
        edge_cls = 4 * m * (n - k - 1) if k < n - 1 else 0
    return n_vars, base_cls, edge_cls, base_cls + edge_cls


# =============================================================================
# TABLE BUILDERS (TABLES 2--6 + SUPPORTING TABLES)
# =============================================================================

def build_table2_cnf_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Table 2 (RQ1): Exact CNF size for representative instances across the 3 executed AMOs."""
    inst_meta = df.drop_duplicates("Instance").set_index("Instance")
    specs = [
        ("pores_1", 8),
        ("will57", 13),
        ("dwt_361", 24),
        ("dwt_419", 25),
        ("dwt_992", 35),
    ]
    rows = []
    for inst, k_test in specs:
        n = int(inst_meta.loc[inst, "n"])
        m = int(inst_meta.loc[inst, "m"])
        for amo in AMO_METHODS:
            pv, pbc, _, pt = compute_cnf_step_size(n, m, k_test, "pairwise", amo)
            ov, obc, _, ot = compute_cnf_step_size(n, m, k_test, "order", amo)
            rows.append({
                "Instance": inst,
                "n": n,
                "m": m,
                "k_test": k_test,
                "AMO": amo,
                "PW_Vars": pv,
                "PW_BaseClauses": pbc,
                "PW_TotalClauses": pt,
                "Order_Vars": ov,
                "Order_BaseClauses": obc,
                "Order_TotalClauses": ot,
                "Ratio_PW_over_Order": round(pt / ot, 2),
            })
    return pd.DataFrame(rows)


def build_table3_amo3_crossover(df: pd.DataFrame) -> pd.DataFrame:
    """Table 3 (RQ1): Empirical 3-AMO comparison across 4 OPT small matrices (order-inc)."""
    small4 = ["pores_1", "bcspwr01", "will57", "steam3"]
    sub = df[
        df["Instance"].isin(small4)
        & df["Solver"].eq("order-inc")
        & df["AMO_Method"].isin(AMO_METHODS)
    ].copy()
    inst_order = {inst: i for i, inst in enumerate(small4)}
    amo_order = {amo: i for i, amo in enumerate(AMO_METHODS)}
    sub["_iord"] = sub["Instance"].map(inst_order)
    sub["_aord"] = sub["AMO_Method"].map(amo_order)
    sub = sub.sort_values(["_iord", "_aord"]).drop(columns=["_iord", "_aord"]).reset_index(drop=True)

    pw_clauses = (
        sub[sub["AMO_Method"].eq("pairwise")]
        .set_index("Instance")["Clauses"]
        .to_dict()
    )
    rows = []
    for r in sub.itertuples(index=False):
        base_cls = float(pw_clauses.get(r.Instance, 0))
        red_pct = round(100.0 * (1.0 - float(r.Clauses) / base_cls), 1) if base_cls > 0 else 0.0
        rows.append({
            "Instance": r.Instance,
            "n": int(r.n),
            "m": int(r.m),
            "AMO_Method": r.AMO_Method,
            "Status": r.Status,
            "Bandwidth": int(r.Bandwidth) if pd.notna(r.Bandwidth) else int(r.RCM_BW),
            "Vars": int(r.Vars),
            "Clauses": int(r.Clauses),
            "Clause_Reduction_Pct": red_pct,
            "Runtime_s": round(float(r.Runtime_s), 3),
            "Iterations": int(r.Iterations),
        })
    return pd.DataFrame(rows)


def _summarize_configs(df: pd.DataFrame, config_list: List[str]) -> pd.DataFrame:
    """Compute unified 72-instance metrics + 4-tier MeanEffGap for a list of configs."""
    rows = []
    for cfg in config_list:
        g = df[df["Config"].eq(cfg)]
        opt_g = g[g["Is_Optimal"]]
        solver = g["Solver"].iloc[0]
        amo = g["AMO_Method"].iloc[0] or "none"
        tier_means = {
            tier: float(g.loc[g["Size_Tier"].eq(tier), "EffGap"].mean())
            for tier in TIERS_EN
        }
        rows.append({
            "Config": cfg,
            "Solver": solver,
            "AMO": amo,
            "OPT": int(g["Status"].eq("OPTIMAL").sum()),
            "TO": int(g["Status"].eq("TIMEOUT").sum()),
            "MEM_OOM": int(g["Status"].isin(["MEM_LIMIT", "ERROR"]).sum()),
            "MEM_LIMIT": int(g["Status"].eq("MEM_LIMIT").sum()),
            "ERROR": int(g["Status"].eq("ERROR").sum()),
            "ValidBW": int(g["Has_BW"].sum()),
            "BeatRCM": int(g["Beat_RCM_bool"].sum()),
            "MatchBest": int(g["Match_Best"].sum()),
            "MeanEffGap": round(float(g["EffGap"].mean()), 2),
            "MedEffGap": round(float(g["EffGap"].median()), 1),
            "MeanRelGap_pct": round(float(g["RelGap_pct"].mean()), 2),
            "RCMRed_pct": round(float(g["RCMRed_pct"].mean()), 2),
            "OptTime_s": round(float(opt_g["Runtime_s"].mean()), 2)
            if len(opt_g)
            else np.nan,
            "AvgIter": round(float(g["Iterations"].fillna(0).mean()), 2),
            "MaxIter": int(g["Iterations"].fillna(0).max()),
            "Gap_Small10": round(tier_means[TIERS_EN[0]], 2),
            "Gap_Med21": round(tier_means[TIERS_EN[1]], 2),
            "Gap_Large11": round(tier_means[TIERS_EN[2]], 2),
            "Gap_VeryLarge30": round(tier_means[TIERS_EN[3]], 2),
        })
    return pd.DataFrame(rows)


def build_table4_sat_configs(df: pd.DataFrame) -> pd.DataFrame:
    """Table 4 (RQ2): All 12 SAT configurations across the full 72-instance suite."""
    return _summarize_configs(df, SAT_CONFIGS_ORDER)


def build_table5_cross_paradigm(df: pd.DataFrame) -> pd.DataFrame:
    """Table 5 (RQ4): 4 CP/ILP baselines + 4 representative SAT configs on 72 matrices."""
    return _summarize_configs(df, CROSS_PARADIGM_CONFIGS)


def build_table_all_16_configs(df: pd.DataFrame) -> pd.DataFrame:
    """Unified 16-config summary table (12 SAT + 4 CP/ILP) with MEM/OOM & locked metrics."""
    full = _summarize_configs(df, SAT_CONFIGS_ORDER + list(BASELINES))
    cols = [
        "Config",
        "Solver",
        "AMO",
        "OPT",
        "TO",
        "MEM_OOM",
        "BeatRCM",
        "MeanEffGap",
        "OptTime_s",
        "Gap_Small10",
        "Gap_Med21",
        "Gap_Large11",
        "Gap_VeryLarge30",
    ]
    return full[cols].rename(columns={"MeanEffGap": "MeanGap"}).reset_index(drop=True)


def build_detailed_tables_6_and_7(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Full Torres-Jimenez Table 6 (31, n<200) and Table 7 (41, n>=200) splits."""
    cfg_cols = [
        ("order-iter/sequential", "Ord_Iter_Seq"),
        ("cp-sat", "CP_SAT"),
        ("cplex-cp", "CPLEX_CP"),
        ("gurobi", "Gurobi"),
        ("cplex-mip", "CPLEX_MIP"),
    ]
    tables = []
    for tbl_id in (6, 7):
        insts = (
            df[df["Table"].eq(tbl_id)]
            .drop_duplicates("Instance")
            .sort_values(["n", "Instance"])["Instance"]
            .tolist()
        )
        rows = []
        for inst in insts:
            g = df[df["Instance"].eq(inst)].set_index("Config")
            r0 = g.iloc[0]
            label = f"{inst} [C]" if int(r0["Components"]) > 1 else inst
            row = {
                "Instance": label,
                "n": int(r0["n"]),
                "m": int(r0["m"]),
                "Paper_LB": int(r0["Paper_LB"]),
                "Paper_Best": int(r0["Paper_Best"]),
                "RCM": int(r0["RCM_BW"]),
            }
            for cfg, col_name in cfg_cols:
                st = str(g.loc[cfg, "Status"])
                bw = int(g.loc[cfg, "Eff_Bandwidth"])
                if st == "OPTIMAL":
                    row[col_name] = f"{bw}*"
                elif st == "MEM_LIMIT":
                    row[col_name] = "MEM"
                elif st == "ERROR":
                    row[col_name] = "OOM"
                else:
                    row[col_name] = f"{bw}"
            rows.append(row)
        tables.append(pd.DataFrame(rows))
    return tables[0], tables[1]


def build_table6_representative_instances(df: pd.DataFrame) -> pd.DataFrame:
    """Table 6 (RQ4): Detailed per-instance comparison across all 4 size tiers."""
    rep_instances = [
        # Small (n < 100)
        "pores_1",
        "ibm32",
        "will57",
        # Medium (100 <= n < 200)
        "nos4",
        "gent113",
        "arc130",
        "bcsstk04",
        "fs_183_1",
        # Large (200 <= n < 400)
        "dwt_234",
        "bcspwr04",
        "ash292",
        "dwt_310",
        "gre_343",
        "dwt_361",
        # Very Large (400 <= n <= 992)
        "dwt_419",
        "bcsstk06",
        "bcsstm07",
        "bcsstk20",
        "fs_541_1",
        "662_bus",
        "fs_680_1",
        "bp_0",
        "dwt_992",
    ]
    rows = []
    for inst in rep_instances:
        g = df[df["Instance"].eq(inst)].set_index("Config")
        r0 = g.iloc[0]
        rcm = int(r0["RCM_BW"])
        ord_cfgs = [c for c in g.index if c.startswith("order-")]
        pw_cfgs = [c for c in g.index if c.startswith("pairwise-")]

        def fmt_sat_family(cfgs):
            sub = g.loc[cfgs]
            if (sub["Status"] == "OPTIMAL").any():
                return f"{int(sub['Eff_Bandwidth'].min())}*"
            if sub["Beat_RCM_bool"].any():
                return f"{int(sub['Eff_Bandwidth'].min())}"
            if (sub["Status"] == "ERROR").any():
                return f"OOM ({rcm})"
            if (sub["Status"] == "MEM_LIMIT").all():
                return f"MEM ({rcm})"
            n_mem = int((sub["Status"] == "MEM_LIMIT").sum())
            if n_mem > 0:
                return f"-- ({rcm}, M{n_mem}/6)"
            return f"-- ({rcm})"

        def fmt_baseline(cfg):
            st = g.loc[cfg, "Status"]
            bw = int(g.loc[cfg, "Eff_Bandwidth"])
            return f"{bw}*" if st == "OPTIMAL" else f"{bw}"

        label = f"{inst} [C]" if int(r0["Components"]) > 1 else inst
        rows.append({
            "Instance": label,
            "Tier": str(r0["Size_Tier"]),
            "n": int(r0["n"]),
            "m": int(r0["m"]),
            "Paper_LB": int(r0["Paper_LB"]),
            "Paper_Best": int(r0["Paper_Best"]),
            "RCM": rcm,
            "Best_Order": fmt_sat_family(ord_cfgs),
            "Best_PW": fmt_sat_family(pw_cfgs),
            "CP_SAT": fmt_baseline("cp-sat"),
            "CPLEX_CP": fmt_baseline("cplex-cp"),
            "Gurobi": fmt_baseline("gurobi"),
            "CPLEX_MIP": fmt_baseline("cplex-mip"),
        })
    return pd.DataFrame(rows)


def build_table_very_large_30(df: pd.DataFrame) -> pd.DataFrame:
    """Dedicated summary across the 30 Very Large matrices (419 <= n <= 992)."""
    sub = df[df["n"].ge(400)]
    all_cfgs = SAT_CONFIGS_ORDER + list(BASELINES)
    rows = []
    for cfg in all_cfgs:
        g = sub[sub["Config"].eq(cfg)]
        rows.append({
            "Config": cfg,
            "OPT": int(g["Status"].eq("OPTIMAL").sum()),
            "TO": int(g["Status"].eq("TIMEOUT").sum()),
            "MEM_LIMIT": int(g["Status"].eq("MEM_LIMIT").sum()),
            "Ran_In_5GiB": int(g["Status"].ne("MEM_LIMIT").sum()),
            "BeatRCM": int(g["Beat_RCM_bool"].sum()),
            "MatchBest": int(g["Match_Best"].sum()),
            "MeanEffGap": round(float(g["EffGap"].mean()), 2),
            "MedEffGap": round(float(g["EffGap"].median()), 1),
            "RCMRed_pct": round(float(g["RCMRed_pct"].mean()), 2),
        })
    return pd.DataFrame(rows)


def build_head_to_head_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise vs Order head-to-head comparison across all 72 matrices x 3 AMOs."""
    rows = []
    for mode in ("iter", "inc"):
        for amo in AMO_METHODS:
            o = df[df["Config"].eq(f"order-{mode}/{amo}")].set_index("Instance")[
                "Eff_Bandwidth"
            ]
            p = df[df["Config"].eq(f"pairwise-{mode}/{amo}")].set_index("Instance")[
                "Eff_Bandwidth"
            ]
            rows.append({
                "Mode": "Iterative" if mode == "iter" else "Incremental",
                "AMO": amo,
                "Pairs": len(o),
                "Order_Wins": int((o < p).sum()),
                "Ties": int((o == p).sum()),
                "Pairwise_Wins": int((o > p).sum()),
            })
        tot = [r for r in rows if r["Mode"] == ("Iterative" if mode == "iter" else "Incremental")]
        rows.append({
            "Mode": "Iterative" if mode == "iter" else "Incremental",
            "AMO": "TOTAL",
            "Pairs": sum(r["Pairs"] for r in tot),
            "Order_Wins": sum(r["Order_Wins"] for r in tot),
            "Ties": sum(r["Ties"] for r in tot),
            "Pairwise_Wins": sum(r["Pairwise_Wins"] for r in tot),
        })
    return pd.DataFrame(rows)


def build_full_72_appendix(df: pd.DataFrame) -> pd.DataFrame:
    """Full 72-instance appendix table (effective bandwidth across key solvers)."""
    inst_meta = (
        df.drop_duplicates("Instance")
        .sort_values(["n", "Instance"])
        .set_index("Instance")
    )
    rows = []
    for inst, meta in inst_meta.iterrows():
        g = df[df["Instance"].eq(inst)].set_index("Config")
        row = {
            "Instance": inst,
            "Table": int(meta["Table"]),
            "n": int(meta["n"]),
            "m": int(meta["m"]),
            "C": int(meta["Components"]),
            "Paper_LB": int(meta["Paper_LB"]),
            "Paper_Best": int(meta["Paper_Best"]),
            "RCM": int(meta["RCM_BW"]),
        }
        for cfg in CROSS_PARADIGM_CONFIGS:
            st = g.loc[cfg, "Status"]
            bw = int(g.loc[cfg, "Eff_Bandwidth"])
            tag = ""
            if st == "OPTIMAL":
                tag = "*"
            elif st == "MEM_LIMIT":
                tag = " (M)"
            elif st == "ERROR":
                tag = " (OOM)"
            row[DISPLAY_NAMES[cfg]] = f"{bw}{tag}"
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# FIGURE 1: BMP LINEAR LAYOUT PRINCIPLE & WILL57 SPARSITY MATRICES
# =============================================================================

_WILL57_OPT_CACHE: Optional[Dict[int, int]] = None


def _get_will57_optimal_labeling(graph) -> Dict[int, int]:
    """Compute and independently verify an exact B* = 6 labeling for will57."""
    global _WILL57_OPT_CACHE
    if _WILL57_OPT_CACHE is not None:
        return _WILL57_OPT_CACHE

    # Fast path 1: CPLEX CP Optimizer solves will57 to B*=6 in ~1.1s
    try:
        from docplex.cp.model import CpoModel

        mdl = CpoModel()
        pos = [mdl.integer_var(1, graph.n, f"f_{u}") for u in range(1, graph.n + 1)]
        mdl.add(mdl.all_diff(pos))
        for u, v in graph.edges:
            mdl.add(mdl.abs(pos[u - 1] - pos[v - 1]) <= 6)
        sol = mdl.solve(TimeLimit=15, Workers=1, LogVerbosity="Quiet")
        if sol:
            labeling = {u: int(sol[pos[u - 1]]) for u in range(1, graph.n + 1)}
            bw = max(abs(labeling[u] - labeling[v]) for u, v in graph.edges)
            if bw == 6 and len(set(labeling.values())) == graph.n:
                _WILL57_OPT_CACHE = labeling
                return labeling
    except Exception:
        pass

    # Fast path 2: Pure PySAT Order + Product decision check at k = 6
    try:
        from pysat.solvers import Cadical153
        from src.solvers import OrderIterativeSolver

        solver = OrderIterativeSolver(graph, amo_method="product", timeout=60.0)
        clauses = solver._build_base_clauses() + solver._get_bandwidth_clauses(6)
        with Cadical153(bootstrap_with=clauses) as sat:
            if sat.solve():
                pos_set = {lit for lit in sat.get_model() if lit > 0}
                labeling = {}
                for u in range(1, graph.n + 1):
                    for i in range(1, graph.n + 1):
                        if solver._X(u, i) in pos_set:
                            labeling[u] = i
                            break
                bw = max(abs(labeling[u] - labeling[v]) for u, v in graph.edges)
                if bw == 6 and len(set(labeling.values())) == graph.n:
                    _WILL57_OPT_CACHE = labeling
                    return labeling
    except Exception:
        pass

    # Fallback: RCM labeling if neither solver is installed
    return graph.get_rcm_labeling()


def plot_fig1_bmp_principle(fig_dir: Path, show: bool = False) -> plt.Figure:
    """Figure 1: Fixed 6-vertex/8-edge BMP labeling principle & real will57 sparsity bands."""
    from src.graph import GraphData

    fig = cns.figure(width=12.4, height=3.65, unit="in")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.88, 1, 1, 1], wspace=0.22)

    # Panel (a): Fixed 2D 6-vertex, 8-edge graph with arbitrary (B=5) vs optimal (B*=2) labeling
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axis("off")
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(-0.35, 5.35)
    ax0.text(
        5.0,
        5.05,
        "(a) Fixed Graph $G$, Varying Labeling $f(v)$",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=PAL["dark"],
    )

    edges_toy = [(1, 3), (3, 2), (1, 4), (3, 6), (2, 5), (4, 6), (6, 5), (3, 4)]

    def draw_fixed_graph(
        xc: float,
        labels: Dict[int, int],
        sub_title: str,
        sub_color: str,
        bottom_txt: str,
        highlight_vertices: Tuple[int, ...] = (),
        highlight_edge: Optional[Tuple[int, int]] = None,
        all_optimal: bool = False,
    ):
        coords = {
            1: (xc - 1.45, 3.35),
            3: (xc, 3.58),
            2: (xc + 1.45, 3.35),
            4: (xc - 1.45, 1.48),
            6: (xc, 1.32),
            5: (xc + 1.45, 1.48),
        }
        outer_offsets = {
            1: (0.0, 0.57),
            3: (0.0, 0.58),
            2: (0.0, 0.57),
            4: (0.0, -0.58),
            6: (0.0, -0.60),
            5: (0.0, -0.58),
        }
        ax0.text(xc, 4.58, sub_title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=sub_color)

        for u, v in edges_toy:
            x1, y1 = coords[u]
            x2, y2 = coords[v]
            is_hi = highlight_edge is not None and {u, v} == set(highlight_edge)
            ax0.plot(
                [x1, x2],
                [y1, y2],
                color=PAL["crimson"] if is_hi else "#7F8C9B",
                lw=2.6 if is_hi else 1.15,
                zorder=3 if is_hi else 1,
            )

        for v in range(1, 7):
            vx, vy = coords[v]
            ox, oy = outer_offsets[v]
            if all_optimal:
                fc, ec, lw_v, tc = "#E8F8F5", PAL["teal_dark"], 1.8, "#0B5345"
            elif v in highlight_vertices:
                fc, ec, lw_v, tc = PAL["blush"], PAL["crimson"], 1.9, "#7B241C"
            else:
                fc, ec, lw_v, tc = "#FFFFFF", PAL["slate_mid"], 1.5, "#2C3E50"

            ax0.scatter([vx], [vy], s=420, facecolor=fc, edgecolors=ec, linewidths=lw_v, zorder=4)
            ax0.text(vx, vy, str(labels[v]), ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc, zorder=5)
            ax0.text(vx + ox, vy + oy, f"$v_{v}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#34495E")

        if highlight_edge is not None:
            ax0.text(
                xc - 0.73,
                2.93,
                "$|1 - 6| = 5$",
                ha="center",
                va="center",
                fontsize=6.8,
                fontweight="bold",
                color="#B03A2E",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=PAL["crimson"], lw=0.8),
                zorder=6,
            )

        ax0.text(
            xc,
            0.30,
            bottom_txt,
            ha="center",
            va="center",
            fontsize=6.8,
            color="#34495E",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.8),
        )

    draw_fixed_graph(
        xc=2.15,
        labels={1: 1, 3: 6, 2: 3, 4: 4, 6: 2, 5: 5},
        sub_title="Arbitrary Labeling ($B = 5$)",
        sub_color=PAL["crimson"],
        bottom_txt="Longest edge $(v_1, v_3) = 5$",
        highlight_vertices=(1, 3),
        highlight_edge=(1, 3),
    )

    ax0.annotate(
        "",
        xy=(5.55, 2.45),
        xytext=(4.45, 2.45),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color="#1F4E79", lw=2.2),
    )

    draw_fixed_graph(
        xc=7.85,
        labels={1: 1, 3: 3, 2: 5, 4: 2, 6: 4, 5: 6},
        sub_title="Optimal Labeling ($B^* = 2$)",
        sub_color=PAL["teal_dark"],
        bottom_txt="All edges: $|f^*(u) - f^*(v)| \\leq 2$",
        all_optimal=True,
    )

    ax0.text(
        5.0,
        -0.14,
        "Inside circles: labels $f(v) \\in \\{1..6\\}$  |  Outside: fixed vertices $v_1..v_6$",
        ha="center",
        va="center",
        fontsize=6.7,
        color=PAL["slate_mid"],
    )

    # Panels (b)-(d): Real will57 sparsity pattern matching shading + red dashed envelope
    mtx_path = ROOT / "data" / "will57.mtx"
    g = GraphData.from_mtx(str(mtx_path), name="will57")
    lbl_orig = {u: u for u in range(1, g.n + 1)}
    lbl_rcm = g.get_rcm_labeling()
    lbl_opt = _get_will57_optimal_labeling(g)

    panels = [
        (gs[0, 1], lbl_orig, "(b) will57: Original Ordering", PAL["slate_mid"], "#F2F4F7", False),
        (gs[0, 2], lbl_rcm, "(c) will57: RCM Heuristic", PAL["blue"], "#EBF5FB", False),
        (gs[0, 3], lbl_opt, "(d) will57: SAT Optimal ($B^*$)", PAL["green"], "#E8F8F5", True),
    ]

    for idx_p, (spec, labeling, title, color, band_fill, is_opt) in enumerate(panels):
        ax = fig.add_subplot(spec)
        bw = max(abs(labeling[u] - labeling[v]) for u, v in g.edges)
        xs, ys = [], []
        for u in range(1, g.n + 1):
            p = labeling[u]
            xs.append(p)
            ys.append(p)
        for u, v in g.edges:
            pu, pv = labeling[u], labeling[v]
            xs.extend([pu, pv])
            ys.extend([pv, pu])
        grid = np.arange(1, g.n + 1)
        upper = np.clip(grid - bw, 1, g.n)
        lower = np.clip(grid + bw, 1, g.n)
        ax.fill_between(grid, upper, lower, color=band_fill, alpha=0.55, zorder=0)
        ax.plot(grid, upper, color=PAL["crimson"], ls="--", lw=1.25, alpha=0.85, zorder=2)
        ax.plot(grid, lower, color=PAL["crimson"], ls="--", lw=1.25, alpha=0.85, zorder=2)
        spy_df = pd.DataFrame({"col": xs, "row": ys})
        cns.scatterplot(data=spy_df, x="col", y="row", s=9, marker="s", color=color, alpha=0.92, ax=ax)
        ax.set_xlim(0.5, g.n + 0.5)
        ax.set_ylim(g.n + 0.5, 0.5)
        ax.set_aspect("equal")
        ax.set_xticks([1, 20, 40, 57])
        ax.set_yticks([1, 20, 40, 57])
        ax.set_title(title, pad=6)
        b_lbl = "$B^*$" if is_opt else "$B$"
        ax.set_xlabel(
            f"{b_lbl} = {bw}  ($B^2$ = {bw*bw:,})",
            fontweight="bold",
            color=PAL["teal_dark"] if is_opt else PAL["dark"],
        )
        if idx_p == 0:
            ax.set_ylabel("Relabeled vertex index")
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#CCCCCC")
            ax.spines[sp].set_linewidth(0.8)
        ax.grid(False)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.86, bottom=0.16)
    save_figure(fig, fig_dir, "fig1_bmp_principle", close=not show)
    return fig


# =============================================================================
# PUBLICATION FIGURES (ENGLISH, ALIGNED WITH RQ1--RQ3)
# =============================================================================

def plot_fig_rq1_cnf_speed(
    df: pd.DataFrame, tab3: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """RQ1: 1-step CNF clause scaling (72 matrices) & 3-AMO crossover on order-inc and order-iter (4 OPT)."""
    del tab3
    inst_df = df.drop_duplicates("Instance").sort_values("n").reset_index(drop=True)
    inst_n_map = inst_df.set_index("Instance")["n"].to_dict()
    n_pts = len(inst_df)
    mark_a = np.linspace(0, n_pts - 1, 9, dtype=int).tolist()
    mark_b = np.linspace(3, n_pts - 2, 8, dtype=int).tolist()
    mark_seq = [0, 10, 22, 34, 46, 58, 68]
    mark_prod = [5, 16, 28, 40, 52, 63, n_pts - 1]
    cls_specs = [
        ("Pairwise + Pairwise", "pairwise", "pairwise", PAL["slate"], "-", 1.85, "o", 3.4, mark_a, 2, None),
        ("Pairwise + Seq / 2-Product", "pairwise", "product", PAL["gray"], "-.", 1.65, "^", 3.6, mark_b, 2, None),
        ("Order + Pairwise", "order", "pairwise", PAL["blue"], "-", 1.85, "D", 3.2, mark_a, 3, None),
        ("Order + Sequential Counter", "order", "sequential", PAL["orange"], "-", 3.0, "s", 4.1, mark_seq, 4, None),
        ("Order + 2-Product", "order", "product", PAL["green"], "--", 2.0, "o", 3.8, mark_prod, 5, (5.0, 3.5)),
    ]
    xs_n = inst_df["n"].to_numpy(dtype=int)

    fig = cns.figure(width=11.6, height=5.5, unit="in")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.06], wspace=0.25)

    # (a) 1-step CNF clauses across all 72 matrices
    ax = fig.add_subplot(gs[0, 0])
    for label, enc, amo, col, ls, lw_v, mk, ms, m_idx, zo, dashes in cls_specs:
        ys_cls = [
            compute_cnf_step_size(int(r.n), int(r.m), int(r.Paper_Best), enc, amo)[3]
            for r in inst_df.itertuples(index=False)
        ]
        plot_kw = dict(
            color=col,
            linestyle=ls,
            linewidth=lw_v,
            marker=mk,
            markersize=ms,
            markevery=m_idx,
            markerfacecolor=col,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=zo,
            label=label,
        )
        if dashes is not None:
            plot_kw["dashes"] = dashes
        ax.plot(xs_n, ys_cls, **plot_kw)

    ax.axvspan(400, 1040, color="#F2F4F7", alpha=0.65, zorder=0)
    ax.axvline(400, color="#7F8C8D", ls="--", lw=0.9)
    ax.axhline(1e8, color=PAL["crimson"], ls=":", lw=1.05)
    ax.text(
        1010,
        1.30e8,
        "Memory pressure threshold (~$10^8$)",
        ha="right",
        fontsize=7.0,
        fontweight="bold",
        color=PAL["crimson"],
    )
    ax.set_yscale("log")
    ax.set_xlim(15, 1030)
    ax.set_ylim(1.2e4, 7.5e10)
    ax.set_xlabel("Number of vertices $n$")
    ax.set_ylabel("1-step CNF clauses (log)")
    ax.set_title("(a) CNF Clause Scaling Across 3 AMOs ($n \\in [30, 992]$)", loc="left")
    ax.annotate(
        "8.18B",
        xy=(992, 8.18e9),
        xytext=(785, 1.4e10),
        fontsize=7.6,
        fontweight="bold",
        color=PAL["slate"],
        arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.9),
    )
    ax.annotate(
        "39.9M (205.1×)\n(Seq ≈ 2-Prod)",
        xy=(992, 3.99e7),
        xytext=(645, 2.0e6),
        fontsize=7.3,
        fontweight="bold",
        color=PAL["green"],
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.9),
    )
    ax.annotate(
        "3.03M (63.9×)",
        xy=(361, 3.03e6),
        xytext=(165, 1.75e5),
        fontsize=7.4,
        fontweight="bold",
        color=PAL["green"],
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.9),
    )
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, handlelength=2.8, title=None)

    # (b) & (c) 3-AMO runtime paradox & crossover across order-inc and order-iter on 4 OPT small matrices
    amo_disp = {"pairwise": "Pairwise", "sequential": "Sequential", "product": "2-Product"}
    amo_pal = {"Pairwise": PAL["blue"], "Sequential": PAL["orange"], "2-Product": PAL["green"]}
    amo_seq = ["Pairwise", "Sequential", "2-Product"]
    small_order = ["pores_1", "bcspwr01", "will57", "steam3"]
    x_labels = [f"{inst}\n(n={int(inst_n_map[inst])})" for inst in small_order]

    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.45)
    right_specs = [
        (0, "order-inc", "(b) 3-AMO Runtime on order-inc (4 OPT Instances)", True),
        (1, "order-iter", "(c) 3-AMO Runtime on order-iter (4 OPT Instances)", False),
    ]
    for row_idx, solver_name, title_txt, show_leg in right_specs:
        ax_r = fig.add_subplot(gs_right[row_idx, 0])
        sub_s = df[df["Solver"].eq(solver_name) & df["Instance"].isin(small_order)]
        d_rows = []
        min_rt = {}
        for inst, xl in zip(small_order, x_labels):
            rts = []
            for amo_k in AMO_METHODS:
                row_m = sub_s.loc[sub_s["Instance"].eq(inst) & sub_s["AMO_Method"].eq(amo_k)].iloc[0]
                rt_val = min(float(row_m["Runtime_s"]), 600.0)
                st_val = str(row_m["Status"])
                rts.append(rt_val)
                d_rows.append({
                    "Instance": xl,
                    "AMO": amo_disp[amo_k],
                    "Runtime (s)": rt_val,
                    "Status": st_val,
                })
            min_rt[xl] = min(rts)
        d_df = pd.DataFrame(d_rows)
        cns.barplot(
            data=d_df,
            x="Instance",
            y="Runtime (s)",
            hue="AMO",
            order=x_labels,
            hue_order=amo_seq,
            palette=amo_pal,
            ax=ax_r,
        )
        if ax_r.get_legend() is not None:
            ax_r.get_legend().remove()

        for idx_c, container in enumerate(ax_r.containers):
            amo_lbl = amo_seq[idx_c]
            for idx_i, bar in enumerate(container):
                bar.set_edgecolor("#444444")
                bar.set_linewidth(0.35)
                h_val = bar.get_height()
                xl_i = x_labels[idx_i]
                st_i = d_df.loc[d_df["Instance"].eq(xl_i) & d_df["AMO"].eq(amo_lbl), "Status"].iloc[0]
                is_fastest = np.isclose(h_val, min_rt[xl_i], rtol=0.0, atol=1e-6) and st_i == "OPTIMAL"
                if st_i != "OPTIMAL":
                    txt = "600s\n(TO)"
                    y_pos, va_pos, col_txt, fw, fs_txt, box_kw = h_val * 1.12, "bottom", PAL["crimson"], "bold", 6.8, None
                elif h_val >= 450.0:
                    txt = f"{h_val:.1f}s"
                    y_pos, va_pos, col_txt, fw, fs_txt = h_val * 0.82, "top", "#FFFFFF", "bold", 5.8
                    box_kw = dict(boxstyle="round,pad=0.08", facecolor=bar.get_facecolor(), edgecolor="none")
                else:
                    txt = f"{h_val:.1f}s"
                    y_pos, va_pos, col_txt, fw, fs_txt, box_kw = (
                        h_val * 1.12,
                        "bottom",
                        "#222222",
                        "bold" if is_fastest else "normal",
                        6.8,
                        None,
                    )
                ax_r.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    txt,
                    ha="center",
                    va=va_pos,
                    fontsize=fs_txt,
                    fontweight=fw,
                    color=col_txt,
                    bbox=box_kw,
                )
        ax_r.axhline(600, color=PAL["crimson"], ls="--", lw=0.95)
        ax_r.text(3.42, 670, "Tmax = 600s", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["crimson"])
        ax_r.set_yscale("log")
        ax_r.set_ylim(4.0, 2600)
        ax_r.set_xlabel("")
        ax_r.set_ylabel("Runtime (s, log)")
        ax_r.set_title(title_txt, loc="left")
        if show_leg:
            ax_r.legend(
                handles=[Patch(facecolor=amo_pal[lbl], edgecolor="#444444", linewidth=0.35, label=lbl) for lbl in amo_seq],
                loc="upper left",
                fontsize=6.9,
                ncol=3,
                frameon=True,
                title=None,
            )

    save_figure(fig, fig_dir, "fig_rq1_cnf_speed", close=not show)
    return fig


def plot_fig_rq2_memory_5gib(
    df: pd.DataFrame, tab_vl: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """RQ2 (3-panel): Log clause accumulation, 5 GiB within-limit execution bars, and 32-matrix size boundary map."""
    fig = cns.figure(width=11.6, height=7.6, unit="in")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.0, 1.06], hspace=0.47, wspace=0.38)

    # (a) Direct apples-to-apples Incremental vs Iterative clauses (fixed Order + 2-Product)
    ax_a = fig.add_subplot(gs[0, 0])
    rep_insts = ["will57", "bcsstk04", "ash292", "dwt_361", "bcsstk06", "bcsstm07"]
    bar_rows = []
    pair_meta = []
    sub_prod = df[df["Config"].isin(["order-inc/product", "order-iter/product"])].set_index(["Instance", "Config"])
    for inst in rep_insts:
        r_inc = sub_prod.loc[(inst, "order-inc/product")]
        r_itr = sub_prod.loc[(inst, "order-iter/product")]
        cl_inc = float(r_inc["Clauses"])
        cl_itr = float(r_itr["Clauses"])
        it_inc = int(r_inc["Iterations"])
        it_itr = int(r_itr["Iterations"])
        st_inc = str(r_inc["Status"])
        n_val = int(r_inc["n"])
        xl = f"{inst}\n(n={n_val})\n{it_inc}{'*' if st_inc == 'MEM_LIMIT' else ''} vs {it_itr}r"
        bar_rows.append({"Instance": xl, "Mode": "Order-Inc (2-Product)", "Clauses": cl_inc})
        bar_rows.append({"Instance": xl, "Mode": "Order-Iter (2-Product)", "Clauses": cl_itr})
        pair_meta.append((xl, cl_inc, cl_itr, st_inc))

    bar_df = pd.DataFrame(bar_rows)
    mode_pal_a = {"Order-Inc (2-Product)": PAL["orange"], "Order-Iter (2-Product)": PAL["green"]}
    cns.barplot(
        data=bar_df,
        x="Instance",
        y="Clauses",
        hue="Mode",
        order=[p[0] for p in pair_meta],
        hue_order=["Order-Inc (2-Product)", "Order-Iter (2-Product)"],
        palette=mode_pal_a,
        ax=ax_a,
    )
    if ax_a.get_legend() is not None:
        ax_a.get_legend().remove()

    def _fmt_cl(val: float) -> str:
        if val >= 1e6:
            return f"{val / 1e6:.2f}M" if val < 1e7 else f"{val / 1e6:.1f}M"
        return f"{val / 1e3:.0f}k"

    for container in ax_a.containers:
        for bar in container:
            bar.set_edgecolor("#444444")
            bar.set_linewidth(0.35)
            h_v = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_v * 1.10,
                _fmt_cl(h_v),
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#222222",
            )
    for x_i, (_, cl_inc, cl_itr, st_inc) in enumerate(pair_meta):
        ratio = cl_inc / cl_itr
        badge = f"{ratio:.1f}×\nMEM*" if st_inc == "MEM_LIMIT" else f"{ratio:.1f}×"
        y_top = max(cl_inc, cl_itr) * 1.85
        ax_a.text(
            x_i,
            y_top,
            badge,
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=PAL["crimson"] if (st_inc == "MEM_LIMIT" or ratio >= 5.0) else "#333333",
        )
    ax_a.set_yscale("log")
    ax_a.set_ylim(2.5e4, 2.2e8)
    ax_a.set_xlabel("Instance (size $n$ and Inc vs Iter rounds)")
    ax_a.set_ylabel("Logged CNF clauses (log)")
    ax_a.tick_params(axis="x", labelsize=6.2)
    ax_a.set_title("(a) Clause Accumulation (Order+2-Product): Inc vs Iter", loc="left")
    ax_a.legend(
        handles=[
            Patch(facecolor=PAL["orange"], edgecolor="#444444", linewidth=0.35, label="Incremental (accumulated across rounds)"),
            Patch(facecolor=PAL["green"], edgecolor="#444444", linewidth=0.35, label="Iterative (rebuilt cleanly per round)"),
        ],
        loc="upper left",
        fontsize=6.5,
        ncol=1,
        frameon=True,
        title=None,
    )

    # (b) Horizontal stacked bars: within 5 GiB vs. MEM_LIMIT on 30 Very Large matrices
    ax_b = fig.add_subplot(gs[0, 1])
    vl_sat = tab_vl.set_index("Config").loc[SAT_CONFIGS_ORDER].reset_index()
    vl_sat["Label"] = vl_sat["Config"].map(DISPLAY_NAMES)
    y_pos = np.arange(len(vl_sat))
    run_vals = vl_sat["Ran_In_5GiB"].to_numpy(int)
    mem_vals = vl_sat["MEM_LIMIT"].to_numpy(int)

    ax_b.barh(
        y_pos,
        run_vals,
        height=0.68,
        color=PAL["green"],
        edgecolor="#444444",
        linewidth=0.35,
        label="Within 5 GiB",
    )
    ax_b.barh(
        y_pos,
        mem_vals,
        left=run_vals,
        height=0.68,
        color=PAL["crimson"],
        alpha=0.82,
        edgecolor="#444444",
        linewidth=0.35,
        label="MEM_LIMIT (5 GiB)",
    )
    ax_b.axhline(5.5, color="#333333", ls="--", lw=0.9)
    for idx_r, (rv, mv) in enumerate(zip(run_vals, mem_vals)):
        if rv >= 4:
            ax_b.text(rv / 2.0, idx_r, f"{rv}", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF")
        if mv >= 6:
            ax_b.text(rv + mv / 2.0, idx_r, f"{mv}", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF")
        ax_b.text(
            30.9,
            idx_r,
            f"{rv:>2d} / {mv:>2d}",
            ha="left",
            va="center",
            fontsize=6.8,
            fontweight="bold" if rv >= 12 else "normal",
            color=PAL["teal_dark"] if rv >= 12 else "#444444",
        )
    ax_b.text(30.9, -0.78, "OK / MEM", ha="left", va="bottom", fontsize=6.6, fontweight="bold", color="#333333")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(vl_sat["Label"], fontsize=7.0)
    ax_b.set_xlim(0, 38.8)
    ax_b.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax_b.set_ylim(len(vl_sat) - 0.35, -2.1)
    ax_b.set_xlabel("Number of instances (out of 30 Very Large)")
    ax_b.set_title("(b) Within 5 GiB vs. MEM_LIMIT (419 ≤ $n$ ≤ 992)", loc="left")
    ax_b.legend(
        handles=[
            Patch(facecolor=PAL["green"], edgecolor="#444444", linewidth=0.35, label="Within 5 GiB"),
            Patch(facecolor=PAL["crimson"], edgecolor="#444444", linewidth=0.35, alpha=0.82, label="MEM_LIMIT (5 GiB)"),
        ],
        loc="upper left",
        fontsize=6.8,
        ncol=2,
        frameon=True,
        title=None,
    )

    # (c) Bottom full-width: Empirical memory & boundary map across all 32 heavy matrices (343 <= n <= 992)
    ax_c = fig.add_subplot(gs[1, :])
    heavy_df = df[(df["AMO_Method"].ne("")) & (df["n"] >= 343)].copy()
    inst_meta = (
        heavy_df.drop_duplicates("Instance")[["Instance", "n"]]
        .sort_values(["n", "Instance"])
        .reset_index(drop=True)
    )
    inst_list = inst_meta["Instance"].tolist()
    n_list = inst_meta["n"].astype(int).tolist()
    x_ticks_lbl = [f"{inst} ({n_val})" for inst, n_val in zip(inst_list, n_list)]

    grid = np.zeros((len(SAT_CONFIGS_ORDER), len(inst_list)), dtype=int)
    oom_cells = []
    mem_beat_cells = []
    lookup = heavy_df.set_index(["Config", "Instance"])
    for r_idx, cfg in enumerate(SAT_CONFIGS_ORDER):
        for c_idx, inst in enumerate(inst_list):
            row_c = lookup.loc[(cfg, inst)]
            st_c = str(row_c["Status"])
            beat_c = bool(row_c["Beat_RCM_bool"])
            if st_c == "ERROR":
                grid[r_idx, c_idx] = 3
                oom_cells.append((c_idx, r_idx))
            elif st_c == "MEM_LIMIT":
                grid[r_idx, c_idx] = 2
                if beat_c:
                    mem_beat_cells.append((c_idx, r_idx))
            elif beat_c:
                grid[r_idx, c_idx] = 0
            else:
                grid[r_idx, c_idx] = 1

    cmap_c = ListedColormap([PAL["green"], "#6BAED6", "#F2C6C2", PAL["crimson"]])
    norm_c = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
    ax_c.imshow(grid, aspect="auto", cmap=cmap_c, norm=norm_c, interpolation="nearest")
    ax_c.grid(False)
    ax_c.set_xticks(np.arange(len(inst_list)))
    ax_c.set_xticklabels(x_ticks_lbl, rotation=52, ha="right", fontsize=6.4)
    ax_c.set_yticks(np.arange(len(SAT_CONFIGS_ORDER)))
    ax_c.set_yticklabels([DISPLAY_NAMES[c] for c in SAT_CONFIGS_ORDER], fontsize=6.9)
    ax_c.set_xticks(np.arange(-0.5, len(inst_list), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(SAT_CONFIGS_ORDER), 1), minor=True)
    ax_c.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.95)
    ax_c.tick_params(which="minor", bottom=False, left=False)

    for cx, cy in oom_cells:
        ax_c.text(cx, cy, "×", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF")
    for cx, cy in mem_beat_cells:
        ax_c.text(cx, cy, "★", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["teal_dark"])

    # Dividers: Order vs Pairwise (y=5.5), n=400 (x=1.5), n~=700 (x=14.5)
    ax_c.axhline(5.5, color="#222222", ls="--", lw=1.1)
    ax_c.axvline(1.5, color="#222222", ls="--", lw=1.15)
    ax_c.axvline(14.5, color="#222222", ls="--", lw=1.15)

    ax_c.text(0.5, -0.82, "16 GB RAM\n(6 OOMs)", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PAL["crimson"])
    ax_c.text(
        8.0,
        -0.82,
        "Extended range 419 ≤ n ≤ 685 (12–13/13 Order+Seq/Prod within 5 GiB)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color=PAL["teal_dark"],
    )
    ax_c.text(
        23.0,
        -0.82,
        "Beyond n ≈ 700 boundary (only 3 bp_* stay within 5 GiB, Order-Inc/Prod)",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="#555555",
    )

    ax_c.set_title("(c) Empirical Status Map by Size $n$ Across 32 Heavy Instances (343 ≤ $n$ ≤ 992)", loc="left", pad=28)
    leg_c = [
        Patch(facecolor=PAL["green"], edgecolor="#444444", linewidth=0.35, label="Within limit & Beat RCM"),
        Patch(facecolor="#6BAED6", edgecolor="#444444", linewidth=0.35, label="Within limit (TIMEOUT)"),
        Patch(facecolor="#F2C6C2", edgecolor="#444444", linewidth=0.35, label="Exceeded MEM_LIMIT (5 GiB)"),
        Patch(facecolor=PAL["crimson"], edgecolor="#444444", linewidth=0.35, label="16 GB OOM Error (×, Pairwise only)"),
        Patch(facecolor="#F2C6C2", edgecolor="#444444", linewidth=0.35, label="★ Beat RCM before MEM_LIMIT"),
    ]
    ax_c.legend(
        handles=leg_c,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        fontsize=6.8,
        ncol=3,
        frameon=True,
        title=None,
    )

    save_figure(fig, fig_dir, "fig_rq2_memory_5gib", close=not show)
    return fig


def plot_fig_rq3_sat_iter_vs_inc(
    df: pd.DataFrame, tab4: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """RQ3 Part A (1x2): Head-to-head EffBW wins (Iterative vs. Incremental across 12 SAT configs) and OPT proof time (Sequential AMO)."""
    del tab4
    fig = cns.figure(width=11.8, height=4.5, unit="in")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.15], wspace=0.24)

    # (a) Head-to-head strict EffBW (EffGap) wins: Iterative vs Incremental across 6 (Encoding, AMO) groups
    ax = fig.add_subplot(gs[0, 0])
    groups = [
        ("Order+Seq", "order", "sequential"),
        ("Order+Prod", "order", "product"),
        ("Order+PW", "order", "pairwise"),
        ("PW+PW", "pairwise", "pairwise"),
        ("PW+Seq", "pairwise", "sequential"),
        ("PW+Prod", "pairwise", "product"),
    ]
    pair_rows = []
    order_iter = order_inc = pw_iter = pw_inc = 0
    for g_lbl, enc, amo in groups:
        di = df[df["Config"].eq(f"{enc}-iter/{amo}")].set_index("Instance")
        dn = df[df["Config"].eq(f"{enc}-inc/{amo}")].set_index("Instance")
        iter_wins = int((di["EffGap"] < dn["EffGap"]).sum())
        inc_wins = int((dn["EffGap"] < di["EffGap"]).sum())
        if enc == "order":
            order_iter += iter_wins
            order_inc += inc_wins
        else:
            pw_iter += iter_wins
            pw_inc += inc_wins
        pair_rows.append({"Group": g_lbl, "Mode": "Iterative better", "Wins": iter_wins})
        pair_rows.append({"Group": g_lbl, "Mode": "Incremental better", "Wins": inc_wins})
    pair_df = pd.DataFrame(pair_rows)
    mode_pal = {"Iterative better": PAL["green"], "Incremental better": PAL["orange"]}
    cns.barplot(
        data=pair_df,
        x="Group",
        y="Wins",
        hue="Mode",
        order=[g[0] for g in groups],
        hue_order=["Iterative better", "Incremental better"],
        palette=mode_pal,
        ax=ax,
    )
    for container in ax.containers:
        for bar in container:
            bar.set_edgecolor("#444444")
            bar.set_linewidth(0.35)
        ax.bar_label(container, fmt="%d", padding=2, fontsize=7.3, color="#222222")
    ax.axvline(2.5, color="#555555", ls="--", lw=0.85)
    ax.text(
        1.0,
        13.7,
        f"Order total: {order_iter}–{order_inc}",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=PAL["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F5", edgecolor=PAL["teal_dark"], lw=0.6),
    )
    ax.text(
        4.0,
        13.7,
        f"Pairwise total: {pw_iter}–{pw_inc}",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F7", edgecolor="#7F8C8D", lw=0.6),
    )
    ax.set_ylim(0, 17.5)
    ax.set_xlabel("")
    ax.set_ylabel("Instances with strictly lower EffBW")
    ax.tick_params(axis="x", rotation=16, labelsize=7.6)
    ax.set_title("(a) Head-to-Head EffBW Wins: Iter vs. Inc (72 Instances)", loc="left")
    ax.legend(
        handles=[Patch(facecolor=mode_pal[k], edgecolor="#444444", linewidth=0.35, label=k) for k in mode_pal],
        loc="upper center",
        fontsize=7.2,
        ncol=2,
        frameon=True,
        title=None,
    )

    # (b) OPT proof time fixing Sequential AMO: Order vs Pairwise & Iter vs Inc
    ax = fig.add_subplot(gs[0, 1])
    shared4 = ["pores_1", "bcspwr01", "will57", "steam3"]
    seq_cfgs = [
        ("order-iter/sequential", "Order-Iter (Seq)", PAL["orange"]),
        ("order-inc/sequential", "Order-Inc (Seq)", PAL["vermilion"]),
        ("pairwise-iter/sequential", "PW-Iter (Seq)", PAL["sky"]),
        ("pairwise-inc/sequential", "PW-Inc (Seq)", PAL["blue"]),
    ]
    sp_rows = []
    for inst in shared4:
        for cfg, lbl, _ in seq_cfgs:
            r = df.loc[df["Instance"].eq(inst) & df["Config"].eq(cfg)].iloc[0]
            sp_rows.append({
                "Instance": f"{inst}\n(n={int(r['n'])})",
                "Config": lbl,
                "Runtime (s)": min(float(r["Runtime_s"]), 600.0),
                "Status": str(r["Status"]),
                "Iterations": int(r["Iterations"]),
            })
    sp_df = pd.DataFrame(sp_rows)
    x_ord = [f"{inst}\n(n={int(df.loc[df['Instance'].eq(inst), 'n'].iloc[0])})" for inst in shared4]
    cns.barplot(
        data=sp_df,
        x="Instance",
        y="Runtime (s)",
        hue="Config",
        order=x_ord,
        hue_order=[lbl for _, lbl, _ in seq_cfgs],
        palette={lbl: col for _, lbl, col in seq_cfgs},
        ax=ax,
    )
    for idx_c, container in enumerate(ax.containers):
        cfg_lbl = seq_cfgs[idx_c][1]
        for idx_i, bar in enumerate(container):
            bar.set_edgecolor("#444444")
            bar.set_linewidth(0.35)
            h_val = bar.get_height()
            row_bar = sp_df.loc[sp_df["Instance"].eq(x_ord[idx_i]) & sp_df["Config"].eq(cfg_lbl)].iloc[0]
            st_i = str(row_bar["Status"])
            it_i = int(row_bar["Iterations"])
            if st_i != "OPTIMAL":
                txt = f"600\n(TO, {it_i}r)"
            elif h_val < 100:
                txt = f"{h_val:.1f}\n({it_i}r)"
            else:
                txt = f"{h_val:.0f}\n({it_i}r)"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_val + 8,
                txt,
                ha="center",
                va="bottom",
                fontsize=5.8,
                linespacing=0.95,
                fontweight="bold" if st_i != "OPTIMAL" else "normal",
                color=PAL["crimson"] if st_i != "OPTIMAL" else "#222222",
            )
    ax.axhline(600, color=PAL["crimson"], ls="--", lw=0.95)
    ax.text(3.45, 612, "Tmax = 600s", ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=PAL["crimson"])
    ax.set_ylim(0, 745)
    ax.set_xlabel("")
    ax.set_ylabel("OPT proof time (s)")
    ax.set_title("(b) OPT Proof Time (Sequential AMO): Order vs PW", loc="left")
    ax.legend(
        handles=[Patch(facecolor=col, edgecolor="#444444", linewidth=0.35, label=lbl) for _, lbl, col in seq_cfgs],
        loc="upper left",
        fontsize=6.8,
        ncol=2,
        frameon=True,
        title=None,
    )

    save_figure(fig, fig_dir, "fig_rq3_sat_iter_vs_inc", close=not show)
    return fig


def plot_fig_rq3_best_sat_vs_cpilp(
    df: pd.DataFrame, tab_all16: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """RQ3 Part B (1x1): OPT Cactus Plot comparing Order-Iter SAT vs 4 CP/ILP baselines (72 matrices)."""
    del tab_all16
    fig = cns.figure(width=8.8, height=4.2, unit="in")
    ax_c = fig.add_subplot(111)

    cactus_specs = [
        ("cp-sat", "OR-Tools CP-SAT", PAL["sky"], "-"),
        ("cplex-cp", "CPLEX-CP", PAL["green"], "-"),
        ("order-iter/sequential", "Order-Iter (Seq)", PAL["orange"], "-"),
        ("gurobi", "Gurobi MIP", PAL["blue"], "-"),
        ("cplex-mip", "CPLEX-MIP", PAL["slate"], ":"),
    ]
    cactus_rows, pal_cac, style_cac = [], {}, {}
    for cfg, lbl, col, ls in cactus_specs:
        times = np.sort(
            df.loc[df["Config"].eq(cfg) & df["Is_Optimal"] & df["Runtime_s"].le(605), "Runtime_s"].to_numpy()
        )
        n_opt = len(times)
        tag = f"{lbl} ({n_opt})"
        pal_cac[tag] = col
        style_cac[tag] = (col, ls)
        xs = np.r_[0.0, times, 600.0]
        ys = np.r_[0, np.arange(1, n_opt + 1), n_opt]
        for x_val, y_val in zip(xs, ys):
            cactus_rows.append({"Time": x_val, "Solved": y_val, "Series": tag})
    cns.lineplot(
        data=pd.DataFrame(cactus_rows),
        x="Time",
        y="Solved",
        hue="Series",
        palette=pal_cac,
        drawstyle="steps-post",
        estimator=None,
        errorbar=None,
        ax=ax_c,
    )
    for line in ax_c.get_lines():
        lbl = line.get_label()
        if lbl in style_cac:
            col, ls = style_cac[lbl]
            line.set_color(col)
            line.set_linestyle(ls)
            line.set_linewidth(2.0)

    ax_c.annotate(
        "dwt_310 (359s)",
        xy=(358.6, 11),
        xytext=(275, 11.9),
        fontsize=7.2,
        fontweight="bold",
        color=PAL["blue"],
        arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.85),
    )
    ax_c.annotate(
        "fs_680_1 (427s)",
        xy=(427.2, 12),
        xytext=(445, 13.0),
        fontsize=7.2,
        fontweight="bold",
        color=PAL["blue"],
        arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.85),
    )
    ax_c.annotate(
        "Order-Iter (Seq): all 4 ≤ 61.3s\n(OptTime = 33.31s)",
        xy=(61.34, 4),
        xytext=(120, 5.4),
        fontsize=7.1,
        fontweight="bold",
        color="#B96F00",
        arrowprops=dict(arrowstyle="->", color="#B96F00", lw=0.85),
    )
    ax_c.annotate(
        "bcspwr01, bcsstk01 (598s)",
        xy=(598.1, 6),
        xytext=(425, 6.8),
        fontsize=7.0,
        fontweight="bold",
        color=PAL["teal_dark"],
        arrowprops=dict(arrowstyle="->", color=PAL["teal_dark"], lw=0.85),
    )

    ax_c.set_xlim(-6, 616)
    ax_c.set_ylim(0, 15.2)
    ax_c.set_xlabel("Runtime (s)")
    ax_c.set_ylabel("Instances proven OPTIMAL (out of 72)")
    ax_c.set_title("OPT Proof Cactus Curve: Order-Iter (Seq) vs 4 CP/ILP Baselines", loc="left")
    ax_c.legend(loc="upper left", fontsize=7.3, ncol=2, frameon=True, title=None)

    save_figure(fig, fig_dir, "fig_rq3_best_sat_vs_cpilp", close=not show)
    return fig


# =============================================================================
# MASTER ORCHESTRATOR
# =============================================================================

def generate_all_artifacts(
    csv_path: Path = ROOT / "results/results.csv",
    ablation_csv: Optional[Path] = None,
    output_dir: Path = ROOT / "reports/experiments",
    show: bool = False,
    render_figures: bool = True,
    figures: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Generate the 5 English RQ1--RQ3 cnsplots figures, CSV/LaTeX tables, and findings."""
    del ablation_csv  # Unified 72x16 results.csv is the sole empirical data source
    configure_cns_style()
    df = load_results_df(csv_path)

    fig_dir = output_dir / "figures"
    tab_dir = output_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale legacy 5-AMO tables and obsolete fig2..fig6 files if present
    for stale in ("tab03_pores1_5amo.csv", "tab03_pores1_5amo.tex"):
        stale_path = tab_dir / stale
        if stale_path.exists():
            stale_path.unlink()
    for legacy_fig in (
        "fig2_formula_scaling",
        "fig3_sat_variants_comparison",
        "fig4_scalability_memory_bottleneck",
        "fig5_cross_paradigm_comparison",
        "fig6_coverage_heatmap_cactus",
    ):
        for ext in ("png", "pdf", "svg"):
            legacy_path = fig_dir / f"{legacy_fig}.{ext}"
            if legacy_path.exists():
                legacy_path.unlink()

    # 1. Generate all verified tables from unified results.csv
    tab2 = build_table2_cnf_sizes(df)
    tab3 = build_table3_amo3_crossover(df)
    tab4 = build_table4_sat_configs(df)
    tab5 = build_table5_cross_paradigm(df)
    tab_all16 = build_table_all_16_configs(df)
    tab_d6, tab_d7 = build_detailed_tables_6_and_7(df)
    tab6 = build_table6_representative_instances(df)
    tab_vl = build_table_very_large_30(df)
    tab_h2h = build_head_to_head_table(df)
    tab_app = build_full_72_appendix(df)

    status_counts = df["Status"].value_counts().reindex(
        ["OPTIMAL", "TIMEOUT", "MEM_LIMIT", "ERROR"], fill_value=0
    )
    checks = pd.DataFrame({
        "Check": [
            "Instances",
            "Configurations",
            "Total_Runs",
            "OPTIMAL",
            "TIMEOUT",
            "MEM_LIMIT",
            "ERROR",
            "Numeric_Bandwidth",
            "Missing_Bandwidth",
            "Multi_Component_Graphs",
        ],
        "Count": [
            int(df["Instance"].nunique()),
            int(df["Config"].nunique()),
            int(len(df)),
            int(status_counts["OPTIMAL"]),
            int(status_counts["TIMEOUT"]),
            int(status_counts["MEM_LIMIT"]),
            int(status_counts["ERROR"]),
            int(df["Has_BW"].sum()),
            int((~df["Has_BW"]).sum()),
            int(df.drop_duplicates("Instance")["Components"].gt(1).sum()),
        ],
    })

    save_table(checks, tab_dir, "00_data_checks")
    save_table(tab2, tab_dir, "tab02_cnf_sizes")
    save_table(tab3, tab_dir, "tab03_amo3_crossover")
    save_table(tab4, tab_dir, "tab04_sat_12_configs_72")
    save_table(tab5, tab_dir, "tab05_cross_paradigm_72")
    save_table(tab_all16, tab_dir, "tab_all16_configs_72")
    save_table(tab_d6, tab_dir, "tab_detail_table6_31")
    save_table(tab_d7, tab_dir, "tab_detail_table7_41")
    save_table(tab6, tab_dir, "tab06_representative_instances")
    save_table(tab_vl, tab_dir, "tab07_very_large_30_summary")
    save_table(tab_h2h, tab_dir, "tab08_sat_head_to_head")
    save_table(tab_app, tab_dir, "tab09_full_72_appendix")

    # 2. Generate the 5 active English cnsplots publication figures
    fig_builders = {
        "fig1_bmp_principle": lambda: plot_fig1_bmp_principle(fig_dir, show=show),
        "fig_rq1_cnf_speed": lambda: plot_fig_rq1_cnf_speed(df, tab3, fig_dir, show=show),
        "fig_rq2_memory_5gib": lambda: plot_fig_rq2_memory_5gib(df, tab_vl, fig_dir, show=show),
        "fig_rq3_sat_iter_vs_inc": lambda: plot_fig_rq3_sat_iter_vs_inc(df, tab4, fig_dir, show=show),
        "fig_rq3_best_sat_vs_cpilp": lambda: plot_fig_rq3_best_sat_vs_cpilp(df, tab_all16, fig_dir, show=show),
    }
    selected_figs = list(fig_builders.keys()) if figures is None else [f for f in figures if f in fig_builders]
    if render_figures:
        for fname in selected_figs:
            fig_builders[fname]()

    captions = {
        "fig1_bmp_principle": (
            "Illustration of the linear labeling principle for BMP on a fixed 6-vertex, "
            "8-edge graph and sparsity bandwidth compression on the real Harwell-Boeing "
            "matrix `will57` (Original, RCM Heuristic, and SAT Optimal)."
        ),
        "fig_rq1_cnf_speed": (
            "RQ1: 1-step CNF clause scaling across 3 AMO encodings over all 72 matrices "
            "(30 <= n <= 992) and size-speed runtime crossover across 4 OPT small instances "
            "under both `order-inc` and `order-iter`."
        ),
        "fig_rq2_memory_5gib": (
            "RQ2: Incremental vs Iterative clause accumulation under `Order+2-Product`, "
            "within-5 GiB execution vs. `MEM_LIMIT` across 30 Very Large matrices (419 <= n <= 992), "
            "and empirical status boundary map across 32 heavy instances (343 <= n <= 992)."
        ),
        "fig_rq3_sat_iter_vs_inc": (
            "RQ3 (Intra-SAT): Head-to-head strict `EffBW` wins (`Iterative` vs. `Incremental` "
            "across all 6 (Encoding, AMO) pairs: `30–15` on `Order`, `23–20` on `Pairwise`, "
            "`53–35` overall with 344 ties) and OPT proof times with round counts fixing `Sequential` AMO."
        ),
        "fig_rq3_best_sat_vs_cpilp": (
            "RQ3 (Cross-Paradigm): OPT proof cactus curve comparing `Order-Iter (Seq)` "
            "against 4 CP/ILP baselines (`OR-Tools CP-SAT`, `CPLEX-CP`, `Gurobi MIP`, "
            "`CPLEX-MIP`) across all 72 matrices."
        ),
    }
    captions_md = "# cnsplots Publication Figures (72 Harwell-Boeing Matrices)\n\n" + "\n\n".join(
        f"## {name}\n\n{cap}\n\n[PNG](figures/{name}.png) · [PDF](figures/{name}.pdf) · [SVG](figures/{name}.svg)"
        for name, cap in captions.items()
    )
    (output_dir / "figure_captions.md").write_text(captions_md + "\n", encoding="utf-8")

    # 3. Auto-generated English findings summary & manifest
    t5_idx = tab5.set_index("Config")
    t16_idx = tab_all16.set_index("Config")
    best_sat = t16_idx.loc[SAT_CONFIGS_ORDER, "MeanGap"].idxmin()
    mem_oom_total = int(status_counts["MEM_LIMIT"] + status_counts["ERROR"])
    findings = f"""# BMP Experimental Findings Summary (72 Harwell-Boeing Matrices)

- **Unified Evaluation Scope:** {int(df['Instance'].nunique())} matrices (31 Table 6 + 41 Table 7, $30 \\le n \\le 992$) × 16 configurations = **{len(df)} single-threaded 600s runs**.
- **Global Status Counts:** `{int(status_counts['OPTIMAL'])}` `OPTIMAL`, `{int(status_counts['TIMEOUT'])}` `TIMEOUT`, `{mem_oom_total}` `MEM/OOM` (combining `{int(status_counts['MEM_LIMIT'])}` `5 GiB` `MEM_LIMIT` hits on $n \\ge 400$ and `{int(status_counts['ERROR'])}` natural 16 GB `MemoryError` runs on `gre_343`, `dwt_361`).
- **RQ1 (CNF Formula Scaling & Speed Paradox):** On `dwt_992` ($n=992, m=7,876$), `Order + 2-Product` compresses the formula to `39.89M` clauses vs `8.18B` for `Pairwise + Pairwise` (**205.1×**). Under `order-inc` on `pores_1` ($n=30$), `pairwise` is fastest (`8.25s` vs `10.58s` `sequential` and `23.31s` `product` — **2.83×** faster); beyond the crossover at $n=39$ (`bcspwr01`: `sequential` `19.44s`) and $n=57..80$ (`will57`, `steam3`: `product` `41.89s` / `23.89s`), compressed AMO encodings dominate.
- **RQ2 (5 GiB Memory Ceiling & Scalability Boundary):** Across the 30 Very Large matrices ($n \\ge 400$) under the 5 GiB ceiling, all 4 configs using `pairwise` AMO and the `Pairwise` edge encoding exceed `MEM_LIMIT` on 29–30/30 instances (`order-*/pairwise` and `pairwise-*/pairwise` reach 30/30 `MEM_LIMIT`), whereas `Order + sequential/product` stay within the 5 GiB cap on **12–15/30 instances** (up to $n = 685$, plus 3 `bp_*` matrices under `order-inc/product`), improving RCM on 4 large matrices (`bcsstk06`, `bcsstm07`, `494_bus`, `fs_541_1`).
- **RQ3 (16-Config Benchmark & Iterative vs Incremental):**
  - Intra-SAT: `Order` beats `Pairwise` head-to-head **`50–9`** (Iterative) and **`34–14`** (Incremental) out of 216 pairs each; `Iterative` outperforms `Incremental` **`53–35`** overall on strict `EffBW` across 432 paired runs (344 ties: **`30–15`** on `Order`, **`23–20`** on `Pairwise`). `{best_sat}` leads the SAT family across all 72 matrices (`BeatRCM = {int(t16_idx.loc[best_sat, 'BeatRCM'])}/72`, `MeanGap = {t16_idx.loc[best_sat, 'MeanGap']:.2f}`, `OptTime = {t16_idx.loc[best_sat, 'OptTime_s']:.2f}s`).
  - `OR-Tools CP-SAT`: leads OPT proofs with **`{int(t5_idx.loc['cp-sat', 'OPT'])}/72` `OPTIMAL`** (including `dwt_310` and `fs_680_1` at $n=680$).
  - `IBM CPLEX-CP`: dominates upper-bound quality with **`{int(t16_idx.loc['cplex-cp', 'BeatRCM'])}/72` BeatRCM**, **`{int(t16_idx.loc['cplex-cp', 'OPT'])}/72` `OPTIMAL`** (including `fs_541_1` in `33.08s`), and `MeanGap = {t16_idx.loc['cplex-cp', 'MeanGap']:.2f}`.
  - `Gurobi MIP`: **`{int(t16_idx.loc['gurobi', 'BeatRCM'])}/72` BeatRCM**, `MeanGap = {t16_idx.loc['gurobi', 'MeanGap']:.2f}`, far ahead of `CPLEX-MIP` (`{int(t16_idx.loc['cplex-mip', 'BeatRCM'])}/72`, `MeanGap = {t16_idx.loc['cplex-mip', 'MeanGap']:.2f}`).
  - `Order SAT`: outperforms `CPLEX-MIP` on both tables and leads all exact solvers on `bcsstm07` ($n=420$: `EffBW = 47` vs `52–56`).
"""
    (output_dir / "experimental_findings.md").write_text(findings, encoding="utf-8")

    manifest = {
        "input": str(csv_path.relative_to(ROOT)) if csv_path.is_relative_to(ROOT) else str(csv_path),
        "input_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "rows": int(len(df)),
        "instances": int(df["Instance"].nunique()),
        "configurations": int(df["Config"].nunique()),
        "statuses": {k: int(v) for k, v in status_counts.items()},
        "library_versions": {
            "python": platform.python_version(),
            "cnsplots": getattr(cns, "__version__", "unknown"),
            "matplotlib": matplotlib.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "figures": list(captions.keys()),
        "tables": sorted(p.name for p in tab_dir.glob("*.csv")),
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"[Visualizer] Generated {len(selected_figs)} cnsplots English figures (PNG+PDF+SVG) and "
        f"{len(manifest['tables'])} CSV/LaTeX tables in {output_dir}"
    )
    return {
        "df": df,
        "checks": checks,
        "tab2": tab2,
        "tab3": tab3,
        "tab4": tab4,
        "tab5": tab5,
        "tab_all16": tab_all16,
        "tab6": tab6,
        "tab_vl": tab_vl,
        "tab_h2h": tab_h2h,
        "manifest": manifest,
    }


def generate_plots(
    csv_path: str = "results/results.csv",
    output_dir: str = "reports/experiments",
):
    """Backward-compatible entry point calling the unified 72-instance visualizer."""
    return generate_all_artifacts(
        csv_path=ROOT / csv_path if not Path(csv_path).is_absolute() else Path(csv_path),
        output_dir=ROOT / output_dir if not Path(output_dir).is_absolute() else Path(output_dir),
        show=False,
    )


def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "results/results.csv",
        help="Path to unified 72-instance merged CSV (default: results/results.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/experiments",
        help="Output directory for figures and tables (default: reports/experiments).",
    )
    args = parser.parse_args()
    generate_all_artifacts(
        csv_path=args.csv,
        output_dir=args.output,
        show=False,
    )


if __name__ == "__main__":
    main()
