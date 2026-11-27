"""Publication-grade BMP visualization and table generator powered by cnsplots.

Reads the unified 72-instance benchmark dataset (``results/results.csv``), the
5-AMO ablation CSV (``results/ablation_amo.csv``), and Harwell-Boeing matrices
(``data/*.mtx``) to generate all figures (PNG 300 dpi + vector PDF) and tables
(CSV + LaTeX) structured directly around Research Questions RQ1--RQ4:

- Fig 1 (`fig1_bmp_principle`): Linear layout principle & `will57` sparsity bands.
- Fig 2 (`fig2_formula_scaling`, RQ1): CNF variable/clause scaling (30 <= n <= 992),
  base-vs-edge anatomy at `dwt_361`, and 5-AMO size-speed paradox on `pores_1`.
- Fig 3 (`fig3_sat_variants_comparison`, RQ2): 12 SAT configs across 72 matrices,
  OPT speedup on 4 shared OPT matrices, Order-vs-Pairwise head-to-head (432 pairs),
  and Iterative-to-Incremental trajectory.
- Fig 4 (`fig4_scalability_memory_bottleneck`, RQ3): Empirical clause accumulation
  (Inc vs Iter), 72-matrix empirical scalability map (6 OOMs + 5 GiB MEM_LIMIT),
  and 5 GiB survival breakdown across all 12 SAT configs on n >= 400.
- Fig 5 (`fig5_cross_paradigm_comparison`, RQ4): Cross-paradigm comparison (SAT vs
  CP-SAT, CPLEX-CP, Gurobi, CPLEX-MIP) across all 72 matrices, 4 size tiers,
  6 multi-component graphs, and 8 hard large/very-large matrices.
- Fig 6 (`fig6_coverage_heatmap_cactus`, Synthesis): 72-matrix OPT cactus curve,
  error-coverage profile, and full 72-matrix gap heatmap (split into n<400 and n>=400).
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
TIERS_VI = {
    "Small (n<100)": "Nhỏ (n<100)",
    "Medium (100<=n<200)": "Trung bình (100≤n<200)",
    "Large (200<=n<400)": "Lớn (200≤n<400)",
    "Very Large (n>=400)": "Rất lớn (400≤n≤992)",
}

# Consistent CNS / Nature-style Okabe-Ito & cnsplots color palette
PAL = {
    "blue": "#1f77b4",
    "orange": "#e67e22",
    "green": "#1b9e77",
    "red": "#d62728",
    "purple": "#7b52ab",
    "brown": "#8c564b",
    "teal": "#008080",
    "gray": "#7f8c8d",
    "lightgray": "#d5d8dc",
    "gold": "#d9a404",
    "navy": "#1b3b5f",
    "sky": "#4ea8de",
    "coral": "#e76f51",
}


def configure_cns_style():
    """Apply cnsplots global publication styling with Vietnamese-safe Arial font."""
    cns.setup_matplotlib(
        color_cycle="Tableau",
        title_fontsize=10.5,
        title_fontweight="bold",
        legend_fontsize=8,
        axes_linewidth=0.8,
    )
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "axes.unicode_minus": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig: plt.Figure, fig_dir: Path, name: str, close: bool = True):
    """Export figure as 300-dpi PNG and editable vector PDF via cnsplots.savefig."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = fig_dir / f"{name}.{ext}"
        cns.savefig(out_path, fig=fig, dpi=300, bbox_inches="tight", pad_inches=0.08)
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
    """Table 2 (RQ1): Exact CNF size for representative instances across 5 AMOs."""
    inst_meta = df.drop_duplicates("Instance").set_index("Instance")
    specs = [
        ("pores_1", 8, ALL_FIVE_AMO),
        ("will57", 13, ALL_FIVE_AMO),
        ("dwt_361", 24, ALL_FIVE_AMO),
        ("dwt_419", 25, ("pairwise", "sequential", "product")),
        ("dwt_992", 35, ("pairwise", "sequential", "product")),
    ]
    rows = []
    for inst, k_test, amos in specs:
        n = int(inst_meta.loc[inst, "n"])
        m = int(inst_meta.loc[inst, "m"])
        for amo in amos:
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


def build_table3_pores1_ablation(ablation_csv: Path) -> pd.DataFrame:
    """Table 3 (RQ1): Exact 5-AMO empirical comparison on pores_1 (order-inc)."""
    if not ablation_csv.is_file():
        return pd.DataFrame()
    ab = pd.read_csv(ablation_csv)
    ab = ab[ab["Instance"].eq("pores_1")].copy()
    order_map = {m: i for i, m in enumerate(
        ["pairwise", "sequential", "commander", "product", "binary"]
    )}
    ab["_ord"] = ab["AMO_Method"].map(order_map).fillna(99)
    return ab.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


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
    """Figure 1: BMP linear layout illustration & real will57 matrix compression."""
    from src.graph import GraphData

    fig = cns.figure(width=11.5, height=3.6, unit="in")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.55, 1, 1, 1], wspace=0.32)

    # Panel (a): 6-vertex toy graph arbitrary (B=5) vs optimal (B*=2)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axis("off")
    ax0.set_xlim(0.2, 6.8)
    ax0.set_ylim(-0.3, 4.4)
    ax0.set_title("(a) Gán nhãn tuyến tính & Băng thông", loc="left", pad=6)

    edges_toy = [(1, 2), (1, 6), (2, 6), (2, 3), (3, 4), (4, 5), (3, 5)]

    def draw_layout(y_base, order_nodes, color_node, title_txt, sub_txt, highlight_edge=None):
        pos_map = {v: idx + 1 for idx, v in enumerate(order_nodes)}
        ax0.text(0.35, y_base + 1.05, title_txt, fontsize=8.5, fontweight="bold", color=color_node)
        ax0.text(0.35, y_base + 0.75, sub_txt, fontsize=7.5, color="#444444")
        for u, v in edges_toy:
            x1, x2 = sorted([pos_map[u], pos_map[v]])
            dist = x2 - x1
            is_hi = highlight_edge is not None and {u, v} == set(highlight_edge)
            t = np.linspace(0, np.pi, 60)
            cx = (x1 + x2) / 2.0
            rx = (x2 - x1) / 2.0
            ry = 0.14 + 0.11 * dist
            xs = cx - rx * np.cos(t)
            ys = y_base + ry * np.sin(t)
            ax0.plot(
                xs,
                ys,
                color=PAL["red"] if is_hi else color_node,
                lw=1.8 if is_hi else 1.0,
                alpha=0.95 if is_hi else 0.55,
            )
        for idx, v in enumerate(order_nodes, 1):
            ax0.scatter([idx], [y_base], s=210, color="white", edgecolors=color_node, lw=1.4, zorder=4)
            ax0.text(idx, y_base, f"$v_{v}$", ha="center", va="center", fontsize=7.5, zorder=5)
            ax0.text(idx, y_base - 0.34, f"f={idx}", ha="center", va="top", fontsize=7, color="#555555")

    draw_layout(
        2.75,
        [1, 4, 2, 5, 3, 6],
        PAL["red"],
        "Thứ tự tùy ý (B = 5)",
        "Cạnh ($v_1, v_6$) bị kéo dãn: $|f(v_1)-f(v_6)| = 5$",
        highlight_edge=(1, 6),
    )
    draw_layout(
        0.55,
        [1, 6, 2, 3, 4, 5],
        PAL["green"],
        "Hoán vị tối ưu $f^*$ ($B^* = 2$)",
        "Mọi cạnh thỏa $|f^*(u) - f^*(v)| \\leq 2$",
    )

    # Panels (b)-(d): Real will57 sparsity pattern
    mtx_path = ROOT / "data" / "will57.mtx"
    g = GraphData.from_mtx(str(mtx_path), name="will57")
    lbl_orig = {u: u for u in range(1, g.n + 1)}
    lbl_rcm = g.get_rcm_labeling()
    lbl_opt = _get_will57_optimal_labeling(g)

    panels = [
        (gs[0, 1], lbl_orig, "(b) will57: Thứ tự gốc", PAL["gray"]),
        (gs[0, 2], lbl_rcm, "(c) will57: Heuristic RCM", PAL["blue"]),
        (gs[0, 3], lbl_opt, "(d) will57: Tối ưu ($B^*$)", PAL["green"]),
    ]

    for idx_p, (spec, labeling, title, color) in enumerate(panels):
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
        # Band boundary lines
        grid = np.arange(1, g.n + 1)
        ax.fill_between(
            grid,
            np.clip(grid - bw, 1, g.n),
            np.clip(grid + bw, 1, g.n),
            color=color,
            alpha=0.10,
        )
        spy_df = pd.DataFrame({"col": xs, "row": ys})
        cns.scatterplot(data=spy_df, x="col", y="row", s=5.5, color=color, alpha=0.85, ax=ax)
        ax.set_xlim(0.5, g.n + 0.5)
        ax.set_ylim(g.n + 0.5, 0.5)
        ax.set_aspect("equal")
        ax.set_xticks([1, 20, 40, 57])
        ax.set_yticks([1, 20, 40, 57])
        ax.set_title(title, pad=6)
        ax.set_xlabel(f"$B = {bw}$ ($B^2 = {bw*bw:,}$)")
        if idx_p == 0:
            ax.set_ylabel("Chỉ số đỉnh sau gán nhãn")
        else:
            ax.set_ylabel("")
        ax.grid(False)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.88, bottom=0.14)
    save_figure(fig, fig_dir, "fig1_bmp_principle", close=not show)
    return fig


# =============================================================================
# FIGURE 2 (RQ1): CNF FORMULA SCALING & 5-AMO PARADOX
# =============================================================================

def plot_fig2_formula_scaling(
    df: pd.DataFrame, ablation_df: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """Figure 2 (RQ1): Variable/clause scaling across 72 matrices & pores_1 5-AMO."""
    inst_df = df.drop_duplicates("Instance").sort_values("n").reset_index(drop=True)

    # Compute exact formula sizes across all 72 instances at k = Paper_Best
    var_rows = []
    cls_rows = []
    var_specs = [
        ("Order + Sequential Counter", "order", "sequential", PAL["red"]),
        ("Order + Commander (g=3)", "order", "commander", PAL["green"]),
        ("Order + 2-Product", "order", "product", PAL["purple"]),
        ("Order + Binary (Bitwise)", "order", "binary", PAL["orange"]),
        ("Order + Pairwise", "order", "pairwise", PAL["blue"]),
        ("Pairwise + Pairwise ($n^2$)", "pairwise", "pairwise", "#222222"),
    ]
    cls_specs = [
        ("Pairwise + Pairwise", "pairwise", "pairwise", "#222222"),
        ("Pairwise + Product/Seq", "pairwise", "product", PAL["gray"]),
        ("Order + Pairwise", "order", "pairwise", PAL["blue"]),
        ("Order + Binary (Bitwise)", "order", "binary", PAL["orange"]),
        ("Order + Sequential Counter", "order", "sequential", PAL["red"]),
        ("Order + 2-Product", "order", "product", PAL["green"]),
    ]

    for r in inst_df.itertuples(index=False):
        n, m, k = int(r.n), int(r.m), int(r.Paper_Best)
        for label, enc, amo, _ in var_specs:
            nv, _, _, _ = compute_cnf_step_size(n, m, k, enc, amo)
            var_rows.append({"n": n, "Series": label, "Vars": nv})
        for label, enc, amo, _ in cls_specs:
            _, _, _, tot = compute_cnf_step_size(n, m, k, enc, amo)
            cls_rows.append({"n": n, "Series": label, "Clauses": tot})

    var_df = pd.DataFrame(var_rows)
    cls_df = pd.DataFrame(cls_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    fig.subplots_adjust(hspace=0.38, wspace=0.28)

    # (a) Variable scaling
    ax = axes[0, 0]
    var_palette = {lbl: col for lbl, _, _, col in var_specs}
    cns.lineplot(
        data=var_df,
        x="n",
        y="Vars",
        hue="Series",
        hue_order=[s[0] for s in var_specs],
        palette=var_palette,
        estimator=None,
        errorbar=None,
        lw=1.6,
        ax=ax,
    )
    ax.axvline(400, color="#666666", ls=":", lw=1.0)
    ax.axvspan(400, 1020, color="#f2f3f4", alpha=0.55, zorder=0)
    ax.text(425, 2.2e4, "Phân khúc Rất lớn\n($n \\geq 400$, trần SAT 5 GiB)", fontsize=7.4, color="#555555")
    ax.set_yscale("log")
    ax.set_xlim(20, 1020)
    ax.set_ylim(6e2, 1.2e7)
    ax.set_xlabel("Số đỉnh $n$")
    ax.set_ylabel("Tổng số biến CNF (log)")
    ax.set_title("(a) Không gian biến CNF trên toàn dải $n \\in [30, 992]$", loc="left")
    ax.annotate("3,93M (Seq)", xy=(992, 3933280), xytext=(690, 6.2e6), fontsize=7.5,
                color=PAL["red"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=0.85))
    ax.annotate("984k ($n^2$)", xy=(992, 984064), xytext=(690, 2.0e5), fontsize=7.5,
                color="#222222", arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85))
    ax.legend(loc="lower right", fontsize=6.9, title=None)

    # (b) 1-step clause scaling
    ax = axes[0, 1]
    cls_palette = {lbl: col for lbl, _, _, col in cls_specs}
    cns.lineplot(
        data=cls_df,
        x="n",
        y="Clauses",
        hue="Series",
        hue_order=[s[0] for s in cls_specs],
        palette=cls_palette,
        estimator=None,
        errorbar=None,
        lw=1.5,
        ax=ax,
    )
    ax.axhline(1e8, color=PAL["red"], ls="--", lw=1.0, alpha=0.8)
    ax.text(
        28,
        2.1e8,
        "Ngưỡng áp lực bộ nhớ (~$10^8$ MĐ)",
        fontsize=7.2,
        color=PAL["red"],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
    )
    ax.axvline(400, color="#666666", ls=":", lw=1.0)
    ax.axvspan(400, 1020, color="#f2f3f4", alpha=0.55, zorder=0)
    ax.set_yscale("log")
    ax.set_xlim(20, 1020)
    ax.set_ylim(1.2e4, 4.5e10)
    ax.set_xlabel("Số đỉnh $n$")
    ax.set_ylabel("Tổng mệnh đề 1 bước $k$ (log)")
    ax.set_title("(b) Số mệnh đề cho 1 bước kiểm tra $k$ ($72$ ma trận)", loc="left")
    ax.annotate(
        "8,18B (dwt_992)",
        xy=(992, 8.18e9),
        xytext=(550, 1.35e10),
        fontsize=7.4,
        color="#222222",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85),
    )
    ax.annotate(
        "39,9M (205,1×)",
        xy=(992, 3.99e7),
        xytext=(575, 2.2e6),
        fontsize=7.4,
        color=PAL["green"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.9),
    )
    ax.annotate(
        "3,03M (63,9×)",
        xy=(361, 3.03e6),
        xytext=(150, 1.4e5),
        fontsize=7.4,
        color=PAL["green"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.85),
    )
    ax.legend(loc="lower right", fontsize=6.7, title=None)

    # (c) Base vs Edge clause anatomy at dwt_361 (grouped bars via cns.barplot)
    ax = axes[1, 0]
    amo_labels = ["Pairwise", "Binary", "Comm.", "Seq.", "Product"]
    amo_keys = ["pairwise", "binary", "commander", "sequential", "product"]
    pw_base, pw_edge, ord_base, ord_edge = [], [], [], []
    for key in amo_keys:
        _, pb, pe, _ = compute_cnf_step_size(361, 1296, 24, "pairwise", key)
        _, ob, oe, _ = compute_cnf_step_size(361, 1296, 24, "order", key)
        pw_base.append(pb / 1e6)
        pw_edge.append(pe / 1e6)
        ord_base.append(ob / 1e6)
        ord_edge.append(oe / 1e6)

    anat_df = pd.DataFrame({
        "AMO": amo_labels * 2,
        "Mô hình": ["Pairwise Encoding"] * 5 + ["Order Encoding"] * 5,
        "Triệu mệnh đề": [b + e for b, e in zip(pw_base, pw_edge)]
        + [b + e for b, e in zip(ord_base, ord_edge)],
    })
    cns.barplot(
        data=anat_df,
        x="AMO",
        y="Triệu mệnh đề",
        hue="Mô hình",
        palette={"Pairwise Encoding": PAL["coral"], "Order Encoding": PAL["green"]},
        ax=ax,
    )
    # Overlay base-clause proportion hatching/annotation
    for idx_b, (p_tot, o_tot) in enumerate(
        zip(
            [b + e for b, e in zip(pw_base, pw_edge)],
            [b + e for b, e in zip(ord_base, ord_edge)],
        )
    ):
        ax.text(idx_b - 0.20, p_tot * 1.15, f"{p_tot:.1f}M", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9a2b1c")
        ax.text(idx_b + 0.20, o_tot * 1.15, f"{o_tot:.1f}M", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0d664b")
    ax.set_yscale("log")
    ax.set_ylim(1, 700)
    ax.set_xlabel("Kỹ thuật phân rã AMO")
    ax.set_ylabel("Triệu mệnh đề tại dwt_361 (log)")
    ax.set_title("(c) Tổng mệnh đề tại dwt_361 (Cạnh PW=146,7M vs Ord=1,74M)", loc="left")
    ax.legend(loc="upper right", fontsize=7.8, title=None)

    # (d) 5-AMO Size-Speed paradox on pores_1 (cns.barplot)
    ax = axes[1, 1]
    if not ablation_df.empty:
        ab = ablation_df.sort_values("Runtime_s").copy()
        name_map = {
            "pairwise": "Pairwise",
            "sequential": "Sequential Counter",
            "commander": "Commander (g=3)",
            "product": "2-Product",
            "binary": "Binary (Bitwise)",
        }
        ab["Label"] = ab["AMO_Method"].map(name_map)
        cns.barplot(
            data=ab,
            x="Runtime_s",
            y="Label",
            order=ab["Label"].tolist(),
            hue="Label",
            palette=[PAL["blue"], PAL["orange"], PAL["purple"], PAL["green"], PAL["red"]],
            legend=False,
            ax=ax,
        )
        for idx_r, r in enumerate(ab.itertuples(index=False)):
            ax.text(
                r.Runtime_s + 0.9,
                idx_r,
                f"{r.Runtime_s:.2f}s ({int(r.Clauses):,} MĐ)",
                va="center",
                ha="left",
                fontsize=7.6,
            )
        ax.set_xlim(0, 74)
    ax.set_xlabel("Thời gian chứng minh OPT (giây) — order-inc")
    ax.set_ylabel("")
    ax.set_title("(d) Nghịch lý Kích thước–Tốc độ trên pores_1 ($B^* = 7$)", loc="left")

    save_figure(fig, fig_dir, "fig2_formula_scaling", close=not show)
    return fig


# =============================================================================
# FIGURE 3 (RQ2): 12 SAT CONFIGS COMPARISON ACROSS ALL 72 MATRICES
# =============================================================================

def plot_fig3_sat_variants(
    df: pd.DataFrame, tab4: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """Figure 3 (RQ2): SAT variants coverage (72), OPT speedup, H2H, Iter->Inc."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.30)

    # (a) Coverage of 12 SAT configs across ALL 72 matrices
    ax = axes[0, 0]
    cov_rows = []
    y_labels = [DISPLAY_NAMES[c] for c in SAT_CONFIGS_ORDER]
    t4_idx = tab4.set_index("Config")
    for cfg in SAT_CONFIGS_ORDER:
        lbl = DISPLAY_NAMES[cfg]
        cov_rows.append({"Config": lbl, "Chỉ số": "Cải thiện RCM", "Số bài": int(t4_idx.loc[cfg, "BeatRCM"])})
        cov_rows.append({"Config": lbl, "Chỉ số": "Đạt Paper Best (Eff)", "Số bài": int(t4_idx.loc[cfg, "MatchBest"])})
        cov_rows.append({"Config": lbl, "Chỉ số": "Chứng minh OPTIMAL", "Số bài": int(t4_idx.loc[cfg, "OPT"])})
    cov_df = pd.DataFrame(cov_rows)
    cns.barplot(
        data=cov_df,
        x="Số bài",
        y="Config",
        hue="Chỉ số",
        order=y_labels,
        palette={"Cải thiện RCM": PAL["gold"], "Đạt Paper Best (Eff)": PAL["blue"], "Chứng minh OPTIMAL": PAL["green"]},
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=6.8)
    ax.set_xlim(0, 39)
    ax.set_xlabel("Số ma trận (trên trọn bộ 72 ma trận)")
    ax.set_ylabel("")
    ax.set_title("(a) Độ phủ 12 cấu hình SAT trên 72 ma trận", loc="left")
    ax.legend(loc="lower right", fontsize=7.2, title=None)

    # (b) OPT proof speedup on the 4 shared OPT matrices
    ax = axes[0, 1]
    shared4 = ["pores_1", "bcspwr01", "will57", "steam3"]
    sel_cfgs = [
        ("order-inc/sequential", "Order-Inc (Seq)", PAL["blue"]),
        ("order-iter/product", "Order-Iter (Prod)", PAL["green"]),
        ("pairwise-inc/sequential", "Pairwise-Inc (Seq)", PAL["orange"]),
        ("pairwise-iter/pairwise", "Pairwise-Iter (PW)", PAL["red"]),
    ]
    sp_rows = []
    for inst in shared4:
        for cfg, lbl, _ in sel_cfgs:
            val = float(
                df.loc[df["Instance"].eq(inst) & df["Config"].eq(cfg), "Runtime_s"].iloc[0]
            )
            sp_rows.append({"Instance": inst, "Cấu hình": lbl, "Thời gian (s)": val})
    sp_df = pd.DataFrame(sp_rows)
    cns.barplot(
        data=sp_df,
        x="Instance",
        y="Thời gian (s)",
        hue="Cấu hình",
        order=shared4,
        palette={lbl: col for _, lbl, col in sel_cfgs},
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=1.5, fontsize=6.8)
    ax.axhline(600, color=PAL["red"], ls="--", lw=1.0, alpha=0.7)
    ax.text(3.38, 610, "$T_{\\max}=600$s", ha="right", va="bottom", fontsize=7.3, color=PAL["red"])
    ax.set_ylim(0, 680)
    ax.set_xlabel("")
    ax.set_ylabel("Thời gian chứng minh OPT (giây)")
    ax.set_title("(b) Tăng tốc chứng minh OPT (5,5× – 15,2×)", loc="left")
    ax.legend(loc="upper left", fontsize=7.2, ncol=2, title=None)

    # (c) Head-to-head EffBW: Order vs Pairwise across all 432 paired runs (72 x 3 x 2)
    ax = axes[1, 0]
    h2h_rows = []
    counts = {}
    for mode, m_lbl in (("iter", "Iterative"), ("inc", "Incremental")):
        w = t = l = 0
        for amo in AMO_METHODS:
            o = df[df["Config"].eq(f"order-{mode}/{amo}")].set_index("Instance")["Eff_Bandwidth"]
            p = df[df["Config"].eq(f"pairwise-{mode}/{amo}")].set_index("Instance")["Eff_Bandwidth"]
            w += int((o < p).sum())
            t += int((o == p).sum())
            l += int((o > p).sum())
            for inst in o.index:
                h2h_rows.append({
                    "Instance": inst,
                    "Mode": m_lbl,
                    "Pairwise_EffBW": float(p.loc[inst]),
                    "Order_EffBW": float(o.loc[inst]),
                })
        counts[mode] = (w, t, l)
    h2h_df = pd.DataFrame(h2h_rows)
    lim_max = 560
    ax.plot([0, lim_max], [0, lim_max], ls="--", color="#555555", lw=1.0, zorder=1)
    ax.fill_between([0, lim_max], [0, 0], [0, lim_max], color=PAL["green"], alpha=0.06, zorder=0)
    cns.scatterplot(
        data=h2h_df,
        x="Pairwise_EffBW",
        y="Order_EffBW",
        hue="Mode",
        palette={"Iterative": PAL["blue"], "Incremental": PAL["orange"]},
        s=22,
        alpha=0.72,
        ax=ax,
    )
    # Highlight notable Order victories across both n<400 and n>=400
    notes = [
        ("fs_541_1", 523, 422, (360, 310), "fs_541_1 (422 vs 523)"),
        ("fs_183_1", 110, 80, (170, 52), "fs_183_1 (80 vs 110)"),
        ("arc130", 112, 80, (185, 115), "arc130 (80 vs 112)"),
        ("bcsstm07", 56, 47, (115, 18), "bcsstm07 (47 vs 56)"),
    ]
    for _, px, oy, xy_txt, txt in notes:
        ax.annotate(
            txt,
            xy=(px, oy),
            xytext=xy_txt,
            fontsize=7.1,
            arrowprops=dict(arrowstyle="->", color="#444444", lw=0.75),
        )
    w_it, t_it, l_it = counts["iter"]
    w_in, t_in, l_in = counts["inc"]
    ax.text(
        18,
        465,
        f"Iterative (216 cặp): Ord {w_it} – {t_it} – {l_it} PW\n"
        f"Incremental (216 cặp): Ord {w_in} – {t_in} – {l_in} PW",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.95),
        zorder=6,
    )
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Pairwise EffBW (nhỏ hơn là tốt hơn)")
    ax.set_ylabel("Order EffBW (nhỏ hơn là tốt hơn)")
    ax.set_title("(c) Đối đầu trực tiếp EffBW trên 432 cặp (72 ma trận)", loc="left")
    ax.legend(loc="lower right", fontsize=7.5, title=None)

    # (d) Trajectory Iter -> Inc across 72 matrices (AvgIter vs MeanEffGap)
    ax = axes[1, 1]
    t4_plot = tab4.copy()
    t4_plot["Nhóm"] = t4_plot["Solver"].map({
        "order-iter": "Order-Iter",
        "order-inc": "Order-Inc",
        "pairwise-iter": "PW-Iter",
        "pairwise-inc": "PW-Inc",
    })
    cns.scatterplot(
        data=t4_plot,
        x="AvgIter",
        y="MeanEffGap",
        hue="Nhóm",
        palette={
            "Order-Iter": PAL["blue"],
            "Order-Inc": PAL["teal"],
            "PW-Iter": PAL["orange"],
            "PW-Inc": PAL["red"],
        },
        s=70,
        zorder=4,
        ax=ax,
    )
    # Draw Iter -> Inc arrows for each (encoding, AMO) pair
    for enc in ("order", "pairwise"):
        for amo in AMO_METHODS:
            r_it = t4_idx.loc[f"{enc}-iter/{amo}"]
            r_in = t4_idx.loc[f"{enc}-inc/{amo}"]
            ax.annotate(
                "",
                xy=(r_in["AvgIter"], r_in["MeanEffGap"]),
                xytext=(r_it["AvgIter"], r_it["MeanEffGap"]),
                arrowprops=dict(
                    arrowstyle="->",
                    color=PAL["blue"] if enc == "order" else PAL["orange"],
                    lw=1.3,
                    alpha=0.75,
                    shrinkA=5,
                    shrinkB=5,
                ),
            )
    # Label key points clearly in open whitespace with arrows (zero overlap)
    point_notes = [
        ("order-iter/sequential", (2.85, 47.62), "Order-Iter/Seq (48,12; max 106 it)"),
        ("order-inc/pairwise", (4.00, 49.02), "Order-Inc/PW\n(48,43; max 75 it)"),
        ("order-iter/product", (3.68, 49.55), "Order-Iter/Prod\n(48,78; max 113 it)"),
        ("pairwise-iter/pairwise", (2.05, 48.72), "PW/PW (49,1)"),
        ("order-inc/sequential", (3.08, 50.10), "Order-Inc/Seq (49,71)"),
        ("order-inc/product", (1.35, 49.90), "Order-Inc/Prod\n(50,49)"),
        ("pairwise-iter/product", (2.25, 50.98), "PW/Seq & Prod (50,3–50,8)"),
    ]
    for cfg, xy_txt, txt in point_notes:
        row = t4_idx.loc[cfg]
        ax.annotate(
            txt,
            xy=(row["AvgIter"], row["MeanEffGap"]),
            xytext=xy_txt,
            fontsize=6.9,
            color="#222222",
            arrowprops=dict(arrowstyle="->", color="#666666", lw=0.75, shrinkA=1, shrinkB=5),
        )
    ax.set_xlim(1.25, 4.95)
    ax.set_ylim(47.35, 51.30)
    ax.set_xlabel("Số vòng lặp giảm $k$ trung bình (72 ma trận)")
    ax.set_ylabel("MeanEffGap trên 72 ma trận (thấp hơn tốt hơn)")
    ax.set_title("(d) Quỹ đạo Iter → Inc: Chiều sâu vòng lặp vs Sai số", loc="left")
    ax.legend(loc="lower left", fontsize=7.2, ncol=2, title=None)

    save_figure(fig, fig_dir, "fig3_sat_variants_comparison", close=not show)
    return fig


# =============================================================================
# FIGURE 4 (RQ3): MEMORY ACCUMULATION, 72-MATRIX MAP & 5 GiB SURVIVAL
# =============================================================================

def plot_fig4_scalability_memory(
    df: pd.DataFrame, tab_vl: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """Figure 4 (RQ3): Clause accumulation, 72-matrix map, and 5 GiB survival."""
    fig = cns.figure(width=11.6, height=8.2, unit="in")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 0.95], hspace=0.40, wspace=0.28)

    # (a) Actual logged clause snapshots: Incremental vs Iterative
    ax = fig.add_subplot(gs[0, 0])
    sel = [
        ("pairwise-inc/pairwise", "Pairwise-Inc (PW)", PAL["red"]),
        ("pairwise-iter/pairwise", "Pairwise-Iter (PW)", PAL["orange"]),
        ("order-inc/pairwise", "Order-Inc (PW)", PAL["blue"]),
        ("order-inc/product", "Order-Inc (Product)", PAL["purple"]),
        ("order-iter/product", "Order-Iter (Product)", PAL["green"]),
    ]
    sat_pos = df[df["Config"].isin([s[0] for s in sel]) & df["Clauses"].gt(0)].copy()
    sat_pos["Series"] = sat_pos["Config"].map({c: lbl for c, lbl, _ in sel})
    cns.scatterplot(
        data=sat_pos,
        x="n",
        y="Clauses",
        hue="Series",
        hue_order=[s[1] for s in sel],
        palette={lbl: col for _, lbl, col in sel},
        s=26,
        alpha=0.80,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xlim(15, 575)
    ax.set_ylim(1.5e4, 3.0e8)
    ax.set_xlabel("Số đỉnh $n$")
    ax.set_ylabel("Số mệnh đề ghi nhận thực tế (log)")
    ax.set_title("(a) Tích lũy mệnh đề thực tế: Incremental vs Iterative", loc="left")
    ax.annotate(
        "dwt_361: Order-Inc/PW\n56,2M MĐ (5 vòng)",
        xy=(361, 56196721),
        xytext=(385, 9.5e7),
        fontsize=7.2,
        color=PAL["blue"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.85),
    )
    ax.annotate(
        "dwt_361: Order-Iter/Prod\n8 vòng, BW=17 (3,07M MĐ)",
        xy=(361, 3066521),
        xytext=(240, 2.0e5),
        fontsize=7.2,
        color=PAL["green"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.85),
    )
    ax.legend(loc="upper left", fontsize=7.0, title=None)

    # (b) Empirical map of ALL 72 matrices by 1-step Pairwise clauses vs n
    ax = fig.add_subplot(gs[0, 1])
    map_rows = []
    for inst, g in df.groupby("Instance"):
        r0 = g.iloc[0]
        n, m, k = int(r0["n"]), int(r0["m"]), int(r0["Paper_Best"])
        _, _, _, pw_tot = compute_cnf_step_size(n, m, k, "pairwise", "pairwise")
        sat_g = g[g["AMO_Method"].ne("")]
        ord_sp = g[g["Config"].isin([
            "order-iter/sequential", "order-iter/product",
            "order-inc/sequential", "order-inc/product",
        ])]
        if (sat_g["Status"] == "OPTIMAL").any():
            cat = "SAT Giải Tối ưu (4)"
        elif (sat_g["Status"] == "ERROR").any():
            cat = "Pairwise OOM ở n≤361 (2)"
        elif n < 400 and sat_g["Beat_RCM_bool"].any():
            cat = "SAT Cải thiện RCM, n<400 (23)"
        elif n < 400:
            cat = "SAT 0-Iter TO / Đa TP, n<400 (13)"
        elif ord_sp["Beat_RCM_bool"].any():
            cat = "Order SAT Cải thiện RCM, n≥400 (4)"
        elif (ord_sp["Status"] != "MEM_LIMIT").any():
            cat = "Order+Seq/Prod Chạy trong 5GiB (12)"
        else:
            cat = "Tất cả SAT chạm MEM_LIMIT 5GiB (14)"
        map_rows.append({"Instance": inst, "n": n, "PW_Clauses": pw_tot, "Nhóm": cat})
    map_df = pd.DataFrame(map_rows)
    cat_order = [
        "SAT Giải Tối ưu (4)",
        "SAT Cải thiện RCM, n<400 (23)",
        "SAT 0-Iter TO / Đa TP, n<400 (13)",
        "Pairwise OOM ở n≤361 (2)",
        "Order SAT Cải thiện RCM, n≥400 (4)",
        "Order+Seq/Prod Chạy trong 5GiB (12)",
        "Tất cả SAT chạm MEM_LIMIT 5GiB (14)",
    ]
    cat_pal = {
        cat_order[0]: PAL["green"],
        cat_order[1]: PAL["blue"],
        cat_order[2]: PAL["gold"],
        cat_order[3]: PAL["red"],
        cat_order[4]: PAL["teal"],
        cat_order[5]: PAL["purple"],
        cat_order[6]: PAL["gray"],
    }
    ax.axvline(400, color="#666666", ls=":", lw=1.0)
    ax.axvline(700, color=PAL["red"], ls="--", lw=1.0, alpha=0.75)
    ax.axvspan(400, 700, color="#e8f6f3", alpha=0.45, zorder=0)
    ax.axvspan(700, 1020, color="#fdedec", alpha=0.45, zorder=0)
    cns.scatterplot(
        data=map_df,
        x="n",
        y="PW_Clauses",
        hue="Nhóm",
        hue_order=[c for c in cat_order if c in set(map_df["Nhóm"])],
        palette=cat_pal,
        s=36,
        alpha=0.88,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xlim(15, 1025)
    ax.set_ylim(3e4, 1.5e11)
    ax.text(550, 1.6e5, "Order+Seq/Prod\nphá ngưỡng n=400\n(419 ≤ n ≤ 685)", ha="center", fontsize=7.2, color="#0d664b", fontweight="bold")
    ax.text(860, 1.6e5, "Biên RAM 5 GiB\ncủa O(n²)\n(n ≥ 715)", ha="center", fontsize=7.2, color="#9a2b1c", fontweight="bold")
    ax.set_xlabel("Số đỉnh $n$")
    ax.set_ylabel("Tổng mệnh đề Pairwise 1 bước (log)")
    ax.set_title("(b) Bản đồ thực nghiệm 72 ma trận & chuyển pha bộ nhớ", loc="left")
    ax.legend(loc="upper left", fontsize=6.4, ncol=1, title=None)

    # (c) Bottom full-width: Empirical 5 GiB survival breakdown on 30 Very Large matrices
    ax = fig.add_subplot(gs[1, :])
    vl_sat = tab_vl[tab_vl["Config"].isin(SAT_CONFIGS_ORDER)].copy()
    vl_sat["Label"] = vl_sat["Config"].map(DISPLAY_NAMES)
    long_vl = pd.concat([
        pd.DataFrame({
            "Cấu hình SAT": vl_sat["Label"],
            "Trạng thái (30 bài n≥400)": "Chạy thực trong 5 GiB (TIMEOUT / cải thiện RCM)",
            "Số bài": vl_sat["Ran_In_5GiB"],
        }),
        pd.DataFrame({
            "Cấu hình SAT": vl_sat["Label"],
            "Trạng thái (30 bài n≥400)": "Chạm trần 5 GiB (MEM_LIMIT)",
            "Số bài": vl_sat["MEM_LIMIT"],
        }),
    ], ignore_index=True)
    cns.barplot(
        data=long_vl,
        x="Cấu hình SAT",
        y="Số bài",
        hue="Trạng thái (30 bài n≥400)",
        order=vl_sat["Label"].tolist(),
        palette={
            "Chạy thực trong 5 GiB (TIMEOUT / cải thiện RCM)": PAL["green"],
            "Chạm trần 5 GiB (MEM_LIMIT)": PAL["red"],
        },
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=7.3)
    ax.set_ylim(0, 35)
    ax.set_xlabel("")
    ax.set_ylabel("Số ma trận (trên 30 bài n ≥ 400)")
    ax.tick_params(axis="x", rotation=28, labelsize=7.7)
    ax.set_title(
        "(c) Kiểm chứng thực nghiệm dưới trần RAM 5 GiB trên 30 ma trận Rất lớn (419 ≤ n ≤ 992): "
        "Order+Seq/Prod sống sót 12–15/30 bài, Pairwise sụp đổ 29–30/30 bài",
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, title=None)

    save_figure(fig, fig_dir, "fig4_scalability_memory_bottleneck", close=not show)
    return fig


# =============================================================================
# FIGURE 5 (RQ4): CROSS-PARADIGM COMPARISON ACROSS ALL 72 MATRICES
# =============================================================================

def plot_fig5_cross_paradigm(
    df: pd.DataFrame, tab5: pd.DataFrame, fig_dir: Path, show: bool = False
) -> plt.Figure:
    """Figure 5 (RQ4): SAT vs CP-SAT, CPLEX-CP, Gurobi, CPLEX-MIP on 72 matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.0))
    fig.subplots_adjust(hspace=0.40, wspace=0.30)

    # (a) Overall 72-instance performance (BeatRCM, MatchBest, OPT)
    ax = axes[0, 0]
    t5_idx = tab5.set_index("Config")
    y_order = [DISPLAY_NAMES[c] for c in CROSS_PARADIGM_CONFIGS]
    rows_a = []
    for cfg in CROSS_PARADIGM_CONFIGS:
        lbl = DISPLAY_NAMES[cfg]
        rows_a.append({"Hệ giải": lbl, "Chỉ số": "Cải thiện RCM", "Số bài": int(t5_idx.loc[cfg, "BeatRCM"])})
        rows_a.append({"Hệ giải": lbl, "Chỉ số": "Đạt Paper Best (Eff)", "Số bài": int(t5_idx.loc[cfg, "MatchBest"])})
        rows_a.append({"Hệ giải": lbl, "Chỉ số": "Chứng minh OPTIMAL", "Số bài": int(t5_idx.loc[cfg, "OPT"])})
    cns.barplot(
        data=pd.DataFrame(rows_a),
        x="Số bài",
        y="Hệ giải",
        hue="Chỉ số",
        order=y_order,
        palette={"Cải thiện RCM": PAL["gold"], "Đạt Paper Best (Eff)": PAL["blue"], "Chứng minh OPTIMAL": PAL["green"]},
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=7.2)
    ax.set_xlim(0, 76)
    ax.set_xlabel("Số lượng ma trận (trên đủ 72 ma trận)")
    ax.set_ylabel("")
    ax.set_title("(a) Hiệu năng tổng thể giữa các Hệ giải chính xác (72 bài)", loc="left")
    ax.legend(loc="lower right", fontsize=7.5, title=None)

    # (b) Mean Relative Gap (%) across ALL 4 size tiers (linear scale readable for all 4!)
    ax = axes[0, 1]
    tier_rows = []
    tier_short = {
        TIERS_EN[0]: "Nhỏ (10)",
        TIERS_EN[1]: "TB (21)",
        TIERS_EN[2]: "Lớn (11)",
        TIERS_EN[3]: "Rất lớn (30)",
    }
    for cfg in CROSS_PARADIGM_CONFIGS:
        g = df[df["Config"].eq(cfg)]
        for tier in TIERS_EN:
            val = float(g.loc[g["Size_Tier"].eq(tier), "RelGap_pct"].mean())
            tier_rows.append({
                "Hệ giải": SHORT_NAMES[cfg],
                "Phân khúc": tier_short[tier],
                "MeanRelGap (%)": val,
            })
    tier_df = pd.DataFrame(tier_rows)
    cns.barplot(
        data=tier_df,
        x="Hệ giải",
        y="MeanRelGap (%)",
        hue="Phân khúc",
        order=[SHORT_NAMES[c] for c in CROSS_PARADIGM_CONFIGS],
        palette={
            "Nhỏ (10)": PAL["green"],
            "TB (21)": PAL["sky"],
            "Lớn (11)": PAL["orange"],
            "Rất lớn (30)": PAL["red"],
        },
        ax=ax,
    )
    ax.set_ylim(0, 118)
    ax.set_xlabel("")
    ax.set_ylabel("Sai số tương đối TB MeanRelGap (%)")
    ax.tick_params(axis="x", labelsize=7.3)
    ax.set_title("(b) Sai số tương đối trung bình theo 4 dải kích thước", loc="left")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2, title=None)

    # (c) All 6 multi-component graphs (including bcsstk20 at n=485)
    ax = axes[1, 0]
    mc_insts = ["gent113", "lns_131", "bcsstk22", "mcca", "dwt_234", "bcsstk20"]
    mc_rows = []
    mc_xlabels = []
    for inst in mc_insts:
        g = df[df["Instance"].eq(inst)].set_index("Config")
        r0 = g.iloc[0]
        xl = f"{inst}\n(C={int(r0['Components'])})"
        mc_xlabels.append(xl)
        mc_rows.append({"Đồ thị": xl, "Hệ giải": "Paper Best", "EffBW": int(r0["Paper_Best"])})
        mc_rows.append({"Đồ thị": xl, "Hệ giải": "CPLEX-CP", "EffBW": int(g.loc["cplex-cp", "Eff_Bandwidth"])})
        mc_rows.append({"Đồ thị": xl, "Hệ giải": "Gurobi MIP", "EffBW": int(g.loc["gurobi", "Eff_Bandwidth"])})
        mc_rows.append({"Đồ thị": xl, "Hệ giải": "CP-SAT", "EffBW": int(g.loc["cp-sat", "Eff_Bandwidth"])})
        mc_rows.append({"Đồ thị": xl, "Hệ giải": "RCM / SAT-0It", "EffBW": int(r0["RCM_BW"])})
    cns.barplot(
        data=pd.DataFrame(mc_rows),
        x="Đồ thị",
        y="EffBW",
        hue="Hệ giải",
        order=mc_xlabels,
        palette={
            "Paper Best": "#2c3e50",
            "CPLEX-CP": PAL["green"],
            "Gurobi MIP": PAL["blue"],
            "CP-SAT": PAL["orange"],
            "RCM / SAT-0It": PAL["lightgray"],
        },
        ax=ax,
    )
    ax.set_ylim(0, 74)
    ax.set_xlabel("")
    ax.set_ylabel("Băng thông hữu hiệu (EffBW)")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title("(c) 6 đồ thị đa thành phần liên thông (hiệu ứng watchdog)", loc="left")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, title=None)

    # (d) 8 hard Large & Very Large matrices normalized by Paper_Best (ratio >= 1.0)
    ax = axes[1, 1]
    hard_insts = ["arc130", "bcsstk04", "fs_183_1", "ash292", "dwt_361", "bcsstm07", "fs_541_1", "fs_680_1"]
    hard_rows = []
    for inst in hard_insts:
        g = df[df["Instance"].eq(inst)].set_index("Config")
        pb = float(g.iloc[0]["Paper_Best"])
        ord_best = float(g.loc[[c for c in g.index if c.startswith("order-")], "Eff_Bandwidth"].min())
        hard_rows.append({"Ma trận": inst, "Hệ giải": "Best Order SAT", "Tỉ lệ / Best": ord_best / pb})
        hard_rows.append({"Ma trận": inst, "Hệ giải": "CPLEX-CP", "Tỉ lệ / Best": float(g.loc["cplex-cp", "Eff_Bandwidth"]) / pb})
        hard_rows.append({"Ma trận": inst, "Hệ giải": "CP-SAT", "Tỉ lệ / Best": float(g.loc["cp-sat", "Eff_Bandwidth"]) / pb})
        hard_rows.append({"Ma trận": inst, "Hệ giải": "Gurobi", "Tỉ lệ / Best": float(g.loc["gurobi", "Eff_Bandwidth"]) / pb})
        hard_rows.append({"Ma trận": inst, "Hệ giải": "CPLEX-MIP", "Tỉ lệ / Best": float(g.loc["cplex-mip", "Eff_Bandwidth"]) / pb})
    cns.barplot(
        data=pd.DataFrame(hard_rows),
        x="Ma trận",
        y="Tỉ lệ / Best",
        hue="Hệ giải",
        order=hard_insts,
        palette={
            "Best Order SAT": PAL["red"],
            "CPLEX-CP": PAL["green"],
            "CP-SAT": PAL["blue"],
            "Gurobi": PAL["orange"],
            "CPLEX-MIP": PAL["lightgray"],
        },
        ax=ax,
    )
    ax.axhline(1.0, color="#222222", ls="--", lw=1.1, label="Ngưỡng Paper Best (1,0×)")
    ax.annotate("Ord=47\n< CPX=52", xy=(5 - 0.32, 47 / 45), xytext=(4.45, 2.02),
                fontsize=6.9, color=PAL["red"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=0.85))
    ax.annotate("CPX=270*\n(OPT)", xy=(6 - 0.16, 1.0), xytext=(5.55, 2.30),
                fontsize=6.9, color=PAL["green"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.85))
    ax.annotate("CP-SAT=17*\n(OPT)", xy=(7, 1.0), xytext=(6.45, 1.98),
                fontsize=6.9, color=PAL["blue"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.85))
    ax.set_ylim(0, 3.05)
    ax.set_xlabel("")
    ax.set_ylabel("Tỉ số EffBW / Paper_Best (1,0× = tối ưu)")
    ax.tick_params(axis="x", rotation=22, labelsize=7.6)
    ax.set_title("(d) Đối chiếu 8 bài khó (n ≥ 130 tới n = 680)", loc="left")
    ax.legend(loc="upper left", fontsize=6.5, ncol=3, title=None)

    save_figure(fig, fig_dir, "fig5_cross_paradigm_comparison", close=not show)
    return fig


# =============================================================================
# FIGURE 6 (SYNTHESIS 4.6): CACTUS (72), ERROR COVERAGE (72), 72-MATRIX HEATMAP
# =============================================================================

def plot_fig6_synthesis(df: pd.DataFrame, fig_dir: Path, show: bool = False) -> plt.Figure:
    """Figure 6 (Synthesis): Cactus (72), Error-coverage profile (72), & 72-matrix heatmap."""
    fig = cns.figure(width=12.6, height=11.4, unit="in")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.15, 1.15], height_ratios=[1.0, 1.05], wspace=0.34, hspace=0.28)

    # (a) OPTIMAL Cactus plot across ALL 72 instances
    ax_c = fig.add_subplot(gs[0, 0])
    cactus_specs = [
        ("cp-sat", "OR-Tools CP-SAT", PAL["blue"], "-"),
        ("cplex-cp", "CPLEX-CP", PAL["green"], "-"),
        ("order-iter/sequential", "Order-Iter (Seq)", PAL["orange"], "-"),
        ("order-iter/product", "Order-Iter (Prod)", PAL["purple"], "--"),
        ("pairwise-iter/pairwise", "PW-Iter (PW)", PAL["red"], "-."),
        ("gurobi", "Gurobi MIP", PAL["brown"], ":"),
        ("cplex-mip", "CPLEX-MIP", PAL["gray"], ":"),
    ]
    cactus_rows = []
    for cfg, lbl, _, _ in cactus_specs:
        times = np.sort(
            df.loc[df["Config"].eq(cfg) & df["Is_Optimal"] & df["Runtime_s"].le(605), "Runtime_s"].to_numpy()
        )
        n_opt = len(times)
        tag = f"{lbl} ({n_opt})"
        xs = np.r_[0.0, times, 600.0]
        ys = np.r_[0, np.arange(1, n_opt + 1), n_opt]
        for x_val, y_val in zip(xs, ys):
            cactus_rows.append({"Time": x_val, "Solved": y_val, "Series": tag, "_cfg": cfg})
    cac_df = pd.DataFrame(cactus_rows)
    pal_cac = {}
    for cfg, lbl, col, _ in cactus_specs:
        n_opt = int(df.loc[df["Config"].eq(cfg), "Is_Optimal"].sum())
        pal_cac[f"{lbl} ({n_opt})"] = col
    cns.lineplot(
        data=cac_df,
        x="Time",
        y="Solved",
        hue="Series",
        palette=pal_cac,
        drawstyle="steps-post",
        estimator=None,
        errorbar=None,
        lw=1.7,
        ax=ax_c,
    )
    ax_c.set_xlim(0, 605)
    ax_c.set_ylim(0, 13.5)
    ax_c.set_xlabel("Thời gian giải (giây)")
    ax_c.set_ylabel("Số bài chứng minh OPTIMAL (trên 72)")
    ax_c.set_title("(a) Đường cong Cactus (72 ma trận)", loc="left")
    ax_c.legend(loc="upper left", fontsize=6.9, title=None)

    # (b) Error-coverage profile across ALL 72 matrices (tau = EffBW - Paper_Best)
    ax_p = fig.add_subplot(gs[1, 0])
    taus = np.arange(0, 61, 1)
    prof_specs = [
        ("cplex-cp", "CPLEX-CP", PAL["green"]),
        ("gurobi", "Gurobi MIP", PAL["blue"]),
        ("cp-sat", "OR-Tools CP-SAT", PAL["orange"]),
        ("order-iter/sequential", "Order-Iter (Seq)", PAL["red"]),
        ("order-inc/pairwise", "Order-Inc (PW)", PAL["purple"]),
        ("cplex-mip", "CPLEX-MIP", PAL["brown"]),
    ]
    prof_rows = []
    for cfg, lbl, _ in prof_specs:
        gaps = df.loc[df["Config"].eq(cfg), "EffGap"].to_numpy()
        for tau in taus:
            prof_rows.append({"tau": tau, "Pct": 100.0 * np.mean(gaps <= tau), "Hệ giải": lbl})
    # Add RCM baseline
    rcm_gaps = (df.drop_duplicates("Instance")["RCM_BW"] - df.drop_duplicates("Instance")["Paper_Best"]).to_numpy()
    for tau in taus:
        prof_rows.append({"tau": tau, "Pct": 100.0 * np.mean(rcm_gaps <= tau), "Hệ giải": "Khởi tạo RCM"})
    prof_pal = {lbl: col for _, lbl, col in prof_specs}
    prof_pal["Khởi tạo RCM"] = "#555555"
    cns.lineplot(
        data=pd.DataFrame(prof_rows),
        x="tau",
        y="Pct",
        hue="Hệ giải",
        palette=prof_pal,
        estimator=None,
        errorbar=None,
        lw=1.6,
        ax=ax_p,
    )
    ax_p.set_xlim(0, 60)
    ax_p.set_ylim(0, 102)
    ax_p.set_xlabel("Ngưỡng sai số $\\tau = \\mathrm{EffBW} - P_{\\mathrm{Best}}$")
    ax_p.set_ylabel("Tỉ lệ bài đạt gap $\\leq \\tau$ (% trên 72 bài)")
    ax_p.set_title("(b) Hồ sơ bao phủ sai số (72 ma trận)", loc="left")
    ax_p.legend(loc="lower right", fontsize=7.0, title=None)

    # (c) & (d): Full 72-instance gap heatmap split cleanly into 2 side-by-side columns:
    # Column 1: 42 instances (n < 400); Column 2: 30 instances (n >= 400)
    hm_cols = CROSS_PARADIGM_CONFIGS
    col_labels = [SHORT_NAMES[c].replace("\n", "\n") for c in hm_cols]
    inst_meta = df.drop_duplicates("Instance").sort_values(["n", "Instance"])
    inst_lt = inst_meta[inst_meta["n"].lt(400)]["Instance"].tolist()
    inst_ge = inst_meta[inst_meta["n"].ge(400)]["Instance"].tolist()

    cmap = plt.get_cmap("YlOrRd").copy()

    def draw_heatmap_panel(ax, inst_list, vmax, panel_title):
        mat = np.zeros((len(inst_list), len(hm_cols)), dtype=float)
        ann = [["" for _ in hm_cols] for _ in inst_list]
        y_ticks = []
        for i, inst in enumerate(inst_list):
            g = df[df["Instance"].eq(inst)].set_index("Config")
            r0 = g.iloc[0]
            mc_tag = " [C]" if int(r0["Components"]) > 1 else ""
            y_ticks.append(f"{inst} ({int(r0['n'])}){mc_tag}")
            for j, cfg in enumerate(hm_cols):
                st = g.loc[cfg, "Status"]
                gap = int(g.loc[cfg, "EffGap"])
                mat[i, j] = min(gap, vmax)
                if st == "OPTIMAL":
                    ann[i][j] = f"{gap}*"
                elif st == "ERROR":
                    ann[i][j] = "OOM"
                elif st == "MEM_LIMIT":
                    ann[i][j] = f"M"
                else:
                    ann[i][j] = f"{gap}"
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        for i in range(len(inst_list)):
            for j in range(len(hm_cols)):
                txt = ann[i][j]
                val = mat[i, j]
                txt_color = "white" if val > vmax * 0.62 else "#111111"
                if txt == "OOM":
                    txt_color = "#8b0000" if val <= vmax * 0.62 else "white"
                elif txt == "M":
                    txt_color = "#1b3b5f" if val <= vmax * 0.62 else "#e8f8f5"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=6.0 if len(inst_list) > 35 else 6.5,
                    fontweight="bold" if ("*" in txt or txt in ("OOM", "M")) else "normal",
                    color=txt_color,
                )
        ax.set_xticks(range(len(hm_cols)))
        ax.set_xticklabels(col_labels, rotation=42, ha="right", fontsize=7.0)
        ax.set_yticks(range(len(inst_list)))
        ax.set_yticklabels(y_ticks, fontsize=6.4 if len(inst_list) > 35 else 7.0)
        ax.set_title(panel_title, loc="left", fontsize=9.2)
        ax.grid(False)
        return im

    ax_h1 = fig.add_subplot(gs[:, 1])
    im1 = draw_heatmap_panel(ax_h1, inst_lt, vmax=30, panel_title="(c) Sai số 42 ma trận n < 400 (cắt ngưỡng 30)")
    cbar1 = fig.colorbar(im1, ax=ax_h1, orientation="horizontal", pad=0.075, fraction=0.025)
    cbar1.set_label("Gap (n < 400; * = OPT, OOM = MemoryError)", fontsize=7.2)
    cbar1.ax.tick_params(labelsize=7)

    ax_h2 = fig.add_subplot(gs[:, 2])
    im2 = draw_heatmap_panel(ax_h2, inst_ge, vmax=120, panel_title="(d) Sai số 30 ma trận n ≥ 400 (cắt ngưỡng 120)")
    cbar2 = fig.colorbar(im2, ax=ax_h2, orientation="horizontal", pad=0.075, fraction=0.025)
    cbar2.set_label("Gap (n ≥ 400; * = OPT, M = MEM_LIMIT 5 GiB)", fontsize=7.2)
    cbar2.ax.tick_params(labelsize=7)

    save_figure(fig, fig_dir, "fig6_coverage_heatmap_cactus", close=not show)
    return fig


# =============================================================================
# MASTER ORCHESTRATOR
# =============================================================================

def generate_all_artifacts(
    csv_path: Path = ROOT / "results/results.csv",
    ablation_csv: Path = ROOT / "results/ablation_amo.csv",
    output_dir: Path = ROOT / "reports/experiments",
    show: bool = False,
    render_figures: bool = True,
) -> Dict[str, object]:
    """Generate all RQ1--RQ4 cnsplots figures, CSV/LaTeX tables, and findings."""
    configure_cns_style()
    df = load_results_df(csv_path)
    ablation_df = build_table3_pores1_ablation(ablation_csv)

    fig_dir = output_dir / "figures"
    tab_dir = output_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate all verified tables
    tab2 = build_table2_cnf_sizes(df)
    tab4 = build_table4_sat_configs(df)
    tab5 = build_table5_cross_paradigm(df)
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
    if not ablation_df.empty:
        save_table(ablation_df, tab_dir, "tab03_pores1_5amo")
    save_table(tab4, tab_dir, "tab04_sat_12_configs_72")
    save_table(tab5, tab_dir, "tab05_cross_paradigm_72")
    save_table(tab6, tab_dir, "tab06_representative_instances")
    save_table(tab_vl, tab_dir, "tab07_very_large_30_summary")
    save_table(tab_h2h, tab_dir, "tab08_sat_head_to_head")
    save_table(tab_app, tab_dir, "tab09_full_72_appendix")

    # 2. Generate all 6 publication cnsplots figures (unless already rendered by notebook)
    if render_figures:
        plot_fig1_bmp_principle(fig_dir, show=show)
        plot_fig2_formula_scaling(df, ablation_df, fig_dir, show=show)
        plot_fig3_sat_variants(df, tab4, fig_dir, show=show)
        plot_fig4_scalability_memory(df, tab_vl, fig_dir, show=show)
        plot_fig5_cross_paradigm(df, tab5, fig_dir, show=show)
        plot_fig6_synthesis(df, fig_dir, show=show)

    captions = {
        "fig1_bmp_principle": "Minh họa nguyên lý gán nhãn tuyến tính của bài toán BMP và nén băng thông trên ma trận thực tế will57.",
        "fig2_formula_scaling": "RQ1: Khảo sát kích thước công thức CNF trên phổ 30 <= n <= 992 (72 ma trận) và nghịch lý 5-AMO trên pores_1.",
        "fig3_sat_variants_comparison": "RQ2: Đối sánh hiệu năng 12 cấu hình SAT trên trọn bộ 72 ma trận Harwell-Boeing.",
        "fig4_scalability_memory_bottleneck": "RQ3: Tích lũy mệnh đề Incremental vs Iterative, bản đồ thực nghiệm 72 ma trận và tỷ lệ sống sót dưới trần RAM 5 GiB trên 30 bài n >= 400.",
        "fig5_cross_paradigm_comparison": "RQ4: Đối chiếu liên trường phái giữa 4 hệ giải CP/ILP và 4 đại diện SAT trên đủ 72 ma trận qua 4 dải kích thước và 6 đồ thị đa thành phần.",
        "fig6_coverage_heatmap_cactus": "Tổng hợp hiệu năng 72 ma trận: đường cong Cactus chứng minh OPTIMAL, hồ sơ bao phủ sai số và ma trận nhiệt toàn cảnh.",
    }
    captions_md = "# Danh mục hình cnsplots (72 ma trận Harwell-Boeing)\n\n" + "\n\n".join(
        f"## {name}\n\n{cap}\n\n[PNG](figures/{name}.png) · [PDF](figures/{name}.pdf)"
        for name, cap in captions.items()
    )
    (output_dir / "figure_captions.md").write_text(captions_md + "\n", encoding="utf-8")

    # 3. Auto-generated findings summary & manifest
    t5_idx = tab5.set_index("Config")
    t4_idx = tab4.set_index("Config")
    best_sat = t4_idx["MeanEffGap"].idxmin()
    findings = f"""# Tóm tắt kết quả thực nghiệm BMP (72 ma trận Harwell-Boeing)

- **Phạm vi thống nhất:** {int(df['Instance'].nunique())} ma trận (31 Bảng 6 + 41 Bảng 7, $30 \\le n \\le 992$) × 16 cấu hình = **{len(df)} lượt chạy đơn luồng 600s**.
- **Trạng thái toàn cục:** `{int(status_counts['OPTIMAL'])}` `OPTIMAL`, `{int(status_counts['TIMEOUT'])}` `TIMEOUT`, `{int(status_counts['MEM_LIMIT'])}` `MEM_LIMIT` (trần 5 GiB cho SAT ở $n \\ge 400$), `{int(status_counts['ERROR'])}` `ERROR` (`MemoryError` của nhánh `Pairwise` ở `gre_343`, `dwt_361`).
- **RQ1 (CNF & 5-AMO):** Trên `dwt_992` ($n=992, m=7\\,876$), `Order + 2-Product` nén công thức xuống `39,89M` mệnh đề so với `8,18B` của `Pairwise + Pairwise` (**205,1×**), còn trên `pores_1`, `pairwise` AMO vẫn nhanh nhất (`16,40 s` vs `38,59 s` của `product` và `49,15 s` của `binary`).
- **RQ2 (Nội bộ 12 SAT):** `Order` thắng đối đầu `Pairwise` **`50–9`** (Iterative) và **`34–14`** (Incremental) trên 216 cặp mỗi chế độ. `{best_sat}` dẫn đầu họ SAT trên đủ 72 bài (`BeatRCM = {int(t4_idx.loc[best_sat, 'BeatRCM'])}/72`, `MeanEffGap = {t4_idx.loc[best_sat, 'MeanEffGap']:.2f}`, `OptTime = {t4_idx.loc[best_sat, 'OptTime_s']:.2f} s`, `MaxIter = {int(t4_idx.loc[best_sat, 'MaxIter'])}`).
- **RQ3 (Bộ nhớ & mở rộng):** Trên 30 ma trận Rất lớn ($n \\ge 400$) dưới trần 5 GiB, `Pairwise` chạm `MEM_LIMIT` 29–30/30 bài, trong khi `Order + sequential/product` chạy thực được **12–15/30 bài** (tới $n = 685$ và 3 bài `bp_*` ở `order-inc/product`), cải thiện RCM trên 4 ma trận lớn (`bcsstk06`, `bcsstm07`, `494_bus`, `fs_541_1`).
- **RQ4 (Liên trường phái):**
  - `OR-Tools CP-SAT`: dẫn đầu chứng minh tối ưu với **`{int(t5_idx.loc['cp-sat', 'OPT'])}/72` `OPTIMAL`** (gồm cả `dwt_310` và `fs_680_1` tại $n=680$).
  - `IBM CPLEX-CP`: thống trị chất lượng cận trên với **`{int(t5_idx.loc['cplex-cp', 'BeatRCM'])}/72` cải thiện RCM**, **`{int(t5_idx.loc['cplex-cp', 'MatchBest'])}/72` đạt `Paper_Best`**, **`{int(t5_idx.loc['cplex-cp', 'OPT'])}/72` `OPTIMAL`** (gồm `fs_541_1` trong `33,08 s`) và `MeanEffGap = {t5_idx.loc['cplex-cp', 'MeanEffGap']:.2f}`.
  - `Gurobi MIP`: **`{int(t5_idx.loc['gurobi', 'BeatRCM'])}/72`** cải thiện RCM, `MeanEffGap = {t5_idx.loc['gurobi', 'MeanEffGap']:.2f}`, vượt xa `CPLEX-MIP` (`{int(t5_idx.loc['cplex-mip', 'BeatRCM'])}/72`, `MeanEffGap = {t5_idx.loc['cplex-mip', 'MeanEffGap']:.2f}`).
  - `Order SAT`: cạnh tranh trực tiếp và thậm chí vượt `CPLEX-CP` trên `bcsstm07` ($n=420$: `BW = 47` vs `52`), hòa `CPLEX-CP` trên `dwt_361` (`17`) và `bcsstk06` (`47`).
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
        f"[Visualizer] Generated {len(captions)} cnsplots figures (PNG+PDF) and "
        f"{len(manifest['tables'])} CSV/LaTeX tables in {output_dir}"
    )
    return {
        "df": df,
        "checks": checks,
        "tab2": tab2,
        "tab3": ablation_df,
        "tab4": tab4,
        "tab5": tab5,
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
        ablation_csv=ROOT / "results/ablation_amo.csv",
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
        "--ablation",
        type=Path,
        default=ROOT / "results/ablation_amo.csv",
        help="Path to 5-AMO ablation CSV (default: results/ablation_amo.csv).",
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
        ablation_csv=args.ablation,
        output_dir=args.output,
        show=False,
    )


if __name__ == "__main__":
    main()
