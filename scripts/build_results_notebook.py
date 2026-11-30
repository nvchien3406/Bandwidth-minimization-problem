"""Build the unified 72-instance BMP experimental analysis notebook (cnsplots).

The generated notebook (`notebooks/BMP_Experimental_Results.ipynb`) reads
`results/results.csv` (72 Harwell-Boeing instances x 16 configurations = 1,152
runs), validates all numerical & logical invariants, invokes `src.visualizer`
(powered by `cnsplots`) to render all 5 English publication figures and
CSV/LaTeX tables aligned with RQ1--RQ3, and embeds every figure & finding inline.
"""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(source: str):
    cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))


def code(source: str):
    cells.append(nbf.v4.new_code_cell(dedent(source).strip()))


md(r"""
# BMP — Full 72 Harwell–Boeing Experimental Analysis (RQ1–RQ3)

- **Single source of truth:** `results/results.csv` (`72` Harwell–Boeing matrices across Tables 6 & 7, $30 \le n \le 992$, `16` configurations = `1,152` single-threaded `600s` runs).
- **Visualization stack:** `cnsplots` via `src/visualizer.py`, exporting 300-dpi PNG, vector PDF, and SVG into `reports/experiments/figures/`.
- **Structure aligned with RQ1–RQ3:**
  - **Figure 1:** Fixed 6-vertex/8-edge BMP linear labeling principle & `will57` sparsity bands.
  - **RQ1 (`fig_rq1_cnf_speed`):** 1-step CNF formula scaling across 3 AMO encodings ($30 \le n \le 992$) and size–speed runtime crossover across 4 `OPTIMAL` small matrices (`order-inc` & `order-iter`).
  - **RQ2 (`fig_rq2_memory_5gib`):** `Incremental` vs `Iterative` clause accumulation, 5 GiB within-limit execution vs. `MEM_LIMIT` across 30 Very Large matrices ($n \ge 400$), and 32-instance status boundary map ($343 \le n \le 992$).
  - **RQ3 (`fig_rq3_sat_iter_vs_inc`, `fig_rq3_best_sat_vs_cpilp`):** Intra-SAT head-to-head `EffBW` comparison (`Iterative` vs. `Incremental` across 12 SAT configs) and cross-paradigm OPT cactus curve comparing `Order-Iter (Seq)` against 4 CP/ILP baselines (`OR-Tools CP-SAT`, `CPLEX-CP`, `Gurobi MIP`, `CPLEX-MIP`).
""")

code(r"""
from pathlib import Path
import json
import sys

import cnsplots as cns
import matplotlib
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = next(
    (p for p in [Path.cwd(), *Path.cwd().parents] if (p / "results" / "results.csv").is_file()),
    None,
)
if ROOT is None:
    raise FileNotFoundError("Open the notebook from the BMP repository root or notebooks/.")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import visualizer as viz

INPUT = ROOT / "results" / "results.csv"
OUT = ROOT / "reports" / "experiments"
FIG = OUT / "figures"

artifacts = viz.generate_all_artifacts(
    csv_path=INPUT,
    output_dir=OUT,
    show=False,
)
df = artifacts["df"]
print(f"cnsplots {cns.__version__} | matplotlib {matplotlib.__version__}")
""")

md(r"""
## 1. Data Integrity Checks Across the 72 × 16 = 1,152 Run Grid

Every numerical and logical invariant is verified programmatically:
- Complete `72` matrices × `16` configurations = `1,152` unique runs with no duplicates or missing configs.
- Valid terminal statuses: `OPTIMAL`, `TIMEOUT`, `MEM_LIMIT`, `ERROR`. Missing `Bandwidth` values are never zero-filled and `TIMEOUT` is never promoted to `OPTIMAL`.
- Every recorded valid `Bandwidth` satisfies `Paper_LB <= Bandwidth <= RCM_BW <= n - 1`.
""")

code(r"""
assert len(df) == 1152 and df["Instance"].nunique() == 72, "Unexpected 72 x 16 grid shape"
assert df.groupby("Instance")["Config"].nunique().eq(16).all(), "Missing config on at least one matrix"
assert not df.duplicated(["Instance", "Config"]).any(), "Duplicate (Instance, Config) rows detected"
assert df["Status"].isin(["OPTIMAL", "TIMEOUT", "MEM_LIMIT", "ERROR"]).all(), "Unexpected solver status"
assert df["Timeout_s"].eq(600).all(), "All timeouts must equal 600s"

has_bw = df[df["Has_BW"]]
assert has_bw["Bandwidth"].mod(1).eq(0).all(), "Bandwidth must be integer-valued"
assert (has_bw["Bandwidth"] >= has_bw["Paper_LB"]).all(), "Bandwidth < Paper_LB violation"
assert (has_bw["Bandwidth"] <= has_bw["RCM_BW"]).all(), "Bandwidth > RCM_BW violation"
assert (has_bw["Bandwidth"] < has_bw["n"]).all(), "Bandwidth >= n violation"
assert df.loc[df["Is_Optimal"], "Has_BW"].all(), "OPTIMAL run missing Bandwidth"

instances = df.drop_duplicates("Instance").sort_values(["n", "Instance"]).reset_index(drop=True)
tier_summary = instances.groupby("Size_Tier", observed=True).agg(
    Instances=("Instance", "size"),
    n_min=("n", "min"),
    n_max=("n", "max"),
    m_min=("m", "min"),
    m_max=("m", "max"),
    Multi_Comp=("Components", lambda s: int(s.gt(1).sum())),
).reset_index()

display(artifacts["checks"])
display(tier_summary)
print("PASS: Verified 72 x 16 = 1,152 runs with zero bound violations.")
""")

md(r"""
## 2. BMP Principle & `will57` Sparsity Compression (Figure 1)
""")

code(r"""
display(Image(filename=str(FIG / "fig1_bmp_principle.png"), width=980))
""")

md(r"""
## 3. RQ1 — CNF Formula Scaling ($30 \le n \le 992$) & 3-AMO Speed Crossover (Figure 2)
""")

code(r"""
display(artifacts["tab2"])
display(artifacts["tab3"])
display(Image(filename=str(FIG / "fig_rq1_cnf_speed.png"), width=980))
""")

md(r"""
## 4. RQ2 — Clause Accumulation, 5 GiB Ceiling & Status Boundary Map (Figure 3)
""")

code(r"""
display(artifacts["tab_vl"])
display(Image(filename=str(FIG / "fig_rq2_memory_5gib.png"), width=980))
""")

md(r"""
## 5. RQ3 — Intra-SAT Iter vs Inc & Cross-Paradigm Cactus Curve (Figures 4–5)
""")

code(r"""
display(artifacts["tab_all16"])
display(Image(filename=str(FIG / "fig_rq3_sat_iter_vs_inc.png"), width=980))
display(Image(filename=str(FIG / "fig_rq3_best_sat_vs_cpilp.png"), width=860))
display(Markdown((OUT / "experimental_findings.md").read_text(encoding="utf-8")))
print(json.dumps(artifacts["manifest"], indent=2, ensure_ascii=False))
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}
nbf.validate(notebook)
destination = ROOT / "notebooks" / "BMP_Experimental_Results.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, destination)
print(f"Built notebook: {destination}")
