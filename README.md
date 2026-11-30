# Exact Bandwidth Minimization Problem (BMP): SAT vs. CP and ILP

**Authors:** Nguyen Van Bao, Nguyen Van Chien, Nguyen Cong Danh  
*Faculty of Information Technology, University of Engineering and Technology, Vietnam National University, Hanoi (VNU-UET)*

This repository contains the solver implementations, benchmark dataset, unified experimental results, and reproducible analysis/visualization pipeline for our study comparing Boolean Satisfiability (**SAT**) encodings against Constraint Programming (**CP**) and Integer Linear Programming (**ILP**) on the exact **Graph Bandwidth Minimization Problem (BMP)**.

---

## 1. Overview

Given a simple undirected graph $G = (V, E)$ with $n = |V|$ vertices and $m = |E|$ edges, BMP seeks a linear bijection $f: V \to \{1, \dots, n\}$ minimizing the maximum edge span $\max_{\{u,v\} \in E} |f(u) - f(v)|$.

### Implemented Solvers & Encodings
* **Exact SAT Encodings (`src/solvers.py`, `src/cardinality.py`, PySAT `Cadical153`):**
  * **Bandwidth constraints:** Direct **Pairwise Encoding** ($\Theta(m n^2)$ clauses) and threshold-based **Order Encoding** ($\Theta(m n)$ clauses via order variables $G_{u,i} \iff f(u) \ge i$).
  * **At-Most-One (AMO) encodings:** All 5 classical encodings implemented (`pairwise`, `binary`, `sequential`, `commander`, `product`), with 3 representative choices (`pairwise`, `sequential`, `product`) evaluated across the full 72-instance benchmark.
  * **Search protocols:** **Iterative SAT** (fresh solver instance per bound $k$) and **Incremental SAT** (persistent solver with activation literals $a_k \to C$ and learned-clause reuse), paired with Reverse Cuthill–McKee (**RCM**) upper-bound initialization, reference lower bounds (`LB`), and connected-component decomposition (`src/graph.py`).
* **Exact CP & ILP Baselines (`src/baselines.py`):**
  * **Google OR-Tools CP-SAT** (`cp-sat`)
  * **IBM ILOG CPLEX CP Optimizer** (`cplex-cp`)
  * **Gurobi Optimizer MIP** (`gurobi`)
  * **IBM ILOG CPLEX MIP** (`cplex-mip`)

All 4 baselines share the same `[LB, UB_RCM]` objective bounds and RCM warm-start solution.

---

## 2. Repository Structure

```text
Bandwidth-minimization-problem/
├── data/                         # 72 Harwell-Boeing sparse matrices (.mtx, 30 <= n <= 992)
├── src/
│   ├── graph.py                  # Matrix Market loader, RCM heuristic, component decomposition, verifier
│   ├── cardinality.py            # ALO/AMO encodings (pairwise, binary, sequential, commander, product)
│   ├── solvers.py                # 4 exact SAT solvers (Pairwise/Order x Iterative/Incremental)
│   ├── baselines.py              # OR-Tools CP-SAT, CPLEX-CP, Gurobi MIP, CPLEX-MIP wrappers
│   ├── visualizer.py             # Publication figures (cnsplots) and LaTeX/CSV table builders
│   ├── benchmark_store.py        # SQLite checkpoint & CSV persistence helpers
│   ├── windows_memory_job.py     # Windows Job Object 5 GiB process memory guard (n >= 400)
│   └── downloader.py             # NIST Matrix Market downloader
├── results/
│   └── results.csv               # Unified 72 x 16 = 1,152 single-threaded 600s benchmark runs
├── reports/experiments/
│   ├── figures/                  # 5 publication figures (PNG 300 dpi, vector PDF, SVG)
│   ├── tables/                   # 12 verified summary and per-instance tables (CSV & LaTeX)
│   ├── figure_captions.md        # Figure descriptions aligned with RQ1--RQ3
│   ├── experimental_findings.md  # Quantitative findings summary
│   └── analysis_manifest.json    # Reproducibility manifest (SHA-256 & package versions)
├── notebooks/
│   └── BMP_Experimental_Results.ipynb  # Full reproducible verification & plotting notebook
├── scripts/
│   ├── build_results_notebook.py # Regenerate the Jupyter analysis notebook
│   └── run_analysis_notebook.py  # Execute notebook checks headlessly
├── tests/                        # Unit, solver, baseline, resume, and watchdog tests
├── solve.py                      # Single-instance CLI solver with mathematical solution verification
├── run_benchmarks.py             # Full SAT benchmark runner
├── run_baselines.py              # CPLEX-CP, CPLEX-MIP, and Gurobi MIP runner
├── run_cpsat.py                  # OR-Tools CP-SAT runner
├── run_ablation.py               # AMO encoding ablation runner
├── merge_results.py              # Merge and validate raw benchmark outputs into results/results.csv
├── generate_figures.py           # Generate all 5 English publication figures and 12 tables
├── view_results.py               # Quick terminal summary viewer
├── requirements.txt              # Core solver & baseline dependencies
└── requirements-analysis.txt     # Visualization & notebook dependencies (cnsplots 0.8.0)
```

---

## 3. Installation

Create a Python 3.10+ virtual environment and install dependencies:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-analysis.txt
```

> **Note:** Running `generate_figures.py` and the SAT/CP-SAT solvers (`python-sat`, `ortools`, `cnsplots`) only requires open-source packages. Running `cplex-cp`, `cplex-mip`, or `gurobi` requires local IBM ILOG CPLEX Optimization Studio and/or Gurobi licenses.

---

## 4. Quick Start & Reproducibility

### Solve a Single Instance
Run `Order + Iterative SAT` with `Sequential Counter` AMO on `will57` (`n = 57, m = 127`) and verify the optimal permutation mathematically:

```bash
python solve.py -i data/will57.mtx -s order-iter --amo sequential --timeout 600
```

Available `--solver` choices: `order-inc`, `order-iter`, `pairwise-inc`, `pairwise-iter`, `cp-sat`, `cplex-cp`, `gurobi`, `cplex-mip`, `all`.  
Available `--amo` choices: `pairwise`, `sequential`, `binary`, `commander`, `product`.

### Regenerate All Figures and Tables
Reproduce all 5 English publication figures (`.png`, `.pdf`, `.svg`) and 12 `.csv`/`.tex` tables directly from `results/results.csv`:

```bash
python generate_figures.py
```

To re-render a specific figure only:

```bash
python generate_figures.py --figures fig_rq1_cnf_speed fig_rq3_sat_iter_vs_inc
```

To rebuild the analysis notebook:

```bash
python scripts/build_results_notebook.py
```

---

## 5. Summary of Experimental Results (72 Harwell–Boeing Matrices)

All 16 configurations (12 SAT variants + 4 CP/ILP baselines) were evaluated single-threaded (`threads = 1`, `Tmax = 600 s`) across **72 Harwell–Boeing matrices** ($30 \le n \le 992$, comprising 31 Table 6 instances and 41 Table 7 instances from Torres-Jimenez et al. [2015]), with a `5 GiB` process memory limit applied to SAT runs on very large instances ($n \ge 400$).

### Highlighted Solvers (`reports/experiments/tables/tab_all16_configs_72.csv`)

| Solver / Configuration | OPT | TO | MEM/OOM | BeatRCM | MeanGap | OptTime (s) |
|---|---:|---:|---:|---:|---:|---:|
| `order-iter/sequential` (Best SAT) | 4 | 50 | 18 | 28/72 | 48.12 | **33.31** |
| `OR-Tools CP-SAT` | **12** | 60 | 0 | 36/72 | 47.15 | 94.48 |
| `IBM CPLEX-CP` | 6 | 66 | 0 | **66/72** | **18.82** | 270.89 |
| `Gurobi MIP` | 3 | 69 | 0 | 45/72 | 41.17 | 104.53 |
| `IBM CPLEX-MIP` | 1 | 71 | 0 | 22/72 | 49.26 | 70.30 |

### Publication Figures (`reports/experiments/figures/`)
1. `fig1_bmp_principle`: Fixed 6-vertex / 8-edge linear labeling example and `will57` sparsity bands (Original, RCM Heuristic, and SAT Optimal $B^* = 6$).
2. `fig_rq1_cnf_speed` (RQ1): 1-step CNF clause scaling across 3 AMO encodings ($30 \le n \le 992$) and runtime crossover across 4 small `OPTIMAL` instances (`order-inc` and `order-iter`).
3. `fig_rq2_memory_5gib` (RQ2): `Incremental` vs. `Iterative` clause accumulation (`Order + 2-Product`), within-5 GiB execution vs. `MEM_LIMIT` on 30 very large matrices ($n \ge 400$), and 32-instance status boundary map ($343 \le n \le 992$).
4. `fig_rq3_sat_iter_vs_inc` (RQ3 Intra-SAT): Head-to-head strict `EffBW` wins (`Iterative` vs. `Incremental` across 6 Encoding–AMO pairs: `30–15` on `Order`, `23–20` on `Pairwise`, `53–35` overall) and `OPT` proof times under fixed `sequential` AMO.
5. `fig_rq3_best_sat_vs_cpilp` (RQ3 Cross-Paradigm): `OPT` proof cactus curve comparing `Order-Iter (Seq)` against the 4 CP/ILP baselines across all 72 matrices.

---

## 6. Benchmark Data & Acknowledgments

* **Sparse Matrices:** Harwell–Boeing collection downloaded from the [NIST Matrix Market](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/).
* **Reference Lower & Best Known Bounds ($P_{\mathrm{LB}}, P_{\mathrm{Best}}$):** Torres-Jimenez et al., *"A dual representation simulated annealing algorithm for the bandwidth minimization problem on graphs"*, *Information Sciences* 303 (2015), pp. 33–49.
* **Libraries:** Built with [PySAT](https://pysathq.github.io/) (`Cadical153`), [OR-Tools](https://developers.google.com/optimization), and [cnsplots](https://cnsplots.farid.one/latest/).
