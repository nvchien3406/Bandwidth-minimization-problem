# cnsplots Publication Figures (72 Harwell-Boeing Matrices)

## fig1_bmp_principle

Illustration of the linear labeling principle for BMP on a fixed 6-vertex, 8-edge graph and sparsity bandwidth compression on the real Harwell-Boeing matrix `will57` (Original, RCM Heuristic, and SAT Optimal).

[PNG](figures/fig1_bmp_principle.png) · [PDF](figures/fig1_bmp_principle.pdf) · [SVG](figures/fig1_bmp_principle.svg)

## fig_rq1_cnf_speed

RQ1: 1-step CNF clause scaling across 3 AMO encodings over all 72 matrices (30 <= n <= 992) and size-speed runtime crossover across 4 OPT small instances under both `order-inc` and `order-iter`.

[PNG](figures/fig_rq1_cnf_speed.png) · [PDF](figures/fig_rq1_cnf_speed.pdf) · [SVG](figures/fig_rq1_cnf_speed.svg)

## fig_rq2_memory_5gib

RQ2: Incremental vs Iterative clause accumulation under `Order+2-Product`, within-5 GiB execution vs. `MEM_LIMIT` across 30 Very Large matrices (419 <= n <= 992), and empirical status boundary map across 32 heavy instances (343 <= n <= 992).

[PNG](figures/fig_rq2_memory_5gib.png) · [PDF](figures/fig_rq2_memory_5gib.pdf) · [SVG](figures/fig_rq2_memory_5gib.svg)

## fig_rq3_sat_iter_vs_inc

RQ3 (Intra-SAT): Head-to-head strict `EffBW` wins (`Iterative` vs. `Incremental` across all 6 (Encoding, AMO) pairs: `30–15` on `Order`, `23–20` on `Pairwise`, `53–35` overall with 344 ties) and OPT proof times with round counts fixing `Sequential` AMO.

[PNG](figures/fig_rq3_sat_iter_vs_inc.png) · [PDF](figures/fig_rq3_sat_iter_vs_inc.pdf) · [SVG](figures/fig_rq3_sat_iter_vs_inc.svg)

## fig_rq3_best_sat_vs_cpilp

RQ3 (Cross-Paradigm): OPT proof cactus curve comparing `Order-Iter (Seq)` against 4 CP/ILP baselines (`OR-Tools CP-SAT`, `CPLEX-CP`, `Gurobi MIP`, `CPLEX-MIP`) across all 72 matrices.

[PNG](figures/fig_rq3_best_sat_vs_cpilp.png) · [PDF](figures/fig_rq3_best_sat_vs_cpilp.pdf) · [SVG](figures/fig_rq3_best_sat_vs_cpilp.svg)
