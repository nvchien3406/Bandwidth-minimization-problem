"""Generate the 5 English publication figures and tables for the BMP paper.

Calls ``src.visualizer.generate_all_artifacts`` to produce 300-dpi PNG, vector
PDF, and SVG files for Figures 1--5 along with CSV/LaTeX tables in
``reports/experiments/``.
"""

import argparse
from pathlib import Path
import sys
from typing import List, Optional

import matplotlib

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualizer import generate_all_artifacts

DEFAULT_FIGURES = (
    "fig1_bmp_principle",
    "fig_rq1_cnf_speed",
    "fig_rq2_memory_5gib",
    "fig_rq3_sat_iter_vs_inc",
    "fig_rq3_best_sat_vs_cpilp",
)


def main(argv: Optional[List[str]] = None) -> int:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "results/results.csv",
        help="Path to unified 72-instance benchmark CSV (default: results/results.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/experiments",
        help="Output directory for figures and tables (default: reports/experiments).",
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=DEFAULT_FIGURES,
        default=None,
        help="Optional subset of figure names to render (defaults to all 5 figures).",
    )
    args = parser.parse_args(argv)
    generate_all_artifacts(
        csv_path=args.csv,
        output_dir=args.output,
        show=False,
        render_figures=True,
        figures=args.figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
