"""Build the unified 72-instance BMP experimental analysis notebook (cnsplots).

The generated notebook (`notebooks/BMP_Experimental_Results.ipynb`) reads
`results/results.csv` (72 Harwell-Boeing instances x 16 configurations = 1,152
runs), validates all numerical & logical invariants, invokes `src.visualizer`
(powered by `cnsplots`) to render all 6 publication figures and CSV/LaTeX
tables aligned with RQ1--RQ4, and embeds every figure & finding inline.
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
# BMP — Phân tích thực nghiệm trọn bộ 72 ma trận Harwell–Boeing (RQ1–RQ4)

- **Nguồn dữ liệu thống nhất:** `results/results.csv` (`72` ma trận Bảng 6 & Bảng 7, $30 \le n \le 992$, `16` cấu hình = `1.152` lượt chạy đơn luồng `600 s`) kèm `results/ablation_amo.csv` (khảo sát `5-AMO` trên `pores_1`).
- **Thư viện trực quan hóa:** `cnsplots` (thông qua `src/visualizer.py`, xuất song song PNG 300 dpi và PDF vector vào `reports/experiments/figures/`).
- **Cấu trúc theo 4 câu hỏi nghiên cứu:**
  - **RQ1:** Quy mô công thức CNF ($30 \le n \le 992$) và nghịch lý kích thước–tốc độ của `5-AMO` trên `pores_1`.
  - **RQ2:** Tương tác giữa Mã hóa (`Pairwise`/`Order`), phân rã AMO (`pairwise`/`sequential`/`product`) và chiến lược tìm kiếm (`Iterative`/`Incremental`) trên 12 cấu hình SAT.
  - **RQ3:** Tích lũy bộ nhớ `Incremental` vs `Iterative`, 6 lỗi `MemoryError` ở $n \in \{343, 361\}$ và ranh giới mở rộng thực nghiệm dưới trần `5 GiB` (`MEM_LIMIT`) ở $n \ge 400$.
  - **RQ4:** Đối sánh liên trường phái giữa SAT (`CaDiCaL`), CP (`OR-Tools CP-SAT`, `IBM CPLEX-CP`) và ILP (`Gurobi`, `CPLEX-MIP`) qua 4 phân khúc kích thước và 6 đồ thị đa thành phần.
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
    raise FileNotFoundError("Mở notebook từ thư mục gốc BMP hoặc thư mục notebooks/.")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import visualizer as viz

INPUT = ROOT / "results" / "results.csv"
ABLATION = ROOT / "results" / "ablation_amo.csv"
OUT = ROOT / "reports" / "experiments"
FIG = OUT / "figures"

artifacts = viz.generate_all_artifacts(
    csv_path=INPUT,
    ablation_csv=ABLATION,
    output_dir=OUT,
    show=False,
)
df = artifacts["df"]
print(f"cnsplots {cns.__version__} | matplotlib {matplotlib.__version__}")
""")

md(r"""
## 1. Kiểm định toàn vẹn dữ liệu trên lưới 72 × 16 = 1.152 lượt

Mọi quy tắc nhất quán số liệu đều được xác minh tự động:
- Đủ lưới `72` ma trận × `16` cấu hình = `1.152` lượt, không trùng lặp, không thiếu cấu hình.
- Các trạng thái hợp lệ: `OPTIMAL`, `TIMEOUT`, `MEM_LIMIT`, `ERROR`. Không thay ô thiếu `Bandwidth` bằng `0` và không tự đổi `TIMEOUT` thành `OPTIMAL`.
- Mọi giá trị `Bandwidth` hợp lệ đều thỏa `Paper_LB <= Bandwidth <= RCM_BW <= n - 1`.
""")

code(r"""
assert len(df) == 1152 and df["Instance"].nunique() == 72, "Sai kích thước lưới 72 x 16"
assert df.groupby("Instance")["Config"].nunique().eq(16).all(), "Thiếu cấu hình trên ít nhất 1 ma trận"
assert not df.duplicated(["Instance", "Config"]).any(), "Có dòng trùng lặp (Instance, Config)"
assert df["Status"].isin(["OPTIMAL", "TIMEOUT", "MEM_LIMIT", "ERROR"]).all(), "Có trạng thái lạ"
assert df["Timeout_s"].eq(600).all(), "Timeout phải đồng nhất 600s"

has_bw = df[df["Has_BW"]]
assert has_bw["Bandwidth"].mod(1).eq(0).all(), "Bandwidth phải là số nguyên"
assert (has_bw["Bandwidth"] >= has_bw["Paper_LB"]).all(), "Phát hiện Bandwidth < Paper_LB"
assert (has_bw["Bandwidth"] <= has_bw["RCM_BW"]).all(), "Phát hiện Bandwidth > RCM_BW"
assert (has_bw["Bandwidth"] < has_bw["n"]).all(), "Phát hiện Bandwidth >= n"
assert df.loc[df["Is_Optimal"], "Has_BW"].all(), "OPTIMAL thiếu Bandwidth"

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
print("PASS: Đủ lưới 72 x 16 = 1.152 lượt hợp lệ, 0 vi phạm cận.")
""")

md(r"""
## 2. Minh họa bài toán BMP trên `will57` (Hình 1)
""")

code(r"""
display(Image(filename=str(FIG / "fig1_bmp_principle.png"), width=980))
""")

md(r"""
## 3. RQ1 — Quy mô công thức CNF ($30 \le n \le 992$) và Nghịch lý 5-AMO trên `pores_1`
""")

code(r"""
display(artifacts["tab2"])
if not artifacts["tab3"].empty:
    display(artifacts["tab3"])
display(Image(filename=str(FIG / "fig2_formula_scaling.png"), width=960))
""")

md(r"""
## 4. RQ2 — Tương tác Mã hóa–AMO–Chiến lược trên 12 cấu hình SAT (72 ma trận)
""")

code(r"""
display(artifacts["tab4"])
display(artifacts["tab_h2h"])
display(Image(filename=str(FIG / "fig3_sat_variants_comparison.png"), width=980))
""")

md(r"""
## 5. RQ3 — Tích lũy bộ nhớ, 6 lỗi OOM và ranh giới mở rộng dưới trần 5 GiB (72 ma trận)
""")

code(r"""
display(artifacts["tab_vl"])
display(Image(filename=str(FIG / "fig4_scalability_memory_bottleneck.png"), width=980))
""")

md(r"""
## 6. RQ4 — Đối sánh liên trường phái SAT vs CP vs ILP qua 4 dải kích thước & 6 đồ thị đa thành phần
""")

code(r"""
display(artifacts["tab5"])
display(artifacts["tab6"])
display(Image(filename=str(FIG / "fig5_cross_paradigm_comparison.png"), width=980))
""")

md(r"""
## 7. Tổng hợp toàn cảnh 72 ma trận & Tóm tắt phát hiện (Hình 6)
""")

code(r"""
display(Image(filename=str(FIG / "fig6_coverage_heatmap_cactus.png"), width=1020))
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
