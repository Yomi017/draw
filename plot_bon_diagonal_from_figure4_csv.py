#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def _load_matrix(path: Path) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                code_k = int(row["code_k"])
                ut_k = int(row["ut_k"])
                bon_acc = float(row["bon_acc"])
            except Exception:
                continue
            out[(code_k, ut_k)] = bon_acc
    return out


def _set_adaptive_ylim(ax, ys: List[float], y_pad: float, min_span: float) -> None:
    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    if span < 0.0:
        span = 0.0
    eff_span = max(span, min_span)
    center = (lo + hi) / 2.0
    pad = max(y_pad, eff_span * 0.12)
    lo = max(0.0, center - eff_span / 2.0 - pad)
    hi = min(1.0, center + eff_span / 2.0 + pad)
    if hi - lo < 1e-6:
        lo = max(0.0, lo - max(min_span, 0.01) / 2.0)
        hi = min(1.0, hi + max(min_span, 0.01) / 2.0)
    ax.set_ylim(lo, hi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot diagonal BoN points (k,k) from two figure4 matrix CSV files.")
    parser.add_argument(
        "--csv-a",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_qwen7b_k_64_ablation_lcb_0.csv",
    )
    parser.add_argument(
        "--csv-b",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_Qwen2_5_Instruct_LiveCodeBench_7b_0.csv",
    )
    parser.add_argument(
        "--out-png",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\selected_points_plots\bon_selected_points_A_B_k2_4_8_16_equal_spacing.png",
    )
    parser.add_argument(
        "--out-csv",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\selected_points_plots\bon_selected_points_A_B_k2_4_8_16_equal_spacing.csv",
    )
    parser.add_argument("--k-values", default="2,4,8,16")
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--y-pad", type=float, default=0.001)
    parser.add_argument("--min-span", type=float, default=0.008)
    args = parser.parse_args()

    csv_a = Path(args.csv_a).resolve()
    csv_b = Path(args.csv_b).resolve()
    out_png = Path(args.out_png).resolve()
    out_csv = Path(args.out_csv).resolve()
    k_values = [int(x.strip()) for x in str(args.k_values).split(",") if x.strip()]

    a = _load_matrix(csv_a)
    b = _load_matrix(csv_b)

    rows: List[Dict[str, object]] = []
    x_pos = list(range(len(k_values)))
    y_a: List[float] = []
    y_b: List[float] = []
    for i, k in enumerate(k_values):
        va = a[(k, k)]
        vb = b[(k, k)]
        y_a.append(va)
        y_b.append(vb)
        rows.append(
            {
                "k": k,
                "x_pos": i,
                "bon_acc_A": va,
                "bon_acc_B": vb,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "x_pos", "bon_acc_A", "bon_acc_B"])
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=220)
    ax.plot(x_pos, y_a, marker="o", linewidth=2.2, markersize=4.5, color="#1f77b4", label="A: qwen7b_k=64_ablation_lcb_0")
    ax.plot(x_pos, y_b, marker="s", linewidth=2.2, markersize=4.5, color="#d62728", label="B: Qwen2_5_Instruct_LiveCodeBench_7b_0")
    ax.set_xticks(x_pos, [str(k) for k in k_values])
    ax.set_xlim(-0.1, len(k_values) - 0.9)
    if args.y_min is not None and args.y_max is not None and args.y_max > args.y_min:
        ax.set_ylim(float(args.y_min), float(args.y_max))
    else:
        _set_adaptive_ylim(ax, y_a + y_b, y_pad=float(args.y_pad), min_span=float(args.min_span))
    ax.set_xlabel("k (equal spacing, diagonal BoN only)")
    ax.set_ylabel("BoN acc")
    ax.set_title("BoN Comparison on Diagonal Points (2,2),(4,4),(8,8),(16,16)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

    print(f"csv_a={csv_a}")
    print(f"csv_b={csv_b}")
    print(f"out_png={out_png}")
    print(f"out_csv={out_csv}")


if __name__ == "__main__":
    main()

