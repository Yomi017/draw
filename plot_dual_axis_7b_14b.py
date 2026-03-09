#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.ticker import FuncFormatter

BASE_7B = Path(r"d:\\Code\\Temp\\caseStudy\\data\\CoSPlay-7B")
BASE_14B = Path(r"d:\\Code\\Temp\\caseStudy\\data\\CoSPlay-14B")
OUT_DIR = Path(r"d:\\Code\\Temp\\caseStudy\\data\\k_cluster_compare_plots")
DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]

TITLE_FS = 22
LABEL_FS = 18
TICK_FS = 15
LEGEND_FS = 16


def load_series(csv_path: Path) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                k = int(str(row["k"]).strip())
                y = float(str(row["avg_new_bon_acc"]).strip())
            except Exception:
                continue
            xs.append(k)
            ys.append(y)
    pairs = sorted(zip(xs, ys), key=lambda t: t[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def y_limits(vals: List[float]) -> Tuple[float, float]:
    vmin, vmax = min(vals), max(vals)
    span = vmax - vmin
    if span <= 1e-10:
        pad = max(0.01, vmin * 0.05)
        lo = max(0.0, vmin - pad)
        hi = min(1.0, vmax + pad)
        return lo, hi

    # 小 padding，突出增长趋势
    pad = max(span * 0.25, 0.003)
    lo = max(0.0, vmin - pad)
    hi = min(1.0, vmax + pad)

    # 防止范围过窄导致难读
    if hi - lo < 0.02:
        mid = (hi + lo) / 2.0
        lo = max(0.0, mid - 0.01)
        hi = min(1.0, mid + 0.01)
    return lo, hi


def fmt_pct(y, _):
    return f"{y*100:.1f}%"


def draw_dataset(dataset: str) -> Path:
    x7, y7 = load_series(BASE_7B / f"{dataset}.csv")
    x14, y14 = load_series(BASE_14B / f"{dataset}.csv")

    x = sorted(set(x7) | set(x14))

    fig, ax1 = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    ax2 = ax1.twinx()

    line1 = ax1.plot(x7, y7, color="#1f77b4", marker="o", linewidth=2.2, label="7B")
    line2 = ax2.plot(x14, y14, color="#d62728", marker="s", linewidth=2.2, label="14B")

    # 仅视觉上移 14B 曲线，避免与 7B 线重合；不改变真实数值与坐标轴刻度。
    visual_offset_pt = 6.0
    offset_trans = mtransforms.ScaledTranslation(0, visual_offset_pt / 72.0, fig.dpi_scale_trans)
    for ln in line2:
        ln.set_transform(ln.get_transform() + offset_trans)

    ax1.set_xlim(min(x) - 0.5, max(x) + 0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(v) for v in x])
    ax1.set_xlabel("k", fontsize=LABEL_FS)

    ax1.set_ylabel("7B cluster", color="#1f77b4", fontsize=LABEL_FS)
    ax2.set_ylabel("14B cluster", color="#d62728", fontsize=LABEL_FS)
    ax1.tick_params(axis="y", colors="#1f77b4", labelsize=TICK_FS)
    ax2.tick_params(axis="y", colors="#d62728", labelsize=TICK_FS)
    ax1.tick_params(axis="x", labelsize=TICK_FS)

    lo7, hi7 = y_limits(y7)
    lo14, hi14 = y_limits(y14)
    ax1.set_ylim(lo7, hi7)
    ax2.set_ylim(lo14, hi14)

    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_pct))
    ax2.yaxis.set_major_formatter(FuncFormatter(fmt_pct))

    ax1.grid(True, alpha=0.25, linestyle="--")
    handles = line1 + line2
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="best", frameon=True, fontsize=LEGEND_FS)

    ax1.set_title(dataset, fontsize=TITLE_FS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{dataset}_7B_vs_14B_dual_axis.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    written = []
    for ds in DATASETS:
        written.append(draw_dataset(ds))
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
