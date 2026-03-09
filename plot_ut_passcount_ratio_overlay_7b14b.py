#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(r"D:\Code\Temp\caseStudy\data\ut_passcount_ratio")
Y_AXIS_MAX = 0.60

# Font sizes for compact paper figures.
LABEL_FS = 12.0
TICK_FS = 10.8
LEGEND_FS = 10.8


def _load_rows(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_weighted_curve_rows(model_dir: Path) -> List[dict]:
    candidates = [
        model_dir / "_average_4datasets_weighted_by_dataset_tasks.csv",
        model_dir / "_average_4datasets_weighted_from_existing.csv",
        model_dir / "_average_4datasets.csv",
    ]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        return []
    rows = _load_rows(src)
    out: List[dict] = []
    for r in rows:
        pc_raw = str(r.get("pass_count", "")).strip()
        if pc_raw == "":
            continue
        y = None
        if str(r.get("ut_ratio_weighted", "")).strip() != "":
            y = float(r["ut_ratio_weighted"])
        elif str(r.get("ut_ratio", "")).strip() != "":
            y = float(r["ut_ratio"])
        if y is None:
            continue
        out.append({"pass_count": int(float(pc_raw)), "ut_ratio": float(y)})
    return out


def _smooth_moving_average(y: np.ndarray) -> np.ndarray:
    if y.size < 5:
        return y.copy()
    win1 = max(9, int(round(y.size * 0.04)))
    if win1 % 2 == 0:
        win1 += 1
    win1 = min(win1, 61)
    k1 = np.hanning(win1)
    if not np.any(k1):
        k1 = np.ones(win1, dtype=float)
    k1 = k1 / k1.sum()

    pad1 = win1 // 2
    y1 = np.pad(y, (pad1, pad1), mode="edge")
    s1 = np.convolve(y1, k1, mode="valid")

    win2 = max(5, win1 // 2)
    if win2 % 2 == 0:
        win2 += 1
    k2 = np.hanning(win2)
    if not np.any(k2):
        k2 = np.ones(win2, dtype=float)
    k2 = k2 / k2.sum()

    pad2 = win2 // 2
    y2 = np.pad(s1, (pad2, pad2), mode="edge")
    return np.convolve(y2, k2, mode="valid")


def _plot_overlay(dataset: str, round_idx: int, rows_7b: List[dict], rows_14b: List[dict], out_png: Path) -> None:
    obs_7b = {int(r["pass_count"]): float(r["ut_ratio"]) for r in rows_7b if "pass_count" in r}
    obs_14b = {int(r["pass_count"]): float(r["ut_ratio"]) for r in rows_14b if "pass_count" in r}
    all_obs = sorted(set(obs_7b.keys()) | set(obs_14b.keys()))
    if not all_obs:
        return

    all_x = list(range(min(all_obs), max(all_obs) + 1))
    x_left_edges = np.array(all_x, dtype=float) - 0.5
    y_7b = np.array([obs_7b.get(x, 0.0) for x in all_x], dtype=float)
    y_14b = np.array([obs_14b.get(x, 0.0) for x in all_x], dtype=float)

    fig, ax = plt.subplots(figsize=(3.36, 4.6), dpi=220)

    # Overlay bars in one plot.
    ax.bar(
        x_left_edges,
        y_7b,
        width=1.0,
        align="edge",
        color="#2f5d8a",
        alpha=0.50,
        edgecolor="#123e67",
        linewidth=0.6,
        label="7B ratio",
        zorder=2,
    )
    ax.bar(
        x_left_edges,
        y_14b,
        width=1.0,
        align="edge",
        color="#c73a3a",
        alpha=0.36,
        edgecolor="#8f2222",
        linewidth=0.6,
        label="14B ratio",
        zorder=2,
    )

    # Overlay fitted lines.
    x_arr = np.array(all_x, dtype=float)
    dense_x = np.linspace(float(all_x[0]), float(all_x[-1]), 520)
    dense_7b = np.interp(dense_x, x_arr, y_7b)
    dense_14b = np.interp(dense_x, x_arr, y_14b)
    dense_7b = _smooth_moving_average(dense_7b)
    dense_14b = _smooth_moving_average(dense_14b)
    dense_7b[0], dense_7b[-1] = y_7b[0], y_7b[-1]
    dense_14b[0], dense_14b[-1] = y_14b[0], y_14b[-1]
    dense_7b = np.clip(dense_7b, 0.0, None)
    dense_14b = np.clip(dense_14b, 0.0, None)
    ax.plot(dense_x, dense_7b, color="#0f3f6c", linewidth=2.0, alpha=0.95, zorder=3, label="7B fit")
    ax.plot(dense_x, dense_14b, color="#a51f1f", linewidth=2.0, alpha=0.95, zorder=3, label="14B fit")

    ax.set_xlabel("UT pass count", fontsize=LABEL_FS)
    ax.set_ylabel("UT ratio", fontsize=LABEL_FS)
    ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
    major_xticks = [t for t in [0, 4, 8, 12, 16] if min(all_x) <= t <= max(all_x)]
    if not major_xticks:
        major_xticks = all_x
    ax.set_xticks(major_xticks)
    ax.set_xticklabels([str(x) for x in major_xticks])
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_ylim(0.0, Y_AXIS_MAX)
    ax.set_yticks(np.arange(0.0, Y_AXIS_MAX + 1e-9, 0.1))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="best", fontsize=LEGEND_FS)
    fig.subplots_adjust(left=0.20, right=0.985, bottom=0.15, top=0.98)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_all(rounds: List[int]) -> None:
    for r in rounds:
        round_dir = BASE_DIR / f"round_{r:02d}"
        if not round_dir.exists():
            continue
        dir_7b = round_dir / "CoSPlay-7B"
        dir_14b = round_dir / "CoSPlay-14B"
        if not dir_7b.exists() or not dir_14b.exists():
            continue

        datasets = sorted(
            {p.stem for p in dir_7b.glob("*.csv") if not p.name.startswith("_")}
            | {p.stem for p in dir_14b.glob("*.csv") if not p.name.startswith("_")}
        )
        out_dir = round_dir / "plots_overlay_7B_14B"
        out_dir.mkdir(parents=True, exist_ok=True)

        for ds in datasets:
            rows_7b = _load_rows(dir_7b / f"{ds}.csv")
            rows_14b = _load_rows(dir_14b / f"{ds}.csv")
            out_png = out_dir / f"{ds}_ut_passcount_ratio_overlay_7B_14B.png"
            _plot_overlay(ds, r, rows_7b, rows_14b, out_png)
            print(out_png)

        # Extra: weighted-average-across-datasets overlay in one plot.
        avg_rows_7b = _load_weighted_curve_rows(dir_7b)
        avg_rows_14b = _load_weighted_curve_rows(dir_14b)
        out_avg = out_dir / "Average4_weighted_ut_passcount_ratio_overlay_7B_14B.png"
        _plot_overlay(
            "Average4 weighted by dataset task proportion",
            r,
            avg_rows_7b,
            avg_rows_14b,
            out_avg,
        )
        print(out_avg)


def _parse_rounds(text: str) -> List[int]:
    out = []
    for x in str(text).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser(description="Overlay 7B/14B UT passcount ratio plots in one figure.")
    parser.add_argument("--rounds", default="0,1,2,3,4,5", help="Comma-separated rounds.")
    args = parser.parse_args()
    rounds = _parse_rounds(args.rounds)
    run_all(rounds)


if __name__ == "__main__":
    main()
