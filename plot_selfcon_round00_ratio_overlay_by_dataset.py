#!/usr/bin/env python3
from __future__ import annotations

import glob
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List

import matplotlib.pyplot as plt
import numpy as np

import plot_selfcon_round00_ratio_overlay as base


SELFCON_ROOT = Path(r"D:\Code\Temp\caseStudy\selfcon")
ABLATION_DIR = SELFCON_ROOT / "Cosplay_7b_selfcon_ablation_0"
BASELINE_DIR = SELFCON_ROOT / "Qwen-2.5-Instruct_mix_7b_0"
OUT_DIR = SELFCON_ROOT / "ut_passcount_ratio" / "round_00_selfcon_vs_baseline_by_dataset"


def _normalize_dataset_name(name: str) -> str:
    s = str(name).strip()
    low = s.lower()
    if low in {"codeforces", "codeforces_test", "cf"}:
        return "CodeForces"
    if low in {"codecontests", "code_contests", "cc"}:
        return "CodeContests"
    if low in {"livebench", "lb"}:
        return "LiveBench"
    if low in {"livecodebench", "lcb"}:
        return "LiveCodeBench"
    return s or "Unknown"


def _aggregate_by_dataset(files: List[Path]) -> Dict[str, base.RatioAgg]:
    out: DefaultDict[str, base.RatioAgg] = defaultdict(base.RatioAgg)
    for fp in files:
        items = base._load_items(fp)
        for item in items:
            ds = _normalize_dataset_name(item.get("dataset", ""))
            pass_counts = base._compute_task_pass_counts(item)
            if not pass_counts:
                continue
            agg = out[ds]
            agg.tasks_total += 1
            agg.ut_total += len(pass_counts)
            for pc in pass_counts:
                agg.buckets[int(pc)] += 1
    return dict(out)


def _plot_overlay_with_break(
    out_png: Path,
    ratio_a: dict,
    ratio_b: dict,
    y_break_low: float = 0.10,
    y_break_high: float = 0.60,
) -> None:
    all_obs = sorted(set(ratio_a.keys()) | set(ratio_b.keys()))
    if not all_obs:
        return

    all_x = list(range(min(all_obs), max(all_obs) + 1))
    y_a = np.array([float(ratio_a.get(x, 0.0)) for x in all_x], dtype=float)
    y_b = np.array([float(ratio_b.get(x, 0.0)) for x in all_x], dtype=float)
    x_left_edges = np.array(all_x, dtype=float) - 0.5

    x_arr = np.array(all_x, dtype=float)
    dense_x = np.linspace(float(all_x[0]), float(all_x[-1]), 520)
    dense_a = np.interp(dense_x, x_arr, y_a)
    dense_b = np.interp(dense_x, x_arr, y_b)
    dense_a = base._smooth_moving_average(dense_a)
    dense_b = base._smooth_moving_average(dense_b)
    dense_a[0], dense_a[-1] = y_a[0], y_a[-1]
    dense_b[0], dense_b[-1] = y_b[0], y_b[-1]
    dense_a = np.clip(dense_a, 0.0, None)
    dense_b = np.clip(dense_b, 0.0, None)
    y_top_actual = max(y_break_high + 0.02, float(max(y_a.max(), y_b.max()) * 1.12))
    compressed_gap = 0.035

    use_break = y_top_actual > y_break_high + 1e-6

    def _y_map(y: np.ndarray) -> np.ndarray:
        if not use_break:
            return y.copy()
        yy = np.asarray(y, dtype=float)
        out = np.empty_like(yy)
        low_mask = yy <= y_break_low
        mid_mask = (yy > y_break_low) & (yy < y_break_high)
        high_mask = yy >= y_break_high
        out[low_mask] = yy[low_mask]
        out[mid_mask] = y_break_low + ((yy[mid_mask] - y_break_low) / (y_break_high - y_break_low)) * compressed_gap
        out[high_mask] = y_break_low + compressed_gap + (yy[high_mask] - y_break_high)
        return out

    y_a_plot = _y_map(y_a)
    y_b_plot = _y_map(y_b)
    dense_a_plot = _y_map(dense_a)
    dense_b_plot = _y_map(dense_b)
    y_top_plot = float(_y_map(np.array([y_top_actual], dtype=float))[0])

    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=220)
    bar_search = ax.bar(
        x_left_edges,
        y_a_plot,
        width=1.0,
        align="edge",
        color="#2f5d8a",
        alpha=0.50,
        edgecolor="#123e67",
        linewidth=0.6,
        label="Baseline w/ Search & Attack",
        zorder=2,
    )
    bar_base = ax.bar(
        x_left_edges,
        y_b_plot,
        width=1.0,
        align="edge",
        color="#c73a3a",
        alpha=0.36,
        edgecolor="#8f2222",
        linewidth=0.6,
        label="Baseline",
        zorder=2,
    )
    ax.plot(dense_x, dense_a_plot, color="#0f3f6c", linewidth=2.0, alpha=0.95, zorder=3)
    ax.plot(dense_x, dense_b_plot, color="#a51f1f", linewidth=2.0, alpha=0.95, zorder=3)

    ax.set_title("UT pass-count ratio", fontsize=10, pad=8)
    ax.set_xlabel("UT pass count")
    ax.set_ylabel("UT ratio")
    ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
    ax.set_xticks(all_x)
    ax.set_ylim(0.0, y_top_plot)

    if use_break:
        ticks_actual = [0.0, y_break_low]
        v = y_break_high
        while v < y_top_actual - 1e-9:
            ticks_actual.append(round(v, 2))
            v += 0.1
        if abs(ticks_actual[-1] - y_top_actual) > 0.02:
            ticks_actual.append(round(y_top_actual, 2))
        ticks_plot = _y_map(np.array(ticks_actual, dtype=float))
        ax.set_yticks(ticks_plot.tolist())
        ax.set_yticklabels([f"{t:.2f}".rstrip("0").rstrip(".") for t in ticks_actual])

        ax.spines["left"].set_visible(False)
        y0 = float(_y_map(np.array([y_break_low]))[0])
        y1 = float(_y_map(np.array([y_break_high]))[0])
        y_min, y_max = ax.get_ylim()
        x_axis = 0.0
        ax.plot(
            [x_axis, x_axis],
            [y_min, y0],
            transform=ax.get_yaxis_transform(),
            color="gray",
            linestyle="-",
            linewidth=1.1,
            clip_on=False,
            alpha=0.85,
            zorder=6,
        )
        ax.plot(
            [x_axis, x_axis],
            [y0, y1],
            transform=ax.get_yaxis_transform(),
            color="gray",
            linestyle="--",
            linewidth=1.3,
            clip_on=False,
            alpha=0.9,
            zorder=6,
        )
        ax.plot(
            [x_axis, x_axis],
            [y1, y_max],
            transform=ax.get_yaxis_transform(),
            color="gray",
            linestyle="-",
            linewidth=1.1,
            clip_on=False,
            alpha=0.85,
            zorder=6,
        )

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(
        handles=[bar_base[0], bar_search[0]],
        labels=["Baseline", "Baseline w/ Search & Attack"],
        loc="upper right",
        fontsize=8,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ablation_files = [
        Path(p)
        for p in sorted(glob.glob(str(ABLATION_DIR / "self_play_v2_rounds" / "round_00*.json")))
    ]
    baseline_files = [Path(p) for p in sorted(glob.glob(str(BASELINE_DIR / "outputs_*.json")))]

    agg_ablation = _aggregate_by_dataset(ablation_files)
    agg_baseline = _aggregate_by_dataset(baseline_files)

    datasets = sorted(set(agg_ablation.keys()) | set(agg_baseline.keys()))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        a = agg_ablation.get(ds, base.RatioAgg())
        b = agg_baseline.get(ds, base.RatioAgg())

        csv_ablation = OUT_DIR / f"{ds}_cosplay_wo_selfconsis_round00_ut_passcount_ratio.csv"
        csv_baseline = OUT_DIR / f"{ds}_qwen_baseline_ut_passcount_ratio.csv"
        png_overlay = OUT_DIR / f"{ds}_ut_passcount_ratio_overlay_round00_selfcon_vs_baseline.png"

        base._write_csv(csv_ablation, f"{ds}_cosplay_wo_selfconsis_round00", a)
        base._write_csv(csv_baseline, f"{ds}_qwen_baseline", b)
        if ds == "CodeForces":
            _plot_overlay_with_break(
                png_overlay,
                base._to_ratio_map(a),
                base._to_ratio_map(b),
                y_break_low=0.10,
                y_break_high=0.80,
            )
        else:
            base._plot_overlay(png_overlay, base._to_ratio_map(a), base._to_ratio_map(b))

        print(csv_ablation)
        print(csv_baseline)
        print(png_overlay)

    print(f"datasets: {len(datasets)}")


if __name__ == "__main__":
    main()
