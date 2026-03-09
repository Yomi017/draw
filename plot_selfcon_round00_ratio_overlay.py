#!/usr/bin/env python3
from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict, List

import matplotlib.pyplot as plt
import numpy as np


SELFCON_ROOT = Path(r"D:\Code\Temp\caseStudy\selfcon")
ABLATION_DIR = SELFCON_ROOT / "Cosplay_7b_selfcon_ablation_0"
BASELINE_DIR = SELFCON_ROOT / "Qwen-2.5-Instruct_mix_7b_0"
OUT_DIR = SELFCON_ROOT / "ut_passcount_ratio"


@dataclass
class RatioAgg:
    buckets: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))
    tasks_total: int = 0
    ut_total: int = 0


def _load_items(json_path: Path) -> List[dict]:
    text = json_path.read_text(encoding="utf-8", errors="replace")
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict) and isinstance(obj.get("data"), list):
            return [x for x in obj["data"] if isinstance(x, dict)]
        return []
    except json.JSONDecodeError:
        out: List[dict] = []
        for ln in text.splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                out.append(item)
        return out


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        return s in ("1", "true", "t", "yes", "y")
    return bool(v)


def _bool_matrix(x) -> np.ndarray:
    if not isinstance(x, list):
        return np.zeros((0, 0), dtype=bool)
    rows: List[List[bool]] = []
    for row in x:
        if isinstance(row, list):
            parsed = [_to_bool(v) for v in row]
        elif isinstance(row, str):
            parsed = [ch == "1" for ch in row if ch in ("0", "1")]
        else:
            continue
        if parsed:
            rows.append(parsed)
    if not rows:
        return np.zeros((0, 0), dtype=bool)
    ncol = min(len(r) for r in rows)
    if ncol <= 0:
        return np.zeros((0, 0), dtype=bool)
    clipped = [r[:ncol] for r in rows]
    return np.asarray(clipped, dtype=bool)


def _apply_case_valid_mask(case_arr: np.ndarray, item: dict) -> np.ndarray:
    mask = item.get("case_is_valid")
    if not isinstance(mask, list):
        return case_arr
    if case_arr.shape[1] <= 0:
        return case_arr
    if len(mask) < case_arr.shape[1]:
        return case_arr
    valid_idx = [j for j, v in enumerate(mask[: case_arr.shape[1]]) if bool(v)]
    # Some exported baseline files keep case_is_valid all-False while case_bool_table is usable.
    if not valid_idx:
        return case_arr
    return case_arr[:, valid_idx].copy()


def _compute_task_pass_counts(item: dict) -> List[int]:
    case_arr = _bool_matrix(item.get("case_bool_table"))
    if case_arr.size == 0:
        return []
    case_arr = _apply_case_valid_mask(case_arr, item)
    if case_arr.shape[1] == 0:
        return []
    return [int(case_arr[:, j].sum()) for j in range(case_arr.shape[1])]


def _aggregate(files: List[Path]) -> RatioAgg:
    agg = RatioAgg()
    for fp in files:
        items = _load_items(fp)
        for item in items:
            pass_counts = _compute_task_pass_counts(item)
            if not pass_counts:
                continue
            agg.tasks_total += 1
            agg.ut_total += len(pass_counts)
            for pc in pass_counts:
                agg.buckets[int(pc)] += 1
    return agg


def _write_csv(path: Path, name: str, agg: RatioAgg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["name", "pass_count", "ut_count", "ut_ratio", "tasks_total", "ut_total"],
        )
        w.writeheader()
        total = max(1, int(agg.ut_total))
        for pc in sorted(agg.buckets.keys()):
            cnt = int(agg.buckets[pc])
            w.writerow(
                {
                    "name": name,
                    "pass_count": int(pc),
                    "ut_count": cnt,
                    "ut_ratio": cnt / float(total),
                    "tasks_total": int(agg.tasks_total),
                    "ut_total": int(agg.ut_total),
                }
            )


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


def _to_ratio_map(agg: RatioAgg) -> dict:
    total = max(1, int(agg.ut_total))
    return {int(k): float(v) / float(total) for k, v in agg.buckets.items()}


def _plot_overlay(out_png: Path, ratio_a: dict, ratio_b: dict) -> None:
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
    dense_a = _smooth_moving_average(dense_a)
    dense_b = _smooth_moving_average(dense_b)
    dense_a[0], dense_a[-1] = y_a[0], y_a[-1]
    dense_b[0], dense_b[-1] = y_b[0], y_b[-1]
    dense_a = np.clip(dense_a, 0.0, None)
    dense_b = np.clip(dense_b, 0.0, None)
    y_top_actual = max(0.62, float(max(y_a.max(), y_b.max()) * 1.12))
    y_break_low = 0.10
    y_break_high = 0.60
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

        # CF-style folded axis: replace left y-axis with solid/dashed/solid segments.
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
    ablation_files = [Path(p) for p in sorted(glob.glob(str(ABLATION_DIR / "self_play_v2_rounds" / "round_00*.json")))]
    baseline_files = [Path(p) for p in sorted(glob.glob(str(BASELINE_DIR / "outputs_*.json")))]

    agg_ablation = _aggregate(ablation_files)
    agg_baseline = _aggregate(baseline_files)

    out_dir = OUT_DIR / "round_00_selfcon_vs_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_ablation = out_dir / "cosplay_wo_selfconsis_round00_ut_passcount_ratio.csv"
    csv_baseline = out_dir / "qwen_baseline_ut_passcount_ratio.csv"
    _write_csv(csv_ablation, "cosplay_wo_selfconsis_round00", agg_ablation)
    _write_csv(csv_baseline, "qwen_baseline", agg_baseline)

    png_overlay = out_dir / "ut_passcount_ratio_overlay_round00_selfcon_vs_baseline.png"
    _plot_overlay(png_overlay, _to_ratio_map(agg_ablation), _to_ratio_map(agg_baseline))

    print(csv_ablation)
    print(csv_baseline)
    print(png_overlay)
    print(
        f"[stats] ablation tasks={agg_ablation.tasks_total}, ut={agg_ablation.ut_total}; "
        f"baseline tasks={agg_baseline.tasks_total}, ut={agg_baseline.ut_total}"
    )


if __name__ == "__main__":
    main()
