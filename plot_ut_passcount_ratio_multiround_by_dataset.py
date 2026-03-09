#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(r"D:\Code\Temp\caseStudy\data\ut_passcount_ratio")
DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
MODEL_TAG = {"CoSPlay-7B": "7B", "CoSPlay-14B": "14B"}


def _parse_rounds(text: str) -> List[int]:
    vals: List[int] = []
    for x in str(text).split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    return sorted(set(vals))


def _load_curve(csv_path: Path) -> Dict[int, float]:
    if not csv_path.exists():
        return {}
    out: Dict[int, float] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pc = str(r.get("pass_count", "")).strip()
            ur = str(r.get("ut_ratio", "")).strip()
            if not pc or not ur:
                continue
            out[int(float(pc))] = float(ur)
    return out


def _weighted_kde_from_curve(curve: Dict[int, float], x_grid: np.ndarray, bandwidth: float = 0.58) -> np.ndarray:
    if not curve:
        return np.zeros_like(x_grid, dtype=float)
    xs = np.array(sorted(curve.keys()), dtype=float)
    ws = np.array([max(0.0, float(curve[int(x)])) for x in xs], dtype=float)
    w_sum = float(np.sum(ws))
    if w_sum <= 0:
        return np.zeros_like(x_grid, dtype=float)
    bw = max(0.2, float(bandwidth))
    diff = (x_grid[:, None] - xs[None, :]) / bw
    kernel = np.exp(-0.5 * diff * diff) / np.sqrt(2.0 * np.pi)
    density = (kernel * ws[None, :]).sum(axis=1) / (w_sum * bw)
    return density


def _pick_edge_anchor_x(x_grid: np.ndarray, y: np.ndarray, side: str) -> float:
    if y.size == 0:
        return float(x_grid[0])
    x_min = float(np.min(x_grid))
    x_max = float(np.max(x_grid))
    span = max(1e-9, x_max - x_min)
    win = 0.12 * span
    if side == "left":
        mask = x_grid <= (x_min + win)
    else:
        mask = x_grid >= (x_max - win)
    if not np.any(mask):
        return float(x_min if side == "left" else x_max)
    xi = x_grid[mask]
    yi = y[mask]
    return float(xi[int(np.argmax(yi))])


def _interp_y(x_grid: np.ndarray, y: np.ndarray, x0: float) -> float:
    return float(np.interp(x0, x_grid, y))


def _interp_curve_value(curve: Dict[int, float], x0: float) -> float:
    if not curve:
        return float("nan")
    xs = np.array(sorted(curve.keys()), dtype=float)
    ys = np.array([float(curve[int(x)]) for x in xs], dtype=float)
    return float(np.interp(float(x0), xs, ys))


def _spread_label_y(y_vals: np.ndarray, y_min: float, y_max: float, min_gap: float) -> np.ndarray:
    if y_vals.size == 0:
        return y_vals
    order = np.argsort(y_vals)
    out = y_vals.copy()
    prev = y_min - min_gap
    for idx in order:
        yi = float(out[idx])
        yi = max(yi, prev + min_gap)
        out[idx] = yi
        prev = yi
    overflow = float(np.max(out) - y_max)
    if overflow > 0:
        out -= overflow
    underflow = float(y_min - np.min(out))
    if underflow > 0:
        out += underflow
    # one more pass to maintain separation after global shift
    prev = y_min - min_gap
    for idx in order:
        yi = max(float(out[idx]), prev + min_gap)
        out[idx] = yi
        prev = yi
    return np.clip(out, y_min, y_max)


def _annotate_round_deltas_at_0_16(
    ax: plt.Axes,
    curves: Dict[int, Dict[int, float]],
    x_grid: np.ndarray,
) -> None:
    # Requested: only show round05 relative to round00, and place in center whitespace.
    if 0 not in curves or 5 not in curves:
        return
    c0 = curves.get(0, {})
    c5 = curves.get(5, {})
    if not c0 or not c5:
        return

    x_left = float(np.clip(0.0, float(np.min(x_grid)), float(np.max(x_grid))))
    x_right = float(np.clip(16.0, float(np.min(x_grid)), float(np.max(x_grid))))
    d_left = _interp_curve_value(c5, x_left) - _interp_curve_value(c0, x_left)
    d_right = _interp_curve_value(c5, x_right) - _interp_curve_value(c0, x_right)

    x_mid = 0.5 * (float(np.min(x_grid)) + float(np.max(x_grid)))
    y_lo, y_hi = float(ax.get_ylim()[0]), float(ax.get_ylim()[1])
    y_span = max(1e-6, y_hi - y_lo)
    y1 = y_lo + 0.84 * y_span
    y2 = y_lo + 0.76 * y_span

    bbox_kw = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.72)
    c_left = "#C53A3A" if d_left >= 0 else "#2E8B57"
    c_right = "#C53A3A" if d_right >= 0 else "#2E8B57"

    ax.text(
        x_mid,
        y1,
        f"Round05-Round00 @ x=0: {d_left:+.3f}",
        color=c_left,
        fontsize=9.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=12,
        bbox=bbox_kw,
    )
    ax.text(
        x_mid,
        y2,
        f"Round05-Round00 @ x=16: {d_right:+.3f}",
        color=c_right,
        fontsize=9.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=12,
        bbox=bbox_kw,
    )


def _draw_delta_arrow(ax: plt.Axes, x: float, y0: float, y1: float, side: str) -> None:
    if not np.isfinite(y0) or not np.isfinite(y1):
        return
    diff = float(y1 - y0)
    dy = abs(diff)
    if dy < 1e-5:
        return

    xlim = ax.get_xlim()
    x_span = float(xlim[1] - xlim[0])
    cap_w = 0.026 * x_span
    # Keep arrows further outside; right-side arrow also shifts right as requested.
    if side == "right":
        # Keep right-side arrow inside the axes area.
        x_shift = -0.030 * x_span
    else:
        x_shift = 0.035 * x_span
    x = x + x_shift
    if diff < 0:
        base_color = "#2E8B57"  # down: green
    else:
        base_color = "#D33A3A"  # up: red
    lw_cap = 3.4

    # Horizontal end bars: single-color style.
    for yy in (y0, y1):
        ax.plot(
            [x - cap_w, x + cap_w],
            [yy, yy],
            color=base_color,
            linewidth=lw_cap,
            solid_capstyle="round",
            zorder=8,
            clip_on=False,
        )

    # Vertical arrow: single-color style.
    ax.annotate(
        "",
        xy=(x, y1),
        xytext=(x, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            lw=4.2,
            color=base_color,
            mutation_scale=19,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=9,
        annotation_clip=False,
    )

    # numeric change text (next to arrow)
    txt_color = "#2E8B57" if diff < 0 else "#C53A3A"
    if side == "right":
        tx = x - 0.014 * x_span
        ha = "right"
    else:
        tx = x + 0.015 * x_span
        ha = "left"
    ty = (y0 + y1) * 0.5
    ax.text(
        tx,
        ty,
        f"{diff:+.3f}",
        color=txt_color,
        fontsize=9.4,
        fontweight="bold",
        ha=ha,
        va="center",
        zorder=10,
        clip_on=False,
    )


def _add_round_delta_arrows(
    ax: plt.Axes,
    x_grid: np.ndarray,
    y_start: np.ndarray,
    y_end: np.ndarray,
) -> None:
    x_left = _pick_edge_anchor_x(x_grid, y_end, side="left")
    x_right = _pick_edge_anchor_x(x_grid, y_end, side="right")
    y0_left = _interp_y(x_grid, y_start, x_left)
    y1_left = _interp_y(x_grid, y_end, x_left)
    y0_right = _interp_y(x_grid, y_start, x_right)
    y1_right = _interp_y(x_grid, y_end, x_right)
    _draw_delta_arrow(ax, x_left, y0_left, y1_left, side="left")
    _draw_delta_arrow(ax, x_right, y0_right, y1_right, side="right")


def _plot_one_dataset_model(dataset: str, model_dir: str, rounds: List[int]) -> Path | None:
    curves: Dict[int, Dict[int, float]] = {}
    x_all = set()
    for rd in rounds:
        rdir = BASE_DIR / f"round_{rd:02d}"
        p = rdir / model_dir / f"{dataset}.csv"
        c = _load_curve(p)
        if not c:
            continue
        curves[rd] = c
        x_all.update(c.keys())

    if not curves or not x_all:
        return None

    x_vals = sorted(x_all)
    x_min_data = float(min(x_vals))
    x_max_data = float(max(x_vals))
    if np.isclose(x_min_data, x_max_data):
        x_min_data -= 0.5
        x_max_data += 0.5
    # round color mapping: deeper blue for later rounds
    blues = plt.cm.Blues(np.linspace(0.38, 0.90, max(2, len(rounds))))
    round_to_color = {rd: blues[i] for i, rd in enumerate(rounds)}
    x_grid = np.linspace(x_min_data, x_max_data, 500)
    density_by_round: Dict[int, np.ndarray] = {}

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=220)
    for rd in rounds:
        if rd not in curves:
            continue
        sy = _weighted_kde_from_curve(curves[rd], x_grid, bandwidth=0.58)
        density_by_round[rd] = sy
        if not np.any(sy > 0):
            continue
        ax.plot(
            x_grid,
            sy,
            color=round_to_color[rd],
            linewidth=2.0,
            linestyle="-",
            alpha=0.96,
            label=f"round {rd:02d}",
        )
        ax.fill_between(x_grid, sy, color=round_to_color[rd], alpha=0.16)

    ax.set_title(f"{dataset} | {MODEL_TAG[model_dir]}", fontsize=14.5)
    ax.set_xlabel("UT pass count", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    major_xticks = [x for x in [0, 4, 8, 12, 16] if min(x_vals) <= x <= max(x_vals)]
    if not major_xticks:
        major_xticks = x_vals
    ax.set_xticks(major_xticks)
    ax.set_xlim(x_min_data, x_max_data)
    ax.set_ylim(bottom=0.0)
    ax.margins(x=0.0)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.tick_params(axis="both", labelsize=12.8)

    ax.legend(loc="upper right", fontsize=12.5, ncol=2, frameon=True)

    out_dir = BASE_DIR / "plots_multiround_by_dataset_split_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{dataset}_rounds_density_{MODEL_TAG[model_dir]}.png"
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overlay multiple rounds as density distributions for each dataset/model."
    )
    parser.add_argument("--rounds", default="0,1,2,3,4,5")
    args = parser.parse_args()

    rounds = _parse_rounds(args.rounds)
    written: List[Path] = []
    for ds in DATASETS:
        for model_dir in MODEL_DIRS:
            p = _plot_one_dataset_model(ds, model_dir, rounds)
            if p is not None:
                written.append(p)
                print(p)
    print(f"written_plots={len(written)}")


if __name__ == "__main__":
    main()
