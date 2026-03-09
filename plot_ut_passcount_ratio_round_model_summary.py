#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(r"D:\Code\Temp\caseStudy\data\ut_passcount_ratio")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
DATASET_ORDER = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]
Y_MAX = 0.60


def _parse_rounds(text: str) -> List[int]:
    out: List[int] = []
    for part in str(text).split(","):
        p = part.strip()
        if not p:
            continue
        out.append(int(p))
    return sorted(set(out))


def _load_curve(csv_path: Path) -> Dict[int, float]:
    if not csv_path.exists():
        return {}
    m: Dict[int, float] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pc_raw = str(r.get("pass_count", "")).strip()
            yr_raw = str(r.get("ut_ratio", "")).strip()
            if pc_raw == "" or yr_raw == "":
                continue
            m[int(float(pc_raw))] = float(yr_raw)
    return m


def _model_tag(model_dir: str) -> str:
    return "7B" if model_dir.endswith("7B") else "14B"


def _plot_one(round_idx: int, model_dir: str) -> Path | None:
    round_dir = BASE_DIR / f"round_{round_idx:02d}"
    model_path = round_dir / model_dir
    if not model_path.exists():
        return None

    curves: Dict[str, Dict[int, float]] = {}
    all_x = set()
    for ds in DATASET_ORDER:
        c = _load_curve(model_path / f"{ds}.csv")
        if not c:
            continue
        curves[ds] = c
        all_x.update(c.keys())

    if not curves or not all_x:
        return None

    x_vals = sorted(all_x)
    cmap = plt.cm.Blues
    # 4 shades of blue from lighter to darker for dataset lines.
    shades = np.linspace(0.45, 0.90, max(2, len(curves)))
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=220)
    for i, ds in enumerate(DATASET_ORDER):
        if ds not in curves:
            continue
        color = cmap(shades[i % len(shades)])
        y = [curves[ds].get(x, 0.0) for x in x_vals]
        ax.plot(
            x_vals,
            y,
            marker=markers[i % len(markers)],
            markersize=3.8,
            linewidth=2.0,
            color=color,
            label=ds,
            alpha=0.98,
        )

    ax.set_title(f"{_model_tag(model_dir)} | Round {round_idx:02d}", fontsize=12)
    ax.set_xlabel("UT pass count", fontsize=12)
    ax.set_ylabel("UT ratio", fontsize=12)
    ax.set_ylim(0.0, Y_MAX)
    ax.set_yticks(np.arange(0.0, Y_MAX + 1e-9, 0.1))

    major_xticks = [x for x in [0, 4, 8, 12, 16] if min(x_vals) <= x <= max(x_vals)]
    if not major_xticks:
        major_xticks = x_vals
    ax.set_xticks(major_xticks)
    ax.tick_params(axis="both", labelsize=10.5)

    ax.grid(axis="y", linestyle="--", alpha=0.26)
    ax.legend(loc="upper right", fontsize=9.2)

    out_dir = round_dir / "plots_model_summary_lines"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{_model_tag(model_dir)}_datasets_ut_passcount_ratio_lines.png"
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot one summary line chart per round/model: each dataset is a blue-gradient line."
    )
    parser.add_argument("--rounds", default="0,1,2,3,4,5", help="Comma-separated rounds.")
    args = parser.parse_args()

    rounds = _parse_rounds(args.rounds)
    written: List[Path] = []
    for r in rounds:
        for m in MODEL_DIRS:
            p = _plot_one(r, m)
            if p is not None:
                written.append(p)
                print(p)

    print(f"written_plots={len(written)}")


if __name__ == "__main__":
    main()
