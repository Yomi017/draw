#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
BASE_DIR = CASE_ROOT / "ut_passcount_vs_true_acc"
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
CANONICAL_DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]

# Typography tuned for paper figures.
TITLE_FS = 20
LABEL_FS = 17
TICK_FS = 14
LEGEND_FS = 14


def _load_rows(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _extract_dataset_name(exp_name: str, model_dir: str) -> str:
    name = exp_name.strip()
    if model_dir.lower().endswith("7b"):
        name = re.sub(r"(?i)^cosplay_7b_", "", name)
        name = re.sub(r"(?i)^cosplay_", "", name)
        name = re.sub(r"(?i)_7b", "", name)
        name = re.sub(r"_\d+$", "", name)
    else:
        name = re.sub(r"(?i)^cosplay_", "", name)
        name = re.sub(r"(?i)_14b", "", name)
        name = re.sub(r"_\d+$", "", name)
    return name


def _experiment_counts() -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {m: {} for m in MODEL_DIRS}
    for model in MODEL_DIRS:
        model_root = CASE_ROOT / model
        if not model_root.exists():
            continue
        c: Dict[str, int] = {}
        for exp_dir in model_root.iterdir():
            if not exp_dir.is_dir():
                continue
            if exp_dir.name.lower() == "plots":
                continue
            ds = _extract_dataset_name(exp_dir.name, model)
            c[ds] = c.get(ds, 0) + 1
        out[model] = c
    return out


def _build_weighted_curve_for_model(
    round_dir: Path,
    model: str,
    exp_counts: Dict[str, Dict[str, int]],
) -> Tuple[List[dict], List[dict]]:
    model_dir = round_dir / model
    rows_detail: List[dict] = []
    if not model_dir.exists():
        return rows_detail, []

    curve_by_dataset: Dict[str, Dict[int, float]] = {}
    weight_by_dataset: Dict[str, float] = {}
    all_pass_counts = set()

    for ds in CANONICAL_DATASETS:
        ds_rows = _load_rows(model_dir / f"{ds}.csv")
        if not ds_rows:
            continue
        curve = {
            int(r["pass_count"]): float(r["avg_ut_true_acc"])
            for r in ds_rows
            if "pass_count" in r and str(r["pass_count"]).strip() != ""
        }
        if not curve:
            continue
        all_pass_counts.update(curve.keys())
        curve_by_dataset[ds] = curve

        tasks_total_raw = float(ds_rows[0].get("tasks_total", 0) or 0)
        exp_n = max(1, int(exp_counts.get(model, {}).get(ds, 1)))
        tasks_unique_weight = tasks_total_raw / float(exp_n)
        weight_by_dataset[ds] = tasks_unique_weight

        rows_detail.append(
            {
                "row_type": "dataset_weight",
                "model": model,
                "dataset": ds,
                "tasks_total_raw": tasks_total_raw,
                "experiment_count": exp_n,
                "tasks_unique_weight": tasks_unique_weight,
                "pass_count": "",
                "avg_ut_true_acc_weighted": "",
                "weight_sum_for_pass_count": "",
                "datasets_contributing": "",
            }
        )

    curve_rows: List[dict] = []
    for pc in sorted(all_pass_counts):
        num = 0.0
        den = 0.0
        ds_used = []
        for ds, curve in curve_by_dataset.items():
            if pc not in curve:
                continue
            w = float(weight_by_dataset.get(ds, 0.0))
            if w <= 0:
                continue
            num += w * float(curve[pc])
            den += w
            ds_used.append(ds)
        if den <= 0:
            continue
        curve_rows.append(
            {
                "row_type": "weighted_curve",
                "model": model,
                "dataset": "Average4WeightedByTaskProportion",
                "tasks_total_raw": "",
                "experiment_count": "",
                "tasks_unique_weight": "",
                "pass_count": pc,
                "avg_ut_true_acc_weighted": num / den,
                "weight_sum_for_pass_count": den,
                "datasets_contributing": "|".join(sorted(ds_used)),
            }
        )

    return rows_detail, curve_rows


def _write_model_weighted_csv(model_dir: Path, rows_detail: List[dict], curve_rows: List[dict]) -> Path:
    out_csv = model_dir / "_average_4datasets_weighted_by_dataset_tasks.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "row_type",
            "model",
            "dataset",
            "tasks_total_raw",
            "experiment_count",
            "tasks_unique_weight",
            "pass_count",
            "avg_ut_true_acc_weighted",
            "weight_sum_for_pass_count",
            "datasets_contributing",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_detail + curve_rows)
    return out_csv


def _plot_compare(round_idx: int, rows_7b: List[dict], rows_14b: List[dict], out_png: Path) -> None:
    if not rows_7b and not rows_14b:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=220)

    def _plot_one(rows: List[dict], color: str, marker: str, label: str) -> None:
        if not rows:
            return
        rows = sorted(rows, key=lambda r: int(r["pass_count"]))
        x = [int(r["pass_count"]) for r in rows]
        y = [float(r["avg_ut_true_acc_weighted"]) for r in rows]
        ax.scatter(x, y, s=40, color=color, marker=marker, alpha=0.9, label=label)
        ax.plot(x, y, color=color, alpha=0.45, linewidth=1.5)

    _plot_one(rows_7b, color="#1f77b4", marker="o", label="CoSPlay-7B")
    _plot_one(rows_14b, color="#d62728", marker="s", label="CoSPlay-14B")

    ax.set_title(f"Average4 | Round {round_idx:02d}", fontsize=TITLE_FS)
    ax.set_xlabel("UT pass_count (how many codes pass this UT)", fontsize=LABEL_FS)
    ax.set_ylabel("Average UT true accuracy", fontsize=LABEL_FS)
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="best", fontsize=LEGEND_FS)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def _parse_rounds(text: str) -> List[int]:
    out: List[int] = []
    for part in str(text).split(","):
        p = part.strip()
        if not p:
            continue
        out.append(int(p))
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate UT passcount-vs-true-acc across datasets by task proportion (from existing CSVs)."
    )
    parser.add_argument("--rounds", default="0,1,2,3,4,5", help="Comma-separated rounds.")
    args = parser.parse_args()

    exp_counts = _experiment_counts()
    rounds = _parse_rounds(args.rounds)

    for r in rounds:
        round_dir = BASE_DIR / f"round_{r:02d}"
        if not round_dir.exists():
            continue

        curves_by_model: Dict[str, List[dict]] = {}
        for model in MODEL_DIRS:
            model_dir = round_dir / model
            rows_detail, curve_rows = _build_weighted_curve_for_model(round_dir, model, exp_counts)
            out_csv = _write_model_weighted_csv(model_dir, rows_detail, curve_rows)
            curves_by_model[model] = curve_rows
            print(out_csv)

        out_plot = round_dir / "plots_average4" / "Average4_weighted_ut_passcount_vs_true_acc_scatter.png"
        _plot_compare(
            r,
            curves_by_model.get("CoSPlay-7B", []),
            curves_by_model.get("CoSPlay-14B", []),
            out_plot,
        )
        print(out_plot)


if __name__ == "__main__":
    main()
