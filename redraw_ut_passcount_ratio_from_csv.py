#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import analyze_ut_passcount_ratio_by_round as ratio_mod


BASE_DIR = Path(r"D:\Code\Temp\caseStudy\data\ut_passcount_ratio")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]


def _parse_rounds(text: str) -> List[int]:
    out: List[int] = []
    for x in str(text).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return sorted(set(out))


def _load_curve_rows(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    rows: List[dict] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pc_raw = str(r.get("pass_count", "")).strip()
            if pc_raw == "":
                continue
            y = None
            if str(r.get("ut_ratio", "")).strip() != "":
                y = float(r["ut_ratio"])
            elif str(r.get("ut_ratio_weighted", "")).strip() != "":
                y = float(r["ut_ratio_weighted"])
            if y is None:
                continue
            rows.append({"pass_count": int(float(pc_raw)), "ut_ratio": float(y)})
    return rows


def _redraw_round(round_idx: int) -> int:
    round_dir = BASE_DIR / f"round_{round_idx:02d}"
    if not round_dir.exists():
        return 0

    datasets = set()
    for model in MODEL_DIRS:
        model_dir = round_dir / model
        if not model_dir.exists():
            continue
        for p in model_dir.glob("*.csv"):
            if p.name.startswith("_"):
                continue
            datasets.add(p.stem)

    written = 0
    compare_dir = round_dir / "plots_compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    for ds in sorted(datasets):
        for model in MODEL_DIRS:
            model_tag = "7B" if model.endswith("7B") else "14B"
            rows = _load_curve_rows(round_dir / model / f"{ds}.csv")
            out_png = compare_dir / f"{ds}_ut_passcount_ratio_{model_tag}.png"
            ratio_mod._plot_dataset_single_model(ds, model, rows, out_png, round_idx)
            written += 1

    avg_dir = round_dir / "plots_average4"
    avg_dir.mkdir(parents=True, exist_ok=True)
    avg_specs = [
        ("_average_4datasets.csv", "average4_ut_passcount_ratio_{tag}.png"),
        (
            "_average_4datasets_weighted_from_existing.csv",
            "average4_weighted_ut_passcount_ratio_{tag}.png",
        ),
        (
            "_average_4datasets_weighted_by_dataset_tasks.csv",
            "average4_weighted_tasks_ut_passcount_ratio_{tag}.png",
        ),
    ]
    for model in MODEL_DIRS:
        model_tag = "7B" if model.endswith("7B") else "14B"
        model_dir = round_dir / model
        for csv_name, out_name_fmt in avg_specs:
            rows = _load_curve_rows(model_dir / csv_name)
            if not rows:
                continue
            out_png = avg_dir / out_name_fmt.format(tag=model_tag)
            ratio_mod._plot_dataset_single_model(
                "Average of 4 datasets",
                model,
                rows,
                out_png,
                round_idx,
            )
            written += 1

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Redraw ut_passcount_ratio plots from existing CSV files only."
    )
    parser.add_argument("--rounds", default="0,1,2,3,4,5", help="Comma-separated rounds.")
    args = parser.parse_args()
    rounds = _parse_rounds(args.rounds)

    total = 0
    for r in rounds:
        n = _redraw_round(r)
        total += n
        print(f"[Round {r:02d}] redrawn: {n}")
    print(f"total redrawn: {total}")


if __name__ == "__main__":
    main()
