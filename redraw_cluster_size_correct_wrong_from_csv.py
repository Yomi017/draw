#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import analyze_cluster_size_dist_correct_wrong as base


BASE_DIR = Path(r"D:\Code\Temp\caseStudy\data\cluster_size_correct_wrong")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]


def _parse_rounds(text: str) -> List[int]:
    out: List[int] = []
    for part in str(text).split(","):
        s = part.strip()
        if not s:
            continue
        try:
            r = int(s)
        except ValueError:
            continue
        if r < 0:
            continue
        out.append(r)
    return sorted(set(out))


def _load_agg_from_csv(csv_path: Path) -> base.ClusterSizeAgg:
    agg = base.ClusterSizeAgg()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        try:
            sz = int(float(r.get("cluster_size", "0") or 0))
        except ValueError:
            continue
        c_cnt = int(float(r.get("correct_count", "0") or 0))
        w_cnt = int(float(r.get("wrong_count", "0") or 0))
        c_w = float(r.get("correct_weighted_mass", "0") or 0.0)
        w_w = float(r.get("wrong_weighted_mass", "0") or 0.0)

        agg.correct_buckets[sz] += c_cnt
        agg.wrong_buckets[sz] += w_cnt
        agg.correct_buckets_task_weighted[sz] += c_w
        agg.wrong_buckets_task_weighted[sz] += w_w

    agg.correct_count = int(sum(agg.correct_buckets.values()))
    agg.wrong_count = int(sum(agg.wrong_buckets.values()))
    agg.correct_sum = int(sum(int(sz) * int(cnt) for sz, cnt in agg.correct_buckets.items()))
    agg.wrong_sum = int(sum(int(sz) * int(cnt) for sz, cnt in agg.wrong_buckets.items()))
    agg.correct_weight_sum = float(sum(float(v) for v in agg.correct_buckets_task_weighted.values()))
    agg.wrong_weight_sum = float(sum(float(v) for v in agg.wrong_buckets_task_weighted.values()))
    agg.correct_weighted_cluster_sum = float(
        sum(float(sz) * float(v) for sz, v in agg.correct_buckets_task_weighted.items())
    )
    agg.wrong_weighted_cluster_sum = float(
        sum(float(sz) * float(v) for sz, v in agg.wrong_buckets_task_weighted.items())
    )

    if rows:
        try:
            agg.tasks_total = int(float(rows[0].get("tasks_total", "0") or 0))
        except ValueError:
            agg.tasks_total = 0
        try:
            agg.tasks_with_clustering = int(float(rows[0].get("tasks_with_clustering", "0") or 0))
        except ValueError:
            agg.tasks_with_clustering = 0
    return agg


def redraw_round(round_idx: int) -> int:
    round_dir = BASE_DIR / f"round_{round_idx:02d}"
    if not round_dir.exists():
        return 0

    written = 0
    for model in MODEL_DIRS:
        model_dir = round_dir / model
        if not model_dir.exists():
            continue

        for csv_path in sorted(model_dir.glob("*.csv")):
            if csv_path.name.startswith("_"):
                continue
            dataset = csv_path.stem
            agg = _load_agg_from_csv(csv_path)
            if not agg.correct_buckets and not agg.wrong_buckets:
                continue

            out_dist = model_dir / f"{dataset}_cluster_size_dist.png"
            out_den = model_dir / f"{dataset}_cluster_size_density.png"
            out_den_tw = model_dir / f"{dataset}_cluster_size_density_task_weighted.png"

            base._plot_distribution(dataset, model, agg, out_dist, round_idx=round_idx)
            base._plot_density_overlay(dataset, model, agg, out_den, round_idx=round_idx)
            base._plot_density_overlay_task_weighted(dataset, model, agg, out_den_tw, round_idx=round_idx)
            written += 3
            print(out_dist)
            print(out_den)
            print(out_den_tw)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw cluster-size plots from existing CSV files only.")
    parser.add_argument("--rounds", default="0,1,2,3,4,5", help="Comma-separated rounds.")
    args = parser.parse_args()

    rounds = _parse_rounds(args.rounds)
    total_written = 0
    for r in rounds:
        n = redraw_round(r)
        total_written += n
        print(f"[round_{r:02d}] redrawn plots: {n}")
    print(f"total redrawn plots: {total_written}")


if __name__ == "__main__":
    main()
