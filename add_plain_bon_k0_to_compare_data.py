#!/usr/bin/env python3
from __future__ import annotations

import csv
import glob
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

import ablate_random_ut_cluster_count as ablate


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]


def _read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_rows(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _compute_exp_k0(exp_dir: Path) -> Optional[Dict[str, float]]:
    files = sorted(glob.glob(str(exp_dir / "self_play_v2_rounds" / "round_05*.json")))
    if not files:
        return None

    _, per_exp_rows, _ = ablate.run_ablation(
        files=files,
        k_values=[0],
        reference_k=16,
        min_top_count=2,
        cluster_max_diff=0,
    )
    if not per_exp_rows:
        return None

    row0 = per_exp_rows[0]
    return {
        "new_bon_acc": float(row0["new_bon_acc"]),
        "changed_vs_k16": float(row0.get("changed_vs_k16", 0.0)),
        "tasks": float(row0.get("tasks", 0.0)),
        "success_count": float(row0.get("success_count", 0.0)),
        "changed_count": float(row0.get("changed_count", 0.0)),
    }


def _fmt(v: float) -> str:
    return str(v)


def _update_one_dataset_csv(model_root: Path, dataset: str) -> Optional[Path]:
    csv_path = model_root / f"{dataset}.csv"
    rows = _read_rows(csv_path)
    if not rows:
        return None

    # Use experiments listed in the dataset csv to keep consistency with existing averages.
    exp_text = str(rows[0].get("experiments", "")).strip()
    experiments = [x.strip() for x in exp_text.split("|") if x.strip()]
    if not experiments:
        return None

    stats: List[Dict[str, float]] = []
    for exp_name in experiments:
        st = _compute_exp_k0(model_root / exp_name)
        if st is not None:
            stats.append(st)
    if not stats:
        return None

    k0_row = {
        "dataset": dataset,
        "k": "0",
        "avg_new_bon_acc": _fmt(mean([x["new_bon_acc"] for x in stats])),
        "avg_changed_vs_k16": _fmt(mean([x["changed_vs_k16"] for x in stats])),
        "avg_tasks": _fmt(mean([x["tasks"] for x in stats])),
        "avg_success_count": _fmt(mean([x["success_count"] for x in stats])),
        "avg_changed_count": _fmt(mean([x["changed_count"] for x in stats])),
        "num_experiments": str(rows[0].get("num_experiments", len(experiments))),
        "experiments": exp_text,
    }

    keep = []
    for r in rows:
        try:
            if int(str(r.get("k", "")).strip()) == 0:
                continue
        except Exception:
            pass
        keep.append(r)
    keep.append(k0_row)
    keep.sort(key=lambda r: int(str(r.get("k", "999")).strip()))

    fieldnames = list(rows[0].keys())
    _write_rows(csv_path, keep, fieldnames)
    return csv_path


def main() -> None:
    written: List[Path] = []
    for model in MODEL_DIRS:
        model_root = CASE_ROOT / model
        if not model_root.exists():
            continue
        for ds in DATASETS:
            out = _update_one_dataset_csv(model_root, ds)
            if out is not None:
                written.append(out)

    print("updated csv files:")
    for p in written:
        print(p)


if __name__ == "__main__":
    main()

