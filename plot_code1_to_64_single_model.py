#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


DATASET_ORDER = ["LB", "LCB", "CC", "CF"]  # follows file name order LB_LCB_CC_CF


@dataclass
class SeriesPoint:
    num_code: int
    bon_acc: float
    success: int
    tasks: int


def _load_json(path: Path) -> List[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return []


def _find_chunk_files(root: Path) -> List[Path]:
    files = sorted(root.glob("*_chunk_*_final_eval_bon_tables.json"))
    if len(files) < 4:
        raise FileNotFoundError(f"Expected >=4 chunk files in {root}, got {len(files)}")

    def _chunk_idx(p: Path) -> int:
        m = re.search(r"_chunk_(\d+)_", p.name)
        return int(m.group(1)) if m else 10**9

    return sorted(files, key=_chunk_idx)[:4]


def _extract_pass16_from_txt(txt_path: Path) -> Optional[float]:
    if not txt_path.exists():
        return None
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"pass@16:\s*([0-9]*\.?[0-9]+)", text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _compute_bon_acc_for_code(records: List[dict], num_code: int, ut_fixed: int) -> SeriesPoint:
    success = 0
    tasks = 0

    for r in records:
        case_table = np.array(r.get("case_table", []), dtype=bool)
        test_table = np.array(r.get("test_table", []), dtype=bool)
        if case_table.ndim != 2 or test_table.ndim != 2:
            continue
        if case_table.shape[0] == 0 or test_table.shape[0] == 0:
            continue

        n_code = min(int(num_code), int(case_table.shape[0]), int(test_table.shape[0]))
        if n_code <= 0:
            continue

        n_ut = min(int(ut_fixed), int(case_table.shape[1])) if case_table.shape[1] > 0 else 0
        case_slice = case_table[:n_code, :n_ut]
        pass_counts = case_slice.sum(axis=1) if n_ut > 0 else np.zeros((n_code,), dtype=int)
        best_idx = int(pass_counts.argmax()) if pass_counts.size > 0 else 0

        test_row = test_table[:n_code, :][best_idx, :]
        is_success = bool(np.all(test_row)) if test_row.size > 0 else False
        success += int(is_success)
        tasks += 1

    acc = (success / tasks) if tasks > 0 else 0.0
    return SeriesPoint(num_code=num_code, bon_acc=acc, success=success, tasks=tasks)


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _set_adaptive_ylim(ax, ys: List[float], y_pad: float, min_span: float) -> None:
    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    eff_span = max(span, min_span)
    center = (lo + hi) / 2.0
    pad = max(y_pad, eff_span * 0.12)
    lo = max(0.0, center - eff_span / 2.0 - pad)
    hi = min(1.0, center + eff_span / 2.0 + pad)
    if hi - lo < 1e-6:
        lo = max(0.0, lo - max(min_span, 0.01) / 2.0)
        hi = min(1.0, hi + max(min_span, 0.01) / 2.0)
    ax.set_ylim(lo, hi)


def _plot_line(
    path: Path,
    x: List[int],
    y: List[float],
    title: str,
    pass16: Optional[float],
    tasks_total: int,
    y_pad: float,
    min_span: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.1, 5.0), dpi=220)
    ax.plot(x, y, marker="o", linewidth=2.0, markersize=3.8, color="#1f77b4", label="BoN acc")
    if pass16 is not None:
        ax.axhline(float(pass16), color="#ff7f0e", linestyle="--", linewidth=1.5, alpha=0.95, label=f"pass@16={pass16:.3f}")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("num code", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_xlim(1, 64)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ys = list(y)
    if pass16 is not None:
        ys.append(float(pass16))
    _set_adaptive_ylim(ax, ys, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.legend(loc="best", fontsize=9)
    ax.text(0.99, 0.02, f"tasks={tasks_total}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BoN acc as code count grows from 1..64 for a single model directory.")
    parser.add_argument(
        "--root",
        default=r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation",
        help="Directory containing *_final_eval_bon_tables.json chunk files.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation\code1_to_64_ut16_plots",
        help="Output directory.",
    )
    parser.add_argument("--model-name", default="Qwen2.5-7B-Instruct", help="Name used in titles/csv.")
    parser.add_argument("--ut-fixed", type=int, default=16, help="Number of UTs kept fixed.")
    parser.add_argument("--y-pad", type=float, default=0.006, help="Lower bound for y padding.")
    parser.add_argument("--min-span", type=float, default=0.05, help="Minimum y-axis span.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    code_values = list(range(1, 65))
    ut_fixed = int(args.ut_fixed)

    chunk_files = _find_chunk_files(root)
    dataset_to_points: Dict[str, List[SeriesPoint]] = {}
    dataset_to_pass16: Dict[str, Optional[float]] = {}
    dataset_to_tasks: Dict[str, int] = {}
    all_rows: List[Dict[str, object]] = []

    for dataset, chunk_path in zip(DATASET_ORDER, chunk_files):
        txt_path = Path(str(chunk_path).replace("_bon_tables.json", ".txt"))
        pass16 = _extract_pass16_from_txt(txt_path)
        dataset_to_pass16[dataset] = pass16
        records = _load_json(chunk_path)
        points: List[SeriesPoint] = []
        for code_k in code_values:
            p = _compute_bon_acc_for_code(records, num_code=code_k, ut_fixed=ut_fixed)
            points.append(p)
            all_rows.append(
                {
                    "model": args.model_name,
                    "dataset": dataset,
                    "ut_fixed": ut_fixed,
                    "num_code": code_k,
                    "bon_acc": p.bon_acc,
                    "success": p.success,
                    "tasks": p.tasks,
                    "pass16": pass16 if pass16 is not None else "",
                    "source_chunk": str(chunk_path),
                    "source_root": str(root),
                }
            )
        dataset_to_points[dataset] = points
        dataset_to_tasks[dataset] = points[0].tasks if points else 0

        _plot_line(
            out_dir / f"{dataset}_ut{ut_fixed}_code1_64.png",
            [p.num_code for p in points],
            [p.bon_acc for p in points],
            title=f"{dataset} | {args.model_name} | UT={ut_fixed} | code=1..64",
            pass16=pass16,
            tasks_total=dataset_to_tasks[dataset],
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
        )

    _write_csv(
        out_dir / "all_datasets_ut16_code1_64.csv",
        all_rows,
        ["model", "dataset", "ut_fixed", "num_code", "bon_acc", "success", "tasks", "pass16", "source_chunk", "source_root"],
    )

    mean_rows: List[Dict[str, object]] = []
    weighted_rows: List[Dict[str, object]] = []
    pass16_vals = [dataset_to_pass16[d] for d in DATASET_ORDER if dataset_to_pass16[d] is not None]
    pass16_mean = float(np.mean(pass16_vals)) if pass16_vals else None
    total_tasks = sum(dataset_to_tasks.values())

    for code_k in code_values:
        vals = [dataset_to_points[d][code_k - 1].bon_acc for d in DATASET_ORDER]
        weights = [dataset_to_tasks[d] for d in DATASET_ORDER]
        weighted = float(np.average(vals, weights=weights)) if sum(weights) > 0 else 0.0
        mean_rows.append(
            {
                "model": args.model_name,
                "ut_fixed": ut_fixed,
                "num_code": code_k,
                "bon_acc_mean": float(np.mean(vals)),
                "pass16_mean": pass16_mean if pass16_mean is not None else "",
            }
        )
        weighted_rows.append(
            {
                "model": args.model_name,
                "ut_fixed": ut_fixed,
                "num_code": code_k,
                "bon_acc_weighted": weighted,
                "task_total_dataset": total_tasks,
                "pass16_mean": pass16_mean if pass16_mean is not None else "",
            }
        )

    _write_csv(
        out_dir / "datasets_mean_ut16_code1_64.csv",
        mean_rows,
        ["model", "ut_fixed", "num_code", "bon_acc_mean", "pass16_mean"],
    )
    _write_csv(
        out_dir / "datasets_weighted_ut16_code1_64.csv",
        weighted_rows,
        ["model", "ut_fixed", "num_code", "bon_acc_weighted", "task_total_dataset", "pass16_mean"],
    )

    _plot_line(
        out_dir / "datasets_mean_ut16_code1_64.png",
        [int(r["num_code"]) for r in mean_rows],
        [float(r["bon_acc_mean"]) for r in mean_rows],
        title=f"{args.model_name} | 4-dataset mean | UT={ut_fixed} | code=1..64",
        pass16=pass16_mean,
        tasks_total=total_tasks,
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )
    _plot_line(
        out_dir / "datasets_weighted_ut16_code1_64.png",
        [int(r["num_code"]) for r in weighted_rows],
        [float(r["bon_acc_weighted"]) for r in weighted_rows],
        title=f"{args.model_name} | 4-dataset weighted | UT={ut_fixed} | code=1..64",
        pass16=pass16_mean,
        tasks_total=total_tasks,
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )

    print(f"out_dir={out_dir}")
    print(f"weighted_plot={out_dir / 'datasets_weighted_ut16_code1_64.png'}")
    print(f"weighted_csv={out_dir / 'datasets_weighted_ut16_code1_64.csv'}")


if __name__ == "__main__":
    main()
