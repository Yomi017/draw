#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


DATASET_ORDER = ["LB", "LCB", "CC", "CF"]  # follows file name order LB_LCB_CC_CF


@dataclass
class PrefixPoint:
    prefix_k: int
    acc: float
    accumulate_acc: float
    numerator: float
    denominator: float
    accumulate_num: float
    accumulate_den: float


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


def _bool_matrix(x) -> np.ndarray:
    arr = np.asarray(x, dtype=bool)
    if arr.ndim != 2:
        return np.zeros((0, 0), dtype=bool)
    return arr


def _apply_case_valid_mask(case_arr: np.ndarray, item: dict) -> np.ndarray:
    mask = item.get("case_is_valid")
    if not isinstance(mask, list):
        return case_arr
    if case_arr.shape[1] <= 0 or len(mask) < case_arr.shape[1]:
        return case_arr
    valid_idx = [j for j, v in enumerate(mask[: case_arr.shape[1]]) if bool(v)]
    if not valid_idx:
        return case_arr[:, :0]
    return case_arr[:, valid_idx].copy()


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _compute_code_prefix_curve(records: List[dict], prefix_values: List[int]) -> List[PrefixPoint]:
    numerators = {k: 0.0 for k in prefix_values}
    denominators = {k: 0.0 for k in prefix_values}
    acc_nums = {k: 0.0 for k in prefix_values}
    acc_dens = {k: 0.0 for k in prefix_values}

    for item in records:
        test_arr = _bool_matrix(item.get("test_table", []))
        if test_arr.size == 0:
            continue

        num_codes, num_hidden = int(test_arr.shape[0]), int(test_arr.shape[1])
        if num_codes <= 0 or num_hidden <= 0:
            continue

        correct_flags = test_arr.all(axis=1)
        row_pass_counts = test_arr.sum(axis=1)

        for k in prefix_values:
            n_code = min(int(k), num_codes)
            if n_code <= 0:
                continue
            numerators[k] += float(correct_flags[:n_code].sum())
            denominators[k] += float(n_code)
            acc_nums[k] += float(row_pass_counts[:n_code].sum())
            acc_dens[k] += float(n_code * num_hidden)

    return [
        PrefixPoint(
            prefix_k=k,
            acc=_safe_div(numerators[k], denominators[k]),
            accumulate_acc=_safe_div(acc_nums[k], acc_dens[k]),
            numerator=numerators[k],
            denominator=denominators[k],
            accumulate_num=acc_nums[k],
            accumulate_den=acc_dens[k],
        )
        for k in prefix_values
    ]


def _compute_ut_prefix_curve(records: List[dict], prefix_values: List[int]) -> List[PrefixPoint]:
    numerators = {k: 0.0 for k in prefix_values}
    denominators = {k: 0.0 for k in prefix_values}
    acc_nums = {k: 0.0 for k in prefix_values}
    acc_dens = {k: 0.0 for k in prefix_values}

    for item in records:
        case_arr = _bool_matrix(item.get("case_table", []))
        test_arr = _bool_matrix(item.get("test_table", []))
        if case_arr.size == 0 or test_arr.size == 0:
            continue

        n_codes = min(int(case_arr.shape[0]), int(test_arr.shape[0]))
        if n_codes <= 0:
            continue
        case_arr = case_arr[:n_codes, :]
        test_arr = test_arr[:n_codes, :]
        case_arr = _apply_case_valid_mask(case_arr, item)
        if case_arr.shape[1] <= 0:
            continue

        correct_code_idx = np.where(test_arr.all(axis=1))[0]
        if len(correct_code_idx) == 0:
            continue

        sub_case = case_arr[correct_code_idx, :]
        col_all_true = sub_case.all(axis=0)
        col_pass_counts = sub_case.sum(axis=0)
        num_correct_codes = int(sub_case.shape[0])
        num_uts = int(sub_case.shape[1])

        for k in prefix_values:
            n_ut = min(int(k), num_uts)
            if n_ut <= 0:
                continue
            numerators[k] += float(col_all_true[:n_ut].sum())
            denominators[k] += float(n_ut)
            acc_nums[k] += float(col_pass_counts[:n_ut].sum())
            acc_dens[k] += float(num_correct_codes * n_ut)

    return [
        PrefixPoint(
            prefix_k=k,
            acc=_safe_div(numerators[k], denominators[k]),
            accumulate_acc=_safe_div(acc_nums[k], acc_dens[k]),
            numerator=numerators[k],
            denominator=denominators[k],
            accumulate_num=acc_nums[k],
            accumulate_den=acc_dens[k],
        )
        for k in prefix_values
    ]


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


def _plot_curve(
    out_png: Path,
    x: List[int],
    y: List[float],
    title: str,
    x_label: str,
    y_label: str,
    task_total: int,
    y_pad: float,
    min_span: float,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.1, 5.0), dpi=220)
    ax.plot(x, y, marker="o", linewidth=2.0, markersize=3.8, color="#1f77b4")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_xlim(min(x), max(x))
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    _set_adaptive_ylim(ax, y, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.text(0.99, 0.02, f"tasks={task_total}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _curve_to_rows(
    model_name: str,
    dataset: str,
    metric: str,
    prefix_name: str,
    points: List[PrefixPoint],
    task_total: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for p in points:
        rows.append(
            {
                "model": model_name,
                "dataset": dataset,
                "metric": metric,
                prefix_name: p.prefix_k,
                "acc": p.acc,
                "accumulate_acc": p.accumulate_acc,
                "numerator": p.numerator,
                "denominator": p.denominator,
                "accumulate_num": p.accumulate_num,
                "accumulate_den": p.accumulate_den,
                "task_total": task_total,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot prefix quality curves for code acc and UT acc from final_eval_bon_tables.")
    parser.add_argument(
        "--root",
        default=r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation",
        help="Directory containing *_final_eval_bon_tables.json chunk files.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation\quality_acc_prefix_plots",
        help="Output directory.",
    )
    parser.add_argument("--model-name", default="Qwen2.5-7B-Instruct", help="Model name for titles/csv.")
    parser.add_argument("--y-pad", type=float, default=0.006, help="Lower bound for y padding.")
    parser.add_argument("--min-span", type=float, default=0.05, help="Minimum y-axis span.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix_values = list(range(1, 65))

    chunk_files = _find_chunk_files(root)
    dataset_records: Dict[str, List[dict]] = {}
    dataset_tasks: Dict[str, int] = {}
    for dataset, chunk_path in zip(DATASET_ORDER, chunk_files):
        records = _load_json(chunk_path)
        dataset_records[dataset] = records
        dataset_tasks[dataset] = len(records)

    code_rows: List[Dict[str, object]] = []
    ut_rows: List[Dict[str, object]] = []
    weighted_code_curve: List[Dict[str, object]] = []
    weighted_ut_curve: List[Dict[str, object]] = []

    all_code_points: Dict[str, List[PrefixPoint]] = {}
    all_ut_points: Dict[str, List[PrefixPoint]] = {}
    total_tasks = sum(dataset_tasks.values())

    for dataset in DATASET_ORDER:
        records = dataset_records.get(dataset, [])
        code_points = _compute_code_prefix_curve(records, prefix_values)
        ut_points = _compute_ut_prefix_curve(records, prefix_values)
        all_code_points[dataset] = code_points
        all_ut_points[dataset] = ut_points

        code_rows.extend(_curve_to_rows(args.model_name, dataset, "code_acc", "num_code", code_points, dataset_tasks[dataset]))
        ut_rows.extend(_curve_to_rows(args.model_name, dataset, "ut_acc", "num_ut", ut_points, dataset_tasks[dataset]))

        _plot_curve(
            out_dir / f"{dataset}_code_acc_code1_64.png",
            [p.prefix_k for p in code_points],
            [p.acc for p in code_points],
            title=f"{dataset} | {args.model_name} | code acc | code=1..64",
            x_label="num code",
            y_label="code acc",
            task_total=dataset_tasks[dataset],
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
        )
        _plot_curve(
            out_dir / f"{dataset}_ut_acc_ut1_64.png",
            [p.prefix_k for p in ut_points],
            [p.acc for p in ut_points],
            title=f"{dataset} | {args.model_name} | UT acc | UT=1..64",
            x_label="num UT",
            y_label="UT acc",
            task_total=dataset_tasks[dataset],
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
        )

    # Weighted overall curves by dataset task count.
    code_overall_acc: List[float] = []
    code_overall_acc_acc: List[float] = []
    ut_overall_acc: List[float] = []
    ut_overall_acc_acc: List[float] = []
    for idx, k in enumerate(prefix_values):
        w_num_code = sum(all_code_points[d][idx].numerator for d in DATASET_ORDER)
        w_den_code = sum(all_code_points[d][idx].denominator for d in DATASET_ORDER)
        w_num_code_acc = sum(all_code_points[d][idx].accumulate_num for d in DATASET_ORDER)
        w_den_code_acc = sum(all_code_points[d][idx].accumulate_den for d in DATASET_ORDER)

        w_num_ut = sum(all_ut_points[d][idx].numerator for d in DATASET_ORDER)
        w_den_ut = sum(all_ut_points[d][idx].denominator for d in DATASET_ORDER)
        w_num_ut_acc = sum(all_ut_points[d][idx].accumulate_num for d in DATASET_ORDER)
        w_den_ut_acc = sum(all_ut_points[d][idx].accumulate_den for d in DATASET_ORDER)

        code_acc = _safe_div(w_num_code, w_den_code)
        code_acc_acc = _safe_div(w_num_code_acc, w_den_code_acc)
        ut_acc = _safe_div(w_num_ut, w_den_ut)
        ut_acc_acc = _safe_div(w_num_ut_acc, w_den_ut_acc)

        code_overall_acc.append(code_acc)
        code_overall_acc_acc.append(code_acc_acc)
        ut_overall_acc.append(ut_acc)
        ut_overall_acc_acc.append(ut_acc_acc)

        weighted_code_curve.append(
            {
                "model": args.model_name,
                "metric": "code_acc",
                "num_code": k,
                "acc": code_acc,
                "accumulate_acc": code_acc_acc,
                "task_total_dataset": total_tasks,
            }
        )
        weighted_ut_curve.append(
            {
                "model": args.model_name,
                "metric": "ut_acc",
                "num_ut": k,
                "acc": ut_acc,
                "accumulate_acc": ut_acc_acc,
                "task_total_dataset": total_tasks,
            }
        )

    _plot_curve(
        out_dir / "datasets_weighted_code_acc_code1_64.png",
        prefix_values,
        code_overall_acc,
        title=f"{args.model_name} | 4-dataset weighted | code acc | code=1..64",
        x_label="num code",
        y_label="code acc",
        task_total=total_tasks,
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )
    _plot_curve(
        out_dir / "datasets_weighted_ut_acc_ut1_64.png",
        prefix_values,
        ut_overall_acc,
        title=f"{args.model_name} | 4-dataset weighted | UT acc | UT=1..64",
        x_label="num UT",
        y_label="UT acc",
        task_total=total_tasks,
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )

    _write_csv(
        out_dir / "dataset_code_acc_prefix_curves.csv",
        code_rows,
        ["model", "dataset", "metric", "num_code", "acc", "accumulate_acc", "numerator", "denominator", "accumulate_num", "accumulate_den", "task_total"],
    )
    _write_csv(
        out_dir / "dataset_ut_acc_prefix_curves.csv",
        ut_rows,
        ["model", "dataset", "metric", "num_ut", "acc", "accumulate_acc", "numerator", "denominator", "accumulate_num", "accumulate_den", "task_total"],
    )
    _write_csv(
        out_dir / "datasets_weighted_code_acc_code1_64.csv",
        weighted_code_curve,
        ["model", "metric", "num_code", "acc", "accumulate_acc", "task_total_dataset"],
    )
    _write_csv(
        out_dir / "datasets_weighted_ut_acc_ut1_64.csv",
        weighted_ut_curve,
        ["model", "metric", "num_ut", "acc", "accumulate_acc", "task_total_dataset"],
    )

    print(f"out_dir={out_dir}")
    print(f"code_plot={out_dir / 'datasets_weighted_code_acc_code1_64.png'}")
    print(f"ut_plot={out_dir / 'datasets_weighted_ut_acc_ut1_64.png'}")


if __name__ == "__main__":
    main()
