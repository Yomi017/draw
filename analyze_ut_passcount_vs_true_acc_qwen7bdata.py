#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


BASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data\Qwen7Bdata")
OUT_ROOT = BASE_ROOT / "ut_passcount_vs_true_acc_avg"
CANONICAL_DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]
MODEL_NAME = "Qwen2.5-7B-Instruct"

TITLE_FS = 18
LABEL_FS = 15
TICK_FS = 13
LEGEND_FS = 13


@dataclass
class RunAgg:
    run_name: str
    dataset: str
    buckets: DefaultDict[int, List[float]] = field(default_factory=lambda: defaultdict(list))
    tasks_total: int = 0
    tasks_with_correct_code: int = 0
    ut_total_used: int = 0


def _extract_dataset_name(exp_name: str) -> str:
    m = re.match(r"^Qwen2_5_Instruct_(.+?)_7b_\d+$", exp_name, re.IGNORECASE)
    if not m:
        return exp_name
    return m.group(1)


def _iter_experiment_dirs(root: Path) -> Iterable[Path]:
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            yield entry


def _iter_json_files(exp_dir: Path) -> Iterable[Path]:
    for p in sorted(exp_dir.glob("outputs_results_eval_*.json")):
        yield p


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
        # Some exported tables carry an all-False placeholder mask.
        # In that case we should keep the original generated UT columns.
        return case_arr
    return case_arr[:, valid_idx].copy()


def _compute_task_ut_points(item: dict) -> Tuple[List[Tuple[int, float]], bool]:
    case_arr = _bool_matrix(item.get("case_bool_table"))
    test_arr = _bool_matrix(item.get("test_bool_table"))
    if case_arr.size == 0 or test_arr.size == 0:
        return [], False

    n_codes = min(case_arr.shape[0], test_arr.shape[0])
    if n_codes <= 0:
        return [], False

    case_arr = case_arr[:n_codes, :]
    test_arr = test_arr[:n_codes, :]
    case_arr = _apply_case_valid_mask(case_arr, item)
    if case_arr.shape[1] == 0:
        return [], False

    correct_code_idx = np.where(test_arr.all(axis=1))[0]
    if len(correct_code_idx) == 0:
        return [], False

    points: List[Tuple[int, float]] = []
    for j in range(case_arr.shape[1]):
        pass_count = int(case_arr[:, j].sum())
        ut_true_acc = float(case_arr[correct_code_idx, j].mean())
        points.append((pass_count, ut_true_acc))
    return points, True


def _curve_from_agg(agg: RunAgg) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for pass_count, vals in sorted(agg.buckets.items()):
        if vals:
            out[pass_count] = float(np.mean(np.asarray(vals, dtype=float)))
    return out


def _task_total_unique(run_aggs: Sequence[RunAgg]) -> int:
    values = [int(r.tasks_total) for r in run_aggs if int(r.tasks_total) > 0]
    if not values:
        return 0
    c = Counter(values)
    return int(max(c.items(), key=lambda kv: (kv[1], kv[0]))[0])


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _plot_curve(
    rows: Sequence[dict],
    out_png: Path,
    *,
    title: str,
    y_field: str,
    label: str,
    use_fold: bool,
) -> None:
    if not rows:
        return

    def fold_y(v: float) -> float:
        cf_lo, cf_hi, cf_ratio = 0.1, 0.8, 0.08
        if v <= cf_lo:
            return v
        if v < cf_hi:
            return cf_lo + (v - cf_lo) * cf_ratio
        return cf_lo + (cf_hi - cf_lo) * cf_ratio + (v - cf_hi)

    xs = [int(r["pass_count"]) for r in rows]
    y_raw = [float(r[y_field]) for r in rows]
    ys = [fold_y(v) for v in y_raw] if use_fold else y_raw

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=220)
    ax.scatter(xs, ys, s=42, color="#1f77b4", marker="o", alpha=0.92, label=label)
    ax.plot(xs, ys, color="#1f77b4", alpha=0.55, linewidth=1.8)
    ax.set_title(title, fontsize=TITLE_FS)
    ax.set_xlabel("UT pass_count (how many codes pass this UT)", fontsize=LABEL_FS)
    if use_fold:
        tick_real = [0.0, 0.1, 0.8, 0.9, 1.0]
        tick_plot = [fold_y(t) for t in tick_real]
        ax.set_yticks(tick_plot)
        ax.set_yticklabels([f"{t:.1f}" for t in tick_real])
        ax.set_ylim(0.0, tick_plot[-1] + 0.02)
        ax.set_ylabel("Average UT true accuracy (CF: 0.1-0.8 folded)", fontsize=LABEL_FS)
    else:
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("Average UT true accuracy", fontsize=LABEL_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="best", fontsize=LEGEND_FS)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    run_aggs: List[RunAgg] = []
    for exp_dir in _iter_experiment_dirs(BASE_ROOT):
        dataset = _extract_dataset_name(exp_dir.name)
        agg = RunAgg(run_name=exp_dir.name, dataset=dataset)
        for json_path in _iter_json_files(exp_dir):
            items = _load_items(json_path)
            for item in items:
                agg.tasks_total += 1
                points, has_correct_code = _compute_task_ut_points(item)
                if not has_correct_code:
                    continue
                agg.tasks_with_correct_code += 1
                for pass_count, ut_true_acc in points:
                    agg.buckets[pass_count].append(ut_true_acc)
                    agg.ut_total_used += 1
        run_aggs.append(agg)

    run_aggs = [r for r in run_aggs if r.tasks_total > 0]
    runs_dir = OUT_ROOT / "runs_csv"
    dataset_dir = OUT_ROOT / "dataset_avg_csv"
    plots_dataset_dir = OUT_ROOT / "plots_datasets"
    plots_average_dir = OUT_ROOT / "plots_average4"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    run_index_rows: List[Dict[str, object]] = []
    for agg in run_aggs:
        curve = _curve_from_agg(agg)
        rows = []
        for pass_count in sorted(curve.keys()):
            rows.append(
                {
                    "model": MODEL_NAME,
                    "dataset": agg.dataset,
                    "run": agg.run_name,
                    "pass_count": pass_count,
                    "avg_ut_true_acc": curve[pass_count],
                    "tasks_total": agg.tasks_total,
                    "tasks_with_correct_code": agg.tasks_with_correct_code,
                    "ut_total_used": agg.ut_total_used,
                }
            )
        _write_csv(
            runs_dir / f"{agg.run_name}.csv",
            rows,
            [
                "model",
                "dataset",
                "run",
                "pass_count",
                "avg_ut_true_acc",
                "tasks_total",
                "tasks_with_correct_code",
                "ut_total_used",
            ],
        )
        run_index_rows.append(
            {
                "model": MODEL_NAME,
                "dataset": agg.dataset,
                "run": agg.run_name,
                "tasks_total": agg.tasks_total,
                "tasks_with_correct_code": agg.tasks_with_correct_code,
                "ut_total_used": agg.ut_total_used,
            }
        )

    _write_csv(
        OUT_ROOT / "_run_index.csv",
        run_index_rows,
        ["model", "dataset", "run", "tasks_total", "tasks_with_correct_code", "ut_total_used"],
    )

    dataset_groups: Dict[str, List[RunAgg]] = defaultdict(list)
    for agg in run_aggs:
        dataset_groups[agg.dataset].append(agg)

    dataset_avg_curves: Dict[str, Dict[int, float]] = {}
    dataset_weights: Dict[str, int] = {}
    dataset_index_rows: List[Dict[str, object]] = []

    for dataset in CANONICAL_DATASETS:
        aggs = dataset_groups.get(dataset, [])
        if not aggs:
            continue
        curve_by_run = {agg.run_name: _curve_from_agg(agg) for agg in aggs}
        pass_counts = sorted({pc for curve in curve_by_run.values() for pc in curve.keys()})
        avg_rows: List[Dict[str, object]] = []
        avg_curve: Dict[int, float] = {}
        for pc in pass_counts:
            vals = [curve[pc] for curve in curve_by_run.values() if pc in curve]
            if not vals:
                continue
            mean_v = float(np.mean(np.asarray(vals, dtype=float)))
            avg_curve[pc] = mean_v
            row: Dict[str, object] = {
                "model": MODEL_NAME,
                "dataset": dataset,
                "pass_count": pc,
                "avg_ut_true_acc": mean_v,
                "experiment_count": len(aggs),
                "tasks_total_unique": _task_total_unique(aggs),
                "runs_contributing": "|".join(sorted(curve_by_run.keys())),
            }
            for run_name, curve in sorted(curve_by_run.items()):
                row[f"avg_ut_true_acc_{run_name}"] = curve.get(pc, "")
            avg_rows.append(row)

        dataset_avg_curves[dataset] = avg_curve
        dataset_weights[dataset] = _task_total_unique(aggs)
        extra_run_cols = [f"avg_ut_true_acc_{agg.run_name}" for agg in sorted(aggs, key=lambda x: x.run_name)]
        _write_csv(
            dataset_dir / f"{dataset}.csv",
            avg_rows,
            [
                "model",
                "dataset",
                "pass_count",
                "avg_ut_true_acc",
                "experiment_count",
                "tasks_total_unique",
                "runs_contributing",
                *extra_run_cols,
            ],
        )
        _plot_curve(
            avg_rows,
            plots_dataset_dir / f"{dataset}_ut_passcount_vs_true_acc_avg.png",
            title=f"{dataset} | run-averaged",
            y_field="avg_ut_true_acc",
            label=f"{MODEL_NAME} (run avg)",
            use_fold=False,
        )
        dataset_index_rows.append(
            {
                "dataset": dataset,
                "experiment_count": len(aggs),
                "tasks_total_unique": dataset_weights[dataset],
                "runs": "|".join(sorted(curve_by_run.keys())),
            }
        )

    _write_csv(
        OUT_ROOT / "_dataset_avg_index.csv",
        dataset_index_rows,
        ["dataset", "experiment_count", "tasks_total_unique", "runs"],
    )

    overall_rows_detail: List[Dict[str, object]] = []
    overall_curve_rows: List[Dict[str, object]] = []
    for dataset in CANONICAL_DATASETS:
        if dataset not in dataset_avg_curves:
            continue
        overall_rows_detail.append(
            {
                "row_type": "dataset_weight",
                "model": MODEL_NAME,
                "dataset": dataset,
                "tasks_total_unique": dataset_weights.get(dataset, 0),
                "experiment_count": len(dataset_groups.get(dataset, [])),
                "pass_count": "",
                "avg_ut_true_acc_weighted": "",
                "weight_sum_for_pass_count": "",
                "datasets_contributing": "",
            }
        )

    all_pass_counts = sorted({pc for curve in dataset_avg_curves.values() for pc in curve.keys()})
    for pc in all_pass_counts:
        num = 0.0
        den = 0.0
        contributing: List[str] = []
        for dataset, curve in dataset_avg_curves.items():
            if pc not in curve:
                continue
            w = float(dataset_weights.get(dataset, 0))
            if w <= 0:
                continue
            num += w * float(curve[pc])
            den += w
            contributing.append(dataset)
        if den <= 0:
            continue
        overall_curve_rows.append(
            {
                "row_type": "weighted_curve",
                "model": MODEL_NAME,
                "dataset": "Average4WeightedByTaskProportion",
                "tasks_total_unique": "",
                "experiment_count": "",
                "pass_count": pc,
                "avg_ut_true_acc_weighted": num / den,
                "weight_sum_for_pass_count": den,
                "datasets_contributing": "|".join(sorted(contributing)),
            }
        )

    overall_csv = OUT_ROOT / "_average_4datasets_weighted_by_dataset_tasks.csv"
    _write_csv(
        overall_csv,
        overall_rows_detail + overall_curve_rows,
        [
            "row_type",
            "model",
            "dataset",
            "tasks_total_unique",
            "experiment_count",
            "pass_count",
            "avg_ut_true_acc_weighted",
            "weight_sum_for_pass_count",
            "datasets_contributing",
        ],
    )
    _plot_curve(
        overall_curve_rows,
        plots_average_dir / "Average4_weighted_ut_passcount_vs_true_acc.png",
        title="Qwen7Bdata | Average4 weighted by dataset tasks",
        y_field="avg_ut_true_acc_weighted",
        label=f"{MODEL_NAME} (dataset-run avg)",
        use_fold=False,
    )

    print(f"base_root={BASE_ROOT}")
    print(f"out_root={OUT_ROOT}")
    print(f"num_runs={len(run_aggs)}")
    print(f"num_datasets={len(dataset_avg_curves)}")
    print(f"overall_csv={overall_csv}")


if __name__ == "__main__":
    main()
