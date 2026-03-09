#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


ROOT_7B = Path(r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation")
ROOT_14B = Path(r"D:\Code\Temp\caseStudy\data\k=64\qwen14b_k=64_ablation_0")
OUT_DIR = Path(r"D:\Code\Temp\caseStudy\data\k=64\code16_ut1_to_64_compare_7b_14b")
CODE_FIXED = 16
UT_VALUES = list(range(1, 65))
DATASET_ORDER = ["LB", "LCB", "CC", "CF"]  # follows file name order LB_LCB_CC_CF


@dataclass
class SeriesPoint:
    num_ut: int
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

    # Ensure deterministic chunk index ordering.
    def _chunk_idx(p: Path) -> int:
        m = re.search(r"_chunk_(\d+)_", p.name)
        return int(m.group(1)) if m else 10**9

    files = sorted(files, key=_chunk_idx)
    return files[:4]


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


def _compute_bon_acc_for_ut(records: List[dict], code_fixed: int, num_ut: int) -> SeriesPoint:
    success = 0
    tasks = 0

    for r in records:
        case_table = np.array(r.get("case_table", []), dtype=bool)
        test_table = np.array(r.get("test_table", []), dtype=bool)
        if case_table.ndim != 2 or test_table.ndim != 2:
            continue
        if case_table.shape[0] == 0 or test_table.shape[0] == 0:
            continue

        n_code = min(int(code_fixed), int(case_table.shape[0]), int(test_table.shape[0]))
        if n_code <= 0:
            continue
        n_ut = min(int(num_ut), int(case_table.shape[1])) if case_table.shape[1] > 0 else 0

        case_slice = case_table[:n_code, :n_ut].copy()
        pass_counts = case_slice.sum(axis=1) if n_ut > 0 else np.zeros((n_code,), dtype=int)
        best_idx = int(pass_counts.argmax()) if pass_counts.size > 0 else 0

        test_row = test_table[:n_code, :][best_idx, :].copy()
        is_success = bool(np.all(test_row)) if test_row.size > 0 else False
        success += int(is_success)
        tasks += 1

    acc = (success / tasks) if tasks > 0 else 0.0
    return SeriesPoint(num_ut=num_ut, bon_acc=acc, success=success, tasks=tasks)


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _plot_line(
    path: Path,
    x: List[int],
    y: List[float],
    title: str,
    y_label: str = "BoN acc",
    pass16: Optional[float] = None,
    curve_label: Optional[str] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220)
    ax.plot(x, y, marker="o", linewidth=2.0, markersize=4.0, color="#1f77b4", label=(curve_label or "BoN (code=16)"))
    if pass16 is not None:
        ax.axhline(float(pass16), color="#ff7f0e", linestyle="--", linewidth=1.8, alpha=0.95, label=f"pass@16={pass16:.3f}")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("num UT", fontsize=13)
    ax.set_ylabel(y_label, fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_ylim(0.0, 1.0)
    if pass16 is not None:
        ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_overlay(
    path: Path,
    x: List[int],
    y1: List[float],
    y2: List[float],
    title: str,
    pass16_1: Optional[float] = None,
    pass16_2: Optional[float] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220)
    ax.plot(x, y1, marker="o", linewidth=2.1, markersize=4.2, color="#1f77b4", label="7B")
    ax.plot(x, y2, marker="s", linewidth=2.1, markersize=4.2, color="#d62728", label="14B")
    if pass16_1 is not None:
        ax.axhline(float(pass16_1), color="#1f77b4", linestyle="--", linewidth=1.3, alpha=0.9, label=f"7B pass@16={pass16_1:.3f}")
    if pass16_2 is not None:
        ax.axhline(float(pass16_2), color="#d62728", linestyle="--", linewidth=1.3, alpha=0.9, label=f"14B pass@16={pass16_2:.3f}")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("num UT", fontsize=13)
    ax.set_ylabel("BoN acc", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _run_one_model(model_name: str, root: Path, out_dir: Path) -> tuple[Dict[str, List[SeriesPoint]], Dict[str, Optional[float]]]:
    chunk_files = _find_chunk_files(root)
    dataset_to_points: Dict[str, List[SeriesPoint]] = {}
    dataset_to_pass16: Dict[str, Optional[float]] = {}
    all_rows: List[Dict[str, object]] = []

    for dataset, chunk_path in zip(DATASET_ORDER, chunk_files):
        txt_path = Path(str(chunk_path).replace("_bon_tables.json", ".txt"))
        pass16 = _extract_pass16_from_txt(txt_path)
        dataset_to_pass16[dataset] = pass16
        records = _load_json(chunk_path)
        points: List[SeriesPoint] = []
        for ut in UT_VALUES:
            p = _compute_bon_acc_for_ut(records, code_fixed=CODE_FIXED, num_ut=ut)
            points.append(p)
            all_rows.append(
                {
                    "model": model_name,
                    "dataset": dataset,
                    "code_fixed": CODE_FIXED,
                    "num_ut": ut,
                    "bon_acc": p.bon_acc,
                    "success": p.success,
                    "tasks": p.tasks,
                    "pass16": pass16 if pass16 is not None else "",
                    "source_chunk": str(chunk_path),
                    "source_root": str(root),
                }
            )
        dataset_to_points[dataset] = points

        csv_path = out_dir / f"{model_name}_{dataset}_code16_ut1_64.csv"
        _write_csv(
            csv_path,
            [
                {
                    "model": model_name,
                    "dataset": dataset,
                    "code_fixed": CODE_FIXED,
                    "num_ut": p.num_ut,
                    "bon_acc": p.bon_acc,
                    "success": p.success,
                    "tasks": p.tasks,
                    "pass16": pass16 if pass16 is not None else "",
                    "source_root": str(root),
                }
                for p in points
            ],
            ["model", "dataset", "code_fixed", "num_ut", "bon_acc", "success", "tasks", "pass16", "source_root"],
        )
        _plot_line(
            out_dir / f"{model_name}_{dataset}_code16_ut1_64.png",
            [p.num_ut for p in points],
            [p.bon_acc for p in points],
            title=f"{dataset} | {model_name} | code=16 | UT=1..64",
            pass16=pass16,
            curve_label=f"{model_name} BoN (code=16)",
        )

    _write_csv(
        out_dir / f"{model_name}_all_datasets_code16_ut1_64.csv",
        all_rows,
        ["model", "dataset", "code_fixed", "num_ut", "bon_acc", "success", "tasks", "pass16", "source_chunk", "source_root"],
    )

    # Per-model mean across datasets.
    mean_rows: List[Dict[str, object]] = []
    pass16_vals = [dataset_to_pass16[d] for d in DATASET_ORDER if dataset_to_pass16[d] is not None]
    pass16_mean = float(np.mean(pass16_vals)) if pass16_vals else None
    for ut in UT_VALUES:
        vals = [dataset_to_points[d][ut - 1].bon_acc for d in DATASET_ORDER]
        succ = [dataset_to_points[d][ut - 1].success for d in DATASET_ORDER]
        tsk = [dataset_to_points[d][ut - 1].tasks for d in DATASET_ORDER]
        mean_rows.append(
            {
                "model": model_name,
                "code_fixed": CODE_FIXED,
                "num_ut": ut,
                "bon_acc_mean": float(np.mean(vals)),
                "success_mean": float(np.mean(succ)),
                "tasks_mean": float(np.mean(tsk)),
                "pass16_mean": pass16_mean if pass16_mean is not None else "",
            }
        )
    _write_csv(
        out_dir / f"{model_name}_datasets_mean_code16_ut1_64.csv",
        mean_rows,
        ["model", "code_fixed", "num_ut", "bon_acc_mean", "success_mean", "tasks_mean", "pass16_mean"],
    )
    _plot_line(
        out_dir / f"{model_name}_datasets_mean_code16_ut1_64.png",
        [int(r["num_ut"]) for r in mean_rows],
        [float(r["bon_acc_mean"]) for r in mean_rows],
        title=f"{model_name} datasets mean | code=16 | UT=1..64",
        pass16=pass16_mean,
        curve_label=f"{model_name} mean BoN (code=16)",
    )

    return dataset_to_points, dataset_to_pass16


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data_7b, pass16_7b = _run_one_model("7B", ROOT_7B, OUT_DIR)
    data_14b, pass16_14b = _run_one_model("14B", ROOT_14B, OUT_DIR)

    # Overlay per dataset: 7B vs 14B.
    for dataset in DATASET_ORDER:
        x = [p.num_ut for p in data_7b[dataset]]
        y7 = [p.bon_acc for p in data_7b[dataset]]
        y14 = [p.bon_acc for p in data_14b[dataset]]
        _plot_overlay(
            OUT_DIR / f"{dataset}_7B_vs_14B_code16_ut1_64.png",
            x,
            y7,
            y14,
            title=f"{dataset} | code=16 | UT=1..64",
            pass16_1=pass16_7b.get(dataset),
            pass16_2=pass16_14b.get(dataset),
        )

    # Overlay mean.
    x = UT_VALUES
    y7_mean = [float(np.mean([data_7b[d][u - 1].bon_acc for d in DATASET_ORDER])) for u in UT_VALUES]
    y14_mean = [float(np.mean([data_14b[d][u - 1].bon_acc for d in DATASET_ORDER])) for u in UT_VALUES]
    pass16_7b_mean_vals = [pass16_7b[d] for d in DATASET_ORDER if pass16_7b.get(d) is not None]
    pass16_14b_mean_vals = [pass16_14b[d] for d in DATASET_ORDER if pass16_14b.get(d) is not None]
    pass16_7b_mean = float(np.mean(pass16_7b_mean_vals)) if pass16_7b_mean_vals else None
    pass16_14b_mean = float(np.mean(pass16_14b_mean_vals)) if pass16_14b_mean_vals else None
    _plot_overlay(
        OUT_DIR / "mean_7B_vs_14B_code16_ut1_64.png",
        x,
        y7_mean,
        y14_mean,
        title="Datasets mean | code=16 | UT=1..64",
        pass16_1=pass16_7b_mean,
        pass16_2=pass16_14b_mean,
    )

    # Consolidated CSV for both models.
    merged_rows: List[Dict[str, object]] = []
    for model_name, data_m in [("7B", data_7b), ("14B", data_14b)]:
        for dataset in DATASET_ORDER:
            for p in data_m[dataset]:
                merged_rows.append(
                    {
                        "model": model_name,
                        "dataset": dataset,
                        "code_fixed": CODE_FIXED,
                        "num_ut": p.num_ut,
                        "bon_acc": p.bon_acc,
                        "success": p.success,
                        "tasks": p.tasks,
                        "pass16": pass16_7b.get(dataset) if model_name == "7B" else pass16_14b.get(dataset),
                    }
                )
    _write_csv(
        OUT_DIR / "all_models_code16_ut1_64.csv",
        merged_rows,
        ["model", "dataset", "code_fixed", "num_ut", "bon_acc", "success", "tasks", "pass16"],
    )

    print(f"Output dir: {OUT_DIR}")


if __name__ == "__main__":
    main()
