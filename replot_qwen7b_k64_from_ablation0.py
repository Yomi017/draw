#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation_0")
OUT_BON = ROOT / "bon_k1_to_64_plots"
OUT_3RUN = Path(r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_lcb_3runs_plots")
RUN_TAG = "ablation_0"
DATASET_ORDER = ["LB", "LCB", "CC", "CF"]  # from file name pattern LB_LCB_CC_CF
K_VALUES = list(range(1, 65))


def _chunk_idx(p: Path) -> int:
    m = re.search(r"_chunk_(\d+)_", p.name)
    return int(m.group(1)) if m else 10**9


def _find_chunk_files(root: Path) -> List[Path]:
    files = sorted(root.glob("*_chunk_*_final_eval_bon_tables.json"), key=_chunk_idx)
    if len(files) < 4:
        raise FileNotFoundError(f"Expected >=4 chunk json files in {root}, found {len(files)}")
    return files[:4]


def _load_records(path: Path) -> List[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return []


def _compute_bon_for_k(records: List[dict], k: int) -> Tuple[float, int, int]:
    success = 0
    tasks = 0
    for r in records:
        case_table = np.array(r.get("case_table", []), dtype=bool)
        test_table = np.array(r.get("test_table", []), dtype=bool)
        if case_table.ndim != 2 or test_table.ndim != 2:
            continue
        if case_table.shape[0] == 0 or test_table.shape[0] == 0:
            continue

        n_code = min(int(k), int(case_table.shape[0]), int(test_table.shape[0]))
        if n_code <= 0:
            continue

        case_slice = case_table[:n_code, :]
        pass_counts = case_slice.sum(axis=1) if case_slice.shape[1] > 0 else np.zeros((n_code,), dtype=int)
        best_idx = int(pass_counts.argmax()) if pass_counts.size > 0 else 0
        test_row = test_table[:n_code, :][best_idx, :]
        success += int(bool(np.all(test_row)) if test_row.size > 0 else False)
        tasks += 1

    acc = (success / tasks) if tasks > 0 else 0.0
    return acc, success, tasks


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _plot_single(path: Path, x: List[int], y: List[float], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=220)
    ax.plot(x, y, marker="o", linewidth=2.2, markersize=4.2, color="#2C7FB8")
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("k", fontsize=14)
    ax.set_ylabel("BoN acc", fontsize=14)
    ax.set_xlim(1, 64)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 64])
    ymin = max(0.0, float(min(y)) - 0.03)
    ymax = min(1.0, float(max(y)) + 0.03)
    if ymax - ymin < 0.08:
        ymax = min(1.0, ymin + 0.08)
    ax.set_ylim(ymin, ymax)
    ax.tick_params(axis="both", labelsize=12.5)
    ax.grid(True, linestyle="-", alpha=0.65, linewidth=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_overlay(path: Path, x: List[int], curves: Dict[str, List[float]], y_mean: List[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=220)
    colors = {"ablation_0": "#2C7FB8", "ablation_1": "#D62728", "ablation_2_0": "#2CA02C"}
    for run_name in ["ablation_0", "ablation_1", "ablation_2_0"]:
        ys = curves.get(run_name, [])
        if ys:
            ax.plot(x, ys, linewidth=2.1, label=run_name, color=colors.get(run_name, None))
    ax.plot(x, y_mean, linewidth=2.0, linestyle="--", label="mean", color="#9467BD")
    ax.set_title("LCB ordinary BoN (k=1..64): 3 runs overlay", fontsize=16)
    ax.set_xlabel("k", fontsize=14)
    ax.set_ylabel("BoN acc", fontsize=14)
    ax.set_xlim(1, 64)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 64])
    all_vals = [v for ys in curves.values() for v in ys] + list(y_mean)
    ymin = max(0.0, float(min(all_vals)) - 0.03)
    ymax = min(1.0, float(max(all_vals)) + 0.03)
    if ymax - ymin < 0.08:
        ymax = min(1.0, ymin + 0.08)
    ax.set_ylim(ymin, ymax)
    ax.tick_params(axis="both", labelsize=12.5)
    ax.legend(loc="upper right", fontsize=12)
    ax.grid(True, linestyle="-", alpha=0.65, linewidth=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _load_run_curve(csv_path: Path) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not csv_path.exists():
        return out
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = str(r.get("k", "")).strip()
            v = str(r.get("bon_acc", "")).strip()
            if not k or not v:
                continue
            out[int(float(k))] = float(v)
    return out


def main() -> None:
    chunk_files = _find_chunk_files(ROOT)
    dataset_rows: Dict[str, List[Dict[str, object]]] = {}

    for dataset, path in zip(DATASET_ORDER, chunk_files):
        records = _load_records(path)
        rows: List[Dict[str, object]] = []
        for k in K_VALUES:
            acc, success, tasks = _compute_bon_for_k(records, k)
            rows.append({"dataset": dataset, "k": k, "bon_acc": acc, "success": success, "tasks": tasks})
        dataset_rows[dataset] = rows

        _write_csv(
            OUT_BON / f"{dataset}_bon_k1_64.csv",
            rows,
            fieldnames=["dataset", "k", "bon_acc", "success", "tasks"],
        )
        _plot_single(
            OUT_BON / f"{dataset}_bon_k1_64.png",
            x=[int(r["k"]) for r in rows],
            y=[float(r["bon_acc"]) for r in rows],
            title=f"{dataset}: ordinary BoN (k=1..64)",
        )

    # Mean across datasets.
    mean_rows: List[Dict[str, object]] = []
    for k in K_VALUES:
        vals = [float(dataset_rows[d][k - 1]["bon_acc"]) for d in DATASET_ORDER]
        tasks = [int(dataset_rows[d][k - 1]["tasks"]) for d in DATASET_ORDER]
        w = np.array(tasks, dtype=float)
        v = np.array(vals, dtype=float)
        weighted = float((v * w).sum() / w.sum()) if float(w.sum()) > 0 else 0.0
        row: Dict[str, object] = {"k": k}
        for d in DATASET_ORDER:
            row[f"bon_acc_{d}"] = float(dataset_rows[d][k - 1]["bon_acc"])
            row[f"tasks_{d}"] = int(dataset_rows[d][k - 1]["tasks"])
        row["bon_acc_mean"] = float(np.mean(vals))
        row["bon_acc_weighted"] = weighted
        mean_rows.append(row)

    _write_csv(
        OUT_BON / "datasets_mean_bon_k1_64.csv",
        mean_rows,
        fieldnames=[
            "k",
            "bon_acc_LB",
            "tasks_LB",
            "bon_acc_LCB",
            "tasks_LCB",
            "bon_acc_CC",
            "tasks_CC",
            "bon_acc_CF",
            "tasks_CF",
            "bon_acc_mean",
            "bon_acc_weighted",
        ],
    )
    _plot_single(
        OUT_BON / "datasets_mean_bon_k1_64.png",
        x=[int(r["k"]) for r in mean_rows],
        y=[float(r["bon_acc_mean"]) for r in mean_rows],
        title="Datasets mean: ordinary BoN (k=1..64)",
    )

    # Update qwen7b_lcb_3runs_plots: ablation_0 single + 3-run overlay.
    OUT_3RUN.mkdir(parents=True, exist_ok=True)
    lcb_rows = [
        {
            "run": RUN_TAG,
            "k": int(r["k"]),
            "bon_acc": float(r["bon_acc"]),
            "success": int(r["success"]),
            "tasks": int(r["tasks"]),
        }
        for r in dataset_rows["LCB"]
    ]
    _write_csv(
        OUT_3RUN / "LCB_ablation_0_bon_k1_64.csv",
        lcb_rows,
        fieldnames=["run", "k", "bon_acc", "success", "tasks"],
    )
    _plot_single(
        OUT_3RUN / "LCB_ablation_0_bon_k1_64.png",
        x=[int(r["k"]) for r in dataset_rows["LCB"]],
        y=[float(r["bon_acc"]) for r in dataset_rows["LCB"]],
        title="LCB ordinary BoN (k=1..64) - ablation_0",
    )

    run_curves: Dict[str, Dict[int, float]] = {
        "ablation_0": {int(r["k"]): float(r["bon_acc"]) for r in dataset_rows["LCB"]},
        "ablation_1": _load_run_curve(OUT_3RUN / "LCB_ablation_1_bon_k1_64.csv"),
        "ablation_2_0": _load_run_curve(OUT_3RUN / "LCB_ablation_2_0_bon_k1_64.csv"),
    }
    overlay_rows: List[Dict[str, object]] = []
    y_overlay: Dict[str, List[float]] = {"ablation_0": [], "ablation_1": [], "ablation_2_0": []}
    y_mean: List[float] = []
    for k in K_VALUES:
        vals = []
        row: Dict[str, object] = {"k": k}
        for run_name in ["ablation_0", "ablation_1", "ablation_2_0"]:
            vv = run_curves.get(run_name, {}).get(k)
            row[f"bon_acc_{run_name}"] = "" if vv is None else vv
            if vv is not None:
                vals.append(float(vv))
                y_overlay[run_name].append(float(vv))
            else:
                y_overlay[run_name].append(np.nan)
        row["bon_acc_mean"] = float(np.mean(vals)) if vals else np.nan
        y_mean.append(float(row["bon_acc_mean"]) if vals else np.nan)
        overlay_rows.append(row)

    _write_csv(
        OUT_3RUN / "LCB_3runs_bon_k1_64_overlay.csv",
        overlay_rows,
        fieldnames=["k", "bon_acc_ablation_0", "bon_acc_ablation_1", "bon_acc_ablation_2_0", "bon_acc_mean"],
    )

    # Replace NaN with linear interpolation for plotting continuity.
    for key in list(y_overlay.keys()) + ["mean"]:
        ys = y_overlay[key] if key != "mean" else y_mean
        arr = np.array(ys, dtype=float)
        if np.any(np.isnan(arr)):
            idx = np.arange(arr.size)
            valid = np.isfinite(arr)
            if np.any(valid):
                arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
            else:
                arr[:] = 0.0
        if key == "mean":
            y_mean = arr.tolist()
        else:
            y_overlay[key] = arr.tolist()

    _plot_overlay(
        OUT_3RUN / "LCB_3runs_bon_k1_64_overlay.png",
        x=K_VALUES,
        curves=y_overlay,
        y_mean=y_mean,
    )

    print(f"Replotted from: {ROOT}")
    print(f"Wrote: {OUT_BON}")
    print(f"Wrote: {OUT_3RUN}")


if __name__ == "__main__":
    main()
