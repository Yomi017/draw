#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

import ablate_random_ut_cluster_count as ab


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
OUTPUT_BASE = CASE_ROOT / "cluster_size_correct_wrong"


@dataclass
class ClusterSizeAgg:
    correct_buckets: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))
    wrong_buckets: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))
    # Task-equal-weighted buckets (each task contributes total weight 1 after filtering).
    correct_buckets_task_weighted: DefaultDict[int, float] = field(default_factory=lambda: defaultdict(float))
    wrong_buckets_task_weighted: DefaultDict[int, float] = field(default_factory=lambda: defaultdict(float))
    correct_count: int = 0
    wrong_count: int = 0
    correct_sum: int = 0
    wrong_sum: int = 0
    correct_weight_sum: float = 0.0
    wrong_weight_sum: float = 0.0
    correct_weighted_cluster_sum: float = 0.0
    wrong_weighted_cluster_sum: float = 0.0
    tasks_total: int = 0
    tasks_with_clustering: int = 0


def _parse_rounds(rounds_text: str) -> List[int]:
    rounds: List[int] = []
    for part in str(rounds_text).split(","):
        p = part.strip()
        if not p:
            continue
        idx = int(p)
        if idx < 0:
            continue
        rounds.append(idx)
    return sorted(set(rounds))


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


def _iter_experiment_dirs(model_root: Path) -> Iterable[Path]:
    for entry in model_root.iterdir():
        if not entry.is_dir():
            continue
        if entry.name.lower() == "plots":
            continue
        yield entry


def _iter_round_files(exp_dir: Path, round_idx: int) -> Iterable[Path]:
    pattern = str(exp_dir / "self_play_v2_rounds" / f"round_{round_idx:02d}*.json")
    for p in sorted(glob.glob(pattern)):
        yield Path(p)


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


def _cluster_sizes_for_top_candidates(
    st: ab.TaskState,
    k_inputs: int,
    cluster_max_diff: int,
) -> Dict[int, int]:
    pass_counts = st.pass_counts_current
    if not pass_counts:
        return {}
    max_pass = max(pass_counts)
    top_candidates = [idx for idx, cnt in enumerate(pass_counts) if cnt == max_pass]
    if len(top_candidates) < 2:
        return {}

    active_outputs: List[List[str]] = []
    for code_idx in top_candidates:
        row = st.random_outputs_current[code_idx]
        sliced = row[:k_inputs] if k_inputs >= 0 else row
        active_outputs.append([ab._normalize_output(x) for x in sliced])

    error_masks = ab._build_error_masks(active_outputs)
    clusters = ab._cluster_outputs(active_outputs, cluster_max_diff, error_masks=error_masks)
    if not clusters:
        return {}

    size_by_local: Dict[int, int] = {}
    for cl in clusters:
        sz = len(cl)
        for local_idx in cl:
            size_by_local[local_idx] = sz

    out: Dict[int, int] = {}
    for local_idx, code_idx in enumerate(top_candidates):
        out[code_idx] = int(size_by_local.get(local_idx, 1))
    return out


def _write_dataset_csv(path: Path, model: str, dataset: str, agg: ClusterSizeAgg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    correct_den = max(1, agg.correct_count)
    wrong_den = max(1, agg.wrong_count)
    correct_w_den = max(1e-12, float(agg.correct_weight_sum))
    wrong_w_den = max(1e-12, float(agg.wrong_weight_sum))
    all_sizes = sorted(
        set(agg.correct_buckets.keys())
        | set(agg.wrong_buckets.keys())
        | set(agg.correct_buckets_task_weighted.keys())
        | set(agg.wrong_buckets_task_weighted.keys())
    )
    rows: List[dict] = []
    for sz in all_sizes:
        c_cnt = int(agg.correct_buckets.get(sz, 0))
        w_cnt = int(agg.wrong_buckets.get(sz, 0))
        c_w = float(agg.correct_buckets_task_weighted.get(sz, 0.0))
        w_w = float(agg.wrong_buckets_task_weighted.get(sz, 0.0))
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "cluster_size": sz,
                "correct_count": c_cnt,
                "wrong_count": w_cnt,
                "correct_ratio": c_cnt / float(correct_den),
                "wrong_ratio": w_cnt / float(wrong_den),
                "correct_mean_cluster_size": (agg.correct_sum / float(agg.correct_count)) if agg.correct_count else 0.0,
                "wrong_mean_cluster_size": (agg.wrong_sum / float(agg.wrong_count)) if agg.wrong_count else 0.0,
                "correct_weighted_mass": c_w,
                "wrong_weighted_mass": w_w,
                "correct_ratio_task_weighted": c_w / correct_w_den,
                "wrong_ratio_task_weighted": w_w / wrong_w_den,
                "correct_mean_cluster_size_task_weighted": (agg.correct_weighted_cluster_sum / correct_w_den),
                "wrong_mean_cluster_size_task_weighted": (agg.wrong_weighted_cluster_sum / wrong_w_den),
                "tasks_total": agg.tasks_total,
                "tasks_with_clustering": agg.tasks_with_clustering,
                "correct_samples": agg.correct_count,
                "wrong_samples": agg.wrong_count,
            }
        )

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "dataset",
                "cluster_size",
                "correct_count",
                "wrong_count",
                "correct_ratio",
                "wrong_ratio",
                "correct_mean_cluster_size",
                "wrong_mean_cluster_size",
                "correct_weighted_mass",
                "wrong_weighted_mass",
                "correct_ratio_task_weighted",
                "wrong_ratio_task_weighted",
                "correct_mean_cluster_size_task_weighted",
                "wrong_mean_cluster_size_task_weighted",
                "tasks_total",
                "tasks_with_clustering",
                "correct_samples",
                "wrong_samples",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_distribution(dataset: str, model: str, agg: ClusterSizeAgg, out_path: Path, round_idx: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_sizes = sorted(set(agg.correct_buckets.keys()) | set(agg.wrong_buckets.keys()))
    if not all_sizes:
        return

    c_den = max(1, agg.correct_count)
    w_den = max(1, agg.wrong_count)
    x = np.array(all_sizes, dtype=float)
    c_ratio = np.array([agg.correct_buckets.get(int(s), 0) / float(c_den) for s in all_sizes], dtype=float)
    w_ratio = np.array([agg.wrong_buckets.get(int(s), 0) / float(w_den) for s in all_sizes], dtype=float)

    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=220)
    ax.bar(x - 0.18, c_ratio, width=0.36, color="#4c78a8", alpha=0.80, label="Correct sample cluster-size dist")
    ax.bar(x + 0.18, w_ratio, width=0.36, color="#e45756", alpha=0.75, label="Wrong sample cluster-size dist")

    c_mean = (agg.correct_sum / float(agg.correct_count)) if agg.correct_count else 0.0
    w_mean = (agg.wrong_sum / float(agg.wrong_count)) if agg.wrong_count else 0.0
    ax.axvline(c_mean, color="#1f4e79", linestyle="-", linewidth=1.2, alpha=0.9, label=f"Correct mean={c_mean:.2f}")
    ax.axvline(w_mean, color="#b22222", linestyle="--", linewidth=1.2, alpha=0.9, label=f"Wrong mean={w_mean:.2f}")

    ax.set_title(f"{dataset} | {model} | Round {round_idx:02d}", fontsize=8)
    ax.set_xlabel("Cluster size (within top-pass tie)")
    ax.set_ylabel("Ratio")
    ax.set_xticks(all_sizes)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _weighted_kde_from_buckets(
    buckets: Dict[int, int],
    x_grid: np.ndarray,
    bandwidth: float = 0.55,
) -> np.ndarray:
    if not buckets:
        return np.zeros_like(x_grid, dtype=float)
    xs = np.array(sorted(buckets.keys()), dtype=float)
    ws = np.array([float(buckets[int(x)]) for x in xs], dtype=float)
    w_sum = float(ws.sum())
    if w_sum <= 0:
        return np.zeros_like(x_grid, dtype=float)
    bw = max(float(bandwidth), 1e-3)
    diff = (x_grid[:, None] - xs[None, :]) / bw
    kernel = np.exp(-0.5 * diff * diff) / np.sqrt(2.0 * np.pi)
    density = (kernel * ws[None, :]).sum(axis=1) / (w_sum * bw)
    return density


def _plot_density_overlay(dataset: str, model: str, agg: ClusterSizeAgg, out_path: Path, round_idx: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_sizes = sorted(set(agg.correct_buckets.keys()) | set(agg.wrong_buckets.keys()))
    if not all_sizes:
        return

    x_min = max(0.5, float(min(all_sizes)) - 0.7)
    x_max = float(max(all_sizes)) + 0.7
    x_grid = np.linspace(x_min, x_max, 640)
    y_correct = _weighted_kde_from_buckets(agg.correct_buckets, x_grid, bandwidth=0.55)
    y_wrong = _weighted_kde_from_buckets(agg.wrong_buckets, x_grid, bandwidth=0.55)

    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=220)
    if np.any(y_correct > 0):
        ax.fill_between(x_grid, y_correct, color="#4f67ff", alpha=0.55, label="Correct")
        ax.plot(x_grid, y_correct, color="#3048d4", linewidth=1.3)
    if np.any(y_wrong > 0):
        ax.fill_between(x_grid, y_wrong, color="#ff6b6b", alpha=0.55, label="Wrong")
        ax.plot(x_grid, y_wrong, color="#d62728", linewidth=1.3)

    c_mean = (agg.correct_sum / float(agg.correct_count)) if agg.correct_count else 0.0
    w_mean = (agg.wrong_sum / float(agg.wrong_count)) if agg.wrong_count else 0.0
    if c_mean > 0:
        ax.axvline(c_mean, color="#3048d4", linestyle="-", linewidth=1.0, alpha=0.9)
    if w_mean > 0:
        ax.axvline(w_mean, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.9)

    ax.set_title(f"{dataset} | {model} | Round {round_idx:02d}", fontsize=8)
    ax.set_xlabel("Cluster size (within top-pass tie)")
    ax.set_ylabel("Density")
    # Show only observed cluster sizes to avoid phantom ticks like 16 after filtering.
    ax.set_xticks(all_sizes)
    ax.set_xlim(float(min(all_sizes)) - 0.5, float(max(all_sizes)) + 0.5)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_density_overlay_task_weighted(
    dataset: str,
    model: str,
    agg: ClusterSizeAgg,
    out_path: Path,
    round_idx: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_sizes = sorted(
        set(agg.correct_buckets_task_weighted.keys()) | set(agg.wrong_buckets_task_weighted.keys())
    )
    if not all_sizes:
        return

    x_min = max(0.5, float(min(all_sizes)) - 0.7)
    x_max = float(max(all_sizes)) + 0.7
    x_grid = np.linspace(x_min, x_max, 640)
    y_correct = _weighted_kde_from_buckets(agg.correct_buckets_task_weighted, x_grid, bandwidth=0.55)
    y_wrong = _weighted_kde_from_buckets(agg.wrong_buckets_task_weighted, x_grid, bandwidth=0.55)

    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=220)
    if np.any(y_correct > 0):
        ax.fill_between(x_grid, y_correct, color="#4f67ff", alpha=0.55, label="Correct (task-weighted)")
        ax.plot(x_grid, y_correct, color="#3048d4", linewidth=1.3)
    if np.any(y_wrong > 0):
        ax.fill_between(x_grid, y_wrong, color="#ff6b6b", alpha=0.55, label="Wrong (task-weighted)")
        ax.plot(x_grid, y_wrong, color="#d62728", linewidth=1.3)

    c_w_den = max(1e-12, float(agg.correct_weight_sum))
    w_w_den = max(1e-12, float(agg.wrong_weight_sum))
    c_mean = agg.correct_weighted_cluster_sum / c_w_den
    w_mean = agg.wrong_weighted_cluster_sum / w_w_den
    if c_mean > 0:
        ax.axvline(c_mean, color="#3048d4", linestyle="-", linewidth=1.0, alpha=0.9)
    if w_mean > 0:
        ax.axvline(w_mean, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.9)

    ax.set_title(f"{dataset} | {model} | Round {round_idx:02d} (task-weighted)", fontsize=8)
    ax.set_xlabel("Cluster size (within top-pass tie)")
    ax.set_ylabel("Density")
    ax.set_xticks(all_sizes)
    ax.set_xlim(float(min(all_sizes)) - 0.5, float(max(all_sizes)) + 0.5)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_one_round(round_idx: int, k_inputs: int, cluster_max_diff: int, exclude_cluster_size: int) -> None:
    output_root = OUTPUT_BASE / f"round_{round_idx:02d}"
    output_root.mkdir(parents=True, exist_ok=True)

    agg_all: Dict[str, Dict[str, ClusterSizeAgg]] = {
        model: defaultdict(ClusterSizeAgg) for model in MODEL_DIRS
    }
    used_json_files = 0

    for model_dir in MODEL_DIRS:
        model_root = CASE_ROOT / model_dir
        if not model_root.exists():
            continue
        for exp_dir in _iter_experiment_dirs(model_root):
            dataset = _extract_dataset_name(exp_dir.name, model_dir)
            ds_agg = agg_all[model_dir][dataset]
            for json_path in _iter_round_files(exp_dir, round_idx):
                used_json_files += 1
                items = _load_items(json_path)
                for item in items:
                    st = ab._extract_task_state(item)
                    if st is None:
                        continue
                    ds_agg.tasks_total += 1
                    size_by_code = _cluster_sizes_for_top_candidates(
                        st,
                        k_inputs=k_inputs,
                        cluster_max_diff=cluster_max_diff,
                    )
                    if not size_by_code:
                        continue
                    kept_any = False
                    kept_code_items = [
                        (code_idx, cluster_size)
                        for code_idx, cluster_size in size_by_code.items()
                        if int(cluster_size) != int(exclude_cluster_size)
                    ]
                    if not kept_code_items:
                        continue
                    task_weight = 1.0 / float(len(kept_code_items))
                    for code_idx, cluster_size in kept_code_items:
                        if int(cluster_size) == int(exclude_cluster_size):
                            continue
                        kept_any = True
                        is_correct = ab._row_all_true(st.test_rows_current, code_idx)
                        if is_correct:
                            ds_agg.correct_buckets[cluster_size] += 1
                            ds_agg.correct_count += 1
                            ds_agg.correct_sum += cluster_size
                            ds_agg.correct_buckets_task_weighted[cluster_size] += task_weight
                            ds_agg.correct_weight_sum += task_weight
                            ds_agg.correct_weighted_cluster_sum += task_weight * float(cluster_size)
                        else:
                            ds_agg.wrong_buckets[cluster_size] += 1
                            ds_agg.wrong_count += 1
                            ds_agg.wrong_sum += cluster_size
                            ds_agg.wrong_buckets_task_weighted[cluster_size] += task_weight
                            ds_agg.wrong_weight_sum += task_weight
                            ds_agg.wrong_weighted_cluster_sum += task_weight * float(cluster_size)
                    if kept_any:
                        ds_agg.tasks_with_clustering += 1

    for model_dir in MODEL_DIRS:
        model_out = output_root / model_dir
        model_out.mkdir(parents=True, exist_ok=True)
        summary_rows: List[dict] = []
        for dataset, ds_agg in sorted(agg_all[model_dir].items()):
            csv_path = model_out / f"{dataset}.csv"
            _write_dataset_csv(csv_path, model_dir, dataset, ds_agg)

            fig_path = model_out / f"{dataset}_cluster_size_dist.png"
            _plot_distribution(dataset, model_dir, ds_agg, fig_path, round_idx=round_idx)
            fig_density_path = model_out / f"{dataset}_cluster_size_density.png"
            _plot_density_overlay(dataset, model_dir, ds_agg, fig_density_path, round_idx=round_idx)
            fig_density_task_weighted_path = model_out / f"{dataset}_cluster_size_density_task_weighted.png"
            _plot_density_overlay_task_weighted(
                dataset,
                model_dir,
                ds_agg,
                fig_density_task_weighted_path,
                round_idx=round_idx,
            )

            summary_rows.append(
                {
                    "model": model_dir,
                    "dataset": dataset,
                    "tasks_total": ds_agg.tasks_total,
                    "tasks_with_clustering": ds_agg.tasks_with_clustering,
                    "correct_samples": ds_agg.correct_count,
                    "wrong_samples": ds_agg.wrong_count,
                    "correct_mean_cluster_size": (ds_agg.correct_sum / float(ds_agg.correct_count)) if ds_agg.correct_count else 0.0,
                    "wrong_mean_cluster_size": (ds_agg.wrong_sum / float(ds_agg.wrong_count)) if ds_agg.wrong_count else 0.0,
                    "correct_mean_cluster_size_task_weighted": (
                        ds_agg.correct_weighted_cluster_sum / max(1e-12, ds_agg.correct_weight_sum)
                    ),
                    "wrong_mean_cluster_size_task_weighted": (
                        ds_agg.wrong_weighted_cluster_sum / max(1e-12, ds_agg.wrong_weight_sum)
                    ),
                    "csv_path": str(csv_path),
                    "plot_path": str(fig_path),
                    "density_plot_path": str(fig_density_path),
                    "density_plot_task_weighted_path": str(fig_density_task_weighted_path),
                }
            )

        summary_csv = model_out / "_summary_mean_cluster_size.csv"
        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "model",
                    "dataset",
                    "tasks_total",
                    "tasks_with_clustering",
                    "correct_samples",
                    "wrong_samples",
                    "correct_mean_cluster_size",
                    "wrong_mean_cluster_size",
                    "correct_mean_cluster_size_task_weighted",
                    "wrong_mean_cluster_size_task_weighted",
                    "csv_path",
                    "plot_path",
                    "density_plot_path",
                    "density_plot_task_weighted_path",
                ],
            )
            writer.writeheader()
            writer.writerows(summary_rows)

        print(summary_csv)
        for r in summary_rows:
            print(r["plot_path"])

    print(f"[round_{round_idx:02d}] json files used: {used_json_files}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distribution of cluster size for correct vs wrong samples (top-pass tie clusters)."
    )
    parser.add_argument("--rounds", default="5", help="Comma-separated round indices, e.g. 5 or 0,1,2,3,4,5")
    parser.add_argument("--k-inputs", type=int, default=16, help="How many leading random inputs are used for clustering.")
    parser.add_argument("--cluster-max-diff", type=int, default=0, help="max_diff for clustering.")
    parser.add_argument("--exclude-cluster-size", type=int, default=16, help="Cluster size to exclude from statistics/plots.")
    args = parser.parse_args()

    rounds = _parse_rounds(args.rounds)
    if not rounds:
        raise ValueError("No valid rounds provided.")
    for r in rounds:
        run_one_round(
            r,
            k_inputs=int(args.k_inputs),
            cluster_max_diff=int(args.cluster_max_diff),
            exclude_cluster_size=int(args.exclude_cluster_size),
        )


if __name__ == "__main__":
    main()
