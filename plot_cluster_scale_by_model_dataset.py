#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt

DEFAULT_KEY_KS = [1, 2, 4, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _aggregate_weighted_by_tasks(rows: List[Dict[str, str]]) -> Dict[Tuple[str, str], Dict[int, Dict[str, float]]]:
    # (model, dataset) -> k -> stats
    agg: Dict[Tuple[str, str], Dict[int, Dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: {"tasks": 0.0, "success": 0.0}))
    for r in rows:
        model = str(r.get("model", "")).strip()
        dataset = str(r.get("dataset", "")).strip()
        if not model or not dataset:
            continue
        try:
            k = int(r.get("k", ""))
            tasks = float(r.get("tasks", "0"))
            success = float(r.get("success_count", "0"))
        except ValueError:
            continue
        agg[(model, dataset)][k]["tasks"] += tasks
        agg[(model, dataset)][k]["success"] += success
    return agg


def _compute_dataset_task_totals(rows: List[Dict[str, str]]) -> Tuple[Dict[Tuple[str, str], int], Dict[Tuple[str, str], int]]:
    exp_k_totals: Dict[Tuple[str, str, str], Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        model = str(r.get("model", "")).strip()
        dataset = str(r.get("dataset", "")).strip()
        experiment = str(r.get("experiment", "")).strip()
        if not model or not dataset or not experiment:
            continue
        try:
            k = int(r.get("k", ""))
            tasks = float(r.get("tasks", "0"))
        except ValueError:
            continue
        exp_k_totals[(model, dataset, experiment)][k] += tasks

    values_by_dataset: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for (model, dataset, _experiment), by_k in exp_k_totals.items():
        if not by_k:
            continue
        k0 = min(by_k.keys())
        values_by_dataset[(model, dataset)].append(int(round(by_k[k0])))

    task_total: Dict[Tuple[str, str], int] = {}
    exp_count: Dict[Tuple[str, str], int] = {}
    for key, vals in values_by_dataset.items():
        if not vals:
            continue
        c = Counter(vals)
        # Mode over experiment totals; tie-break by larger value.
        mode_val = max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]
        task_total[key] = int(mode_val)
        exp_count[key] = len(vals)
    return task_total, exp_count


def _set_zoomed_ylim(ax, ys: List[float], y_pad: float, min_span: float) -> None:
    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    if span < 0.0:
        span = 0.0
    effective_span = max(span, min_span)
    center = (lo + hi) / 2.0
    lo = center - effective_span / 2.0
    hi = center + effective_span / 2.0
    # Adaptive padding: scale with curve variation, while keeping a small floor.
    pad = max(y_pad, effective_span * 0.12)
    lo -= pad
    hi += pad
    lo = max(0.0, lo)
    hi = min(1.0, hi)
    if hi - lo < 1e-6:
        # Fallback for a completely flat curve near boundary
        lo = max(0.0, lo - max(min_span, 0.01) / 2.0)
        hi = min(1.0, hi + max(min_span, 0.01) / 2.0)
    ax.set_ylim(lo, hi)


def _parse_key_ks(raw: str) -> List[int]:
    seen = set()
    out: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            continue
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return sorted(out)


def _select_ticks(ks: Sequence[int], key_ks: Sequence[int]) -> List[int]:
    available = set(ks)
    return [k for k in key_ks if k in available]


def _plot_with_key_markers(
    ax,
    ks: Sequence[int],
    ys: Sequence[float],
    *,
    color: str,
    marker: str,
    linewidth: float,
    markersize: float,
    key_ks: Sequence[int],
    label: str | None = None,
):
    line = ax.plot(ks, ys, color=color, linewidth=linewidth, label=label)
    key_set = set(key_ks)
    key_xs = [k for k in ks if k in key_set]
    if key_xs:
        y_by_k = {k: y for k, y in zip(ks, ys)}
        key_ys = [y_by_k[k] for k in key_xs]
        ax.scatter(
            key_xs,
            key_ys,
            color=color,
            marker=marker,
            s=markersize * markersize,
            zorder=3,
        )
    return line


def _pick_compare_models(models: Sequence[str]) -> Tuple[str, str]:
    model_list = list(models)
    model_7b = next((m for m in model_list if "7B" in m.upper()), None)
    model_14b = next((m for m in model_list if "14B" in m.upper()), None)
    left = model_7b or model_list[0]
    right = model_14b or next((m for m in model_list if m != left), model_list[-1])
    if left == right and len(model_list) >= 2:
        right = model_list[1]
    return left, right


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot cluster-scale curves per model+dataset with zoomed y-axis.")
    parser.add_argument(
        "--input-csv",
        default=r"D:\Code\Temp\caseStudy\data\cluster_scale_k1_64_random_input\cluster_scale_k1_64_by_file.csv",
        help="Input CSV from cluster_scale_random_input_1_64.py (by_file output).",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\cluster_scale_k1_64_random_input\model_dataset_plots",
        help="Output directory for per-model-dataset plots and aggregated csv.",
    )
    parser.add_argument(
        "--y-pad",
        type=float,
        default=0.001,
        help="Padding added above/below local y range.",
    )
    parser.add_argument(
        "--min-span",
        type=float,
        default=0.008,
        help="Minimum y-axis span to avoid over-zoom.",
    )
    parser.add_argument(
        "--include-compare",
        action="store_true",
        help="Also generate per-dataset dual-model comparison plots.",
    )
    parser.add_argument(
        "--key-ks",
        default=",".join(str(k) for k in DEFAULT_KEY_KS),
        help="Comma-separated key k values used for x ticks and visible markers.",
    )
    args = parser.parse_args()

    input_csv = Path(args.input_csv).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    key_ks = _parse_key_ks(str(args.key_ks))

    rows = _load_rows(input_csv)
    agg = _aggregate_weighted_by_tasks(rows)
    dataset_task_total, dataset_exp_count = _compute_dataset_task_totals(rows)

    agg_rows: List[Dict[str, object]] = []
    for (model, dataset), by_k in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1])):
        ks = sorted(by_k.keys())
        ys: List[float] = []
        task_total = int(dataset_task_total.get((model, dataset), 0))
        exp_count = int(dataset_exp_count.get((model, dataset), 0))
        for k in ks:
            tasks = by_k[k]["tasks"]
            success = by_k[k]["success"]
            bon = (success / tasks) if tasks > 0 else 0.0
            ys.append(bon)
            agg_rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "k": k,
                    "bon_acc": bon,
                    "tasks_sum_runs": int(tasks),
                    "success_sum_runs": int(success),
                    "task_total_dataset": task_total,
                    "experiment_count": exp_count,
                }
            )

        if not ks:
            continue

        fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=240)
        _plot_with_key_markers(
            ax,
            ks,
            ys,
            color="#1f77b4",
            marker="o",
            linewidth=2.2,
            markersize=3.8,
            key_ks=key_ks,
        )
        ax.set_title(f"{model} | {dataset} | Cluster Scale (k=1..64)", fontsize=13)
        ax.set_xlabel("k (random inputs for clustering)", fontsize=11)
        ax.set_ylabel("BoN acc (fixed old 16x16 eval)", fontsize=11)
        ax.set_xlim(min(ks), max(ks))
        ax.set_xticks(_select_ticks(ks, key_ks))
        ax.tick_params(axis="x", labelsize=8.5)
        _set_zoomed_ylim(ax, ys, y_pad=float(args.y_pad), min_span=float(args.min_span))
        ax.grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        out_png = out_dir / f"cluster_scale_{_safe_name(model)}_{_safe_name(dataset)}_k1_64_zoom.png"
        fig.savefig(out_png)
        plt.close(fig)

    # Optional per-dataset comparison: overlay both models in one chart.
    datasets = sorted({ds for _, ds in agg.keys()})
    compare_plot_count = 0
    if args.include_compare:
        for dataset in datasets:
            model_items = []
            for (model, ds), by_k in sorted(agg.items(), key=lambda x: x[0][0]):
                if ds != dataset:
                    continue
                ks = sorted(by_k.keys())
                ys: List[float] = []
                for k in ks:
                    tasks = by_k[k]["tasks"]
                    success = by_k[k]["success"]
                    bon = (success / tasks) if tasks > 0 else 0.0
                    ys.append(bon)
                if ks:
                    model_items.append((model, ks, ys))

            if len(model_items) < 2:
                continue

            model_map = {model: (ks, ys) for model, ks, ys in model_items}
            left_model, right_model = _pick_compare_models(model_map.keys())
            left_ks, left_ys = model_map[left_model]
            right_ks, right_ys = model_map[right_model]
            x_ticks = _select_ticks(sorted(set(left_ks) | set(right_ks)), key_ks)

            fig, ax1 = plt.subplots(figsize=(9.4, 5.3), dpi=240)
            ax2 = ax1.twinx()
            left_line = _plot_with_key_markers(
                ax1,
                left_ks,
                left_ys,
                color="#1f77b4",
                marker="o",
                linewidth=2.2,
                markersize=3.8,
                key_ks=key_ks,
                label=left_model,
            )
            right_line = _plot_with_key_markers(
                ax2,
                right_ks,
                right_ys,
                color="#d62728",
                marker="s",
                linewidth=2.2,
                markersize=3.8,
                key_ks=key_ks,
                label=right_model,
            )
            ax1.set_title(f"{dataset} | 7B vs 14B | Cluster Scale (k=1..64)", fontsize=13)
            ax1.set_xlabel("k (random inputs for clustering)", fontsize=11)
            ax1.set_ylabel(left_model, color="#1f77b4", fontsize=11)
            ax2.set_ylabel(right_model, color="#d62728", fontsize=11)
            ax1.tick_params(axis="y", colors="#1f77b4", labelsize=9)
            ax2.tick_params(axis="y", colors="#d62728", labelsize=9)
            ax1.tick_params(axis="x", labelsize=8.5)
            ax1.set_xlim(1, 64)
            ax1.set_xticks(x_ticks)
            _set_zoomed_ylim(ax1, left_ys, y_pad=float(args.y_pad), min_span=float(args.min_span))
            _set_zoomed_ylim(ax2, right_ys, y_pad=float(args.y_pad), min_span=float(args.min_span))
            ax1.grid(True, linestyle="--", alpha=0.3)
            handles = left_line + right_line
            labels = [h.get_label() for h in handles]
            ax1.legend(handles, labels, loc="best", fontsize=9)
            fig.tight_layout()
            out_png = out_dir / f"cluster_scale_models_compare_{_safe_name(dataset)}_k1_64_zoom.png"
            fig.savefig(out_png)
            plt.close(fig)
            compare_plot_count += 1

    _write_csv(
        out_dir / "cluster_scale_model_dataset_weighted.csv",
        agg_rows,
        fieldnames=[
            "model",
            "dataset",
            "k",
            "bon_acc",
            "tasks_sum_runs",
            "success_sum_runs",
            "task_total_dataset",
            "experiment_count",
        ],
    )

    print(f"input_csv={input_csv}")
    print(f"out_dir={out_dir}")
    print(f"num_plots={len(agg)}")
    print(f"num_compare_plots={compare_plot_count}")
    print(f"agg_csv={out_dir / 'cluster_scale_model_dataset_weighted.csv'}")


if __name__ == "__main__":
    main()
