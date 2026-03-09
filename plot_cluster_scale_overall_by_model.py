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
    lo = max(0.0, lo - pad)
    hi = min(1.0, hi + pad)
    if hi - lo < 1e-6:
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
) -> None:
    ax.plot(ks, ys, color=color, linewidth=linewidth)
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


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _compute_dataset_task_totals(rows: List[Dict[str, str]]) -> Dict[Tuple[str, str], int]:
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
    for key, vals in values_by_dataset.items():
        if not vals:
            continue
        c = Counter(vals)
        # Mode over experiment totals; tie-break by larger value.
        mode_val = max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]
        task_total[key] = int(mode_val)
    return task_total


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot overall weighted cluster-scale curves per model.")
    parser.add_argument(
        "--input-csv",
        default=r"D:\Code\Temp\caseStudy\data\cluster_scale_k1_64_random_input\cluster_scale_k1_64_by_file.csv",
        help="Input CSV from cluster_scale_random_input_1_64.py (by_file output).",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\cluster_scale_k1_64_random_input\model_dataset_plots",
        help="Output directory for overall model plots.",
    )
    parser.add_argument("--y-pad", type=float, default=0.001, help="Y-axis padding.")
    parser.add_argument("--min-span", type=float, default=0.008, help="Minimum y-axis span.")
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
    dataset_task_total = _compute_dataset_task_totals(rows)

    # (model, dataset) -> k -> {tasks, success}; used to build per-dataset curves first
    agg_ds: Dict[Tuple[str, str], Dict[int, Dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"tasks": 0.0, "success": 0.0})
    )
    for r in rows:
        model = str(r.get("model", "")).strip()
        dataset = str(r.get("dataset", "")).strip()
        if not model:
            continue
        try:
            k = int(r.get("k", ""))
            tasks = float(r.get("tasks", "0"))
            success = float(r.get("success_count", "0"))
        except ValueError:
            continue
        agg_ds[(model, dataset)][k]["tasks"] += tasks
        agg_ds[(model, dataset)][k]["success"] += success

    # model -> k -> bon (weighted by dataset task totals, not repeated run counts)
    agg_model_curve: Dict[str, Dict[int, float]] = defaultdict(dict)
    model_total_dataset_tasks: Dict[str, int] = {}
    model_to_datasets: Dict[str, List[str]] = defaultdict(list)
    for model, dataset in sorted({(m, d) for (m, d) in agg_ds.keys()}):
        model_to_datasets[model].append(dataset)

    for model, datasets in model_to_datasets.items():
        all_ks = sorted({k for ds in datasets for k in agg_ds[(model, ds)].keys()})
        total_weight = sum(int(dataset_task_total.get((model, ds), 0)) for ds in datasets)
        model_total_dataset_tasks[model] = int(total_weight)

        for k in all_ks:
            num = 0.0
            den = 0.0
            for ds in datasets:
                by_k = agg_ds[(model, ds)]
                if k not in by_k:
                    continue
                t = by_k[k]["tasks"]
                s = by_k[k]["success"]
                if t <= 0:
                    continue
                bon_ds = s / t
                w = float(dataset_task_total.get((model, ds), 0))
                if w <= 0:
                    continue
                num += bon_ds * w
                den += w
            agg_model_curve[model][k] = (num / den) if den > 0 else 0.0

    out_rows: List[Dict[str, object]] = []
    plot_count = 0
    for model, by_k in sorted(agg_model_curve.items()):
        ks = sorted(by_k.keys())
        if not ks:
            continue
        ys: List[float] = []
        for k in ks:
            bon = float(by_k[k])
            ys.append(bon)
            out_rows.append(
                {
                    "model": model,
                    "k": k,
                    "bon_acc": bon,
                    "task_total_dataset": int(model_total_dataset_tasks.get(model, 0)),
                }
            )

        fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=240)
        _plot_with_key_markers(
            ax,
            ks,
            ys,
            color="#1f77b4",
            marker="o",
            linewidth=2.3,
            markersize=3.9,
            key_ks=key_ks,
        )
        ax.set_title(f"{model} | Overall Weighted Cluster Scale (k=1..64)", fontsize=13)
        ax.set_xlabel("k (random inputs for clustering)", fontsize=11)
        ax.set_ylabel("BoN acc (weighted over all datasets)", fontsize=11)
        ax.set_xlim(min(ks), max(ks))
        ax.set_xticks(_select_ticks(ks, key_ks))
        ax.tick_params(axis="x", labelsize=8.5)
        _set_zoomed_ylim(ax, ys, y_pad=float(args.y_pad), min_span=float(args.min_span))
        ax.grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        out_png = out_dir / f"cluster_scale_overall_{_safe_name(model)}_k1_64_zoom.png"
        fig.savefig(out_png)
        plt.close(fig)
        plot_count += 1

    out_csv = out_dir / "cluster_scale_overall_model_weighted.csv"
    _write_csv(out_csv, out_rows, ["model", "k", "bon_acc", "task_total_dataset"])

    print(f"input_csv={input_csv}")
    print(f"out_dir={out_dir}")
    print(f"num_plots={plot_count}")
    print(f"out_csv={out_csv}")


if __name__ == "__main__":
    main()
