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
from typing import DefaultDict, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
OUTPUT_BASE = CASE_ROOT / "ut_passcount_ratio"
Y_AXIS_MAX = 0.60
CANONICAL_DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]

# Font sizes for compact paper figures.
LABEL_FS = 12.0
TICK_FS = 10.8
LEGEND_FS = 10.8


@dataclass
class RatioAgg:
    # pass_count -> UT count
    buckets: DefaultDict[int, int] = field(default_factory=lambda: defaultdict(int))
    tasks_total: int = 0
    ut_total: int = 0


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


def _bool_matrix(x) -> np.ndarray:
    arr = np.asarray(x, dtype=bool)
    if arr.ndim != 2:
        return np.zeros((0, 0), dtype=bool)
    return arr


def _apply_case_valid_mask(case_arr: np.ndarray, item: dict) -> np.ndarray:
    mask = item.get("case_is_valid")
    if not isinstance(mask, list):
        return case_arr
    if case_arr.shape[1] <= 0:
        return case_arr
    if len(mask) < case_arr.shape[1]:
        return case_arr
    valid_idx = [j for j, v in enumerate(mask[: case_arr.shape[1]]) if bool(v)]
    if not valid_idx:
        return case_arr[:, :0]
    return case_arr[:, valid_idx].copy()


def _compute_task_pass_counts(item: dict) -> List[int]:
    case_arr = _bool_matrix(item.get("case_bool_table"))
    if case_arr.size == 0:
        return []
    case_arr = _apply_case_valid_mask(case_arr, item)
    if case_arr.shape[1] == 0:
        return []
    return [int(case_arr[:, j].sum()) for j in range(case_arr.shape[1])]


def _write_dataset_csv(path: Path, model: str, dataset: str, agg: RatioAgg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    total = agg.ut_total
    for pass_count in sorted(agg.buckets.keys()):
        ut_count = int(agg.buckets[pass_count])
        ratio = (ut_count / total) if total > 0 else 0.0
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "pass_count": pass_count,
                "ut_count": ut_count,
                "ut_ratio": ratio,
                "tasks_total": agg.tasks_total,
                "ut_total": agg.ut_total,
            }
        )

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "dataset",
                "pass_count",
                "ut_count",
                "ut_ratio",
                "tasks_total",
                "ut_total",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _load_rows(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_average_rows_across_datasets(
    model_out_dir: Path,
    datasets: List[str],
) -> Tuple[List[dict], List[str]]:
    ratio_maps: Dict[str, Dict[int, float]] = {}
    all_pass_counts = set()
    for ds in datasets:
        rows = _load_rows(model_out_dir / f"{ds}.csv")
        if not rows:
            continue
        m = {int(r["pass_count"]): float(r["ut_ratio"]) for r in rows if "pass_count" in r}
        if not m:
            continue
        ratio_maps[ds] = m
        all_pass_counts.update(m.keys())

    used = sorted(ratio_maps.keys())
    if not used:
        return [], used

    out_rows: List[dict] = []
    for pc in sorted(all_pass_counts):
        vals = [ratio_maps[ds].get(pc, 0.0) for ds in used]
        out_rows.append(
            {
                "pass_count": pc,
                "ut_ratio": float(np.mean(vals)),
            }
        )
    return out_rows, used


def _write_average_csv(
    path: Path,
    model: str,
    rows: List[dict],
    datasets_used: List[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "aggregate",
                "datasets_used_count",
                "datasets_used",
                "pass_count",
                "ut_ratio",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "model": model,
                    "aggregate": "mean_across_datasets",
                    "datasets_used_count": len(datasets_used),
                    "datasets_used": "|".join(datasets_used),
                    "pass_count": int(r["pass_count"]),
                    "ut_ratio": float(r["ut_ratio"]),
                }
            )


def _smooth_moving_average(y: np.ndarray) -> np.ndarray:
    if y.size < 5:
        return y.copy()
    # Two-stage Hann-window smoothing for a softer fitted curve.
    win1 = max(9, int(round(y.size * 0.04)))
    if win1 % 2 == 0:
        win1 += 1
    win1 = min(win1, 61)
    k1 = np.hanning(win1)
    if not np.any(k1):
        k1 = np.ones(win1, dtype=float)
    k1 = k1 / k1.sum()

    pad1 = win1 // 2
    y1 = np.pad(y, (pad1, pad1), mode="edge")
    s1 = np.convolve(y1, k1, mode="valid")

    win2 = max(5, win1 // 2)
    if win2 % 2 == 0:
        win2 += 1
    k2 = np.hanning(win2)
    if not np.any(k2):
        k2 = np.ones(win2, dtype=float)
    k2 = k2 / k2.sum()

    pad2 = win2 // 2
    y2 = np.pad(s1, (pad2, pad2), mode="edge")
    return np.convolve(y2, k2, mode="valid")


def _plot_dataset_single_model(
    dataset: str,
    model: str,
    rows: List[dict],
    out_path: Path,
    round_idx: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Increase horizontal size by ~20% from the previous compact layout.
    fig, ax = plt.subplots(figsize=(3.36, 4.6), dpi=220)

    style = {
        "CoSPlay-7B": {"color": "#2f5d8a", "alpha": 0.65, "line_color": "#123e67"},
        "CoSPlay-14B": {"color": "#8dbdda", "alpha": 0.65, "line_color": "#3d7faa"},
    }
    cfg = style.get(model, {"color": "#2f5d8a", "alpha": 0.65, "line_color": "#123e67"})

    observed = sorted({int(r["pass_count"]) for r in rows if "pass_count" in r})
    if not observed:
        plt.close(fig)
        return
    all_x = list(range(min(observed), max(observed) + 1))
    x_left_edges = np.array(all_x, dtype=float) - 0.5
    data_map = {int(r["pass_count"]): float(r["ut_ratio"]) for r in rows}
    y = np.array([data_map.get(x, 0.0) for x in all_x], dtype=float)

    # Narrower buckets than before.
    ax.bar(
        x_left_edges,
        y,
        width=1.0,
        color=cfg["color"],
        alpha=cfg["alpha"],
        edgecolor=cfg["line_color"],
        linewidth=0.6,
        align="edge",
        label=f"{model} ratio",
        zorder=2,
    )

    # Gentle fitted line: dense interpolation + moving-average smoothing.
    x_arr = np.array(all_x, dtype=float)
    dense_x = np.linspace(float(all_x[0]), float(all_x[-1]), 520)
    dense_y = np.interp(dense_x, x_arr, y)
    dense_y = _smooth_moving_average(dense_y)
    # Preserve true boundary levels after smoothing.
    dense_y[0] = y[0]
    dense_y[-1] = y[-1]
    dense_y = np.clip(dense_y, 0.0, None)
    ax.plot(
        dense_x,
        dense_y,
        color=cfg["line_color"],
        linewidth=2.0,
        alpha=0.9,
        zorder=3,
        label=f"{model} fit",
    )

    ax.set_xlabel("UT pass count", fontsize=LABEL_FS)
    ax.set_ylabel("UT ratio", fontsize=LABEL_FS)
    ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
    major_xticks = [t for t in [0, 4, 8, 12, 16] if min(all_x) <= t <= max(all_x)]
    if not major_xticks:
        major_xticks = all_x
    ax.set_xticks(major_xticks)
    ax.set_xticklabels([str(x) for x in major_xticks])
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_ylim(0.0, Y_AXIS_MAX)
    ax.set_yticks(np.arange(0.0, Y_AXIS_MAX + 1e-9, 0.1))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="best", fontsize=LEGEND_FS)
    # Keep compact top margin now that title is removed.
    fig.subplots_adjust(left=0.20, right=0.985, bottom=0.15, top=0.98)
    fig.savefig(out_path)
    plt.close(fig)


def run_one_round(round_idx: int) -> Tuple[Path, List[Path], List[Path], int]:
    output_root = OUTPUT_BASE / f"round_{round_idx:02d}"

    agg_all: Dict[str, Dict[str, RatioAgg]] = {
        m: defaultdict(RatioAgg) for m in MODEL_DIRS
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
                    ds_agg.tasks_total += 1
                    pass_counts = _compute_task_pass_counts(item)
                    for pc in pass_counts:
                        ds_agg.buckets[pc] += 1
                        ds_agg.ut_total += 1

    written_csvs: List[Path] = []
    for model_dir in MODEL_DIRS:
        model_out_dir = output_root / model_dir
        model_out_dir.mkdir(parents=True, exist_ok=True)
        index_rows = []
        for dataset, ds_agg in sorted(agg_all[model_dir].items()):
            csv_path = model_out_dir / f"{dataset}.csv"
            _write_dataset_csv(csv_path, model_dir, dataset, ds_agg)
            written_csvs.append(csv_path)
            index_rows.append(
                {
                    "model": model_dir,
                    "dataset": dataset,
                    "csv_path": str(csv_path),
                    "tasks_total": ds_agg.tasks_total,
                    "ut_total": ds_agg.ut_total,
                }
            )

        index_path = model_out_dir / "_dataset_csv_index.csv"
        with index_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "model",
                    "dataset",
                    "csv_path",
                    "tasks_total",
                    "ut_total",
                ],
            )
            writer.writeheader()
            writer.writerows(index_rows)
        written_csvs.append(index_path)

    compare_dir = output_root / "plots_compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    all_datasets = sorted(
        set(agg_all["CoSPlay-7B"].keys()) | set(agg_all["CoSPlay-14B"].keys())
    )
    written_plots: List[Path] = []
    for dataset in all_datasets:
        rows_7b = _load_rows(output_root / "CoSPlay-7B" / f"{dataset}.csv")
        rows_14b = _load_rows(output_root / "CoSPlay-14B" / f"{dataset}.csv")

        out_plot_7b = compare_dir / f"{dataset}_ut_passcount_ratio_7B.png"
        out_plot_14b = compare_dir / f"{dataset}_ut_passcount_ratio_14B.png"

        _plot_dataset_single_model(
            dataset, "CoSPlay-7B", rows_7b, out_plot_7b, round_idx=round_idx
        )
        _plot_dataset_single_model(
            dataset, "CoSPlay-14B", rows_14b, out_plot_14b, round_idx=round_idx
        )
        written_plots.extend([out_plot_7b, out_plot_14b])

    # Per-model average distribution across the 4 canonical datasets.
    avg_dir = output_root / "plots_average4"
    avg_dir.mkdir(parents=True, exist_ok=True)
    for model_dir in MODEL_DIRS:
        model_out_dir = output_root / model_dir
        avg_rows, used_datasets = _build_average_rows_across_datasets(
            model_out_dir, CANONICAL_DATASETS
        )
        if not avg_rows:
            continue

        avg_csv = model_out_dir / "_average_4datasets.csv"
        _write_average_csv(avg_csv, model_dir, avg_rows, used_datasets)
        written_csvs.append(avg_csv)

        model_tag = "7B" if model_dir.endswith("7B") else "14B"
        avg_plot = avg_dir / f"average4_ut_passcount_ratio_{model_tag}.png"
        _plot_dataset_single_model(
            "Average of 4 datasets",
            model_dir,
            avg_rows,
            avg_plot,
            round_idx=round_idx,
        )
        written_plots.append(avg_plot)

    return output_root, written_csvs, written_plots, used_json_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UT pass-count ratio analysis for selected rounds."
    )
    parser.add_argument(
        "--rounds",
        default="0,1,2,3,4",
        help="Comma-separated round indices, e.g. 0,1,2,3,4",
    )
    args = parser.parse_args()
    rounds = _parse_rounds(args.rounds)
    if not rounds:
        raise ValueError("No valid rounds provided.")

    for r in rounds:
        output_root, written_csvs, written_plots, used_json_files = run_one_round(r)
        print(f"[Round {r:02d}] json files used: {used_json_files}")
        print(f"[Round {r:02d}] output root: {output_root}")
        print(f"[Round {r:02d}] csv files:")
        for p in written_csvs:
            print(p)
        print(f"[Round {r:02d}] plots:")
        for p in written_plots:
            print(p)


if __name__ == "__main__":
    main()
