#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
MODEL_DIRS = ["CoSPlay-7B", "CoSPlay-14B"]
OUTPUT_BASE = CASE_ROOT / "ut_passcount_vs_true_acc"

# Typography tuned for paper figures.
TITLE_FS = 20
LABEL_FS = 17
TICK_FS = 14
LEGEND_FS = 14


@dataclass
class DatasetAgg:
    # pass_count -> list of ut_true_acc samples
    buckets: DefaultDict[int, List[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    tasks_total: int = 0
    tasks_with_correct_code: int = 0
    ut_total_used: int = 0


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
        # Fallback: JSONL / mixed lines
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


def _compute_task_ut_points(item: dict) -> Tuple[List[Tuple[int, float]], bool]:
    """Return UT points for one task and whether it has any correct code.

    Point definition:
    - x (pass_count): number of codes that pass this UT in case_bool_table.
    - y (ut_true_acc): mean pass on this UT among correct codes
      (correct code = pass all real test UTs).
    """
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


def _write_dataset_csv(path: Path, model: str, dataset: str, agg: DatasetAgg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for pass_count in sorted(agg.buckets.keys()):
        vals = agg.buckets[pass_count]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "pass_count": pass_count,
                "avg_ut_true_acc": float(arr.mean()),
                "ut_count": int(arr.size),
                "std_ut_true_acc": float(arr.std(ddof=0)),
                "min_ut_true_acc": float(arr.min()),
                "max_ut_true_acc": float(arr.max()),
                "tasks_total": agg.tasks_total,
                "tasks_with_correct_code": agg.tasks_with_correct_code,
                "ut_total_used": agg.ut_total_used,
            }
        )

    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "model",
            "dataset",
            "pass_count",
            "avg_ut_true_acc",
            "ut_count",
            "std_ut_true_acc",
            "min_ut_true_acc",
            "max_ut_true_acc",
            "tasks_total",
            "tasks_with_correct_code",
            "ut_total_used",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_dataset_compare(
    dataset: str, rows_by_model: Dict[str, List[dict]], out_path: Path, round_idx: int
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=220)
    style = {
        "CoSPlay-7B": {"color": "#1f77b4", "marker": "o"},
        "CoSPlay-14B": {"color": "#d62728", "marker": "s"},
    }
    use_fold = dataset.lower() == "codeforces"
    cf_lo, cf_hi, cf_ratio = 0.1, 0.8, 0.08

    def fold_y(v: float) -> float:
        if v <= cf_lo:
            return v
        if v < cf_hi:
            return cf_lo + (v - cf_lo) * cf_ratio
        return cf_lo + (cf_hi - cf_lo) * cf_ratio + (v - cf_hi)

    for model in ["CoSPlay-7B", "CoSPlay-14B"]:
        rows = rows_by_model.get(model, [])
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: int(r["pass_count"]))
        x = [int(r["pass_count"]) for r in rows]
        y_raw = [float(r["avg_ut_true_acc"]) for r in rows]
        y = [fold_y(v) for v in y_raw] if use_fold else y_raw
        c = style[model]["color"]
        m = style[model]["marker"]
        ax.scatter(x, y, s=40, color=c, marker=m, alpha=0.9, label=model)
        ax.plot(x, y, color=c, alpha=0.45, linewidth=1.5)

    ax.set_title(f"{dataset} | Round {round_idx:02d}", fontsize=TITLE_FS)
    ax.set_xlabel("UT pass_count (how many codes pass this UT)", fontsize=LABEL_FS)
    if use_fold:
        # Tick labels keep original (unfolded) accuracy values.
        tick_real = [0.0, 0.1, 0.8, 0.9, 1.0]
        tick_plot = [fold_y(t) for t in tick_real]

        ax.set_yticks(tick_plot)
        ax.set_yticklabels([f"{t:.1f}" for t in tick_real])
        ax.set_ylim(0.0, tick_plot[-1] + 0.02)
        y_lo = fold_y(cf_lo)
        y_hi = fold_y(cf_hi)

        # Replace the default left spine with a custom one:
        # solid (0~0.1), dashed (0.1~0.8 folded), solid (0.8~1.0).
        ax.spines["left"].set_visible(False)
        x_axis = 0.0
        y_min, y_max = ax.get_ylim()
        ax.plot(
            [x_axis, x_axis],
            [y_min, y_lo],
            transform=ax.get_yaxis_transform(),
            color="gray",
            linestyle="-",
            linewidth=1.1,
            clip_on=False,
            alpha=0.85,
        )
        ax.plot(
            [x_axis, x_axis],
            [y_lo, y_hi],
            transform=ax.get_yaxis_transform(),
            color="gray",
            linestyle="--",
            linewidth=1.3,
            clip_on=False,
            alpha=0.9,
        )
        ax.plot(
            [x_axis, x_axis],
            [y_hi, y_max],
            transform=ax.get_yaxis_transform(),
            color="gray",
            linestyle="-",
            linewidth=1.1,
            clip_on=False,
            alpha=0.85,
        )
        ax.set_ylabel("Average UT true accuracy (CF: 0.1-0.8 folded)", fontsize=LABEL_FS)
    else:
        ax.set_ylabel("Average UT true accuracy", fontsize=LABEL_FS)
        ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="best", fontsize=LEGEND_FS)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _load_rows(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def run_one_round(round_idx: int) -> Tuple[Path, List[Path], List[Path], int]:
    output_root = OUTPUT_BASE / f"round_{round_idx:02d}"

    # model -> dataset -> aggregation
    agg_all: Dict[str, Dict[str, DatasetAgg]] = {
        m: defaultdict(DatasetAgg) for m in MODEL_DIRS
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
                    points, has_correct_code = _compute_task_ut_points(item)
                    if not has_correct_code:
                        continue
                    ds_agg.tasks_with_correct_code += 1
                    for pass_count, ut_true_acc in points:
                        ds_agg.buckets[pass_count].append(ut_true_acc)
                        ds_agg.ut_total_used += 1

    # Write per-model per-dataset csv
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
                    "tasks_with_correct_code": ds_agg.tasks_with_correct_code,
                    "ut_total_used": ds_agg.ut_total_used,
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
                    "tasks_with_correct_code",
                    "ut_total_used",
                ],
            )
            writer.writeheader()
            writer.writerows(index_rows)
        written_csvs.append(index_path)

    # Plot compare figure per dataset (7B vs 14B in one scatter chart)
    compare_dir = output_root / "plots_compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    all_datasets = sorted(
        set(agg_all["CoSPlay-7B"].keys()) | set(agg_all["CoSPlay-14B"].keys())
    )
    written_plots: List[Path] = []
    for dataset in all_datasets:
        rows_by_model = {
            "CoSPlay-7B": _load_rows(output_root / "CoSPlay-7B" / f"{dataset}.csv"),
            "CoSPlay-14B": _load_rows(output_root / "CoSPlay-14B" / f"{dataset}.csv"),
        }
        out_plot = compare_dir / f"{dataset}_ut_passcount_vs_true_acc_scatter.png"
        _plot_dataset_compare(dataset, rows_by_model, out_plot, round_idx=round_idx)
        written_plots.append(out_plot)

    return output_root, written_csvs, written_plots, used_json_files


def redraw_one_round_from_existing_csv(round_idx: int) -> Tuple[Path, List[Path]]:
    output_root = OUTPUT_BASE / f"round_{round_idx:02d}"
    compare_dir = output_root / "plots_compare"
    compare_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = {
        "CoSPlay-7B": output_root / "CoSPlay-7B",
        "CoSPlay-14B": output_root / "CoSPlay-14B",
    }

    dataset_names = set()
    for mdir in model_dirs.values():
        if not mdir.exists():
            continue
        for p in mdir.glob("*.csv"):
            if p.name.startswith("_"):
                continue
            dataset_names.add(p.stem)

    written_plots: List[Path] = []
    for dataset in sorted(dataset_names):
        rows_by_model = {
            "CoSPlay-7B": _load_rows(model_dirs["CoSPlay-7B"] / f"{dataset}.csv"),
            "CoSPlay-14B": _load_rows(model_dirs["CoSPlay-14B"] / f"{dataset}.csv"),
        }
        if not rows_by_model["CoSPlay-7B"] and not rows_by_model["CoSPlay-14B"]:
            continue
        out_plot = compare_dir / f"{dataset}_ut_passcount_vs_true_acc_scatter.png"
        _plot_dataset_compare(dataset, rows_by_model, out_plot, round_idx=round_idx)
        written_plots.append(out_plot)

    return output_root, written_plots


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UT pass-count vs true-accuracy analysis for selected rounds."
    )
    parser.add_argument(
        "--rounds",
        default="5",
        help="Comma-separated round indices, e.g. 0,1,2,3,4",
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Only redraw plots from existing CSVs under each round folder.",
    )
    args = parser.parse_args()

    rounds = _parse_rounds(args.rounds)
    if not rounds:
        raise ValueError("No valid rounds provided.")

    for r in rounds:
        if args.from_csv:
            output_root, written_plots = redraw_one_round_from_existing_csv(r)
            print(f"[Round {r:02d}] redraw from existing CSV only")
            print(f"[Round {r:02d}] output root: {output_root}")
            print(f"[Round {r:02d}] plots:")
            for p in written_plots:
                print(p)
        else:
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
