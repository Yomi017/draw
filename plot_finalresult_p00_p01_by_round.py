#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


ROOT = Path(r"D:\Code\Temp\caseStudy\FinalResult\Finish\Cosplay_main")
OUT_ROOT = ROOT / "p00_p01_by_round"
DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]
ROUNDS = [0, 1, 2, 3, 4, 5]


def _detect_model(folder_name: str) -> str | None:
    low = folder_name.lower()
    if "7b" in low:
        return "7B"
    if "14b" in low:
        return "14B"
    return None


def _detect_dataset(folder_name: str) -> str | None:
    low = folder_name.lower()
    if "codecontests" in low:
        return "CodeContests"
    if "codeforces" in low:
        return "CodeForces"
    if "livecodebench" in low:
        return "LiveCodeBench"
    if "livebench" in low:
        return "LiveBench"
    return None


def _parse_round_idx(raw: str) -> int | None:
    m = re.search(r"round\s*(\d+)", str(raw), flags=re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1))


def _load_round_curve(mean_csv: Path) -> Dict[int, Tuple[float, float]]:
    out: Dict[int, Tuple[float, float]] = {}
    with mean_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ridx = _parse_round_idx(row.get("Round", ""))
            if ridx is None or ridx not in ROUNDS:
                continue
            if "p_00" not in row or "p_01" not in row:
                continue
            out[ridx] = (float(row["p_00"]), float(row["p_01"]))
    return out


def _write_curve_csv(path: Path, model: str, dataset: str, curve: Dict[int, Tuple[float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "round", "p_00", "p_01"])
        w.writeheader()
        for r in ROUNDS:
            if r not in curve:
                continue
            p00, p01 = curve[r]
            w.writerow({"model": model, "dataset": dataset, "round": r, "p_00": p00, "p_01": p01})


def _plot_curve(out_png: Path, title: str, curve: Dict[int, Tuple[float, float]]) -> None:
    xs = [r for r in ROUNDS if r in curve]
    if not xs:
        return
    y_p00 = [curve[r][0] for r in xs]
    y_p01 = [curve[r][1] for r in xs]

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=220)
    ax.plot(xs, y_p00, color="#1f77b4", marker="o", linewidth=2.0, label="p_00 (false reject)")
    ax.plot(xs, y_p01, color="#d62728", marker="s", linewidth=2.0, label="p_01 (false accept)")

    ax.set_xlabel("Round")
    ax.set_ylabel("Rate")
    ax.set_xticks(ROUNDS)
    ax.set_xlim(min(ROUNDS), max(ROUNDS))
    lo = min(min(y_p00), min(y_p01))
    hi = max(max(y_p00), max(y_p01))
    pad = max(0.01, (hi - lo) * 0.15)
    ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _plot_curve_compare(
    out_png: Path,
    title: str,
    curve_7b: Dict[int, Tuple[float, float]],
    curve_14b: Dict[int, Tuple[float, float]],
) -> None:
    xs = [r for r in ROUNDS if r in curve_7b or r in curve_14b]
    if not xs:
        return

    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=220)

    if any(r in curve_7b for r in xs):
        x7 = [r for r in xs if r in curve_7b]
        y7_p00 = [curve_7b[r][0] for r in x7]
        y7_p01 = [curve_7b[r][1] for r in x7]
        ax.plot(x7, y7_p00, color="#1f77b4", marker="o", linewidth=2.0, label="7B p_00")
        ax.plot(x7, y7_p01, color="#17becf", marker="o", linewidth=2.0, label="7B p_01")

    if any(r in curve_14b for r in xs):
        x14 = [r for r in xs if r in curve_14b]
        y14_p00 = [curve_14b[r][0] for r in x14]
        y14_p01 = [curve_14b[r][1] for r in x14]
        ax.plot(x14, y14_p00, color="#d62728", marker="s", linewidth=2.0, label="14B p_00")
        ax.plot(x14, y14_p01, color="#ff7f0e", marker="s", linewidth=2.0, label="14B p_01")

    ys = []
    for r in xs:
        if r in curve_7b:
            ys.extend(curve_7b[r])
        if r in curve_14b:
            ys.extend(curve_14b[r])
    lo = min(ys)
    hi = max(ys)
    pad = max(0.01, (hi - lo) * 0.15)

    ax.set_xlabel("Round")
    ax.set_ylabel("Rate")
    ax.set_xticks(ROUNDS)
    ax.set_xlim(min(ROUNDS), max(ROUNDS))
    ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _count_tasks_in_experiment(exp_dir: Path) -> int:
    total = 0
    for p in exp_dir.glob("results_eval_*_chunk_*_final_eval_bon_tables.json"):
        if "_round" in p.name:
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if isinstance(obj, list):
            total += len(obj)
    return total


def _infer_dataset_task_counts() -> Dict[str, int]:
    by_dataset: Dict[str, List[int]] = {ds: [] for ds in DATASETS}
    for folder in ROOT.iterdir():
        if not folder.is_dir():
            continue
        ds = _detect_dataset(folder.name)
        if ds is None:
            continue
        for sub in folder.iterdir():
            if not sub.is_dir():
                continue
            n = _count_tasks_in_experiment(sub)
            if n > 0:
                by_dataset[ds].append(n)

    out: Dict[str, int] = {}
    for ds in DATASETS:
        vals = by_dataset.get(ds, [])
        if not vals:
            continue
        out[ds] = Counter(vals).most_common(1)[0][0]
    return out


def _weighted_curve(
    curves_by_dataset: Dict[str, Dict[int, Tuple[float, float]]],
    weights: Dict[str, int],
) -> Dict[int, Tuple[float, float]]:
    out: Dict[int, Tuple[float, float]] = {}
    for r in ROUNDS:
        num_p00 = 0.0
        num_p01 = 0.0
        den = 0.0
        for ds in DATASETS:
            curve = curves_by_dataset.get(ds, {})
            if r not in curve:
                continue
            w = float(weights.get(ds, 0))
            if w <= 0:
                continue
            p00, p01 = curve[r]
            num_p00 += w * p00
            num_p01 += w * p01
            den += w
        if den > 0:
            out[r] = (num_p00 / den, num_p01 / den)
    return out


def main() -> None:
    folder_map: Dict[Tuple[str, str], Path] = {}
    for folder in ROOT.iterdir():
        if not folder.is_dir():
            continue
        model = _detect_model(folder.name)
        dataset = _detect_dataset(folder.name)
        if model is None or dataset is None:
            continue
        mean_files = sorted(folder.glob("*_mean.csv"))
        if not mean_files:
            continue
        folder_map[(model, dataset)] = mean_files[0]

    # 1) per-dataset plots (one dataset one folder)
    curves: Dict[str, Dict[str, Dict[int, Tuple[float, float]]]] = {"7B": {}, "14B": {}}
    for ds in DATASETS:
        ds_dir = OUT_ROOT / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        for model in ("7B", "14B"):
            mean_csv = folder_map.get((model, ds))
            if mean_csv is None:
                continue
            curve = _load_round_curve(mean_csv)
            curves[model][ds] = curve

            out_csv = ds_dir / f"{model}_{ds}_p00_p01_rounds.csv"
            out_png = ds_dir / f"{model}_{ds}_p00_p01_rounds.png"
            _write_curve_csv(out_csv, model, ds, curve)
            _plot_curve(out_png, f"{ds} | CoSPlay-{model} | p_00 & p_01 vs round", curve)
            print(out_csv)
            print(out_png)

        if ds in curves["7B"] or ds in curves["14B"]:
            out_cmp = ds_dir / f"{ds}_p00_p01_rounds_compare_7B_14B.png"
            _plot_curve_compare(
                out_cmp,
                f"{ds} | p_00 & p_01 vs round (7B vs 14B)",
                curves["7B"].get(ds, {}),
                curves["14B"].get(ds, {}),
            )
            print(out_cmp)

    # 2) weighted average by dataset task counts
    weights = _infer_dataset_task_counts()
    avg_dir = OUT_ROOT / "weighted_by_dataset_tasks"
    avg_dir.mkdir(parents=True, exist_ok=True)

    weights_csv = avg_dir / "dataset_task_weights.csv"
    with weights_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "tasks_count"])
        w.writeheader()
        for ds in DATASETS:
            w.writerow({"dataset": ds, "tasks_count": int(weights.get(ds, 0))})
    print(weights_csv)

    for model in ("7B", "14B"):
        w_curve = _weighted_curve(curves[model], weights)
        out_csv = avg_dir / f"{model}_weighted_p00_p01_rounds.csv"
        out_png = avg_dir / f"{model}_weighted_p00_p01_rounds.png"
        _write_curve_csv(out_csv, model, "WeightedAverageByTasks", w_curve)
        _plot_curve(out_png, f"CoSPlay-{model} weighted by dataset task counts | p_00 & p_01", w_curve)
        print(out_csv)
        print(out_png)

    out_cmp = avg_dir / "weighted_p00_p01_rounds_compare_7B_14B.png"
    _plot_curve_compare(
        out_cmp,
        "Weighted by dataset task counts | p_00 & p_01 (7B vs 14B)",
        _weighted_curve(curves["7B"], weights),
        _weighted_curve(curves["14B"], weights),
    )
    print(out_cmp)


if __name__ == "__main__":
    main()
