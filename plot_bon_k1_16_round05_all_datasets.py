#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence

import matplotlib.pyplot as plt


CHUNK_RE = re.compile(r"chunk_(\d+)\.json$")


@dataclass
class CurvePoint:
    k: int
    bon_acc: float
    success: int
    tasks: int


@dataclass
class ExperimentCurve:
    model: str
    dataset: str
    experiment: str
    tasks_total: int
    points: List[CurvePoint]
    source_files: List[Path]


def iter_json_array(path: Path) -> Iterator[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8", errors="replace") as f:
        buf = ""
        in_array = False
        eof = False

        while True:
            chunk = f.read(1 << 20)
            if chunk == "":
                eof = True
            else:
                buf += chunk

            pos = 0
            if not in_array:
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos >= len(buf):
                    if eof:
                        return
                    buf = ""
                    continue
                if buf[pos] != "[":
                    raise ValueError(f"{path}: JSON root is not array")
                pos += 1
                in_array = True

            while True:
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos >= len(buf):
                    break
                ch = buf[pos]
                if ch == ",":
                    pos += 1
                    continue
                if ch == "]":
                    return

                try:
                    obj, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break

                if isinstance(obj, dict):
                    yield obj
                pos = end

            if pos > 0:
                buf = buf[pos:]

            if eof:
                if buf.strip() in ("", "]"):
                    return
                pos = 0
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos < len(buf) and buf[pos] != "]":
                    obj, _ = decoder.raw_decode(buf, pos)
                    if isinstance(obj, dict):
                        yield obj
                return


def _parse_bool_row(row: Any) -> List[bool]:
    if row is None:
        return []
    if isinstance(row, str):
        s = row.strip()
        out: List[bool] = []
        for ch in s:
            if ch in ("0", "1"):
                out.append(ch == "1")
        return out
    if isinstance(row, list):
        out: List[bool] = []
        for x in row:
            if isinstance(x, bool):
                out.append(x)
            elif isinstance(x, (int, float)):
                out.append(bool(x))
            elif isinstance(x, str):
                sx = x.strip().lower()
                if sx in ("1", "true", "t", "yes", "y"):
                    out.append(True)
                elif sx in ("0", "false", "f", "no", "n", ""):
                    out.append(False)
                else:
                    out.append(bool(sx))
            else:
                out.append(bool(x))
        return out
    return []


def normalize_dataset_name(name: str) -> str:
    lower = name.lower()
    if "livecodebench" in lower:
        return "LiveCodeBench"
    if "livebench" in lower:
        return "LiveBench"
    if "codeforces" in lower:
        return "CodeForces"
    if "codecontests" in lower:
        return "CodeContests"
    return name


def short_model_label(name: str) -> str:
    lower = name.lower()
    if "14b" in lower:
        return "14B"
    if "7b" in lower:
        return "7B"
    return name


def compute_chunk_curve(path: Path, k_values: Sequence[int]) -> List[CurvePoint]:
    success = {k: 0 for k in k_values}
    tasks = {k: 0 for k in k_values}

    for item in iter_json_array(path):
        case_table = item.get("case_bool_table", []) or []
        test_table = item.get("test_bool_table", []) or []
        if not isinstance(case_table, list) or not isinstance(test_table, list):
            continue

        for k in k_values:
            n_code = min(int(k), len(case_table), len(test_table))
            if n_code <= 0:
                continue

            pass_counts: List[int] = []
            for i in range(n_code):
                row = _parse_bool_row(case_table[i])
                pass_counts.append(sum(1 for v in row if v))

            best_idx = max(range(n_code), key=lambda i: pass_counts[i]) if pass_counts else 0
            test_row = _parse_bool_row(test_table[best_idx]) if best_idx < len(test_table) else []
            ok = len(test_row) > 0 and all(test_row)

            tasks[k] += 1
            success[k] += int(ok)

    return [
        CurvePoint(k=k, bon_acc=(success[k] / tasks[k] if tasks[k] else 0.0), success=success[k], tasks=tasks[k])
        for k in k_values
    ]


def compute_experiment_curve(
    model: str,
    dataset: str,
    experiment: str,
    files: Sequence[Path],
    k_values: Sequence[int],
) -> ExperimentCurve:
    overall_success = {k: 0 for k in k_values}
    overall_tasks = {k: 0 for k in k_values}

    for fp in files:
        for pt in compute_chunk_curve(fp, k_values):
            overall_success[pt.k] += pt.success
            overall_tasks[pt.k] += pt.tasks

    points = [
        CurvePoint(
            k=k,
            bon_acc=(overall_success[k] / overall_tasks[k] if overall_tasks[k] else 0.0),
            success=overall_success[k],
            tasks=overall_tasks[k],
        )
        for k in k_values
    ]
    tasks_total = max((pt.tasks for pt in points), default=0)
    return ExperimentCurve(
        model=model,
        dataset=dataset,
        experiment=experiment,
        tasks_total=tasks_total,
        points=points,
        source_files=list(files),
    )


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _set_zoomed_ylim(ax, ys: List[float], y_pad: float, min_span: float) -> None:
    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    if span < min_span:
        center = (lo + hi) / 2.0
        lo = center - min_span / 2.0
        hi = center + min_span / 2.0
    lo = max(0.0, lo - y_pad)
    hi = min(1.0, hi + y_pad)
    if hi - lo < 1e-6:
        lo = max(0.0, lo - min_span / 2.0)
        hi = min(1.0, hi + min_span / 2.0)
    ax.set_ylim(lo, hi)


def plot_curve(
    path: Path,
    x: List[int],
    y: List[float],
    title: str,
    subtitle: str,
    tasks_total: int,
    y_pad: float,
    min_span: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=220)
    ax.plot(x, y, color="#1f77b4", marker="o", linewidth=2.1, markersize=4.0)
    ax.axvline(16, color="#d62728", linestyle="--", linewidth=1.3, alpha=0.85, label="k=16")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("k", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_xlim(min(x), max(x))
    ax.set_xticks(x)
    _set_zoomed_ylim(ax, y, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    ax.text(0.01, 0.02, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
    ax.text(0.99, 0.02, f"tasks={tasks_total}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def collect_experiment_dirs(model_root: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(model_root.iterdir()):
        if not p.is_dir():
            continue
        if p.name.lower() == "plots":
            continue
        round_dir = p / "self_play_v2_rounds"
        if round_dir.is_dir():
            out.append(p)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot round5 BoN(k=1..16) for all datasets in CoSPlay 7B/14B roots.")
    parser.add_argument(
        "--data-root",
        default=r"D:\Code\Temp\caseStudy\data\data",
        help="Root containing CoSPlay-7B and CoSPlay-14B directories.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\data\bon_k1_16_round05_plots",
        help="Output directory for plots and csv summaries.",
    )
    parser.add_argument("--y-pad", type=float, default=0.006, help="Y-axis padding.")
    parser.add_argument("--min-span", type=float, default=0.05, help="Minimum y-axis span.")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_roots = [data_root / "CoSPlay-7B", data_root / "CoSPlay-14B"]
    k_values = list(range(1, 17))

    experiment_curves: List[ExperimentCurve] = []
    experiment_rows: List[Dict[str, Any]] = []

    for model_root in model_roots:
        model_name = short_model_label(model_root.name)
        for exp_dir in collect_experiment_dirs(model_root):
            dataset = normalize_dataset_name(exp_dir.name)
            round_dir = exp_dir / "self_play_v2_rounds"
            files = sorted(
                round_dir.glob("round_05_results_eval_*_chunk_*.json"),
                key=lambda p: int(CHUNK_RE.search(p.name).group(1)) if CHUNK_RE.search(p.name) else 10**9,
            )
            if not files:
                continue

            curve = compute_experiment_curve(
                model=model_name,
                dataset=dataset,
                experiment=exp_dir.name,
                files=files,
                k_values=k_values,
            )
            experiment_curves.append(curve)

            xs = [pt.k for pt in curve.points]
            ys = [pt.bon_acc for pt in curve.points]
            plot_curve(
                out_dir / model_name / dataset / f"{sanitize_filename(exp_dir.name)}_bon_k1_16_round05.png",
                xs,
                ys,
                title=f"{model_name} | {dataset} | {exp_dir.name}",
                subtitle="source=round_05_results_eval",
                tasks_total=curve.tasks_total,
                y_pad=float(args.y_pad),
                min_span=float(args.min_span),
            )

            for pt in curve.points:
                experiment_rows.append(
                    {
                        "model": curve.model,
                        "dataset": curve.dataset,
                        "experiment": curve.experiment,
                        "k": pt.k,
                        "bon_acc": pt.bon_acc,
                        "success": pt.success,
                        "tasks": pt.tasks,
                        "tasks_total": curve.tasks_total,
                    }
                )

            print(
                f"[experiment] model={curve.model} dataset={curve.dataset} exp={curve.experiment} "
                f"tasks={curve.tasks_total} k1={ys[0]:.4f} k16={ys[-1]:.4f}",
                flush=True,
            )

    write_csv(
        out_dir / "bon_k1_16_round05_experiments.csv",
        experiment_rows,
        fieldnames=["model", "dataset", "experiment", "k", "bon_acc", "success", "tasks", "tasks_total"],
    )

    dataset_average_rows: List[Dict[str, Any]] = []
    overall_rows: List[Dict[str, Any]] = []

    for model_name in ["7B", "14B"]:
        model_curves = [c for c in experiment_curves if c.model == model_name]
        dataset_names = sorted({c.dataset for c in model_curves})
        dataset_avg_curves: Dict[str, List[float]] = {}
        dataset_task_totals: Dict[str, int] = {}

        for dataset in dataset_names:
            runs = [c for c in model_curves if c.dataset == dataset]
            avg_y: List[float] = []
            for idx, k in enumerate(k_values):
                vals = [run.points[idx].bon_acc for run in runs if run.points[idx].k == k]
                avg_y.append(sum(vals) / len(vals) if vals else 0.0)

            dataset_avg_curves[dataset] = avg_y
            dataset_task_totals[dataset] = max((run.tasks_total for run in runs), default=0)

            plot_curve(
                out_dir / model_name / dataset / f"{dataset}_average_bon_k1_16_round05.png",
                k_values,
                avg_y,
                title=f"{model_name} | {dataset} | Average",
                subtitle=f"avg over {len(runs)} experiment(s), source=round_05_results_eval",
                tasks_total=dataset_task_totals[dataset],
                y_pad=float(args.y_pad),
                min_span=float(args.min_span),
            )

            for k, val in zip(k_values, avg_y):
                dataset_average_rows.append(
                    {
                        "model": model_name,
                        "dataset": dataset,
                        "k": k,
                        "avg_bon_acc": val,
                        "dataset_tasks": dataset_task_totals[dataset],
                        "experiment_count": len(runs),
                    }
                )

            print(
                f"[dataset_avg] model={model_name} dataset={dataset} runs={len(runs)} "
                f"tasks={dataset_task_totals[dataset]} k1={avg_y[0]:.4f} k16={avg_y[-1]:.4f}",
                flush=True,
            )

        total_tasks = sum(dataset_task_totals.values())
        overall_y: List[float] = []
        for idx, k in enumerate(k_values):
            numer = 0.0
            denom = 0
            for dataset in dataset_names:
                weight = dataset_task_totals[dataset]
                numer += dataset_avg_curves[dataset][idx] * weight
                denom += weight
            overall_y.append(numer / denom if denom else 0.0)

        plot_curve(
            out_dir / model_name / f"{model_name}_overall_weighted_bon_k1_16_round05.png",
            k_values,
            overall_y,
            title=f"{model_name} | Overall Weighted Across Datasets",
            subtitle="dataset-average first, then weighted by dataset question count",
            tasks_total=total_tasks,
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
        )

        for k, val in zip(k_values, overall_y):
            overall_rows.append(
                {
                    "model": model_name,
                    "k": k,
                    "bon_acc": val,
                    "task_total_dataset": total_tasks,
                    "dataset_count": len(dataset_names),
                }
            )

        print(
            f"[overall] model={model_name} datasets={len(dataset_names)} "
            f"task_total_dataset={total_tasks} k1={overall_y[0]:.4f} k16={overall_y[-1]:.4f}",
            flush=True,
        )

    write_csv(
        out_dir / "bon_k1_16_round05_dataset_averages.csv",
        dataset_average_rows,
        fieldnames=["model", "dataset", "k", "avg_bon_acc", "dataset_tasks", "experiment_count"],
    )
    write_csv(
        out_dir / "bon_k1_16_round05_overall_weighted.csv",
        overall_rows,
        fieldnames=["model", "k", "bon_acc", "task_total_dataset", "dataset_count"],
    )

    summary_path = out_dir / "bon_k1_16_round05_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"data_root={data_root}\n")
        f.write(f"output_dir={out_dir}\n")
        f.write(f"experiments={len(experiment_curves)}\n")
        for model_name in ["7B", "14B"]:
            model_rows = [r for r in overall_rows if r["model"] == model_name]
            if not model_rows:
                continue
            f.write(
                f"{model_name}: k1={model_rows[0]['bon_acc']:.6f}, "
                f"k16={model_rows[-1]['bon_acc']:.6f}, "
                f"task_total_dataset={model_rows[0]['task_total_dataset']}\n"
            )

    print(f"out_dir={out_dir}")
    print(f"experiments_csv={out_dir / 'bon_k1_16_round05_experiments.csv'}")
    print(f"dataset_avg_csv={out_dir / 'bon_k1_16_round05_dataset_averages.csv'}")
    print(f"overall_csv={out_dir / 'bon_k1_16_round05_overall_weighted.csv'}")


if __name__ == "__main__":
    main()
