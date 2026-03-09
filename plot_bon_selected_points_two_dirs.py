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
DEFAULT_KS = [2, 4, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]


@dataclass
class CurvePoint:
    k: int
    bon_acc: float
    success: int
    tasks: int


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


def _set_adaptive_ylim(ax, ys: List[float], y_pad: float, min_span: float) -> None:
    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    if span < 0.0:
        span = 0.0
    eff_span = max(span, min_span)
    center = (lo + hi) / 2.0
    pad = max(y_pad, eff_span * 0.12)
    lo = max(0.0, center - eff_span / 2.0 - pad)
    hi = min(1.0, center + eff_span / 2.0 + pad)
    if hi - lo < 1e-6:
        lo = max(0.0, lo - max(min_span, 0.01) / 2.0)
        hi = min(1.0, hi + max(min_span, 0.01) / 2.0)
    ax.set_ylim(lo, hi)


def _compute_overall_curve(input_dir: Path, k_values: Sequence[int]) -> List[CurvePoint]:
    files = sorted(
        input_dir.glob("outputs_results_eval_*_chunk_*.json"),
        key=lambda p: int(CHUNK_RE.search(p.name).group(1)) if CHUNK_RE.search(p.name) else 10**9,
    )
    if not files:
        raise FileNotFoundError(f"No chunk files found in {input_dir}")

    k_values = list(sorted(set(int(k) for k in k_values)))
    k_max = max(k_values)
    total_success = {k: 0 for k in k_values}
    total_tasks = {k: 0 for k in k_values}

    for fp in files:
        for item in iter_json_array(fp):
            case_table = item.get("case_bool_table", []) or []
            test_table = item.get("test_bool_table", []) or []
            if not isinstance(case_table, list) or not isinstance(test_table, list):
                continue
            n_avail = min(len(case_table), len(test_table), k_max)
            if n_avail <= 0:
                continue

            pass_counts: List[int] = []
            test_rows: List[List[bool]] = []
            for i in range(n_avail):
                case_row = _parse_bool_row(case_table[i])
                test_row = _parse_bool_row(test_table[i])
                pass_counts.append(sum(1 for v in case_row if v))
                test_rows.append(test_row)

            for k in k_values:
                n_code = min(k, n_avail)
                if n_code <= 0:
                    continue
                best_idx = max(range(n_code), key=lambda i: pass_counts[i]) if pass_counts else 0
                row = test_rows[best_idx] if best_idx < len(test_rows) else []
                ok = bool(row) and all(row)
                total_tasks[k] += 1
                total_success[k] += int(ok)

    return [
        CurvePoint(
            k=k,
            bon_acc=(total_success[k] / total_tasks[k] if total_tasks[k] > 0 else 0.0),
            success=total_success[k],
            tasks=total_tasks[k],
        )
        for k in k_values
    ]


def _plot_curve(points: List[CurvePoint], title: str, out_png: Path, y_pad: float, min_span: float) -> None:
    x = [p.k for p in points]
    y = [p.bon_acc for p in points]
    tasks_total = points[0].tasks if points else 0

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 5.1), dpi=220)
    ax.plot(x, y, color="#1f77b4", marker="o", linewidth=2.1, markersize=4.0)
    if 16 in x:
        ax.axvline(16, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.85, label="k=16")
        ax.legend(loc="best", fontsize=9)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("k (selected points only)", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_xlim(min(x), max(x))
    ax.set_xticks(x)
    _set_adaptive_ylim(ax, y, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.text(0.99, 0.02, f"tasks={tasks_total}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _safe_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.name).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BoN on selected k points for two directories (overall weighted curves).")
    parser.add_argument(
        "--input-dir-a",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\qwen7b_k=64_ablation_lcb_0",
        help="First input directory containing outputs_results_eval_*_chunk_*.json files.",
    )
    parser.add_argument(
        "--input-dir-b",
        default=r"D:\Code\Temp\caseStudy\data\random_data\Qwen2_5_Instruct_LiveCodeBench_7b_0",
        help="Second input directory containing outputs_results_eval_*_chunk_*.json files.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\selected_points_plots",
        help="Output directory for selected-point plots/csv.",
    )
    parser.add_argument(
        "--k-values",
        default="2,4,8,16,20,24,28,32,36,40,44,48,52,56,60,64",
        help="Comma-separated selected k values.",
    )
    parser.add_argument("--y-pad", type=float, default=0.001, help="Lower bound for y-axis padding.")
    parser.add_argument("--min-span", type=float, default=0.008, help="Minimum y-axis span.")
    args = parser.parse_args()

    in_a = Path(args.input_dir_a).resolve()
    in_b = Path(args.input_dir_b).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    k_values = [int(x.strip()) for x in str(args.k_values).split(",") if x.strip()]
    if not k_values:
        k_values = list(DEFAULT_KS)
    k_values = sorted(set(k_values))

    results: List[Dict[str, Any]] = []
    for label, input_dir in [("A", in_a), ("B", in_b)]:
        points = _compute_overall_curve(input_dir, k_values)
        src_name = _safe_name(input_dir)

        plot_path = out_dir / f"bon_selected_points_{label}_{src_name}.png"
        csv_path = out_dir / f"bon_selected_points_{label}_{src_name}.csv"
        title = f"{input_dir.name} | Overall Weighted | BoN(selected k points)"
        _plot_curve(points, title, plot_path, y_pad=float(args.y_pad), min_span=float(args.min_span))

        rows = [{"k": p.k, "bon_acc": p.bon_acc, "success": p.success, "tasks": p.tasks} for p in points]
        _write_csv(csv_path, rows, ["k", "bon_acc", "success", "tasks"])

        for p in points:
            results.append(
                {
                    "source_label": label,
                    "source_dir": str(input_dir),
                    "source_name": input_dir.name,
                    "k": p.k,
                    "bon_acc": p.bon_acc,
                    "success": p.success,
                    "tasks": p.tasks,
                    "plot_file": str(plot_path),
                    "csv_file": str(csv_path),
                }
            )
        print(f"{label}: {input_dir} -> {plot_path}")

    _write_csv(
        out_dir / "bon_selected_points_two_dirs_summary.csv",
        results,
        ["source_label", "source_dir", "source_name", "k", "bon_acc", "success", "tasks", "plot_file", "csv_file"],
    )
    print(f"out_dir={out_dir}")
    print(f"summary_csv={out_dir / 'bon_selected_points_two_dirs_summary.csv'}")


if __name__ == "__main__":
    main()

