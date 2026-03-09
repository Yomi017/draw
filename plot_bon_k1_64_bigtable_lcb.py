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


def compute_chunk_curve(path: Path, k_values: Sequence[int]) -> List[CurvePoint]:
    k_values = list(sorted(set(int(k) for k in k_values)))
    if not k_values:
        return []
    k_max = max(k_values)

    success = {k: 0 for k in k_values}
    tasks = {k: 0 for k in k_values}

    for item in iter_json_array(path):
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
            test_row = test_rows[best_idx] if best_idx < len(test_rows) else []
            ok = bool(test_row) and all(test_row)
            tasks[k] += 1
            success[k] += int(ok)

    points: List[CurvePoint] = []
    for k in k_values:
        t = tasks[k]
        s = success[k]
        points.append(CurvePoint(k=k, bon_acc=(s / t if t else 0.0), success=s, tasks=t))
    return points


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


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


def _build_xticks(x: List[int]) -> List[int]:
    xset = set(x)
    preferred = [1, 8, 16, 24, 32, 40, 48, 56, 64]
    ticks = [v for v in preferred if v in xset]
    if not ticks:
        ticks = x
    if x[0] not in ticks:
        ticks = [x[0]] + ticks
    if x[-1] not in ticks:
        ticks = ticks + [x[-1]]
    return sorted(set(ticks))


def plot_curve(
    path: Path,
    x: List[int],
    y: List[float],
    title: str,
    tasks_total: int,
    y_pad: float,
    min_span: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 5.1), dpi=220)
    ax.plot(x, y, color="#1f77b4", marker="o", linewidth=2.1, markersize=3.8)
    if 16 >= min(x) and 16 <= max(x):
        ax.axvline(16, color="#d62728", linestyle="--", linewidth=1.3, alpha=0.85, label="k=16")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("k", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_xlim(min(x), max(x))
    ax.set_xticks(_build_xticks(x))
    _set_adaptive_ylim(ax, y, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.3)
    if 16 >= min(x) and 16 <= max(x):
        ax.legend(loc="best", fontsize=9)
    ax.text(0.99, 0.02, f"tasks={tasks_total}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BoN k=1..64 curves for each chunk and overall from outputs_results_eval JSON files.")
    parser.add_argument(
        "--input-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\qwen7b_k=64_ablation_lcb_0",
        help="Directory containing outputs_results_eval_*_chunk_*.json",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\qwen7b_k=64_ablation_lcb_0\bon_k1_64_plots",
        help="Output directory for plots/csv.",
    )
    parser.add_argument("--k-min", type=int, default=1, help="Minimum k value.")
    parser.add_argument("--k-max", type=int, default=64, help="Maximum k value.")
    parser.add_argument("--y-pad", type=float, default=0.001, help="Lower bound for y padding.")
    parser.add_argument("--min-span", type=float, default=0.008, help="Minimum y-axis span.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    k_lo = max(1, int(args.k_min))
    k_hi = max(k_lo, int(args.k_max))
    k_values = list(range(k_lo, k_hi + 1))

    files = sorted(
        input_dir.glob("outputs_results_eval_*_chunk_*.json"),
        key=lambda p: int(CHUNK_RE.search(p.name).group(1)) if CHUNK_RE.search(p.name) else 10**9,
    )
    if not files:
        raise FileNotFoundError(f"No chunk files found in {input_dir}")

    all_chunk_rows: List[Dict[str, Any]] = []
    overall_success = {k: 0 for k in k_values}
    overall_tasks = {k: 0 for k in k_values}

    for fp in files:
        m = CHUNK_RE.search(fp.name)
        chunk_id = int(m.group(1)) if m else -1
        points = compute_chunk_curve(fp, k_values)
        if not points:
            continue

        for pt in points:
            all_chunk_rows.append(
                {
                    "chunk": chunk_id,
                    "k": pt.k,
                    "bon_acc": pt.bon_acc,
                    "success": pt.success,
                    "tasks": pt.tasks,
                    "source_file": str(fp),
                }
            )
            overall_success[pt.k] += pt.success
            overall_tasks[pt.k] += pt.tasks

        xs = [pt.k for pt in points]
        ys = [pt.bon_acc for pt in points]
        tasks_total = points[0].tasks if points else 0
        plot_curve(
            out_dir / f"bon_k{k_lo}_{k_hi}_chunk_{chunk_id:02d}.png",
            xs,
            ys,
            title=f"LiveCodeBench 7B | Chunk {chunk_id} | BoN(k={k_lo}..{k_hi})",
            tasks_total=tasks_total,
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
        )
        print(f"[chunk {chunk_id}] tasks={tasks_total} k{k_lo}={ys[0]:.4f} k{k_hi}={ys[-1]:.4f}", flush=True)

    overall_rows: List[Dict[str, Any]] = []
    overall_points: List[CurvePoint] = []
    for k in k_values:
        t = overall_tasks[k]
        s = overall_success[k]
        acc = (s / t) if t else 0.0
        overall_points.append(CurvePoint(k=k, bon_acc=acc, success=s, tasks=t))
        overall_rows.append({"k": k, "bon_acc": acc, "success": s, "tasks": t})

    plot_curve(
        out_dir / f"bon_k{k_lo}_{k_hi}_overall_weighted.png",
        [p.k for p in overall_points],
        [p.bon_acc for p in overall_points],
        title=f"LiveCodeBench 7B | Overall Weighted | BoN(k={k_lo}..{k_hi})",
        tasks_total=overall_points[0].tasks if overall_points else 0,
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )

    write_csv(
        out_dir / f"bon_k{k_lo}_{k_hi}_chunk_values.csv",
        all_chunk_rows,
        fieldnames=["chunk", "k", "bon_acc", "success", "tasks", "source_file"],
    )
    write_csv(
        out_dir / f"bon_k{k_lo}_{k_hi}_overall_values.csv",
        overall_rows,
        fieldnames=["k", "bon_acc", "success", "tasks"],
    )

    with (out_dir / f"bon_k{k_lo}_{k_hi}_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"input_dir={input_dir}\n")
        f.write(f"chunks={len(files)}\n")
        f.write("overall_curve=" + ",".join(f"{p.bon_acc:.6f}" for p in overall_points) + "\n")
        if overall_points:
            f.write(f"k{k_lo}={overall_points[0].bon_acc:.6f}\n")
            f.write(f"k{k_hi}={overall_points[-1].bon_acc:.6f}\n")

    print(f"out_dir={out_dir}")
    print(f"chunk_csv={out_dir / f'bon_k{k_lo}_{k_hi}_chunk_values.csv'}")
    print(f"overall_csv={out_dir / f'bon_k{k_lo}_{k_hi}_overall_values.csv'}")
    print(f"overall_plot={out_dir / f'bon_k{k_lo}_{k_hi}_overall_weighted.png'}")


if __name__ == "__main__":
    main()

