#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import matplotlib.pyplot as plt


CHUNK_RE = re.compile(r"chunk_(\d+)\.json$")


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


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _collect_files(input_dir: Path) -> List[Path]:
    files = sorted(
        input_dir.glob("outputs_results_eval_*_chunk_*.json"),
        key=lambda p: int(CHUNK_RE.search(p.name).group(1)) if CHUNK_RE.search(p.name) else 10**9,
    )
    if not files:
        raise FileNotFoundError(f"No chunk files found in {input_dir}")
    return files


def compute_bon_matrix(
    input_dir: Path,
    code_samples: Sequence[int],
    ut_samples: Sequence[int],
) -> Tuple[Dict[Tuple[int, int], Dict[str, int]], Dict[str, int]]:
    files = _collect_files(input_dir)
    code_samples = list(sorted(set(int(x) for x in code_samples)))
    ut_samples = list(sorted(set(int(x) for x in ut_samples)))
    max_code = max(code_samples)

    stats: Dict[Tuple[int, int], Dict[str, int]] = {
        (c, u): {"success": 0, "tasks": 0} for c in code_samples for u in ut_samples
    }
    diag = {"files": len(files), "task_seen": 0, "task_used": 0, "task_skipped_no_table": 0}

    for fp in files:
        for item in iter_json_array(fp):
            diag["task_seen"] += 1
            case_table = item.get("case_bool_table", []) or []
            test_table = item.get("test_bool_table", []) or []
            if not isinstance(case_table, list) or not isinstance(test_table, list):
                diag["task_skipped_no_table"] += 1
                continue

            n_avail = min(len(case_table), len(test_table), max_code)
            if n_avail <= 0:
                diag["task_skipped_no_table"] += 1
                continue

            case_rows: List[List[bool]] = []
            test_rows: List[List[bool]] = []
            for i in range(n_avail):
                case_rows.append(_parse_bool_row(case_table[i]))
                test_rows.append(_parse_bool_row(test_table[i]))
            diag["task_used"] += 1

            for c in code_samples:
                n_code = min(int(c), n_avail)
                if n_code <= 0:
                    continue
                for u in ut_samples:
                    pass_counts = [
                        sum(1 for v in case_rows[i][: int(u)] if v)
                        for i in range(n_code)
                    ]
                    best_idx = max(range(n_code), key=lambda i: pass_counts[i]) if pass_counts else 0
                    test_row = test_rows[best_idx] if best_idx < len(test_rows) else []
                    ok = bool(test_row) and all(test_row)
                    stats[(c, u)]["tasks"] += 1
                    stats[(c, u)]["success"] += int(ok)

    return stats, diag


def _acc(stats: Dict[Tuple[int, int], Dict[str, int]], c: int, u: int) -> float:
    s = stats[(c, u)]["success"]
    t = stats[(c, u)]["tasks"]
    return (s / t) if t > 0 else 0.0


def plot_fixed_code(
    stats: Dict[Tuple[int, int], Dict[str, int]],
    dataset_name: str,
    code_samples: Sequence[int],
    ut_samples: Sequence[int],
    out_png: Path,
    y_pad: float,
    min_span: float,
) -> None:
    ut_samples = list(ut_samples)
    x_pos = list(range(len(ut_samples)))  # equal spacing
    x_labels = [str(x) for x in ut_samples]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=240)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    markers = ["o", "s", "^", "D"]
    all_ys: List[float] = []

    # left-to-right: 2,4,8,16 codes
    for idx, c in enumerate(code_samples):
        ys = [_acc(stats, c, u) for u in ut_samples]
        all_ys.extend(ys)
        ax.plot(
            x_pos,
            ys,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            linewidth=2.2,
            markersize=4.2,
            label=f"code={c}",
        )

    ax.set_title(f"{dataset_name} | Figure4 Style (Fixed code, vary UT)", fontsize=13)
    ax.set_xlabel("Generated unit tests", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_xticks(x_pos, x_labels)
    _set_adaptive_ylim(ax, all_ys, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def plot_fixed_ut(
    stats: Dict[Tuple[int, int], Dict[str, int]],
    dataset_name: str,
    code_samples: Sequence[int],
    ut_samples: Sequence[int],
    out_png: Path,
    y_pad: float,
    min_span: float,
) -> None:
    code_samples = list(code_samples)
    x_pos = list(range(len(code_samples)))  # equal spacing
    x_labels = [str(x) for x in code_samples]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=240)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    markers = ["o", "s", "^", "D", "P"]
    all_ys: List[float] = []

    for idx, u in enumerate(ut_samples):
        ys = [_acc(stats, c, u) for c in code_samples]
        all_ys.extend(ys)
        ax.plot(
            x_pos,
            ys,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            linewidth=2.2,
            markersize=4.2,
            label=f"ut={u}",
        )

    ax.set_title(f"{dataset_name} | Transposed View (Fixed UT, vary code)", fontsize=13)
    ax.set_xlabel("Generated codes", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_xticks(x_pos, x_labels)
    _set_adaptive_ylim(ax, all_ys, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def write_matrix_csv(
    path: Path,
    input_dir: Path,
    dataset_name: str,
    stats: Dict[Tuple[int, int], Dict[str, int]],
    code_samples: Sequence[int],
    ut_samples: Sequence[int],
    diag: Dict[str, int],
) -> None:
    rows: List[Dict[str, Any]] = []
    for c in code_samples:
        for u in ut_samples:
            s = stats[(c, u)]["success"]
            t = stats[(c, u)]["tasks"]
            rows.append(
                {
                    "dataset_name": dataset_name,
                    "input_dir": str(input_dir),
                    "code_k": c,
                    "ut_k": u,
                    "bon_acc": (s / t) if t > 0 else 0.0,
                    "success": s,
                    "tasks": t,
                    "diag_task_seen": diag["task_seen"],
                    "diag_task_used": diag["task_used"],
                    "diag_task_skipped_no_table": diag["task_skipped_no_table"],
                    "diag_files": diag["files"],
                }
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset_name",
                "input_dir",
                "code_k",
                "ut_k",
                "bon_acc",
                "success",
                "tasks",
                "diag_task_seen",
                "diag_task_used",
                "diag_task_skipped_no_table",
                "diag_files",
            ],
        )
        w.writeheader()
        w.writerows(rows)


def run_one_dir(
    input_dir: Path,
    out_dir: Path,
    code_samples: Sequence[int],
    ut_samples: Sequence[int],
    y_pad: float,
    min_span: float,
) -> None:
    dataset_name = input_dir.name
    safe = _safe_name(dataset_name)
    stats, diag = compute_bon_matrix(input_dir, code_samples, ut_samples)

    csv_path = out_dir / f"figure4_matrix_{safe}.csv"
    png_fixed_code = out_dir / f"figure4_fixed_code_{safe}.png"
    png_fixed_ut = out_dir / f"figure4_fixed_ut_{safe}.png"

    write_matrix_csv(csv_path, input_dir, dataset_name, stats, code_samples, ut_samples, diag)
    plot_fixed_code(stats, dataset_name, code_samples, ut_samples, png_fixed_code, y_pad=y_pad, min_span=min_span)
    plot_fixed_ut(stats, dataset_name, code_samples, ut_samples, png_fixed_ut, y_pad=y_pad, min_span=min_span)

    print(f"dataset={dataset_name}")
    print(f"input_dir={input_dir}")
    print(f"diag={diag}")
    print(f"csv={csv_path}")
    print(f"fixed_code_png={png_fixed_code}")
    print(f"fixed_ut_png={png_fixed_ut}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw Figure4-style BoN curves on two directories.")
    parser.add_argument(
        "--input-dir-a",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\qwen7b_k=64_ablation_lcb_0",
        help="First input directory.",
    )
    parser.add_argument(
        "--input-dir-b",
        default=r"D:\Code\Temp\caseStudy\data\random_data\Qwen2_5_Instruct_LiveCodeBench_7b_0",
        help="Second input directory.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots",
        help="Output directory for figure4-style plots.",
    )
    parser.add_argument(
        "--code-samples",
        default="2,4,8,16",
        help="Comma-separated code sample counts.",
    )
    parser.add_argument(
        "--ut-samples",
        default="1,2,4,8,16",
        help="Comma-separated UT sample counts.",
    )
    parser.add_argument("--y-pad", type=float, default=0.001, help="Lower bound for y padding.")
    parser.add_argument("--min-span", type=float, default=0.008, help="Minimum y-axis span.")
    args = parser.parse_args()

    input_a = Path(args.input_dir_a).resolve()
    input_b = Path(args.input_dir_b).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    code_samples = [int(x.strip()) for x in str(args.code_samples).split(",") if x.strip()]
    ut_samples = [int(x.strip()) for x in str(args.ut_samples).split(",") if x.strip()]
    if not code_samples or not ut_samples:
        raise ValueError("code-samples / ut-samples cannot be empty")

    run_one_dir(input_a, out_dir, code_samples, ut_samples, y_pad=float(args.y_pad), min_span=float(args.min_span))
    run_one_dir(input_b, out_dir, code_samples, ut_samples, y_pad=float(args.y_pad), min_span=float(args.min_span))

    print(f"out_dir={out_dir}")


if __name__ == "__main__":
    main()

