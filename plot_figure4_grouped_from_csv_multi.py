#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MultipleLocator


def _load_matrix_csv(path: Path) -> Tuple[str, Dict[Tuple[int, int], float]]:
    values: Dict[Tuple[int, int], float] = {}
    dataset_name = path.stem
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows:
        dataset_name = str(rows[0].get("dataset_name", dataset_name))
    for r in rows:
        try:
            c = int(r["code_k"])
            u = int(r["ut_k"])
            v = float(r["bon_acc"])
        except Exception:
            continue
        values[(c, u)] = v
    return dataset_name, values


def _safe_name(s: str) -> str:
    bad = "\\/:*?\"<>| "
    out = s
    for ch in bad:
        out = out.replace(ch, "_")
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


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


def _series_offsets(n: int) -> List[float]:
    if n <= 1:
        return [0.0]
    if n == 2:
        return [-0.08, 0.08]
    if n == 3:
        return [-0.12, 0.0, 0.12]
    if n == 4:
        return [-0.18, -0.06, 0.06, 0.18]
    step = 0.24 / max(1, n - 1)
    start = -0.12
    return [start + i * step for i in range(n)]


def _apply_fixed_y_ticks(ax, y_min: float | None, y_max: float | None) -> None:
    if y_min is None or y_max is None or y_max <= y_min:
        return
    ax.set_ylim(float(y_min), float(y_max))
    # Show only clean labels; x.x25 / x.x75 remain unlabeled as minor ticks.
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.30, 0.35, 0.40, 0.45]))
    ax.yaxis.set_minor_locator(MultipleLocator(0.025))


def plot_grouped_multi(
    csv_paths: List[Path],
    out_png: Path,
    out_points_csv: Path,
    code_samples: List[int],
    ut_samples: List[int],
    title: str,
    y_pad: float,
    min_span: float,
    y_min: float | None,
    y_max: float | None,
) -> None:
    series = []
    for idx, path in enumerate(csv_paths):
        name, val_map = _load_matrix_csv(path)
        series.append((idx, name, val_map))

    n_ut = len(ut_samples)
    group_gap = 1.8
    x_group_base = [i * (n_ut + group_gap) for i in range(len(code_samples))]
    x_by_code: Dict[int, List[float]] = {c: [x_group_base[i] + j for j in range(n_ut)] for i, c in enumerate(code_samples)}

    colors = ["#f28e2b", "#1f77b4", "#59a14f", "#e15759"]
    markers = ["s", "o", "^", "D"]
    offsets = _series_offsets(len(series))

    fig, ax = plt.subplots(figsize=(10.4, 5.5), dpi=240)
    all_ys: List[float] = []
    points_rows: List[Dict[str, object]] = []

    for idx, name, val_map in series:
        for i, c in enumerate(code_samples):
            xs = [x + offsets[idx] for x in x_by_code[c]]
            ys = [val_map.get((c, u), float("nan")) for u in ut_samples]
            all_ys.extend([y for y in ys if y == y])

            ax.plot(
                xs,
                ys,
                color=colors[idx % len(colors)],
                marker=markers[idx % len(markers)],
                linewidth=2.0,
                markersize=4.2,
                label=name if i == 0 else None,
            )

            for j, u in enumerate(ut_samples):
                points_rows.append(
                    {
                        "series_name": name,
                        "code_k": c,
                        "ut_k": u,
                        "x_pos": xs[j],
                        "bon_acc": ys[j],
                    }
                )

    for i in range(len(code_samples) - 1):
        right_end = x_group_base[i] + (n_ut - 1)
        left_next = x_group_base[i + 1]
        sep = (right_end + left_next) / 2.0
        ax.axvline(sep, color="#bbbbbb", linestyle="--", linewidth=0.8, alpha=0.7)

    xticks: List[float] = []
    xticklabels: List[str] = []
    for c in code_samples:
        for j, u in enumerate(ut_samples):
            xticks.append(x_by_code[c][j])
            xticklabels.append(str(u))
    ax.set_xticks(xticks, xticklabels)
    ax.set_xlabel("Generated unit tests (grouped by code samples)", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    if y_min is not None and y_max is not None and y_max > y_min:
        _apply_fixed_y_ticks(ax, y_min, y_max)
    else:
        _set_adaptive_ylim(ax, all_ys if all_ys else [0.0], y_pad=y_pad, min_span=min_span)

    y0, y1 = ax.get_ylim()
    y_text = y0 - (y1 - y0) * 0.10
    for i, c in enumerate(code_samples):
        x_center = x_group_base[i] + (n_ut - 1) / 2.0
        ax.text(x_center, y_text, f"code={c}", ha="center", va="top", fontsize=10, clip_on=False)

    ax.margins(x=0.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

    with out_points_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["series_name", "code_k", "ut_k", "x_pos", "bon_acc"])
        w.writeheader()
        w.writerows(points_rows)


def plot_grouped_average_multi(
    csv_paths: List[Path],
    out_png: Path,
    out_points_csv: Path,
    code_samples: List[int],
    ut_samples: List[int],
    title: str,
    y_pad: float,
    min_span: float,
    y_min: float | None,
    y_max: float | None,
) -> None:
    series = []
    for path in csv_paths:
        name, val_map = _load_matrix_csv(path)
        series.append((name, val_map))

    n_ut = len(ut_samples)
    group_gap = 1.8
    x_group_base = [i * (n_ut + group_gap) for i in range(len(code_samples))]
    x_by_code: Dict[int, List[float]] = {c: [x_group_base[i] + j for j in range(n_ut)] for i, c in enumerate(code_samples)}

    fig, ax = plt.subplots(figsize=(10.4, 5.5), dpi=240)
    all_ys: List[float] = []
    points_rows: List[Dict[str, object]] = []

    for i, c in enumerate(code_samples):
        xs = x_by_code[c]
        ys: List[float] = []
        for j, u in enumerate(ut_samples):
            vals = [val_map[(c, u)] for _, val_map in series if (c, u) in val_map]
            y = sum(vals) / len(vals) if vals else float("nan")
            ys.append(y)
            if y == y:
                all_ys.append(y)
            row: Dict[str, object] = {
                "code_k": c,
                "ut_k": u,
                "x_pos": xs[j],
                "bon_acc_avg": y,
            }
            for idx, (name, val_map) in enumerate(series, start=1):
                row[f"bon_acc_src{idx}"] = val_map.get((c, u), "")
                row[f"src{idx}_name"] = name
            points_rows.append(row)

        ax.plot(
            xs,
            ys,
            color="#59a14f",
            marker="o",
            linewidth=2.1,
            markersize=4.4,
            label="Average" if i == 0 else None,
        )

    for i in range(len(code_samples) - 1):
        right_end = x_group_base[i] + (n_ut - 1)
        left_next = x_group_base[i + 1]
        sep = (right_end + left_next) / 2.0
        ax.axvline(sep, color="#bbbbbb", linestyle="--", linewidth=0.8, alpha=0.7)

    xticks: List[float] = []
    xticklabels: List[str] = []
    for c in code_samples:
        for j, u in enumerate(ut_samples):
            xticks.append(x_by_code[c][j])
            xticklabels.append(str(u))
    ax.set_xticks(xticks, xticklabels)
    ax.set_xlabel("Generated unit tests (grouped by code samples)", fontsize=11)
    ax.set_ylabel("BoN acc", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    if y_min is not None and y_max is not None and y_max > y_min:
        _apply_fixed_y_ticks(ax, y_min, y_max)
    else:
        _set_adaptive_ylim(ax, all_ys if all_ys else [0.0], y_pad=y_pad, min_span=min_span)

    y0, y1 = ax.get_ylim()
    y_text = y0 - (y1 - y0) * 0.10
    for i, c in enumerate(code_samples):
        x_center = x_group_base[i] + (n_ut - 1) / 2.0
        ax.text(x_center, y_text, f"code={c}", ha="center", va="top", fontsize=10, clip_on=False)

    ax.margins(x=0.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

    fieldnames = ["code_k", "ut_k", "x_pos", "bon_acc_avg"]
    for idx in range(1, len(series) + 1):
        fieldnames.extend([f"bon_acc_src{idx}", f"src{idx}_name"])
    with out_points_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(points_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot grouped Figure4-style curves from 2-3 matrix CSV files.")
    parser.add_argument(
        "--csv-a",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_qwen7b_k_64_ablation_lcb_0.csv",
    )
    parser.add_argument(
        "--csv-b",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_Qwen2_5_Instruct_LiveCodeBench_7b_0.csv",
    )
    parser.add_argument(
        "--csv-c",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_Qwen2_5_Instruct_LiveCodeBench_7b_k_16_0.csv",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots",
    )
    parser.add_argument("--code-samples", default="2,4,8,16")
    parser.add_argument("--ut-samples", default="1,2,4,8,16")
    parser.add_argument("--title", default="LiveCodeBench")
    parser.add_argument("--y-pad", type=float, default=0.001)
    parser.add_argument("--min-span", type=float, default=0.008)
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--with-average", action="store_true")
    args = parser.parse_args()

    csv_paths = [Path(args.csv_a).resolve(), Path(args.csv_b).resolve()]
    if str(args.csv_c).strip():
        csv_c = Path(args.csv_c).resolve()
        if csv_c.exists():
            csv_paths.append(csv_c)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    code_samples = [int(x.strip()) for x in str(args.code_samples).split(",") if x.strip()]
    ut_samples = [int(x.strip()) for x in str(args.ut_samples).split(",") if x.strip()]

    if len(csv_paths) == 2:
        stem = f"figure4_grouped_two_experiments_{_safe_name(args.title)}"
    elif len(csv_paths) == 3:
        stem = f"figure4_grouped_three_experiments_{_safe_name(args.title)}"
    else:
        stem = f"figure4_grouped_multi_experiments_{_safe_name(args.title)}"

    out_png = out_dir / f"{stem}.png"
    out_points_csv = out_dir / f"{stem}_points.csv"
    plot_grouped_multi(
        csv_paths=csv_paths,
        out_png=out_png,
        out_points_csv=out_points_csv,
        code_samples=code_samples,
        ut_samples=ut_samples,
        title=str(args.title),
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
        y_min=args.y_min,
        y_max=args.y_max,
    )

    print(f"csv_paths={','.join(str(p) for p in csv_paths)}")
    print(f"out_png={out_png}")
    print(f"out_points_csv={out_points_csv}")

    if args.with_average:
        avg_png = out_dir / f"figure4_grouped_average_{_safe_name(args.title)}.png"
        avg_points_csv = out_dir / f"figure4_grouped_average_{_safe_name(args.title)}_points.csv"
        plot_grouped_average_multi(
            csv_paths=csv_paths,
            out_png=avg_png,
            out_points_csv=avg_points_csv,
            code_samples=code_samples,
            ut_samples=ut_samples,
            title=f"{args.title} (Average of {len(csv_paths)} Experiments)",
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
            y_min=args.y_min,
            y_max=args.y_max,
        )
        print(f"avg_png={avg_png}")
        print(f"avg_points_csv={avg_points_csv}")


if __name__ == "__main__":
    main()

