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
    bad = "\\/:*?\"<>| "
    out = s
    for ch in bad:
        out = out.replace(ch, "_")
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def plot_grouped(
    csv_a: Path,
    csv_b: Path,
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
    name_a, val_a = _load_matrix_csv(csv_a)
    name_b, val_b = _load_matrix_csv(csv_b)

    n_ut = len(ut_samples)
    group_gap = 1.8
    x_group_base = [i * (n_ut + group_gap) for i in range(len(code_samples))]
    x_by_code: Dict[int, List[float]] = {
        c: [x_group_base[i] + j for j in range(n_ut)] for i, c in enumerate(code_samples)
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=240)
    colors = {"A": "#f28e2b", "B": "#1f77b4"}  # orange, blue
    markers = {"A": "s", "B": "o"}
    offsets = {"A": -0.08, "B": 0.08}
    all_ys: List[float] = []
    points_rows: List[Dict[str, object]] = []

    for exp_tag, exp_name, val_map in [("A", name_a, val_a), ("B", name_b, val_b)]:
        for i, c in enumerate(code_samples):
            xs = [x + offsets[exp_tag] for x in x_by_code[c]]
            ys = [val_map.get((c, u), float("nan")) for u in ut_samples]
            all_ys.extend([y for y in ys if y == y])  # not nan

            label = exp_name if i == 0 else None
            ax.plot(
                xs,
                ys,
                color=colors[exp_tag],
                marker=markers[exp_tag],
                linewidth=2.0,
                markersize=4.2,
                label=label,
            )

            for j, u in enumerate(ut_samples):
                points_rows.append(
                    {
                        "experiment_tag": exp_tag,
                        "experiment_name": exp_name,
                        "code_k": c,
                        "ut_k": u,
                        "x_pos": xs[j],
                        "bon_acc": ys[j],
                    }
                )

    # Vertical separators between code groups.
    for i in range(len(code_samples) - 1):
        right_end = x_group_base[i] + (n_ut - 1)
        left_next = x_group_base[i + 1]
        sep = (right_end + left_next) / 2.0
        ax.axvline(sep, color="#bbbbbb", linestyle="--", linewidth=0.8, alpha=0.7)

    # xticks: repeat ut values in each code group.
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
        ax.set_ylim(float(y_min), float(y_max))
        # Keep only clean major labels on fixed y-ranges like 0.25-0.45.
        ax.yaxis.set_major_locator(FixedLocator([0.25, 0.30, 0.35, 0.40, 0.45]))
        ax.yaxis.set_minor_locator(MultipleLocator(0.025))
    else:
        _set_adaptive_ylim(ax, all_ys if all_ys else [0.0], y_pad=y_pad, min_span=min_span)

    # Group labels under x-axis.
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

    out_points_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_points_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["experiment_tag", "experiment_name", "code_k", "ut_k", "x_pos", "bon_acc"],
        )
        w.writeheader()
        w.writerows(points_rows)


def plot_grouped_average(
    csv_a: Path,
    csv_b: Path,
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
    name_a, val_a = _load_matrix_csv(csv_a)
    name_b, val_b = _load_matrix_csv(csv_b)

    n_ut = len(ut_samples)
    group_gap = 1.8
    x_group_base = [i * (n_ut + group_gap) for i in range(len(code_samples))]
    x_by_code: Dict[int, List[float]] = {
        c: [x_group_base[i] + j for j in range(n_ut)] for i, c in enumerate(code_samples)
    }

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=240)
    color_avg = "#59a14f"
    marker_avg = "o"
    all_ys: List[float] = []
    points_rows: List[Dict[str, object]] = []

    for i, c in enumerate(code_samples):
        xs = x_by_code[c]
        ys: List[float] = []
        for u in ut_samples:
            vals: List[float] = []
            va = val_a.get((c, u))
            vb = val_b.get((c, u))
            if va is not None:
                vals.append(float(va))
            if vb is not None:
                vals.append(float(vb))
            y = (sum(vals) / len(vals)) if vals else float("nan")
            ys.append(y)
            if y == y:
                all_ys.append(y)
            points_rows.append(
                {
                    "experiment_name": f"avg({name_a},{name_b})",
                    "code_k": c,
                    "ut_k": u,
                    "x_pos": x_by_code[c][ut_samples.index(u)],
                    "bon_acc_avg": y,
                    "bon_acc_a": va if va is not None else "",
                    "bon_acc_b": vb if vb is not None else "",
                }
            )

        label = "Average (A,B)" if i == 0 else None
        ax.plot(
            xs,
            ys,
            color=color_avg,
            marker=marker_avg,
            linewidth=2.1,
            markersize=4.4,
            label=label,
        )

    # Vertical separators between code groups.
    for i in range(len(code_samples) - 1):
        right_end = x_group_base[i] + (n_ut - 1)
        left_next = x_group_base[i + 1]
        sep = (right_end + left_next) / 2.0
        ax.axvline(sep, color="#bbbbbb", linestyle="--", linewidth=0.8, alpha=0.7)

    # xticks: repeat ut values in each code group.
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
        ax.set_ylim(float(y_min), float(y_max))
        # Keep only clean major labels on fixed y-ranges like 0.25-0.45.
        ax.yaxis.set_major_locator(FixedLocator([0.25, 0.30, 0.35, 0.40, 0.45]))
        ax.yaxis.set_minor_locator(MultipleLocator(0.025))
    else:
        _set_adaptive_ylim(ax, all_ys if all_ys else [0.0], y_pad=y_pad, min_span=min_span)

    # Group labels under x-axis.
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

    out_points_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_points_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["experiment_name", "code_k", "ut_k", "x_pos", "bon_acc_avg", "bon_acc_a", "bon_acc_b"],
        )
        w.writeheader()
        w.writerows(points_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure4-style grouped curves from matrix CSV files.")
    parser.add_argument(
        "--csv-a",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_qwen7b_k_64_ablation_lcb_0.csv",
    )
    parser.add_argument(
        "--csv-b",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots\figure4_matrix_Qwen2_5_Instruct_LiveCodeBench_7b_0.csv",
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
    parser.add_argument("--with-average", action="store_true", help="Also output averaged grouped plot of csv-a and csv-b.")
    args = parser.parse_args()

    csv_a = Path(args.csv_a).resolve()
    csv_b = Path(args.csv_b).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    code_samples = [int(x.strip()) for x in str(args.code_samples).split(",") if x.strip()]
    ut_samples = [int(x.strip()) for x in str(args.ut_samples).split(",") if x.strip()]
    if not code_samples or not ut_samples:
        raise ValueError("code-samples / ut-samples cannot be empty")

    stem = f"figure4_grouped_two_experiments_{_safe_name(args.title)}"
    out_png = out_dir / f"{stem}.png"
    out_points_csv = out_dir / f"{stem}_points.csv"

    plot_grouped(
        csv_a=csv_a,
        csv_b=csv_b,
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

    print(f"csv_a={csv_a}")
    print(f"csv_b={csv_b}")
    print(f"out_png={out_png}")
    print(f"out_points_csv={out_points_csv}")

    if args.with_average:
        avg_stem = f"figure4_grouped_average_{_safe_name(args.title)}"
        avg_png = out_dir / f"{avg_stem}.png"
        avg_points_csv = out_dir / f"{avg_stem}_points.csv"
        plot_grouped_average(
            csv_a=csv_a,
            csv_b=csv_b,
            out_png=avg_png,
            out_points_csv=avg_points_csv,
            code_samples=code_samples,
            ut_samples=ut_samples,
            title=f"{args.title} (Average of Two Experiments)",
            y_pad=float(args.y_pad),
            min_span=float(args.min_span),
            y_min=args.y_min,
            y_max=args.y_max,
        )
        print(f"avg_png={avg_png}")
        print(f"avg_points_csv={avg_points_csv}")


if __name__ == "__main__":
    main()
