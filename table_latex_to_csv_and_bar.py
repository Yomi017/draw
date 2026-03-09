#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


TABLE_DIR = Path(r"D:\Code\Temp\caseStudy\data\table")
INPUT_FILES = ["table5.csv", "table6.csv"]
METRICS = ["LB", "LCB", "CC", "CF", "Avg"]
METHOD_ORDER = ["Direct", "BoN", "CoSPlay", "CosPlay+Cluster"]
# Requested palette:
# pass@1 (Direct) = gray, BoN = light gray, CoSPlay = blue, Cluster = red.
METHOD_COLORS = {
    # Swap the two grays.
    "Direct": "#E1E6EC",
    "BoN": "#8D959E",
    # Mimic the reference figure's 2nd/3rd blue tones.
    "CoSPlay": "#79A9F6",
    "CosPlay+Cluster": "#FF7B78",
}
METHOD_HATCH = {
    # 2nd and 4th bars use diagonal hatch.
    "BoN": "///",
    "CosPlay+Cluster": "///",
}
AXIS_LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
VALUE_FS = 10.5


def _strip_tex(text: str) -> str:
    out = text
    # Flatten common wrappers such as \textbf{...} and \textit{...}
    for _ in range(8):
        new_out = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", out)
        new_out = re.sub(r"\\textit\{([^{}]+)\}", r"\1", new_out)
        if new_out == out:
            break
        out = new_out
    out = out.replace(r"\_", "_")
    return out.strip()


def parse_latex_table(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    current_model = ""

    model_pat = re.compile(
        r"\\multicolumn\{6\}\{l\}\{\s*\\textit\{\s*\\textbf\{(.+?)\}\s*\}\s*\}\s*\\\\"
    )

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue

        m = model_pat.search(line)
        if m:
            current_model = _strip_tex(m.group(1))
            continue

        if "&" not in line or not line.endswith(r"\\"):
            continue
        # Skip LaTeX control rows but keep method rows like \textbf{CoSPlay (Ours)} ...
        if line.startswith(
            (
                r"\begin",
                r"\end",
                r"\caption",
                r"\label",
                r"\renewcommand",
                r"\setlength",
                r"\small",
                r"\toprule",
                r"\midrule",
                r"\bottomrule",
                r"\multicolumn",
            )
        ):
            continue

        line_clean = _strip_tex(line[:-2].strip())  # drop trailing '\\'
        parts = [p.strip() for p in line_clean.split("&")]
        if len(parts) < 6:
            continue

        method = re.sub(r"\s+", " ", parts[0]).strip()
        method_l = method.lower()
        if method_l == "cluster":
            method = "CosPlay+Cluster"
        elif method_l in {"cosplay (ours)", "cosplay"}:
            method = "CoSPlay"
        vals = parts[1:6]

        try:
            nums = [float(v) for v in vals]
        except ValueError:
            continue

        if not current_model:
            continue

        row = {"model": current_model, "method": method}
        for k, v in zip(METRICS, nums):
            row[k] = f"{v:.1f}"
        rows.append(row)

    return rows


def write_structured_csv(rows: List[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "method"] + METRICS)
        writer.writeheader()
        writer.writerows(rows)


def write_long_csv(rows: List[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "method", "metric", "score"])
        writer.writeheader()
        for r in rows:
            for metric in METRICS:
                writer.writerow(
                    {
                        "model": r["model"],
                        "method": r["method"],
                        "metric": metric,
                        "score": r[metric],
                    }
                )


def _ordered_methods(rows: List[Dict[str, str]]) -> List[str]:
    present = {r["method"] for r in rows}
    ordered = [m for m in METHOD_ORDER if m in present]
    for m in sorted(present):
        if m not in ordered:
            ordered.append(m)
    return ordered


def _ordered_models(rows: List[Dict[str, str]]) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for r in rows:
        m = str(r.get("model", "")).strip()
        if not m or m in seen:
            continue
        seen.add(m)
        ordered.append(m)
    return ordered


def _format_model_label(model: str) -> str:
    s = str(model).strip()
    low = s.lower()
    compact_map = {
        "seed-coder-8b-instruct": "Seed-Coder-\n8B",
        "deepseek-coder-v2-lite-instruct-16b": "DeepSeek-Coder-V2-\nLite-16B",
        "deepseek-v3.2-685b": "DeepSeek-\nV3.2-685B",
        "absolute-zero-7b": "Absolute-\nZero-7B",
        "acecoder-rule-7b": "AceCoder-\nRule-7B",
        "acecoder-rm-7b": "AceCoder-\nRM-7B",
        "cure-7b": "CURE-\n7B",
    }
    if low in compact_map:
        return compact_map[low]
    if "deepseek" in low and "coder-v2-lite-instruct-16b" in low:
        return "DeepSeek-Coder-V2-\nLite-16B"
    return s


def _draw_avg_grouped_bar(
    ax: plt.Axes,
    rows: List[Dict[str, str]],
    panel_title: str,
    show_ylabel: bool = True,
) -> None:
    if not rows:
        return

    models = _ordered_models(rows)
    methods = _ordered_methods(rows)
    values = {(r["model"], r["method"]): float(r["Avg"]) for r in rows}

    # Keep visible gap between model groups; inside a group bars are tightly packed.
    group_span = 1.08
    x = np.arange(len(models), dtype=float) * group_span
    group_width = group_span * 0.72
    bar_width = group_width / max(1, len(methods))
    base_left = x - group_width / 2.0
    # cache bar centers/heights for drawing gray improvement arrows
    bar_xy_by_method: Dict[str, List[tuple[float, float]]] = {}

    show_bar_value_text = False
    for i, method in enumerate(methods):
        y = [values.get((m, method), np.nan) for m in models]
        left = base_left + i * bar_width
        bars = ax.bar(
            left,
            y,
            width=bar_width,
            align="edge",
            label=method,
            color=METHOD_COLORS.get(method, None),
            hatch=METHOD_HATCH.get(method, ""),
            edgecolor="#2a2a2a",
            linewidth=0.85,
        )
        method_xy: List[tuple[float, float]] = []
        for b, yy in zip(bars, y):
            if np.isnan(yy):
                method_xy.append((float("nan"), float("nan")))
                continue
            cx = b.get_x() + b.get_width() / 2.0
            method_xy.append((float(cx), float(yy)))
            if show_bar_value_text:
                ax.text(
                    cx,
                    float(yy) + 0.45,
                    f"{float(yy):.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.4,
                    color="#1f1f1f",
                )
        bar_xy_by_method[method] = method_xy

    # gray gap arrows per model:
    # Direct -> CoSPlay (Ours), and BoN -> CoSPlay (Ours)
    arrow_color = "#8E939A"
    target_method = "CoSPlay" if "CoSPlay" in methods else (
        "CoSPlay (Ours)" if "CoSPlay (Ours)" in methods else (
        "CosPlay+Cluster" if "CosPlay+Cluster" in methods else ""
        )
    )
    # Keep both arrow types visually identical:
    # place arrows near the left side of each source bar.
    left_side_shift = -0.24 * bar_width
    pair_defs = [
        ("Direct", target_method, left_side_shift),
        ("BoN", target_method, 0.0),
    ]
    cap_half_width = bar_width * 0.36
    for midx in range(len(models)):
        for src_method, dst_method, x_shift in pair_defs:
            if not dst_method:
                continue
            src_pts = bar_xy_by_method.get(src_method, [])
            dst_pts = bar_xy_by_method.get(dst_method, [])
            if midx >= len(src_pts) or midx >= len(dst_pts):
                continue
            x0, y0 = src_pts[midx]
            x1, y1 = dst_pts[midx]
            if np.isnan(x0) or np.isnan(y0) or np.isnan(x1) or np.isnan(y1):
                continue
            # Align arrow on the source bar (was midpoint before, which looked shifted).
            xa = x0 + x_shift
            # Keep arrow tips slightly outside bar tops for readability.
            if y1 >= y0:
                y_start = y0 + 0.28
                y_end = y1 - 0.28
            else:
                y_start = y0 - 0.28
                y_end = y1 + 0.28
            ax.annotate(
                "",
                xy=(xa, y_end),
                xytext=(xa, y_start),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=arrow_color,
                    lw=1.45,
                    alpha=0.95,
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=10,
                ),
                zorder=5,
            )
            # Horizontal cap at arrow end.
            ax.plot(
                [xa - cap_half_width, xa + cap_half_width],
                [y_end, y_end],
                color=arrow_color,
                linewidth=1.45,
                alpha=0.95,
                zorder=5,
            )
            # Show the gain as text near each arrow (instead of bar-top values).
            delta = y1 - y0
            model_l = str(models[midx]).strip().lower()
            # Requested exceptions: put BoN->CoSPlay text above line for these models.
            top_label_models = {"deepseek-v3.2-685b", "absolute-zero-7b"}
            if src_method == "BoN" and model_l in top_label_models:
                y_text = y_end + 0.55
                va = "bottom"
            else:
                y_text = (y_start + y_end) / 2.0
                va = "center"
            ax.text(
                xa - 0.15 * bar_width,
                y_text,
                f"{delta:+.1f}",
                ha="center",
                va=va,
                fontsize=9.8,
                color="#6F747C",
                zorder=6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [_format_model_label(m) for m in models],
        rotation=0,
        ha="center",
        fontsize=TICK_FS,
    )
    if show_ylabel:
        ax.set_ylabel("Accuracy (%)", fontsize=AXIS_LABEL_FS)
    ax.set_xlabel("")
    ax.tick_params(axis="y", labelsize=TICK_FS)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    # No chart title (requested for paper layout).
    ax.set_title("")
    # Leave visible whitespace between data and frame.
    ax.margins(x=0.06, y=0.03)

    all_scores = [float(r["Avg"]) for r in rows]
    ymin = max(0.0, min(all_scores) - 5.0)
    ymax = min(100.0, max(all_scores) + 7.0)
    if ymax - ymin < 15:
        ymax = min(100.0, ymin + 15)
    ax.set_ylim(ymin, ymax)


def plot_avg_grouped_bar(rows: List[Dict[str, str]], title: str, out_path: Path) -> None:
    if not rows:
        return
    n_models = max(1, len(_ordered_models(rows)))
    fig_w = max(9.8, 1.45 * n_models + 2.8)
    fig, ax = plt.subplots(figsize=(fig_w, 5.6), dpi=220)
    _draw_avg_grouped_bar(ax, rows, panel_title=title, show_ylabel=True)
    ax.legend(loc="best", fontsize=LEGEND_FS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_two_tables_combined(
    rows_table5: List[Dict[str, str]],
    rows_table6: List[Dict[str, str]],
    out_path: Path,
) -> None:
    if not rows_table5 or not rows_table6:
        return
    rows_all = list(rows_table5) + list(rows_table6)
    plot_avg_grouped_bar(rows_all, title="Table5 + Table6", out_path=out_path)


def main() -> None:
    written: List[Path] = []
    rows_by_stem: Dict[str, List[Dict[str, str]]] = {}
    for fname in INPUT_FILES:
        src = TABLE_DIR / fname
        if not src.exists():
            continue
        rows = parse_latex_table(src)
        stem = src.stem
        rows_by_stem[stem] = rows

        structured_csv = TABLE_DIR / f"{stem}_structured.csv"
        long_csv = TABLE_DIR / f"{stem}_long.csv"
        plot_png = TABLE_DIR / f"{stem}_avg_bar.png"

        write_structured_csv(rows, structured_csv)
        write_long_csv(rows, long_csv)
        plot_avg_grouped_bar(
            rows,
            title=stem.upper(),
            out_path=plot_png,
        )

        written.extend([structured_csv, long_csv, plot_png])

    if "table5" in rows_by_stem and "table6" in rows_by_stem:
        combined_png = TABLE_DIR / "table5_table6_avg_bar_combined.png"
        plot_two_tables_combined(rows_by_stem["table5"], rows_by_stem["table6"], combined_png)
        written.append(combined_png)

    for p in written:
        print(p)


if __name__ == "__main__":
    main()
