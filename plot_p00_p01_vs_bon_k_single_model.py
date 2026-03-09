#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


DATASET_ORDER = ["LB", "LCB", "CC", "CF"]  # follows file name order LB_LCB_CC_CF


def _load_json(path: Path) -> List[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return []


def _find_chunk_files(root: Path) -> List[Path]:
    files = sorted(root.glob("*_chunk_*_final_eval_bon_tables.json"))
    if len(files) < 4:
        raise FileNotFoundError(f"Expected >=4 chunk files in {root}, got {len(files)}")

    def _chunk_idx(p: Path) -> int:
        m = re.search(r"_chunk_(\d+)_", p.name)
        return int(m.group(1)) if m else 10**9

    return sorted(files, key=_chunk_idx)[:4]


def _bool_matrix(x) -> np.ndarray:
    arr = np.asarray(x, dtype=bool)
    if arr.ndim != 2:
        return np.zeros((0, 0), dtype=bool)
    return arr


def _apply_case_valid_mask(case_arr: np.ndarray, item: dict) -> np.ndarray:
    mask = item.get("case_is_valid")
    if not isinstance(mask, list):
        return case_arr
    if case_arr.shape[1] <= 0 or len(mask) < case_arr.shape[1]:
        return case_arr
    valid_idx = [j for j, v in enumerate(mask[: case_arr.shape[1]]) if bool(v)]
    if not valid_idx:
        return case_arr[:, :0]
    return case_arr[:, valid_idx].copy()


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _compute_dataset_curve(records: List[dict], k_values: List[int]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for k in k_values:
        p01_score = 0.0
        p01_num = 0.0
        p00_score = 0.0
        p00_num = 0.0
        tasks_used = 0

        for item in records:
            case_arr = _bool_matrix(item.get("case_table", []))
            test_arr = _bool_matrix(item.get("test_table", []))
            if case_arr.size == 0 or test_arr.size == 0:
                continue

            n_code = min(int(k), int(case_arr.shape[0]), int(test_arr.shape[0]))
            if n_code <= 0:
                continue

            case_arr = case_arr[:n_code, :]
            test_arr = test_arr[:n_code, :]
            case_arr = _apply_case_valid_mask(case_arr, item)
            n_ut = min(int(k), int(case_arr.shape[1]))
            if n_ut <= 0:
                continue
            case_arr = case_arr[:, :n_ut]

            correct_code_list = np.where(test_arr.all(axis=1))[0].tolist()
            if len(correct_code_list) <= 0:
                continue

            sub_case = case_arr[correct_code_list, :].copy()
            correct_case_list = np.where(sub_case.all(axis=0))[0].tolist()
            wrong_code_list = [j for j in range(case_arr.shape[0]) if j not in correct_code_list]
            wrong_case_list = [j for j in range(case_arr.shape[1]) if j not in correct_case_list]

            if len(wrong_code_list) > 0:
                if len(correct_case_list) > 0:
                    wrong_code_correct_case = case_arr[wrong_code_list, :][:, correct_case_list].copy()
                    p01_score += float(np.sum(~wrong_code_correct_case).item())
                    p01_num += float(wrong_code_correct_case.shape[0] * wrong_code_correct_case.shape[1])
                if len(wrong_case_list) > 0:
                    wrong_code_wrong_case = case_arr[wrong_code_list, :][:, wrong_case_list].copy()
                    p00_score += float(np.sum(wrong_code_wrong_case).item())
                    p00_num += float(wrong_code_wrong_case.shape[0] * wrong_code_wrong_case.shape[1])

            tasks_used += 1

        raw_p01 = _safe_div(p01_score, p01_num)
        est_p01 = 1.0 - raw_p01
        est_p00 = _safe_div(p00_score, p00_num)
        rows.append(
            {
                "k": k,
                "estimated_p01": est_p01,
                "estimated_p00": est_p00,
                "raw_p01_score": p01_score,
                "raw_p01_num": p01_num,
                "raw_p00_score": p00_score,
                "raw_p00_num": p00_num,
                "tasks_used": tasks_used,
            }
        )
    return rows


def _set_adaptive_ylim(ax, ys: List[float], y_pad: float, min_span: float) -> None:
    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    eff_span = max(span, min_span)
    center = (lo + hi) / 2.0
    pad = max(y_pad, eff_span * 0.12)
    lo = max(0.0, center - eff_span / 2.0 - pad)
    hi = min(1.0, center + eff_span / 2.0 + pad)
    if hi - lo < 1e-6:
        lo = max(0.0, lo - max(min_span, 0.01) / 2.0)
        hi = min(1.0, hi + max(min_span, 0.01) / 2.0)
    ax.set_ylim(lo, hi)


def _plot_single_curve(
    out_png: Path,
    xs: List[int],
    ys: List[float],
    title: str,
    y_label: str,
    color: str,
    marker: str,
    y_pad: float,
    min_span: float,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.1, 5.0), dpi=220)
    ax.plot(xs, ys, color=color, marker=marker, linewidth=2.0)
    ax.set_title(title)
    ax.set_xlabel("k (prefix code=k, UT=k)")
    ax.set_ylabel(y_label)
    ax.set_xlim(min(xs), max(xs))
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    _set_adaptive_ylim(ax, ys, y_pad=y_pad, min_span=min_span)
    ax.grid(True, linestyle="--", alpha=0.28)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot estimated p_00 and p_01 as diagonal BoN prefix k changes from 1..64.")
    parser.add_argument(
        "--root",
        default=r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation",
        help="Directory containing *_final_eval_bon_tables.json chunk files.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\qwen7b_k=64_ablation\p00_p01_vs_bon_k_plots",
        help="Output directory.",
    )
    parser.add_argument("--model-name", default="Qwen2.5-7B-Instruct", help="Model name used in titles.")
    parser.add_argument("--y-pad", type=float, default=0.006, help="Lower bound for y padding.")
    parser.add_argument("--min-span", type=float, default=0.05, help="Minimum y-axis span.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    k_values = list(range(1, 65))

    chunk_files = _find_chunk_files(root)
    dataset_curves: Dict[str, List[Dict[str, float]]] = {}
    for dataset, chunk_path in zip(DATASET_ORDER, chunk_files):
        dataset_curves[dataset] = _compute_dataset_curve(_load_json(chunk_path), k_values)

    weighted_rows: List[Dict[str, object]] = []
    y_p00: List[float] = []
    y_p01: List[float] = []
    for idx, k in enumerate(k_values):
        p01_score = sum(dataset_curves[d][idx]["raw_p01_score"] for d in DATASET_ORDER)
        p01_num = sum(dataset_curves[d][idx]["raw_p01_num"] for d in DATASET_ORDER)
        p00_score = sum(dataset_curves[d][idx]["raw_p00_score"] for d in DATASET_ORDER)
        p00_num = sum(dataset_curves[d][idx]["raw_p00_num"] for d in DATASET_ORDER)
        est_p01 = 1.0 - _safe_div(p01_score, p01_num)
        est_p00 = _safe_div(p00_score, p00_num)
        y_p01.append(est_p01)
        y_p00.append(est_p00)
        weighted_rows.append(
            {
                "k": k,
                "estimated_p01": est_p01,
                "estimated_p00": est_p00,
                "raw_p01_score": p01_score,
                "raw_p01_num": p01_num,
                "raw_p00_score": p00_score,
                "raw_p00_num": p00_num,
                "datasets": "|".join(DATASET_ORDER),
            }
        )

    _plot_single_curve(
        out_dir / "datasets_weighted_estimated_p00_vs_bon_k1_64.png",
        k_values,
        y_p00,
        title=f"{args.model_name} | estimated p_00 vs diagonal BoN prefix k",
        y_label="estimated p_00",
        color="#1f77b4",
        marker="o",
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )
    _plot_single_curve(
        out_dir / "datasets_weighted_estimated_p01_vs_bon_k1_64.png",
        k_values,
        y_p01,
        title=f"{args.model_name} | estimated p_01 vs diagonal BoN prefix k",
        y_label="estimated p_01",
        color="#d62728",
        marker="s",
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )
    _write_csv(
        out_dir / "datasets_weighted_p00_p01_vs_bon_k1_64.csv",
        weighted_rows,
        ["k", "estimated_p01", "estimated_p00", "raw_p01_score", "raw_p01_num", "raw_p00_score", "raw_p00_num", "datasets"],
    )

    print(f"out_dir={out_dir}")
    print(f"plot_p00={out_dir / 'datasets_weighted_estimated_p00_vs_bon_k1_64.png'}")
    print(f"plot_p01={out_dir / 'datasets_weighted_estimated_p01_vs_bon_k1_64.png'}")
    print(f"csv={out_dir / 'datasets_weighted_p00_p01_vs_bon_k1_64.csv'}")


if __name__ == "__main__":
    main()
