#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

import plot_cluster_tsne_examples_by_dataset as p


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
OUT_DS_DIR = CASE_ROOT / "cluster_selection_tsne_by_model" / "7B" / "LiveCodeBench"
SUMMARY_7B = CASE_ROOT / "cluster_selection_tsne_by_model" / "7B" / "summary.csv"
CHECK_CSV = OUT_DS_DIR / "summary_compact_reselect.csv"


def _candidate_quality(c: p.Candidate) -> Dict[str, float]:
    xs = c.coords_spread[:, 0]
    ys = c.coords_spread[:, 1]
    x_span = float(np.ptp(xs)) if len(xs) else 0.0
    y_span = float(np.ptp(ys)) if len(ys) else 0.0
    center = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=float)
    dist = np.sqrt((xs - center[0]) ** 2 + (ys - center[1]) ** 2)
    med = float(np.median(dist)) + 1e-9
    outlier_ratio = float(np.max(dist) / med) if len(dist) else 999.0
    span_min = min(x_span, y_span) + 1e-9
    span_max = max(x_span, y_span)
    aspect_ratio = float(span_max / span_min)
    size_sorted = sorted((len(m) for m in c.cluster_members_local), reverse=True)
    largest = int(size_sorted[0]) if size_sorted else 0
    second = int(size_sorted[1]) if len(size_sorted) > 1 else 0
    return {
        "x_span": x_span,
        "y_span": y_span,
        "outlier_ratio": outlier_ratio,
        "aspect_ratio": aspect_ratio,
        "largest_cluster": largest,
        "second_cluster": second,
    }


def _pick_best_candidate() -> p.Candidate:
    pool: List[p.Candidate] = []
    for model_dir, exp_name, fp in p._iter_round05_jsons(CASE_ROOT):
        if model_dir != "CoSPlay-7B":
            continue
        if "livecodebench" not in exp_name.lower():
            continue
        items = p._load_items(fp)
        for item_idx, item in enumerate(items):
            cand = p._candidate_from_item(model_dir, exp_name, fp, item_idx, item)
            if cand is None or cand.dataset != "LiveCodeBench":
                continue
            if not cand.selected_correct:
                continue
            if len(cand.top_candidate_indices) < 4:
                continue
            if len(cand.cluster_members_local) < 4:
                continue
            largest = max(len(m) for m in cand.cluster_members_local)
            if largest < 4:
                continue
            q = _candidate_quality(cand)
            # Avoid very flat examples.
            if q["aspect_ratio"] > 1.7:
                continue
            # Avoid examples dominated by extreme outliers.
            if q["outlier_ratio"] > 2.2:
                continue
            pool.append(cand)

    if not pool:
        raise RuntimeError("No candidate matched constraints for 7B LiveCodeBench.")

    def rank_key(c: p.Candidate):
        q = _candidate_quality(c)
        # Prefer balanced aspect first, then compactness/outlier robustness.
        return (
            abs(np.log(q["aspect_ratio"])),
            q["outlier_ratio"],
            q["x_span"] + q["y_span"],
            -len(c.top_candidate_indices),
            -len(c.cluster_members_local),
        )

    pool.sort(key=rank_key)
    return pool[0]


def _update_summary_7b(new_row: Dict[str, object]) -> None:
    if not SUMMARY_7B.exists():
        return
    with SUMMARY_7B.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else list(new_row.keys())

    out: List[Dict[str, object]] = []
    replaced = False
    for r in rows:
        if r.get("dataset") == "LiveCodeBench" and str(r.get("rank")) == "1":
            out.append({k: str(new_row.get(k, "")) for k in fieldnames})
            replaced = True
        else:
            out.append(r)
    if not replaced:
        out.append({k: str(new_row.get(k, "")) for k in fieldnames})

    def order_key(r: Dict[str, object]):
        ds = str(r.get("dataset", ""))
        try:
            rank = int(str(r.get("rank", "999")))
        except Exception:
            rank = 999
        return (ds, rank)

    out.sort(key=order_key)
    with SUMMARY_7B.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out)


def main() -> None:
    OUT_DS_DIR.mkdir(parents=True, exist_ok=True)
    cand = _pick_best_candidate()
    summary_rows: List[Dict[str, object]] = []
    p._write_candidate_outputs(
        cand,
        OUT_DS_DIR,
        prefix="example_01",
        rank_label=1,
        summary_rows=summary_rows,
        tag="compact_reselect",
    )
    row = summary_rows[0]
    _update_summary_7b(row)

    q = _candidate_quality(cand)
    with CHECK_CSV.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "dataset",
            "model_dir",
            "experiment",
            "item_idx",
            "task_id",
            "selected_k16",
            "selected_correct",
            "top_candidate_count",
            "num_clusters",
            "largest_cluster",
            "second_cluster",
            "x_span",
            "y_span",
            "outlier_ratio",
            "aspect_ratio",
            "png_raw",
            "png_spread",
            "matrix_csv",
            "meta_json",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerow(
            {
                "dataset": cand.dataset,
                "model_dir": cand.model_dir,
                "experiment": cand.experiment,
                "item_idx": cand.item_idx,
                "task_id": cand.task_id,
                "selected_k16": cand.selected_k16,
                "selected_correct": cand.selected_correct,
                "top_candidate_count": len(cand.top_candidate_indices),
                "num_clusters": len(cand.cluster_members_local),
                "largest_cluster": q["largest_cluster"],
                "second_cluster": q["second_cluster"],
                "x_span": q["x_span"],
                "y_span": q["y_span"],
                "outlier_ratio": q["outlier_ratio"],
                "aspect_ratio": q["aspect_ratio"],
                "png_raw": str(OUT_DS_DIR / "example_01_k16_tsne_raw.png"),
                "png_spread": str(OUT_DS_DIR / "example_01_k16_tsne_spread.png"),
                "matrix_csv": str(OUT_DS_DIR / "example_01_k16_matrix.csv"),
                "meta_json": str(OUT_DS_DIR / "example_01_k16_metadata.json"),
            }
        )

    print(f"picked item_idx={cand.item_idx}, exp={cand.experiment}")
    print(CHECK_CSV)


if __name__ == "__main__":
    main()
