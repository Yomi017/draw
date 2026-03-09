#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Set

import plot_cluster_tsne_examples_by_dataset as p


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
OUT_ROOT = CASE_ROOT / "cluster_selection_tsne_by_model" / "7B"
MODEL_DIR = "CoSPlay-7B"
TARGET_DATASETS: Set[str] = {"CodeForces", "LiveCodeBench"}
MIN_CLUSTERS_EXCLUSIVE = 3  # keep num_clusters > 3
KEEP_N = 2


def _pick_for_dataset(dataset: str) -> List[p.Candidate]:
    arr: List[p.Candidate] = []
    for mdir, exp_name, fp in p._iter_round05_jsons(CASE_ROOT):
        if mdir != MODEL_DIR:
            continue
        items = p._load_items(fp)
        for item_idx, item in enumerate(items):
            cand = p._candidate_from_item(mdir, exp_name, fp, item_idx, item)
            if cand is None or cand.dataset != dataset:
                continue
            if len(cand.cluster_members_local) <= MIN_CLUSTERS_EXCLUSIVE:
                continue
            arr.append(cand)
    arr = sorted(
        arr,
        key=lambda c: (
            len(c.cluster_members_local),
            len(c.top_candidate_indices),
            len(c.code_wrong_indices),
            c.score,
        ),
        reverse=True,
    )
    return arr[:KEEP_N]


def _replace_rows_in_summary(summary_csv: Path, replace_by_dataset: Dict[str, List[dict]]) -> None:
    fieldnames = [
        "dataset",
        "rank",
        "tag",
        "model_dir",
        "experiment",
        "item_idx",
        "task_id",
        "selected_k16",
        "num_codes_plotted",
        "top_candidate_count",
        "max_pass_count",
        "num_clusters",
        "wrong_count_all16",
        "png_raw",
        "png_spread",
        "matrix_csv",
        "meta_json",
    ]
    keep_rows: List[dict] = []
    if summary_csv.exists():
        with summary_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ds = str(r.get("dataset", "")).strip()
                if ds in replace_by_dataset:
                    continue
                keep_rows.append(r)

    merged = keep_rows[:]
    for ds in sorted(replace_by_dataset.keys()):
        merged.extend(replace_by_dataset[ds])

    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged)
    print(summary_csv)


def main() -> None:
    rows_to_replace: Dict[str, List[dict]] = {}

    for ds in sorted(TARGET_DATASETS):
        chosen = _pick_for_dataset(ds)
        if not chosen:
            print(f"[WARN] no 7B candidate for {ds} with num_clusters > {MIN_CLUSTERS_EXCLUSIVE}")
            continue

        ds_dir = OUT_ROOT / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        summary_rows: List[dict] = []
        for rank, cand in enumerate(chosen, start=1):
            prefix = f"example_{rank:02d}"
            p._write_candidate_outputs(cand, ds_dir, prefix, rank, summary_rows)

        check_csv = ds_dir / "summary_min_clusters_gt3.csv"
        with check_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(check_csv)
        rows_to_replace[ds] = summary_rows

    _replace_rows_in_summary(OUT_ROOT / "summary.csv", rows_to_replace)


if __name__ == "__main__":
    main()
