#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import plot_cluster_tsne_examples_by_dataset as p


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
OUT_MODEL_DIR = CASE_ROOT / "cluster_selection_tsne_by_model" / "7B"
TARGET_DATASET = "LiveCodeBench"
MODEL_DIR = "CoSPlay-7B"
KEEP_N = 2


def _selected_cluster_stats(c: p.Candidate) -> Tuple[int, int, int]:
    # returns (selected_cluster_size, selected_cluster_correct_count, selected_cluster_wrong_count)
    if c.selected_k16 not in c.code_indices:
        return (0, 0, 0)
    local_idx = c.code_indices.index(c.selected_k16)
    if local_idx >= len(c.cluster_assign_local):
        return (0, 0, 0)
    cid = c.cluster_assign_local[local_idx]
    if cid < 0 or cid >= len(c.cluster_members_local):
        return (0, 0, 0)

    correct_set = set(c.code_correct_indices)
    members_local = c.cluster_members_local[cid]
    size = len(members_local)
    c_cnt = 0
    for li in members_local:
        if c.code_indices[li] in correct_set:
            c_cnt += 1
    w_cnt = size - c_cnt
    return (size, c_cnt, w_cnt)


def _pick_candidates() -> List[Tuple[p.Candidate, Tuple[int, int, int]]]:
    picked: List[Tuple[p.Candidate, Tuple[int, int, int]]] = []
    for mdir, exp_name, fp in p._iter_round05_jsons(CASE_ROOT):
        if mdir != MODEL_DIR:
            continue
        items = p._load_items(fp)
        for item_idx, item in enumerate(items):
            c = p._candidate_from_item(mdir, exp_name, fp, item_idx, item)
            if c is None or c.dataset != TARGET_DATASET:
                continue
            if len(c.cluster_members_local) <= 3:
                continue
            sel_size, c_cnt, w_cnt = _selected_cluster_stats(c)
            if sel_size <= 1:
                continue
            # "correct cluster": selected cluster should be correct-dominant.
            if c_cnt <= w_cnt:
                continue
            picked.append((c, (sel_size, c_cnt, w_cnt)))

    picked = sorted(
        picked,
        key=lambda t: (
            t[1][0],                 # selected cluster size
            t[1][1],                 # correct count in selected cluster
            -t[1][2],                # fewer wrong in selected cluster
            len(t[0].cluster_members_local),
            len(t[0].top_candidate_indices),
            len(t[0].code_wrong_indices),
            t[0].score,
        ),
        reverse=True,
    )
    return picked[:KEEP_N]


def _update_summary_csv(rows_new: List[dict]) -> None:
    summary_csv = OUT_MODEL_DIR / "summary.csv"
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
                if str(r.get("dataset", "")).strip() != TARGET_DATASET:
                    keep_rows.append(r)
    merged = keep_rows + rows_new
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged)
    print(summary_csv)


def main() -> None:
    chosen = _pick_candidates()
    if not chosen:
        print("[WARN] no 7B LiveCodeBench candidate matched constraints")
        return

    ds_dir = OUT_MODEL_DIR / TARGET_DATASET
    ds_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[dict] = []
    check_rows: List[dict] = []

    for rank, (cand, stats) in enumerate(chosen, start=1):
        prefix = f"example_{rank:02d}"
        p._write_candidate_outputs(cand, ds_dir, prefix, rank, summary_rows)
        sel_size, c_cnt, w_cnt = stats
        check_rows.append(
            {
                "rank": rank,
                "experiment": cand.experiment,
                "item_idx": cand.item_idx,
                "task_id": cand.task_id,
                "selected_k16": cand.selected_k16,
                "selected_cluster_size": sel_size,
                "selected_cluster_correct_count": c_cnt,
                "selected_cluster_wrong_count": w_cnt,
                "num_clusters": len(cand.cluster_members_local),
                "top_candidate_count": len(cand.top_candidate_indices),
                "wrong_count_all16": len(cand.code_wrong_indices),
                "png_raw": str(ds_dir / f"{prefix}_k16_tsne_raw.png"),
                "png_spread": str(ds_dir / f"{prefix}_k16_tsne_spread.png"),
            }
        )

    _update_summary_csv(summary_rows)

    check_csv = ds_dir / "summary_large_correct_cluster_non_singleton.csv"
    with check_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(check_rows[0].keys()))
        w.writeheader()
        w.writerows(check_rows)
    print(check_csv)


if __name__ == "__main__":
    main()
