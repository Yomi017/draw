#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import plot_cluster_tsne_examples_by_dataset as p


CASE_ROOT = Path(r"D:\Code\Temp\caseStudy\data")
OUT_ROOT = CASE_ROOT / "cluster_selection_tsne_by_model"
TARGET_DATASET = "CodeContests"
MIN_CLUSTERS_EXCLUSIVE = 3  # keep candidates with num_clusters > 3
KEEP_N = 2


def _pick_candidates_for_model(model_dir: str) -> List[p.Candidate]:
    candidates: List[p.Candidate] = []
    for mdir, exp_name, fp in p._iter_round05_jsons(CASE_ROOT):
        if mdir != model_dir:
            continue
        items = p._load_items(fp)
        for item_idx, item in enumerate(items):
            cand = p._candidate_from_item(mdir, exp_name, fp, item_idx, item)
            if cand is None:
                continue
            if cand.dataset != TARGET_DATASET:
                continue
            if len(cand.cluster_members_local) <= MIN_CLUSTERS_EXCLUSIVE:
                continue
            candidates.append(cand)
    candidates = sorted(
        candidates,
        key=lambda c: (
            len(c.cluster_members_local),
            len(c.top_candidate_indices),
            len(c.code_wrong_indices),
            c.score,
        ),
        reverse=True,
    )
    return candidates[:KEEP_N]


def _update_model_summary(model_tag: str, codecontests_rows: List[dict]) -> None:
    summary_csv = OUT_ROOT / model_tag / "summary.csv"
    old_rows: List[dict] = []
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
    if summary_csv.exists():
        with summary_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if str(r.get("dataset", "")).strip() != TARGET_DATASET:
                    old_rows.append(r)
                if not fieldnames and r:
                    fieldnames = list(r.keys())

    merged = old_rows + codecontests_rows
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged)
    print(summary_csv)


def main() -> None:
    model_map: Dict[str, str] = {"7B": "CoSPlay-7B", "14B": "CoSPlay-14B"}

    for model_tag, model_dir in model_map.items():
        chosen = _pick_candidates_for_model(model_dir)
        if not chosen:
            print(f"[WARN] no candidate found for {model_tag} with num_clusters > {MIN_CLUSTERS_EXCLUSIVE}")
            continue

        ds_dir = OUT_ROOT / model_tag / TARGET_DATASET
        ds_dir.mkdir(parents=True, exist_ok=True)

        summary_rows: List[dict] = []
        for rank, cand in enumerate(chosen, start=1):
            prefix = f"example_{rank:02d}"
            p._write_candidate_outputs(cand, ds_dir, prefix, rank, summary_rows)

        _update_model_summary(model_tag, summary_rows)

        check_csv = ds_dir / "summary_codecontests_min_clusters_gt3.csv"
        with check_csv.open("w", encoding="utf-8", newline="") as f:
            if summary_rows:
                w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                w.writeheader()
                w.writerows(summary_rows)
        print(check_csv)


if __name__ == "__main__":
    main()
