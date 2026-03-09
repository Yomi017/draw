#!/usr/bin/env python3
"""
Offline ablation for random-input cluster size on round_05 snapshots.

This script does NOT execute any code. It only reuses stored fields in round_05 JSON:
- case_bool_table_rows
- test_bool_table_rows
- random_case_exe_results_1

It reproduces the New_BoN (current) clustering selection logic while varying
how many leading random inputs are used for clustering (e.g. 1/2/4/8).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ERROR_TOKENS = ("traceback", "error", "exception")


def _is_error_output(text: Any) -> bool:
    if text is None:
        return False
    raw = str(text).lower()
    return any(tok in raw for tok in ERROR_TOKENS)


def _normalize_output(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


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
        out = []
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


def _hamming_distance(
    a: Sequence[str],
    b: Sequence[str],
    mask_a: Optional[Sequence[bool]] = None,
    mask_b: Optional[Sequence[bool]] = None,
) -> int:
    count = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if mask_a is not None and mask_b is not None:
            if (i < len(mask_a) and mask_a[i]) or (i < len(mask_b) and mask_b[i]):
                continue
        if x != y:
            count += 1
    return count


def _non_error_match_count(
    a: Sequence[str],
    b: Sequence[str],
    mask_a: Optional[Sequence[bool]] = None,
    mask_b: Optional[Sequence[bool]] = None,
) -> int:
    count = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if mask_a is not None and mask_b is not None:
            if (i < len(mask_a) and mask_a[i]) or (i < len(mask_b) and mask_b[i]):
                continue
        if x == y:
            count += 1
    return count


def _build_error_masks(outputs: Sequence[Sequence[str]]) -> List[List[bool]]:
    return [[_is_error_output(item) for item in row] for row in outputs]


def _cluster_outputs(
    outputs: Sequence[Sequence[str]],
    max_diff: int,
    error_masks: Optional[Sequence[Sequence[bool]]] = None,
) -> List[List[int]]:
    if not outputs:
        return []

    # strict 模式（max_diff<=0）:
    # 仅比较双方都非 error 的位置；任一方为 error 则该位置跳过。
    # 为避免 AB、BC 连通后把 A、C 传递并簇，采用“簇内全成员兼容”分组。
    if max_diff <= 0:
        clusters: List[List[int]] = []
        for idx, out in enumerate(outputs):
            mask_idx = None if error_masks is None else (error_masks[idx] if idx < len(error_masks) else [])
            placed = False
            for cluster in clusters:
                ok = True
                for j in cluster:
                    mask_j = None if error_masks is None else (error_masks[j] if j < len(error_masks) else [])
                    if _hamming_distance(out, outputs[j], mask_idx, mask_j) > 0:
                        ok = False
                        break
                if ok:
                    cluster.append(idx)
                    placed = True
                    break
            if not placed:
                clusters.append([idx])
        return clusters

    parent = list(range(len(outputs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            dist = _hamming_distance(
                outputs[i],
                outputs[j],
                None if error_masks is None else error_masks[i],
                None if error_masks is None else error_masks[j],
            )
            if dist <= max_diff:
                union(i, j)

    clusters: Dict[int, List[int]] = {}
    for idx in range(len(outputs)):
        root = find(idx)
        clusters.setdefault(root, []).append(idx)
    return list(clusters.values())


def _pick_cluster_and_center(
    clusters: Sequence[Sequence[int]],
    outputs: Sequence[Sequence[str]],
    candidate_indices: Sequence[int],
    pass_counts: Sequence[int],
    error_masks: Optional[Sequence[Sequence[bool]]] = None,
    cluster_select_by: str = "score",
) -> Tuple[List[int], int, int]:
    if not clusters:
        return [], -1, 0

    def cluster_match_score(cluster: Sequence[int]) -> int:
        score = 0
        for i in range(len(cluster)):
            for j in range(i + 1, len(cluster)):
                ii = cluster[i]
                jj = cluster[j]
                score += _non_error_match_count(
                    outputs[ii],
                    outputs[jj],
                    None if error_masks is None else error_masks[ii],
                    None if error_masks is None else error_masks[jj],
                )
        return score

    def cluster_key(cluster: Sequence[int]) -> Tuple[int, ...]:
        min_idx = min(candidate_indices[i] for i in cluster)
        mode = str(cluster_select_by).lower()
        if mode == "size":
            # Size-only selection: prioritize largest cluster, then smallest index.
            return (len(cluster), -min_idx)
        if mode == "size_score":
            # Size-first, then score.
            match_score = cluster_match_score(cluster)
            return (len(cluster), match_score, -min_idx)
        match_score = cluster_match_score(cluster)
        pass_sum = sum(pass_counts[candidate_indices[i]] for i in cluster)
        return (match_score, pass_sum, -min_idx)

    best_cluster = list(max(clusters, key=cluster_key))
    if len(best_cluster) == 1:
        return best_cluster, best_cluster[0], 0

    best_center = best_cluster[0]
    best_key: Optional[Tuple[int, int, int, int]] = None
    best_dist = 0

    for i in best_cluster:
        dist_sum = sum(
            _hamming_distance(
                outputs[i],
                outputs[j],
                None if error_masks is None else error_masks[i],
                None if error_masks is None else error_masks[j],
            )
            for j in best_cluster
        )
        match_sum = sum(
            _non_error_match_count(
                outputs[i],
                outputs[j],
                None if error_masks is None else error_masks[i],
                None if error_masks is None else error_masks[j],
            )
            for j in best_cluster
            if j != i
        )
        err_count = sum(error_masks[i]) if error_masks is not None else 0
        key = (-match_sum, err_count, -pass_counts[candidate_indices[i]], candidate_indices[i])
        if best_key is None or key < best_key:
            best_key = key
            best_center = i
            best_dist = dist_sum

    return best_cluster, best_center, best_dist


def _row_all_true(rows: Sequence[Sequence[bool]], idx: int) -> bool:
    if idx < 0 or idx >= len(rows):
        return False
    row = rows[idx]
    if row is None:
        return False
    return all(bool(x) for x in row)


@dataclass
class TaskState:
    pass_counts_current: List[int]
    test_rows_current: List[List[bool]]
    random_outputs_current: List[List[str]]


def _extract_task_state(item: Dict[str, Any]) -> Optional[TaskState]:
    case_rows_raw = item.get("case_bool_table_rows", []) or []
    test_rows_raw = item.get("test_bool_table_rows", []) or []
    random_outputs = item.get("random_case_exe_results_1", []) or []

    case_rows = [_parse_bool_row(r) for r in case_rows_raw]
    pass_counts = [int(sum(row)) for row in case_rows]
    test_rows = [_parse_bool_row(r) for r in test_rows_raw]

    if not pass_counts or not test_rows:
        return None

    n_current = min(len(pass_counts), len(test_rows), len(random_outputs))
    if n_current <= 0:
        return None

    pass_counts = pass_counts[:n_current]
    test_rows = test_rows[:n_current]
    random_outputs = [list(r) for r in random_outputs[:n_current]]

    return TaskState(
        pass_counts_current=pass_counts,
        test_rows_current=test_rows,
        random_outputs_current=random_outputs,
    )


def _select_index_for_k(
    st: TaskState,
    k: int,
    min_top_count: int,
    cluster_max_diff: int,
    cluster_select_by: str = "score",
) -> int:
    pass_counts = st.pass_counts_current
    if not pass_counts:
        return -1

    max_pass = max(pass_counts)
    top_candidates = [idx for idx, cnt in enumerate(pass_counts) if cnt == max_pass]
    best_code_index = int(pass_counts.index(max_pass))

    selected = best_code_index
    if len(top_candidates) < min_top_count:
        return selected

    active_outputs: List[List[str]] = []
    active_indices: List[int] = []

    for code_idx in top_candidates:
        if code_idx >= len(st.random_outputs_current):
            continue
        row = st.random_outputs_current[code_idx]
        sliced = row[:k] if k >= 0 else row
        active_outputs.append([_normalize_output(x) for x in sliced])
        active_indices.append(code_idx)

    if not active_outputs:
        return selected

    error_masks = _build_error_masks(active_outputs)
    clusters = _cluster_outputs(active_outputs, cluster_max_diff, error_masks=error_masks)
    best_cluster, center_idx, _ = _pick_cluster_and_center(
        clusters,
        active_outputs,
        active_indices,
        pass_counts,
        error_masks=error_masks,
        cluster_select_by=cluster_select_by,
    )
    if best_cluster and center_idx >= 0:
        selected = active_indices[center_idx]
    return selected


def _iter_round05_files(case_root: str, recursive: bool) -> Iterable[str]:
    if recursive:
        for root, _, files in os.walk(case_root):
            for name in files:
                if not name.lower().endswith(".json"):
                    continue
                if not name.startswith("round_05"):
                    continue
                if os.path.basename(root) != "self_play_v2_rounds":
                    continue
                yield os.path.join(root, name)
    else:
        for name in os.listdir(case_root):
            if name.startswith("round_05") and name.lower().endswith(".json"):
                yield os.path.join(case_root, name)


def _load_items(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        if isinstance(obj.get("data"), list):
            return [x for x in obj["data"] if isinstance(x, dict)]
    return []


def _get_experiment_dir(file_path: str) -> str:
    """Map a round_05 json file to its experiment folder.

    Example:
    ...\\Cosplay_7b_CodeContests_0\\self_play_v2_rounds\\round_05_xxx.json
      -> ...\\Cosplay_7b_CodeContests_0
    """
    file_path = os.path.abspath(file_path)
    parent = os.path.dirname(file_path)
    if os.path.basename(parent) == "self_play_v2_rounds":
        return os.path.dirname(parent)
    return parent


def run_ablation(
    files: Sequence[str],
    k_values: Sequence[int],
    reference_k: int,
    min_top_count: int,
    cluster_max_diff: int,
    cluster_select_by: str = "score",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, Dict[str, int]]]:
    per_file_rows: List[Dict[str, Any]] = []
    per_experiment_rows: List[Dict[str, Any]] = []
    global_acc: Dict[int, Dict[str, int]] = {
        k: {"success": 0, "total": 0, "changed": 0} for k in k_values
    }
    exp_acc: Dict[str, Dict[int, Dict[str, int]]] = {}
    exp_file_counts: Dict[str, int] = {}

    eval_ks = sorted(set(list(k_values) + [reference_k]))

    for path in files:
        exp_dir = _get_experiment_dir(path)
        if exp_dir not in exp_acc:
            exp_acc[exp_dir] = {k: {"success": 0, "total": 0, "changed": 0} for k in k_values}
            exp_file_counts[exp_dir] = 0
        exp_file_counts[exp_dir] += 1

        items = _load_items(path)
        file_acc = {k: {"success": 0, "total": 0, "changed": 0} for k in k_values}

        for item in items:
            st = _extract_task_state(item)
            if st is None:
                continue

            selected_by_k: Dict[int, int] = {}
            success_by_k: Dict[int, bool] = {}

            for k in eval_ks:
                selected = _select_index_for_k(
                    st,
                    k,
                    min_top_count=min_top_count,
                    cluster_max_diff=cluster_max_diff,
                    cluster_select_by=cluster_select_by,
                )
                selected_by_k[k] = selected
                success_by_k[k] = _row_all_true(st.test_rows_current, selected)

            ref_selected = selected_by_k.get(reference_k, -1)

            for k in k_values:
                file_acc[k]["total"] += 1
                if success_by_k.get(k, False):
                    file_acc[k]["success"] += 1
                if ref_selected >= 0 and selected_by_k.get(k, -1) != ref_selected:
                    file_acc[k]["changed"] += 1

        rel_path = path
        for k in k_values:
            total = file_acc[k]["total"]
            success = file_acc[k]["success"]
            changed = file_acc[k]["changed"]
            row = {
                "file": rel_path,
                "k": k,
                "tasks": total,
                "new_bon_acc": (success / total) if total else 0.0,
                f"changed_vs_k{reference_k}": (changed / total) if total else 0.0,
                "success_count": success,
                "changed_count": changed,
            }
            per_file_rows.append(row)

            global_acc[k]["success"] += success
            global_acc[k]["total"] += total
            global_acc[k]["changed"] += changed
            exp_acc[exp_dir][k]["success"] += success
            exp_acc[exp_dir][k]["total"] += total
            exp_acc[exp_dir][k]["changed"] += changed

    for exp_dir in sorted(exp_acc.keys()):
        model_family = os.path.basename(os.path.dirname(exp_dir))
        experiment = os.path.basename(exp_dir)
        file_count = exp_file_counts.get(exp_dir, 0)
        for k in k_values:
            total = exp_acc[exp_dir][k]["total"]
            success = exp_acc[exp_dir][k]["success"]
            changed = exp_acc[exp_dir][k]["changed"]
            per_experiment_rows.append(
                {
                    "model_family": model_family,
                    "experiment": experiment,
                    "experiment_dir": exp_dir,
                    "files": file_count,
                    "k": k,
                    "tasks": total,
                    "new_bon_acc": (success / total) if total else 0.0,
                    f"changed_vs_k{reference_k}": (changed / total) if total else 0.0,
                    "success_count": success,
                    "changed_count": changed,
                }
            )

    return per_file_rows, per_experiment_rows, global_acc


def write_csv(path: str, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_per_experiment_csvs(
    rows: Sequence[Dict[str, Any]],
    reference_k: int,
    filename: str = "round05_cluster_ablation.csv",
) -> int:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        exp_dir = str(row.get("experiment_dir", "")).strip()
        if not exp_dir:
            continue
        grouped.setdefault(exp_dir, []).append(row)

    fieldnames = [
        "model_family",
        "experiment",
        "k",
        "tasks",
        "new_bon_acc",
        f"changed_vs_k{reference_k}",
        "success_count",
        "changed_count",
        "files",
    ]

    count = 0
    for exp_dir, exp_rows in grouped.items():
        exp_rows_sorted = sorted(exp_rows, key=lambda x: int(x["k"]))
        slim_rows = [{k: r.get(k) for k in fieldnames} for r in exp_rows_sorted]
        out_path = os.path.join(exp_dir, filename)
        write_csv(out_path, slim_rows, fieldnames)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Round-05 random-input cluster-count ablation (offline, no re-execution)."
    )
    parser.add_argument(
        "--case-root",
        default=r"D:\\Code\\Temp\\caseStudy",
        help="Root directory containing caseStudy outputs.",
    )
    parser.add_argument(
        "--k-values",
        default="1,2,4,8",
        help="Comma-separated random input counts used for clustering.",
    )
    parser.add_argument(
        "--reference-k",
        type=int,
        default=16,
        help="Reference K used for changed-rate comparison.",
    )
    parser.add_argument(
        "--random-ut-min-top-count",
        type=int,
        default=2,
        help="Minimum tie size to trigger clustering (same as random_ut_min_top_count).",
    )
    parser.add_argument(
        "--random-ut-cluster-max-diff",
        type=int,
        default=0,
        help="Hamming max_diff used by clustering.",
    )
    parser.add_argument(
        "--cluster-select-by",
        choices=["score", "size", "size_score"],
        default="score",
        help="Cluster selection criterion: score (default), size-only, or size first then score.",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="Only scan case-root itself, not subdirectories.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for CSV summaries (default: <case-root>/ablation_round05_cluster_inputs).",
    )
    args = parser.parse_args()

    k_values = [int(x.strip()) for x in str(args.k_values).split(",") if x.strip()]
    k_values = sorted(set(k_values))
    if not k_values:
        raise ValueError("No valid k-values provided.")

    case_root = os.path.abspath(args.case_root)
    files = sorted(_iter_round05_files(case_root, recursive=not args.non_recursive))
    if not files:
        raise FileNotFoundError(f"No round_05 JSON files found under: {case_root}")

    per_file_rows, per_experiment_rows, global_acc = run_ablation(
        files=files,
        k_values=k_values,
        reference_k=int(args.reference_k),
        min_top_count=int(args.random_ut_min_top_count),
        cluster_max_diff=int(args.random_ut_cluster_max_diff),
        cluster_select_by=str(args.cluster_select_by),
    )

    summary_rows: List[Dict[str, Any]] = []
    for k in k_values:
        total = global_acc[k]["total"]
        success = global_acc[k]["success"]
        changed = global_acc[k]["changed"]
        summary_rows.append(
            {
                "k": k,
                "tasks": total,
                "new_bon_acc": (success / total) if total else 0.0,
                f"changed_vs_k{args.reference_k}": (changed / total) if total else 0.0,
                "success_count": success,
                "changed_count": changed,
                "files": len(files),
            }
        )

    out_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else os.path.join(case_root, "ablation_round05_cluster_inputs")
    )

    by_file_csv = os.path.join(out_dir, "round05_cluster_ablation_by_file.csv")
    by_experiment_csv = os.path.join(out_dir, "round05_cluster_ablation_by_experiment.csv")
    summary_csv = os.path.join(out_dir, "round05_cluster_ablation_summary.csv")

    write_csv(
        by_file_csv,
        per_file_rows,
        [
            "file",
            "k",
            "tasks",
            "new_bon_acc",
            f"changed_vs_k{args.reference_k}",
            "success_count",
            "changed_count",
        ],
    )
    write_csv(
        by_experiment_csv,
        per_experiment_rows,
        [
            "model_family",
            "experiment",
            "experiment_dir",
            "files",
            "k",
            "tasks",
            "new_bon_acc",
            f"changed_vs_k{args.reference_k}",
            "success_count",
            "changed_count",
        ],
    )
    write_csv(
        summary_csv,
        summary_rows,
        [
            "k",
            "tasks",
            "new_bon_acc",
            f"changed_vs_k{args.reference_k}",
            "success_count",
            "changed_count",
            "files",
        ],
    )
    per_exp_written = write_per_experiment_csvs(
        per_experiment_rows,
        reference_k=int(args.reference_k),
        filename="round05_cluster_ablation.csv",
    )

    print(f"round_05 files: {len(files)}")
    print(f"summary csv: {summary_csv}")
    print(f"by-experiment csv: {by_experiment_csv}")
    print(f"by-file csv: {by_file_csv}")
    print(f"per-experiment csv written: {per_exp_written}")
    print(f"cluster_select_by: {args.cluster_select_by}")
    print("=== Overall ===")
    for row in summary_rows:
        print(
            f"k={row['k']:>2} | tasks={row['tasks']} | "
            f"new_bon_acc={row['new_bon_acc']:.4f} | "
            f"changed_vs_k{args.reference_k}={row[f'changed_vs_k{args.reference_k}']:.4f}"
        )


if __name__ == "__main__":
    main()
