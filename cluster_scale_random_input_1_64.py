#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


ORIG_NAME_RE = re.compile(r"outputs_results_eval_(Qwen2\.5-(?:7B|14B)-Instruct)_([^_]+)_chunk_(\d+)\.json$")
ROUND05_NAME_RE = re.compile(r"round_05_results_eval_(Qwen2\.5-(?:7B|14B)-Instruct)_([^_]+)_chunk_(\d+)\.json$")
RAND_NAME_RE = re.compile(r"exec_output__(Qwen2\.5-(?:7B|14B)-Instruct)__([^_]+)__chunk_(\d+)__(.+)\.json$")
ERROR_TOKENS = ("traceback", "error", "exception")


@dataclass(frozen=True)
class FileKey:
    model: str
    dataset: str
    chunk: int
    experiment: str


@dataclass
class TaskState:
    pass_counts_current: List[int]
    test_rows_current: List[List[bool]]
    random_outputs_64: List[List[str]]


# ------------------------- JSON streaming -------------------------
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
                # Last attempt for trailing buffered object.
                pos = 0
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos < len(buf) and buf[pos] != "]":
                    obj, _ = decoder.raw_decode(buf, pos)
                    if isinstance(obj, dict):
                        yield obj
                return


# ------------------------- clustering helpers -------------------------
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


def _ensure_str_list(row: Any, limit: int) -> List[str]:
    out: List[str] = []
    if isinstance(row, list):
        out = ["" if x is None else str(x) for x in row]
    elif row is None:
        out = []
    else:
        out = [str(row)]
    if len(out) >= limit:
        return out[:limit]
    return out + [""] * (limit - len(out))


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
            return (len(cluster), -min_idx)
        if mode == "size_score":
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


# ------------------------- core logic -------------------------
def _parse_orig_key(path: Path) -> Optional[FileKey]:
    m = ORIG_NAME_RE.match(path.name)
    if m:
        return FileKey(model=m.group(1), dataset=m.group(2), chunk=int(m.group(3)), experiment=path.parent.name)
    m = ROUND05_NAME_RE.match(path.name)
    if m:
        # round_05 files live under self_play_v2_rounds; experiment is its parent directory.
        exp_name = path.parent.parent.name if path.parent.name == "self_play_v2_rounds" else path.parent.name
        return FileKey(model=m.group(1), dataset=m.group(2), chunk=int(m.group(3)), experiment=exp_name)
    return None


def _parse_rand_key(path: Path) -> Optional[FileKey]:
    m = RAND_NAME_RE.match(path.name)
    if not m:
        return None
    return FileKey(model=m.group(1), dataset=m.group(2), chunk=int(m.group(3)), experiment=m.group(4))


def pair_files(orig_root: Path, rand_root: Path) -> List[Tuple[FileKey, Path, Path]]:
    orig_map: Dict[FileKey, Path] = {}
    rand_map: Dict[FileKey, Path] = {}
    orig_source: Dict[FileKey, str] = {}

    for p in orig_root.rglob("outputs_results_eval_*.json"):
        key = _parse_orig_key(p)
        if key is None:
            continue
        if key in orig_map:
            raise RuntimeError(f"Duplicate original key: {key}\n- {orig_map[key]}\n- {p}")
        orig_map[key] = p
        orig_source[key] = "outputs"

    # Fallback source for experiments that do not have copied outputs_results_eval files.
    for p in orig_root.rglob("round_05_results_eval_*.json"):
        key = _parse_orig_key(p)
        if key is None:
            continue
        if key in orig_map:
            # Prefer outputs_results_eval when both exist for the same key.
            if orig_source.get(key) != "outputs":
                raise RuntimeError(f"Duplicate original key: {key}\n- {orig_map[key]}\n- {p}")
            continue
        orig_map[key] = p
        orig_source[key] = "round_05"

    for p in rand_root.glob("exec_output__*.json"):
        key = _parse_rand_key(p)
        if key is None:
            continue
        if key in rand_map:
            raise RuntimeError(f"Duplicate random key: {key}\n- {rand_map[key]}\n- {p}")
        rand_map[key] = p

    keys = sorted(set(orig_map.keys()) & set(rand_map.keys()), key=lambda x: (x.model, x.dataset, x.experiment, x.chunk))
    only_orig = sorted(set(orig_map.keys()) - set(rand_map.keys()), key=lambda x: (x.model, x.dataset, x.experiment, x.chunk))
    only_rand = sorted(set(rand_map.keys()) - set(orig_map.keys()), key=lambda x: (x.model, x.dataset, x.experiment, x.chunk))

    if only_orig:
        raise RuntimeError(f"Found original-only files ({len(only_orig)}), sample={only_orig[:5]}")
    if only_rand:
        raise RuntimeError(f"Found random-only files ({len(only_rand)}), sample={only_rand[:5]}")

    return [(k, orig_map[k], rand_map[k]) for k in keys]


def _extract_task_state(orig_item: Dict[str, Any], rand_item: Dict[str, Any]) -> Optional[TaskState]:
    orig_codes = orig_item.get("generated_code", []) or []
    rand_codes = rand_item.get("generated_code", []) or []
    if not isinstance(orig_codes, list):
        orig_codes = [orig_codes]
    if not isinstance(rand_codes, list):
        rand_codes = [rand_codes]

    case_table = orig_item.get("case_bool_table", []) or []
    test_table = orig_item.get("test_bool_table", []) or []
    old_random = orig_item.get("random_case_exe_results_1", []) or []
    new_random = rand_item.get("random_case_exe_results", []) or []

    n_code = min(16, len(orig_codes), len(rand_codes), len(case_table), len(test_table), len(old_random), len(new_random))
    if n_code <= 0:
        return None

    pass_counts: List[int] = []
    test_rows: List[List[bool]] = []
    random_outputs_64: List[List[str]] = []

    for i in range(n_code):
        case_row = _parse_bool_row(case_table[i])
        pass_counts.append(int(sum(1 for x in case_row[:16] if x)))  # fixed old 16x16 BoN signal

        test_rows.append(_parse_bool_row(test_table[i]))

        old_row = _ensure_str_list(old_random[i], limit=16)
        new_row = _ensure_str_list(new_random[i], limit=48)
        combined = old_row + new_row
        if len(combined) < 64:
            combined.extend([""] * (64 - len(combined)))
        random_outputs_64.append(combined[:64])

    return TaskState(
        pass_counts_current=pass_counts,
        test_rows_current=test_rows,
        random_outputs_64=random_outputs_64,
    )


def _select_index_for_k(
    st: TaskState,
    k: int,
    min_top_count: int,
    cluster_max_diff: int,
    cluster_select_by: str,
) -> int:
    pass_counts = st.pass_counts_current
    if not pass_counts:
        return -1

    max_pass = max(pass_counts)
    top_candidates = [idx for idx, cnt in enumerate(pass_counts) if cnt == max_pass]
    best_code_index = int(pass_counts.index(max_pass))

    if len(top_candidates) < min_top_count:
        return best_code_index

    active_outputs: List[List[str]] = []
    active_indices: List[int] = []
    for code_idx in top_candidates:
        if code_idx >= len(st.random_outputs_64):
            continue
        row = st.random_outputs_64[code_idx]
        sliced = row[:k]
        active_outputs.append([_normalize_output(x) for x in sliced])
        active_indices.append(code_idx)

    if not active_outputs:
        return best_code_index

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
        return active_indices[center_idx]
    return best_code_index


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        w.writerows(rows)


def _parse_k_values(raw: str) -> List[int]:
    raw = str(raw).strip()
    if not raw:
        return list(range(1, 65))
    if "-" in raw and "," not in raw:
        a, b = raw.split("-", 1)
        lo, hi = int(a), int(b)
        if lo > hi:
            lo, hi = hi, lo
        return list(range(lo, hi + 1))
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    vals = sorted(set(vals))
    return vals


def run(
    pairs: Sequence[Tuple[FileKey, Path, Path]],
    k_values: Sequence[int],
    reference_k: int,
    min_top_count: int,
    cluster_max_diff: int,
    cluster_select_by: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    eval_ks = sorted(set(list(k_values) + [reference_k]))

    global_acc: Dict[int, Dict[str, int]] = {k: {"success": 0, "total": 0, "changed": 0} for k in k_values}
    exp_acc: Dict[Tuple[str, str], Dict[int, Dict[str, int]]] = {}
    per_file_rows: List[Dict[str, Any]] = []

    diag = Counter(
        {
            "pair_count": 0,
            "task_pairs": 0,
            "task_processed": 0,
            "task_skipped_state_none": 0,
            "task_question_mismatch": 0,
            "task_count_mismatch_files": 0,
        }
    )

    for idx, (key, orig_path, rand_path) in enumerate(pairs, 1):
        diag["pair_count"] += 1

        exp_key = (key.model, key.experiment)
        if exp_key not in exp_acc:
            exp_acc[exp_key] = {k: {"success": 0, "total": 0, "changed": 0} for k in k_values}

        file_acc = {k: {"success": 0, "total": 0, "changed": 0} for k in k_values}
        task_skipped = 0

        it_orig = iter_json_array(orig_path)
        it_rand = iter_json_array(rand_path)

        while True:
            end_o = end_r = False
            try:
                o = next(it_orig)
            except StopIteration:
                end_o = True
                o = None
            try:
                r = next(it_rand)
            except StopIteration:
                end_r = True
                r = None

            if end_o and end_r:
                break

            if end_o != end_r:
                diag["task_count_mismatch_files"] += 1
                break

            diag["task_pairs"] += 1

            if o.get("question") != r.get("question"):
                diag["task_question_mismatch"] += 1
                task_skipped += 1
                continue

            st = _extract_task_state(o, r)
            if st is None:
                diag["task_skipped_state_none"] += 1
                task_skipped += 1
                continue

            diag["task_processed"] += 1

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

        for k in k_values:
            total = file_acc[k]["total"]
            success = file_acc[k]["success"]
            changed = file_acc[k]["changed"]

            global_acc[k]["total"] += total
            global_acc[k]["success"] += success
            global_acc[k]["changed"] += changed

            exp_acc[exp_key][k]["total"] += total
            exp_acc[exp_key][k]["success"] += success
            exp_acc[exp_key][k]["changed"] += changed

            per_file_rows.append(
                {
                    "model": key.model,
                    "dataset": key.dataset,
                    "chunk": key.chunk,
                    "experiment": key.experiment,
                    "orig_file": str(orig_path),
                    "rand_file": str(rand_path),
                    "k": k,
                    "tasks": total,
                    "new_bon_acc": (success / total) if total else 0.0,
                    f"changed_vs_k{reference_k}": (changed / total) if total else 0.0,
                    "success_count": success,
                    "changed_count": changed,
                    "skipped_tasks": task_skipped,
                }
            )

        print(
            f"[{idx}/{len(pairs)}] {key.model} {key.dataset} chunk={key.chunk} exp={key.experiment} "
            f"processed={file_acc[k_values[0]]['total']} skipped={task_skipped}",
            flush=True,
        )

    per_experiment_rows: List[Dict[str, Any]] = []
    for (model, experiment), per_k in sorted(exp_acc.items(), key=lambda x: (x[0][0], x[0][1])):
        model_family = "CoSPlay-14B" if "14B" in model else "CoSPlay-7B"
        for k in k_values:
            total = per_k[k]["total"]
            success = per_k[k]["success"]
            changed = per_k[k]["changed"]
            per_experiment_rows.append(
                {
                    "model_family": model_family,
                    "model": model,
                    "experiment": experiment,
                    "k": k,
                    "tasks": total,
                    "new_bon_acc": (success / total) if total else 0.0,
                    f"changed_vs_k{reference_k}": (changed / total) if total else 0.0,
                    "success_count": success,
                    "changed_count": changed,
                }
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
                f"changed_vs_k{reference_k}": (changed / total) if total else 0.0,
                "success_count": success,
                "changed_count": changed,
                "pairs": len(pairs),
            }
        )

    return per_file_rows, per_experiment_rows, summary_rows, dict(diag)


def write_per_experiment_local_csvs(
    rows: Sequence[Dict[str, Any]],
    output_root: Path,
    reference_k: int,
) -> int:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model"]), str(row["experiment"]))
        grouped.setdefault(key, []).append(row)

    count = 0
    for (model, experiment), arr in grouped.items():
        arr_sorted = sorted(arr, key=lambda x: int(x["k"]))
        path = output_root / f"{experiment}__{model}__cluster_scale_k1_64.csv"
        _write_csv(
            path,
            arr_sorted,
            [
                "model_family",
                "model",
                "experiment",
                "k",
                "tasks",
                "new_bon_acc",
                f"changed_vs_k{reference_k}",
                "success_count",
                "changed_count",
            ],
        )
        count += 1
    return count


def plot_summary(summary_rows: Sequence[Dict[str, Any]], output_png: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    xs = [int(r["k"]) for r in summary_rows]
    ys = [float(r["new_bon_acc"]) for r in summary_rows]

    lo = min(ys)
    hi = max(ys)
    span = hi - lo
    if span < 0.0:
        span = 0.0
    # Keep the summary plot readable without collapsing into a flat line.
    eff_span = max(span, 0.008)
    center = (lo + hi) / 2.0
    pad = max(0.001, eff_span * 0.12)
    y_lo = max(0.0, center - eff_span / 2.0 - pad)
    y_hi = min(1.0, center + eff_span / 2.0 + pad)
    if y_hi - y_lo < 1e-6:
        y_lo = max(0.0, y_lo - 0.01 / 2.0)
        y_hi = min(1.0, y_hi + 0.01 / 2.0)

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=220)
    ax.plot(xs, ys, color="#1f77b4", marker="o", linewidth=2.0, markersize=3.8)
    ax.set_title("Cluster Scale by Random Inputs (k=1..64)")
    ax.set_xlabel("k (random inputs used for clustering)")
    ax.set_ylabel("BoN accuracy (fixed old 16x16 evaluation)")
    ax.set_xlim(min(xs), max(xs))
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline cluster-scale analysis: fixed old 16x16 BoN, random-input clustering from 1..64 (old16 + new48)."
    )
    parser.add_argument(
        "--orig-root",
        default=r"D:\Code\Temp\caseStudy\data\data",
        help="Root for original outputs_results_eval_*.json files.",
    )
    parser.add_argument(
        "--rand-root",
        default=r"D:\Code\Temp\caseStudy\data\random_data\outputs",
        help="Root for exec_output__*.json files.",
    )
    parser.add_argument(
        "--k-values",
        default="1-64",
        help="Range/list of random-input counts for clustering (e.g. '1-64' or '1,2,4,8,16,32,64').",
    )
    parser.add_argument(
        "--reference-k",
        type=int,
        default=16,
        help="Reference k used for changed-rate comparison.",
    )
    parser.add_argument(
        "--random-ut-min-top-count",
        type=int,
        default=1,
        help="Minimum tie size to trigger clustering among top-pass codes.",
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
        help="Cluster selection criterion.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"D:\Code\Temp\caseStudy\data\cluster_scale_k1_64_random_input",
        help="Where CSV/plot outputs are written.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable summary plot generation.",
    )
    args = parser.parse_args()

    orig_root = Path(args.orig_root).resolve()
    rand_root = Path(args.rand_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    k_values = _parse_k_values(args.k_values)
    if not k_values:
        raise ValueError("No valid k-values provided.")

    pairs = pair_files(orig_root, rand_root)
    print(f"paired_files={len(pairs)}", flush=True)

    per_file_rows, per_experiment_rows, summary_rows, diag = run(
        pairs=pairs,
        k_values=k_values,
        reference_k=int(args.reference_k),
        min_top_count=int(args.random_ut_min_top_count),
        cluster_max_diff=int(args.random_ut_cluster_max_diff),
        cluster_select_by=str(args.cluster_select_by),
    )

    by_file_csv = out_dir / "cluster_scale_k1_64_by_file.csv"
    by_exp_csv = out_dir / "cluster_scale_k1_64_by_experiment.csv"
    summary_csv = out_dir / "cluster_scale_k1_64_summary.csv"

    _write_csv(
        by_file_csv,
        per_file_rows,
        [
            "model",
            "dataset",
            "chunk",
            "experiment",
            "orig_file",
            "rand_file",
            "k",
            "tasks",
            "new_bon_acc",
            f"changed_vs_k{args.reference_k}",
            "success_count",
            "changed_count",
            "skipped_tasks",
        ],
    )
    _write_csv(
        by_exp_csv,
        per_experiment_rows,
        [
            "model_family",
            "model",
            "experiment",
            "k",
            "tasks",
            "new_bon_acc",
            f"changed_vs_k{args.reference_k}",
            "success_count",
            "changed_count",
        ],
    )
    _write_csv(
        summary_csv,
        summary_rows,
        [
            "k",
            "tasks",
            "new_bon_acc",
            f"changed_vs_k{args.reference_k}",
            "success_count",
            "changed_count",
            "pairs",
        ],
    )

    local_count = write_per_experiment_local_csvs(
        rows=per_experiment_rows,
        output_root=out_dir / "per_experiment",
        reference_k=int(args.reference_k),
    )

    if not args.no_plot:
        plot_summary(summary_rows, out_dir / "cluster_scale_k1_64_summary.png")

    summary_txt = out_dir / "cluster_scale_k1_64_summary.txt"
    summary_txt.parent.mkdir(parents=True, exist_ok=True)
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write(f"orig_root={orig_root}\n")
        f.write(f"rand_root={rand_root}\n")
        f.write(f"paired_files={len(pairs)}\n")
        f.write(f"k_values={k_values}\n")
        f.write(f"reference_k={args.reference_k}\n")
        f.write(f"random_ut_min_top_count={args.random_ut_min_top_count}\n")
        f.write(f"random_ut_cluster_max_diff={args.random_ut_cluster_max_diff}\n")
        f.write(f"cluster_select_by={args.cluster_select_by}\n")
        f.write(f"diag={diag}\n")
        if summary_rows:
            f.write(f"k1_acc={summary_rows[0]['new_bon_acc']:.6f}\n")
            f.write(f"k16_acc={next((r['new_bon_acc'] for r in summary_rows if int(r['k']) == 16), 0.0):.6f}\n")
            f.write(f"k64_acc={next((r['new_bon_acc'] for r in summary_rows if int(r['k']) == 64), 0.0):.6f}\n")

    print(f"summary_csv: {summary_csv}")
    print(f"by_experiment_csv: {by_exp_csv}")
    print(f"by_file_csv: {by_file_csv}")
    print(f"per_experiment_csv_count: {local_count}")
    print(f"summary_txt: {summary_txt}")
    if not args.no_plot:
        print(f"summary_png: {out_dir / 'cluster_scale_k1_64_summary.png'}")
    print("diag:", diag)


if __name__ == "__main__":
    main()
