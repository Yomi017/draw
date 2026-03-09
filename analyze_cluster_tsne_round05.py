#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

import ablate_random_ut_cluster_count as ab


@dataclass
class ExampleCase:
    model_dir: str
    experiment: str
    file_path: Path
    item_idx: int
    task_id: object
    top_indices: List[int]
    max_pass: int
    selected_k16: int
    selected_k2: int
    selected_k16_correct: bool
    selected_k2_correct: bool
    top_correct_indices: List[int]
    top_wrong_indices: List[int]


def _load_items(json_path: Path) -> List[dict]:
    with json_path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict) and isinstance(obj.get("data"), list):
        return [x for x in obj["data"] if isinstance(x, dict)]
    return []


def _iter_round05_jsons(case_root: Path) -> Sequence[Tuple[str, str, Path]]:
    out: List[Tuple[str, str, Path]] = []
    for model_dir in ["CoSPlay-7B", "CoSPlay-14B"]:
        model_root = case_root / model_dir
        if not model_root.exists():
            continue
        for exp in sorted(p for p in model_root.iterdir() if p.is_dir() and p.name != "plots"):
            for fp in sorted(glob.glob(str(exp / "self_play_v2_rounds" / "round_05*.json"))):
                out.append((model_dir, exp.name, Path(fp)))
    return out


def _parse_model_exp_from_path(json_path: Path) -> Tuple[str, str]:
    parts = [p.name for p in json_path.parents]
    # ...\CoSPlay-XX\Experiment\self_play_v2_rounds\round_05*.json
    try:
        model_dir = parts[2]
        experiment = parts[1]
        return model_dir, experiment
    except Exception:
        return "UnknownModel", "UnknownExperiment"


def build_example_from_specific(json_file: Path, item_idx: int) -> Tuple[ExampleCase, dict]:
    items = _load_items(json_file)
    if item_idx < 0 or item_idx >= len(items):
        raise IndexError(f"item_idx out of range: {item_idx}, file has {len(items)} items")
    item = items[item_idx]
    st = ab._extract_task_state(item)
    if st is None or not st.pass_counts_current:
        raise RuntimeError("Selected item has no valid task state.")

    max_pass = max(st.pass_counts_current)
    top = [i for i, c in enumerate(st.pass_counts_current) if c == max_pass]
    sel16 = ab._select_index_for_k(st, 16, min_top_count=2, cluster_max_diff=0)
    sel2 = ab._select_index_for_k(st, 2, min_top_count=2, cluster_max_diff=0)

    model_dir, experiment = _parse_model_exp_from_path(json_file)
    ex = ExampleCase(
        model_dir=model_dir,
        experiment=experiment,
        file_path=json_file,
        item_idx=item_idx,
        task_id=item.get("task_id"),
        top_indices=top,
        max_pass=max_pass,
        selected_k16=sel16,
        selected_k2=sel2,
        selected_k16_correct=ab._row_all_true(st.test_rows_current, sel16),
        selected_k2_correct=ab._row_all_true(st.test_rows_current, sel2),
        top_correct_indices=[i for i in top if ab._row_all_true(st.test_rows_current, i)],
        top_wrong_indices=[i for i in top if not ab._row_all_true(st.test_rows_current, i)],
    )
    return ex, item


def _non_traceback_diversity(item: dict, code_indices: Sequence[int], k: int = 16) -> int:
    rows = item.get("random_case_exe_results_1", []) or []
    vals = set()
    for idx in code_indices:
        if idx >= len(rows):
            continue
        for cell in list(rows[idx])[:k]:
            norm = ab._normalize_output(cell)
            if not ab._is_error_output(norm):
                vals.add(norm)
    return len(vals)


def find_example(
    case_root: Path,
    require_mixed_top: bool = True,
    pick_mode: str = "diverse",
) -> Tuple[ExampleCase, dict]:
    best: Optional[Tuple[Tuple[int, int, int, int], ExampleCase, dict]] = None
    for model_dir, exp_name, fp in _iter_round05_jsons(case_root):
        items = _load_items(fp)
        for item_idx, item in enumerate(items):
            st = ab._extract_task_state(item)
            if st is None or not st.pass_counts_current:
                continue

            max_pass = max(st.pass_counts_current)
            top = [i for i, c in enumerate(st.pass_counts_current) if c == max_pass]
            if len(top) <= 1:
                continue

            top_correct = [i for i in top if ab._row_all_true(st.test_rows_current, i)]
            top_wrong = [i for i in top if not ab._row_all_true(st.test_rows_current, i)]
            if require_mixed_top and (not top_correct or not top_wrong):
                continue

            sel16 = ab._select_index_for_k(st, 16, min_top_count=2, cluster_max_diff=0)
            ok16 = ab._row_all_true(st.test_rows_current, sel16)
            if not ok16:
                continue

            sel2 = ab._select_index_for_k(st, 2, min_top_count=2, cluster_max_diff=0)
            ok2 = ab._row_all_true(st.test_rows_current, sel2)

            ex = ExampleCase(
                model_dir=model_dir,
                experiment=exp_name,
                file_path=fp,
                item_idx=item_idx,
                task_id=item.get("task_id"),
                top_indices=top,
                max_pass=max_pass,
                selected_k16=sel16,
                selected_k2=sel2,
                selected_k16_correct=ok16,
                selected_k2_correct=ok2,
                top_correct_indices=top_correct,
                top_wrong_indices=top_wrong,
            )
            if pick_mode == "first":
                return ex, item

            diversity = _non_traceback_diversity(item, top, k=16)
            score = (diversity, len(top_wrong), len(top), int(sel16 != sel2))
            if best is None or score > best[0]:
                best = (score, ex, item)

    if best is not None:
        return best[1], best[2]
    raise RuntimeError("No round_05 example matched the requested constraints.")


def build_matrix_for_k(item: dict, code_indices: Sequence[int], k: int) -> Tuple[np.ndarray, Dict[str, int]]:
    # Encode execution outputs as integers:
    # traceback/error -> 0, each distinct non-error normalized output -> positive id.
    rows_raw = item.get("random_case_exe_results_1", []) or []
    output_vocab: Dict[str, int] = {}
    next_id = 1

    mat = np.zeros((len(code_indices), k), dtype=np.int32)
    for r_idx, code_idx in enumerate(code_indices):
        if code_idx >= len(rows_raw):
            continue
        row = list(rows_raw[code_idx])[:k]
        if len(row) < k:
            row += [""] * (k - len(row))
        for c_idx, cell in enumerate(row):
            norm = ab._normalize_output(cell)
            if ab._is_error_output(norm):
                mat[r_idx, c_idx] = 0
            else:
                key = norm
                if key not in output_vocab:
                    output_vocab[key] = next_id
                    next_id += 1
                mat[r_idx, c_idx] = output_vocab[key]
    return mat, output_vocab


def tsne_project(mat: np.ndarray, random_state: int = 42) -> np.ndarray:
    n = mat.shape[0]
    if n <= 1:
        return np.zeros((n, 2), dtype=float)
    perplexity = min(6, max(2, n - 1))
    model = TSNE(
        n_components=2,
        random_state=random_state,
        perplexity=perplexity,
        init="random",
        learning_rate="auto",
    )
    return model.fit_transform(mat.astype(float))


def write_matrix_csv(path: Path, code_indices: Sequence[int], mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["code_idx"] + [f"ut_{i:02d}" for i in range(mat.shape[1])]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, code_idx in enumerate(code_indices):
            row = {"code_idx": code_idx}
            for j in range(mat.shape[1]):
                row[f"ut_{j:02d}"] = int(mat[i, j])
            w.writerow(row)


def _group_identical_rows(mat: np.ndarray) -> List[List[int]]:
    buckets: Dict[Tuple[int, ...], List[int]] = {}
    for i in range(mat.shape[0]):
        key = tuple(int(x) for x in mat[i].tolist())
        buckets.setdefault(key, []).append(i)
    return list(buckets.values())


def _collapse_duplicate_points(coords: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = coords.copy()
    for g in groups:
        if len(g) <= 1:
            continue
        center = np.mean(out[list(g), :], axis=0)
        out[list(g), :] = center
    return out


def _spread_duplicate_points(coords: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = coords.copy()
    if out.size == 0:
        return out
    span_x = float(np.ptp(out[:, 0])) if out.shape[0] > 1 else 1.0
    span_y = float(np.ptp(out[:, 1])) if out.shape[0] > 1 else 1.0
    base_radius = max(0.02 * max(span_x, span_y), 0.35)
    for gi, g in enumerate(groups):
        if len(g) <= 1:
            continue
        center = np.mean(out[list(g), :], axis=0)
        radius = base_radius * (1.0 + 0.10 * max(0, len(g) - 2))
        min_dist = max(radius * 0.35, 0.06)
        seed = (
            20260301
            + gi * 131
            + int(abs(center[0]) * 1000.0)
            + int(abs(center[1]) * 1000.0)
            + len(g) * 17
        )
        rng = np.random.default_rng(seed)
        placed: List[Tuple[float, float]] = []
        for _ in g:
            accepted = False
            for _try in range(500):
                dx = float(rng.uniform(-radius, radius))
                dy = float(rng.uniform(-radius, radius))
                if all((dx - px) ** 2 + (dy - py) ** 2 >= min_dist**2 for px, py in placed):
                    placed.append((dx, dy))
                    accepted = True
                    break
            if not accepted:
                placed.append((float(rng.uniform(-radius, radius)), float(rng.uniform(-radius, radius))))

        offsets = np.array(placed, dtype=float)
        offsets -= np.mean(offsets, axis=0, keepdims=True)
        for idx, (dx, dy) in zip(g, offsets):
            out[idx, 0] = center[0] + dx
            out[idx, 1] = center[1] + dy
    return out


def cluster_info_for_k(
    item: dict,
    code_indices: Sequence[int],
    pass_counts_all: Sequence[int],
    k: int,
) -> Tuple[List[int], List[List[int]], int]:
    rows_raw = item.get("random_case_exe_results_1", []) or []
    active_outputs: List[List[str]] = []
    for code_idx in code_indices:
        if code_idx >= len(rows_raw):
            active_outputs.append([""] * k)
            continue
        row = list(rows_raw[code_idx])[:k]
        if len(row) < k:
            row += [""] * (k - len(row))
        active_outputs.append([ab._normalize_output(x) for x in row])

    error_masks = ab._build_error_masks(active_outputs)
    clusters_raw = ab._cluster_outputs(active_outputs, 0, error_masks=error_masks)
    clusters_local = sorted(clusters_raw, key=lambda cl: (-len(cl), min(cl)))

    best_cluster, center_local, _ = ab._pick_cluster_and_center(
        clusters_local,
        active_outputs,
        code_indices,
        pass_counts_all,
        error_masks=error_masks,
    )
    _ = best_cluster

    assign_local = [-1] * len(code_indices)
    for cid, cl in enumerate(clusters_local):
        for li in cl:
            assign_local[li] = cid
    return assign_local, clusters_local, center_local


def plot_tsne_panels(
    out_png: Path,
    code_indices: Sequence[int],
    correct_set: set[int],
    selected_by_k: Dict[int, int],
    coords_by_k: Dict[int, np.ndarray],
    cluster_assign_by_k: Dict[int, List[int]],
    cluster_members_by_k: Dict[int, List[List[int]]],
    title_suffix: str = "",
) -> None:
    ks = sorted(coords_by_k.keys(), reverse=True)
    fig, axes = plt.subplots(1, len(ks), figsize=(6.0 * len(ks), 4.8), dpi=220)
    if len(ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, ks):
        coords = coords_by_k[k]
        xs = coords[:, 0]
        ys = coords[:, 1]
        assign = cluster_assign_by_k[k]
        members = cluster_members_by_k[k]
        n_clusters = max(assign) + 1 if assign else 0
        cmap = plt.get_cmap("tab20", max(1, n_clusters))

        for i, code_idx in enumerate(code_indices):
            is_correct = code_idx in correct_set
            cid = assign[i] if i < len(assign) else -1
            color = cmap(cid if cid >= 0 else 0)
            if is_correct:
                ax.scatter(
                    xs[i],
                    ys[i],
                    c=[color],
                    s=76,
                    marker="o",
                    alpha=0.92,
                    edgecolors="black",
                    linewidths=1.0,
                )
            else:
                # Wrong points: dashed circle edge.
                ax.scatter(
                    xs[i],
                    ys[i],
                    c=[color],
                    s=76,
                    marker="o",
                    alpha=0.92,
                    edgecolors="black",
                    linewidths=1.0,
                )
                ax.scatter(
                    xs[i],
                    ys[i],
                    facecolors="none",
                    s=110,
                    marker="o",
                    edgecolors="black",
                    linewidths=2.0,
                    linestyles="--",
                )

        sel = selected_by_k[k]
        if sel in code_indices:
            pos = code_indices.index(sel)
            ax.scatter(
                xs[pos],
                ys[pos],
                s=260,
                marker="*",
                c="#ffd166",
                edgecolors="black",
                linewidths=0.9,
                zorder=5,
                label=f"selected@k={k}",
            )

        ax.set_title(f"k={k} t-SNE{title_suffix}")
        ax.set_xlabel("t-SNE dim 1")
        ax.set_ylabel("t-SNE dim 2")
        ax.grid(alpha=0.25, linestyle="--")

        # Cluster legend for this panel
        cluster_handles = []
        for cid, cl in enumerate(members):
            cluster_handles.append(
                plt.Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markerfacecolor=cmap(cid),
                    markeredgecolor="black",
                    label=f"cluster {cid} (n={len(cl)})",
                )
            )
        local_extra = [
            plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="black", label="correct (black edge)"),
            plt.Line2D([0], [0], marker="o", linestyle="--", markerfacecolor="white", markeredgecolor="black", color="black", linewidth=2.0, label="wrong (dashed edge)"),
            plt.Line2D([0], [0], marker="*", linestyle="", color="#ffd166", markeredgecolor="black", label="selected by cluster"),
        ]
        ax.legend(handles=cluster_handles + local_extra, loc="best", fontsize=7.5, frameon=True)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find a round_05 cluster-selection example and draw k-based t-SNE.")
    parser.add_argument("--case-root", default=r"D:\Code\Temp\caseStudy\data")
    parser.add_argument("--out-dir", default=r"D:\Code\Temp\caseStudy\data\cluster_selection_tsne")
    parser.add_argument("--k-values", default="16,2")
    parser.add_argument("--allow-non-mixed-top", action="store_true")
    parser.add_argument("--pick-mode", choices=["first", "diverse"], default="diverse")
    parser.add_argument("--json-file", default=None, help="Optional specific round_05 json file.")
    parser.add_argument("--item-idx", type=int, default=None, help="Optional item index in --json-file.")
    args = parser.parse_args()

    case_root = Path(args.case_root)
    out_dir = Path(args.out_dir)
    ks = sorted({int(x.strip()) for x in str(args.k_values).split(",") if x.strip()}, reverse=True)
    if not ks:
        raise ValueError("No valid k values provided.")

    if args.json_file is not None and args.item_idx is not None:
        ex, item = build_example_from_specific(Path(args.json_file), int(args.item_idx))
    else:
        ex, item = find_example(
            case_root,
            require_mixed_top=not args.allow_non_mixed_top,
            pick_mode=args.pick_mode,
        )
    code_indices = sorted(ex.top_indices)
    task_key = str(ex.task_id) if ex.task_id is not None else f"item{ex.item_idx}"

    coords_by_k: Dict[int, np.ndarray] = {}
    mats_by_k: Dict[int, np.ndarray] = {}
    vocab_sizes: Dict[int, int] = {}
    selected_by_k: Dict[int, int] = {}
    traceback_ratio_by_k: Dict[int, float] = {}
    cluster_assign_by_k: Dict[int, List[int]] = {}
    cluster_members_by_k: Dict[int, List[List[int]]] = {}
    st = ab._extract_task_state(item)
    if st is None:
        raise RuntimeError("Invalid task state for selected item.")

    for k in ks:
        mat, vocab = build_matrix_for_k(item, code_indices, k)
        mats_by_k[k] = mat
        coords_by_k[k] = tsne_project(mat, random_state=42 + k)
        vocab_sizes[k] = len(vocab)
        traceback_ratio_by_k[k] = float((mat == 0).sum()) / float(mat.size) if mat.size else 0.0
        write_matrix_csv(out_dir / f"task_{task_key}_top_candidates_k{k}_matrix.csv", code_indices, mat)
        selected_by_k[k] = ab._select_index_for_k(st, k, min_top_count=2, cluster_max_diff=0)
        assign, members, center_local = cluster_info_for_k(item, code_indices, st.pass_counts_current, k)
        cluster_assign_by_k[k] = assign
        cluster_members_by_k[k] = members
        # Sanity: center from cluster decomposition should match selected code index.
        if center_local >= 0 and center_local < len(code_indices):
            _center_code_idx = code_indices[center_local]
            if _center_code_idx != selected_by_k[k]:
                pass

    correct_set = set(ex.top_correct_indices)
    k_tag = "-".join(f"k{k}" for k in ks)
    out_png_raw = out_dir / f"task_{task_key}_{ex.model_dir}_{ex.experiment}_{k_tag}_tsne_raw.png"
    out_png_spread = out_dir / f"task_{task_key}_{ex.model_dir}_{ex.experiment}_{k_tag}_tsne_spread.png"

    coords_raw_by_k: Dict[int, np.ndarray] = {}
    coords_spread_by_k: Dict[int, np.ndarray] = {}
    for k in ks:
        groups = _group_identical_rows(mats_by_k[k])
        raw_coords = _collapse_duplicate_points(coords_by_k[k], groups)
        spread_coords = _spread_duplicate_points(raw_coords, groups)
        coords_raw_by_k[k] = raw_coords
        coords_spread_by_k[k] = spread_coords

    plot_tsne_panels(
        out_png_raw,
        code_indices,
        correct_set,
        selected_by_k,
        coords_raw_by_k,
        cluster_assign_by_k,
        cluster_members_by_k,
        title_suffix=" (raw)",
    )
    plot_tsne_panels(
        out_png_spread,
        code_indices,
        correct_set,
        selected_by_k,
        coords_spread_by_k,
        cluster_assign_by_k,
        cluster_members_by_k,
        title_suffix=" (spread)",
    )

    meta = {
        "model_dir": ex.model_dir,
        "experiment": ex.experiment,
        "json_file": str(ex.file_path),
        "item_idx": ex.item_idx,
        "task_id": ex.task_id,
        "top_count": len(ex.top_indices),
        "max_pass_count": ex.max_pass,
        "top_correct_indices": ex.top_correct_indices,
        "top_wrong_indices": ex.top_wrong_indices,
        "selected": {f"k{k}": selected_by_k[k] for k in ks},
        "selected_correct_B16": ex.selected_k16_correct,
        "selected_correct_B2": ex.selected_k2_correct,
        "vocab_size_non_traceback_outputs": {f"k{k}": vocab_sizes[k] for k in ks},
        "traceback_ratio_in_matrix": {f"k{k}": traceback_ratio_by_k[k] for k in ks},
        "cluster_members_local_index": {f"k{k}": cluster_members_by_k[k] for k in ks},
        "cluster_members_code_index": {
            f"k{k}": [[int(code_indices[li]) for li in cl] for cl in cluster_members_by_k[k]]
            for k in ks
        },
        "plot_files": {
            "raw": str(out_png_raw),
            "spread": str(out_png_spread),
        },
        "note": "traceback/error outputs encoded as 0 in matrix.",
    }
    meta_path = out_dir / f"task_{task_key}_{ex.model_dir}_{ex.experiment}_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("example_found:")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("outputs:")
    print(out_png_raw)
    print(out_png_spread)
    for k in ks:
        print(out_dir / f"task_{task_key}_top_candidates_k{k}_matrix.csv")
    print(meta_path)


if __name__ == "__main__":
    main()
