#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Arc, Circle
import numpy as np
from sklearn.manifold import TSNE

import ablate_random_ut_cluster_count as ab


DATASETS = ["CodeContests", "CodeForces", "LiveBench", "LiveCodeBench"]
SELECTED_CLUSTER_BLUE = "#008cff"
CORRECT_COOL_PALETTE = [
    "#1f4e9e",  # deep cool blue
    "#2f6fb0",  # steel blue
    "#3f8fc2",  # cool blue
    "#54a8d8",  # sky blue
    "#6fc0e6",  # light cyan-blue
    "#4a9eaf",  # teal
    "#63b6be",  # light teal
    "#7fc9d1",  # pale teal
]
WRONG_TONE_PALETTE = [
    "#ff5a5f",  # vivid red
    "#ff7a59",  # warm red-orange
    "#ff9f43",  # orange
    "#ffd166",  # warm yellow
    "#ffe9a8",  # pale yellow
    "#fff6db",  # warm white
    "#f6c28b",  # peach
    "#f4a261",  # warm tan-orange
]


def _legend_circle(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    center = (xdescent + width / 2.0, ydescent + height / 2.0)
    radius = min(width, height) * 0.45
    p = Circle(center, radius)
    return p


class _LegendThreeArcCircle(Circle):
    pass


class _HandlerThreeArcCircle(HandlerPatch):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cx = xdescent + width / 2.0
        cy = ydescent + height / 2.0
        r = min(width, height) * 0.45
        color = orig_handle.get_edgecolor()
        lw = float(orig_handle.get_linewidth())
        # Exactly three arc segments.
        gap_deg = 28.0
        seg_deg = (360.0 - 3.0 * gap_deg) / 3.0
        out = []
        for i in range(3):
            t1 = i * (seg_deg + gap_deg)
            t2 = t1 + seg_deg
            a = Arc((cx, cy), width=2 * r, height=2 * r, angle=0.0, theta1=t1, theta2=t2, color=color, linewidth=lw)
            a.set_transform(trans)
            out.append(a)
        return out


@dataclass
class Candidate:
    dataset: str
    model_dir: str
    experiment: str
    file_path: Path
    item_idx: int
    task_id: object
    code_indices: List[int]
    top_candidate_indices: List[int]
    max_pass: int
    selected_k16: int
    selected_correct: bool
    cluster_assign_local: List[int]
    cluster_members_local: List[List[int]]
    matrix_k16: np.ndarray
    coords_raw: np.ndarray
    coords_spread: np.ndarray
    code_correct_indices: List[int]
    code_wrong_indices: List[int]
    score: Tuple[int, float, float, int, int, int]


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


def _infer_dataset(item: dict, exp_name: str) -> str:
    ds = str(item.get("dataset", "")).strip()
    low_ds = ds.lower()
    if "codecontests" in low_ds:
        return "CodeContests"
    if "codeforces" in low_ds:
        return "CodeForces"
    if "livecodebench" in low_ds:
        return "LiveCodeBench"
    if "livebench" in low_ds:
        return "LiveBench"

    low = exp_name.lower()
    if "codecontests" in low:
        return "CodeContests"
    if "codeforces" in low:
        return "CodeForces"
    if "livecodebench" in low:
        return "LiveCodeBench"
    if "livebench" in low:
        return "LiveBench"
    return "Unknown"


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


def _spread_duplicate_points_mild(coords: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = coords.copy()
    if out.size == 0:
        return out
    span_x = float(np.ptp(out[:, 0])) if out.shape[0] > 1 else 1.0
    span_y = float(np.ptp(out[:, 1])) if out.shape[0] > 1 else 1.0
    # Random-uniform spread with minimum-distance constraint (non-circular layout).
    # Slightly stronger spread so points in the same cluster are less dense.
    base_radius = max(0.028 * max(span_x, span_y), 0.38)
    for gi, g in enumerate(groups):
        if len(g) <= 1:
            continue
        center = np.mean(out[list(g), :], axis=0)
        radius = base_radius * (1.0 + 0.12 * max(0, len(g) - 2))
        min_dist = max(radius * 0.52, 0.07)
        # Deterministic RNG to keep plots reproducible.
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
            for _try in range(400):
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


def _build_matrix_for_k16(item: dict, code_indices: Sequence[int]) -> np.ndarray:
    rows_raw = item.get("random_case_exe_results_1", []) or []
    k = 16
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
                if norm not in output_vocab:
                    output_vocab[norm] = next_id
                    next_id += 1
                mat[r_idx, c_idx] = output_vocab[norm]
    return mat


def _cluster_info_for_k16(item: dict, code_indices: Sequence[int], pass_counts_all: Sequence[int]) -> Tuple[List[int], List[List[int]], int]:
    rows_raw = item.get("random_case_exe_results_1", []) or []
    active_outputs: List[List[str]] = []
    for code_idx in code_indices:
        if code_idx >= len(rows_raw):
            active_outputs.append([""] * 16)
            continue
        row = list(rows_raw[code_idx])[:16]
        if len(row) < 16:
            row += [""] * (16 - len(row))
        active_outputs.append([ab._normalize_output(x) for x in row])

    error_masks = ab._build_error_masks(active_outputs)
    clusters_raw = ab._cluster_outputs(active_outputs, 0, error_masks=error_masks)
    clusters_local = sorted(clusters_raw, key=lambda cl: (-len(cl), min(cl)))
    _, center_local, _ = ab._pick_cluster_and_center(
        clusters_local,
        active_outputs,
        code_indices,
        pass_counts_all,
        error_masks=error_masks,
    )
    assign_local = [-1] * len(code_indices)
    for cid, cl in enumerate(clusters_local):
        for li in cl:
            assign_local[li] = cid
    return assign_local, clusters_local, center_local


def _tsne_project(mat: np.ndarray, random_state: int = 58) -> np.ndarray:
    n = mat.shape[0]
    if n <= 1:
        return np.zeros((n, 2), dtype=float)
    perplexity = min(6.0, max(1.0, float(n) - 1.0))
    if perplexity >= float(n):
        perplexity = max(1.0, float(n) - 1.0 - 1e-3)
    model = TSNE(
        n_components=2,
        random_state=random_state,
        perplexity=perplexity,
        init="random",
        learning_rate="auto",
    )
    return model.fit_transform(mat.astype(float))


def _spread_score(coords_raw: np.ndarray, members: Sequence[Sequence[int]]) -> Tuple[float, float]:
    if not members:
        return (0.0, 0.0)
    centroids = []
    for cl in members:
        pts = coords_raw[list(cl), :]
        centroids.append(np.mean(pts, axis=0))
    if len(centroids) <= 1:
        return (0.0, 0.0)
    dists = []
    min_dist = 1e18
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            d = float(np.linalg.norm(centroids[i] - centroids[j]))
            dists.append(d)
            if d < min_dist:
                min_dist = d
    return (float(np.mean(dists)) if dists else 0.0, float(min_dist if min_dist < 1e17 else 0.0))


def _candidate_from_item(model_dir: str, exp_name: str, fp: Path, item_idx: int, item: dict) -> Optional[Candidate]:
    st = ab._extract_task_state(item)
    if st is None or not st.pass_counts_current:
        return None
    max_pass = max(st.pass_counts_current)
    top = [i for i, c in enumerate(st.pass_counts_current) if c == max_pass]
    if len(top) <= 1:
        return None

    selected = ab._select_index_for_k(st, 16, min_top_count=2, cluster_max_diff=0)
    selected_ok = ab._row_all_true(st.test_rows_current, selected)
    if not selected_ok:
        return None

    # Plot all 16 current codes.
    if len(st.pass_counts_current) < 16:
        return None
    code_indices = list(range(16))
    code_correct = [i for i in code_indices if ab._row_all_true(st.test_rows_current, i)]
    code_wrong = [i for i in code_indices if not ab._row_all_true(st.test_rows_current, i)]

    mat = _build_matrix_for_k16(item, code_indices)
    assign, members, _ = _cluster_info_for_k16(item, code_indices, st.pass_counts_current)
    if len(members) < 2:
        return None

    coords = _tsne_project(mat, random_state=100 + (item_idx % 31))
    groups = _group_identical_rows(mat)
    coords_raw = _collapse_duplicate_points(coords, groups)
    coords_spread = _spread_duplicate_points_mild(coords_raw, groups)

    mean_sep, min_sep = _spread_score(coords_raw, members)
    diversity = int(len(set(int(x) for x in mat.flatten().tolist() if int(x) != 0)))
    # Better examples: prioritize larger top-pass tie, then clearer separation.
    score = (len(top), min_sep, mean_sep, len(members), diversity, len(code_wrong))

    return Candidate(
        dataset=_infer_dataset(item, exp_name),
        model_dir=model_dir,
        experiment=exp_name,
        file_path=fp,
        item_idx=item_idx,
        task_id=item.get("task_id"),
        code_indices=code_indices,
        top_candidate_indices=top,
        max_pass=max_pass,
        selected_k16=selected,
        selected_correct=selected_ok,
        cluster_assign_local=assign,
        cluster_members_local=members,
        matrix_k16=mat,
        coords_raw=coords_raw,
        coords_spread=coords_spread,
        code_correct_indices=code_correct,
        code_wrong_indices=code_wrong,
        score=score,
    )


def _write_matrix_csv(path: Path, code_indices: Sequence[int], mat: np.ndarray) -> None:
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


def _plot_candidate(c: Candidate, out_png: Path, coords: np.ndarray, mode_label: str) -> None:
    code_indices = c.code_indices
    assign = c.cluster_assign_local
    correct_set = set(c.code_correct_indices)
    selected_cluster_id: Optional[int] = None
    if c.selected_k16 in code_indices:
        sel_pos = code_indices.index(c.selected_k16)
        if sel_pos < len(assign):
            selected_cluster_id = assign[sel_pos]

    fig, ax = plt.subplots(figsize=(9.3, 6.0), dpi=220)
    xs = coords[:, 0]
    ys = coords[:, 1]

    for i, code_idx in enumerate(code_indices):
        cid = assign[i] if i < len(assign) else 0
        is_correct = code_idx in correct_set
        if selected_cluster_id is not None and cid == selected_cluster_id:
            # Keep the selected cluster in a vivid blue for visual consistency.
            color = SELECTED_CLUSTER_BLUE
        elif is_correct:
            color = CORRECT_COOL_PALETTE[cid % len(CORRECT_COOL_PALETTE)]
        else:
            color = WRONG_TONE_PALETTE[cid % len(WRONG_TONE_PALETTE)]

        base_edge = "black" if is_correct else "none"
        base_lw = 1.0 if is_correct else 0.0
        ax.scatter(
            xs[i],
            ys[i],
            c=[color],
            s=76,
            marker="o",
            alpha=0.93,
            edgecolors=base_edge,
            linewidths=base_lw,
        )
        if is_correct:
            ax.scatter(
                xs[i],
                ys[i],
                facecolors="none",
                s=110,
                marker="o",
                edgecolors="black",
                linewidths=2.0,
            )
        if not is_correct:
            ax.scatter(
                xs[i],
                ys[i],
                facecolors="none",
                s=110,
                marker="o",
                edgecolors="#d62728",
                linewidths=2.0,
                linestyles="--",
            )

    if c.selected_k16 in code_indices:
        pos = code_indices.index(c.selected_k16)
        ax.scatter(
            xs[pos],
            ys[pos],
            s=260,
            marker="*",
            c="#ffd166",
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
            label="selected by cluster",
        )

    # Tighten axis whitespace, but reserve more right-side room for legend.
    x_min = float(np.min(xs)) if len(xs) else -1.0
    x_max = float(np.max(xs)) if len(xs) else 1.0
    y_min = float(np.min(ys)) if len(ys) else -1.0
    y_max = float(np.max(ys)) if len(ys) else 1.0
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)

    ax.set_xlim(x_min - 0.03 * x_span, x_max + 0.26 * x_span)
    ax.set_ylim(y_min - 0.05 * y_span, y_max + 0.05 * y_span)

    ax.set_title(f"{c.dataset} | k=16 cluster t-SNE ({mode_label})", fontsize=17)
    ax.set_xlabel("t-SNE dim 1", fontsize=14)
    ax.set_ylabel("t-SNE dim 2", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(alpha=0.25, linestyle="--")

    extra = [
        Circle((0, 0), radius=0.16, fill=False, edgecolor="black", linewidth=1.8, linestyle="-", label="correct code"),
        _LegendThreeArcCircle(
            (0, 0),
            radius=0.16,
            fill=False,
            edgecolor="#d62728",
            linewidth=1.8,
            label="wrong code",
        ),
        plt.Line2D([0], [0], color="#1f77b4", linestyle="--", linewidth=1.8, label="correct cluster (✓)"),
        plt.Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.8, label="wrong cluster (✗)"),
        plt.Line2D([0], [0], marker="*", linestyle="", color="#ffd166", markeredgecolor="black", label="selected by cluster"),
    ]
    ax.legend(
        handles=extra,
        loc="upper right",
        fontsize=10,
        frameon=True,
        handler_map={
            Circle: HandlerPatch(patch_func=_legend_circle),
            _LegendThreeArcCircle: _HandlerThreeArcCircle(),
        },
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _write_candidate_outputs(
    cand: Candidate,
    ds_dir: Path,
    prefix: str,
    rank_label: object,
    summary_rows: List[dict],
    tag: Optional[str] = None,
) -> None:
    png_raw = ds_dir / f"{prefix}_k16_tsne_raw.png"
    png_spread = ds_dir / f"{prefix}_k16_tsne_spread.png"
    matrix_csv = ds_dir / f"{prefix}_k16_matrix.csv"
    meta_json = ds_dir / f"{prefix}_k16_metadata.json"

    _plot_candidate(cand, png_raw, cand.coords_raw, mode_label="raw")
    _plot_candidate(cand, png_spread, cand.coords_spread, mode_label="spread")
    _write_matrix_csv(matrix_csv, cand.code_indices, cand.matrix_k16)
    meta = {
        "dataset": cand.dataset,
        "rank": rank_label,
        "tag": tag,
        "model_dir": cand.model_dir,
        "experiment": cand.experiment,
        "json_file": str(cand.file_path),
        "item_idx": cand.item_idx,
        "task_id": cand.task_id,
        "num_codes_plotted": len(cand.code_indices),
        "top_candidate_count": len(cand.top_candidate_indices),
        "top_candidate_indices": cand.top_candidate_indices,
        "max_pass_count": cand.max_pass,
        "selected_k16": cand.selected_k16,
        "selected_correct": cand.selected_correct,
        "code_correct_indices": cand.code_correct_indices,
        "code_wrong_indices": cand.code_wrong_indices,
        "cluster_members_local_index": cand.cluster_members_local,
        "cluster_members_code_index": [[int(cand.code_indices[li]) for li in cl] for cl in cand.cluster_members_local],
        "plot_files": {"raw": str(png_raw), "spread": str(png_spread)},
        "score": {
            "top_candidate_count": cand.score[0],
            "min_centroid_sep": cand.score[1],
            "mean_centroid_sep": cand.score[2],
            "num_clusters": cand.score[3],
            "diversity_nontraceback": cand.score[4],
            "wrong_count_all16": cand.score[5],
        },
    }
    with meta_json.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    summary_rows.append(
        {
            "dataset": cand.dataset,
            "rank": rank_label,
            "tag": tag or "",
            "model_dir": cand.model_dir,
            "experiment": cand.experiment,
            "item_idx": cand.item_idx,
            "task_id": cand.task_id,
            "selected_k16": cand.selected_k16,
            "num_codes_plotted": len(cand.code_indices),
            "top_candidate_count": len(cand.top_candidate_indices),
            "max_pass_count": cand.max_pass,
            "num_clusters": len(cand.cluster_members_local),
            "wrong_count_all16": len(cand.code_wrong_indices),
            "png_raw": str(png_raw),
            "png_spread": str(png_spread),
            "matrix_csv": str(matrix_csv),
            "meta_json": str(meta_json),
        }
    )

    print(png_raw)
    print(png_spread)
    print(matrix_csv)
    print(meta_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick one round_05 cluster example per dataset and plot k=16 t-SNE.")
    parser.add_argument("--case-root", default=r"D:\Code\Temp\caseStudy\data")
    parser.add_argument("--out-dir", default=r"D:\Code\Temp\caseStudy\data\cluster_selection_tsne_by_dataset")
    parser.add_argument("--num-examples", type=int, default=2, help="How many examples to keep per dataset.")
    parser.add_argument(
        "--model-filter",
        default="",
        help="Optional comma-separated model dirs (e.g., CoSPlay-7B or CoSPlay-14B).",
    )
    parser.add_argument(
        "--extra-livecodebench-item-idx",
        type=int,
        default=None,
        help="Optional extra item_idx from LiveCodeBench to render (e.g., 25).",
    )
    args = parser.parse_args()

    case_root = Path(args.case_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_filter = {x.strip() for x in str(args.model_filter).split(",") if x.strip()}

    candidates_by_ds: Dict[str, List[Candidate]] = {ds: [] for ds in DATASETS}
    lcb_extra_candidates: List[Candidate] = []
    for model_dir, exp_name, fp in _iter_round05_jsons(case_root):
        if model_filter and model_dir not in model_filter:
            continue
        items = _load_items(fp)
        for item_idx, item in enumerate(items):
            cand = _candidate_from_item(model_dir, exp_name, fp, item_idx, item)
            if cand is None:
                continue
            if cand.dataset not in DATASETS:
                continue
            candidates_by_ds[cand.dataset].append(cand)
            if (
                args.extra_livecodebench_item_idx is not None
                and cand.dataset == "LiveCodeBench"
                and int(cand.item_idx) == int(args.extra_livecodebench_item_idx)
            ):
                lcb_extra_candidates.append(cand)

    summary_rows = []
    for ds in DATASETS:
        ds_candidates = candidates_by_ds.get(ds, [])
        if ds == "LiveBench":
            wrong_only = [c for c in ds_candidates if len(c.code_wrong_indices) > 0]
            if wrong_only:
                ds_candidates = wrong_only
            ds_candidates = sorted(
                ds_candidates,
                key=lambda c: (len(c.code_wrong_indices), c.score),
                reverse=True,
            )
        else:
            ds_candidates = sorted(ds_candidates, key=lambda x: x.score, reverse=True)
        if not ds_candidates:
            continue
        keep_n = max(1, int(args.num_examples))
        ds_dir = out_dir / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        for rank, cand in enumerate(ds_candidates[:keep_n], start=1):
            prefix = f"example_{rank:02d}"
            _write_candidate_outputs(cand, ds_dir, prefix, rank, summary_rows)

    if args.extra_livecodebench_item_idx is not None:
        ds_dir = out_dir / "LiveCodeBench"
        ds_dir.mkdir(parents=True, exist_ok=True)
        chosen: Optional[Candidate] = None
        if lcb_extra_candidates:
            chosen = sorted(
                lcb_extra_candidates,
                key=lambda c: (len(c.code_wrong_indices), c.score),
                reverse=True,
            )[0]
        if chosen is not None:
            extra_idx = int(args.extra_livecodebench_item_idx)
            prefix = f"id{extra_idx:02d}"
            _write_candidate_outputs(
                chosen,
                ds_dir,
                prefix,
                rank_label=f"id{extra_idx}",
                summary_rows=summary_rows,
                tag=f"extra_item_idx_{extra_idx}",
            )
        else:
            print(f"[WARN] no LiveCodeBench candidate found for item_idx={args.extra_livecodebench_item_idx}")

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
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
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)
    print(summary_csv)


if __name__ == "__main__":
    main()
