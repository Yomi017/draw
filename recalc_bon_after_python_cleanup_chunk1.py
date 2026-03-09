#!/usr/bin/env python3
from __future__ import annotations

import copy
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


SRC_JSON = Path(
    r"D:\Code\Temp\caseStudy\data\k=64\Qwen_mix_7b_k=64_lcb_1\outputs_results_eval_Qwen2.5-7B-Instruct_LB_LCB_CC_CF_200_chunk_1.json"
)
OUT_DIR = SRC_JSON.parent / "python_clean_reeval_chunk1"


def _norm_ws(s: str) -> str:
    return " ".join(str(s).split())


def _eq(x: str, y: str) -> bool:
    return _norm_ws(x) == _norm_ws(y)


def _clean_python_tokens(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    t = text.replace("\r\n", "\n")
    # remove fenced code markers
    t = re.sub(r"```(?:python|py|text|plaintext)?\s*", "", t, flags=re.IGNORECASE)
    t = t.replace("```", "")

    lines = t.split("\n")
    # drop leading language-tag lines
    while lines and lines[0].strip().lower() in {"python", "py"}:
        lines.pop(0)
    # drop trailing empty lines
    while lines and lines[-1].strip() == "":
        lines.pop()
    t = "\n".join(lines).strip()
    return t


def _clean_item_fields(item: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    out = copy.deepcopy(item)
    stat = {
        "case_input_modified": 0,
        "case_output_modified": 0,
        "case_text_modified": 0,
        "full_case_generation_modified": 0,
    }

    for field, key in [
        ("case_input", "case_input_modified"),
        ("case_output", "case_output_modified"),
        ("case_text", "case_text_modified"),
        ("full_case_generation", "full_case_generation_modified"),
    ]:
        vals = out.get(field, [])
        if not isinstance(vals, list):
            continue
        cleaned = []
        for v in vals:
            vv = _clean_python_tokens(v)
            if vv != v:
                stat[key] += 1
            cleaned.append(vv)
        out[field] = cleaned

    return out, stat


def _rebuild_case_bool_table(item: Dict[str, Any]) -> List[List[bool]]:
    exe = item.get("case_exe_results", [])
    gold = item.get("case_output", [])
    if not isinstance(exe, list) or not exe:
        return []
    n_row = len(exe)
    n_col = len(gold) if isinstance(gold, list) else 0
    bool_table: List[List[bool]] = [[False for _ in range(n_col)] for _ in range(n_row)]
    for i in range(n_row):
        row = exe[i] if i < len(exe) and isinstance(exe[i], list) else []
        for j in range(n_col):
            x = row[j] if j < len(row) and isinstance(row[j], str) else ""
            y = gold[j] if j < len(gold) and isinstance(gold[j], str) else ""
            bool_table[i][j] = _eq(x, y)
    return bool_table


def _bon_k_curve(data: List[Dict[str, Any]], use_clean_case: bool) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for k in range(1, 65):
        success = 0
        tasks = 0
        for it in data:
            case_bt = it.get("case_bool_table_clean" if use_clean_case else "case_bool_table", None)
            test_bt = it.get("test_bool_table", None)
            if case_bt is None or test_bt is None:
                continue

            case_arr = np.array(case_bt, dtype=bool)
            test_arr = np.array(test_bt, dtype=bool)
            if case_arr.ndim != 2 or test_arr.ndim != 2:
                continue
            if case_arr.shape[0] == 0 or test_arr.shape[0] == 0:
                continue
            n_code = min(k, case_arr.shape[0], test_arr.shape[0])
            if n_code <= 0:
                continue
            case_slice = case_arr[:n_code, :]
            pass_counts = case_slice.sum(axis=1) if case_slice.shape[1] > 0 else np.zeros((n_code,), dtype=int)
            best_idx = int(pass_counts.argmax()) if pass_counts.size > 0 else 0
            test_row = test_arr[:n_code, :][best_idx, :]
            ok = bool(np.all(test_row)) if test_row.size > 0 else False
            success += int(ok)
            tasks += 1

        acc = float(success / tasks) if tasks > 0 else 0.0
        rows.append({"k": k, "bon_acc": acc, "success": success, "tasks": tasks})
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _plot_compare(path: Path, k: List[int], y0: List[float], y1: List[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=220)
    ax.plot(k, y0, color="#7F7F7F", linewidth=2.0, marker="o", markersize=3.2, label="original")
    ax.plot(k, y1, color="#D62728", linewidth=2.1, marker="s", markersize=3.0, label="python-clean")
    ax.set_title("Chunk1 BoN(k=1..64): original vs python-clean", fontsize=15)
    ax.set_xlabel("k", fontsize=13)
    ax.set_ylabel("BoN acc", fontsize=13)
    ax.set_xlim(1, 64)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ymin = max(0.0, min(min(y0), min(y1)) - 0.04)
    ymax = min(1.0, max(max(y0), max(y1)) + 0.04)
    if ymax - ymin < 0.12:
        ymax = min(1.0, ymin + 0.12)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, linestyle="-", alpha=0.6)
    ax.legend(loc="best", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("source json is not a list")

    clean_data: List[Dict[str, Any]] = []
    sum_stat = {
        "case_input_modified": 0,
        "case_output_modified": 0,
        "case_text_modified": 0,
        "full_case_generation_modified": 0,
    }

    for it in data:
        c, st = _clean_item_fields(it)
        for k, v in st.items():
            sum_stat[k] += int(v)
        # rebuild bool table against cleaned case_output
        c["case_bool_table_clean"] = _rebuild_case_bool_table(c)
        clean_data.append(c)

    # save cleaned json (with clean bool table for audit)
    cleaned_json = OUT_DIR / f"{SRC_JSON.stem}_python_cleaned.json"
    cleaned_json.write_text(json.dumps(clean_data, ensure_ascii=False), encoding="utf-8")

    # compute BoN curves
    orig_rows = _bon_k_curve(clean_data, use_clean_case=False)
    clean_rows = _bon_k_curve(clean_data, use_clean_case=True)

    merged: List[Dict[str, Any]] = []
    for r0, r1 in zip(orig_rows, clean_rows):
        merged.append(
            {
                "k": int(r0["k"]),
                "bon_acc_original": float(r0["bon_acc"]),
                "bon_acc_python_clean": float(r1["bon_acc"]),
                "delta_clean_minus_original": float(r1["bon_acc"] - r0["bon_acc"]),
                "success_original": int(r0["success"]),
                "success_python_clean": int(r1["success"]),
                "tasks": int(r0["tasks"]),
            }
        )

    csv_path = OUT_DIR / "bon_k1_64_python_clean_compare.csv"
    _write_csv(
        csv_path,
        merged,
        [
            "k",
            "bon_acc_original",
            "bon_acc_python_clean",
            "delta_clean_minus_original",
            "success_original",
            "success_python_clean",
            "tasks",
        ],
    )

    # clean-only csv (requested: each k bon accuracy)
    clean_only_csv = OUT_DIR / "bon_k1_64_python_clean_only.csv"
    _write_csv(
        clean_only_csv,
        [
            {"k": int(r["k"]), "bon_acc": float(r["bon_acc"]), "success": int(r["success"]), "tasks": int(r["tasks"])}
            for r in clean_rows
        ],
        ["k", "bon_acc", "success", "tasks"],
    )

    png_path = OUT_DIR / "bon_k1_64_python_clean_compare.png"
    _plot_compare(
        png_path,
        [int(r["k"]) for r in merged],
        [float(r["bon_acc_original"]) for r in merged],
        [float(r["bon_acc_python_clean"]) for r in merged],
    )

    # write summary
    summary_txt = OUT_DIR / "cleanup_summary.txt"
    summary_txt.write_text(
        "\n".join(
            [
                f"source_json={SRC_JSON}",
                f"cleaned_json={cleaned_json}",
                f"case_input_modified={sum_stat['case_input_modified']}",
                f"case_output_modified={sum_stat['case_output_modified']}",
                f"case_text_modified={sum_stat['case_text_modified']}",
                f"full_case_generation_modified={sum_stat['full_case_generation_modified']}",
                f"compare_csv={csv_path}",
                f"clean_only_csv={clean_only_csv}",
                f"plot={png_path}",
            ]
        ),
        encoding="utf-8",
    )

    print(cleaned_json)
    print(csv_path)
    print(clean_only_csv)
    print(png_path)
    print(summary_txt)


if __name__ == "__main__":
    main()

