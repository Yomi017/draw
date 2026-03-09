#!/usr/bin/env python3
from __future__ import annotations

import copy
import csv
import json
import multiprocessing as mp
import os
import re
import tempfile
import time
import typing
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


SRC_JSON = Path(
    r"D:\Code\Temp\caseStudy\data\k=64\Qwen_mix_7b_k=64_lcb_1\outputs_results_eval_Qwen2.5-7B-Instruct_LB_LCB_CC_CF_200_chunk_1.json"
)
OUT_DIR = SRC_JSON.parent / "python_clean_reexec_chunk1"
BATCH_SIZE = 64  # concurrent processes per batch
SANDBOX_ROOT = Path(__file__).parent / "temp_exec"
SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)


@contextmanager
def sandbox_env(stdin_payload: str):
    prev_cwd = os.getcwd()
    payload = stdin_payload if isinstance(stdin_payload, str) else str(stdin_payload)
    with tempfile.TemporaryDirectory(prefix="eval_exec_", dir=str(SANDBOX_ROOT)) as tmp_dir:
        os.chdir(tmp_dir)
        for fname in ("input.txt", "stdin.txt"):
            with open(fname, "w", encoding="utf-8") as fh:
                fh.write(payload)
        try:
            yield tmp_dir
        finally:
            os.chdir(prev_cwd)


def worker(script, input_val, output_queue):
    stdin_payload = input_val if isinstance(input_val, str) else str(input_val)
    input_lines = iter(stdin_payload.splitlines())

    def fake_input(prompt=""):
        try:
            return next(input_lines)
        except StopIteration:
            raise EOFError("No more input")

    original_stdout_fd = os.dup(1)
    original_stderr_fd = os.dup(2)
    tfile = tempfile.TemporaryFile(mode="w+b")
    try:
        os.dup2(tfile.fileno(), 1)
        os.dup2(tfile.fileno(), 2)
        context = {
            "__name__": "__main__",
            "input": fake_input,
            "List": typing.List,
            "Tuple": typing.Tuple,
            "Optional": typing.Optional,
        }
        try:
            with sandbox_env(stdin_payload):
                exec(script, context)
        except SystemExit:
            pass
        except Exception:
            traceback.print_exc()
    finally:
        os.dup2(original_stdout_fd, 1)
        os.dup2(original_stderr_fd, 2)
        os.close(original_stdout_fd)
        os.close(original_stderr_fd)
        tfile.flush()
        tfile.seek(0)
        try:
            output_queue.put(tfile.read().decode("utf-8", errors="replace"))
        except Exception as e:
            output_queue.put(f"Error reading output: {e}")
        tfile.close()


def run_scripts_with_timeout(scripts, inputs, time_limits):
    results = [None] * len(scripts)
    processes = []
    queues = []
    deadlines = []
    for i in range(len(scripts)):
        q = mp.Queue()
        p = mp.Process(target=worker, args=(scripts[i], inputs[i], q))
        processes.append(p)
        queues.append(q)
        p.start()
        deadlines.append(time.time() + float(time_limits[i]))
    while any(p.is_alive() for p in processes):
        now = time.time()
        for i, p in enumerate(processes):
            if p.is_alive() and now >= deadlines[i]:
                p.terminate()
                results[i] = "Timeout Error"
        time.sleep(0.001)
    for i, p in enumerate(processes):
        if results[i] is None:
            try:
                results[i] = queues[i].get_nowait()
            except Exception as e:
                results[i] = f"Execution Error: {e}"
    return results


def _norm_ws(s: str) -> str:
    return " ".join(str(s).split())


def _eq(x: str, y: str) -> bool:
    return _norm_ws(x) == _norm_ws(y)


def _clean_python_tokens(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    t = text.replace("\r\n", "\n")
    t = re.sub(r"```(?:python|py|text|plaintext)?\s*", "", t, flags=re.IGNORECASE)
    t = t.replace("```", "")
    lines = t.split("\n")
    while lines and lines[0].strip().lower() in {"python", "py"}:
        lines.pop(0)
    while lines and lines[-1].strip() == "":
        lines.pop()
    return "\n".join(lines).strip()


def _clean_item(item: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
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


def _safe_case_exe_matrix(item: Dict[str, Any], n_code: int, n_case: int) -> List[List[str]]:
    src = item.get("case_exe_results", None)
    mat: List[List[str]] = [["" for _ in range(n_case)] for _ in range(n_code)]
    if isinstance(src, list):
        for i in range(min(n_code, len(src))):
            row = src[i]
            if isinstance(row, list):
                for j in range(min(n_case, len(row))):
                    mat[i][j] = row[j] if isinstance(row[j], str) else str(row[j])
    return mat


def _build_jobs(clean_data: List[Dict[str, Any]]) -> Tuple[List[str], List[str], List[float], List[Tuple[int, int, int]], int]:
    code_jobs: List[str] = []
    inp_jobs: List[str] = []
    tl_jobs: List[float] = []
    pos_jobs: List[Tuple[int, int, int]] = []
    changed_ut_total = 0

    for ti, it in enumerate(clean_data):
        codes = it.get("generated_code", []) or []
        c_in = it.get("case_input", []) or []
        c_in_orig = it.get("case_input_original", []) or []
        n_code = len(codes)
        n_case = len(c_in)
        if n_code == 0 or n_case == 0:
            continue

        changed_cols: List[int] = []
        for k in range(n_case):
            new_v = c_in[k]
            old_v = c_in_orig[k] if k < len(c_in_orig) else c_in[k]
            # if original field missing, fallback compare against current raw json field
            if old_v == c_in[k] and isinstance(it.get("_raw_case_input", []), list):
                raw_ci = it["_raw_case_input"]
                if k < len(raw_ci):
                    old_v = raw_ci[k]
            if new_v != old_v:
                changed_cols.append(k)

        if not changed_cols:
            continue
        changed_ut_total += len(changed_cols)
        tl = float(it.get("test_time_limit", 1) or 1)
        for k in changed_cols:
            inp = c_in[k] if isinstance(c_in[k], str) else str(c_in[k])
            for j in range(n_code):
                code = codes[j] if isinstance(codes[j], str) else str(codes[j])
                code_jobs.append(code)
                inp_jobs.append(inp)
                tl_jobs.append(tl)
                pos_jobs.append((ti, j, k))

    return code_jobs, inp_jobs, tl_jobs, pos_jobs, changed_ut_total


def _run_jobs_batched(code_jobs: List[str], inp_jobs: List[str], tl_jobs: List[float], batch_size: int) -> List[str]:
    assert len(code_jobs) == len(inp_jobs) == len(tl_jobs)
    total = len(code_jobs)
    out: List[str] = []
    if total == 0:
        return out
    t0 = time.time()
    for s in range(0, total, batch_size):
        e = min(total, s + batch_size)
        sub_code = code_jobs[s:e]
        sub_inp = inp_jobs[s:e]
        sub_tl = tl_jobs[s:e]
        sub_res = run_scripts_with_timeout(sub_code, sub_inp, sub_tl)
        out.extend(sub_res)
        if ((s // batch_size) + 1) % 20 == 0 or e == total:
            elapsed = time.time() - t0
            print(f"[reexec] {e}/{total} ({e/total:.1%}) elapsed={elapsed:.1f}s", flush=True)
    return out


def _rebuild_case_bool(item: Dict[str, Any]) -> List[List[bool]]:
    exe = item.get("case_exe_results", [])
    gold = item.get("case_output", [])
    if not isinstance(exe, list):
        return []
    n_row = len(exe)
    n_col = len(gold) if isinstance(gold, list) else 0
    bt: List[List[bool]] = [[False for _ in range(n_col)] for _ in range(n_row)]
    for i in range(n_row):
        row = exe[i] if i < len(exe) and isinstance(exe[i], list) else []
        for j in range(n_col):
            x = row[j] if j < len(row) and isinstance(row[j], str) else ""
            y = gold[j] if j < len(gold) and isinstance(gold[j], str) else ""
            bt[i][j] = _eq(x, y)
    return bt


def _bon_curve(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for k in range(1, 65):
        success = 0
        tasks = 0
        for it in data:
            case_bt = it.get("case_bool_table", None)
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
            pass_counts = case_arr[:n_code, :].sum(axis=1) if case_arr.shape[1] > 0 else np.zeros((n_code,), dtype=int)
            best_idx = int(pass_counts.argmax()) if pass_counts.size > 0 else 0
            ok = bool(np.all(test_arr[:n_code, :][best_idx, :])) if test_arr.shape[1] > 0 else False
            success += int(ok)
            tasks += 1
        acc = (success / tasks) if tasks > 0 else 0.0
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
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=220)
    ax.plot(k, y0, color="#6E6E6E", linewidth=2.0, marker="o", markersize=3.2, label="original")
    ax.plot(k, y1, color="#D62728", linewidth=2.1, marker="s", markersize=3.0, label="python-clean + reexec")
    ax.set_title("Chunk1 BoN(k=1..64): original vs python-clean(reexec)", fontsize=15)
    ax.set_xlabel("k", fontsize=13)
    ax.set_ylabel("BoN acc", fontsize=13)
    ax.set_xlim(1, 64)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ymin = max(0.0, min(min(y0), min(y1)) - 0.04)
    ymax = min(1.0, max(max(y0), max(y1)) + 0.04)
    if ymax - ymin < 0.12:
        ymax = min(1.0, ymin + 0.12)
    ax.set_ylim(ymin, ymax)
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, linestyle="-", alpha=0.65)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_data = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError("json is not list")

    # keep original curve
    orig_curve = _bon_curve(raw_data)

    # clean
    clean_data: List[Dict[str, Any]] = []
    sum_stat = {
        "case_input_modified": 0,
        "case_output_modified": 0,
        "case_text_modified": 0,
        "full_case_generation_modified": 0,
    }
    for it in raw_data:
        ci, st = _clean_item(it)
        ci["_raw_case_input"] = (it.get("case_input", []) or [])  # helper for change detect
        for k, v in st.items():
            sum_stat[k] += int(v)
        clean_data.append(ci)

    # initialize case_exe_results with original values and prepare jobs for changed inputs
    for it in clean_data:
        n_code = len(it.get("generated_code", []) or [])
        n_case = len(it.get("case_input", []) or [])
        it["case_exe_results"] = _safe_case_exe_matrix(it, n_code, n_case)

    code_jobs, inp_jobs, tl_jobs, pos_jobs, changed_ut_total = _build_jobs(clean_data)
    print(f"changed_ut_cols={changed_ut_total}, reexec_jobs={len(code_jobs)}, batch_size={BATCH_SIZE}", flush=True)

    # re-execute only changed-input jobs
    reexec_outputs = _run_jobs_batched(code_jobs, inp_jobs, tl_jobs, batch_size=BATCH_SIZE)
    if len(reexec_outputs) != len(pos_jobs):
        raise RuntimeError(f"reexec size mismatch: outputs={len(reexec_outputs)} jobs={len(pos_jobs)}")

    for out, (ti, j, k) in zip(reexec_outputs, pos_jobs):
        mat = clean_data[ti]["case_exe_results"]
        mat[j][k] = out if isinstance(out, str) else str(out)

    # rebuild bool table with cleaned outputs
    for it in clean_data:
        it["case_bool_table"] = _rebuild_case_bool(it)
        if "_raw_case_input" in it:
            del it["_raw_case_input"]

    clean_curve = _bon_curve(clean_data)

    # save cleaned+reexec json
    cleaned_json = OUT_DIR / f"{SRC_JSON.stem}_python_cleaned_reexec.json"
    cleaned_json.write_text(json.dumps(clean_data, ensure_ascii=False), encoding="utf-8")

    merged: List[Dict[str, Any]] = []
    for r0, r1 in zip(orig_curve, clean_curve):
        merged.append(
            {
                "k": int(r0["k"]),
                "bon_acc_original": float(r0["bon_acc"]),
                "bon_acc_python_clean_reexec": float(r1["bon_acc"]),
                "delta_clean_minus_original": float(r1["bon_acc"] - r0["bon_acc"]),
                "success_original": int(r0["success"]),
                "success_python_clean_reexec": int(r1["success"]),
                "tasks": int(r0["tasks"]),
            }
        )

    csv_compare = OUT_DIR / "bon_k1_64_python_clean_reexec_compare.csv"
    _write_csv(
        csv_compare,
        merged,
        [
            "k",
            "bon_acc_original",
            "bon_acc_python_clean_reexec",
            "delta_clean_minus_original",
            "success_original",
            "success_python_clean_reexec",
            "tasks",
        ],
    )
    csv_clean = OUT_DIR / "bon_k1_64_python_clean_reexec_only.csv"
    _write_csv(
        csv_clean,
        [
            {"k": int(r["k"]), "bon_acc": float(r["bon_acc"]), "success": int(r["success"]), "tasks": int(r["tasks"])}
            for r in clean_curve
        ],
        ["k", "bon_acc", "success", "tasks"],
    )
    png_compare = OUT_DIR / "bon_k1_64_python_clean_reexec_compare.png"
    _plot_compare(
        png_compare,
        [int(r["k"]) for r in merged],
        [float(r["bon_acc_original"]) for r in merged],
        [float(r["bon_acc_python_clean_reexec"]) for r in merged],
    )

    summary = OUT_DIR / "reexec_summary.txt"
    summary.write_text(
        "\n".join(
            [
                f"source_json={SRC_JSON}",
                f"cleaned_reexec_json={cleaned_json}",
                f"case_input_modified={sum_stat['case_input_modified']}",
                f"case_output_modified={sum_stat['case_output_modified']}",
                f"case_text_modified={sum_stat['case_text_modified']}",
                f"full_case_generation_modified={sum_stat['full_case_generation_modified']}",
                f"changed_ut_cols={changed_ut_total}",
                f"reexec_jobs={len(code_jobs)}",
                f"csv_compare={csv_compare}",
                f"csv_clean_only={csv_clean}",
                f"plot_compare={png_compare}",
            ]
        ),
        encoding="utf-8",
    )

    print(cleaned_json)
    print(csv_compare)
    print(csv_clean)
    print(png_compare)
    print(summary)


if __name__ == "__main__":
    main()
