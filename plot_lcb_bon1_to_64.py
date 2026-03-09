#!/usr/bin/env python3
"""
绘制 LCB 三次 BoN@1-64 数据图
每次 run 画一张，三次平均再画一张
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ─── 路径配置 ───────────────────────────────────────────────
DATA_ROOT = Path(r"D:\Code\Temp\caseStudy\data\lcb")
OUT_DIR = DATA_ROOT  # 图片输出到同目录

RUN_DIRS = [
    DATA_ROOT / "Qwen_mix_7b_k=64_lcb_0",
    DATA_ROOT / "Qwen_mix_7b_k=64_lcb_1",
    DATA_ROOT / "Qwen_mix_7b_k=64_lcb_2",
]
RUN_LABELS = ["Run 0", "Run 1", "Run 2"]

TXT_NAME = "results_eval_Qwen2.5-7B-Instruct_LB_LCB_CC_CF_200_chunk_1_final_eval.txt"

# ─── 颜色 / 样式 ────────────────────────────────────────────
COLORS = {
    "pass@k": "#2196F3",   # 蓝
    "BoN":    "#F44336",   # 红
}
LINESTYLES = {
    "pass@k": "-",
    "BoN":    "--",
}
MARKERS = {
    "pass@k": "o",
    "BoN":    "s",
}


# ─── 解析函数 ────────────────────────────────────────────────
def parse_txt(path: Path) -> Dict[str, Dict[int, float]]:
    """
    返回 {
        'pass_k':  {k: acc, ...},
        'bon':     {k: acc, ...},
        'bon_all': {k: acc, ...},
        'new_bon': {k: acc, ...},
    }
    """
    text = path.read_text(encoding="utf-8", errors="replace")

    data: Dict[str, Dict[int, float]] = {
        "pass_k": {},
        "bon":    {},
    }

    # pass@k
    for m in re.finditer(r"pass@(\d+):\s*([0-9.]+)", text):
        k, v = int(m.group(1)), float(m.group(2))
        data["pass_k"][k] = v

    # BoN / BoN_all / New_BoN — 每段形如:
    #   BoN setting (N, N):
    #   acc: X.XX, ...
    pattern = re.compile(
        r"(BoN|BoN_all|New_BoN) setting \((\d+), (\d+)\):\s*\n"
        r"acc:\s*([0-9.]+)",
        re.MULTILINE,
    )
    for m in pattern.finditer(text):
        kind = m.group(1)           # BoN / BoN_all / New_BoN
        n1, n2 = int(m.group(2)), int(m.group(3))
        acc = float(m.group(4))
        k = n1  # 取第一个数作为 x 轴（两者相等）

        if kind == "BoN":
            data["bon"][k] = acc

    return data


def sorted_xy(d: Dict[int, float]) -> Tuple[List[int], List[float]]:
    pairs = sorted(d.items())
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    return xs, ys


# ─── 画图函数 ────────────────────────────────────────────────
def draw_single(
    data: Dict[str, Dict[int, float]],
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # pass@k
    xs, ys = sorted_xy(data["pass_k"])
    ax.plot(xs, ys, color=COLORS["pass@k"], ls=LINESTYLES["pass@k"],
            marker=MARKERS["pass@k"], ms=5, lw=1.8, label="pass@k")

    # BoN
    xs, ys = sorted_xy(data["bon"])
    ax.plot(xs, ys, color=COLORS["BoN"], ls=LINESTYLES["BoN"],
            marker=MARKERS["BoN"], ms=5, lw=1.8, label="BoN")

    ax.set_xlabel("k", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(0, 66)
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xticks([1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.35, ls="--")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {save_path}")


def draw_average(
    all_data: List[Dict[str, Dict[int, float]]],
    save_path: Path,
) -> None:
    """对三次 run 取均值后画图"""

    def avg_series(key: str) -> Dict[int, float]:
        # 收集所有 k 值
        all_ks: set[int] = set()
        for d in all_data:
            all_ks.update(d[key].keys())
        result: Dict[int, float] = {}
        for k in sorted(all_ks):
            vals = [d[key][k] for d in all_data if k in d[key]]
            if vals:
                result[k] = float(np.mean(vals))
        return result

    avg: Dict[str, Dict[int, float]] = {
        "pass_k": avg_series("pass_k"),
        "bon":    avg_series("bon"),
    }
    draw_single(avg, "LCB 7B k=64 — Average of 3 Runs", save_path)


# ─── 主流程 ─────────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_data: List[Dict[str, Dict[int, float]]] = []

    print("=== 解析 + 绘制各 Run ===")
    for idx, (run_dir, label) in enumerate(zip(RUN_DIRS, RUN_LABELS)):
        txt_path = run_dir / TXT_NAME
        if not txt_path.exists():
            raise FileNotFoundError(f"找不到文件: {txt_path}")
        data = parse_txt(txt_path)
        all_data.append(data)

        save_path = OUT_DIR / f"bon1_64_lcb_run{idx}.png"
        draw_single(
            data,
            title=f"LCB 7B k=64 — {label}  (BoN@1–64)",
            save_path=save_path,
        )

    print("\n=== 绘制三次平均 ===")
    draw_average(all_data, OUT_DIR / "bon1_64_lcb_avg.png")

    print("\n全部完成。")


if __name__ == "__main__":
    main()
