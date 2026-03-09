#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt


ROOT = Path(r"D:\Code\Temp\caseStudy\FinalResult\Finish\Cosplay_main")
ROUND_MIN = 0
ROUND_MAX = 5


def _parse_round_idx(raw: str) -> int | None:
    m = re.search(r"round\s*(\d+)", str(raw), flags=re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1))


def _load_round_curves(mean_csv: Path) -> Tuple[List[int], List[float], List[float]]:
    rounds: List[int] = []
    pass16: List[float] = []
    cluster: List[float] = []

    with mean_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Prefer explicit cluster column; fallback keeps compatibility.
    cluster_col = "new_bon_16_16" if rows and "new_bon_16_16" in rows[0] else "bon_16_16new"

    parsed = []
    for r in rows:
        ridx = _parse_round_idx(r.get("Round", ""))
        if ridx is None or ridx < ROUND_MIN or ridx > ROUND_MAX:
            continue
        if "pass@16" not in r or cluster_col not in r:
            continue
        parsed.append((ridx, float(r["pass@16"]), float(r[cluster_col])))

    parsed.sort(key=lambda x: x[0])
    for ridx, p16, clu in parsed:
        rounds.append(ridx)
        pass16.append(p16)
        cluster.append(clu)
    return rounds, pass16, cluster


def _plot_one(mean_csv: Path) -> Path | None:
    rounds, pass16, cluster = _load_round_curves(mean_csv)
    if not rounds:
        return None

    folder = mean_csv.parent
    name = folder.name
    out_png = folder / f"{name}_pass16_cluster_round0_5.png"

    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=220)
    ax.plot(rounds, pass16, marker="o", linewidth=2.2, color="#1f77b4", label="pass@16")
    ax.plot(rounds, cluster, marker="s", linewidth=2.2, color="#d62728", label="cluster")

    ax.set_xticks(list(range(ROUND_MIN, ROUND_MAX + 1)))
    ax.set_xlim(ROUND_MIN, ROUND_MAX)
    ax.set_xlabel("Round")
    ax.set_ylabel("Score")
    ax.set_title(f"{name}: pass@16 vs cluster")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="best")

    lo = min(min(pass16), min(cluster))
    hi = max(max(pass16), max(cluster))
    pad = max(0.01, (hi - lo) * 0.15)
    ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> None:
    if not ROOT.exists():
        raise FileNotFoundError(f"Folder not found: {ROOT}")

    mean_csvs = sorted(ROOT.glob("*/*_mean.csv"))
    written = 0
    for p in mean_csvs:
        out = _plot_one(p)
        if out is not None:
            written += 1
            print(out)

    print(f"total plots: {written}")


if __name__ == "__main__":
    main()
