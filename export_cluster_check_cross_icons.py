#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


OUT_DIR = Path(r"D:\Code\Temp\caseStudy\data\cluster_selection_tsne_by_model\assets")


def _save_single(text: str, color: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=300)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0.5,
        0.5,
        text,
        color=color,
        fontsize=120,
        fontweight="bold",
        ha="center",
        va="center",
    )
    fig.savefig(out_path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _save_pair(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.0), dpi=300)
    ax.axis("off")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.5, "✓", color="#1f77b4", fontsize=120, fontweight="bold", ha="center", va="center")
    ax.text(1.5, 0.5, "✗", color="#d62728", fontsize=120, fontweight="bold", ha="center", va="center")
    fig.savefig(out_path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    check_png = OUT_DIR / "check_blue.png"
    cross_png = OUT_DIR / "cross_red.png"
    pair_png = OUT_DIR / "check_cross_pair.png"

    _save_single("✓", "#1f77b4", check_png)
    _save_single("✗", "#d62728", cross_png)
    _save_pair(pair_png)

    print(check_png)
    print(cross_png)
    print(pair_png)


if __name__ == "__main__":
    main()
