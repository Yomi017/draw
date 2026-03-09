#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import plot_cluster_tsne_examples_by_dataset as p


ROOT = Path(r"D:\Code\Temp\caseStudy\data\cluster_selection_tsne_by_model")


def _restyle_one(meta_path: Path) -> bool:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    json_file = Path(str(meta.get("json_file", "")).strip())
    item_idx = int(meta.get("item_idx"))
    model_dir = str(meta.get("model_dir", "")).strip()
    exp_name = str(meta.get("experiment", "")).strip()
    if not json_file.exists():
        print(f"[WARN] missing json_file: {json_file}")
        return False

    items = p._load_items(json_file)
    if item_idx < 0 or item_idx >= len(items):
        print(f"[WARN] item_idx out of range: {meta_path}")
        return False
    cand = p._candidate_from_item(model_dir, exp_name, json_file, item_idx, items[item_idx])
    if cand is None:
        print(f"[WARN] cannot rebuild candidate from metadata: {meta_path}")
        return False

    # Always render into the same folder as metadata to keep "by_model" outputs self-contained.
    stem = meta_path.name.replace("_metadata.json", "")
    raw_png = meta_path.parent / f"{stem}_tsne_raw.png"
    spread_png = meta_path.parent / f"{stem}_tsne_spread.png"
    p._plot_candidate(cand, raw_png, cand.coords_raw, mode_label="raw")
    p._plot_candidate(cand, spread_png, cand.coords_spread, mode_label="spread")
    print(raw_png)
    print(spread_png)

    # Keep metadata paths aligned with local outputs.
    meta["plot_files"] = {"raw": str(raw_png), "spread": str(spread_png)}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def main() -> None:
    metas = sorted(ROOT.rglob("*_metadata.json"))
    ok = 0
    for meta_path in metas:
        if _restyle_one(meta_path):
            ok += 1
    print(f"restyled: {ok}/{len(metas)} metadata files")


if __name__ == "__main__":
    main()
