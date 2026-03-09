#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import re
from collections import defaultdict
from statistics import mean
from typing import Dict, List, Tuple


def read_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def extract_dataset_name(exp_name: str, model_tag: str) -> str:
    name = exp_name.strip()
    if model_tag == "7b":
        name = re.sub(r"(?i)^cosplay_7b_", "", name)
        name = re.sub(r"(?i)^cosplay_", "", name)
        name = re.sub(r"(?i)_7b", "", name)
        name = re.sub(r"_\d+$", "", name)
    elif model_tag == "14b":
        name = re.sub(r"(?i)^cosplay_", "", name)
        name = re.sub(r"(?i)_14b", "", name)
        name = re.sub(r"_\d+$", "", name)
    return name


def collect_experiment_csvs_7b(root_7bdata: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for entry in os.scandir(root_7bdata):
        if not entry.is_dir():
            continue
        if not re.search(r"7b", entry.name, flags=re.IGNORECASE):
            continue
        csv_path = os.path.join(entry.path, "round05_cluster_ablation.csv")
        if os.path.isfile(csv_path):
            out.append((entry.name, csv_path))
    return sorted(out)


def collect_experiment_csvs_14b(root_14b: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for entry in os.scandir(root_14b):
        if not entry.is_dir():
            continue
        csv_path = os.path.join(entry.path, "round05_cluster_ablation.csv")
        if os.path.isfile(csv_path):
            out.append((entry.name, csv_path))
    return sorted(out)


def aggregate_and_write(model_tag: str, exps: List[Tuple[str, str]], out_dir: str) -> List[str]:
    # dataset -> k -> rows
    grouped: Dict[str, Dict[int, List[Dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    dataset_exps: Dict[str, List[str]] = defaultdict(list)

    for exp_name, csv_path in exps:
        dataset = extract_dataset_name(exp_name, model_tag=model_tag)
        dataset_exps[dataset].append(exp_name)
        rows = read_rows(csv_path)
        for r in rows:
            k = int(r["k"])
            grouped[dataset][k].append(
                {
                    "new_bon_acc": float(r["new_bon_acc"]),
                    "changed_vs_k16": float(r.get("changed_vs_k16", 0.0)),
                    "tasks": float(r.get("tasks", 0.0)),
                    "success_count": float(r.get("success_count", 0.0)),
                    "changed_count": float(r.get("changed_count", 0.0)),
                }
            )

    os.makedirs(out_dir, exist_ok=True)
    written: List[str] = []

    for dataset in sorted(grouped.keys()):
        path = os.path.join(out_dir, f"{dataset}.csv")
        ks = sorted(grouped[dataset].keys())
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset",
                    "k",
                    "avg_new_bon_acc",
                    "avg_changed_vs_k16",
                    "avg_tasks",
                    "avg_success_count",
                    "avg_changed_count",
                    "num_experiments",
                    "experiments",
                ],
            )
            w.writeheader()
            for k in ks:
                rows = grouped[dataset][k]
                w.writerow(
                    {
                        "dataset": dataset,
                        "k": k,
                        "avg_new_bon_acc": mean([x["new_bon_acc"] for x in rows]),
                        "avg_changed_vs_k16": mean([x["changed_vs_k16"] for x in rows]),
                        "avg_tasks": mean([x["tasks"] for x in rows]),
                        "avg_success_count": mean([x["success_count"] for x in rows]),
                        "avg_changed_count": mean([x["changed_count"] for x in rows]),
                        "num_experiments": len(dataset_exps[dataset]),
                        "experiments": "|".join(sorted(dataset_exps[dataset])),
                    }
                )
        written.append(path)

    index_path = os.path.join(out_dir, "_dataset_csv_index.csv")
    with open(index_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "csv_path", "num_experiments", "experiments"])
        w.writeheader()
        for dataset in sorted(grouped.keys()):
            w.writerow(
                {
                    "dataset": dataset,
                    "csv_path": os.path.join(out_dir, f"{dataset}.csv"),
                    "num_experiments": len(dataset_exps[dataset]),
                    "experiments": "|".join(sorted(dataset_exps[dataset])),
                }
            )
    written.append(index_path)
    return written


def main() -> None:
    root_7bdata = r"D:\\Code\\Temp\\caseStudy\\7Bdata"
    root_14b = os.path.join(root_7bdata, "CoSPlay-14B")

    # 7B 汇总输出到 7B 文件夹（若不存在则创建）
    out_7b = os.path.join(root_7bdata, "CoSPlay-7B")
    # 14B 汇总输出到 14B 根目录
    out_14b = root_14b

    exps_7b = collect_experiment_csvs_7b(root_7bdata)
    exps_14b = collect_experiment_csvs_14b(root_14b)

    written_7b = aggregate_and_write("7b", exps_7b, out_7b)
    written_14b = aggregate_and_write("14b", exps_14b, out_14b)

    print(f"7b experiments: {len(exps_7b)}")
    print(f"14b experiments: {len(exps_14b)}")
    print(f"7b output dir: {out_7b}")
    print(f"14b output dir: {out_14b}")
    print("7b csv files:")
    for p in written_7b:
        print(p)
    print("14b csv files:")
    for p in written_14b:
        print(p)


if __name__ == "__main__":
    main()
