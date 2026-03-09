#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from plot_figure4_bon_code_ut_two_dirs import run_one_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute one figure4 matrix csv/png set from a single input directory.")
    parser.add_argument(
        "--input-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\Qwen2_5_Instruct_LiveCodeBench_7b_k=16_0",
        help="Input directory containing outputs_results_eval_*_chunk_*.json files.",
    )
    parser.add_argument(
        "--out-dir",
        default=r"D:\Code\Temp\caseStudy\data\k=64\k=64_big\figure4_code_ut_plots",
        help="Output directory for figure4 matrix csv/png files.",
    )
    parser.add_argument("--code-samples", default="2,4,8,16")
    parser.add_argument("--ut-samples", default="1,2,4,8,16")
    parser.add_argument("--y-pad", type=float, default=0.001)
    parser.add_argument("--min-span", type=float, default=0.008)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    code_samples = [int(x.strip()) for x in str(args.code_samples).split(",") if x.strip()]
    ut_samples = [int(x.strip()) for x in str(args.ut_samples).split(",") if x.strip()]
    if not code_samples or not ut_samples:
        raise ValueError("code-samples / ut-samples cannot be empty")

    run_one_dir(
        input_dir=input_dir,
        out_dir=out_dir,
        code_samples=code_samples,
        ut_samples=ut_samples,
        y_pad=float(args.y_pad),
        min_span=float(args.min_span),
    )


if __name__ == "__main__":
    main()

