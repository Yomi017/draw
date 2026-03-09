import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import evaluation_config as ec
from UT_config import (
    get_fix_code_prompt_with_ut,
    get_full_prompt,
    get_ut_input_generation_prompt,
    get_ut_input_random_generation_prompt,
    get_ut_output_generation_prompt,
)
from prompts import get_stage2_prompt


DATA_ROOT = Path(r"D:\Code\Temp\caseStudy\data\data")
LOG_ROOT = Path(r"D:\Code\Temp\caseStudy\FinalResult\Finish\Cosplay_main")
OUT_DIR = Path(r"D:\Code\Temp\caseStudy\token_estimate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SELF_PLAY_ROUNDS = 5
SC_NUM = 4
K_CODE = 16


@dataclass
class ChunkEstimate:
    model: str
    experiment: str
    chunk: int
    tasks: int = 0
    random_input_calls: int = 0
    code_resample_calls: int = 0
    code_fix_calls: int = 0
    ut_regen_attempts: int = 0
    changed_ut_slots: int = 0
    mean_code_tokens: float = 0.0
    mean_case_tokens: float = 0.0
    mean_input_output_tokens: float = 0.0
    random_input_prompt_tokens: float = 0.0
    ut_input_prompt_tokens: float = 0.0
    ut_output_prompt_tokens: float = 0.0
    code_fix_prompt_tokens: float = 0.0
    code_resample_prompt_tokens: float = 0.0

    def to_row(self) -> dict:
        code_resample_total = self.code_resample_calls * (
            self.code_resample_prompt_tokens + self.mean_code_tokens
        )
        code_fix_total = self.code_fix_calls * (
            self.code_fix_prompt_tokens + self.mean_code_tokens
        )
        ut_input_total = self.changed_ut_slots * (
            self.ut_input_prompt_tokens + self.mean_input_output_tokens
        )
        ut_output_calls = self.ut_regen_attempts * SC_NUM
        ut_output_total = ut_output_calls * (
            self.ut_output_prompt_tokens + self.mean_case_tokens
        )
        random_input_total = self.random_input_calls * (
            self.random_input_prompt_tokens + self.mean_input_output_tokens
        )
        total = (
            code_resample_total
            + code_fix_total
            + ut_input_total
            + ut_output_total
            + random_input_total
        )
        return {
            "model": self.model,
            "experiment": self.experiment,
            "chunk": self.chunk,
            "tasks": self.tasks,
            "random_input_calls": self.random_input_calls,
            "code_resample_calls": self.code_resample_calls,
            "code_fix_calls": self.code_fix_calls,
            "ut_regen_attempts": self.ut_regen_attempts,
            "ut_output_calls": ut_output_calls,
            "changed_ut_slots": self.changed_ut_slots,
            "mean_code_tokens": self.mean_code_tokens,
            "mean_case_tokens": self.mean_case_tokens,
            "mean_input_output_tokens": self.mean_input_output_tokens,
            "random_input_prompt_tokens": self.random_input_prompt_tokens,
            "ut_input_prompt_tokens": self.ut_input_prompt_tokens,
            "ut_output_prompt_tokens": self.ut_output_prompt_tokens,
            "code_fix_prompt_tokens": self.code_fix_prompt_tokens,
            "code_resample_prompt_tokens": self.code_resample_prompt_tokens,
            "random_input_total_tokens": random_input_total,
            "ut_input_total_tokens": ut_input_total,
            "ut_output_total_tokens": ut_output_total,
            "code_fix_total_tokens": code_fix_total,
            "code_resample_total_tokens": code_resample_total,
            "total_tokens_est": total,
        }


def iter_json_array(path: Path, chunk_size: int = 1 << 20) -> Iterator[dict]:
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buf = ""
        idx = 0
        started = False
        eof = False

        while True:
            if not started:
                chunk = f.read(chunk_size)
                if not chunk:
                    return
                buf += chunk
                pos = 0
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos >= len(buf):
                    buf = ""
                    continue
                if buf[pos] != "[":
                    raise ValueError(f"{path} is not a JSON array")
                idx = pos + 1
                started = True

            while True:
                while idx < len(buf) and buf[idx] in " \r\n\t,":
                    idx += 1
                if idx < len(buf):
                    break
                chunk = f.read(chunk_size)
                if not chunk:
                    return
                buf += chunk

            if buf[idx] == "]":
                return

            while True:
                try:
                    obj, end = decoder.raw_decode(buf, idx)
                    yield obj
                    idx = end
                    if idx > chunk_size:
                        buf = buf[idx:]
                        idx = 0
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    chunk = f.read(chunk_size)
                    if not chunk:
                        eof = True
                    else:
                        buf += chunk


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def parse_mean_tokens(log_path: Path) -> Tuple[float, float]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(
        r"code average response length: ([0-9.]+), unit test average response length: ([0-9.]+)",
        text,
    )
    if not matches:
        raise ValueError(f"mean_code/mean_case not found in {log_path}")
    code_s, case_s = matches[-1]
    return float(code_s), float(case_s)


def build_log_index() -> Dict[Tuple[str, int], Path]:
    index: Dict[Tuple[str, int], Path] = {}
    for path in LOG_ROOT.rglob("*_final_eval.txt"):
        name = path.name
        if "_round" in name:
            continue
        m = re.search(r"chunk_(\d+)_final_eval\.txt$", name)
        if not m:
            continue
        chunk = int(m.group(1))
        run_name = normalize_name(path.parent.name)
        index[(run_name, chunk)] = path
    return index


def get_selected_rate(item: dict) -> Optional[float]:
    attack_idxs = item.get("attack_ut_indices") or []
    if not attack_idxs:
        return None
    target = attack_idxs[0]
    rates = item.get("attack_ut_pass_rates") or {}
    if isinstance(rates, dict):
        if target in rates:
            return float(rates[target])
        key = str(target)
        if key in rates:
            return float(rates[key])
    return None


def list_round_files(exp_dir: Path) -> Dict[int, Dict[int, Path]]:
    round_dir = exp_dir / "self_play_v2_rounds"
    out: Dict[int, Dict[int, Path]] = defaultdict(dict)
    for path in round_dir.glob("round_*_results_eval_*_chunk_*.json"):
        m = re.search(r"round_(\d+)_.*_chunk_(\d+)\.json$", path.name)
        if not m:
            continue
        rnd = int(m.group(1))
        chunk = int(m.group(2))
        out[rnd][chunk] = path
    return out


def safe_len(x) -> int:
    return len(x) if isinstance(x, list) else 0


def avg_strlen(values: List[str]) -> float:
    vals = [len(v) for v in values if isinstance(v, str)]
    return sum(vals) / len(vals) if vals else 0.0


def sample_prompt_metrics(round0_path: Path, round5_path: Path, code_tpc: float, case_tpc: float) -> dict:
    prompt_tpc = (code_tpc + case_tpc) / 2.0 if code_tpc > 0 and case_tpc > 0 else max(code_tpc, case_tpc, 0.14)
    random_prompts: List[int] = []
    ut_input_prompts: List[int] = []
    ut_output_prompts: List[int] = []
    code_fix_prompts: List[int] = []
    code_resample_prompts: List[int] = []
    input_output_chars: List[int] = []

    for i, (item0, item5) in enumerate(zip(iter_json_array(round0_path), iter_json_array(round5_path))):
        if i >= 32:
            break
        problem = item5.get("question", "") or item0.get("question", "")
        if problem:
            random_prompt = get_full_prompt(
                get_ut_input_random_generation_prompt(problem=problem, num_cases=1)
            )
            random_prompts.append(len(random_prompt))

        idea = None
        for cand in (
            item5.get("attack_ideas_used"),
            item5.get("attack_ideas"),
            item0.get("attack_ideas"),
        ):
            if isinstance(cand, list) and cand:
                idea = str(cand[0])
                break
        if problem and idea:
            ut_input_prompt = get_full_prompt(
                get_ut_input_generation_prompt(problem=problem, attact_idea=idea)
            )
            ut_input_prompts.append(len(ut_input_prompt))

        case_inputs = item5.get("case_input") or item0.get("case_input") or []
        if problem and case_inputs:
            ut_output_prompt = get_full_prompt(
                get_ut_output_generation_prompt(problem=problem, ut_input=str(case_inputs[0]))
            )
            ut_output_prompts.append(len(ut_output_prompt))

        case_input_original = item0.get("case_input_original") or []
        input_output_chars.extend(
            len(x) for x in case_input_original[: min(4, len(case_input_original))] if isinstance(x, str)
        )

        gen_codes = item5.get("generated_code") or item0.get("generated_code") or []
        case_outputs = item5.get("case_output") or item0.get("case_output") or []
        case_exe = item5.get("case_exe_results") or item0.get("case_exe_results") or []
        if problem and gen_codes and case_inputs and case_outputs:
            exe_output = ""
            if case_exe and isinstance(case_exe, list) and case_exe[0]:
                exe_output = str(case_exe[0][0])
            fix_prompt = get_full_prompt(
                get_fix_code_prompt_with_ut(
                    problem=problem,
                    failed_code=str(gen_codes[0]),
                    attack_ut_input=[str(case_inputs[0])],
                    attack_ut_output=[str(case_outputs[0])],
                    exe_output=[exe_output],
                    num_to_include=1,
                )
            )
            code_fix_prompts.append(len(fix_prompt))

        stage2_list = item5.get("stage2_observations_list") or []
        obs = None
        if stage2_list:
            obs = str(stage2_list[0])
        records = item5.get("resample_code_records") or []
        if records and isinstance(records[0], dict) and records[0].get("stage2_observation"):
            obs = str(records[0]["stage2_observation"])
        cg = item5.get("code_generation_prompts") or {}
        stage2_problem = problem
        if isinstance(cg, dict) and cg.get("stage2_template"):
            stage2_problem = str(cg["stage2_template"])
        if stage2_problem and obs:
            obs_text = obs.strip()
            if obs_text and not obs_text.startswith("-"):
                obs_text = f"- {obs_text}"
            obs_text = obs_text + "\n"
            stage4_tmpl = getattr(ec, "system_prompts", "")
            code_resample_prompts.append(
                len(get_stage2_prompt(stage2_problem, obs_text, stage4_tmpl))
            )

    def chars_to_tokens(chars: List[int], ratio: float) -> float:
        if not chars:
            return 0.0
        return (sum(chars) / len(chars)) * ratio

    return {
        "prompt_tpc": prompt_tpc,
        "random_input_prompt_tokens": chars_to_tokens(random_prompts, prompt_tpc),
        "ut_input_prompt_tokens": chars_to_tokens(ut_input_prompts, prompt_tpc),
        "ut_output_prompt_tokens": chars_to_tokens(ut_output_prompts, prompt_tpc),
        "code_fix_prompt_tokens": chars_to_tokens(code_fix_prompts, prompt_tpc),
        "code_resample_prompt_tokens": chars_to_tokens(code_resample_prompts, prompt_tpc),
        "mean_input_output_tokens": chars_to_tokens(input_output_chars, prompt_tpc),
    }


def calibration_from_round0(round0_path: Path, mean_code_tokens: float, mean_case_tokens: float) -> Tuple[float, float]:
    total_tasks = 0
    total_code_chars = 0
    total_case_output_chars = 0
    total_case_outputs = 0
    total_code_outputs = 0

    for item in iter_json_array(round0_path):
        total_tasks += 1
        code_list = item.get("full_code_generation") or []
        total_code_chars += sum(len(x) for x in code_list if isinstance(x, str))
        total_code_outputs += sum(1 for x in code_list if isinstance(x, str))
        case_output_list = item.get("case_output_original") or item.get("case_output") or []
        total_case_output_chars += sum(len(x) for x in case_output_list if isinstance(x, str))
        total_case_outputs += sum(1 for x in case_output_list if isinstance(x, str))

    avg_code_chars = total_code_chars / total_code_outputs if total_code_outputs else 1.0
    avg_case_output_chars = total_case_output_chars / total_case_outputs if total_case_outputs else 1.0
    code_tpc = mean_code_tokens / avg_code_chars if avg_code_chars else 0.14
    case_tpc = mean_case_tokens / avg_case_output_chars if avg_case_output_chars else code_tpc
    return code_tpc, case_tpc


def count_changed_slots(prev_item: dict, curr_item: dict) -> int:
    prev_in = prev_item.get("case_input") or []
    curr_in = curr_item.get("case_input") or []
    prev_out = prev_item.get("case_output") or []
    curr_out = curr_item.get("case_output") or []
    n = max(len(prev_in), len(curr_in), len(prev_out), len(curr_out))
    changed = 0
    for j in range(n):
        p_in = prev_in[j] if j < len(prev_in) else None
        c_in = curr_in[j] if j < len(curr_in) else None
        p_out = prev_out[j] if j < len(prev_out) else None
        c_out = curr_out[j] if j < len(curr_out) else None
        if p_in != c_in or p_out != c_out:
            changed += 1
    return changed


def estimate_chunk(model: str, exp_name: str, chunk: int, round_files: Dict[int, Dict[int, Path]], log_path: Path) -> ChunkEstimate:
    round0_path = round_files[0][chunk]
    round5_path = round_files[5][chunk]
    mean_code_tokens, mean_case_tokens = parse_mean_tokens(log_path)
    code_tpc, case_tpc = calibration_from_round0(round0_path, mean_code_tokens, mean_case_tokens)
    prompt_metrics = sample_prompt_metrics(round0_path, round5_path, code_tpc, case_tpc)

    est = ChunkEstimate(
        model=model,
        experiment=exp_name,
        chunk=chunk,
        mean_code_tokens=mean_code_tokens,
        mean_case_tokens=mean_case_tokens,
        mean_input_output_tokens=prompt_metrics["mean_input_output_tokens"],
        random_input_prompt_tokens=prompt_metrics["random_input_prompt_tokens"],
        ut_input_prompt_tokens=prompt_metrics["ut_input_prompt_tokens"],
        ut_output_prompt_tokens=prompt_metrics["ut_output_prompt_tokens"],
        code_fix_prompt_tokens=prompt_metrics["code_fix_prompt_tokens"],
        code_resample_prompt_tokens=prompt_metrics["code_resample_prompt_tokens"],
    )

    for rnd in range(1, SELF_PLAY_ROUNDS + 1):
        prev_path = round_files[rnd - 1][chunk]
        curr_path = round_files[rnd][chunk]
        for prev_item, curr_item in zip(iter_json_array(prev_path), iter_json_array(curr_path)):
            est.tasks += 1 if rnd == 1 else 0
            k_case = len(curr_item.get("case_input") or prev_item.get("case_input") or [])
            est.random_input_calls += (k_case * 2)

            prev_code_stats = (prev_item.get("code_resample_stats") or {}).get("self_play", 0)
            curr_code_stats = (curr_item.get("code_resample_stats") or {}).get("self_play", 0)
            est.code_resample_calls += max(0, int(curr_code_stats) - int(prev_code_stats))

            prev_ut_stats = (prev_item.get("ut_resample_stats") or {}).get("self_play", 0)
            curr_ut_stats = (curr_item.get("ut_resample_stats") or {}).get("self_play", 0)
            est.ut_regen_attempts += max(0, int(curr_ut_stats) - int(prev_ut_stats))

            selected_rate = get_selected_rate(curr_item)
            if selected_rate is not None and selected_rate > 0.0:
                num_codes = len(curr_item.get("case_bool_table") or curr_item.get("generated_code") or [])
                est.code_fix_calls += int(round(num_codes * (1.0 - float(selected_rate))))

            est.changed_ut_slots += count_changed_slots(prev_item, curr_item)

    return est


def discover_experiments() -> List[Tuple[str, Path]]:
    exps = []
    for model_dir in sorted([p for p in DATA_ROOT.iterdir() if p.is_dir() and p.name.startswith("CoSPlay-")]):
        for exp_dir in sorted([p for p in model_dir.iterdir() if p.is_dir()]):
            if (exp_dir / "self_play_v2_rounds").exists():
                exps.append((model_dir.name, exp_dir))
    return exps


def main() -> None:
    log_index = build_log_index()
    rows: List[dict] = []
    by_model = defaultdict(float)
    by_exp = defaultdict(float)
    missing = []

    for model_name, exp_dir in discover_experiments():
        round_files = list_round_files(exp_dir)
        if not all(r in round_files for r in range(0, SELF_PLAY_ROUNDS + 1)):
            missing.append(f"missing rounds in {exp_dir}")
            continue

        norm_exp = normalize_name(exp_dir.name)
        chunks = sorted(set(round_files[0]).intersection(round_files[5]))
        for chunk in chunks:
            log_path = log_index.get((norm_exp, chunk))
            if log_path is None:
                missing.append(f"log not found for {exp_dir.name} chunk {chunk}")
                continue
            try:
                est = estimate_chunk(model_name, exp_dir.name, chunk, round_files, log_path)
            except Exception as e:
                missing.append(f"{exp_dir.name} chunk {chunk}: {e}")
                continue
            row = est.to_row()
            rows.append(row)
            by_model[model_name] += row["total_tokens_est"]
            by_exp[(model_name, exp_dir.name)] += row["total_tokens_est"]
            print(
                f"{model_name} {exp_dir.name} chunk {chunk}: "
                f"{row['total_tokens_est'] / 1e6:.2f}M tokens est",
                flush=True,
            )

    import csv

    chunk_csv = OUT_DIR / "selfplay_5round_token_estimate_chunks.csv"
    with chunk_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    exp_rows = []
    for (model, exp_name), total in sorted(by_exp.items()):
        exp_rows.append(
            {
                "model": model,
                "experiment": exp_name,
                "total_tokens_est": total,
                "total_tokens_est_million": total / 1e6,
            }
        )
    exp_csv = OUT_DIR / "selfplay_5round_token_estimate_experiments.csv"
    with exp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exp_rows[0].keys()) if exp_rows else [])
        if exp_rows:
            writer.writeheader()
            writer.writerows(exp_rows)

    model_rows = []
    grand_total = 0.0
    for model, total in sorted(by_model.items()):
        grand_total += total
        model_rows.append(
            {
                "model": model,
                "total_tokens_est": total,
                "total_tokens_est_million": total / 1e6,
            }
        )
    model_rows.append(
        {
            "model": "ALL",
            "total_tokens_est": grand_total,
            "total_tokens_est_million": grand_total / 1e6,
        }
    )
    model_csv = OUT_DIR / "selfplay_5round_token_estimate_models.csv"
    with model_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(model_rows[0].keys()) if model_rows else [])
        if model_rows:
            writer.writeheader()
            writer.writerows(model_rows)

    summary_path = OUT_DIR / "selfplay_5round_token_estimate_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("Scope: 5 self-play rounds only; excludes round-0 initial generation and real hidden-test execution.\n")
        f.write(f"SELF_PLAY_ROUNDS={SELF_PLAY_ROUNDS}, SC_NUM={SC_NUM}, assumed K_CODE={K_CODE}\n\n")
        for row in model_rows:
            f.write(
                f"{row['model']}: {row['total_tokens_est']:.0f} tokens "
                f"({row['total_tokens_est_million']:.2f}M)\n"
            )
        if missing:
            f.write("\nIssues / skipped items:\n")
            for x in missing:
                f.write(f"- {x}\n")

    print("\nModel totals:", flush=True)
    for row in model_rows:
        print(f"  {row['model']}: {row['total_tokens_est_million']:.2f}M", flush=True)
    print(f"\nSaved:\n  {chunk_csv}\n  {exp_csv}\n  {model_csv}\n  {summary_path}", flush=True)


if __name__ == "__main__":
    main()
