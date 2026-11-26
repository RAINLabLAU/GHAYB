"""
evaluate_local.py
-----------------
Evaluates GHAYB with open-weight HuggingFace models served locally by vLLM
(no API key required), using four prompting techniques: zero-shot,
chain-of-thought, self-consistency and plan-and-solve. Prompts are sent
through each model's chat template; the raw generated text is stored as the
model answer. Each (model, technique) pair is written to
results/<model>/<technique>.csv.

Usage:
    python evaluate_local.py --model CohereLabs/aya-23-8B
    MAX_MODEL_LEN=3072 python evaluate_local.py --model QCRI/Fanar-1-9B-Instruct

    run_local.sh runs all local models from the paper with their per-model
    settings.

Notes:
    • Models are loaded one at a time; GPU memory is released between them.
    • First run will download model weights to the HuggingFace cache. Gated
      models (e.g. Llama 3.1) require `huggingface-cli login`.
"""

import os
import logging

import torch
import pandas as pd
from vllm import LLM, SamplingParams
from pydantic import BaseModel
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────────

# Add or remove model IDs from this list; they run sequentially.
# Default: the open-weight models evaluated locally in the paper. Prefer
# run_local.sh, which also sets the per-model MAX_MODEL_LEN used in the paper.
LOCAL_MODELS = [
    "humain-ai/ALLaM-7B-Instruct-preview",
    "inceptionai/Jais-2-8B-Chat",
    "QCRI/Fanar-1-9B-Instruct",
    "silma-ai/SILMA-9B-Instruct-v1.0",
    "CohereLabs/aya-23-8B",
    "CohereLabs/c4ai-command-r7b-12-2024",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]

SELF_CONSISTENCY_RUNS = 3
TEMPERATURE = 0.7           # sampling temperature for all techniques
TOP_P = 1.0                 # nucleus sampling — 1.0 means no restriction

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE  = os.path.join(BASE_DIR, "data", "ghayb.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Appended to each per-model results folder name. "" keeps the default layout
# (results/<model>/); "_run2" writes to results/<model>_run2/ instead.
RESULTS_SUFFIX = ""

# Generation hyperparameters
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "1024"))

# vLLM context cap — override per model via env when GPU memory is tight
# (e.g. MAX_MODEL_LEN=2048 for 9B models on 20 GiB GPUs).
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "4096"))

# Self-consistency budgets — keep candidate answers short so the aggregation
# prompt (context + question + 3 answers) fits inside max_model_len.
SC_RUN_MAX_TOKENS = int(os.getenv("SC_RUN_MAX_TOKENS", "256"))
SC_AGG_MAX_TOKENS = int(os.getenv("SC_AGG_MAX_TOKENS", "512"))
# Shrink this when max_model_len is tight: the aggregation prompt carries the
# context, the question and three candidate answers, and overflowing it kills
# the whole technique.
SC_ANSWER_TRUNC_CHARS = int(os.getenv("SC_ANSWER_TRUNC_CHARS", "600"))

# System prompt: pushes terse models (e.g. ALLaM, SILMA) toward more detailed,
# step-by-step reasoning when chat templates collapse them to one-line answers.
SYSTEM_PROMPT = (
    "أنت مساعد ذكي ومفصّل. قدّم إجاباتك باللغة العربية فقط، "
    "وأظهر تفكيرك خطوة بخطوة بشكل واضح ومفصّل قبل تقديم الإجابة النهائية.\n"
    "You are a thorough, detailed assistant. Answer in Arabic only, and show "
    "your step-by-step reasoning clearly and in detail before giving the final answer."
)

# ── Logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Device detection ───────────────────────────────────────────────────────────
# DTYPE is omitted — vLLM manages dtype internally.
# DEVICE is kept only to gate torch.cuda.empty_cache() during cleanup.

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"\n{'='*52}")
print(f"  Device : {DEVICE}")
print(f"{'='*52}\n")

# ── Pydantic output models ─────────────────────────────────────────────────────


class EvalResult(BaseModel):
    model_answer: str  # model's answer to the question in Arabic
    technique: str  # prompting technique used
    model_name: str  # model tested
    row_index: int  # row number from the dataset


# ── Prompt builders ────────────────────────────────────────────────────────────


def _build_zero_shot_prompt(row: pd.Series) -> str:
    """Zero-shot: context + question, ask for an Arabic answer with no extra guidance."""
    return (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط.\n"
        "You are a helpful assistant. Answer questions in Arabic only.\n\n"
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "أجب على السؤال باللغة العربية."
    )


def _build_cot_prompt(row: pd.Series) -> str:
    """Chain-of-thought: same but instructs step-by-step reasoning first."""
    return (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط.\n"
        "You are a helpful assistant. Answer questions in Arabic only.\n\n"
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "فكّر خطوة بخطوة قبل أن تجيب، ثم قدّم إجابتك النهائية باللغة العربية.\n"
        "(Think step by step before answering, then provide your final answer in Arabic.)"
    )


def _build_plan_and_solve_prompt(row: pd.Series) -> str:
    """Plan-and-Solve: three explicit steps guiding ToM reasoning."""
    return (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط.\n"
        "You are a helpful assistant. Answer questions in Arabic only.\n\n"
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "اتبع الخطوات التالية للإجابة:\n"
        "الخطوة 1: حدد الشخصيات الرئيسية في السياق وصف حالتهم الذهنية.\n"
        "الخطوة 2: تتبع ما يعرفه أو يعتقده أو ينوي فعله كل شخص.\n"
        "الخطوة 3: بناءً على التحليل أعلاه، أجب على السؤال باللغة العربية.\n\n"
        "(Follow these steps to answer:\n"
        "Step 1: Identify the key characters and describe their mental states.\n"
        "Step 2: Trace what each character knows, believes, or intends.\n"
        "Step 3: Based on the analysis above, answer the question in Arabic.)"
    )


def _build_aggregation_prompt(row: pd.Series, answers: list[str]) -> str:
    """Aggregation prompt for self-consistency: LLM picks the most consistent answer."""
    numbered = "\n".join(f"{i+1}. {a}" for i, a in enumerate(answers))
    return (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط.\n"
        "You are a helpful assistant. Answer questions in Arabic only.\n\n"
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "فيما يلي ثلاث إجابات مستقلة لنفس السؤال:\n"
        f"{numbered}\n\n"
        "بناءً على هذه الإجابات الثلاث، حدد الإجابة الأكثر اتساقاً وصحةً وقدّمها باللغة العربية.\n"
        "(Based on the three answers above, determine the most consistent and correct answer and provide it in Arabic.)"
    )


# ── Technique functions ────────────────────────────────────────────────────────


def _collect_prompts(df: pd.DataFrame, builder) -> tuple[list[str], list[int]]:
    prompts: list[str] = []
    indices: list[int] = []
    for idx, row in df.iterrows():
        prompts.append(builder(row))
        indices.append(int(idx))
    return prompts, indices


def zero_shot(
    df: pd.DataFrame,
    *,
    model: LLM,
    model_name: str,
) -> list[EvalResult]:
    """Zero-shot prompting, batched across all rows."""
    prompts, indices = _collect_prompts(df, _build_zero_shot_prompt)
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
    )
    conversations = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in prompts]
    outputs = model.chat(conversations, sampling_params)
    return [
        EvalResult(
            model_answer=o.outputs[0].text.strip(),
            technique="zero_shot",
            model_name=model_name,
            row_index=idx,
        )
        for o, idx in zip(outputs, indices)
    ]


def chain_of_thought(
    df: pd.DataFrame,
    *,
    model: LLM,
    model_name: str,
) -> list[EvalResult]:
    """Chain-of-thought prompting, batched across all rows."""
    prompts, indices = _collect_prompts(df, _build_cot_prompt)
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
    )
    conversations = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in prompts]
    outputs = model.chat(conversations, sampling_params)
    return [
        EvalResult(
            model_answer=o.outputs[0].text.strip(),
            technique="chain_of_thought",
            model_name=model_name,
            row_index=idx,
        )
        for o, idx in zip(outputs, indices)
    ]


def plan_and_solve(
    df: pd.DataFrame,
    *,
    model: LLM,
    model_name: str,
) -> list[EvalResult]:
    """Plan-and-Solve prompting, batched across all rows."""
    prompts, indices = _collect_prompts(df, _build_plan_and_solve_prompt)
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
    )
    conversations = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in prompts]
    outputs = model.chat(conversations, sampling_params)
    return [
        EvalResult(
            model_answer=o.outputs[0].text.strip(),
            technique="plan_and_solve",
            model_name=model_name,
            row_index=idx,
        )
        for o, idx in zip(outputs, indices)
    ]


def self_consistency(
    df: pd.DataFrame,
    *,
    model: LLM,
    model_name: str,
) -> list[EvalResult]:
    """
    Self-consistency: run zero-shot SELF_CONSISTENCY_RUNS times across all rows,
    then a single deterministic aggregation pass to pick the most consistent answer.
    """
    prompts, indices = _collect_prompts(df, _build_zero_shot_prompt)
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=SC_RUN_MAX_TOKENS,
    )
    conversations = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in prompts]
    answers_per_row: list[list[str]] = [[] for _ in prompts]
    for _ in range(SELF_CONSISTENCY_RUNS):
        outputs = model.chat(conversations, sampling_params)
        for i, o in enumerate(outputs):
            answers_per_row[i].append(o.outputs[0].text.strip()[:SC_ANSWER_TRUNC_CHARS])

    agg_prompts = [
        _build_aggregation_prompt(df.loc[indices[i]], answers_per_row[i])
        for i in range(len(prompts))
    ]
    agg_conversations = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}] for p in agg_prompts]
    agg_params = SamplingParams(
        temperature=0,
        top_p=TOP_P,
        max_tokens=SC_AGG_MAX_TOKENS,
    )
    agg_outputs = model.chat(agg_conversations, agg_params)
    return [
        EvalResult(
            model_answer=o.outputs[0].text.strip(),
            technique="self_consistency",
            model_name=model_name,
            row_index=idx,
        )
        for o, idx in zip(agg_outputs, indices)
    ]


# ── Record columns ────────────────────────────────────────────────────────────

_ORIGINAL_COLS = [
    "id",
    "Category",
    "Subcategory",
    "Context",
    "Question",
    "Target_Answer",
]


# ── Main evaluation loop ───────────────────────────────────────────────────────


def main(selected_techniques: list[str] | None = None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    logger.info("Loading dataset from %s", INPUT_FILE)
    df = pd.read_csv(INPUT_FILE)
    logger.info("Loaded %d rows", len(df))

    techniques = [
        ("zero_shot",        zero_shot),
        ("chain_of_thought", chain_of_thought),
        ("self_consistency", self_consistency),
        ("plan_and_solve",   plan_and_solve),
    ]
    if selected_techniques:
        wanted = set(selected_techniques)
        unknown = wanted - {name for name, _ in techniques}
        if unknown:
            raise SystemExit(f"Unknown technique(s): {sorted(unknown)}")
        techniques = [(n, fn) for n, fn in techniques if n in wanted]

    all_results: list[dict] = []

    # Stats keyed by (model_name, technique_name)
    stats: dict[tuple[str, str], dict[str, int]] = {}

    total_tasks = len(LOCAL_MODELS) * len(df) * len(techniques)

    with tqdm(total=total_tasks, desc="Evaluating", unit="task") as pbar:
        for model_idx, model_name in enumerate(LOCAL_MODELS, start=1):
            print(f"\n{'─' * 52}")
            print(f"  [{model_idx}/{len(LOCAL_MODELS)}] Loading model: {model_name}")
            print(f"{'─' * 52}")
            logger.info("Loading model via vLLM …")

            model = LLM(
                model=model_name,
                dtype="auto" if DEVICE.type == "cuda" else "float32",
                gpu_memory_utilization=float(os.getenv("GPU_MEM_UTIL", "0.90")),
                max_model_len=MAX_MODEL_LEN,
                max_num_seqs=int(os.getenv("MAX_NUM_SEQS", "16")),
                enforce_eager=True,
            )
            logger.info("Model ready.")

            for technique_name, technique_fn in techniques:
                key = (model_name, technique_name)
                stats[key] = {"success": 0, "fail": 0}
                logger.info(
                    "[%s] Running '%s' on %d rows (batched) …",
                    model_name,
                    technique_name,
                    len(df),
                )
                try:
                    results = technique_fn(df, model=model, model_name=model_name)
                except Exception as exc:
                    logger.error(
                        "[%s] Technique '%s' failed: %s — skipping technique.",
                        model_name,
                        technique_name,
                        exc,
                    )
                    stats[key]["fail"] = len(df)
                    pbar.update(len(df))
                    continue

                technique_records: list[dict] = []
                for r in results:
                    row = df.loc[r.row_index]
                    record = {col: row.get(col) for col in _ORIGINAL_COLS}
                    record["model_answer"] = r.model_answer
                    record["technique"] = r.technique
                    record["model_name"] = r.model_name
                    record["row_index"] = r.row_index
                    technique_records.append(record)

                # Write this technique's CSV immediately so a later failure
                # (OOM on the next technique, say) cannot discard it.
                if technique_records:
                    technique_records.sort(key=lambda rec: rec["row_index"])
                    model_dir = os.path.join(
                        RESULTS_DIR, model_name.replace("/", "_") + RESULTS_SUFFIX
                    )
                    os.makedirs(model_dir, exist_ok=True)
                    out_path = os.path.join(model_dir, f"{technique_name}.csv")
                    pd.DataFrame(technique_records).to_csv(
                        out_path, index=False, encoding="utf-8-sig"
                    )
                    logger.info(
                        "Saved %d rows -> %s", len(technique_records), out_path
                    )
                    all_results.extend(technique_records)

                stats[key]["success"] = len(results)
                pbar.update(len(df))

            # ── Free GPU memory before loading the next model ──────────────────
            logger.info("Unloading model: %s", model_name)
            del model
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
                logger.info("CUDA cache cleared.")

    if not all_results:
        logger.warning("No results were collected. Check model loading and input file.")
        return

    # ── Run summary ───────────────────────────────────────────────────────────
    total_success = sum(v["success"] for v in stats.values())
    total_fail = sum(v["fail"] for v in stats.values())
    total_ran = total_success + total_fail

    print("\n" + "=" * 56)
    print("  Run Summary — All Models")
    print("=" * 56)
    print(f"  Models evaluated      : {len(LOCAL_MODELS)}")
    print(f"  Total rows in dataset : {len(df)}")
    print(f"  Total tasks attempted : {total_ran}")
    print(f"  Succeeded             : {total_success}")
    print(f"  Failed                : {total_fail}")

    for model_name in LOCAL_MODELS:
        print("\n" + "-" * 56)
        print(f"  Model: {model_name}")
        print("-" * 56)
        print(f"  {'Technique':<22} {'OK':>5} {'FAIL':>5}")
        print("-" * 56)
        for technique_name, _ in techniques:
            key = (model_name, technique_name)
            if key in stats:
                counts = stats[key]
                print(
                    f"  {technique_name:<22} {counts['success']:>5} {counts['fail']:>5}"
                )

    print("=" * 56 + "\n")

    # Exit non-zero if any technique failed outright, so batch runners report
    # FAIL instead of a silent success (a technique that raises is caught above
    # and skipped, which otherwise leaves a missing CSV and exit code 0).
    if total_fail:
        logger.error("%d task(s) failed — exiting non-zero.", total_fail)
        raise SystemExit(1)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Local vLLM evaluation")
    parser.add_argument(
        "--model",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="One or more HuggingFace model IDs to evaluate (overrides LOCAL_MODELS in config)",
    )
    parser.add_argument(
        "--technique",
        nargs="+",
        default=None,
        choices=["zero_shot", "chain_of_thought", "self_consistency", "plan_and_solve"],
        metavar="NAME",
        help="Run only the named technique(s). Default: all four.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        metavar="CSV",
        help="Dataset CSV to evaluate (default: data/ghayb.csv). "
             "Relative paths resolve against the repository root.",
    )
    parser.add_argument(
        "--suffix",
        default="",
        metavar="SUFFIX",
        help="Suffix appended to each results folder name, e.g. --suffix _run2 "
             "writes to results/<model>_run2/. Default: no suffix.",
    )
    args = parser.parse_args()
    if args.model:
        LOCAL_MODELS = args.model
    if args.dataset:
        INPUT_FILE = (
            args.dataset
            if os.path.isabs(args.dataset)
            else os.path.join(BASE_DIR, args.dataset)
        )
        if not os.path.isfile(INPUT_FILE):
            raise SystemExit(f"Dataset not found: {INPUT_FILE}")
    RESULTS_SUFFIX = args.suffix
    main(selected_techniques=args.technique)
