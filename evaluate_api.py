"""
evaluate_api.py
---------------
Evaluates GHAYB with API-served models through OpenRouter, using four
prompting techniques: zero-shot, chain-of-thought, self-consistency and
plan-and-solve. Models run sequentially; each (model, technique) pair is
written to results/<model>/<technique>.csv.

Usage:
    1. Create a .env file in the repository root with:
           OPENROUTER_API_KEY=sk-or-...
    2. Run all API models from the paper:
           python evaluate_api.py
       or a subset:
           python evaluate_api.py --model openai/gpt-5.4-mini --technique zero_shot
"""

import os
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
import instructor
from pydantic import BaseModel
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────────

# Add or remove any OpenRouter model slug from this list.
# Models are evaluated sequentially; all results go into one CSV.
# Default: the API-served models evaluated in the paper.
MODELS = [
    "deepseek/deepseek-v4-flash",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
    "openai/gpt-5.4-mini",
    "openai/gpt-5.4-nano",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen-2.5-72b-instruct",
]

SELF_CONSISTENCY_RUNS = 3  # number of independent samples for self-consistency
TEMPERATURE = 0.7  # sampling temperature for all techniques
TOP_P = 1.0  # nucleus sampling — 1.0 means no restriction (OpenAI default)
MAX_WORKERS = int(os.getenv("EVAL_MAX_WORKERS", "10"))  # threads per (model, technique); lower if you hit 429s
# SC makes SELF_CONSISTENCY_RUNS+1 calls per row, so it defaults to a third of
# the pool. On a slow model that makes SC the wall-clock bottleneck, so it can
# be raised independently of MAX_WORKERS.
SELF_CONSISTENCY_WORKERS = int(
    os.getenv("EVAL_SC_WORKERS", str(max(1, MAX_WORKERS // 3)))
)

# Retry policy for rate-limited / transient provider errors.
MAX_ATTEMPTS = int(os.getenv("EVAL_MAX_ATTEMPTS", "6"))
RETRY_BASE_DELAY = float(os.getenv("EVAL_RETRY_BASE_DELAY", "2.0"))  # seconds
RETRY_MAX_DELAY = float(os.getenv("EVAL_RETRY_MAX_DELAY", "60.0"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "data", "ghayb.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Appended to each per-model results folder name. "" keeps the default layout
# (results/<model>/); "_run2" writes to results/<model>_run2/ instead.
RESULTS_SUFFIX = ""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Load API key ───────────────────────────────────────────────────────────────

load_dotenv(os.path.join(BASE_DIR, ".env"))
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise EnvironmentError(
        "OPENROUTER_API_KEY not found. "
        "Create a .env file in the repository root with: OPENROUTER_API_KEY=sk-or-..."
    )

# ── OpenRouter client factory ─────────────────────────────────────────────────
# Re-created per model iteration inside main() so each call uses the correct slug.


def _make_client() -> instructor.Instructor:
    """Return a fresh instructor-wrapped OpenAI client pointed at OpenRouter."""
    raw = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    return instructor.from_openai(raw, mode=instructor.Mode.JSON)


# Thread-local storage so each worker thread gets its own client instance.
# httpx.Client (used internally by openai) is not safe to share across threads.
_thread_locals = threading.local()


def _init_thread_client() -> None:
    """Called once per worker thread at ThreadPoolExecutor startup."""
    _thread_locals.client = _make_client()


# ── Pydantic output models ─────────────────────────────────────────────────────


class EvalResult(BaseModel):
    model_answer: str  # model's answer to the question in Arabic
    technique: str  # prompting technique used
    model_name: str  # model tested
    row_index: int  # row number from the dataset


# ── Prompt builders ────────────────────────────────────────────────────────────


def _build_zero_shot_messages(row: pd.Series) -> list[dict]:
    """Zero-shot: context + question, ask for an Arabic answer with no extra guidance."""
    system = (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط."
        "\nYou are a helpful assistant. Answer questions in Arabic only."
    )
    user = (
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "أجب على السؤال باللغة العربية."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_cot_messages(row: pd.Series) -> list[dict]:
    """Chain-of-thought: same as zero-shot but instructs the model to think step by step."""
    system = (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط."
        "\nYou are a helpful assistant. Answer questions in Arabic only."
    )
    user = (
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "فكّر خطوة بخطوة قبل أن تجيب، ثم قدّم إجابتك النهائية باللغة العربية."
        "\n(Think step by step before answering, then provide your final answer in Arabic.)"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_plan_and_solve_messages(row: pd.Series) -> list[dict]:
    """Plan-and-Solve: guides the model through three explicit steps before answering."""
    system = (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط."
        "\nYou are a helpful assistant. Answer questions in Arabic only."
    )
    user = (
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
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_aggregation_messages(row: pd.Series, answers: list[str]) -> list[dict]:
    """Aggregation call for self-consistency: asks the model to identify the most
    consistent answer across the independently generated candidates."""
    system = (
        "أنت مساعد ذكي. أجب على الأسئلة باللغة العربية فقط."
        "\nYou are a helpful assistant. Answer questions in Arabic only."
    )
    numbered = "\n".join(f"{i+1}. {a}" for i, a in enumerate(answers))
    user = (
        f"السياق:\n{row['Context']}\n\n"
        f"السؤال:\n{row['Question']}\n\n"
        "فيما يلي ثلاث إجابات مستقلة لنفس السؤال:\n"
        f"{numbered}\n\n"
        "بناءً على هذه الإجابات الثلاث، حدد الإجابة الأكثر اتساقاً وصحةً وقدّمها باللغة العربية.\n"
        "(Based on the three answers above, determine the most consistent and correct answer and provide it in Arabic.)"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ── Technique functions ────────────────────────────────────────────────────────
# Each function now accepts `client` and `model_name` explicitly so the outer
# model loop can pass in the correct values without relying on globals.


def zero_shot(
    row: pd.Series,
    row_index: int,
    *,
    client: instructor.Instructor,
    model_name: str,
) -> EvalResult:
    """Zero-shot prompting: single call, no extra guidance."""
    messages = _build_zero_shot_messages(row)
    result = client.chat.completions.create(
        model=model_name,
        messages=messages,
        response_model=EvalResult,
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )
    result.technique = "zero_shot"
    result.model_name = model_name
    result.row_index = row_index
    return result


def chain_of_thought(
    row: pd.Series,
    row_index: int,
    *,
    client: instructor.Instructor,
    model_name: str,
) -> EvalResult:
    """Chain-of-thought prompting: instructs step-by-step reasoning."""
    messages = _build_cot_messages(row)
    result = client.chat.completions.create(
        model=model_name,
        messages=messages,
        response_model=EvalResult,
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )
    result.technique = "chain_of_thought"
    result.model_name = model_name
    result.row_index = row_index
    return result


def plan_and_solve(
    row: pd.Series,
    row_index: int,
    *,
    client: instructor.Instructor,
    model_name: str,
) -> EvalResult:
    """Plan-and-Solve: guides the model through identifying characters,
    tracing mental states, then answering — structured for ToM tasks."""
    messages = _build_plan_and_solve_messages(row)
    result = client.chat.completions.create(
        model=model_name,
        messages=messages,
        response_model=EvalResult,
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )
    result.technique = "plan_and_solve"
    result.model_name = model_name
    result.row_index = row_index
    return result


def self_consistency(
    row: pd.Series,
    row_index: int,
    *,
    client: instructor.Instructor,
    model_name: str,
) -> EvalResult:
    """
    Self-consistency: run the zero-shot prompt SELF_CONSISTENCY_RUNS times
    independently, then ask the model to identify the most consistent answer
    across all candidates.
    """
    messages = _build_zero_shot_messages(row)
    answers = []
    for _ in range(SELF_CONSISTENCY_RUNS):
        result = client.chat.completions.create(
            model=model_name,
            messages=messages,
            response_model=EvalResult,
            temperature=TEMPERATURE,
            top_p=TOP_P,
        )
        answers.append(result.model_answer)

    # LLM aggregation — ask the model to identify the most consistent answer
    aggregation_messages = _build_aggregation_messages(row, answers)
    final = client.chat.completions.create(
        model=model_name,
        messages=aggregation_messages,
        response_model=EvalResult,
        temperature=0.0,
        top_p=TOP_P,
    )

    return EvalResult(
        model_answer=final.model_answer,
        technique="self_consistency",
        model_name=model_name,
        row_index=row_index,
    )


# ── Record columns ────────────────────────────────────────────────────────────

_ORIGINAL_COLS = [
    "id",
    "Category",
    "Subcategory",
    "Context",
    "Question",
    "Target_Answer",
]


# ── Per-row worker ────────────────────────────────────────────────────────────


def _process_row(
    row: pd.Series,
    idx: int,
    technique_name: str,
    technique_fn,
    model_name: str,
) -> dict:
    """Run one (technique, row) task with up to MAX_ATTEMPTS retry attempts.

    Uses the calling thread's client from _thread_locals. Returns a record dict
    on success; raises on final failure so the caller can track it as a failure.
    """
    client = _thread_locals.client
    for attempt in range(MAX_ATTEMPTS):
        try:
            result = technique_fn(
                row, row_index=idx, client=client, model_name=model_name
            )
            eval_fields = result.model_dump()
            record = {col: row.get(col) for col in _ORIGINAL_COLS}
            record["model_answer"] = eval_fields["model_answer"]
            record["technique"] = eval_fields["technique"]
            record["model_name"] = eval_fields["model_name"]
            record["row_index"] = eval_fields["row_index"]
            return record
        except Exception as exc:
            if attempt < MAX_ATTEMPTS - 1:
                # Exponential backoff with jitter. Retrying a 429 immediately
                # just burns the attempt budget, which is how entire rows were
                # dropped from rate-limited models.
                delay = min(
                    RETRY_MAX_DELAY,
                    RETRY_BASE_DELAY * (2 ** attempt) * (1.0 + random.random()),
                )
                logger.warning(
                    "[%s] Row %d '%s' attempt %d/%d failed: %s — retrying in %.1fs…",
                    model_name,
                    idx,
                    technique_name,
                    attempt + 1,
                    MAX_ATTEMPTS,
                    exc,
                    delay,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "[%s] Row %d '%s' failed after %d attempts: %s — skipping.",
                    model_name,
                    idx,
                    technique_name,
                    MAX_ATTEMPTS,
                    exc,
                )
                raise


# ── Main evaluation loop ───────────────────────────────────────────────────────


def main(selected_techniques: list[str] | None = None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    logger.info("Loading dataset from %s", INPUT_FILE)
    df = pd.read_csv(INPUT_FILE)
    logger.info("Loaded %d rows", len(df))

    techniques = [
        ("zero_shot", zero_shot),
        ("chain_of_thought", chain_of_thought),
        ("self_consistency", self_consistency),
        ("plan_and_solve", plan_and_solve),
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

    total_tasks = len(MODELS) * len(df) * len(techniques)
    pbar_lock = threading.Lock()

    with tqdm(total=total_tasks, desc="Evaluating", unit="task") as pbar:
        for model_idx, model_name in enumerate(MODELS, start=1):
            print(f"\n{'─' * 52}")
            print(f"  [{model_idx}/{len(MODELS)}] Running model: {model_name}")
            print(f"{'─' * 52}")
            logger.info("Initialising client for model: %s", model_name)

            for technique_name, technique_fn in techniques:
                key = (model_name, technique_name)
                stats[key] = {"success": 0, "fail": 0}
                technique_records: list[dict] = []

                workers = (
                    SELF_CONSISTENCY_WORKERS
                    if technique_name == "self_consistency"
                    else MAX_WORKERS
                )
                with ThreadPoolExecutor(
                    max_workers=workers,
                    initializer=_init_thread_client,
                ) as executor:
                    future_to_idx = {
                        executor.submit(
                            _process_row,
                            row,
                            int(idx),
                            technique_name,
                            technique_fn,
                            model_name,
                        ): int(idx)
                        for idx, row in df.iterrows()
                    }
                    for future in as_completed(future_to_idx):
                        original_idx = future_to_idx[future]
                        try:
                            record = future.result()
                            technique_records.append(record)
                            stats[key]["success"] += 1
                        except Exception:
                            stats[key]["fail"] += 1
                        with pbar_lock:
                            pbar.set_postfix(
                                model=model_name.split("/")[-1],
                                technique=technique_name,
                                row=original_idx,
                            )
                            pbar.update(1)

                # Write this technique's CSV immediately so a later failure
                # cannot discard hours of completed API calls.
                if technique_records:
                    technique_records.sort(key=lambda r: r["row_index"])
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

    if not all_results:
        logger.warning("No results were collected. Check API key and model names.")
        return

    # ── Run summary ───────────────────────────────────────────────────────────
    total_success = sum(v["success"] for v in stats.values())
    total_fail = sum(v["fail"] for v in stats.values())
    total_ran = total_success + total_fail

    print("\n" + "=" * 56)
    print("  Run Summary — All Models")
    print("=" * 56)
    print(f"  Models evaluated      : {len(MODELS)}")
    print(f"  Total rows in dataset : {len(df)}")
    print(f"  Total tasks attempted : {total_ran}")
    print(f"  Succeeded             : {total_success}")
    print(f"  Failed                : {total_fail}")

    for model_name in MODELS:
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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="OpenRouter evaluation")
    parser.add_argument(
        "--model",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="One or more OpenRouter model slugs to evaluate (overrides MODELS in config)",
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
    parser.add_argument(
        "--technique",
        nargs="+",
        default=None,
        choices=["zero_shot", "chain_of_thought", "self_consistency", "plan_and_solve"],
        metavar="NAME",
        help="Run only the named technique(s). Default: all four.",
    )
    args = parser.parse_args()
    if args.model:
        MODELS = args.model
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
