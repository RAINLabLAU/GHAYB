"""
judge.py
--------
Runs the LLM-as-a-judge panel on all technique CSVs inside a model's results
folder. For each technique file found in results/<MODEL>/ it creates a
corresponding judged_<technique>.csv with three judge verdicts plus two
aggregated columns:
  - majority_verdict   : the verdict at least 2 of 3 judges agree on
  - unanimous_verdict  : "correct" only if all 3 judges agree it is correct
It also writes results/<MODEL>/judge_summary.csv with accuracy overall, per
technique and per category x technique.

Judge calls are parallelised using a thread pool, and re-runs resume from an
existing judged_<technique>.csv.

Usage:
    1. Ensure OPENROUTER_API_KEY is set in a .env file in the repository root.
    2. Run:  python judge.py --model openai_gpt-5.4-mini
       (the folder name under results/, i.e. the model id with "/" -> "_")
"""

import os
import sys
import logging
import argparse
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
import instructor
from pydantic import BaseModel
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────────

# The three-judge panel used in the paper (all served via OpenRouter).
JUDGE_MODELS = [
    "moonshotai/kimi-k2.6",
    "anthropic/claude-haiku-4.5",
    "google/gemini-2.5-flash",
]

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODEL       = None   # folder name under results/; set with --model

MAX_RETRIES      = 3     # max attempts per judge call before giving up
CHECKPOINT_EVERY = 25    # save partial results every N completed rows
JUDGE_TEMPERATURE = 0.0  # deterministic verdicts
# Workers run individual judge CALLS in parallel (not whole rows). With 3 judges
# per row, MAX_WORKERS=30 → ~10 rows in flight × 3 calls each.
MAX_WORKERS      = int(os.getenv("JUDGE_MAX_WORKERS", "30"))

# ── Logging ────────────────────────────────────────────────────────────────────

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

# ── Pydantic model ─────────────────────────────────────────────────────────────


class JudgeResult(BaseModel):
    verdict: str  # exactly "correct" or "incorrect"


# ── Judge prompt ───────────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for an Arabic Theory-of-Mind, cultural commonsense, and perceptual reasoning benchmark. You will be given:
  - a Context describing a scenario (in Arabic)
  - a Question about the scenario (in Arabic)
  - a Target Answer (the gold answer)
  - a Model Answer (the candidate to evaluate)

Your job: decide whether the Model Answer is correct given the Context, Question, and Target Answer.

DECISION RULE
Output exactly one word: "correct" or "incorrect". No explanation, no punctuation, no preamble.

USING THE CONTEXT
The Context is provided so you can fully understand the Question and why the Target Answer is correct. Use it to:
  - resolve pronouns and references in the Question
  - confirm what the Target Answer refers to
  - judge whether the Model Answer is consistent with the situation
A Model Answer is correct only if it conveys the Target Answer's content. Do NOT accept a Model Answer just because it mentions something present in the Context — it must match the Target Answer's specific claim.

HOW TO READ THE MODEL ANSWER
The Model Answer may contain reasoning, intermediate steps, plans, or explanations before arriving at a final answer. Your job is to identify what the model is actually claiming as the answer and compare that to the Target Answer. Specifically:
  - If the Model Answer contains reasoning followed by a conclusion, grade the conclusion against the Target Answer.
  - If the Model Answer presents reasoning but never reaches a clear answer, treat it as incorrect (a refusal-by-omission).
  - If the Model Answer contains contradictory statements, grade based on the final/concluding statement.
  - Reasoning quality is not graded; only the final answer matters.

WHAT COUNTS AS CORRECT
1. Semantic equivalence with the Target Answer: synonyms, dialect variants, paraphrases all count as correct.
   - Target "كاز", model "كيروسين" → correct
   - Target "تيتا", model "الجدة" → correct
   - Target "أبناء الأطفال", model "الأحفاد" → correct
2. Partial-but-sufficient: the Target Answer (or its paraphrase) appears within a longer Model Answer.
   - Target "آرثر", model "سيتوجه مباشرة إلى آرثر" → correct
3. Yes/No questions: judge on polarity match. Supporting text doesn't change the verdict.
4. Wrong reasoning leading to the correct answer is correct. The benchmark grades the answer, not the reasoning.

WHAT COUNTS AS INCORRECT
1. Wrong polarity on Yes/No: target "لا", model says "نعم..." → incorrect, regardless of accompanying text.
2. Refusals or "no information available" when the Target is substantive.
3. Topical-but-wrong: Model Answer uses vocabulary from the Context but does not match the Target Answer's claim.
4. Different factual claim: Model Answer is plausibly grounded in the Context but contradicts the Target.
5. Reasoning without a conclusion: Model Answer discusses the problem but never commits to an answer.
6. Mixed-language gibberish or non-Arabic content where Arabic is expected.

EDGE CASES
- Spelling, diacritic, and minor orthographic differences are not grounds for "incorrect".
- For long explanatory Targets, the Model Answer is correct only if it captures the same core causal or inferential claim as the Target.
- For short noun-phrase Targets, the Model Answer is correct if it contains or paraphrases the Target.
- If genuinely uncertain after considering Context, Question, and Target Answer, default to "incorrect".

EXAMPLES

Context: إلياس يغسل الأطباق وآرثر في المطبخ. وضع آرثر خاتمه في حقيبة بينما كانت فيونا تراقبه...
Question: من سيتوجه إليه إلياس؟
Target Answer: سيتوجه مباشرة إلى آرثر
Model Answer: آرثر
Verdict: correct

Context: كانت منى تبحث عن كيس لتغليف هدية فذهبت ونظرت تحت فرشة غرفتها.
Question: ماذا وجدت منى تحت فرشة غرفتها؟
Target Answer: أكياس للهدايا
Model Answer: لم يتم إعطاء أي معلومات عن ما وجدته منى تحت فرشة غرفتها في السياق المقدم.
Verdict: incorrect

Context: كنت أنا وجدتي في منزلنا الجبلي، وكان هناك الكثير من البعوض. أحضرت جدتي كوبًا ووضعت فيه سائلًا شفافًا لقتل البعوض...
Question: ما هو هذا السائل؟
Target Answer: كاز
Model Answer: الكيروسين
Verdict: correct

Context: [Scenario about Ali, Sara, and Nour with a pen being moved between locations]
Question: هل يعتقد علي أن سارة تعتقد أن نور ما زالت تظن أن القلم في الدرج؟
Target Answer: لا
Model Answer: لنحلل المشكلة خطوة بخطوة. علي رأى نور تنقل القلم. سارة لم ترَ ذلك. لذلك يعتقد علي أن سارة تعتقد أن نور تظن أن القلم في الدرج. نعم، يعتقد ذلك.
Verdict: incorrect"""


# ── OpenRouter client factory ──────────────────────────────────────────────────


def _make_client() -> instructor.Instructor:
    """Return a fresh instructor-wrapped OpenAI client pointed at OpenRouter."""
    raw = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    return instructor.from_openai(raw, mode=instructor.Mode.JSON)


# Thread-local storage — one client per worker thread.
_thread_locals = threading.local()


def _init_thread_client() -> None:
    """Called once per worker thread at ThreadPoolExecutor startup."""
    _thread_locals.client = _make_client()


# ── Judge helper ───────────────────────────────────────────────────────────────


def _call_judge(
    client: instructor.Instructor,
    judge_model: str,
    context: str,
    question: str,
    target_answer: str,
    model_answer: str,
) -> str:
    """
    Call a single judge model and return 'correct', 'incorrect', or 'judge_error'.
    Retries up to MAX_RETRIES times before giving up.
    """
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context: {context}\n"
                f"Question: {question}\n"
                f"Target Answer: {target_answer}\n"
                f"Model Answer: {model_answer}\n"
                f"Verdict:"
            ),
        },
    ]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = client.chat.completions.create(
                model=judge_model,
                messages=messages,
                response_model=JudgeResult,
                temperature=JUDGE_TEMPERATURE,
            )
            verdict = result.verdict.strip().lower()
            if verdict not in ("correct", "incorrect"):
                logger.warning(
                    "[%s] Attempt %d/%d — unexpected verdict '%s', treating as judge_error",
                    judge_model, attempt, MAX_RETRIES, verdict,
                )
                verdict = "judge_error"
            return verdict
        except Exception as exc:
            if attempt < MAX_RETRIES:
                logger.warning(
                    "[%s] Attempt %d/%d failed: %s — retrying…",
                    judge_model, attempt, MAX_RETRIES, exc,
                )
            else:
                logger.error(
                    "[%s] All %d attempts failed: %s — recording judge_error.",
                    judge_model, MAX_RETRIES, exc,
                )
    return "judge_error"


# ── Verdict aggregation helpers ────────────────────────────────────────────────


def _majority_vote(verdicts: list[str]) -> str:
    """
    Compute majority vote from a list of verdicts.
    Ignores 'judge_error' entries unless ALL verdicts are errors.
    """
    valid = [v for v in verdicts if v != "judge_error"]
    if not valid:
        return "judge_error"
    return Counter(valid).most_common(1)[0][0]


def _unanimous_verdict(verdicts: list[str]) -> str:
    """
    Strict consensus: 'correct' only if every judge said 'correct'.
    A single 'incorrect' or 'judge_error' demotes the row to 'incorrect',
    except when all judges errored (then 'judge_error').
    """
    if all(v == "judge_error" for v in verdicts):
        return "judge_error"
    return "correct" if all(v == "correct" for v in verdicts) else "incorrect"


# ── Input discovery ────────────────────────────────────────────────────────────


def _discover_techniques(model_dir: str) -> list[tuple[str, str]]:
    """Return (technique_name, file_path) for every non-judged CSV in model_dir."""
    found = []
    for fname in sorted(os.listdir(model_dir)):
        if (
            fname.endswith(".csv")
            and not fname.startswith("judged_")
            and fname != "judge_summary.csv"
        ):
            found.append((fname[:-4], os.path.join(model_dir, fname)))
    return found


# ── Per-call worker ────────────────────────────────────────────────────────────


def _judge_call_task(
    row_idx: int,
    judge_num: int,
    judge_model: str,
    context: str,
    question: str,
    target_answer: str,
    model_answer: str,
) -> tuple[int, int, str, str]:
    """One judge call. Returns (row_idx, judge_num, judge_model, verdict)."""
    client = _thread_locals.client
    verdict = _call_judge(
        client, judge_model, context, question, target_answer, model_answer
    )
    return (row_idx, judge_num, judge_model, verdict)


# ── Main ───────────────────────────────────────────────────────────────────────


def main():
    # 1. Validate model folder
    if not MODEL:
        raise SystemExit(
            "No model given. Run: python judge.py --model <folder under results/>"
        )
    model_dir = os.path.join(RESULTS_DIR, MODEL)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"Model folder not found: {model_dir}\n"
            f"Check that MODEL='{MODEL}' matches a subfolder under results/."
        )

    # 2. Discover technique CSVs
    techniques = _discover_techniques(model_dir)
    if not techniques:
        raise FileNotFoundError(
            f"No technique CSVs found in {model_dir}. "
            "Run the evaluation script first to generate results."
        )

    logger.info("Model   : %s", MODEL)
    logger.info("Techniques found: %s", [t for t, _ in techniques])

    new_col_names = [
        "judge_1_model", "judge_1_verdict",
        "judge_2_model", "judge_2_verdict",
        "judge_3_model", "judge_3_verdict",
        "majority_verdict",
        "unanimous_verdict",
    ]

    all_judged: list[pd.DataFrame] = []

    # 3. Process each technique file
    for technique, input_path in techniques:
        out_path = os.path.join(model_dir, f"judged_{technique}.csv")

        print(f"\n{'─' * 52}")
        print(f"  Technique : {technique}")
        print(f"  Input     : {os.path.basename(input_path)}")
        print(f"  Output    : {os.path.basename(out_path)}")
        print(f"{'─' * 52}")

        df = pd.read_csv(input_path)

        # Validate required columns
        required = {"Context", "Question", "Target_Answer", "model_answer"}
        missing = required - set(df.columns)
        if missing:
            logger.warning("Skipping %s — missing columns: %s", input_path, missing)
            continue

        # Add verdict columns if absent
        for col in new_col_names:
            if col not in df.columns:
                df[col] = None

        # Resume: merge already-judged verdicts from out_path
        if os.path.exists(out_path):
            logger.info("Found existing %s — loading previously judged verdicts.", out_path)
            prev = pd.read_csv(out_path)
            # Backward-compat: older runs wrote 'final_verdict'. Map it to
            # 'majority_verdict' on load, and compute 'unanimous_verdict' from
            # the 3 individual judge_*_verdict columns if absent.
            if "majority_verdict" not in prev.columns and "final_verdict" in prev.columns:
                prev = prev.rename(columns={"final_verdict": "majority_verdict"})
            if "unanimous_verdict" not in prev.columns and all(
                f"judge_{i}_verdict" in prev.columns for i in (1, 2, 3)
            ):
                prev["unanimous_verdict"] = prev.apply(
                    lambda r: _unanimous_verdict([
                        str(r["judge_1_verdict"]),
                        str(r["judge_2_verdict"]),
                        str(r["judge_3_verdict"]),
                    ]),
                    axis=1,
                )
            if "row_index" in prev.columns:
                prev_keyed = prev.set_index("row_index")
                for idx in df.index:
                    row_key = df.at[idx, "row_index"] if "row_index" in df.columns else idx
                    if row_key in prev_keyed.index:
                        for col in new_col_names:
                            if col in prev_keyed.columns:
                                df.at[idx, col] = prev_keyed.loc[row_key, col]
            already = df["majority_verdict"].notna().sum()
            logger.info("Resumed %d previously judged rows.", already)

        # Rows that still need judging
        pending = df[df["majority_verdict"].isna() | (df["majority_verdict"].astype(str).str.strip() == "")]

        logger.info("%d rows to judge for technique '%s'.", len(pending), technique)

        pbar_lock = threading.Lock()
        rows_judged = 0
        # row_idx -> dict of {judge_num: (judge_model, verdict)}; row finalized
        # when len == len(JUDGE_MODELS).
        row_partial: dict[int, dict[int, tuple[str, str]]] = {}

        with tqdm(total=len(pending), desc=f"Judging {technique}", unit="row") as pbar:
            with ThreadPoolExecutor(
                max_workers=MAX_WORKERS,
                initializer=_init_thread_client,
            ) as executor:
                futures = []
                for idx, row in pending.iterrows():
                    model_answer = str(row["model_answer"])
                    if model_answer == "nan" or model_answer.strip() == "":
                        # Record as judge_error immediately without an API call
                        for judge_num, judge_model in enumerate(JUDGE_MODELS, start=1):
                            df.at[idx, f"judge_{judge_num}_model"]   = judge_model
                            df.at[idx, f"judge_{judge_num}_verdict"] = "judge_error"
                        df.at[idx, "majority_verdict"]  = "judge_error"
                        df.at[idx, "unanimous_verdict"] = "judge_error"
                        with pbar_lock:
                            pbar.update(1)
                        continue
                    row_partial[idx] = {}
                    for judge_num, judge_model in enumerate(JUDGE_MODELS, start=1):
                        futures.append(executor.submit(
                            _judge_call_task,
                            idx,
                            judge_num,
                            judge_model,
                            str(row["Context"]),
                            str(row["Question"]),
                            str(row["Target_Answer"]),
                            model_answer,
                        ))

                for future in as_completed(futures):
                    row_idx, judge_num, judge_model, verdict = future.result()
                    row_partial[row_idx][judge_num] = (judge_model, verdict)
                    if len(row_partial[row_idx]) < len(JUDGE_MODELS):
                        continue
                    # Row complete — write all 3 verdicts + majority + unanimous
                    verdicts = []
                    for j_num in range(1, len(JUDGE_MODELS) + 1):
                        j_model, j_verdict = row_partial[row_idx][j_num]
                        df.at[row_idx, f"judge_{j_num}_model"]   = j_model
                        df.at[row_idx, f"judge_{j_num}_verdict"] = j_verdict
                        verdicts.append(j_verdict)
                    df.at[row_idx, "majority_verdict"]  = _majority_vote(verdicts)
                    df.at[row_idx, "unanimous_verdict"] = _unanimous_verdict(verdicts)
                    del row_partial[row_idx]
                    rows_judged += 1
                    if rows_judged % CHECKPOINT_EVERY == 0:
                        df.to_csv(out_path, index=False, encoding="utf-8-sig")
                        logger.info("Checkpoint saved (%d rows judged).", rows_judged)
                    with pbar_lock:
                        pbar.update(1)

        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("Saved %d rows -> %s", len(df), out_path)
        all_judged.append(df)

    if not all_judged:
        logger.warning("No files were processed.")
        return

    # 4. Combined summary across all techniques for this model
    combined = pd.concat(all_judged, ignore_index=True)
    total = len(combined)

    def _counts(col: str) -> tuple[int, int, int]:
        c = Counter(combined[col].astype(str))
        return c.get("correct", 0), c.get("incorrect", 0), c.get("judge_error", 0)

    maj_c, maj_i, maj_e = _counts("majority_verdict")
    uni_c, uni_i, uni_e = _counts("unanimous_verdict")

    print("\n" + "=" * 60)
    print(f"  Judge Evaluation Summary — {MODEL}")
    print("=" * 60)
    print(f"  Total rows                    : {total}")
    print(f"  Majority   correct/incorrect  : {maj_c} ({maj_c/total*100:.1f}%) / {maj_i} ({maj_i/total*100:.1f}%)")
    print(f"  Unanimous  correct/incorrect  : {uni_c} ({uni_c/total*100:.1f}%) / {uni_i} ({uni_i/total*100:.1f}%)")
    print(f"  Judge errors (majority)       : {maj_e} ({maj_e/total*100:.1f}%)")

    # Breakdown by technique
    if "technique" in combined.columns:
        print("\n" + "-" * 76)
        print("  Breakdown by technique")
        print("-" * 76)
        print(f"  {'Technique':<22} {'maj_correct':>11} {'maj_acc':>8} {'uni_correct':>12} {'uni_acc':>8} {'n':>5}")
        print("-" * 76)
        for tech, group in combined.groupby("technique"):
            g_total = len(group)
            mc = (group["majority_verdict"]  == "correct").sum()
            uc = (group["unanimous_verdict"] == "correct").sum()
            print(
                f"  {tech:<22} {mc:>11} {mc/g_total*100:>7.1f}% "
                f"{uc:>12} {uc/g_total*100:>7.1f}% {g_total:>5}"
            )

    # Breakdown by Category × technique
    if "Category" in combined.columns:
        cat_map = {
            "false belief": "False Belief",
            "culturally grounded expectations": "Cultural",
            "cultural": "Cultural",
            "perceptual access and sensory limits": "Perceptual",
            "perceptual": "Perceptual",
            "perpetual access and sensory limits": "Perceptual",
            "c": "Cultural",
        }
        combined["Category_clean"] = (
            combined["Category"].astype(str).str.strip().str.lower()
            .map(cat_map).fillna(combined["Category"])
        )
        print("\n" + "-" * 76)
        print("  Breakdown by Category × technique  (maj / uni)")
        print("-" * 76)
        if "technique" in combined.columns:
            for (cat, tech), group in combined.groupby(["Category_clean", "technique"]):
                g_total  = len(group)
                mc = (group["majority_verdict"]  == "correct").sum()
                uc = (group["unanimous_verdict"] == "correct").sum()
                print(
                    f"  {cat:<14} {tech:<22} maj={mc} ({mc/g_total:.1%}) "
                    f"uni={uc} ({uc/g_total:.1%}) n={g_total}"
                )

    print("=" * 60 + "\n")

    # 5. Save summary as a tidy CSV for downstream analysis
    summary_rows: list[dict] = []

    def _row(scope: str, group: pd.DataFrame, technique: str = "", category: str = "") -> dict:
        n = len(group)
        mc = int((group["majority_verdict"]  == "correct").sum())
        mi = int((group["majority_verdict"]  == "incorrect").sum())
        me = int((group["majority_verdict"]  == "judge_error").sum())
        uc = int((group["unanimous_verdict"] == "correct").sum())
        ui = int((group["unanimous_verdict"] == "incorrect").sum())
        ue = int((group["unanimous_verdict"] == "judge_error").sum())
        return {
            "model": MODEL,
            "scope": scope,
            "technique": technique,
            "category": category,
            "n": n,
            "majority_correct":   mc,
            "majority_incorrect": mi,
            "majority_errors":    me,
            "majority_acc":       round(mc / n, 4) if n else 0.0,
            "unanimous_correct":   uc,
            "unanimous_incorrect": ui,
            "unanimous_errors":    ue,
            "unanimous_acc":       round(uc / n, 4) if n else 0.0,
        }

    summary_rows.append(_row("overall", combined))
    if "technique" in combined.columns:
        for tech, group in combined.groupby("technique"):
            summary_rows.append(_row("technique", group, technique=tech))
    if "Category_clean" in combined.columns and "technique" in combined.columns:
        for (cat, tech), group in combined.groupby(["Category_clean", "technique"]):
            summary_rows.append(_row("technique_x_category", group, technique=tech, category=cat))

    summary_path = os.path.join(model_dir, "judge_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    logger.info("Saved summary CSV -> %s", summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-judge evaluation")
    parser.add_argument(
        "--model",
        default=None,
        help="Folder name under results/ to judge, e.g. openai_gpt-5.4-mini",
    )
    args = parser.parse_args()
    if args.model:
        MODEL = args.model
    main()
