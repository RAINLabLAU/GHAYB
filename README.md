# GHAYB: An Arabic Theory-of-Mind Benchmark

**GHAYB** (غيب) is a benchmark for evaluating Theory-of-Mind (ToM) reasoning of large language models in Arabic, including dialectal and culturally grounded scenarios. Each item is a short Arabic scenario, a question about what a character knows, believes, perceives or would expect, and a free-text gold answer.

This repository contains the dataset and the code to reproduce the evaluation reported in the paper: running models with four prompting techniques, and scoring their answers with a three-LLM judge panel.

> 📄 **Paper:** _TODO: add the EACL 2027 anthology link once available._

---

## Dataset

`data/ghayb.csv` contains **408 items** across three categories:

| Category | Items | Subcategories (items) |
|---|---:|---|
| Culturally Grounded Expectations | 151 | ritual/custom (70), speaker meaning (59), cultural fact (16), kinship address (6) |
| Perceptual Access and Sensory Limits | 129 | line of sight blocked (37), sound underdetermines cause (36), physical barrier (32), sensory impairment (24) |
| False Belief | 128 | false belief (128) |
| **Total** | **408** | |

### Fields

| Column | Description |
|---|---|
| `id` | Item identifier (0–407). Matches `row_index` in the result files. |
| `Category` | One of the three ToM categories above. |
| `Subcategory` | Fine-grained label. False Belief items are all `false belief`; the other categories were labelled by a panel of three LLMs (majority vote). |
| `Context` | The scenario, in Arabic (Modern Standard Arabic or dialect). |
| `Question` | The question about the scenario, in Arabic. |
| `Target_Answer` | The gold answer, in Arabic. |

### Example

| | Arabic | English translation |
|---|---|---|
| Context | وضعت سارة مفاتيحها في الدرج وخرجت من الغرفة، فأخرجها عمر ووضعها في صندوق، لكن سارة رأته من خلال انعكاسها. | Sara put her keys in the drawer and left the room. Omar took them out and put them in a box, but Sara saw him through a reflection. |
| Question | أين يظن عمر أن سارة ستبحث عن المفاتيح؟ | Where does Omar think Sara will look for the keys? |
| Answer | في الدرج، لأنه لا يعلم أنها رأته ينقلها. | In the drawer, because he does not know that she saw him move them. |

Loading it:

```python
import pandas as pd
df = pd.read_csv("data/ghayb.csv")
```

---

## Setup

Python 3.10+ is required.

```bash
git clone <this-repo-url>
cd GHAYB

pip install -r requirements.txt          # API models + judging
pip install -r requirements-local.txt    # additionally, for local open-weight models (CUDA GPU)

cp .env.example .env                     # then add your OpenRouter key
```

API-served models and the judge panel are accessed through [OpenRouter](https://openrouter.ai), so `evaluate_api.py` and `judge.py` need `OPENROUTER_API_KEY` in `.env`. `evaluate_local.py` needs no key, but gated HuggingFace models (e.g. Llama 3.1) require `huggingface-cli login`.

---

## Running the evaluation

The pipeline has three steps: **generate answers → judge them → summarize**.

### 1. Generate model answers

**API models** (OpenRouter):

```bash
python evaluate_api.py                                   # all 8 API models from the paper
python evaluate_api.py --model openai/gpt-5.4-mini       # a single model
python evaluate_api.py --model google/gemini-2.5-flash --technique zero_shot plan_and_solve
```

Useful environment variables: `EVAL_MAX_WORKERS` (parallel requests, default 10), `EVAL_SC_WORKERS`, `EVAL_MAX_ATTEMPTS`.

**Local open-weight models** (vLLM):

```bash
./run_local.sh                     # all 8 local models, with the paper's per-model settings
./run_local.sh aya fanar           # a subset, by short name (see run_local.sh)
python evaluate_local.py --model CohereLabs/aya-23-8B     # direct call
```

`run_local.sh` sets `MAX_NEW_TOKENS=2048` and a per-model `MAX_MODEL_LEN` (2304–4096) so each model fits on a single 20 GB GPU. Other options: `GPU_MEM_UTIL`, `MAX_NUM_SEQS`, `SC_RUN_MAX_TOKENS`, `SC_AGG_MAX_TOKENS`, `SC_ANSWER_TRUNC_CHARS`.

Both scripts write one file per technique to `results/<model>/<technique>.csv`, where `<model>` is the model id with `/` replaced by `_`. Use `--dataset` to evaluate another CSV with the same columns, and `--suffix` to keep several runs apart.

### 2. Judge the answers

```bash
./run_judges.sh                            # every results/<model>/ not judged yet
python judge.py --model openai_gpt-5.4-mini   # a single results folder
```

For each technique file this writes `judged_<technique>.csv` with the three judge verdicts and two aggregated verdicts, plus a per-model `judge_summary.csv`. Interrupted runs resume from the existing `judged_*.csv`.

### 3. Summarize

```bash
python summarize.py                       # majority verdict
python summarize.py --verdict unanimous
```

This prints, and saves under `results/`, accuracy per model × technique and per model × category.

---

## Evaluation protocol

**Prompting techniques.** All prompts ask for an answer in Arabic.

| Technique | Description |
|---|---|
| `zero_shot` | Context and question only. |
| `chain_of_thought` | Adds "think step by step before answering". |
| `self_consistency` | Three independent zero-shot samples, then a fourth call (temperature 0) asks the model for the most consistent answer. |
| `plan_and_solve` | Three explicit steps: identify the characters and their mental states, trace what each knows/believes/intends, then answer. |

Answers are sampled with temperature 0.7 and top-p 1.0. API models return their answer through a JSON schema (via `instructor`). Local models are prompted through their chat template with an additional system prompt asking for detailed step-by-step reasoning, and their full generated text is kept as the answer.

**LLM-as-a-judge.** Because answers are free text, every answer is graded by three judges: `moonshotai/kimi-k2.6`, `anthropic/claude-haiku-4.5` and `google/gemini-2.5-flash` (temperature 0). Each judge sees the context, question, gold answer and model answer and outputs `correct` or `incorrect`. The full rubric is `JUDGE_SYSTEM_PROMPT` in `judge.py`. Two aggregate verdicts are reported:

- **majority**: correct if at least 2 of the 3 judges say correct
- **unanimous**: correct only if all 3 judges say correct

**Models evaluated in the paper.**

| Backend | Models |
|---|---|
| OpenRouter (`evaluate_api.py`) | `deepseek/deepseek-v4-flash`, `google/gemini-2.5-flash`, `google/gemini-2.5-flash-lite`, `openai/gpt-5.4-mini`, `openai/gpt-5.4-nano`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen-2.5-72b-instruct` |
| vLLM (`evaluate_local.py`) | `humain-ai/ALLaM-7B-Instruct-preview`, `inceptionai/Jais-2-8B-Chat`, `QCRI/Fanar-1-9B-Instruct`, `silma-ai/SILMA-9B-Instruct-v1.0`, `CohereLabs/aya-23-8B`, `CohereLabs/c4ai-command-r7b-12-2024`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` |

API-served models can change behind the same identifier over time, so re-running them may not reproduce the paper's numbers exactly.

---

## Repository structure

```
GHAYB/
├── data/
│   └── ghayb.csv              # the benchmark (408 items)
├── evaluate_api.py            # generate answers with OpenRouter models
├── evaluate_local.py          # generate answers with local vLLM models
├── judge.py                   # three-judge LLM panel + per-model summary
├── summarize.py               # cross-model accuracy tables
├── run_local.sh               # all local models with the paper's settings
├── run_judges.sh              # judge every un-judged results folder, then summarize
├── requirements.txt
├── requirements-local.txt
└── .env.example
```

---

## Citation

If you use GHAYB, please cite:

```bibtex
@inproceedings{ghayb2027,
  title     = {TODO},
  author    = {TODO},
  booktitle = {Proceedings of the 2027 Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2027}
}
```

## License

_TODO: choose licenses for the code and the dataset (e.g. MIT for the code, CC BY 4.0 for the data) and add a `LICENSE` file._
