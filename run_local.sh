#!/usr/bin/env bash
# run_local.sh
# ─────────────────────────────────────────────────────────────────────────────
# Runs evaluate_local.py on every open-weight model from the paper, all four
# prompting techniques, with the per-model context length used in the paper
# (chosen so each model's KV cache fits on a single 20 GB GPU).
#
# Each model writes a log to logs/<short_name>_<timestamp>.log.
# Re-runs overwrite results/<model>/<technique>.csv.
#
# Usage:
#   ./run_local.sh                 # all local models
#   ./run_local.sh aya fanar       # a subset, by short name
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"

# Shared generation / memory settings
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.97}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"

# short_name | HuggingFace id | max_model_len
MODELS=(
    "allam|humain-ai/ALLaM-7B-Instruct-preview|4096"
    "jais|inceptionai/Jais-2-8B-Chat|3072"
    "fanar|QCRI/Fanar-1-9B-Instruct|3072"
    "silma|silma-ai/SILMA-9B-Instruct-v1.0|2304"
    "aya|CohereLabs/aya-23-8B|3072"
    "command-r7b|CohereLabs/c4ai-command-r7b-12-2024|4096"
    "llama|meta-llama/Llama-3.1-8B-Instruct|3072"
    "qwen7b|Qwen/Qwen2.5-7B-Instruct|4096"
)

WANTED=("$@")
in_wanted() {
    [[ ${#WANTED[@]} -eq 0 ]] && return 0
    for w in "${WANTED[@]}"; do [[ "$w" == "$1" ]] && return 0; done
    return 1
}

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY=()
FAILED=0

for entry in "${MODELS[@]}"; do
    IFS='|' read -r SHORT HF_ID MML <<< "$entry"
    in_wanted "$SHORT" || continue

    LOG_FILE="${LOG_DIR}/${SHORT}_${TIMESTAMP}.log"
    echo "── [$SHORT] ${HF_ID}  (MAX_MODEL_LEN=${MML})  log: ${LOG_FILE}"
    START=$(date +%s)

    if MAX_MODEL_LEN="$MML" python "${SCRIPT_DIR}/evaluate_local.py" --model "$HF_ID" \
        > "$LOG_FILE" 2>&1
    then
        STATUS="OK"
    else
        STATUS="FAIL"; FAILED=1
    fi

    DUR=$(( $(date +%s) - START ))
    echo "   ${STATUS} (${DUR}s)"
    SUMMARY+=("$(printf '  %-12s %-42s %-5s %ss' "$SHORT" "$HF_ID" "$STATUS" "$DUR")")
done

echo ""
echo "Summary"
for line in "${SUMMARY[@]}"; do echo "$line"; done
exit "$FAILED"
