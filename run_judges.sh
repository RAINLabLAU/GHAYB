#!/usr/bin/env bash
# run_judges.sh
# ─────────────────────────────────────────────────────────────────────────────
# Runs judge.py on every results/<model>/ folder that has not been judged yet
# (i.e. has no judge_summary.csv), then prints the cross-model summary.
#
# Usage:
#   ./run_judges.sh                        # all models that still need judging
#   ./run_judges.sh --force                # re-run even if a summary exists
#                                          (judge.py resumes from existing
#                                          judged_*.csv; delete them to re-judge)
#   ./run_judges.sh openai_gpt-5.4-mini    # restrict to specific folders
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"

FORCE=false
WANTED=()
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=true ;;
        *)       WANTED+=("$arg") ;;
    esac
done

in_wanted() {
    [[ ${#WANTED[@]} -eq 0 ]] && return 0
    for w in "${WANTED[@]}"; do [[ "$w" == "$1" ]] && return 0; done
    return 1
}

[[ -d "$RESULTS_DIR" ]] || { echo "No results/ folder — run an evaluation first."; exit 1; }

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
FAILED=0

for model_dir in "$RESULTS_DIR"/*/; do
    MODEL=$(basename "$model_dir")
    in_wanted "$MODEL" || continue

    if [[ "$FORCE" == false && -f "${model_dir}judge_summary.csv" ]]; then
        echo "── [$MODEL] already judged — skipping (use --force to re-run)"
        continue
    fi

    LOG_FILE="${LOG_DIR}/judge_${MODEL}_${TIMESTAMP}.log"
    echo "── [$MODEL]  log: ${LOG_FILE}"
    if python "${SCRIPT_DIR}/judge.py" --model "$MODEL" > "$LOG_FILE" 2>&1; then
        echo "   OK"
    else
        echo "   FAIL"; FAILED=1
    fi
done

python "${SCRIPT_DIR}/summarize.py" || true
exit "$FAILED"
