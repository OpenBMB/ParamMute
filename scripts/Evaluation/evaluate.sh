#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage (env vars or backwards-compatible positional args):
  MODEL_PATH=/path/to/model OUTPUT_DIR=./results/run1 bash scripts/Evaluation/evaluate.sh
  bash scripts/Evaluation/evaluate.sh <model_path> <output_dir> [cuda_devices] [schema] [max_new_tokens] [inhibit_ratio] [use_chat_template]

Environment overrides:
  MODEL_PATH         Model path or HF repo ID (required)
  OUTPUT_DIR         Output directory for predictions & logs (default: ./results/cofaithfulqa)
  DATA_DIR           Directory of CoFaithfulQA JSONL files (default: data/CoConflictQA/test)
  CUDA_DEVICES       CUDA_VISIBLE_DEVICES value (default: 0)
  SCHEMA             Prompt template: base | attr | instr | opin | instr+opin (default: base)
  MAX_NEW_TOKENS     Max generated tokens (default: 32)
  INHIBIT_RATIO      FFN suppression strength (default: 0.25)
  INHIBIT_LAYERS     Space-separated UA-FFN layer indices (default: "19 20 21 22 23 24 25 26")
                     For Qwen2.5-7B-Instruct use: "21 22 23 24 25 26"
  USE_CHAT_TEMPLATE  True | False (default: True)
  BACKEND            hooks (stock transformers, default) | custom_transformers
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

MODEL_PATH="${1:-${MODEL_PATH:-}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-${REPO_ROOT}/results/cofaithfulqa}}"
CUDA_DEVICES="${3:-${CUDA_DEVICES:-0}}"
SCHEMA="${4:-${SCHEMA:-base}}"
MAX_NEW_TOKENS="${5:-${MAX_NEW_TOKENS:-32}}"
INHIBIT_RATIO="${6:-${INHIBIT_RATIO:-0.25}}"
USE_CHAT_TEMPLATE="${7:-${USE_CHAT_TEMPLATE:-True}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/CoConflictQA/test}"
INHIBIT_LAYERS="${INHIBIT_LAYERS:-19 20 21 22 23 24 25 26}"
BACKEND="${BACKEND:-hooks}"

if [[ -z "${MODEL_PATH}" ]]; then
  echo "Error: MODEL_PATH is required." >&2
  usage >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
read -r -a LAYER_ARGS <<< "${INHIBIT_LAYERS}"

echo "==============================="
echo "Evaluating ParamMute on CoFaithfulQA"
echo "  MODEL_PATH        : ${MODEL_PATH}"
echo "  DATA_DIR          : ${DATA_DIR}"
echo "  OUTPUT_DIR        : ${OUTPUT_DIR}"
echo "  CUDA_DEVICES      : ${CUDA_DEVICES}"
echo "  SCHEMA            : ${SCHEMA}"
echo "  MAX_NEW_TOKENS    : ${MAX_NEW_TOKENS}"
echo "  INHIBIT_RATIO     : ${INHIBIT_RATIO}"
echo "  INHIBIT_LAYERS    : ${INHIBIT_LAYERS}"
echo "  USE_CHAT_TEMPLATE : ${USE_CHAT_TEMPLATE}"
echo "  BACKEND           : ${BACKEND}"
echo "==============================="

shopt -s nullglob
jsonl_files=("${DATA_DIR}"/*.jsonl)
if [[ ${#jsonl_files[@]} -eq 0 ]]; then
  echo "Error: no *.jsonl files found in ${DATA_DIR}" >&2
  exit 1
fi

for file in "${jsonl_files[@]}"; do
  filename="$(basename "${file}")"
  echo "###################### eval ${MODEL_PATH} | ${filename} ######################"
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" python3 "${REPO_ROOT}/src/3_evaluate/eval_CoFaithfulQA.py" \
    --model_name "${MODEL_PATH}" \
    --data_path "${file}" \
    --schema "${SCHEMA}" \
    --output_path "${OUTPUT_DIR}/${filename}_res.json" \
    --log_path "${OUTPUT_DIR}/${filename}.log" \
    --use_chat_template "${USE_CHAT_TEMPLATE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --act_inhibit_ratio "${INHIBIT_RATIO}" \
    --act_inhibit_layer_list "${LAYER_ARGS[@]}" \
    --backend "${BACKEND}"
done

echo "Done. Aggregate all subsets (Macro-MR, Micro-MR, Ratio-of-Means) with:"
echo "  parammute-eval --input \"${OUTPUT_DIR}\""
