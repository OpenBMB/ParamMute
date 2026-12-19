#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage (env vars or backwards-compatible positional args):
  bash scripts/Evaluation/eval_run_id.sh <model_path> <output_dir> <cuda_devices> [model_type] [schema] [max_new_tokens] [inhibit_ratio] [use_chat_template]

Environment overrides:
  MODEL_PATH         Model path or HF repo ID (required)
  OUTPUT_DIR         Output directory (default: ./results/eval_run)
  DATA_DIR           Directory of *.jsonl evaluation files (default: data/CoConflictQA/test)
  CUDA_DEVICES       CUDA_VISIBLE_DEVICES value (default: 0)
  SCHEMA             Prompt template (default: base)
  MAX_NEW_TOKENS     Max generated tokens (default: 32)
  INHIBIT_RATIO      FFN suppression strength (default: 0.25)
  INHIBIT_LAYERS     Space-separated layer indices (default: "19 20 21 22 23 24 25 26")
  USE_CHAT_TEMPLATE  True | False (default: True)
  BACKEND            hooks (default) | custom_transformers
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

MODEL_PATH="${1:-${MODEL_PATH:-}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-${REPO_ROOT}/results/eval_run}}"
CUDA_DEVICES="${3:-${CUDA_DEVICES:-0}}"
MODEL_TYPE="${4:-${MODEL_TYPE:-llama3}}"
SCHEMA="${5:-${SCHEMA:-base}}"
MAX_NEW_TOKENS="${6:-${MAX_NEW_TOKENS:-32}}"
INHIBIT_RATIO="${7:-${INHIBIT_RATIO:-0.25}}"
USE_CHAT_TEMPLATE="${8:-${USE_CHAT_TEMPLATE:-True}}"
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

echo "Using CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} (model_type=${MODEL_TYPE}, backend=${BACKEND})"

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
