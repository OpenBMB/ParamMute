#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/model bash scripts/1_Identifying/1_visualize.sh
  bash scripts/1_Identifying/1_visualize.sh <model_path> [visualize_path] [in_file_path] [model_type]

Environment overrides:
  MODEL_PATH      Pretrained model path or HF repo ID (required)
  IN_FILE_PATH    Input JSONL path (default: data/func_data/draw_acctivations_shuf1k.jsonl)
  VISUALIZE_PATH  Output PNG/PDF path (default: outputs/activations_viz.png)
  MODEL_TYPE      auto | llama3 | llama31 | llama32 | qwen25 | gemma3 (default: auto)
  CUDA_DEVICES    CUDA_VISIBLE_DEVICES value (default: 0)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

MODEL_PATH="${1:-${MODEL_PATH:-}}"
VISUALIZE_PATH="${2:-${VISUALIZE_PATH:-${REPO_ROOT}/outputs/activations_viz.png}}"
IN_FILE_PATH="${3:-${IN_FILE_PATH:-${REPO_ROOT}/data/func_data/draw_acctivations_shuf1k.jsonl}}"
MODEL_TYPE="${4:-${MODEL_TYPE:-auto}}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"

if [[ -z "${MODEL_PATH}" ]]; then
  echo "Error: MODEL_PATH is required." >&2
  usage >&2
  exit 1
fi

mkdir -p "$(dirname "${VISUALIZE_PATH}")"

echo "================================="
echo "Start running 1_visualize.py"
echo "  MODEL_PATH     : ${MODEL_PATH}"
echo "  IN_FILE_PATH   : ${IN_FILE_PATH}"
echo "  VISUALIZE_PATH : ${VISUALIZE_PATH}"
echo "  MODEL_TYPE     : ${MODEL_TYPE}"
echo "  CUDA_DEVICES   : ${CUDA_DEVICES}"
echo "================================="

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" python3 "${REPO_ROOT}/src/1_Identifying/1_visualize.py" \
  --in_file_path "${IN_FILE_PATH}" \
  --visualize_path "${VISUALIZE_PATH}" \
  --pretrained_model_path "${MODEL_PATH}" \
  --model_type "${MODEL_TYPE}"
