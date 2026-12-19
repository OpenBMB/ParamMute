#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  ADAPTER_PATH=/path/to/lora SAVE_PATH=/path/to/merged bash scripts/utils/merge_lora.sh
  bash scripts/utils/merge_lora.sh <adapter_path> <save_path> [model_type]

Environment overrides:
  ADAPTER_PATH  Path to trained LoRA adapter checkpoint (required)
  SAVE_PATH     Output directory for merged standalone weights (required)
  MODEL_TYPE    auto (default) | llama3 | qwen2 | llama3_pruning_ffn | qwen2_pruning_ffn | llama3_pruning_attn
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

ADAPTER_PATH="${1:-${ADAPTER_PATH:-${MODEL_PATH:-}}}"
SAVE_PATH="${2:-${SAVE_PATH:-${OUTPUT_DIR:-}}}"
MODEL_TYPE="${3:-${MODEL_TYPE:-auto}}"

if [[ -z "${ADAPTER_PATH}" || -z "${SAVE_PATH}" ]]; then
  echo "Error: ADAPTER_PATH and SAVE_PATH are required." >&2
  usage >&2
  exit 1
fi

python3 "${REPO_ROOT}/src/utils/merge_lora.py" \
  --model_name_or_path "${ADAPTER_PATH}" \
  --save_path "${SAVE_PATH}" \
  --model_type "${MODEL_TYPE}"
