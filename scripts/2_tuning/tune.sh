#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/model TRAIN_FILE=/path/to/train.jsonl \
    bash scripts/2_tuning/tune.sh

Environment overrides:
  MODEL_PATH        Base pretrained model path or HF repo ID (required)
  TRAIN_FILE        Training JSON/JSONL file path (required)
  OUTPUT_DIR        Checkpoint output directory (default: ./outputs/parammute_train)
  LOGGING_DIR       TensorBoard log directory (default: ${OUTPUT_DIR}/logs)
  DS_CONFIG         DeepSpeed config JSON (default: configs/ds_config_zero0.json)
  CUDA_DEVICES      GPU list for DeepSpeed --include localhost:... (default: 0,1,2,3)
  TRAIN_MODE        sft | input_contrastive | both_contrastive (default: input_contrastive)
  MODEL_TYPE        Architecture class (default: LlamaForInputContrastivew_act_inhibit)
                    Examples: LlamaForCausalLM_w_act_inhibit,
                              LlamaForInputContrastivew_act_inhibit,
                              Qwen2ForCausalLM_w_act_inhibit,
                              Qwen2ForInputContrastive_w_act_inhibit
  INHIBIT_LAYERS    Space-separated UA-FFN layer indices (default: "19 20 21 22 23 24 25 26")
                    For Qwen2.5-7B-Instruct use: "21 22 23 24 25 26"
  INHIBIT_RATIO     FFN suppression strength during training (default: 0)
  USE_LORA          True | False (default: True)
  MAX_LEN           Max sequence length (default: 1024)
  BATCH_SIZE        per_device_train_batch_size (default: 2)
  GRAD_ACCUM        gradient_accumulation_steps (default: 4)
  LR                Learning rate (default: 1e-4)
  EPOCHS            num_train_epochs (default: 3)
  SAVE_STEPS        save_steps (default: 300)
  INITIAL_MARGIN    Initial contrastive margin (default: 1)
  FINAL_MARGIN      Final contrastive margin (default: 3)
  REPORT_TO         Logging backend (default: tensorboard)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

MODEL_PATH="${1:-${MODEL_PATH:-}}"
TRAIN_FILE="${2:-${TRAIN_FILE:-}}"
OUTPUT_DIR="${3:-${OUTPUT_DIR:-${REPO_ROOT}/outputs/parammute_train}}"
LOGGING_DIR="${LOGGING_DIR:-${OUTPUT_DIR}/logs}"
DS_CONFIG="${DS_CONFIG:-${REPO_ROOT}/configs/ds_config_zero0.json}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
TRAIN_MODE="${TRAIN_MODE:-input_contrastive}"
MODEL_TYPE="${MODEL_TYPE:-LlamaForInputContrastivew_act_inhibit}"
INHIBIT_LAYERS="${INHIBIT_LAYERS:-19 20 21 22 23 24 25 26}"
INHIBIT_RATIO="${INHIBIT_RATIO:-${INHIBIT_STRENGTH:-0}}"
USE_LORA="${USE_LORA:-True}"
MAX_LEN="${MAX_LEN:-1024}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-0.0001}"
EPOCHS="${EPOCHS:-3}"
SAVE_STEPS="${SAVE_STEPS:-300}"
INITIAL_MARGIN="${INITIAL_MARGIN:-1}"
FINAL_MARGIN="${FINAL_MARGIN:-3}"
REPORT_TO="${REPORT_TO:-tensorboard}"

if [[ -z "${MODEL_PATH}" || -z "${TRAIN_FILE}" ]]; then
  echo "Error: MODEL_PATH and TRAIN_FILE are required." >&2
  usage >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${LOGGING_DIR}"
read -r -a LAYER_ARGS <<< "${INHIBIT_LAYERS}"

deepspeed --include "localhost:${CUDA_DEVICES}" "${REPO_ROOT}/src/2_tuning/train.py" \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file "${TRAIN_FILE}" \
  --max_len "${MAX_LEN}" \
  --per_device_train_batch_size "${BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --save_steps "${SAVE_STEPS}" \
  --lr_scheduler_type cosine \
  --gradient_checkpointing False \
  --bf16 True \
  --warmup_ratio 0.1 \
  --weight_decay 0.00001 \
  --learning_rate "${LR}" \
  --num_train_epochs "${EPOCHS}" \
  --output_dir "${OUTPUT_DIR}" \
  --train_mode "${TRAIN_MODE}" \
  --use_lora "${USE_LORA}" \
  --model_type "${MODEL_TYPE}" \
  --report_to "${REPORT_TO}" \
  --logging_dir "${LOGGING_DIR}" \
  --logging_steps 1 \
  --initial_margin "${INITIAL_MARGIN}" \
  --final_margin "${FINAL_MARGIN}" \
  --deepspeed "${DS_CONFIG}" \
  --inhibit_strength "${INHIBIT_RATIO}" \
  --inhibit_layer_list "${LAYER_ARGS[@]}"
