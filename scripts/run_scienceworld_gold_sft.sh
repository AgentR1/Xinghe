#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=64000-64050
export HCCL_NPU_SOCKET_PORT_RANGE=65000-65050
export TRANSFORMERS_VERBOSITY=error

MODEL_PATH=${MODEL_PATH:-$ROOT_DIR/models/Qwen3.5-4B}
TRAIN_FILE=${TRAIN_FILE:-$ROOT_DIR/data/processed/scienceworld_gold_sft/train.parquet}
VAL_FILE=${VAL_FILE:-$ROOT_DIR/data/processed/scienceworld_gold_sft/validation.parquet}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/checkpoints/scienceworld-sft}
LOG_FILE=${LOG_FILE:-$ROOT_DIR/logs/scienceworld-sft.log}
TOTAL_STEPS=${TOTAL_STEPS:-20}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
MAX_LENGTH=${MAX_LENGTH:-16384}
SAVE_FREQ=${SAVE_FREQ:-20}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-scienceworld-sft-$(date +%Y%m%d-%H%M%S)}

test -f "$TRAIN_FILE"
test -f "$VAL_FILE"
mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG_FILE")"

torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  -m verl.trainer.sft_trainer \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.micro_batch_size_per_gpu=1 \
  data.messages_key=messages \
  data.use_dynamic_bsz=False \
  data.pad_mode=no_padding \
  data.max_length="$MAX_LENGTH" \
  data.truncation=error \
  data.ignore_input_ids_mismatch=True \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  data.custom_cls.path="$ROOT_DIR/src/science_posttrain/strict_multiturn_sft_dataset.py" \
  data.custom_cls.name=StrictTemplateMultiTurnSFTDataset \
  data.num_workers=1 \
  optim.lr=2e-6 \
  optim.lr_warmup_steps_ratio=0.1 \
  optim.lr_scheduler_type=cosine \
  engine=fsdp \
  engine.strategy=fsdp \
  engine.fsdp_size=8 \
  engine.ulysses_sequence_parallel_size=1 \
  engine.use_torch_compile=False \
  engine.offload_policy=True \
  model.path="$MODEL_PATH" \
  model.use_remove_padding=False \
  model.enable_gradient_checkpointing=True \
  checkpoint.save_contents='["model","extra"]' \
  trainer.default_local_dir="$OUTPUT_DIR" \
  trainer.project_name=science-qwen35-4b \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.logger='["console"]' \
  trainer.total_epochs=2 \
  trainer.total_training_steps="$TOTAL_STEPS" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq=10 \
  trainer.max_ckpt_to_keep=1 \
  trainer.resume_mode=disable \
  trainer.n_gpus_per_node=8 \
  2>&1 | tee "$LOG_FILE"
