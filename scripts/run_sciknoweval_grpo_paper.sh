#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export MODEL_PATH=${MODEL_PATH:-$ROOT_DIR/models/Qwen3.5-4B}
export TRAIN_FILE=${TRAIN_FILE:-$ROOT_DIR/data/processed/sciknoweval_l3_mcq_v2/grpo_train_paper.parquet}
export VAL_FILE=${VAL_FILE:-$ROOT_DIR/data/processed/sciknoweval_l3_mcq_v2/grpo_val32_paper.parquet}
export TOTAL_STEPS=${TOTAL_STEPS:-101}
export TEST_FREQ=${TEST_FREQ:-10}
export SAVE_FREQ=${SAVE_FREQ:-25}
export ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-1}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}
export ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-False}
export ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-False}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-False}
export REF_OFFLOAD_POLICY=${REF_OFFLOAD_POLICY:-False}
export REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-False}
export OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/checkpoints/sciknoweval-paper-grpo}
export LOG_FILE=${LOG_FILE:-$ROOT_DIR/logs/sciknoweval-paper-grpo.log}
export TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console"]'}
export PROJECT_NAME=${PROJECT_NAME:-science-qwen35-4b}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-sciknoweval-paper-grpo-$(date +%Y%m%d-%H%M%S)}

exec "$ROOT_DIR/scripts/run_grpo.sh"
