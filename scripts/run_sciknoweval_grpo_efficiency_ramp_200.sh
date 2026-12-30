#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# The optional forward_v1_step patch enables the scheduled bonus in veRL V1.
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export MODEL_PATH=${MODEL_PATH:-$ROOT_DIR/checkpoints/sciknoweval-paper-grpo/global_step_101/actor/merged_hf}
export TRAIN_FILE=${TRAIN_FILE:-$ROOT_DIR/data/processed/sciknoweval_l3_mcq_v2/grpo_train_paper.parquet}
export VAL_FILE=${VAL_FILE:-$ROOT_DIR/data/processed/sciknoweval_l3_mcq_v2/grpo_val32_paper.parquet}
export ADV_ESTIMATOR=grpo_group_relative_length
export RESUME_MODE=disable
unset RESUME_FROM_PATH

export TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}
export TOTAL_STEPS=${TOTAL_STEPS:-200}
export TEST_FREQ=${TEST_FREQ:-10}
export SAVE_FREQ=${SAVE_FREQ:-25}
export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-8}

export REWARD_FUNCTION_NAME=compute_score
export REWARD_MANAGER_NAME=naive
export GROUP_LENGTH_MAX_BONUS=${GROUP_LENGTH_MAX_BONUS:-0.03}
export GROUP_LENGTH_CORRECT_THRESHOLD=${GROUP_LENGTH_CORRECT_THRESHOLD:-0.90}
export GROUP_LENGTH_BONUS_WARMUP_STEPS=${GROUP_LENGTH_BONUS_WARMUP_STEPS:-10}
export GROUP_LENGTH_BONUS_RAMP_STEPS=${GROUP_LENGTH_BONUS_RAMP_STEPS:-40}

# Retain the original accuracy-improving GRPO optimization settings so the
# reward schedule is the only material algorithmic change.
export LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
export ACTOR_LR=${ACTOR_LR:-1e-6}
export ACTOR_LR_WARMUP_STEPS=${ACTOR_LR_WARMUP_STEPS:-10}
export ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-False}
export ACTOR_KL_LOSS_COEF=${ACTOR_KL_LOSS_COEF:-0.0}
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}

export ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-1}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}
export ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-False}
export ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-False}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-False}
export REF_OFFLOAD_POLICY=${REF_OFFLOAD_POLICY:-False}
export REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-False}

RUN_NAME=${RUN_NAME:-sciknoweval-cge}
export OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/checkpoints/$RUN_NAME}
export LOG_FILE=${LOG_FILE:-$ROOT_DIR/logs/$RUN_NAME.log}
export TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console"]'}
export PROJECT_NAME=${PROJECT_NAME:-science-qwen35-4b}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-$RUN_NAME}

exec "$ROOT_DIR/scripts/run_grpo.sh"
