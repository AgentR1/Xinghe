#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

: "${ASCEND_RT_VISIBLE_DEVICES:?Set ASCEND_RT_VISIBLE_DEVICES to four or eight NPU ids}"
export ASCEND_RT_VISIBLE_DEVICES
DEVICE_COUNT=$(awk -F, '{print NF}' <<<"$ASCEND_RT_VISIBLE_DEVICES")
if [[ "$DEVICE_COUNT" -ne 4 && "$DEVICE_COUNT" -ne 8 ]]; then
  echo "The GRPO launcher requires exactly four or eight visible NPUs." >&2
  exit 2
fi
unset RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES
unset PYTORCH_NPU_ALLOC_CONF
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=62000-62050
export HCCL_NPU_SOCKET_PORT_RANGE=63000-63050
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export TRANSFORMERS_VERBOSITY=error
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-1}


MODEL_PATH=${MODEL_PATH:-$ROOT_DIR/models/Qwen3.5-4B}
TRAIN_FILE=${TRAIN_FILE:-$ROOT_DIR/data/rlvr/train.parquet}
VAL_FILE=${VAL_FILE:-$ROOT_DIR/data/rlvr/validation.parquet}
TOTAL_STEPS=${TOTAL_STEPS:-1}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
GROUP_LENGTH_MAX_BONUS=${GROUP_LENGTH_MAX_BONUS:-0.20}
GROUP_LENGTH_CORRECT_THRESHOLD=${GROUP_LENGTH_CORRECT_THRESHOLD:-0.90}
GROUP_LENGTH_BONUS_WARMUP_STEPS=${GROUP_LENGTH_BONUS_WARMUP_STEPS:-0}
GROUP_LENGTH_BONUS_RAMP_STEPS=${GROUP_LENGTH_BONUS_RAMP_STEPS:-0}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
ROLLOUT_N=${ROLLOUT_N:-8}
VAL_ROLLOUT_N=${VAL_ROLLOUT_N:-16}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((DEVICE_COUNT * 4))}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
FSDP_SIZE=${FSDP_SIZE:-$DEVICE_COUNT}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-2}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.30}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-True}
ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-True}
ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True}
REF_OFFLOAD_POLICY=${REF_OFFLOAD_POLICY:-True}
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-True}
CRITIC_MODEL_PATH=${CRITIC_MODEL_PATH:-$MODEL_PATH}
CRITIC_LR=${CRITIC_LR:-1e-5}
CRITIC_PARAM_OFFLOAD=${CRITIC_PARAM_OFFLOAD:-True}
CRITIC_OPTIMIZER_OFFLOAD=${CRITIC_OPTIMIZER_OFFLOAD:-True}
TEST_FREQ=${TEST_FREQ:--1}
SAVE_FREQ=${SAVE_FREQ:--1}
RESUME_MODE=${RESUME_MODE:-disable}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-}
MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/checkpoints/science-grpo}
LOG_FILE=${LOG_FILE:-$ROOT_DIR/logs/grpo.log}
RAY_NUM_CPUS=${RAY_NUM_CPUS:-$((DEVICE_COUNT * 6))}
TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console"]'}
PROJECT_NAME=${PROJECT_NAME:-science-qwen35-4b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-grpo}
REWARD_FUNCTION_NAME=${REWARD_FUNCTION_NAME:-compute_score}
REWARD_MANAGER_NAME=${REWARD_MANAGER_NAME:-naive}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
ACTOR_LR=${ACTOR_LR:-1e-6}
ACTOR_LR_WARMUP_STEPS=${ACTOR_LR_WARMUP_STEPS:-10}
ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-False}
ACTOR_KL_LOSS_COEF=${ACTOR_KL_LOSS_COEF:-0.0}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}

test -f "$TRAIN_FILE"
test -f "$VAL_FILE"
mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG_FILE")"

CRITIC_ARGS=()
if [[ "$ADV_ESTIMATOR" == "gae" ]]; then
  CRITIC_ARGS=(
    critic.model.path="$CRITIC_MODEL_PATH"
    critic.model.use_remove_padding=False
    critic.model.enable_gradient_checkpointing=True
    critic.optim.lr="$CRITIC_LR"
    critic.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE"
    critic.ppo_micro_batch_size_per_gpu=1
    critic.use_dynamic_bsz=False
    critic.fsdp.fsdp_size="$FSDP_SIZE"
    critic.fsdp.use_torch_compile=False
    critic.fsdp.param_offload="$CRITIC_PARAM_OFFLOAD"
    critic.fsdp.optimizer_offload="$CRITIC_OPTIMIZER_OFFLOAD"
    trainer.critic_warmup=0
  )
fi

RESUME_ARGS=(trainer.resume_mode="$RESUME_MODE")
if [[ -n "$RESUME_FROM_PATH" ]]; then
  RESUME_ARGS+=(trainer.resume_from_path="$RESUME_FROM_PATH")
fi

CHECKPOINT_RETENTION_ARGS=()
if [[ -n "$MAX_ACTOR_CKPT_TO_KEEP" ]]; then
  CHECKPOINT_RETENTION_ARGS+=(trainer.max_actor_ckpt_to_keep="$MAX_ACTOR_CKPT_TO_KEEP")
fi

ADVANTAGE_ARGS=()
if [[ "$ADV_ESTIMATOR" == "grpo_group_relative_length" ]]; then
  ADVANTAGE_ARGS=(
    +algorithm.group_length_max_bonus="$GROUP_LENGTH_MAX_BONUS"
    +algorithm.group_length_correct_threshold="$GROUP_LENGTH_CORRECT_THRESHOLD"
    +algorithm.group_length_bonus_warmup_steps="$GROUP_LENGTH_BONUS_WARMUP_STEPS"
    +algorithm.group_length_bonus_ramp_steps="$GROUP_LENGTH_BONUS_RAMP_STEPS"
  )
fi
if [[ -n "$MAX_CRITIC_CKPT_TO_KEEP" ]]; then
  CHECKPOINT_RETENTION_ARGS+=(trainer.max_critic_ckpt_to_keep="$MAX_CRITIC_CKPT_TO_KEEP")
fi

python -m verl.trainer.main_ppo \
  ray_kwargs.ray_init.num_cpus="$RAY_NUM_CPUS" \
  '+ray_kwargs.ray_init.runtime_env.env_vars.RAYON_NUM_THREADS="1"' \
  '+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"' \
  '+ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS="1"' \
  '+ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS="1"' \
  algorithm.adv_estimator="$ADV_ESTIMATOR" \
  ${ADVANTAGE_ARGS[@]+"${ADVANTAGE_ARGS[@]}"} \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.dataloader_num_workers=0 \
  data.max_prompt_length="$MAX_PROMPT_LENGTH" \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.shuffle=True \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
  actor_rollout_ref.actor.optim.lr_warmup_steps="$ACTOR_LR_WARMUP_STEPS" \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode="$LOSS_AGG_MODE" \
  actor_rollout_ref.actor.use_kl_loss="$ACTOR_USE_KL_LOSS" \
  actor_rollout_ref.actor.kl_loss_coef="$ACTOR_KL_LOSS_COEF" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE" \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.actor.fsdp_config.offload_policy="$ACTOR_OFFLOAD_POLICY" \
  actor_rollout_ref.actor.fsdp_config.param_offload="$ACTOR_PARAM_OFFLOAD" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$ACTOR_OPTIMIZER_OFFLOAD" \
  actor_rollout_ref.ref.strategy=fsdp2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.use_torch_compile=False \
  actor_rollout_ref.ref.fsdp_config.param_offload="$REF_PARAM_OFFLOAD" \
  actor_rollout_ref.ref.fsdp_config.offload_policy="$REF_OFFLOAD_POLICY" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP_SIZE" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
  actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens="$ROLLOUT_MAX_NUM_BATCHED_TOKENS" \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.val_kwargs.n="$VAL_ROLLOUT_N" \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  reward.custom_reward_function.path="$ROOT_DIR/rewards/science_reward.py" \
  reward.custom_reward_function.name="$REWARD_FUNCTION_NAME" \
  reward.reward_manager.name="$REWARD_MANAGER_NAME" \
  ${CRITIC_ARGS[@]+"${CRITIC_ARGS[@]}"} \
  trainer.logger="$TRAIN_LOGGERS" \
  trainer.project_name="$PROJECT_NAME" \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$DEVICE_COUNT" \
  trainer.nnodes=1 \
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
  ${CHECKPOINT_RETENTION_ARGS[@]+"${CHECKPOINT_RETENTION_ARGS[@]}"} \
  trainer.default_local_dir="$OUTPUT_DIR" \
  trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.total_epochs="$TOTAL_EPOCHS" \
  trainer.total_training_steps="$TOTAL_STEPS" \
  2>&1 | tee "$LOG_FILE"
