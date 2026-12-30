#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR:${PYTHONPATH:-}"
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=62000-62050
export HCCL_NPU_SOCKET_PORT_RANGE=63000-63050
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export TRANSFORMERS_VERBOSITY=error
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-1}
export SCIENCEWORLD_CHUNKED_ENTROPY=1 SCIENCEWORLD_CHUNKED_LOGPROBS=1 SCIENCEWORLD_ENTROPY_CHUNK_SIZE=256
export SCIENCEWORLD_CACHE_IPC_SUPPORT=1
export PYTHONPATH="$ROOT_DIR/patches/scienceworld_runtime:$PYTHONPATH"
export RAY_NUM_CPUS=48
OPTIMIZER_OFFLOAD=True
ACTIVATION_OFFLOAD=True
REF_PARAM_OFFLOAD=True
PPO_MINI_BATCH_SIZE=8
ROLLOUT_N=4
MAX_PROMPT_LENGTH=2048
MAX_RESPONSE_LENGTH=14336
AGENT_WORKERS=8
TOTAL_EPOCHS=1
TEST_FREQ=25
VAL_ONLY=False
case "${1:-world}" in
  world)
    EXPERIMENT_NAME=scienceworld-grpo
    MODEL_PATH=${MODEL_PATH:-$ROOT_DIR/checkpoints/scienceworld-sft/global_step_20/merged_hf}
    TRAIN_FILE="$ROOT_DIR/data/processed/scienceworld_easy_full/train.parquet"
    VAL_FILE="$ROOT_DIR/data/processed/scienceworld_easy_full/dev_monitor.parquet"
    TRAIN_BATCH_SIZE=8
    TOTAL_STEPS=449
    SAVE_FREQ=25
    MAX_CKPT_TO_KEEP=3
    AGENT_LOOP_CONFIG="$ROOT_DIR/configs/world.yaml"
    FILTER=True
    MEMORY=0.45
    FAMILY=auto
    SHUFFLE=True
    DEFAULT_LOOP=scienceworld_agent
    EXTRA_ARGS=()
    ;;
  joint)
    EXPERIMENT_NAME=joint-grpo
    MODEL_PATH=${MODEL_PATH:-$ROOT_DIR/models/Qwen3.5-4B-joint-base}
    if [[ ! -f "$MODEL_PATH/config.json" ]]; then
      echo "Run python scripts/prepare_joint_base.py before joint training." >&2
      exit 2
    fi
    TRAIN_FILE="$ROOT_DIR/data/processed/mixed_expert_budget_v1/train.parquet"
    VAL_FILE="$ROOT_DIR/data/processed/mixed_expert_budget_v1/monitor.parquet"
    TRAIN_BATCH_SIZE=32
    TOTAL_STEPS=509
    SAVE_FREQ=50
    MAX_CKPT_TO_KEEP=2
    AGENT_LOOP_CONFIG="$ROOT_DIR/configs/joint.yaml"
    FILTER=False
    AGENT_WORKERS=4
    MEMORY=0.4
    FAMILY=qwen35
    SHUFFLE=False
    DEFAULT_LOOP=ske_opd
    export FUSION_RL_AUDIT_DIR="$ROOT_DIR/logs/joint-audit"
    EXTRA_ARGS=(data.seed=20261019 actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.ref.fsdp_config.fsdp_size=8 reward.num_workers=2 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean actor_rollout_ref.actor.optim.lr_scheduler_type=constant)
    ;;
  *) echo "Expected world or joint" >&2; exit 2 ;;
esac
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/checkpoints/$EXPERIMENT_NAME}
LOG_FILE=${LOG_FILE:-$ROOT_DIR/logs/$EXPERIMENT_NAME.log}
test -f "$TRAIN_FILE"
test -f "$VAL_FILE"
mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG_FILE")"

python -m verl.trainer.main_ppo \
  ray_kwargs.ray_init.num_cpus="${RAY_NUM_CPUS:-64}" \
  +ray_kwargs.ray_init.runtime_env.env_vars='{OMP_NUM_THREADS:"1",MKL_NUM_THREADS:"1",OPENBLAS_NUM_THREADS:"1",NUMEXPR_NUM_THREADS:"1",RAYON_NUM_THREADS:"1",TOKENIZERS_PARALLELISM:"false"}' \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILE" \
  data.val_files="$VAL_FILE" \
  data.train_batch_size="$TRAIN_BATCH_SIZE" \
  data.dataloader_num_workers=0 \
  data.max_prompt_length="$MAX_PROMPT_LENGTH" \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts="$FILTER" \
  data.truncation=error \
  data.shuffle="$SHUFFLE" \
  data.continuous_token.enable=True \
  data.continuous_token.model_family="$FAMILY" \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.enable_activation_offload="$ACTIVATION_OFFLOAD" \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.clip_ratio_high=0.2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.actor.fsdp_config.offload_policy=False \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPTIMIZER_OFFLOAD" \
  actor_rollout_ref.ref.strategy=fsdp2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.use_torch_compile=False \
  actor_rollout_ref.ref.fsdp_config.param_offload="$REF_PARAM_OFFLOAD" \
  actor_rollout_ref.ref.fsdp_config.offload_policy=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.temperature=0.8 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
  actor_rollout_ref.rollout.gpu_memory_utilization="$MEMORY" \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.agent.num_workers="$AGENT_WORKERS" \
  actor_rollout_ref.rollout.agent.default_agent_loop="$DEFAULT_LOOP" \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_LOOP_CONFIG" \
  trainer.logger='["console"]' \
  trainer.project_name=science-qwen35-4b \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.resume_mode="${RESUME_MODE:-disable}" \
  trainer.resume_from_path="${RESUME_FROM_PATH:-null}" \
  trainer.default_local_dir="$OUTPUT_DIR" \
  trainer.val_before_train="${VAL_BEFORE_TRAIN:-True}" \
  trainer.val_only="$VAL_ONLY" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.max_actor_ckpt_to_keep="$MAX_CKPT_TO_KEEP" \
  trainer.total_epochs="$TOTAL_EPOCHS" \
  trainer.total_training_steps="$TOTAL_STEPS" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  2>&1 | tee "$LOG_FILE"
