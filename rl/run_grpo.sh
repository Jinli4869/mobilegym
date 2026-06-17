#!/usr/bin/env bash
# Launch GRPO training of a Qwen3.5-VL GUI agent on MobileGym (verl 0.9 agent-loop).
#
# Prereqs (see rl/README.md):
#   1) MobileGym front-end running (nginx gateway for >8 parallel rollouts).
#   2) Env service:  python -m rl.env_server --env-url http://localhost:4180 --port 6800
#   3) Data:         python -m rl.prepare_data --env-url http://localhost:6800 --out data/mobilegym_train.parquet
#   4) Qwen3.5-VL-4B weights downloaded to $MODEL_PATH.
#
# This is an M2 skeleton: numbers (GPU count, batch, group size) are starting
# points to tune. Run from the mobilegym repo root so `rl.verl_agent_loop` imports.
set -euo pipefail

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
MODEL_PATH="${MODEL_PATH:-/models/Qwen3.5-VL-4B}"
ENV_URL="${ENV_URL:-http://localhost:6800}"
DATA="${DATA:-data/mobilegym_train.parquet}"
N_GPUS="${N_GPUS:-8}"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$DATA" \
  data.val_files="$DATA" \
  data.train_batch_size=16 \
  data.max_prompt_length=4096 \
  data.max_response_length=2048 \
  data.image_key=images \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.agent.default_agent_loop=mobile_gym_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=rl/configs/agent_loops.yaml \
  actor_rollout_ref.rollout.agent.num_workers=8 \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8 \
  +env.server_url="$ENV_URL" \
  +env.max_turns=8 \
  +env.eval_mode=grounded \
  +env.max_images=8 \
  algorithm.use_kl_in_reward=False \
  trainer.n_gpus_per_node="$N_GPUS" \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.project_name=mobilegym_rl \
  trainer.experiment_name=qwen3p5vl4b_grpo \
  trainer.logger='[console,tensorboard]' \
  "$@"
