#!/usr/bin/env bash
# Single-GPU (MIG 3g.40gb) GRPO SMOKE for Qwen3.5-VL-4B on MobileGym.
# Goal: confirm the pipeline runs (vLLM init -> multi-turn rollout -> reward ->
# a GRPO optimizer step), NOT real throughput. Fits ~40GB via:
#   - LoRA (tiny optimizer state; ref = actor w/o adapter => no extra ref copy)
#   - colocated vLLM at low gpu_memory_utilization, enforce_eager (MIG-safe)
#   - tiny batch / group / turns / lengths
#
# Prereqs (start first):
#   npm run dev &                                              # :3000
#   PYTHONPATH=. python -m rl.env_server --env-url http://localhost:3000 --port 6800 &
#   PYTHONPATH=. python -m rl.prepare_data --env-url http://localhost:6800 --out data/mg_smoke.parquet --limit 4
set -euo pipefail

export PYTHONPATH="$(pwd):$(pwd)/rl/vendor:${PYTHONPATH:-}"
export MOBILEGYM_ENV_URL="${ENV_URL:-http://localhost:6800}"   # agent-loop fallback
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
# MIG slice: NVML queries are restricted -> PyTorch CUDA allocator asserts
# (NVML_SUCCESS == r, CUDACachingAllocator.cpp). Disable NVML-based checks +
# expandable_segments so the FSDP<->vLLM weight sync works on MIG.
export PYTORCH_NVML_BASED_CUDA_CHECK=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
# This container is a cgroup-v2 slice with memory.max=128GiB on a 2TB host.
# ~123GiB of memory.current is reclaimable page cache (from reading the model
# weights), which Ray's memory monitor wrongly counts as "used" -> it kills the
# worker at 0.95*128GiB before training even starts. The kernel reclaims that
# cache automatically under pressure, so disable Ray's preemptive OOM killer
# (the documented switch). Our real anon footprint stays well under 128GiB.
export RAY_memory_monitor_refresh_ms=0
MODEL_PATH="${MODEL_PATH:-/aoss/prefix/model/Qwen3.5-4B}"
DATA="${DATA:-data/mg_smoke.parquet}"
CKPT_DIR="${CKPT_DIR:-/aoss/prefix/ckpt/mobilegym/qwen3p5vl4b_grpo_smoke}"   # persistent geesefs; original model weights (/aoss/prefix/model) untouched
# wandb (project=mobilegym_rl). WANDB=0 -> console only; WANDB_MODE=offline if no internet/login.
WANDB="${WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-online}"
LOGGER='[console]'; [ "$WANDB" = 1 ] && LOGGER='[console,wandb]'

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$DATA" \
  data.val_files="$DATA" \
  data.train_batch_size=2 \
  data.max_prompt_length=4096 \
  data.max_response_length=3072 \
  data.image_key=images \
  data.return_raw_chat=True \
  data.dataloader_num_workers=0 \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.actor.freeze_vision_tower=True \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.optim.lr=1e-5 \
  actor_rollout_ref.actor.optim.override_optimizer_config='{foreach:false}' \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.offload_policy=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.checkpoint.save_contents='[model,extra]' \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.max_model_len=8192 \
  actor_rollout_ref.rollout.agent.default_agent_loop=mobile_gym_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=rl/configs/agent_loops.yaml \
  actor_rollout_ref.rollout.agent.num_workers=2 \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=2 \
  +env.server_url="$MOBILEGYM_ENV_URL" \
  +env.max_turns=2 \
  +env.eval_mode=grounded \
  +env.max_images=2 \
  algorithm.use_kl_in_reward=False \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.save_freq=1 \
  trainer.test_freq=-1 \
  trainer.default_local_dir="$CKPT_DIR" \
  trainer.project_name=mobilegym_rl \
  trainer.experiment_name=qwen3p5vl4b_grpo_smoke \
  trainer.logger="$LOGGER" \
  "$@"
