#!/usr/bin/env bash
# Production GRPO online-RL of Qwen3.5-VL-4B on MobileGym — single node, 8x RTX 5090 (32GB, no NVLink).
#
# Why this differs from rl/run_grpo_smoke.sh (single-GPU, verified):
#   On ONE 80GB GPU the optimizer (fp32 Adam, ~72GB) had to be CPU-offloaded and
#   the 128GiB cgroup was the bottleneck. With 8 GPUs we use FSDP2 FULL_SHARD:
#   the whole 72.8GB training state is sharded -> ~9GB/GPU, so the optimizer
#   stays ON-GPU (no CPU offload, no foreach=false, no save_contents trimming,
#   no RAM-cgroup pressure). 4.5B fits 8x32GB very comfortably; the real
#   bottleneck is ROLLOUT throughput (browser env + multi-turn generation), so
#   scale env-service concurrency + rollout.n + num_workers, not the GPUs.
#
# Prereqs (start first; see rl/AGENTS.md):
#   npm run dev                                                 # browser sim :3000
#   python -m rl.env_server --env-url http://localhost:3000 --port 6800   # :6800
#   # Production data = ALL tasks (drop --limit), held-out val split:
#   python -m rl.prepare_data --env-url http://localhost:6800 --out data/mg_train.parquet
#   # (optionally make a separate val parquet, or reuse a slice)
#
# Launch:  bash rl/run_grpo_8x5090.sh
set -euo pipefail

export PYTHONPATH="$(pwd):$(pwd)/rl/vendor:${PYTHONPATH:-}"
export MOBILEGYM_ENV_URL="${ENV_URL:-http://localhost:6800}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

# --- 8x RTX 5090 (consumer Blackwell, NO NVLink) NCCL tuning -----------------
# FSDP comms go over PCIe. P2P over PCIe is flaky on consumer boards (ACS/IOMMU)
# and can HANG NCCL. If the first step hangs at all-gather, set P2P_DISABLE=1
# (routes via host shmem -- slower but reliable). Try with it UNSET first; if a
# hang occurs, uncomment. IB disabled (single node). No CPU-NVML allocator issue
# on full (non-MIG) cards, but keep the env harmless.
export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1          # <- uncomment if FSDP all-gather hangs
# export NCCL_P2P_LEVEL=PXB          # alternative: restrict P2P to same-switch
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

MODEL_PATH="${MODEL_PATH:-/aoss/prefix/model/Qwen3.5-4B}"   # original weights — never written
TRAIN_DATA="${TRAIN_DATA:-data/mg_train.parquet}"
VAL_DATA="${VAL_DATA:-data/mg_train.parquet}"               # set a real held-out split for prod
CKPT_DIR="${CKPT_DIR:-/aoss/prefix/ckpt/mobilegym/qwen3p5vl4b_grpo_prod}"   # persistent geesefs; original model weights (/aoss/prefix/model) untouched
NGPUS="${NGPUS:-8}"

# --- Throughput / quality knobs (tune these first) ---------------------------
TBS="${TBS:-64}"            # train_batch_size: prompts per step
GROUP_N="${GROUP_N:-8}"     # GRPO group size -> episodes/step = TBS*GROUP_N
MINI_BS="${MINI_BS:-64}"    # ppo_mini_batch_size (=TBS -> one update/step)
MICRO_BS="${MICRO_BS:-2}"   # per-GPU micro batch (raise if VRAM allows)
MAX_TURNS="${MAX_TURNS:-6}" # multi-turn budget per episode
GPU_UTIL="${GPU_UTIL:-0.55}"   # vLLM weights+KV+cudagraph share of each 32GB card; only gates rollout
                               # (vLLM sleeps in training). Aligned w/ canonical rl/train_8x5090.sh:
                               # 0.45 left too little KV for one max_model_len seq -> KV-init fail. Floor 0.50.
NUM_WORKERS="${NUM_WORKERS:-16}"  # agent-loop rollout concurrency (needs that many browser sessions)
LR="${LR:-1e-6}"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$TRAIN_DATA" \
  data.val_files="$VAL_DATA" \
  data.train_batch_size="$TBS" \
  data.max_prompt_length=4096 \
  data.max_response_length=8192 \
  data.image_key=images \
  data.return_raw_chat=True \
  data.dataloader_num_workers=8 \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.freeze_vision_tower=True \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BS" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.actor.fsdp_config.offload_policy=False \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="$GROUP_N" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_UTIL" \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.max_model_len=16384 \
  actor_rollout_ref.rollout.agent.default_agent_loop=mobile_gym_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=rl/configs/agent_loops.yaml \
  actor_rollout_ref.rollout.agent.num_workers="$NUM_WORKERS" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" \
  +env.server_url="$MOBILEGYM_ENV_URL" \
  +env.max_turns="$MAX_TURNS" \
  +env.eval_mode=grounded \
  +env.max_images="$MAX_TURNS" \
  algorithm.use_kl_in_reward=False \
  trainer.n_gpus_per_node="$NGPUS" \
  trainer.nnodes=1 \
  trainer.total_epochs="${EPOCHS:-5}" \
  trainer.save_freq="${SAVE_FREQ:-20}" \
  trainer.test_freq="${TEST_FREQ:-20}" \
  trainer.default_local_dir="$CKPT_DIR" \
  trainer.project_name=mobilegym_rl \
  trainer.experiment_name=qwen3p5vl4b_grpo_prod \
  trainer.logger='[console]' \
  "$@"

# --- Optional: enable KL-to-reference for stability (we have the VRAM) --------
#   append these flags (a sharded bf16 ref policy is created; +~1GB/GPU + a ref
#   forward/step). GRPO commonly trains stably without it; turn on if rewards
#   get noisy / policy collapses:
#     actor_rollout_ref.actor.use_kl_loss=True \
#     actor_rollout_ref.actor.kl_loss_coef=0.001 \
#     actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#     actor_rollout_ref.ref.fsdp_config.param_offload=True
