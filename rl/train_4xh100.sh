#!/bin/bash
# =============================================================================
# MobileGym online GRPO — Qwen3.5-VL-4B — single node, 4x H100 80GB (NVLink)
# Derived from rl/train_2xh100.sh (CONFIRMED working: 2xH100 ran a full production-
# config stretch clean). Scaled to 4 GPUs. The 4-way numbers come from the 2xH100 run
# + sharding math; the dev box only has 2 H100s, so the 4-GPU path itself has NOT been
# hardware-tested — run `SMOKE=1 bash rl/train_4xh100.sh` first on a real 4xH100 node.
#
# vs 2xH100: 4-way FSDP2 halves resident training state to ~18GB/GPU (vs 36GB), removing
# most of the colocate memory pressure -> GPU_UTIL raised 0.30->0.45 (bigger KV), and 4
# vLLM rollout replicas (vs 2) roughly double rollout throughput (the real bottleneck).
# MICRO stays 1 (training-step logits peak is per-GPU, independent of GPU count).
# The expandable_segments wake/sleep fix is retained.
#
#   bash rl/train_4xh100.sh                      # production 4xH100 run
#   SMOKE=1 bash rl/train_4xh100.sh              # fast startup test (16 tasks, tiny batch)
# =============================================================================
set -euo pipefail

# ---- micromamba: activate the `verl` env ----
export MAMBA_ROOT_PREFIX="/data/250010095/micromamba_root"
/data/250010095/micromamba shell hook --shell=bash > ~/.micromamba.sh
source ~/.micromamba.sh
micromamba activate verl

export PATH=/root/.nvm/versions/node/v24.16.0/bin:$PATH
PROJ=/data/250010095/project/mobilegym
cd "$PROJ"
export PYTHONPATH="$PROJ:$PROJ/rl/vendor:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1   # else verl's step-metrics stdout is block-buffered when redirected to a file

# =============================== KNOBS =======================================
NGPUS="${NGPUS:-4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
MODEL_PATH="${MODEL_PATH:-/aoss/prefix/model/Qwen3.5-4B}"     # original weights — never written

# ---- SMOKE: fast startup test (small data, tiny batch, few turns) ----
# TBS must be divisible by NGPUS (=4) -> smoke TBS=4 (not 2 as on 2xH100).
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  TBS="${TBS:-4}"; GROUP_N="${GROUP_N:-4}"; MINI_BS="${MINI_BS:-4}"; MICRO_BS="${MICRO_BS:-1}"
  MAX_TURNS="${MAX_TURNS:-4}"; NUM_WORKERS="${NUM_WORKERS:-8}"; EPOCHS="${EPOCHS:-1}"
  DATA_LIMIT="${DATA_LIMIT:-16}"; TRAIN_DATA="${TRAIN_DATA:-data/mg_4xh100_smoke.parquet}"
  EXP_NAME="${EXP_NAME:-qwen3p5vl4b_grpo_4xh100_smoke}"
else
  # MICRO=1: training-step logits peak (vocab~248k x MICRO x padded-seqlen) is PER-GPU and
  # independent of GPU count (~25GB transient at MICRO=1 on H100). 4-way FSDP leaves ~18GB resident,
  # so MICRO=1 peaks ~43GB allocated (lots of headroom); MICRO=2 would ~double the logits to ~50GB
  # -> ~68GB allocated + frag could top 80GB. Keep MICRO=1; raise only after a measured run.
  TBS="${TBS:-16}"; GROUP_N="${GROUP_N:-8}"; MINI_BS="${MINI_BS:-16}"; MICRO_BS="${MICRO_BS:-1}"
  MAX_TURNS="${MAX_TURNS:-6}"; EPOCHS="${EPOCHS:-5}"
  # NUM_WORKERS = number of AgentLoopWorker Ray actors that SHARD the batch; it does NOT bound browser
  # concurrency. verl runs each actor's whole chunk concurrently (asyncio.gather), so concurrent /reset
  # = TBS*GROUP_N (the full step's episodes, =128 here) regardless of NUM_WORKERS or GPU count. That
  # burst saturates the SINGLE vite-dev env-service (page cold-load > env 60s timeout -> /reset 500 ->
  # job dies). Confirmed on 2xH100. More GPUs speed up GENERATION but the reset burst is unchanged.
  # The real cap must live IN THE ENV-SERVICE (concurrency semaphore / browser pool) + a raised
  # rl/client.py timeout. Until that exists, a full 128-ep/step rollout is NOT reliable.
  NUM_WORKERS="${NUM_WORKERS:-8}"
  DATA_LIMIT="${DATA_LIMIT:-}"; TRAIN_DATA="${TRAIN_DATA:-data/mg_train.parquet}"
  EXP_NAME="${EXP_NAME:-qwen3p5vl4b_grpo_4xh100}"
fi
# batch divisibility (verified): (TBS*N)%NGPUS==0 and (MINI*N/NGPUS)%MICRO==0
#   prod: 16*8=128 %4=0 ; 16*8/4=32 %1=0 .  smoke: 4*4=16 %4=0 ; 4*4/4=4 %1=0 .
VAL_DATA="${VAL_DATA:-$TRAIN_DATA}"
CKPT_DIR="${CKPT_DIR:-/aoss/prefix/ckpt/mobilegym/$EXP_NAME}"   # persistent geesefs; original model weights (/aoss/prefix/model) untouched

# lengths (same as 2xH100 / 5090)
MAX_PROMPT="${MAX_PROMPT:-4096}"
MAX_RESP="${MAX_RESP:-12288}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"

# vLLM colocated (TP=1 -> verl auto-creates NGPUS engine replicas, one/GPU).
# Colocate sleep/wake is the hard part (diagnosed + CONFIRMED on train_2xh100.sh). The robust fix is
# FSDP CPU offload (offload_policy=True below): optimizer/params live on CPU, so the actor's GPU
# footprint stays low and vLLM's wake fits. expandable_segments is intentionally NOT used -- it
# conflicts with vLLM's own CuMem allocator and OOMs vLLM wake_up() under a long rollout (proven on
# 2xH100). 4-way sharding already leaves only ~18GB resident if kept on-GPU, so with offload there is
# ample room; 0.45 (=36GB vLLM, KV ~25GB) is safe and can rise toward ~0.55 for more KV (rollout is the
# throughput bottleneck). The training step runs with vLLM ASLEEP, so GPU_UTIL does not gate it.
GPU_UTIL="${GPU_UTIL:-0.45}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"    # bound Mamba/GatedDeltaNet state-cache blocks (>=NUM_WORKERS)

LR="${LR:-1e-6}"
USE_KL="${USE_KL:-0}"
KL_COEF="${KL_COEF:-0.001}"
EVAL_MODE="${EVAL_MODE:-grounded}"
SAVE_FREQ="${SAVE_FREQ:-20}"
TEST_FREQ="${TEST_FREQ:--1}"                    # periodic validation every N steps; -1 = no periodic val
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"   # baseline val at step 0; also exercises the val rollout (/reset) path
VAL_AFTER_TRAIN="${VAL_AFTER_TRAIN:-True}"     # run ONE validation at the final training step (post-train effect)
# verl only validates when trainer.test_freq>0; in that case `is_last_step` ALWAYS fires a final val
# regardless of the modulo (ray_trainer.py:1686). So to get a post-train val WITHOUT any mid-run vals,
# set a sentinel larger than any reachable step count. A real positive TEST_FREQ (periodic) is respected as-is.
EFFECTIVE_TEST_FREQ="$TEST_FREQ"
if [ "$VAL_AFTER_TRAIN" = "True" ] && [ "$TEST_FREQ" -le 0 ]; then EFFECTIVE_TEST_FREQ=1000000000; fi

# ---- resume: auto = continue from the latest global_step_* in CKPT_DIR (else train from scratch);
# disable = always fresh. verl reads CKPT_DIR/latest_checkpointed_iteration.txt, restores actor+optimizer,
# sets global_steps to that step, and keeps logging into the SAME tensorboard_log/<proj>/<exp> dir, so the
# new events file continues the curve from step N+1 (do NOT set TENSORBOARD_DIR or it flattens all exps).
# NOTE: the FSDP2 checkpoint is world_size-sharded -> resume on the SAME NGPUS it was saved with.
RESUME="${RESUME:-auto}"

# ---- wandb (project=mobilegym_rl). DEFAULT offline so the test never blocks on egress. ----
WANDB="${WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-60}"
[ -n "${WANDB_ENTITY:-}" ] && export WANDB_ENTITY
TB="${TB:-1}"
LOGGERS="console"
[ "$TB" = 1 ]    && LOGGERS="$LOGGERS,tensorboard"
[ "$WANDB" = 1 ] && LOGGERS="$LOGGERS,wandb"
LOGGER="[$LOGGERS]"

# orchestration toggles
START_SERVICES="${START_SERVICES:-1}"
REUSE_CSS="${REUSE_CSS:-1}"
ENV_PORT="${ENV_PORT:-6800}"
VITE_PORT="${VITE_PORT:-3000}"
export MOBILEGYM_ENV_URL="http://localhost:${ENV_PORT}"
export VLLM_USE_V1=1
# Do NOT default PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True. It helps the FSDP actor return
# reserved memory, but it CONFLICTS with vLLM's CuMemAllocator sleep/wake (vLLM toggles it off around
# its own cuMem ops) and OOMs vLLM wake_up() at cumem_allocator.cpp:139 under a long rollout (proven on
# 2xH100). We keep the actor's GPU footprint low via FSDP CPU offload (offload_policy=True below).
[ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && export PYTORCH_CUDA_ALLOC_CONF
# Ray counts reclaimable page cache as "used" and can prematurely OOM-kill workers near the cgroup
# limit; with FSDP CPU offload the optimizer (~54GB) also lives in RAM -> disable Ray's OOM monitor and
# let the kernel reclaim page cache.
export RAY_memory_monitor_refresh_ms="${RAY_memory_monitor_refresh_ms:-0}"

# ---- proxy: this image pre-sets http_proxy(=mihomo) but NO no_proxy -> headless Chromium routes
# localhost through it -> /reset 500. mihomo is already running (user-managed via tmux), so we only
# PIN no_proxy below; USE_PROXY=1 would (re)start mihomo too. Browser is also immune via --no-proxy-server.
USE_PROXY="${USE_PROXY:-0}"
PROXY_PORT="${PROXY_PORT:-11110}"
MIHOMO_DIR="${MIHOMO_DIR:-$HOME/jinli/mihomo}"
MIHOMO_BIN="${MIHOMO_BIN:-mihomo-linux-amd64-v3-alpha-27a3ca6}"
MIHOMO_CONF="${MIHOMO_CONF:-sufe}"
PROXY_TMUX="${PROXY_TMUX:-mg_proxy}"

# ---- NCCL (H100 has NVLink; keep IB off, no P2P workaround needed) ----
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
[ "${NCCL_P2P_DISABLE:-}" = "1" ] && export NCCL_P2P_DISABLE=1

# ============================ SERVICE STARTUP ================================
STARTED_VITE=0; STARTED_ENV=0; SWAPPED_TW=0; STARTED_PROXY=0
cleanup() {
  set +e
  [ "$SWAPPED_TW" = 1 ] && [ -e node_modules/.bin/tailwindcss.real ] && \
    { rm -f node_modules/.bin/tailwindcss; mv node_modules/.bin/tailwindcss.real node_modules/.bin/tailwindcss; echo "[cleanup] restored tailwindcss"; }
  [ "$STARTED_ENV" = 1 ]  && [ -n "${ENV_PID:-}" ]  && kill "$ENV_PID"  2>/dev/null && echo "[cleanup] stopped env-service"
  [ "$STARTED_VITE" = 1 ] && [ -n "${VITE_PID:-}" ] && kill "$VITE_PID" 2>/dev/null && echo "[cleanup] stopped vite"
  [ "$STARTED_PROXY" = 1 ] && tmux kill-session -t "$PROXY_TMUX" 2>/dev/null && echo "[cleanup] stopped proxy"
}
trap cleanup EXIT

# ---- ALWAYS pin no_proxy (CIDR-free) so localhost + node IPs bypass the inherited proxy ----
_NP="localhost,127.0.0.1,::1,$(hostname 2>/dev/null),$(hostname -I 2>/dev/null | tr ' ' ',' | sed 's/,*$//')"
export no_proxy="$_NP" NO_PROXY="$_NP"
echo "[proxy] no_proxy pinned (CIDR-free): $_NP"

if [ "$USE_PROXY" = 1 ]; then
  _up=0
  if (exec 3<>"/dev/tcp/127.0.0.1/${PROXY_PORT}") 2>/dev/null; then _up=1; fi
  if [ "$_up" = 0 ] && command -v tmux >/dev/null && [ -x "$MIHOMO_DIR/$MIHOMO_BIN" ]; then
    tmux kill-session -t "$PROXY_TMUX" 2>/dev/null || true
    if tmux new-session -d -s "$PROXY_TMUX" "cd '$MIHOMO_DIR' && exec ./$MIHOMO_BIN -d '$MIHOMO_CONF'"; then
      STARTED_PROXY=1
      for _i in $(seq 1 20); do sleep 1; if (exec 3<>"/dev/tcp/127.0.0.1/${PROXY_PORT}") 2>/dev/null; then _up=1; break; fi; done
    fi
  fi
  if [ "$_up" = 1 ]; then
    export http_proxy="http://127.0.0.1:${PROXY_PORT}" https_proxy="http://127.0.0.1:${PROXY_PORT}"
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
    echo "[proxy] mihomo up on :${PROXY_PORT}"
  fi
fi

wait_http() { local url=$1 want=$2 n=${3:-120} i; for ((i=1;i<=n;i++)); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$url" 2>/dev/null)" = "$want" ] && return 0; sleep 3; done; return 1; }

if [ "$START_SERVICES" = 1 ]; then
  if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://localhost:${VITE_PORT}/ 2>/dev/null)" != "200" ]; then
    if [ "$REUSE_CSS" = 1 ] && [ -f index.css ] && [ ! -e node_modules/.bin/tailwindcss.real ]; then
      mv node_modules/.bin/tailwindcss node_modules/.bin/tailwindcss.real
      printf '#!/bin/sh\nfor a in "$@"; do case "$a" in --watch*) exec sleep infinity;; esac; done\nexit 0\n' > node_modules/.bin/tailwindcss
      chmod +x node_modules/.bin/tailwindcss; SWAPPED_TW=1
      echo "[svc] REUSE_CSS: tailwind rebuild skipped (reusing index.css)"
    fi
    echo "[svc] starting vite on :${VITE_PORT} ..."
    nohup npm run dev > /tmp/vite.log 2>&1 & VITE_PID=$!; STARTED_VITE=1
    wait_http "http://localhost:${VITE_PORT}/" 200 200 || { echo "ERROR: vite not ready (see /tmp/vite.log)"; exit 1; }
    echo "[svc] vite ready"
  fi
  if ! curl -s --max-time 3 http://localhost:${ENV_PORT}/health 2>/dev/null | grep -q ok; then
    echo "[svc] starting env-service on :${ENV_PORT} ..."
    nohup python -m rl.env_server --env-url http://localhost:${VITE_PORT} --port ${ENV_PORT} > /tmp/env_server.log 2>&1 & ENV_PID=$!; STARTED_ENV=1
    for i in $(seq 1 60); do curl -s --max-time 3 http://localhost:${ENV_PORT}/health 2>/dev/null | grep -q ok && break; sleep 1; done
    curl -s --max-time 3 http://localhost:${ENV_PORT}/health 2>/dev/null | grep -q ok || { echo "ERROR: env-service not ready (see /tmp/env_server.log)"; exit 1; }
    echo "[svc] env-service ready"
  fi
fi

# ============================== DATA PREP ====================================
if [ ! -f "$TRAIN_DATA" ]; then
  echo "[data] building $TRAIN_DATA (limit=${DATA_LIMIT:-all}) ..."
  python -m rl.prepare_data --env-url "$MOBILEGYM_ENV_URL" --out "$TRAIN_DATA" ${DATA_LIMIT:+--limit "$DATA_LIMIT"}
fi

# ============================== TRAIN ========================================
KL_ARGS=()
if [ "$USE_KL" = 1 ]; then
  KL_ARGS=( actor_rollout_ref.actor.use_kl_loss=True
            actor_rollout_ref.actor.kl_loss_coef="$KL_COEF"
            actor_rollout_ref.actor.kl_loss_type=low_var_kl )
else
  KL_ARGS=( actor_rollout_ref.actor.use_kl_loss=False )
fi

_LATEST_ITER_FILE="$CKPT_DIR/latest_checkpointed_iteration.txt"
if [ "$RESUME" != "disable" ] && [ -f "$_LATEST_ITER_FILE" ]; then
  echo "[resume] RESUME=$RESUME -> continue from $CKPT_DIR (latest global_step=$(cat "$_LATEST_ITER_FILE")); tensorboard appends to tensorboard_log/mobilegym_rl/$EXP_NAME"
else
  echo "[resume] RESUME=$RESUME -> training from scratch (no checkpoint under $CKPT_DIR)"
fi
echo "[train] SMOKE=$SMOKE NGPUS=$NGPUS TBS=$TBS N=$GROUP_N (=$((TBS*GROUP_N)) ep/step) MICRO=$MICRO_BS turns=$MAX_TURNS data=$TRAIN_DATA val_before=$VAL_BEFORE_TRAIN val_after=$VAL_AFTER_TRAIN test_freq=$EFFECTIVE_TEST_FREQ ckpt=$CKPT_DIR"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$TRAIN_DATA" \
  data.val_files="$VAL_DATA" \
  data.train_batch_size="$TBS" \
  data.max_prompt_length="$MAX_PROMPT" \
  data.max_response_length="$MAX_RESP" \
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
  "${KL_ARGS[@]}" \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.actor.fsdp_config.offload_policy=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="$GROUP_N" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_UTIL" \
  actor_rollout_ref.rollout.max_num_seqs="$MAX_NUM_SEQS" \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.agent.default_agent_loop=mobile_gym_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=rl/configs/agent_loops.yaml \
  actor_rollout_ref.rollout.agent.num_workers="$NUM_WORKERS" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" \
  +env.server_url="$MOBILEGYM_ENV_URL" \
  +env.max_turns="$MAX_TURNS" \
  +env.eval_mode="$EVAL_MODE" \
  +env.max_images="$MAX_TURNS" \
  algorithm.use_kl_in_reward=False \
  trainer.n_gpus_per_node="$NGPUS" \
  trainer.nnodes=1 \
  trainer.total_epochs="$EPOCHS" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$EFFECTIVE_TEST_FREQ" \
  trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.resume_mode="$RESUME" \
  trainer.default_local_dir="$CKPT_DIR" \
  trainer.project_name=mobilegym_rl \
  trainer.experiment_name="$EXP_NAME" \
  trainer.logger="$LOGGER" \
  "$@"
