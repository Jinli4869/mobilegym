#!/bin/bash
# =============================================================================
# MobileGym online GRPO — Qwen3.5-VL-4B — single node, 8x RTX 5090 (32GB, no NVLink)
# One-shot orchestrator: activate env -> start browser sim + env-service ->
# prepare data -> launch verl 8-GPU FSDP2 GRPO training. Cleans up on exit.
#
# Usage (after the image is initialized):
#     bash rl/train_8x5090.sh
# Override any knob via env vars, e.g.:
#     TBS=32 MAX_TURNS=8 USE_KL=1 bash rl/train_8x5090.sh
#
# Config was verified against the verl 0.9 source (batch divisibility, colocated
# vLLM 8-replica placement, FSDP2 wrap of the Qwen3.5 hybrid arch). See the
# "PARAMETER GUIDE" at the bottom and rl/AGENTS.md.
# =============================================================================
set -euo pipefail

# ---- micromamba: activate the `verl` env (same pattern as acp_train_ipfm.sh) ----
export MAMBA_ROOT_PREFIX="/data/250010095/micromamba_root"
/data/250010095/micromamba shell hook --shell=bash > ~/.micromamba.sh
source ~/.micromamba.sh
micromamba activate verl

# ---- node on PATH (only needed to start the vite browser sim) ----
export PATH=/root/.nvm/versions/node/v24.16.0/bin:$PATH

PROJ=/data/250010095/project/mobilegym
cd "$PROJ"
export PYTHONPATH="$PROJ:$PROJ/rl/vendor:${PYTHONPATH:-}"   # rl/vendor = pure-torch flash_attn shim

# =============================== KNOBS =======================================
NGPUS="${NGPUS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MODEL_PATH="${MODEL_PATH:-/aoss/prefix/model/Qwen3.5-4B}"     # original weights — never written
TRAIN_DATA="${TRAIN_DATA:-data/mg_train.parquet}"
VAL_DATA="${VAL_DATA:-$TRAIN_DATA}"                            # split off a real val set for prod
CKPT_DIR="${CKPT_DIR:-/aoss/prefix/ckpt/mobilegym/qwen3p5vl4b_grpo_prod}"   # persistent geesefs; original model weights (/aoss/prefix/model) untouched

# rollout / batch (verified divisible: (TBS*N)%NGPUS==0 and (MINI*N/NGPUS)%MICRO==0)
TBS="${TBS:-64}"             # train_batch_size = prompts/step
GROUP_N="${GROUP_N:-8}"      # GRPO group size  -> episodes/step = TBS*GROUP_N (=512)
MINI_BS="${MINI_BS:-64}"     # ppo_mini_batch_size (prompts; =TBS -> 1 update/step)
MICRO_BS="${MICRO_BS:-2}"    # per-GPU micro batch (grad-accum = MINI*N/NGPUS/MICRO = 32)
MAX_TURNS="${MAX_TURNS:-6}"  # multi-turn budget / episode

# lengths (max_response sized for MAX_TURNS turns incl. per-turn screenshot tokens)
MAX_PROMPT="${MAX_PROMPT:-4096}"
MAX_RESP="${MAX_RESP:-12288}"        # 8192 truncates 6-turn VL episodes; 12288 is safe
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"   # >= MAX_PROMPT+MAX_RESP + headroom

# vLLM colocated (TP=1 -> verl auto-creates NGPUS data-parallel engine replicas)
GPU_UTIL="${GPU_UTIL:-0.55}"          # vLLM weights+KV+cudagraph share of each 32GB card (awake only
                                      # during rollout). 0.45 FAILED vLLM KV-init: left 0.72GiB KV <
                                      # 0.73 needed by one max_model_len seq. 0.55 -> ~3.9GiB KV (ample
                                      # for 16-way rollout). Floor 0.50; 0.60 also verified-safe.
NUM_WORKERS="${NUM_WORKERS:-16}"      # agent-loop rollout concurrency (needs that many browser sessions)
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"    # vLLM max concurrent decode seqs. verl default 1024 FAILS this hybrid
                                      # model: GatedDeltaNet/Mamba needs 1 state block/seq, only ~239 fit at
                                      # GPU_UTIL=0.55 -> CUDA-graph capture aborts. Keep >=NUM_WORKERS, <~239.

LR="${LR:-1e-6}"
USE_KL="${USE_KL:-0}"                 # 1 = KL-to-ref penalty (recommended for stability; +~1GB/GPU ref)
KL_COEF="${KL_COEF:-0.001}"
EVAL_MODE="${EVAL_MODE:-grounded}"
EPOCHS="${EPOCHS:-5}"
SAVE_FREQ="${SAVE_FREQ:-20}"
TEST_FREQ="${TEST_FREQ:--1}"          # -1 = no periodic val (val_before_train still runs)
EXP_NAME="${EXP_NAME:-qwen3p5vl4b_grpo_prod}"

# ---- wandb (project = trainer.project_name = mobilegym_rl) ----
WANDB="${WANDB:-1}"                          # 1 = log to wandb, 0 = console only
# DEFAULT offline: this ACP/5090 box has NO internet egress. online wandb.init() (in verl fit() ->
# Tracking.__init__, BEFORE any rollout) can't reach api.wandb.ai -> stalls the whole run, then dies with
# `CommError: Run initialization has timed out after 90.0 sec` (observed: GPU idle, 0 env resets, job fails).
# offline writes ./wandb locally with full metrics, no network; push later from a networked box:
#     wandb sync ./wandb/offline-run-*
export WANDB_MODE="${WANDB_MODE:-online}"   # set WANDB_MODE=online ONLY where api.wandb.ai is reachable
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-60}"  # fail fast (not 26min) if online is forced w/o network
[ -n "${WANDB_ENTITY:-}" ] && export WANDB_ENTITY   # optional team/org
# local TensorBoard (writes ./tensorboard_log/<project>/<exp>, NO internet) -> live dashboard:
#   micromamba run -n verl tensorboard --logdir tensorboard_log/mobilegym_rl --port 6006 --bind_all
TB="${TB:-1}"                                # 1 = also log to local tensorboard (recommended on no-internet box)
LOGGERS="console"
[ "$TB" = 1 ]    && LOGGERS="$LOGGERS,tensorboard"
[ "$WANDB" = 1 ] && LOGGERS="$LOGGERS,wandb"
LOGGER="[$LOGGERS]"

# orchestration toggles
START_SERVICES="${START_SERVICES:-1}" # 0 if you already run vite+env-service yourself
REUSE_CSS="${REUSE_CSS:-1}"           # 1 = skip tailwind rebuild (OOMs in 128GiB cgroup), reuse index.css
ENV_PORT="${ENV_PORT:-6800}"
VITE_PORT="${VITE_PORT:-3000}"
export MOBILEGYM_ENV_URL="http://localhost:${ENV_PORT}"
export VLLM_USE_V1=1

# ---- proxy hygiene + outbound proxy (mihomo/clash) ----
# Replicates the env that made /reset SUCCEED in the manual test: start mihomo, point http_proxy at
# the LOCAL mihomo (127.0.0.1:PROXY_PORT) overriding the image's inherited external proxy, and pin
# no_proxy=localhost+node-IPs so Ray/vLLM/env-service internal HTTP bypasses it. env-service inherits
# this env (started after this block) so its headless Chromium sees the same known-good config.
# Default ON now that mihomo VPN egress works. USE_PROXY=0 to skip (only sets no_proxy).
USE_PROXY="${USE_PROXY:-1}"
PROXY_PORT="${PROXY_PORT:-11110}"                       # mihomo mixed-port (from sufe/config.yaml)
MIHOMO_DIR="${MIHOMO_DIR:-$HOME/jinli/mihomo}"
MIHOMO_BIN="${MIHOMO_BIN:-mihomo-linux-amd64-v3-alpha-27a3ca6}"
MIHOMO_CONF="${MIHOMO_CONF:-sufe}"                      # -d <dir> config dir (relative to MIHOMO_DIR)
PROXY_TMUX="${PROXY_TMUX:-mg_proxy}"

# ---- NCCL for 8x consumer Blackwell (NO NVLink; FSDP all-gather over PCIe) ----
export NCCL_IB_DISABLE=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# If the FIRST training step HANGS at all-gather (consumer-board P2P/ACS issue),
# re-run with: NCCL_P2P_DISABLE=1 bash rl/train_8x5090.sh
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

# ---- ALWAYS: pin no_proxy so localhost + this node's IPs bypass any (inherited) proxy ----
# Protects Ray / 8x vLLM HTTP / env-service internal traffic from the image's pre-set http_proxy.
# NO CIDR entries: headless Chromium's no_proxy parser can REJECT a list that contains CIDRs and
# then proxy EVERYTHING (incl. localhost) -> /reset 500. The manual test that SUCCEEDED used exactly
# this CIDR-free form. Exact node-IPs ($(hostname -I)) still cover the vLLM HTTP servers for httpx.
_NP="localhost,127.0.0.1,::1,$(hostname 2>/dev/null),$(hostname -I 2>/dev/null | tr ' ' ',' | sed 's/,*$//')"
export no_proxy="$_NP" NO_PROXY="$_NP"
echo "[proxy] no_proxy pinned (CIDR-free): $_NP"

# ---- optional: bring up mihomo (detached tmux; output stays in tmux, not this log) for EXTERNAL net ----
if [ "$USE_PROXY" = 1 ]; then
  _up=0
  if (exec 3<>"/dev/tcp/127.0.0.1/${PROXY_PORT}") 2>/dev/null; then _up=1; fi   # already running?
  if [ "$_up" = 0 ]; then
    if command -v tmux >/dev/null && [ -x "$MIHOMO_DIR/$MIHOMO_BIN" ]; then
      tmux kill-session -t "$PROXY_TMUX" 2>/dev/null || true   # set -e safe: kill-session returns 1 if none exists
      if tmux new-session -d -s "$PROXY_TMUX" "cd '$MIHOMO_DIR' && exec ./$MIHOMO_BIN -d '$MIHOMO_CONF'"; then
        STARTED_PROXY=1
        for _i in $(seq 1 20); do sleep 1; if (exec 3<>"/dev/tcp/127.0.0.1/${PROXY_PORT}") 2>/dev/null; then _up=1; break; fi; done
      else
        echo "[proxy] WARN: failed to start mihomo tmux session -> continuing without local proxy"
      fi
    else
      echo "[proxy] WARN: tmux or mihomo binary missing ($MIHOMO_DIR/$MIHOMO_BIN) -> skipping proxy"
    fi
  fi
  if [ "$_up" = 1 ]; then
    export http_proxy="http://127.0.0.1:${PROXY_PORT}" https_proxy="http://127.0.0.1:${PROXY_PORT}"
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
    echo "[proxy] mihomo up on 127.0.0.1:${PROXY_PORT} (tmux:$PROXY_TMUX) — external via proxy, no_proxy already pinned"
  else
    echo "[proxy] WARN: mihomo not reachable on :${PROXY_PORT} after 20s -> external net unavailable"
  fi
fi

wait_http() { local url=$1 want=$2 n=${3:-120} i; for ((i=1;i<=n;i++)); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$url" 2>/dev/null)" = "$want" ] && return 0; sleep 3; done; return 1; }

if [ "$START_SERVICES" = 1 ]; then
  # (1) browser sim (:VITE_PORT). tailwind v4 build needs >128GiB & OOMs in the
  #     container cgroup -> reuse the committed full index.css via a dummy CLI.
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
  # (2) env-service (:ENV_PORT) — Playwright drives the real browser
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
  echo "[data] building $TRAIN_DATA from ALL MobileGym tasks ..."
  python -m rl.prepare_data --env-url "$MOBILEGYM_ENV_URL" --out "$TRAIN_DATA"   # --limit 0 = all 423 tasks
fi

# ============================== TRAIN ========================================
KL_ARGS=()
if [ "$USE_KL" = 1 ]; then
  KL_ARGS=( actor_rollout_ref.actor.use_kl_loss=True
            actor_rollout_ref.actor.kl_loss_coef="$KL_COEF"
            actor_rollout_ref.actor.kl_loss_type=low_var_kl )   # ref policy auto-shards FSDP2 across NGPUS
else
  KL_ARGS=( actor_rollout_ref.actor.use_kl_loss=False )
fi

echo "[train] NGPUS=$NGPUS TBS=$TBS N=$GROUP_N (=$((TBS*GROUP_N)) ep/step) MICRO=$MICRO_BS turns=$MAX_TURNS resp=$MAX_RESP kl=$USE_KL ckpt=$CKPT_DIR"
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
  actor_rollout_ref.actor.fsdp_config.offload_policy=False \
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
  trainer.test_freq="$TEST_FREQ" \
  trainer.default_local_dir="$CKPT_DIR" \
  trainer.project_name=mobilegym_rl \
  trainer.experiment_name="$EXP_NAME" \
  trainer.logger="$LOGGER" \
  "$@"

# =============================================================================
# PARAMETER GUIDE (set as env vars; defaults in [])
# -----------------------------------------------------------------------------
# THROUGHPUT / SCALE
#   TBS=64        prompts per step. Effective batch = TBS*GROUP_N sequences (=512).
#   GROUP_N=8     GRPO group size. MUST be >=2 (GRPO needs reward variance within a
#                 group). Bigger = lower-variance advantage but more rollout/step.
#   MINI_BS=64    update minibatch (prompts). =TBS -> one optimizer update/step.
#                 Constraint: TBS % MINI_BS == 0 and (TBS*GROUP_N)%NGPUS==0.
#   MICRO_BS=2    per-GPU micro batch. grad-accum = MINI_BS*GROUP_N/NGPUS/MICRO_BS.
#                 Raise to 4 (if VRAM ok) to halve grad-accum (32->16) = faster step.
#                 Constraint: (MINI_BS*GROUP_N/NGPUS) % MICRO_BS == 0.
#   NUM_WORKERS=16  concurrent rollout episodes. THIS is the throughput lever (rollout
#                 is the bottleneck, not the GPUs). Needs that many concurrent browser
#                 sessions in env-service; raise with CPU headroom. Measured single-H100:
#                 16 concurrent -> ~15 episodes/min (reset/browser-launch bound).
#   MAX_NUM_SEQS=64  vLLM max concurrent decode seqs. MUST set: verl's default 1024 aborts
#                 CUDA-graph capture on this GatedDeltaNet/Mamba model (1 state block/seq,
#                 only ~239 fit at GPU_UTIL=0.55). Keep >=NUM_WORKERS and well under ~239;
#                 raise alongside NUM_WORKERS (and GPU_UTIL, which raises the block ceiling).
# MULTI-TURN / LENGTH
#   MAX_TURNS=6   assistant turns/episode. More turns = harder tasks solvable but longer
#                 sequences. Keep MAX_RESP big enough or episodes truncate.
#   MAX_RESP=12288   total response budget (all turns + per-turn screenshot tokens).
#                 ~576 vision tokens/img * MAX_TURNS + generated text. Too small -> truncation.
#   MAX_MODEL_LEN=20480  vLLM ctx; must be >= MAX_PROMPT+MAX_RESP. Bigger -> less KV/concurrency.
# OPTIMIZATION / STABILITY
#   LR=1e-6       GRPO actor LR (RL LRs are small).
#   USE_KL=0      1 -> KL-to-reference penalty (KL_COEF=0.001). RECOMMENDED if the policy
#                 drifts/collapses; adds a sharded forward-only ref model (~+1GB/GPU + a
#                 ref forward/step). Default off = the verified, most memory-comfortable path.
# MEMORY (per 32GB card). vLLM runs in verl HYBRID mode + sleep: it RELEASES its GPU memory
# during the training step, so GPU_UTIL gates ONLY the rollout phase, never the optimizer step.
#   GPU_UTIL=0.55 vLLM weights+KV+cudagraph share, awake only during rollout. 0.45 FAILED vLLM
#                 KV-init (only 0.72GiB left for KV < 0.73 needed by one max_model_len seq).
#                 0.55 -> ~3.9GiB KV (>=16 concurrent rollout seqs). Floor 0.50; 0.60 verified-safe.
#   OOM TRIAGE BY PHASE (the lever differs!):
#     * at vLLM KV-init / during generate (rollout, vLLM awake): LOWER GPU_UTIL toward 0.50.
#     * at the training step (update_actor/log_prob, vLLM asleep): this is the vocab-logits
#       activation peak (vocab~248k x MICRO_BS x padded seqlen; use_remove_padding=False), NOT KV.
#       -> set MICRO_BS=1 (and/or lower MAX_RESP). Lowering GPU_UTIL does NOT help here — vLLM has
#          already freed its GPU memory by the training step.
# RUN LENGTH / CKPT
#   EPOCHS=5, SAVE_FREQ=20 (steps), TEST_FREQ=-1 (no periodic val). CKPT_DIR for output;
#   verl resume_mode=auto resumes from the latest ckpt there (use a fresh CKPT_DIR for a clean run).
# LOGGING / WANDB
#   WANDB=1        log to wandb (project=mobilegym_rl, run name=EXP_NAME). Set WANDB=0 for console-only.
#   WANDB_MODE=online   set 'offline' if the box has no internet / no login (logs to ./wandb, sync later).
#   WANDB_API_KEY / ~/.netrc  auth (this image already has a wandb .netrc). WANDB_ENTITY optional (team).
#   Logged RL metrics (auto): critic/rewards/{mean,max,min} (the reward signal), critic/advantages/*,
#     critic/returns/*, actor/{grad_norm,pg_loss,entropy,ppo_kl,pg_clipfrac}, response_length/*,
#     num_turns/*, perf/throughput, timing_s/*, and (validation) val-core/mobilegym/reward/mean@1.
#   Task breakdown (from the agent loop's reward_extra_info): success / progress / clean / passed ->
#     appear in validation as val-core/mobilegym/{success,progress,clean,passed}/mean@N. The full hydra
#     config is also logged as the run's hyperparameters.
# 8x5090 LAUNCH WATCH-ITEMS
#   * If step 1 HANGS at NCCL all-gather (no-NVLink P2P): re-run NCCL_P2P_DISABLE=1 ...
#   * FSDP2 wraps Qwen3_5DecoderLayer/Qwen3_5VisionBlock via the model's _no_split_modules
#     (verified). If you ever see a wrap/hang issue, force it:
#       +actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[Qwen3_5DecoderLayer,Qwen3_5VisionBlock]
#   * rollout is the bottleneck -> scale NUM_WORKERS + env-service browser concurrency, not GPUs.
# =============================================================================
