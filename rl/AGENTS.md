# rl/ — MobileGym 在线 RL 环境与命令（跨会话共享）

MobileGym + verl 0.9 的在线 RL（GRPO）训练 Qwen3.5-VL-4B GUI agent。代码在 `rl/`，分支 `rl`。
工作目录固定为 `/data/250010095/project/mobilegym`。

## 环境（精简）

| 组件 | 位置 / 版本 | 备注 |
|---|---|---|
| Python(verl env) | `/data/250010095/micromamba_root/envs/verl/bin` | python 3.12；`micromamba` 不在 PATH，**直接把这个 bin 加到 PATH**（别用 `micromamba activate`） |
| micromamba | `/data/250010095/micromamba`（root prefix `/data/250010095/micromamba_root`） | |
| node/npm | `/root/.nvm/versions/node/v24.16.0/bin` | node v24.16.0 / npm 11.13.0 |
| torch / vllm / verl | 2.11.0+cu130 / 0.22.1 / 0.9.0.dev（editable: `/data/250010095/project/verl`） | |
| 模型 | `/aoss/prefix/model/Qwen3.5-4B`（`Qwen3_5ForConditionalGeneration`，4.54B，原生多模态） | **禁止改动原始权重**；checkpoint 默认存到 `/aoss/prefix/ckpt/mobilegym/<exp>/`（持久 geesefs，原始权重只读） |
| GPU | H100 80GB | |

两个必须设置的 PATH（每个新 shell 都要）：
```bash
export PATH=/data/250010095/micromamba_root/envs/verl/bin:$PATH   # verl python
export PATH=/root/.nvm/versions/node/v24.16.0/bin:$PATH           # node/npm（仅启 vite 需要）
```

## 关键坑（已在 `rl/run_grpo_smoke.sh` 内处理，勿删）

- **Ray 假性 OOM**：容器是 cgroup-v2 `memory.max=128GiB`（宿主 2TB）。读模型权重产生的 ~123GiB **可回收 page cache** 被 Ray 误判为已用 → 启动即被杀。用 `RAY_memory_monitor_refresh_ms=0` 关掉 Ray 的抢占式 OOM killer（内核会自动回收 cache）。
- **flash_attn**：本机无编译版 flash-attn。`PYTHONPATH` 必须含 `rl/vendor`（纯 torch shim：补 `bert_padding`+`ops.triton.rotary`，且保持 `is_flash_attn_2_available()=False` 让模型走 SDPA、vLLM 用自带 `vllm_flash_attn`）。
- 模型初始化需 `+model.override_config.attn_implementation=sdpa` + `actor.use_torch_compile=False`（无 flash-attn）。
- 该混合架构 **LoRA 不可用**（vLLM/vision tower 报错）→ 用全参训练（`use_kl_loss=False` 免 ref model）。
- **单卡 4.5B 全参的 CPU/GPU 内存策略**（缺一不可，否则 OOM）：
  - `actor.strategy=fsdp2` + `actor.fsdp_config.offload_policy=True` → 原生 `CPUOffloadPolicy`，优化器状态/参数常驻 CPU、优化器步在 CPU 执行，GPU 峰值仅 ~12GB。（FSDP1 会强制关掉 actor 的 cpu_offload，`optimizer_offload=True` 只是把状态在步内拉回 GPU → 必 OOM。world_size=1 无法分片。）
  - `actor.checkpoint.save_contents=[model,extra]` → 存盘不物化 ~54GB fp32 optimizer state（否则叠加常驻 offload 顶破 128GiB cgroup）。**仍保存模型权重**。
  - `actor.optim.override_optimizer_config={foreach:false}` → CPU 优化器步走单张量路径，消掉 `_foreach_sqrt` 的 ~24GB 临时拷贝。
  - `data.dataloader_num_workers=0` → 数据仅 4 行，去掉 dataloader 子进程；否则它在优化器步内存峰值时被 cgroup OOM-kill，训练**全部完成后**才在 atexit 抛 `DataLoader worker killed by signal: Killed`（纯噪音，不影响 checkpoint）。
  - 即便如此，128GiB cgroup 对单卡 4.5B 全参 + fp32 Adam 仍极紧（优化器步瞬时贴顶）。**长训练要稳，应上 ≥2 卡（FSDP 分片）或冻结部分 LLM 层减小优化器状态。**
  - checkpoint 目录用 `CKPT_DIR` 环境变量配置（默认 `rl/checkpoints/qwen3p5vl4b_grpo_smoke`）；verl 默认 `resume_mode=auto` 会从该目录最新 checkpoint 续跑，想全新跑就换 `CKPT_DIR`。
- **⚠️ vite/tailwind 构建在 128GiB cgroup 里会 OOM —— 复用已构建的 `index.css`**（2026-06-12 实测纠正：之前以为"先 vLLM 再 vite"能避开，错；真因是 tailwind 构建本身就超 128GiB）。本项目 tailwind v4 oxide 扫描 `os/**`+`apps/**`，**单次构建瞬时吃 >128GiB、耗时数十秒~分钟**，在 128GiB cgroup 里**即使没有任何别的进程也会被 OOM-kill**（症状：vite 日志 `execFileSync`→`checkExecSyncError`/`exit 137`；`cat /sys/fs/cgroup/memory.events` 的 `oom_kill` 计数增加。与 vLLM 的 GDN-JIT `cicc` 编译器同时跑更必爆）。
  - 仓库根的 **`index.css`（~376KB，tailwind v4 全量输出）是有效的**。**要快速起 vite（如做 rollout 基准）**：临时把 `node_modules/.bin/tailwindcss` 换成 dummy 脚本（`--watch` 调用→`exec sleep infinity`；其余→`exit 0`，复用现有 index.css），vite "ready in <1s"；用完务必还原 `mv node_modules/.bin/tailwindcss.real node_modules/.bin/tailwindcss`。
  - 真要重建 CSS：在 >128GiB 内存的环境、且无并发内存压力下单独跑 `npm run dev`（曾观测到 52s~881s 才 ready）。
- 单卡 vLLM（standalone OpenAI server，`--enforce-eager --gpu-memory-utilization 0.85 --max-model-len 16384 --max-num-seqs 64 --limit-mm-per-prompt '{"image":8}'`）KV cache 实测 **`Maximum concurrency 100×`**（16k token/req），多模态 `image_url` 直接可用。vLLM 侧 16+ 并发毫无压力。

## 启动命令（按顺序，各自后台跑）

```bash
cd /data/250010095/project/mobilegym

# 1) 浏览器模拟器 (:3000，首次构建 ~50s)
export PATH=/root/.nvm/versions/node/v24.16.0/bin:$PATH
nohup npm run dev > /tmp/vite.log 2>&1 &        # 等到 curl localhost:3000 = 200

# 2) env 服务 (:6800，Playwright 驱动真实浏览器)
export PATH=/data/250010095/micromamba_root/envs/verl/bin:$PATH
export PYTHONPATH="$(pwd):$(pwd)/rl/vendor"
nohup python -m rl.env_server --env-url http://localhost:3000 --port 6800 > /tmp/env_server.log 2>&1 &
curl -s localhost:6800/health            # {"status":"ok","mode":"real"}

# 3) 准备训练数据（任务 parquet；已有 data/mg_smoke.parquet 可跳过）
python -m rl.prepare_data --env-url http://localhost:6800 --out data/mg_smoke.parquet --limit 4
```

## 训练（GRPO smoke）

```bash
cd /data/250010095/project/mobilegym
export PATH=/data/250010095/micromamba_root/envs/verl/bin:$PATH   # 让 python3 指向 verl env
nohup bash rl/run_grpo_smoke.sh > /tmp/grpo_run.log 2>&1 &
# 看里程碑/报错： tail -f /tmp/grpo_run.log | grep -E "global_step|actor/grad_norm|Traceback|Error"
```

`run_grpo_smoke.sh` 已封装全部 env/超参（全参、async vLLM colocate、`gpu_memory_utilization=0.40`、`rollout.n=4`、2 轮、checkpoint → `rl/checkpoints/qwen3p5vl4b_grpo_smoke/`）。vLLM 初始化是最慢的一步（约 8–14 分钟）。

## 正式训练（单机 8×RTX 5090）

**`rl/train_8x5090.sh`** = 一键 orchestrator（micromamba activate verl → 起 vite+env-service → 备数据 → 8 卡 verl 训练，退出自动清理）。`rl/run_grpo_8x5090.sh` 是其纯训练-launch 内核（无服务编排）。**配置已对照 verl 0.9 源码逐项校验 + `--cfg job` 校验组合**（batch 整除、colocate vLLM 副本数、FSDP2 wrap、KL/ref）。**2026-06-13 首次在商汤大装置 ACP 8×5090 实跑：挂在 vLLM KV-init（见下"⚠️ ACP 首跑失败"），已修复 `GPU_UTIL` 后待重跑。**
- 与 smoke 的核心区别：**FSDP2 FULL_SHARD（`fsdp_size=-1`）把 72.8GB 训练态切到 8 卡 → ~9GB/卡，优化器回 GPU**，去掉所有单卡才需的 CPU offload/foreach/save_contents 裁剪，无 128GiB cgroup 压力。
- **已验证的约束**（源码 file:line 见 workflow）：① batch `TBS=64/MINI=64/MICRO=2/n=8` 通过 verl `validate()`（`(TBS*n)%NGPUS==0`、`(MINI*n/NGPUS)%MICRO==0`；MINI/TBS 单位是 prompt，训练时×n）；② `TP=1` 下 verl 自动建 **NGPUS 个 vLLM 副本**（`num_replicas=world_size//rollout_world_size`），无需 `data_parallel_size`；③ FSDP2 默认按模型 `_no_split_modules=["Qwen3_5DecoderLayer","Qwen3_5VisionBlock"]` 包裹，**混合注意力(GatedDeltaNet/full-attn)嵌在 DecoderLayer 内 → 正确分片**；④ `use_kl_loss=True` 时 ref 同样 FSDP2 全分片(forward-only,~+1GB/卡)。
- **必须的修正(已进脚本)**：`max_response_length 8192→12288`(6 轮 VL episode 每图 ~576 token,8192 会截断)、`max_model_len→20480`。
- **⚠️ ACP 首跑失败原因（2026-06-13，已修复）**：`GPU_UTIL=0.45` 在 32GB 5090 上致 **8 个 vLLM 副本全部在 KV-cache 初始化报错退出**（训练从未进 step 1；前面 vite/env/备数 423 任务/Ray/FSDP 全 OK，日志确认 FSDP 后 `used/total=5.72/31.36GB`，vLLM init 时尚余 ~25.6GB）：
  > `ValueError: To serve at least one request with the model's max seq len (20480), 0.73 GiB KV cache is needed, which is larger than the available KV cache memory (0.72 GiB). ... estimated maximum model length is 20064.`
  即 `0.45*32=14.4GB` 预算被 vLLM 权重(~9.1G)+视觉塔+CUDA-graph 捕获(`enforce_eager=False`,~1G)+profiling 峰值(~2.5G)吃光，**只剩 0.72GiB KV < 单条 max_model_len 请求需的 0.73GiB**(差 1.4%；这是 H100 smoke 用 `max_model_len=8192`+`enforce_eager=True` 没暴露的)。**修复：`GPU_UTIL 0.45→0.55`**(→~3.9GiB KV，够 16 并发；0.50 为下限，0.60 也对照源码验证安全)。**关键认知（对照 verl 源码 `llm_server.py:314`/`vllm_async_server.py:963`/`cumem.py:213`）**：verl 跑 HYBRID 模式 + `enable_sleep_mode`，vLLM 在训练步会 **释放 GPU 显存**，故 `GPU_UTIL` 只约束 rollout 阶段、**不影响训练步**——脚本原 PARAMETER GUIDE 写"优化器 OOM 降 GPU_UTIL"是错的，已改为按阶段排障。日志里 mindspeed NPU / "Platform nvidia not available(CPU actor)" / "No CUDA runtime found" / ResourceTracker `__del__` AttributeError 均为良性噪声；vLLM init 慢(~11min)是 GDN/Mamba JIT 编译，正常。
- **5090 无 NVLink**：FSDP 走 PCIe。首跑若 all-gather **挂起** → `NCCL_P2P_DISABLE=1 bash rl/train_8x5090.sh`。**不要跨卡 TP**。
- **真正瓶颈是 rollout 吞吐**(浏览器 env,非 GPU)；提速靠 `NUM_WORKERS` + env-service 浏览器并发。单 H100 实测 16 并发 ~15 ep/min ⇒ 512-ep 步 rollout ~34min。
- 首跑盯：① NCCL 挂(→`NCCL_P2P_DISABLE=1`)；② **OOM 按阶段排障**：rollout/vLLM 阶段(awake)→降 `GPU_UTIL`；训练步(vLLM 已 sleep 释放显存)→降 `MICRO_BS`/`MAX_RESP`（是 vocab~248k×MICRO×padded-seqlen 的 logits 峰值，`use_remove_padding=False` 不去 padding，**非 KV，降 GPU_UTIL 无用**——这是修好 KV 后最可能的残余 OOM，先备 `MICRO_BS=1`）；③ env 并发够不够；④ reward 是否有方差(GRPO 需要)。
- 旋钮全是 env 变量(见脚本底部 PARAMETER GUIDE)：`TBS/GROUP_N/MINI_BS/MICRO_BS/MAX_TURNS/MAX_RESP/GPU_UTIL/NUM_WORKERS/LR/USE_KL/EPOCHS/CKPT_DIR/START_SERVICES/REUSE_CSS`。
- **wandb**(两个脚本都已接，`project=mobilegym_rl`)：`trainer.logger=[console,wandb]`(由 `WANDB=1` 默认开,`WANDB=0` 关)；auth 走 `~/.netrc`(本镜像已有)或 `WANDB_API_KEY`，无网络/登录设 `WANDB_MODE=offline`。自动记录 verl 全套 RL 指标(`critic/rewards/*`=奖励信号、`critic/advantages/*`、`actor/{grad_norm,pg_loss,entropy,ppo_kl}`、`response_length/*`、`num_turns/*`、`perf/throughput`、验证 `val-core/mobilegym/reward/mean@1`) + 全量 hydra config。**任务分解指标**(success/progress/clean/passed)通过 agent loop 的 `reward_extra_info`(verl `AgentLoopMetrics` 是固定 4 字段会丢弃自定义 metrics,故走 `extra_fields["reward_extra_info"]` → `non_tensor_batch` → 验证 `val-core/mobilegym/{success,progress,clean,passed}/mean@N`，见 `verl_agent_loop.py` + agent_loop.py:980-983)。

## 多卡验证（单机 2×H100 80GB, NVLink）—— 已完整跑通（2026-06-13）

**`rl/train_2xh100.sh`** = 按 `train_8x5090.sh` 同 pipeline 缩到 2 卡（`NGPUS=2`/`CUDA_VISIBLE_DEVICES=0,1`），用途是**多卡隔离测试**。结论：**SMOKE 完整跑完 4 个 GRPO step、exit 0、显存全释放** → verl↔mobilegym 的多卡集成本身没问题，之前 5090 反复挂**不是"多卡"的锅**（是 32GB 紧 + 继承代理 + 下面这个 2 卡特有的 colocate 显存坑）。`SMOKE=1 bash rl/train_2xh100.sh`（8 任务/TBS=2/4 步快测）；不带 SMOKE 为 production（TBS=16）。
- **前置：模型必须挂在 `/aoss/prefix/model/Qwen3.5-4B`**（geesefs `jinli_data` 挂载）。本容器首测时 `/aoss` 是空的 → tokenizer 加载抛 `HFValidationError: Repo id must be in the form ...`（**不是 bug，是模型没挂**）；`/aoss` 挂上后即正常。换新容器先 `ls /aoss/prefix/model/Qwen3.5-4B/` 确认有 config.json + 两个 safetensors 分片。
- **⚠️ colocate sleep/wake 显存坑（少卡特有，已修）**：2-way FSDP2 FULL_SHARD 每卡常驻 **~36GB** 训练态（8 卡只 ~9GB）。vLLM 在 engine init 时（优化器**尚未物化**、显存很空）按 `GPU_UTIL×80GB` 量好 KV，sleep；训练步 `optimizer.step()` 物化 ~27GB Adam 常驻；下一步要 rollout 时 vLLM **wake_up()** 要把它的显存原样拿回 → 与 36GB 常驻 + torch **不归还的 reserved 高水位**相撞 → `RuntimeError: CUDA Error: out of memory @ cumem_allocator.cpp:139`（在 `vllm/device_allocator/cumem.py:240 create_and_map`）。
  - `GPU_UTIL=0.40` → **第 1 步 wake 就挂**；降到 `0.30` 只把死亡**推迟到第 3 步**（torch reserved 随 seqlen 增大逐步 **creep**，单压 vLLM 占用压不过 creep）。
  - **真正修复：`export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**（脚本已加，靠继承 env 传到 Ray/vLLM worker）——让 torch 在优化器步与 wake 之间把 freed transient reserve **退还 driver**，vLLM CuMem wake 才有连续空间。配合 `GPU_UTIL=0.30`：36GB 常驻 + 24GB vLLM = 60GB（~17GB 余量、**不再 creep**）。修复后第 3 步（`global_seqlen/max=16606`，全程最大）顺利通过、4 步跑完。
  - 8×5090 **不会**撞这个 wake-OOM（常驻仅 9GB），但 `expandable_segments` 是便宜保险，建议也加进 `train_8x5090.sh`。
- **训练步显存画像（2×H100, MICRO=1, seqlen~16.6k，vLLM 此刻 asleep 已释放）**：`actor/perf/max_memory_allocated≈61GB`、`reserved≈76.4GB` ＝ 36GB 常驻 + ~25GB logits/激活，**离 80GB 只剩 ~3.6GB**。**logits 峰值 = vocab~248k × MICRO × padded-seqlen，逐卡全量、与卡数无关** → `MICRO=2` 会让峰值翻倍撑爆 80GB，故 **2×H100 的 production 分支 `MICRO_BS` 默认已改为 1**。这也解释了**为什么 2 卡虽单卡显存更大反而比 8 卡更紧**（常驻 36 vs 9GB）。再长就降 `MAX_RESP` 或上更多卡。
- **健康指标（4 步全程）**：`rollout_probs_diff_mean≈0.006–0.007`（vLLM rollout 与 FSDP actor 重算 log-prob 一致到 <1% → 分片权重无损坏，这是 colocate 正确性的关键信号）、`global_seqlen/balanced_*` 两卡均衡、4 步 wall ~4:17（vLLM warm 后 ~64s/step）。reward/success 全 0（**符合预期**：未训练 base model 跑 8 个难 GUI 任务、4 轮上限；GRPO 需要 reward 方差才有梯度，`grad_norm=0` 是"组内奖励全等→advantage=0"的数学结果，非 bug）。
- 代理：mihomo 用户用 tmux 自管（`USE_PROXY=0` 默认不动它），脚本只 **pin no_proxy（CIDR-free）** + 浏览器 `--no-proxy-server`（`bench_env/env/mobile_gym.py`）双保险，env `/reset` 返回 200。

### 生产配置实测（2×H100，128 ep/step）—— 三件套修复（2026-06-14）

把 2×H100 从 smoke 推到 **production 批量（TBS=16×GROUP_N=8 = 128 ep/step, MICRO=1, MAX_TURNS=6）** 时连环爆了两类新问题，最终用**三件套**跑通（中批 64ep×2步 0 报错跑完；满批 128ep rollout 128/128 全过、0 reset-500）。三处改动都已进 `train_2xh100.sh` / `train_4xh100.sh` + `rl/env_server.py` + `rl/client.py`：

- **⚠️ 修正 smoke 结论**：smoke 时以为 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 是 wake-OOM 的解 —— **production 下它反而是病因**。vLLM 的 CuMemAllocator(sleep/wake) 与 expandable_segments **冲突**（vLLM 在 `device_allocator/cumem.py:274/308` 自己把它 toggle off→on），长 rollout 中 `wake_up()` 报 `CUDA out of memory @ cumem_allocator.cpp:139`——**即使 resident 仅 8.46GB、~66GB 空闲**（纯碎片化/分配器冲突，非容量）。smoke 短、生成连续没暴露；production 长 rollout 暴露。**已去掉 expandable_segments**（只在显式设置时才 export）。

- **修复①：env-service reset 并发信号量**（`rl/env_server.py` `RealBackend.reset` 包 `asyncio.Semaphore`，`MOBILEGYM_RESET_CONCURRENCY` 默认 8）+ `rl/client.py` 把 `/reset` 超时抬到 900s（`MOBILEGYM_RESET_TIMEOUT`，覆盖排队等待）。**根因：`num_workers` 不限并发**——verl 每个 `AgentLoopWorker` 用 `asyncio.gather` 跑完它整个 chunk（`agent_loop.py:558-561`），故并发 `/reset` = `TBS×GROUP_N`（128），不是 num_workers。128 个浏览器冷启动同时打**单个 vite-dev** → page-ready>env 60s → `/reset 500` → 任务在首个失败处直接死（smoke 只有 8 ep 一波，从没暴露）。信号量把冷启动串成 K=8 的波（step 不受限，step 不重载页面）。192 核/2TB → CPU 不是瓶颈，单 vite-dev 才是；要更高并发需浏览器池/多 vite 实例（与卡数无关）。

- **修复②：FSDP CPU offload**（`offload_policy=True`）替代 expandable_segments。优化器/参数放 CPU → actor GPU 常驻降到 ~9GB、训练步 reserved 峰值 ~60-65GB，vLLM wake(24GB@0.30) 不再撞，**且不碰分配器**。这是 2/4 卡（常驻 36/18GB 大）colocate 的正解；**8 卡常驻仅 9GB，可不 offload，`train_8x5090.sh` 保持原样**。

- **修复③：`RAY_memory_monitor_refresh_ms=0`**。offload 把 ~54GB 优化器放 RAM，叠加模型权重 page cache，CPU 用量 ~240GB 逼近 **256GiB cgroup**（本机 H100 box，非 5090 的 128GiB）；Ray 把可回收 page cache 算作 used 会**伪 OOM 杀 worker**。关掉它，让内核回收 cache（非可回收 RSS 远低于上限）。

- **实测数字**（中批 64ep×2步，修复栈全开）：`rollout_probs_diff_mean≈0.006`、step reserved 59.5→65.2GB（随 seqlen 变化、被 `max_prompt+max_resp` 上界封顶，不发散）、cpu 237→241GB、0 报错、0 reset-500。满批 128ep rollout：128 reset / 128 evaluate / 128 close、0 个 500、697 steps。
- **代价**：offload → 每步 CPU 优化器 + 参数 streaming，训练步变慢；但 rollout 是瓶颈（reset 串波），可接受。
- **train_4xh100.sh**：已同步三件套（仅 2 卡机器，4 卡路径未硬件实测；4 卡常驻 18GB，offload 后余量更大，`GPU_UTIL=0.45`）。
- **reward 链路确认**：训练任务来自 `bench_env` `TaskRegistry`（`prepare_data.py`→`/task/list`，parquet 每行一个 `task_id`，prompt 占位、agent loop 按 task_id reset）；episode 末 `evaluate()` 走 **bench_env `Evaluator(judge_mode="state", eval_mode=grounded)` 的任务自带 `check_goals`**，`rl/reward.py:judge_to_reward` 折成标量 `success(1.0)+0.3·progress−0.5·side_effect−0.5·false_complete`，裁剪[-1,1] → GRPO 优势。是真实判定器，非 mock。GRPO 需组内 reward 方差才有梯度（全 0/全 1 学不动）。

## Rollout 并发实测（单 H100，2026-06-12，工具 `rl/rollout_bench.py`）

`rl/rollout_bench.py` = 独立高并发 rollout 基准（绕开 verl/FSDP，直连 standalone vLLM OpenAI server + env-service，跑 N 个并发多轮 episode 并按阶段计时）。用法：
```bash
python -m rl.rollout_bench --task-id account.Railway12306ChangePassword --sweep 1,8,16 --max-turns 4 --warmup
python -m rl.rollout_bench --sweep 1,16 --max-turns 4 --distinct   # 用不同任务，破 prefix-cache 混淆
```
**结论：单 H100 完全支持高并发 rollout**（16 会话 0 失败/轻微失败）。同任务 sweep 1/8/16：

| N | wall | 吞吐 | overlap效率 | gen/轮 | step/轮 | **reset** | 失败 |
|---|---|---|---|---|---|---|---|
| 1 | 36s | 1.7 ep/min | 1.0× | 7.5s | 0.58s | 3.5s | 0 |
| 8 | 53s | 9.0 ep/min | 5.8× | 6.9s | 0.56s | 8.5s | 0 |
| 16 | 64s | 14.9 ep/min | 11.7× | 6.8s | 0.57s | **18.3s** | 0 |

- **vLLM 生成不随并发退化**（gen/轮 7.5→6.8s 恒定）、**env step 恒定 ~0.57s** → 二者都不是瓶颈。
- **唯一瓶颈是 `reset`**（3.5→18.3s，随 N ~线性）= **并发 Chromium 冷启动 + Controller.setup 抢 CPU**。
- **distinct-task N=16**（破 prefix-cache）：13.1 ep/min、overlap 11.6×、reset 26s、**14/16 成功（2 个 `OPEN_APP getAppRoute 超时`，CPU 抢占所致）** → prefix-cache 只贡献 ~12%，并发结论真实成立。
- **提速杠杆**：reset 是瓶颈 → env-service 复用/池化浏览器（而非每 session 新开 Chromium）、给更多 CPU 核；vLLM 还有 ~6× 余量（100× KV）。16 会话 ≈ 15 ep/min ⇒ 一个 512-episode 的 GRPO 步 rollout ≈ ~34 min（单 H100，4 轮）。

## 组件速查

- `verl_agent_loop.py` `@register("mobile_gym_agent")`：多轮 agent loop（reset→generate→parse action→step→reward）。
- `env_server.py` / `client.py` / `schemas.py`：HTTP env 桥（reset/step/evaluate/close/task/list）。
- `action_parse.py`（SYSTEM_PROMPT + 16 动作）、`reward.py`（judge→标量奖励）。
- `prepare_data.py`：任务 → parquet。`configs/agent_loops.yaml`：注册 agent loop。
