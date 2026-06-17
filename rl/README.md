# MobileGym RL — online RL of a Qwen3.5-VL GUI agent (verl + MobileGym)

Bridge that lets **verl 0.9** train a vision-language GUI agent online against
the **MobileGym** environment, with the GRPO/GiGPO-style algorithm provided by
verl. Architecture (decoupled, à la ClawGUI's MobileWorld):

```
 GPU node (verl, Ray)                         CPU / browser node
 ┌───────────────────────────┐  HTTP   ┌──────────────────────────────┐
 │ FSDP actor (Qwen3.5-VL-4B) │ ◀────▶  │ rl/env_server.py (FastAPI)   │
 │ vLLM rollout (colocated)   │ reset/  │   real: bench_env EnvPool +  │
 │ MobileGymAgentLoop ────────┼─step/   │         Controller + Judge   │
 │   (rl/verl_agent_loop.py)  │ evaluate│   mock: rl/mock_env.py        │
 └───────────────────────────┘         └──────────────────────────────┘
```

## Status

| Piece | File | State |
|---|---|---|
| Reward shaping (judge → scalar) | `reward.py` | ✅ done, unit-checked |
| Action prompt + parser | `action_parse.py` | ✅ done, unit-checked |
| HTTP contract (pydantic) | `schemas.py` | ✅ done |
| Mock backend (no browser) | `mock_env.py` | ✅ done |
| Env service (mock + real) | `env_server.py` | ✅ mock verified; real reuses `Controller.setup`+`Evaluator` (needs Playwright + front-end to run) |
| HTTP client | `client.py` | ✅ done |
| **M0 smoke test** | `smoke_test.py` | ✅ **passes in mock** (seq + parallel episodes, reward in range) |
| verl agent loop | `verl_agent_loop.py` | ✅ imports & registers in verl 0.9; per-turn token bookkeeping marked `# VALIDATE` for M1 on GPU |
| Data prep | `prepare_data.py` | ✅ done |
| GRPO config + launch | `configs/agent_loops.yaml`, `run_grpo.sh` | ✅ skeleton (tune on GPU) |

## M0 — run it now (no GPU, no browser)

Use any env with `fastapi`/`uvicorn`/`httpx` (e.g. the `verl` conda env):

```bash
cd <mobilegym repo root>
# terminal 1 — mock env service
PYTHONPATH=. python -m rl.env_server --mock --port 6800
# terminal 2 — smoke test
PYTHONPATH=. python -m rl.smoke_test --base-url http://localhost:6800 --episodes 4 --parallel 3
# -> "M0 OK ✅  — bridge + reward + concurrency verified"
```

## Real MobileGym (M1 onward)

```bash
# 0) deps: pip install -r bench_env/requirements.txt fastapi uvicorn httpx pillow && playwright install chromium
# 1) front-end (nginx gateway recommended for >8 parallel):
npm run build && ./scripts/server/start_nginx_gateway.sh        # https://localhost:4180
# 2) real env service (lazy-imports bench_env; reuses Controller.setup + Evaluator):
PYTHONPATH=. python -m rl.env_server --env-url http://localhost:4180 --port 6800
# 3) sanity: re-run the smoke test against :6800 (random policy on real tasks)
```

## RL training (M2)

```bash
# build dataset of task rows
PYTHONPATH=. python -m rl.prepare_data --env-url http://localhost:6800 --out data/mobilegym_train.parquet
# launch GRPO (edit MODEL_PATH / N_GPUS first)
MODEL_PATH=/models/Qwen3.5-VL-4B N_GPUS=8 ENV_URL=http://localhost:6800 bash rl/run_grpo.sh
```

## Known follow-ups (deliberately deferred from M0)
- **Token bookkeeping** in `verl_agent_loop.py`: confirm the image-placeholder
  schema and observation-delta tokenization against the Qwen3.5-VL chat template
  on GPU (spots marked `# VALIDATE`). Structure mirrors verl's `tool_agent_loop`.
- **Env service scaling**: one env per session today; switch to a pooled
  `EnvPool` and keep browsers warm for high parallelism.
- **Reward v2**: add step-level reward (GiGPO / VLM-as-judge PRM) on top of the
  current outcome reward.
- **Verify** `prepare_data.py` column names against verl's `data.prompt_key` /
  agent-loop kwargs on the target verl build.
