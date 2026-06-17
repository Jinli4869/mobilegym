"""Standalone high-concurrency ROLLOUT benchmark for MobileGym + vLLM.

Measures whether the env-service (Playwright/Chromium, async) + a vLLM OpenAI
server can sustain N concurrent multi-turn GUI-agent rollouts of the SAME task,
and how long it takes. This isolates ROLLOUT (the RL bottleneck) from training —
no FSDP, no verl. It mirrors MobileGymAgentLoop's loop but talks to a plain
vLLM OpenAI server so vLLM's continuous batching does the concurrency.

Per episode:  reset -> [chat(images) -> parse action -> env.step]* -> evaluate
Instruments every stage; sweeps concurrency and reports overlap efficiency +
per-stage attribution (is the limiter vLLM generate, or the browser env step?).

Run (servers must be up: vite :3000, env_server :6800, vLLM :8000):
  python -m rl.rollout_bench --task-id account.Railway12306ChangePassword \
      --sweep 1,8,16 --max-turns 4
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import statistics
import time
from io import BytesIO

import httpx

from rl.action_parse import SYSTEM_PROMPT, is_terminal, parse_action_text
from rl.client import MobileGymEnvClient

_MAX_SIDE = 768


def _downscale_data_url(data_url: str, max_side: int = _MAX_SIDE) -> str:
    """Decode a data URL, cap the long side at max_side, re-encode JPEG (bounds
    vision-token count — matches the agent loop, realistic for production)."""
    from PIL import Image

    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _img_msg(text: str, data_url: str) -> dict:
    return {"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]}


async def run_episode(ep_id, task_id, vllm, env_url, model, max_turns, max_tokens, temperature):
    t = {"reset": 0.0, "gen": [], "step": [], "eval": 0.0}
    rec = {"ep": ep_id, "turns": 0, "reward": None, "error": None, "t": t}
    client = MobileGymEnvClient(env_url)
    sid = None
    t0_total = time.perf_counter()
    try:
        t0 = time.perf_counter()
        info = await client.reset(task_id, eval_mode="grounded", max_steps=max_turns)
        t["reset"] = time.perf_counter() - t0
        sid = info["session_id"]
        img = _downscale_data_url(info["observation"]["image_url"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            _img_msg(f"Task: {info.get('instruction','')}", img),
        ]
        for turn in range(max_turns):
            t0 = time.perf_counter()
            r = await vllm.post("/v1/chat/completions", json={
                "model": model, "messages": messages,
                "max_tokens": max_tokens, "temperature": temperature,
            })
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            t["gen"].append(time.perf_counter() - t0)
            rec["turns"] += 1

            action = parse_action_text(text)
            t0 = time.perf_counter()
            step_res = await client.step(sid, action)
            t["step"].append(time.perf_counter() - t0)
            if step_res["done"] or is_terminal(action):
                break
            new_img = _downscale_data_url(step_res["observation"]["image_url"])
            messages.append({"role": "assistant", "content": text})
            messages.append(_img_msg(f"Screen after step {step_res.get('step_idx', turn + 1)}.", new_img))

        t0 = time.perf_counter()
        ev = await client.evaluate(sid)
        t["eval"] = time.perf_counter() - t0
        rec["reward"] = float(ev["reward"])
    except Exception as e:  # benchmark hygiene: record per-episode failures under load, don't crash the run
        rec["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        if sid is not None:
            try:
                await client.close(sid)
            except Exception:
                pass
        await client.aclose()
    rec["total"] = time.perf_counter() - t0_total
    return rec


def _pct(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1))))
    return xs[k]


async def run_level(n, args, vllm, baseline_total=None, tasks=None):
    t0 = time.perf_counter()
    recs = await asyncio.gather(*[
        run_episode(i, (tasks[i % len(tasks)] if tasks else args.task_id), vllm, args.env_url, args.model,
                    args.max_turns, args.max_tokens, args.temperature)
        for i in range(n)
    ])
    wall = time.perf_counter() - t0
    ok = [r for r in recs if r["error"] is None]
    errs = [r for r in recs if r["error"] is not None]
    totals = [r["total"] for r in ok]
    gens = [g for r in ok for g in r["t"]["gen"]]
    steps = [s for r in ok for s in r["t"]["step"]]
    resets = [r["t"]["reset"] for r in ok]
    evals = [r["t"]["eval"] for r in ok]
    mean_total = statistics.mean(totals) if totals else 0.0
    # overlap efficiency: sum of episode serial-times / wall. ~n => perfect overlap.
    overlap = (sum(totals) / wall) if wall > 0 else 0.0
    print(f"\n===== concurrency N={n} =====")
    print(f"  wall_clock        : {wall:6.1f}s   ({n} episodes of SAME task)")
    print(f"  ok / failed       : {len(ok)} / {len(errs)}")
    print(f"  episode total  s  : mean {mean_total:5.1f}  p50 {_pct(totals,50):5.1f}  p95 {_pct(totals,95):5.1f}")
    print(f"  per-turn generate : mean {statistics.mean(gens) if gens else 0:5.2f}  p50 {_pct(gens,50):5.2f}  p95 {_pct(gens,95):5.2f}  (n={len(gens)})")
    print(f"  per-turn env step : mean {statistics.mean(steps) if steps else 0:5.2f}  p50 {_pct(steps,50):5.2f}  p95 {_pct(steps,95):5.2f}  (n={len(steps)})")
    print(f"  reset s           : mean {statistics.mean(resets) if resets else 0:5.2f}  p95 {_pct(resets,95):5.2f}")
    print(f"  evaluate s        : mean {statistics.mean(evals) if evals else 0:5.2f}  p95 {_pct(evals,95):5.2f}")
    print(f"  throughput        : {n / wall * 60:5.1f} episodes/min")
    print(f"  overlap efficiency: {overlap:5.2f}x  (=N means perfect concurrency, =1 means fully serialized)")
    if baseline_total:
        print(f"  vs N=1 episode    : {mean_total / baseline_total:5.2f}x slower per-episode under load")
    if errs:
        from collections import Counter
        print(f"  errors            : {dict(Counter(e['error'].split(':')[0] for e in errs))}")
    return {"n": n, "wall": wall, "ok": len(ok), "failed": len(errs), "mean_total": mean_total,
            "throughput_per_min": n / wall * 60, "overlap": overlap,
            "gen_mean": statistics.mean(gens) if gens else 0, "step_mean": statistics.mean(steps) if steps else 0}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", default="account.Railway12306ChangePassword")
    ap.add_argument("--env-url", default="http://localhost:6800")
    ap.add_argument("--vllm-url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen35")
    ap.add_argument("--sweep", default="1,8,16", help="comma-separated concurrency levels")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--warmup", action="store_true", help="run 1 warmup episode first (GDN JIT + prefix cache)")
    ap.add_argument("--distinct", action="store_true", help="use DISTINCT task ids per episode (defeats prefix-cache confound)")
    args = ap.parse_args()
    levels = [int(x) for x in args.sweep.split(",") if x.strip()]

    tasks = None
    if args.distinct:
        async with MobileGymEnvClient(args.env_url) as c:
            tl = await c.task_list()
        tasks = tl[: max(levels)] if len(tl) >= max(levels) else tl
        print(f"DISTINCT mode: {len(tasks)} distinct tasks, e.g. {tasks[:3]}")

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(base_url=args.vllm_url, timeout=600.0, limits=limits) as vllm:
        if args.warmup:
            print("warmup episode (triggers GDN JIT compile + warms prefix cache)...")
            t0 = time.perf_counter()
            w = await run_episode(-1, args.task_id, vllm, args.env_url, args.model,
                                  args.max_turns, args.max_tokens, args.temperature)
            print(f"  warmup done in {time.perf_counter()-t0:.1f}s (turns={w['turns']}, err={w['error']})")

        results = []
        baseline = None
        for n in levels:
            res = await run_level(n, args, vllm, baseline, tasks)
            if n == 1:
                baseline = res["mean_total"]
            results.append(res)

        print("\n================ SUMMARY ================")
        print(f"{'N':>4} {'wall_s':>8} {'ok':>4} {'fail':>5} {'ep/min':>8} {'overlap':>8} {'gen_s':>7} {'step_s':>7}")
        for r in results:
            print(f"{r['n']:>4} {r['wall']:>8.1f} {r['ok']:>4} {r['failed']:>5} {r['throughput_per_min']:>8.1f} {r['overlap']:>7.2f}x {r['gen_mean']:>7.2f} {r['step_mean']:>7.2f}")


if __name__ == "__main__":
    asyncio.run(main())
