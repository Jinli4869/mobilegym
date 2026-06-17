"""M0 smoke test: drive full MobileGym episodes through the env service with a
random policy, sequentially and in parallel, and check the reward plumbing.

This validates the whole bridge (HTTP contract + reward shaping + concurrency)
end-to-end WITHOUT a GPU and — against `--mock` — without a browser.

Usage:
    # terminal 1
    python -m rl.env_server --mock --port 6800
    # terminal 2
    python -m rl.smoke_test --base-url http://localhost:6800 --episodes 4 --parallel 3

Exit code 0 means the bridge works.
"""

from __future__ import annotations

import argparse
import asyncio
import random

from rl.client import MobileGymEnvClient

# A small random policy over the action vocabulary, biased toward useful
# actions and an eventual COMPLETE so episodes terminate and rewards vary.
_ACTION_SPACE = ["CLICK", "CLICK", "TYPE", "SWIPE", "BACK", "COMPLETE"]


def _random_action(step: int) -> dict:
    at = "COMPLETE" if step >= 4 and random.random() < 0.6 else random.choice(_ACTION_SPACE)
    if at in {"CLICK"}:
        return {"action_type": at, "data": {"point": [random.randint(0, 1000), random.randint(0, 1000)]}}
    if at == "TYPE":
        return {"action_type": at, "data": {"value": "hello"}}
    if at == "SWIPE":
        return {"action_type": at, "data": {"point1": [500, 800], "point2": [500, 200]}}
    if at == "COMPLETE":
        return {"action_type": at, "data": {"return": "done"}}
    return {"action_type": at, "data": {}}


async def run_one(client: MobileGymEnvClient, task_id: str, max_steps: int, idx: int) -> dict:
    info = await client.reset(task_id, eval_mode="grounded", max_steps=max_steps)
    sid = info["session_id"]
    assert info["observation"]["image_url"].startswith("data:image"), "obs missing image_url"
    step = 0
    done = False
    while not done and step < max_steps:
        action = _random_action(step)
        res = await client.step(sid, action)
        done = res["done"]
        step += 1
    ev = await client.evaluate(sid)
    await client.close(sid)
    assert -1.0 <= ev["reward"] <= 1.0, f"reward out of range: {ev['reward']}"
    print(
        f"  [ep {idx}] task={task_id:<22} steps={step:>2} "
        f"success={ev['success']!s:<5} progress={ev['progress']:.2f} "
        f"clean={ev['clean']!s:<5} reward={ev['reward']:+.2f}"
    )
    return ev


async def main_async(base_url: str, episodes: int, parallel: int, max_steps: int) -> int:
    async with MobileGymEnvClient(base_url) as client:
        health = await client.health()
        print(f"env service: {health}")
        tasks = await client.task_list()
        assert tasks, "no tasks returned by /task/list"
        print(f"/task/list -> {len(tasks)} tasks, e.g. {tasks[:3]}")

        print("\n[1] sequential episodes")
        seq = []
        for i in range(episodes):
            seq.append(await run_one(client, random.choice(tasks), max_steps, i))

        print(f"\n[2] {parallel} parallel episodes (concurrency check)")
        results = await asyncio.gather(
            *[run_one(client, random.choice(tasks), max_steps, 100 + i) for i in range(parallel)]
        )

        all_ev = seq + list(results)
        avg = sum(e["reward"] for e in all_ev) / len(all_ev)
        n_succ = sum(1 for e in all_ev if e["success"])
        print(f"\nSUMMARY: {len(all_ev)} episodes, success={n_succ}, mean_reward={avg:+.3f}")
        print("M0 OK ✅  — bridge + reward + concurrency verified")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:6800")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    raise SystemExit(asyncio.run(main_async(args.base_url, args.episodes, args.parallel, args.max_steps)))


if __name__ == "__main__":
    main()
