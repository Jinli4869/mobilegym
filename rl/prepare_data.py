"""Build the verl RLHFDataset parquet for MobileGym GRPO.

Each row = one task instance (a "prompt"). GRPO forms a group by sampling
``rollout.n`` rollouts of the SAME row. The MobileGymAgentLoop ignores the text
prompt body and instead resets the env by ``task_id``; we still emit a minimal
``prompt`` column because verl's data pipeline expects one.

Task ids are pulled from a running env service (/task/list), so this works
against both --mock and the real backend.

    python -m rl.prepare_data --env-url http://localhost:6800 \
        --out data/mobilegym_train.parquet --limit 64
"""

from __future__ import annotations

import argparse

import httpx
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-url", default="http://localhost:6800")
    ap.add_argument("--out", default="data/mobilegym_train.parquet")
    ap.add_argument("--limit", type=int, default=0, help="cap number of tasks (0 = all)")
    ap.add_argument("--repeat", type=int, default=1, help="duplicate each task N times")
    args = ap.parse_args()

    task_ids = httpx.get(f"{args.env_url.rstrip('/')}/task/list", timeout=30).json()["task_ids"]
    if args.limit:
        task_ids = task_ids[: args.limit]
    task_ids = task_ids * args.repeat

    rows = []
    for tid in task_ids:
        rows.append(
            {
                "data_source": "mobilegym",
                # minimal placeholder prompt; the agent loop drives the env by task_id
                "prompt": [{"role": "user", "content": f"Complete MobileGym task: {tid}"}],
                "agent_name": "mobile_gym_agent",
                "task_id": tid,
                "extra_info": {"task_id": tid},
                "reward_model": {"style": "rule", "ground_truth": ""},
            }
        )

    df = pd.DataFrame(rows)
    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"wrote {len(df)} rows -> {args.out}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
