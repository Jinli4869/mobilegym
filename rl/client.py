"""Async HTTP client for the MobileGym env service.

Used by the smoke test and by the verl agent loop. Thin wrapper over httpx.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

# /reset can queue behind the env-service's reset-concurrency semaphore (browser cold-starts are
# serialized into waves so a 128-ep/step burst doesn't saturate the single vite-dev server), so its
# request may sit open far longer than a normal call. Give it a generous, env-tunable timeout.
_RESET_TIMEOUT = float(os.getenv("MOBILEGYM_RESET_TIMEOUT", "900"))

# The env service drives a real browser, so a single /step|/evaluate|/close can hit a transient
# transport break (e.g. a Chromium renderer crash severs the connection mid-request -> httpx.ReadError).
# One such blip in any of the 128 concurrently-running episodes would otherwise propagate out of
# generate_sequences and kill the whole training run. Retry transport-level failures a few times with
# linear backoff. An httpx.HTTPStatusError (a real 4xx/5xx from the service) is NOT retried — it
# surfaces to the agent loop, which degrades that one episode to an aborted trajectory.
_STEP_RETRIES = int(os.getenv("MOBILEGYM_STEP_RETRIES", "3"))
_RETRY_BACKOFF = float(os.getenv("MOBILEGYM_RETRY_BACKOFF", "0.5"))


class MobileGymEnvClient:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "MobileGymEnvClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def health(self) -> dict[str, Any]:
        r = await self._client.get("/health")
        r.raise_for_status()
        return r.json()

    async def task_list(self) -> list[str]:
        r = await self._client.get("/task/list")
        r.raise_for_status()
        return r.json()["task_ids"]

    async def reset(self, task_id: str, eval_mode: str = "grounded", max_steps: int = 15) -> dict[str, Any]:
        r = await self._client.post(
            "/reset",
            json={"task_id": task_id, "eval_mode": eval_mode, "max_steps": max_steps},
            timeout=_RESET_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()

    async def _post_with_retry(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
        check_status: bool = True,
    ) -> httpx.Response:
        for attempt in range(_STEP_RETRIES + 1):
            try:
                if timeout is None:
                    r = await self._client.post(path, json=payload)
                else:
                    r = await self._client.post(path, json=payload, timeout=timeout)
                if check_status:
                    r.raise_for_status()
                return r
            except httpx.TransportError:
                if attempt >= _STEP_RETRIES:
                    raise
                await asyncio.sleep(_RETRY_BACKOFF * (attempt + 1))

    async def step(self, session_id: str, action: dict[str, Any]) -> dict[str, Any]:
        r = await self._post_with_retry("/step", {"session_id": session_id, "action": action})
        return r.json()

    async def evaluate(self, session_id: str) -> dict[str, Any]:
        r = await self._post_with_retry("/evaluate", {"session_id": session_id})
        return r.json()

    async def close(self, session_id: str) -> None:
        # best-effort cleanup: retry transport blips, but tolerate a non-200
        await self._post_with_retry("/close", {"session_id": session_id}, check_status=False)
