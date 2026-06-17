"""FastAPI env service that exposes MobileGym as a step/reset/evaluate HTTP API.

This is the bridge that lets an RL trainer (verl) drive MobileGym over HTTP,
decoupling the GPU training workers from the browser farm — the same shape as
ClawGUI's MobileWorld service.

Run (mock, no browser needed — validates plumbing):
    python -m rl.env_server --mock --port 6800

Run (real MobileGym browser env — needs bench_env + Playwright + a running
front-end, e.g. the nginx gateway at https://localhost:4180):
    python -m rl.env_server --env-url http://localhost:3000 --port 6800

Endpoints: GET /health, GET /task/list, POST /reset, POST /step,
POST /evaluate, POST /close.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os

from fastapi import FastAPI, HTTPException

from rl.reward import judge_to_reward
from rl.schemas import (
    CloseRequest,
    EvaluateRequest,
    EvaluateResponse,
    ObservationModel,
    ResetRequest,
    ResetResponse,
    StepRequest,
    StepResponse,
    TaskListResponse,
)

logger = logging.getLogger("mobilegym.rl.env_server")


# --------------------------------------------------------------------------- #
# Real MobileGym backend (lazy imports so --mock works without Playwright).
# --------------------------------------------------------------------------- #
class RealSession:
    def __init__(self, env, task, init_obs, eval_mode: str, max_steps: int):
        self.env = env
        self.task = task
        self.init_obs = init_obs
        self.last_obs = init_obs
        self.eval_mode = eval_mode
        self.max_steps = max_steps
        self.step_idx = 0
        self.declared_complete = False


class RealBackend:
    mode = "real"

    def __init__(self, env_url: str, headless: bool = True):
        self.env_url = env_url
        self.headless = headless
        self._sessions: dict[str, RealSession] = {}
        self._counter = 0
        self._reset_sem = None  # asyncio.Semaphore, lazily created in the running loop (see reset())
        # lazy-imported handles
        self._registry = None
        self._Controller = None
        self._Evaluator = None

    def _ensure_imports(self):
        if self._registry is not None:
            return
        from bench_env.task.registry import TaskRegistry
        from bench_env.runner.base import Controller, Evaluator

        self._registry = TaskRegistry()
        self._Controller = Controller
        self._Evaluator = Evaluator

    def task_list(self) -> list[str]:
        self._ensure_imports()
        ids: list[str] = []
        for suite in self._registry.list_suites():
            try:
                # list_tasks returns bare names; get_by_id wants "suite.TaskName"
                ids.extend(f"{suite}.{name}" for name in self._registry.list_tasks(suite))
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("list_tasks(%s) failed: %s", suite, e)
        return ids

    @staticmethod
    def _dict_to_action(action: dict):
        from bench_env.env.base import Action, ActionType

        at = str(action.get("action_type", "NOOP")).upper()
        data = dict(action.get("data") or {})
        try:
            atype = ActionType(at)
        except ValueError:
            atype = ActionType.NOOP
            data = {"unknown_action": at}
        return Action(action_type=atype, data=data, raw_response=str(action))

    async def reset(self, task_id: str, eval_mode: str, max_steps: int):
        self._ensure_imports()
        from bench_env.env.mobile_gym import MobileGymEnv

        # Bound concurrent browser cold-starts. verl fires all TBS*GROUP_N episodes' /reset at once
        # (asyncio.gather per AgentLoopWorker), and that many simultaneous page cold-loads saturate the
        # single vite-dev server -> page-ready > 60s -> 500 -> the whole job dies on the first failure.
        # Serialize launches into waves of K so each wave stays in the regime that works; the rest await
        # here (rl/client.py gives /reset a long timeout to cover the queue wait). step() does NOT reload
        # the page, so it is intentionally NOT bounded.
        if self._reset_sem is None:
            k = int(os.getenv("MOBILEGYM_RESET_CONCURRENCY", "8"))
            self._reset_sem = asyncio.Semaphore(k)
            logger.info("reset concurrency capped at %d (MOBILEGYM_RESET_CONCURRENCY)", k)

        env = MobileGymEnv(
            url=self.env_url,
            coord_space="norm_0_1000",
            headless=self.headless,
            delay_after_action=0.5,
            verbose=False,
        )
        async with self._reset_sem:
            await env.start()
            task = self._registry.create_task(task_id)
            init_obs, _ = await self._Controller.setup(env, task, eval_mode=eval_mode)
        self._counter += 1
        sid = f"real-{self._counter}"
        self._sessions[sid] = RealSession(env, task, init_obs, eval_mode, max_steps)
        return sid, self._sessions[sid]

    async def step(self, sid: str, action: dict):
        sess = self._sessions[sid]
        act = self._dict_to_action(action)
        if act.action_type.value == "COMPLETE":
            sess.declared_complete = True
        result = await sess.env.step(act)
        sess.last_obs = result.observation
        sess.step_idx += 1
        done = result.done or sess.step_idx >= sess.max_steps
        stop = result.stop_reason or ("MAX_STEPS" if done and not result.done else None)
        return result.observation, done, stop

    async def evaluate(self, sid: str) -> dict:
        from dataclasses import replace as dc_replace
        from types import SimpleNamespace

        sess = self._sessions[sid]
        # Re-fetch final state for reliable judging (mirrors Controller.run).
        try:
            final_state = await sess.env.get_state(
                required_apps=list(sess.task.apps) if sess.task.apps else None
            )
            sess.last_obs = dc_replace(sess.last_obs, state=final_state)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("final get_state failed: %s", e)

        exec_shim = SimpleNamespace(
            agent_answer=getattr(sess.env, "agent_answer", None),
            agent_message=getattr(sess.env, "agent_message", None),
            stop_reason=None,
        )
        evaluator = self._Evaluator(judge_mode="state", eval_mode=sess.eval_mode)
        jr = evaluator._evaluate_with_state(sess.task, sess.init_obs, sess.last_obs, exec_shim)
        return {
            "success": bool(jr.success),
            "clean": bool(jr.clean),
            "progress": float(jr.progress),
            "declared_complete": sess.declared_complete,
            "issues": list(jr.issues),
        }

    async def close(self, sid: str) -> None:
        sess = self._sessions.pop(sid, None)
        if sess is not None:
            try:
                await sess.env.close()
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("env.close failed: %s", e)


# --------------------------------------------------------------------------- #
# FastAPI app factory
# --------------------------------------------------------------------------- #
def build_app(backend) -> FastAPI:
    app = FastAPI(title="MobileGym RL Env Service", version="0.1.0")

    @app.get("/health")
    async def health():
        return {"status": "ok", "mode": backend.mode}

    @app.get("/task/list", response_model=TaskListResponse)
    async def task_list():
        return TaskListResponse(task_ids=backend.task_list())

    @app.post("/reset", response_model=ResetResponse)
    async def reset(req: ResetRequest):
        sid, sess = await backend.reset(req.task_id, req.eval_mode, req.max_steps)
        obs = sess.observation() if hasattr(sess, "observation") else _obs_dict(sess.init_obs)
        instruction = sess.instruction if hasattr(sess, "instruction") else _instruction(sess)
        return ResetResponse(
            session_id=sid,
            instruction=instruction,
            observation=ObservationModel(**obs),
        )

    @app.post("/step", response_model=StepResponse)
    async def step(req: StepRequest):
        try:
            obs, done, stop = await backend.step(req.session_id, req.action.model_dump())
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown session_id")
        obs_dict = obs if isinstance(obs, dict) else _obs_dict(obs)
        return StepResponse(
            observation=ObservationModel(**obs_dict),
            done=done,
            stop_reason=stop,
            step_idx=obs_dict.get("step_idx", 0),
        )

    @app.post("/evaluate", response_model=EvaluateResponse)
    async def evaluate(req: EvaluateRequest):
        try:
            comp = await backend.evaluate(req.session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown session_id")
        reward = judge_to_reward(
            success=comp["success"],
            clean=comp["clean"],
            progress=comp["progress"],
            declared_complete=comp.get("declared_complete", False),
        )
        return EvaluateResponse(
            success=comp["success"],
            clean=comp["clean"],
            progress=comp["progress"],
            passed=comp["success"] and comp["clean"],
            reward=reward,
            declared_complete=comp.get("declared_complete", False),
            issues=comp.get("issues", []),
        )

    @app.post("/close")
    async def close(req: CloseRequest):
        await backend.close(req.session_id)
        return {"ok": True}

    return app


# Helpers for the RealBackend (whose obs is a bench_env Observation object).
def _obs_dict(obs) -> dict:
    return {
        "image_url": getattr(obs, "image_data_url", "") or "",
        "route": dict(getattr(obs, "route", {}) or {}),
        "step_idx": getattr(obs, "step_idx", 0),
    }


def _instruction(sess) -> str:
    return getattr(sess.task, "description", "") or ""


def main():
    ap = argparse.ArgumentParser(description="MobileGym RL env service")
    ap.add_argument("--mock", action="store_true", help="use the in-memory mock backend (no browser)")
    ap.add_argument("--env-url", default="http://localhost:3000", help="MobileGym front-end URL (real mode)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=6800)
    ap.add_argument("--headed", action="store_true", help="run the browser headed (real mode debug)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO)
    if args.mock:
        from rl.mock_env import MockBackend

        backend = MockBackend()
        logger.info("Starting MOCK env service on %s:%d", args.host, args.port)
    else:
        backend = RealBackend(env_url=args.env_url, headless=not args.headed)
        logger.info("Starting REAL env service on %s:%d (env-url=%s)", args.host, args.port, args.env_url)

    import uvicorn

    uvicorn.run(build_app(backend), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
