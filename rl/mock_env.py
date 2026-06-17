"""In-memory mock environment for the MobileGym env service.

Lets the full HTTP + RL plumbing (env server, client, smoke test, verl agent
loop) be exercised WITHOUT node, Playwright, or the browser front-end. The
"judge" is a deterministic toy: an episode succeeds if the agent issues a
COMPLETE after at least two non-trivial actions. Swap `--mock` off to use the
real MobileGym browser env (see env_server.py::RealBackend).
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

# 1x1 transparent PNG — zero-dependency fallback if Pillow is unavailable.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

_FAKE_TASKS = [
    "mock.OpenContacts",
    "mock.SendMessage",
    "mock.ToggleWifi",
    "mock.SearchRedbook",
]


def _render_png(text: str) -> bytes:
    """Render a small screenshot with `text`; fall back to a 1x1 PNG."""
    try:
        from PIL import Image, ImageDraw  # type: ignore

        img = Image.new("RGB", (360, 800), (240, 240, 245))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 360, 40], fill=(30, 90, 200))
        d.text((10, 50), text, fill=(20, 20, 20))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return _TINY_PNG


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


@dataclass
class MockSession:
    session_id: str
    task_id: str
    max_steps: int = 15
    step_idx: int = 0
    useful_actions: int = 0
    declared_complete: bool = False
    aborted: bool = False
    done: bool = False
    route: dict = field(default_factory=lambda: {"app": "launcher", "path": "/"})

    @property
    def instruction(self) -> str:
        return f"[MOCK] Complete the task: {self.task_id}"

    def observation(self) -> dict:
        png = _render_png(f"{self.task_id}  step={self.step_idx}  app={self.route['app']}")
        return {"image_url": _data_url(png), "route": dict(self.route), "step_idx": self.step_idx}

    def step(self, action: dict) -> tuple[dict, bool, str | None]:
        at = action.get("action_type", "NOOP")
        self.step_idx += 1
        stop_reason = None
        if at in {"CLICK", "TYPE", "SWIPE", "LONG_PRESS", "AWAKE", "DOUBLE_TAP", "DRAG"}:
            self.useful_actions += 1
            # pretend navigation advanced
            self.route = {"app": self.task_id.split(".")[0], "path": f"/p{self.step_idx}"}
        if at == "COMPLETE":
            self.declared_complete = True
            self.done = True
            stop_reason = "COMPLETE"
        elif at == "ABORT":
            self.aborted = True
            self.done = True
            stop_reason = "ABORT"
        elif self.step_idx >= self.max_steps:
            self.done = True
            stop_reason = "MAX_STEPS"
        return self.observation(), self.done, stop_reason

    def evaluate(self) -> dict:
        success = self.declared_complete and self.useful_actions >= 2 and not self.aborted
        progress = min(self.useful_actions / 3.0, 1.0)
        clean = not self.aborted
        return {
            "success": success,
            "clean": clean,
            "progress": progress,
            "declared_complete": self.declared_complete,
            "issues": [] if success else [{"reason": "mock goal not satisfied"}],
        }


class MockBackend:
    """Session manager mirroring the RealBackend interface."""

    mode = "mock"

    def __init__(self) -> None:
        self._sessions: dict[str, MockSession] = {}
        self._counter = 0

    def task_list(self) -> list[str]:
        return list(_FAKE_TASKS)

    async def reset(self, task_id: str, eval_mode: str, max_steps: int) -> tuple[str, MockSession]:
        self._counter += 1
        sid = f"mock-{self._counter}"
        sess = MockSession(session_id=sid, task_id=task_id, max_steps=max_steps)
        self._sessions[sid] = sess
        return sid, sess

    async def step(self, sid: str, action: dict):
        return self._sessions[sid].step(action)

    async def evaluate(self, sid: str) -> dict:
        return self._sessions[sid].evaluate()

    async def close(self, sid: str) -> None:
        self._sessions.pop(sid, None)

    def get(self, sid: str) -> MockSession:
        return self._sessions[sid]
