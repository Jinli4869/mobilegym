"""HTTP request/response schemas for the MobileGym env service.

This is the MobileGym equivalent of ClawGUI's "MobileWorld" HTTP contract:
the RL trainer (verl agent loop) is a thin client; the browser/judge live
behind this service.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ObservationModel(BaseModel):
    image_url: str = ""           # data:image/...;base64,... (VLM-ready)
    route: dict[str, Any] = Field(default_factory=dict)
    step_idx: int = 0


class ResetRequest(BaseModel):
    task_id: str
    eval_mode: str = "grounded"   # "grounded" | "text"
    max_steps: int = 15


class ResetResponse(BaseModel):
    session_id: str
    instruction: str
    observation: ObservationModel
    done: bool = False


class ActionModel(BaseModel):
    action_type: str
    data: dict[str, Any] = Field(default_factory=dict)


class StepRequest(BaseModel):
    session_id: str
    action: ActionModel


class StepResponse(BaseModel):
    observation: ObservationModel
    done: bool = False
    stop_reason: str | None = None
    step_idx: int = 0


class EvaluateRequest(BaseModel):
    session_id: str


class EvaluateResponse(BaseModel):
    success: bool = False
    clean: bool = True
    progress: float = 0.0
    passed: bool = False
    reward: float = 0.0
    declared_complete: bool = False
    issues: list[dict[str, Any]] = Field(default_factory=list)


class TaskListResponse(BaseModel):
    task_ids: list[str]


class CloseRequest(BaseModel):
    session_id: str
