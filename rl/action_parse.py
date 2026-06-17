"""Prompt + action parsing for the MobileGym GUI agent.

This module is intentionally dependency-free (no bench_env / verl imports) so it
can be used both inside the verl agent loop (on GPU workers) and by the env
server. It converts the policy's text output into a normalized *action dict*:

    {"action_type": "CLICK", "data": {"point": [500, 600]}}

The env server then maps this dict onto a real ``bench_env.env.base.Action``.

Coordinates are in MobileGym's default ``norm_0_1000`` space (0..1000).
"""

from __future__ import annotations

import json
import re
from typing import Any

# The 16-action vocabulary (subset most policies emit). Kept in sync with
# bench_env/env/base.py::ActionType.
VALID_ACTIONS = {
    "CLICK", "DOUBLE_TAP", "LONG_PRESS", "TYPE", "SWIPE", "DRAG",
    "BACK", "HOME", "RECENT", "ENTER", "WAIT", "AWAKE", "ANSWER",
    "COMPLETE", "ABORT", "INFO", "NOOP",
}

SYSTEM_PROMPT = """You are a mobile GUI agent operating an Android-style phone. \
You see a screenshot each turn and must output exactly ONE action as a JSON object.

Coordinates are normalized integers in [0, 1000] (x = left→right, y = top→bottom).

Action schema (output ONE of):
  {"action_type": "CLICK", "data": {"point": [x, y]}}
  {"action_type": "LONG_PRESS", "data": {"point": [x, y]}}
  {"action_type": "TYPE", "data": {"value": "text", "point": [x, y]}}
  {"action_type": "SWIPE", "data": {"point1": [x, y], "point2": [x, y]}}
  {"action_type": "BACK", "data": {}}
  {"action_type": "HOME", "data": {}}
  {"action_type": "WAIT", "data": {"value": 1.0}}
  {"action_type": "AWAKE", "data": {"value": "app_id"}}
  {"action_type": "ANSWER", "data": {"value": "your answer"}}
  {"action_type": "COMPLETE", "data": {"return": "done"}}
  {"action_type": "ABORT", "data": {"value": "reason"}}

Think briefly, then output the JSON action on its own line. Output COMPLETE when \
the task is finished, ABORT if it is impossible."""

_BRACKET_RE = re.compile(
    r"\b(CLICK|DOUBLE_TAP|LONG_PRESS|BACK|HOME|RECENT|ENTER|COMPLETE|ABORT)\b"
    r"(?:[^\d\-]*(-?\d+)[^\d\-]+(-?\d+))?",
    re.IGNORECASE,
)


def _coerce_point(v: Any) -> list[int] | None:
    if isinstance(v, (list, tuple)) and len(v) == 2:
        try:
            return [int(round(float(v[0]))), int(round(float(v[1])))]
        except (TypeError, ValueError):
            return None
    return None


def _normalize(action_type: str, raw: dict) -> dict:
    """Build the canonical {action_type, data} dict from loosely-keyed fields."""
    at = action_type.upper()
    if at not in VALID_ACTIONS:
        return {"action_type": "NOOP", "data": {"unknown_action": action_type}}
    data: dict[str, Any] = {}
    # accept several common key spellings from different model schemas
    pt = _coerce_point(raw.get("point") or raw.get("coordinate") or raw.get("start_point"))
    pt2 = _coerce_point(raw.get("point2") or raw.get("coordinate2") or raw.get("end_point"))
    if at in {"CLICK", "DOUBLE_TAP", "LONG_PRESS"} and pt:
        data["point"] = pt
    elif at == "TYPE":
        data["value"] = str(raw.get("value") or raw.get("text") or "")
        if pt:
            data["point"] = pt
    elif at in {"SWIPE", "DRAG"} and pt and pt2:
        data["point1"], data["point2"] = pt, pt2
    elif at == "WAIT":
        try:
            data["value"] = float(raw.get("value", 1.0))
        except (TypeError, ValueError):
            data["value"] = 1.0
    elif at in {"AWAKE", "ANSWER", "ABORT", "INFO"}:
        data["value"] = str(raw.get("value") or raw.get("text") or "")
    elif at == "COMPLETE":
        data["return"] = str(raw.get("return") or raw.get("value") or "done")
    return {"action_type": at, "data": data}


def parse_action_text(text: str) -> dict:
    """Parse a model response into a canonical action dict.

    Tolerant: tries a JSON object first, then a bracket/keyword fallback,
    finally NOOP so a malformed turn never crashes the rollout.
    """
    if not text:
        return {"action_type": "NOOP", "data": {}}

    # 1) JSON object anywhere in the text (last one wins — usually the final answer)
    candidates = re.findall(r"\{[^{}]*\}", text, re.DOTALL)
    for blob in reversed(candidates):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        at = obj.get("action_type") or obj.get("action") or obj.get("type")
        if at:
            inner = obj.get("data") if isinstance(obj.get("data"), dict) else obj
            return _normalize(str(at), inner)

    # 2) bracket/keyword fallback: "CLICK 500 600", "[BACK]", "COMPLETE"
    m = _BRACKET_RE.search(text)
    if m:
        at = m.group(1).upper()
        raw: dict[str, Any] = {}
        if m.group(2) and m.group(3):
            raw["point"] = [int(m.group(2)), int(m.group(3))]
        return _normalize(at, raw)

    return {"action_type": "NOOP", "data": {}}


def is_terminal(action: dict) -> bool:
    return action.get("action_type") in {"COMPLETE", "ABORT"}
