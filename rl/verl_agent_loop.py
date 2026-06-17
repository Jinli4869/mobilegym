"""MobileGymAgentLoop — a verl 0.9 multi-turn agent loop that trains a Qwen
vision-language GUI agent against the MobileGym env service.

It is the RL-side counterpart of rl/env_server.py. The multi-turn token /
image bookkeeping mirrors verl's own ``tool_agent_loop`` so the assembled
``input_ids`` stay consistent with ``multi_modal_data`` for ``get_rope_index``:

    reset env (HTTP) -> first screenshot
    turn 0 prompt = apply_chat_template(messages, images=[screenshot_0])
    loop:
        generate(prompt_ids, image_data)            # policy (colocated vLLM)
        append generated tokens (response_mask=1)
        parse action -> env.step(HTTP) -> new screenshot
        if done: break
        obs_ids = apply_chat_template([obs_msg], images=[new_screenshot],
                                      remove_system_prompt=True)   # <-- key
        append obs_ids (response_mask=0); image_data.append(new_screenshot)
    evaluate(HTTP) -> scalar reward -> AgentLoopOutput.reward_score

Select with ``actor_rollout_ref.rollout.agent.default_agent_loop=mobile_gym_agent``
(registered via rl/configs/agent_loops.yaml).
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from rl.action_parse import SYSTEM_PROMPT, is_terminal, parse_action_text
from rl.client import MobileGymEnvClient

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Cap screenshot resolution fed to the VLM. Coordinates are normalized
# (norm_0_1000), so downscaling does not affect action grounding; it just
# bounds the vision-token count (and the multi-turn sequence length).
_MAX_IMAGE_SIDE = int(os.getenv("MOBILEGYM_MAX_IMAGE_SIDE", "768"))


def _data_url_to_pil(data_url: str):
    from io import BytesIO

    from PIL import Image

    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    w, h = img.size
    scale = _MAX_IMAGE_SIDE / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    return img


@register("mobile_gym_agent")
class MobileGymAgentLoop(AgentLoopBase):
    """Multi-turn GUI agent loop over the MobileGym env service."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        env_cfg = getattr(self.config, "env", None)
        self.env_server_url = getattr(env_cfg, "server_url", None) or os.getenv(
            "MOBILEGYM_ENV_URL", "http://localhost:6800"
        )
        self.max_turns = int(getattr(env_cfg, "max_turns", 8)) if env_cfg else 8
        self.eval_mode = getattr(env_cfg, "eval_mode", "grounded") if env_cfg else "grounded"

    @staticmethod
    def _obs_messages(text: str) -> list[dict]:
        return [{"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}]}]

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        task_id = kwargs.get("task_id") or (kwargs.get("extra_info") or {}).get("task_id")
        metrics: dict[str, Any] = {}

        client = MobileGymEnvClient(self.env_server_url)
        image_data: list[Any] = []
        prompt_ids: list[int] = []
        cur_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        assistant_turns = 0
        reward_score = 0.0
        session_id = None
        # Per-episode RL metrics surfaced to wandb via verl's reward_extra_info path
        # (verl AgentLoopOutput.metrics is a fixed 4-field Pydantic model and would
        # drop these; reward_extra_info keys flow to non_tensor_batch + validation
        # metrics -> e.g. val-core/mobilegym/success/mean@1). Keys kept stable so the
        # per-episode array schema is consistent across the batch. "aborted"=1.0 marks an
        # episode the env/transport killed mid-run (degraded to a zero-reward sample).
        reward_extra: dict[str, float] = {"success": 0.0, "progress": 0.0, "clean": 1.0, "passed": 0.0, "aborted": 0.0}

        try:
            info = await client.reset(task_id, eval_mode=self.eval_mode, max_steps=self.max_turns)
            session_id = info["session_id"]
            instruction = info.get("instruction", "")
            image_data.append(_data_url_to_pil(info["observation"]["image_url"]))
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": f"Task: {instruction}"}, {"type": "image"}]},
            ]
            # turn-0 prompt (becomes AgentLoopOutput.prompt_ids)
            prompt_ids = await self.apply_chat_template(messages, images=list(image_data))
            cur_ids = list(prompt_ids)

            for turn in range(self.max_turns):
                with simple_timer("generate_sequences", metrics):
                    out: TokenOutput = await self.server_manager.generate(
                        request_id=uuid4().hex,
                        prompt_ids=cur_ids,
                        sampling_params=sampling_params,
                        image_data=list(image_data),
                    )
                gen_ids = out.token_ids
                cur_ids += gen_ids
                response_mask += [1] * len(gen_ids)  # model tokens -> loss
                if out.log_probs:
                    response_logprobs += out.log_probs
                assistant_turns += 1

                action = parse_action_text(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
                step_res = await client.step(session_id, action)
                if step_res["done"] or is_terminal(action):
                    break
                if len(response_mask) >= self.response_length:
                    break

                # observation turn: tokenize the DELTA with remove_system_prompt so
                # the running input_ids image-token count matches image_data.
                new_img = _data_url_to_pil(step_res["observation"]["image_url"])
                obs_ids = await self.apply_chat_template(
                    self._obs_messages(f"Screen after step {step_res.get('step_idx', turn + 1)}."),
                    images=[new_img],
                    remove_system_prompt=True,
                )
                if len(response_mask) + len(obs_ids) >= self.response_length:
                    break
                image_data.append(new_img)
                cur_ids += obs_ids
                response_mask += [0] * len(obs_ids)  # env tokens -> no loss
                if response_logprobs:
                    response_logprobs += [0.0] * len(obs_ids)

            ev = await client.evaluate(session_id)
            reward_score = float(ev["reward"])
            reward_extra = {
                "success": float(ev["success"]),
                "progress": float(ev["progress"]),
                "clean": float(ev["clean"]),
                "passed": float(ev.get("passed", ev["success"] and ev["clean"])),
                "aborted": 0.0,
            }
            metrics["mg_success"] = float(ev["success"])
            metrics["mg_progress"] = float(ev["progress"])
        except Exception as exc:
            # One episode hitting a transient env/transport failure (e.g. a Chromium
            # renderer crash that severs a /step connection, after client-side retries are
            # exhausted) must NOT kill the rollout: the whole TBS*GROUP_N batch runs via
            # asyncio.gather, so a raise here would propagate through generate_sequences
            # into fit(). Degrade this episode to an aborted, zero-reward trajectory — a
            # well-formed member of the GRPO group whose advantage just lowers the group
            # baseline. The abort rate is surfaced (reward_extra["aborted"]) so a SYSTEMIC
            # failure (vs. an occasional blip) shows up loudly instead of silently stalling.
            logger.warning("episode aborted (task=%s session=%s): %r", task_id, session_id, exc)
            reward_extra["aborted"] = 1.0
        finally:
            if session_id is not None:
                try:
                    await client.close(session_id)
                except Exception:
                    pass
            await client.aclose()

        if not prompt_ids:
            # reset failed before the turn-0 prompt existed -> synthesize a minimal
            # text-only prompt so this aborted sample is still a well-formed batch member.
            fallback_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": f"Task: {task_id}"}]},
            ]
            prompt_ids = await self.apply_chat_template(fallback_messages, images=[])
            cur_ids = list(prompt_ids)
            image_data = []

        response_ids = cur_ids[len(prompt_ids):] if prompt_ids else []
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=response_logprobs[: self.response_length] if response_logprobs else None,
            multi_modal_data={"images": image_data} if image_data else None,
            reward_score=reward_score,
            num_turns=assistant_turns + 1,
            metrics=metrics,
            extra_fields={
                "task_id": task_id,
                "turn_scores": [],
                "tool_rewards": [],
                "reward_extra_info": reward_extra,  # -> non_tensor_batch + val-core/mobilegym/{success,progress,clean,passed}
            },
        )
