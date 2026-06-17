"""Scalar reward shaping for MobileGym RL.

MobileGym's judge returns *structured* components (success / clean / progress),
not a single scalar. This module turns a JudgeResult-like object into the dense
scalar reward used for GRPO, following the MobileGym / ClawGUI formula:

    reward = success + progress_bonus - side_effect_penalty - false_completion_penalty

The defaults are intentionally conservative; tune via RewardConfig.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    success_weight: float = 1.0
    # progress is only rewarded when the task is NOT fully solved, so a solved
    # episode does not get double-counted (success already == 1.0).
    progress_weight: float = 0.3
    # penalty when the agent changed state it should not have (clean == False)
    side_effect_penalty: float = 0.5
    # penalty when the agent declared COMPLETE but the goal was not met
    false_completion_penalty: float = 0.5
    clip_min: float = -1.0
    clip_max: float = 1.0


def judge_to_reward(
    *,
    success: bool,
    clean: bool,
    progress: float,
    declared_complete: bool = False,
    cfg: RewardConfig | None = None,
) -> float:
    """Map judge components to a scalar reward.

    Args:
        success: goal fully achieved.
        clean: no unexpected side effects.
        progress: fraction of goal checks passed in [0, 1].
        declared_complete: the agent emitted a COMPLETE action this episode.
        cfg: weights/clipping.
    """
    cfg = cfg or RewardConfig()
    r = 0.0
    if success:
        r += cfg.success_weight
    else:
        r += cfg.progress_weight * max(0.0, min(1.0, progress))
        # false completion: said "done" but goal not met
        if declared_complete:
            r -= cfg.false_completion_penalty
    if not clean:
        r -= cfg.side_effect_penalty
    return float(max(cfg.clip_min, min(cfg.clip_max, r)))
