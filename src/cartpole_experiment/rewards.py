"""训练奖励；评价指标不得调用塑形累计奖励代替原生回报。"""

from __future__ import annotations

import math
from typing import Sequence

from .errors import ContractValidationError


NATIVE_REWARD = "native"
POSITION_ANGLE_REWARD = "position_angle"
X_NORMALIZATION = 2.4
THETA_NORMALIZATION_RADIANS = 0.20943951023931953


def compute_train_reward(
    reward_mode: str,
    *,
    next_observation: Sequence[float],
    raw_reward: float,
    terminated: bool,
) -> float:
    """根据下一状态和真实 ``terminated`` 计算训练奖励。"""

    if not isinstance(reward_mode, str):
        raise ContractValidationError("reward_mode 必须是字符串")
    if not isinstance(terminated, bool):
        raise ContractValidationError("terminated 必须是布尔值")
    _require_finite(raw_reward, "raw_reward")

    if reward_mode == NATIVE_REWARD:
        return float(raw_reward)
    if reward_mode != POSITION_ANGLE_REWARD:
        raise ContractValidationError(f"未知 reward_mode: {reward_mode}")

    observation = _observation(next_observation)
    if terminated:
        return -1.0
    x_norm = _clip(observation[0] / X_NORMALIZATION, -1.0, 1.0)
    theta_norm = _clip(observation[2] / THETA_NORMALIZATION_RADIANS, -1.0, 1.0)
    reward = 1.0 - 0.5 * x_norm * x_norm - 0.5 * theta_norm * theta_norm
    return float(reward)


def _require_finite(value: float, field_name: str) -> None:
    if value is None or isinstance(value, (bool, str, bytes)):
        raise ContractValidationError(f"{field_name} 必须是有限数值")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"{field_name} 必须是有限数值") from exc
    if not math.isfinite(numeric):
        raise ContractValidationError(f"{field_name} 必须是有限数值")


def _observation(value: Sequence[float]) -> tuple[float, float, float, float]:
    if len(value) != 4:
        raise ContractValidationError("next_observation 必须恰好包含 4 个元素")
    result = tuple(float(item) for item in value)
    for index, item in enumerate(result):
        if not math.isfinite(item):
            raise ContractValidationError(f"next_observation[{index}] 必须是有限数")
    return result  # type: ignore[return-value]


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))
