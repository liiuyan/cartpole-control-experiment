"""离散化 Q-learning 控制器。"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import Transition
from .errors import ContractValidationError


class QLearningController:
    """后续实现必须遵循共享 Controller/Learner 协议。"""

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        self.params = _validate_params(params)
        if type(seed) is not int or seed < 0:
            raise ContractValidationError("Q-learning seed 必须是非负 Python int")
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((*self.params["bins"], 2), dtype=np.float64)
        self.global_step = 0
        self.update_count = 0

    def act(self, observation: Sequence[float], explore: bool) -> int:
        state = discretize_observation(
            observation,
            bins=self.params["bins"],
            bounds=self.params["bounds"],
        )
        if explore and self.rng.random() < self.epsilon(self.global_step):
            return int(self.rng.integers(0, 2))
        return self._greedy_action(state)

    def learn(self, transition: Transition) -> Mapping[str, float | None]:
        state = discretize_observation(
            transition.observation,
            bins=self.params["bins"],
            bounds=self.params["bounds"],
        )
        next_state = discretize_observation(
            transition.next_observation,
            bins=self.params["bins"],
            bounds=self.params["bounds"],
        )
        old_value = float(self.q_table[state + (transition.action,)])
        if transition.terminated:
            target = transition.train_reward
        else:
            target = transition.train_reward + self.params["gamma"] * float(
                np.max(self.q_table[next_state])
            )
        new_value = td_update(old_value, target, self.params["alpha"])
        td_error = target - old_value
        self.q_table[state + (transition.action,)] = new_value
        self.global_step += 1
        self.update_count += 1
        return {
            "epsilon": self.epsilon(self.global_step),
            "alpha": self.params["alpha"],
            "td_error": float(td_error),
            "loss": None,
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ContractValidationError(f"检查点已存在，拒绝覆盖: {destination}")
        tmp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        payload = {
            "algorithm": "q_learning",
            "params": _jsonable(self.params),
            "params_sha256": params_sha256(self.params),
            "seed": self.seed,
            "global_step": self.global_step,
            "update_count": self.update_count,
            "rng_state_json": json.dumps(self.rng.bit_generator.state, sort_keys=True),
        }
        try:
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, q_table=self.q_table, metadata=json.dumps(payload))
            tmp.replace(destination)
        finally:
            if tmp.exists():
                tmp.unlink()

    def load(self, path: str | Path) -> None:
        with np.load(Path(path), allow_pickle=False) as checkpoint:
            q_table = checkpoint["q_table"]
            metadata = json.loads(str(checkpoint["metadata"].item()))
        if metadata.get("algorithm") != "q_learning":
            raise ContractValidationError("检查点算法不是 q_learning")
        if metadata.get("params_sha256") != params_sha256(self.params):
            raise ContractValidationError("检查点参数指纹与当前控制器不一致")
        if tuple(q_table.shape) != tuple(self.q_table.shape):
            raise ContractValidationError("检查点 Q 表形状不匹配")
        if not np.all(np.isfinite(q_table)):
            raise ContractValidationError("检查点 Q 表包含非有限数")
        self.q_table = np.array(q_table, dtype=np.float64, copy=True)
        self.seed = int(metadata["seed"])
        self.global_step = int(metadata["global_step"])
        self.update_count = int(metadata["update_count"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = json.loads(metadata["rng_state_json"])

    def epsilon(self, step: int | None = None) -> float:
        t = self.global_step if step is None else step
        return linear_epsilon(
            t,
            start=self.params["epsilon_start"],
            end=self.params["epsilon_end"],
            decay_steps=self.params["epsilon_decay_steps"],
        )

    def _greedy_action(self, state: tuple[int, int, int, int]) -> int:
        q_values = self.q_table[state]
        max_value = np.max(q_values)
        candidates = np.flatnonzero(q_values == max_value)
        return int(self.rng.choice(candidates))


def discretize_observation(
    observation: Sequence[float],
    *,
    bins: Sequence[int],
    bounds: Sequence[Sequence[float]],
) -> tuple[int, int, int, int]:
    """按预注册 clip-floor 公式离散化四维 CartPole 状态。"""

    if len(observation) != 4 or len(bins) != 4 or len(bounds) != 4:
        raise ContractValidationError("observation、bins 和 bounds 都必须是四维")
    indices: list[int] = []
    for dim, (value, bin_count, interval) in enumerate(zip(observation, bins, bounds)):
        if type(bin_count) is not int or bin_count <= 0:
            raise ContractValidationError("bins 必须包含正整数")
        if len(interval) != 2:
            raise ContractValidationError("每个 bounds 条目必须是 [low, high]")
        low = float(interval[0])
        high = float(interval[1])
        numeric = float(value)
        if not all(math.isfinite(item) for item in (low, high, numeric)):
            raise ContractValidationError(f"第 {dim} 维状态或边界必须是有限数")
        if not low < high:
            raise ContractValidationError("bounds 必须满足 low < high")
        clipped = min(high, max(low, numeric))
        boundaries = [low + k * (high - low) / bin_count for k in range(1, bin_count)]
        raw = int(np.searchsorted(boundaries, clipped, side="right"))
        indices.append(min(bin_count - 1, max(0, raw)))
    return tuple(indices)  # type: ignore[return-value]


def linear_epsilon(step: int, *, start: float, end: float, decay_steps: int) -> float:
    if type(step) is not int or step < 0:
        raise ContractValidationError("epsilon step 必须是非负 Python int")
    if decay_steps <= 0:
        raise ContractValidationError("epsilon_decay_steps 必须为正数")
    if step >= decay_steps:
        return float(end)
    ratio = min(step / decay_steps, 1.0)
    return float(start + (end - start) * ratio)


def td_update(old_value: float, target: float, alpha: float) -> float:
    for field_name, value in (
        ("old_value", old_value),
        ("target", target),
        ("alpha", alpha),
    ):
        if not math.isfinite(float(value)):
            raise ContractValidationError(f"{field_name} 必须是有限数")
    return float(old_value + alpha * (target - old_value))


def params_sha256(params: Mapping[str, Any]) -> str:
    payload = json.dumps(_jsonable(params), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_params(params: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "bins",
        "bounds",
        "state_order",
        "discretization",
        "q_initialization",
        "greedy_tie_breaking",
        "alpha",
        "gamma",
        "epsilon_schedule",
        "epsilon_start",
        "epsilon_end",
        "epsilon_decay_steps",
    }
    if set(params) != required:
        raise ContractValidationError("Q-learning 参数字段集合不正确")
    result = {
        "bins": tuple(int(item) for item in params["bins"]),
        "bounds": tuple(tuple(float(value) for value in pair) for pair in params["bounds"]),
        "state_order": tuple(params["state_order"]),
        "discretization": params["discretization"],
        "q_initialization": params["q_initialization"],
        "greedy_tie_breaking": params["greedy_tie_breaking"],
        "alpha": float(params["alpha"]),
        "gamma": float(params["gamma"]),
        "epsilon_schedule": params["epsilon_schedule"],
        "epsilon_start": float(params["epsilon_start"]),
        "epsilon_end": float(params["epsilon_end"]),
        "epsilon_decay_steps": int(params["epsilon_decay_steps"]),
    }
    if result["bins"] != (4, 6, 10, 10):
        raise ContractValidationError("Q-learning bins 必须为 (4,6,10,10)")
    if result["bounds"] != (
        (-2.4, 2.4),
        (-3.0, 3.0),
        (-0.20943951023931953, 0.20943951023931953),
        (-3.5, 3.5),
    ):
        raise ContractValidationError("Q-learning bounds 与预注册矩阵不一致")
    if result["state_order"] != ("x", "x_dot", "theta", "theta_dot"):
        raise ContractValidationError("Q-learning state_order 不一致")
    fixed = {
        "discretization": "equal_width_clip_floor",
        "q_initialization": "zeros",
        "greedy_tie_breaking": "controller_rng_uniform_among_maxima",
        "epsilon_schedule": "linear_by_global_step",
    }
    for key, expected in fixed.items():
        if result[key] != expected:
            raise ContractValidationError(f"Q-learning {key} 与预注册矩阵不一致")
    if result["alpha"] not in {0.05, 0.1, 0.2}:
        raise ContractValidationError("Q-learning alpha 不在预注册集合中")
    if result["gamma"] != 0.99:
        raise ContractValidationError("Q-learning gamma 必须为 0.99")
    if result["epsilon_start"] != 1.0 or result["epsilon_end"] != 0.05:
        raise ContractValidationError("Q-learning epsilon 端点不一致")
    if result["epsilon_decay_steps"] not in {40000, 80000, 100000}:
        raise ContractValidationError("Q-learning epsilon_decay_steps 不在预注册集合中")
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
