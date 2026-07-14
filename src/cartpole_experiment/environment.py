"""Gymnasium CartPole-v1 环境适配层。

本模块只在调用 ``make_environment`` 时创建 Gymnasium 环境；导入模块不会
创建环境、播种 RNG 或触发第三方重依赖导入。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Any, Mapping
import math

from .contracts import Observation
from .errors import ContractValidationError


ENV_ID = "CartPole-v1"
X_TERMINATION_ABS = 2.4
THETA_TERMINATION_ABS_RADIANS = 0.20943951023931953
MAX_EPISODE_STEPS = 500
ACTION_FORCE = {0: -10.0, 1: 10.0}
PHYSICS = {
    "gravity": 9.8,
    "mass_cart": 1.0,
    "mass_pole": 0.1,
    "length_half_pole": 0.5,
    "force_magnitude": 10.0,
    "time_step": 0.02,
    "kinematics_integrator": "euler",
}


def _require_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ContractValidationError("环境 seed 必须是非负 Python int")


def validate_action(action: int) -> int:
    """在进入 Gymnasium 前拒绝非法离散动作。"""

    if type(action) is not int or action not in (0, 1):
        raise ContractValidationError("CartPole 动作必须为 Python int 类型的 0 或 1")
    return action


def validate_observation(observation: Any, field_name: str = "observation") -> Observation:
    """验证 Gymnasium 返回的四维有限观测，并转成不可变 tuple。"""

    try:
        values = tuple(float(item) for item in observation)
    except TypeError as exc:
        raise ContractValidationError(f"{field_name} 必须是长度为 4 的数值序列") from exc
    if len(values) != 4:
        raise ContractValidationError(f"{field_name} 必须恰好包含 4 个元素")
    if not all(math.isfinite(item) for item in values):
        raise ContractValidationError(f"{field_name} 必须全部为有限数")
    return values  # type: ignore[return-value]


def cartpole_contract_facts() -> Mapping[str, object]:
    """返回项目锁定的 CartPole-v1 事实，供测试、快照和报告复用。"""

    return {
        "id": ENV_ID,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "x_termination_abs": X_TERMINATION_ABS,
        "theta_termination_abs_radians": THETA_TERMINATION_ABS_RADIANS,
        "action_force": dict(ACTION_FORCE),
        "physics": dict(PHYSICS),
    }


def _validate_environment_contract(env: Any) -> None:
    spec = getattr(env, "spec", None)
    if getattr(spec, "id", None) != ENV_ID:
        raise ContractValidationError("环境必须是 Gymnasium CartPole-v1")
    if getattr(spec, "max_episode_steps", None) != MAX_EPISODE_STEPS:
        raise ContractValidationError("CartPole-v1 必须保留 TimeLimit 500 步包装器")
    if getattr(env.action_space, "n", None) != 2:
        raise ContractValidationError("CartPole 动作空间必须是两个离散动作")
    if tuple(getattr(env.observation_space, "shape", ())) != (4,):
        raise ContractValidationError("CartPole 观测空间必须是四维")

    unwrapped = env.unwrapped
    checks = {
        "x_threshold": (unwrapped.x_threshold, X_TERMINATION_ABS),
        "theta_threshold_radians": (
            unwrapped.theta_threshold_radians,
            THETA_TERMINATION_ABS_RADIANS,
        ),
        "force_mag": (unwrapped.force_mag, PHYSICS["force_magnitude"]),
        "tau": (unwrapped.tau, PHYSICS["time_step"]),
        "gravity": (unwrapped.gravity, PHYSICS["gravity"]),
        "masscart": (unwrapped.masscart, PHYSICS["mass_cart"]),
        "masspole": (unwrapped.masspole, PHYSICS["mass_pole"]),
        "length": (unwrapped.length, PHYSICS["length_half_pole"]),
    }
    for name, (actual, expected) in checks.items():
        if not isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
            raise ContractValidationError(f"CartPole {name} 与锁定配置不一致")


@dataclass(slots=True)
class CartPoleEnvironment:
    """对 Gymnasium 环境的薄封装，固定首个 reset 的播种语义。"""

    _env: Any
    _initial_seed: int
    _needs_initial_seed: bool = True

    @property
    def env(self) -> Any:
        return self._env

    @property
    def spec(self) -> Any:
        return self._env.spec

    @property
    def action_space(self) -> Any:
        return self._env.action_space

    @property
    def observation_space(self) -> Any:
        return self._env.observation_space

    @property
    def unwrapped(self) -> Any:
        return self._env.unwrapped

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            _require_seed(seed)
        actual_seed = (
            self._initial_seed
            if seed is None and self._needs_initial_seed
            else seed
        )
        if actual_seed is not None:
            self._env.action_space.seed(actual_seed)
        observation, info = self._env.reset(seed=actual_seed)
        self._needs_initial_seed = False
        validate_observation(observation)
        return observation, dict(info)

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        observation, raw_reward, terminated, truncated, info = self._env.step(
            validate_action(action)
        )
        validate_observation(observation, "next_observation")
        if not math.isfinite(float(raw_reward)):
            raise ContractValidationError("raw_reward 必须是有限数")
        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise ContractValidationError("terminated/truncated 必须是布尔值")
        return observation, float(raw_reward), terminated, truncated, dict(info)

    def render(self) -> Any:
        return self._env.render()

    def close(self) -> None:
        self._env.close()


def make_environment(*, seed: int, render_mode: str | None = None) -> CartPoleEnvironment:
    """创建 CartPole-v1；返回对象的首次 ``reset()`` 会使用给定 seed。

    训练器应调用 ``env = make_environment(seed=train_seed)`` 后，再调用一次
    ``env.reset()`` 获取首个训练初态；后续回合调用 ``env.reset()`` 不重复播种。
    """

    _require_seed(seed)
    import gymnasium as gym

    env = gym.make(ENV_ID, render_mode=render_mode)
    try:
        _validate_environment_contract(env)
    except Exception:
        env.close()
        raise
    return CartPoleEnvironment(env, seed)
