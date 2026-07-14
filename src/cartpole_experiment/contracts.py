"""跨算法共享的类型、协议与记录合同。

本模块只依赖 Python 标准库，因此框架阶段无需安装 Gymnasium 或 PyTorch
也能完成导入和基础合同自检。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
import json
import math

from .errors import ContractValidationError


SCHEMA_VERSION = "1.0.0"
Observation = tuple[float, float, float, float]
EXPECTED_CONFIG_IDS = (
    "q_native",
    "q_shaped",
    "q_alpha_low",
    "q_alpha_high",
    "q_epsilon_fast",
    "q_epsilon_slow",
    "dqn_native",
    "dqn_shaped",
)
FORMAL_CHECKPOINT_STEPS = tuple(range(0, 100001, 10000))


class Algorithm(str, Enum):
    """配置中允许出现的控制方法。"""

    Q_LEARNING = "q_learning"
    DQN = "dqn"
    LQR = "lqr"
    RANDOM = "random"


class RewardMode(str, Enum):
    """训练奖励模式；评价始终使用原生回报。"""

    NATIVE = "native"
    POSITION_ANGLE = "position_angle"


class TerminationReason(str, Enum):
    """训练逐回合记录使用的结束原因。"""

    X_LIMIT = "x_limit"
    THETA_LIMIT = "theta_limit"
    TIME_LIMIT = "time_limit"
    BUDGET_CUTOFF = "budget_cutoff"
    UNKNOWN = "unknown"


def _finite(value: float, field_name: str) -> None:
    if value is None or isinstance(value, (bool, str, bytes)):
        raise ContractValidationError(f"{field_name} 必须是数值，不能是布尔值、文本或 null")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"{field_name} 必须可转换为有限浮点数") from exc
    if not math.isfinite(numeric):
        raise ContractValidationError(f"{field_name} 必须是有限数，收到 {value!r}")


def _observation(value: Sequence[float], field_name: str) -> Observation:
    if len(value) != 4:
        raise ContractValidationError(f"{field_name} 必须恰好包含 4 个元素")
    for index, item in enumerate(value):
        _finite(item, f"{field_name}[{index}]")
    result = tuple(float(item) for item in value)
    return result  # type: ignore[return-value]


def _freeze(value: Any) -> Any:
    """递归冻结配置容器，避免 frozen dataclass 内部仍可被原地修改。"""

    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class Transition:
    """一次真实环境交互。

    ``terminated`` 与 ``truncated`` 必须分别保留。后续 Bellman 更新只能用
    ``terminated`` 屏蔽自举，运行器则用两者的并集结束回合。
    """

    observation: Observation
    action: int
    train_reward: float
    raw_reward: float
    next_observation: Observation
    terminated: bool
    truncated: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation", _observation(self.observation, "observation"))
        object.__setattr__(
            self,
            "next_observation",
            _observation(self.next_observation, "next_observation"),
        )
        # bool 是 int 的子类；显式拒绝 True/False，避免日志中混入布尔动作。
        if type(self.action) is not int or self.action not in (0, 1):
            raise ContractValidationError("CartPole 动作必须为 Python int 类型的 0 或 1")
        _finite(self.train_reward, "train_reward")
        _finite(self.raw_reward, "raw_reward")
        if not isinstance(self.terminated, bool) or not isinstance(self.truncated, bool):
            raise ContractValidationError("terminated 与 truncated 必须是布尔值")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """单个可训练 RL 配置的完全展开形式。"""

    config_id: str
    algorithm: str
    reward_mode: str
    train_steps: int
    train_seeds: tuple[int, ...]
    checkpoint_steps: tuple[int, ...]
    periodic_eval_seeds: tuple[int, ...]
    final_eval_seeds: tuple[int, ...]
    algorithm_params: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "algorithm_params", _freeze(self.algorithm_params))
        if not self.config_id:
            raise ContractValidationError("config_id 不得为空")
        if self.algorithm not in {Algorithm.Q_LEARNING.value, Algorithm.DQN.value}:
            raise ContractValidationError("ExperimentConfig 只用于 q_learning 或 dqn")
        if self.reward_mode not in {item.value for item in RewardMode}:
            raise ContractValidationError(f"未知 reward_mode: {self.reward_mode}")
        if type(self.train_steps) is not int or self.train_steps <= 0:
            raise ContractValidationError("train_steps 必须大于 0")
        seed_groups = {
            "train_seeds": self.train_seeds,
            "periodic_eval_seeds": self.periodic_eval_seeds,
            "final_eval_seeds": self.final_eval_seeds,
        }
        for name, seeds in seed_groups.items():
            if any(type(seed) is not int or seed < 0 for seed in seeds):
                raise ContractValidationError(f"{name} 只能包含非负 Python int")
        if not self.train_seeds or len(set(self.train_seeds)) != len(self.train_seeds):
            raise ContractValidationError("train_seeds 必须非空且不重复")
        if tuple(sorted(set(self.checkpoint_steps))) != self.checkpoint_steps:
            raise ContractValidationError("checkpoint_steps 必须严格递增且不重复")
        if not self.checkpoint_steps or self.checkpoint_steps[0] != 0:
            raise ContractValidationError("checkpoint_steps 必须从 0 开始")
        if self.checkpoint_steps[-1] != self.train_steps:
            raise ContractValidationError("最后一个 checkpoint 必须等于 train_steps")
        if any(type(step) is not int or step < 0 for step in self.checkpoint_steps):
            raise ContractValidationError("checkpoint_steps 只能包含非负 Python int")
        if (
            not self.periodic_eval_seeds
            or len(set(self.periodic_eval_seeds)) != len(self.periodic_eval_seeds)
        ):
            raise ContractValidationError("periodic_eval_seeds 必须非空且不得重复")
        if (
            not self.final_eval_seeds
            or len(set(self.final_eval_seeds)) != len(self.final_eval_seeds)
        ):
            raise ContractValidationError("final_eval_seeds 必须非空且不得重复")
        train = set(self.train_seeds)
        periodic = set(self.periodic_eval_seeds)
        final = set(self.final_eval_seeds)
        if train & periodic or train & final or periodic & final:
            raise ContractValidationError("训练、周期评价与最终盲测种子必须两两不重叠")

    @classmethod
    def from_matrix_entry(
        cls,
        entry: Mapping[str, Any],
        execution: Mapping[str, Any],
    ) -> "ExperimentConfig":
        """把矩阵共享字段与单配置字段合并为不可歧义的配置。"""

        final_start = int(execution["final_eval_seed_start"])
        final_end = int(execution["final_eval_seed_end"])
        return cls(
            config_id=str(entry["config_id"]),
            algorithm=str(entry["algorithm"]),
            reward_mode=str(entry["reward_mode"]),
            train_steps=int(execution["train_steps"]),
            train_seeds=tuple(int(item) for item in execution["train_seeds"]),
            checkpoint_steps=tuple(int(item) for item in execution["checkpoint_steps"]),
            periodic_eval_seeds=tuple(
                int(item) for item in execution["periodic_eval_seeds"]
            ),
            final_eval_seeds=tuple(range(final_start, final_end + 1)),
            algorithm_params=dict(entry["algorithm_params"]),
        )


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """训练逐回合记录；字段与 JSON Schema 1.0.0 一致。"""

    run_id: str
    config_id: str
    algorithm: str
    reward_mode: str
    train_seed: int
    episode_index: int
    global_step_start: int
    global_step_end: int
    episode_length: int
    raw_return: float
    train_return: float
    terminated: bool
    truncated: bool
    termination_reason: str
    epsilon: float
    alpha: float | None
    mean_loss: float | None
    wall_time_seconds: float
    x_rms: float
    theta_rms: float
    max_abs_x: float
    max_abs_theta: float
    action_switch_rate: float
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError("EpisodeRecord schema_version 不受支持")
        if not self.run_id or not self.config_id:
            raise ContractValidationError("run_id 与 config_id 不得为空")
        expected_reward_modes = {
            "q_native": (Algorithm.Q_LEARNING.value, RewardMode.NATIVE.value),
            "q_shaped": (Algorithm.Q_LEARNING.value, RewardMode.POSITION_ANGLE.value),
            "q_alpha_low": (Algorithm.Q_LEARNING.value, RewardMode.POSITION_ANGLE.value),
            "q_alpha_high": (Algorithm.Q_LEARNING.value, RewardMode.POSITION_ANGLE.value),
            "q_epsilon_fast": (Algorithm.Q_LEARNING.value, RewardMode.POSITION_ANGLE.value),
            "q_epsilon_slow": (Algorithm.Q_LEARNING.value, RewardMode.POSITION_ANGLE.value),
            "dqn_native": (Algorithm.DQN.value, RewardMode.NATIVE.value),
            "dqn_shaped": (Algorithm.DQN.value, RewardMode.POSITION_ANGLE.value),
        }
        if expected_reward_modes.get(self.config_id) != (self.algorithm, self.reward_mode):
            raise ContractValidationError("训练记录 config_id/algorithm/reward_mode 不匹配")
        if type(self.train_seed) is not int or self.train_seed not in {0, 1, 2, 3, 4}:
            raise ContractValidationError("train_seed 必须为预注册 Python int 0..4")
        if type(self.episode_index) is not int or self.episode_index < 0:
            raise ContractValidationError("episode_index 必须为非负 Python int")
        if (
            type(self.global_step_start) is not int
            or type(self.global_step_end) is not int
            or self.global_step_start < 0
            or self.global_step_end <= self.global_step_start
        ):
            raise ContractValidationError("全局步区间必须满足 0 <= start < end")
        if type(self.episode_length) is not int:
            raise ContractValidationError("episode_length 必须为 Python int")
        if self.episode_length != self.global_step_end - self.global_step_start:
            raise ContractValidationError("episode_length 必须等于 global_step_end - start")
        if type(self.episode_length) is not int or not 1 <= self.episode_length <= 500:
            raise ContractValidationError("episode_length 必须位于 [1, 500]")
        if not all(isinstance(value, bool) for value in (self.terminated, self.truncated)):
            raise ContractValidationError("terminated/truncated 必须为布尔值")
        if self.termination_reason not in {item.value for item in TerminationReason}:
            raise ContractValidationError("termination_reason 不在合同枚举中")
        if not (self.terminated or self.truncated):
            raise ContractValidationError("每条回合记录必须以 terminated 或 truncated 结束")
        if self.termination_reason == TerminationReason.BUDGET_CUTOFF.value:
            if self.terminated or not self.truncated:
                raise ContractValidationError("budget_cutoff 必须记录为仅 truncated")
        if self.termination_reason == TerminationReason.TIME_LIMIT.value:
            if self.episode_length != 500 or self.terminated or not self.truncated:
                raise ContractValidationError("time_limit 必须是仅截断的 500 步回合")
        if self.termination_reason in {
            TerminationReason.X_LIMIT.value,
            TerminationReason.THETA_LIMIT.value,
        } and not self.terminated:
            raise ContractValidationError("x_limit/theta_limit 必须对应 terminated=True")
        for field_name in (
            "raw_return",
            "train_return",
            "wall_time_seconds",
            "x_rms",
            "theta_rms",
            "max_abs_x",
            "max_abs_theta",
            "action_switch_rate",
        ):
            _finite(getattr(self, field_name), field_name)
        if self.wall_time_seconds < 0:
            raise ContractValidationError("wall_time_seconds 不得为负")
        if not math.isclose(self.raw_return, float(self.episode_length), abs_tol=1e-12):
            raise ContractValidationError("CartPole raw_return 必须等于 episode_length")
        for field_name in ("x_rms", "theta_rms", "max_abs_x", "max_abs_theta"):
            if getattr(self, field_name) < 0:
                raise ContractValidationError(f"{field_name} 不得为负")
        if not 0 <= self.action_switch_rate <= 1:
            raise ContractValidationError("action_switch_rate 必须位于 [0, 1]")
        _finite(self.epsilon, "epsilon")
        if not 0 <= self.epsilon <= 1:
            raise ContractValidationError("epsilon 必须位于 [0, 1]")
        if self.alpha is not None:
            _finite(self.alpha, "alpha")
            if not 0 <= self.alpha <= 1:
                raise ContractValidationError("alpha 必须为空或位于 [0, 1]")
        if self.mean_loss is not None:
            _finite(self.mean_loss, "mean_loss")
            if self.mean_loss < 0:
                raise ContractValidationError("mean_loss 不得为负")
        if self.algorithm == Algorithm.Q_LEARNING.value:
            if self.alpha is None or self.mean_loss is not None:
                raise ContractValidationError(
                    "Q-learning 的 alpha 必须有值，mean_loss 必须为空"
                )
        if self.algorithm == Algorithm.DQN.value and self.alpha is not None:
            raise ContractValidationError("DQN 的 alpha 必须为空；学习率从配置读取")

    def to_dict(self) -> dict[str, Any]:
        """生成可直接写入 JSONL/CSV 的标量字典。"""

        payload = asdict(self)
        payload.pop("schema_version")
        return {"schema_version": self.schema_version, **payload}


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """周期评价或最终盲测逐回合记录。"""

    run_id: str
    config_id: str
    algorithm: str
    reward_mode: str
    train_seed: int | None
    checkpoint_step: int
    eval_seed: int
    episode_index: int
    episode_length: int
    raw_return: float
    success: bool
    terminated: bool
    truncated: bool
    x_rms: float
    theta_rms: float
    max_abs_x: float
    max_abs_theta: float
    action_switch_rate: float
    wall_time_seconds: float
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError("EvaluationRecord schema_version 不受支持")
        if not self.run_id or not self.config_id:
            raise ContractValidationError("run_id 与 config_id 不得为空")
        if self.algorithm not in {item.value for item in Algorithm}:
            raise ContractValidationError("评价记录 algorithm 不合法")
        if self.reward_mode not in {item.value for item in RewardMode}:
            raise ContractValidationError("评价记录 reward_mode 不合法")
        if self.train_seed is not None and type(self.train_seed) is not int:
            raise ContractValidationError("train_seed 必须是 Python int 或 null")
        if self.algorithm == Algorithm.Q_LEARNING.value:
            q_reward_modes = {
                "q_native": RewardMode.NATIVE.value,
                "q_shaped": RewardMode.POSITION_ANGLE.value,
                "q_alpha_low": RewardMode.POSITION_ANGLE.value,
                "q_alpha_high": RewardMode.POSITION_ANGLE.value,
                "q_epsilon_fast": RewardMode.POSITION_ANGLE.value,
                "q_epsilon_slow": RewardMode.POSITION_ANGLE.value,
            }
            if q_reward_modes.get(self.config_id) != self.reward_mode:
                raise ContractValidationError("Q-learning config_id/奖励模式不匹配")
            if self.train_seed not in {0, 1, 2, 3, 4}:
                raise ContractValidationError("RL 评价记录训练种子必须为 0..4")
        elif self.algorithm == Algorithm.DQN.value:
            dqn_reward_modes = {
                "dqn_native": RewardMode.NATIVE.value,
                "dqn_shaped": RewardMode.POSITION_ANGLE.value,
            }
            if dqn_reward_modes.get(self.config_id) != self.reward_mode:
                raise ContractValidationError("DQN config_id/奖励模式不匹配")
            if self.train_seed not in {0, 1, 2, 3, 4}:
                raise ContractValidationError("RL 评价记录训练种子必须为 0..4")
        elif self.algorithm == Algorithm.RANDOM.value:
            if (
                self.config_id != "random_baseline"
                or self.train_seed not in {0, 1, 2, 3, 4}
            ):
                raise ContractValidationError(
                    "random 必须使用 random_baseline，train_seed 保存动作 RNG 种子 0..4"
                )
        elif self.config_id != "quantized_lqr" or self.train_seed is not None:
            raise ContractValidationError("lqr 必须使用 quantized_lqr 且 train_seed 为空")
        if self.algorithm in {Algorithm.RANDOM.value, Algorithm.LQR.value}:
            if self.reward_mode != RewardMode.NATIVE.value or self.checkpoint_step != 0:
                raise ContractValidationError(
                    "无训练基线必须使用 native 奖励标签和 checkpoint_step=0"
                )
        if type(self.checkpoint_step) is not int or self.checkpoint_step not in {
            *FORMAL_CHECKPOINT_STEPS,
            2000,
        }:
            raise ContractValidationError("checkpoint_step 不是正式检查点或 2000 步 smoke 检查点")
        if type(self.eval_seed) is not int or type(self.episode_index) is not int:
            raise ContractValidationError("eval_seed 与 episode_index 必须为 Python int")
        if self.checkpoint_step == 2000:
            if (
                self.algorithm not in {Algorithm.Q_LEARNING.value, Algorithm.DQN.value}
                or self.eval_seed != 1
                or self.episode_index != 0
            ):
                raise ContractValidationError("2000 步 smoke 评价固定使用 eval_seed=1、index=0")
        elif 10000 <= self.eval_seed <= 10019:
            if (
                self.algorithm not in {Algorithm.Q_LEARNING.value, Algorithm.DQN.value}
                or self.episode_index != self.eval_seed - 10000
            ):
                raise ContractValidationError("周期评价种子/index/算法不符合合同")
        elif 20000 <= self.eval_seed <= 20099:
            expected_checkpoint = (
                0
                if self.algorithm in {Algorithm.RANDOM.value, Algorithm.LQR.value}
                else 100000
            )
            if (
                self.checkpoint_step != expected_checkpoint
                or self.episode_index != self.eval_seed - 20000
            ):
                raise ContractValidationError("盲测种子/index/checkpoint 不符合合同")
        else:
            raise ContractValidationError("评价种子不属于 smoke、periodic 或 blind 集合")
        if type(self.episode_length) is not int or not 1 <= self.episode_length <= 500:
            raise ContractValidationError("episode_length 必须位于 [1, 500]")
        if not all(
            isinstance(value, bool)
            for value in (self.success, self.terminated, self.truncated)
        ):
            raise ContractValidationError("success/terminated/truncated 必须为布尔值")
        if not (self.terminated or self.truncated):
            raise ContractValidationError("评价回合必须以 terminated 或 truncated 结束")
        expected_success = (
            self.episode_length == 500 and self.truncated and not self.terminated
        )
        if self.success != expected_success:
            raise ContractValidationError(
                "success 必须且只能表示 500 步、truncated=True、terminated=False"
            )
        for field_name in (
            "raw_return",
            "x_rms",
            "theta_rms",
            "max_abs_x",
            "max_abs_theta",
            "action_switch_rate",
            "wall_time_seconds",
        ):
            _finite(getattr(self, field_name), field_name)
        if not 0 <= self.action_switch_rate <= 1:
            raise ContractValidationError("action_switch_rate 必须位于 [0, 1]")
        if self.wall_time_seconds < 0:
            raise ContractValidationError("wall_time_seconds 不得为负")
        if not math.isclose(self.raw_return, float(self.episode_length), abs_tol=1e-12):
            raise ContractValidationError("CartPole raw_return 必须等于 episode_length")
        for field_name in ("x_rms", "theta_rms", "max_abs_x", "max_abs_theta"):
            if getattr(self, field_name) < 0:
                raise ContractValidationError(f"{field_name} 不得为负")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("schema_version")
        return {"schema_version": self.schema_version, **payload}


@dataclass(frozen=True, slots=True)
class TrajectoryStepRecord:
    """固定代表评价回合的单步轨迹记录。"""

    run_id: str
    config_id: str
    algorithm: str
    reward_mode: str
    train_seed: int | None
    checkpoint_step: int
    eval_seed: int
    episode_index: int
    step_index: int
    x: float
    x_dot: float
    theta: float
    theta_dot: float
    action: int
    raw_reward: float
    next_x: float
    next_x_dot: float
    next_theta: float
    next_theta_dot: float
    terminated: bool
    truncated: bool
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION or not self.run_id or not self.config_id:
            raise ContractValidationError("轨迹记录版本、run_id 或 config_id 不合法")
        if self.algorithm not in {item.value for item in Algorithm}:
            raise ContractValidationError("轨迹记录 algorithm 不合法")
        if self.reward_mode not in {item.value for item in RewardMode}:
            raise ContractValidationError("轨迹记录 reward_mode 不合法")
        if self.train_seed is not None and type(self.train_seed) is not int:
            raise ContractValidationError("轨迹 train_seed 必须是 Python int 或 null")
        if type(self.checkpoint_step) is not int:
            raise ContractValidationError("轨迹 checkpoint_step 必须是 Python int")
        if self.algorithm in {Algorithm.Q_LEARNING.value, Algorithm.DQN.value}:
            if self.train_seed != 0 or self.checkpoint_step != 100000:
                raise ContractValidationError("代表 RL 轨迹必须使用 train_seed=0、step=100000")
            expected_id = (
                "q_shaped"
                if self.algorithm == Algorithm.Q_LEARNING.value
                else "dqn_shaped"
            )
            if self.config_id != expected_id or self.reward_mode != RewardMode.POSITION_ANGLE.value:
                raise ContractValidationError("代表 RL 轨迹只允许 q_shaped/dqn_shaped")
        elif self.algorithm == Algorithm.RANDOM.value:
            if (
                self.config_id != "random_baseline"
                or self.train_seed != 0
                or self.checkpoint_step != 0
                or self.reward_mode != "native"
            ):
                raise ContractValidationError("代表随机轨迹必须使用动作 seed=0、step=0、native")
        elif (
            self.config_id != "quantized_lqr"
            or self.train_seed is not None
            or self.checkpoint_step != 0
            or self.reward_mode != "native"
        ):
            raise ContractValidationError("代表 LQR 轨迹必须使用空 train_seed、step=0、native")
        if (
            type(self.eval_seed) is not int
            or type(self.episode_index) is not int
            or self.eval_seed != 20000
            or self.episode_index != 0
        ):
            raise ContractValidationError("代表轨迹固定使用 eval_seed=20000、episode_index=0")
        if type(self.step_index) is not int or not 0 <= self.step_index < 500:
            raise ContractValidationError("step_index 必须位于 [0, 499]")
        if type(self.action) is not int or self.action not in (0, 1):
            raise ContractValidationError("轨迹动作必须为 Python int 类型的 0 或 1")
        _finite(self.raw_reward, "raw_reward")
        if not math.isclose(self.raw_reward, 1.0, abs_tol=1e-12):
            raise ContractValidationError("CartPole 轨迹 raw_reward 必须为 1.0")
        for field_name in (
            "x", "x_dot", "theta", "theta_dot", "next_x", "next_x_dot",
            "next_theta", "next_theta_dot",
        ):
            _finite(getattr(self, field_name), field_name)
        if not isinstance(self.terminated, bool) or not isinstance(self.truncated, bool):
            raise ContractValidationError("轨迹 terminated/truncated 必须为布尔值")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("schema_version")
        return {"schema_version": self.schema_version, **payload}


def load_experiment_configs(path: str | Path) -> tuple[ExperimentConfig, ...]:
    """读取预注册矩阵并展开全部 RL 配置，不执行训练。"""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ContractValidationError("实验矩阵 schema_version 不受支持")
    _validate_preregistered_matrix(payload)
    execution = payload["execution"]
    configs = tuple(
        ExperimentConfig.from_matrix_entry(entry, execution)
        for entry in payload["configs"]
    )
    return configs


def _validate_preregistered_matrix(payload: Mapping[str, Any]) -> None:
    """检查 JSON Schema 难以表达的跨配置单因素不变量。"""

    if set(payload) != {
        "$schema", "schema_version", "environment", "execution",
        "reward_modes", "configs", "baselines",
    }:
        raise ContractValidationError("实验矩阵顶层字段集合不正确")
    if payload["$schema"] != "../schemas/experiment_matrix.schema.json":
        raise ContractValidationError("实验矩阵 $schema 路径不正确")

    execution = payload["execution"]
    expected_execution = {
        "train_steps": 100000,
        "train_seeds": [0, 1, 2, 3, 4],
        "checkpoint_steps": list(range(0, 100001, 10000)),
        "periodic_eval_seeds": list(range(10000, 10020)),
        "final_eval_seed_start": 20000,
        "final_eval_seed_end": 20099,
        "representative_train_seed": 0,
        "representative_eval_seed": 20000,
        "device": "cpu",
        "torch_num_threads": 1,
        "early_stopping": False,
    }
    if execution != expected_execution:
        raise ContractValidationError("execution 与预注册固定预算/种子/设备不一致")

    environment = payload["environment"]
    expected_environment = {
        "id": "CartPole-v1",
        "library": "gymnasium",
        "library_version": "1.3.0",
        "max_episode_steps": 500,
        "x_termination_abs": 2.4,
        "theta_termination_abs_radians": 0.20943951023931953,
        "action_force": {"0": -10.0, "1": 10.0},
        "physics": {
            "gravity": 9.8,
            "mass_cart": 1.0,
            "mass_pole": 0.1,
            "length_half_pole": 0.5,
            "force_magnitude": 10.0,
            "time_step": 0.02,
            "kinematics_integrator": "euler",
        },
    }
    if environment != expected_environment:
        raise ContractValidationError("environment 与预注册 CartPole-v1 事实不一致")

    rewards = payload["reward_modes"]
    if set(rewards) != {"native", "position_angle"}:
        raise ContractValidationError("reward_modes 必须恰好包含 native/position_angle")
    if rewards["native"].get("source") != "raw_reward":
        raise ContractValidationError("native 奖励必须直接来自 raw_reward")
    shaped_semantics = {
        key: rewards["position_angle"].get(key)
        for key in (
            "state_source", "terminated_reward", "terminated_override_only",
            "truncated_uses_nonterminal_formula", "x_weight", "theta_weight",
            "base_reward", "x_normalization", "theta_normalization_radians",
            "clip_normalized_values",
        )
    }
    expected_shaped_semantics = {
        "state_source": "next_observation",
        "terminated_reward": -1.0,
        "terminated_override_only": True,
        "truncated_uses_nonterminal_formula": True,
        "x_weight": 0.5,
        "theta_weight": 0.5,
        "base_reward": 1.0,
        "x_normalization": 2.4,
        "theta_normalization_radians": 0.20943951023931953,
        "clip_normalized_values": True,
    }
    if shaped_semantics != expected_shaped_semantics:
        raise ContractValidationError("position_angle 奖励语义与预注册公式不一致")

    entries = payload["configs"]
    ids = tuple(str(entry["config_id"]) for entry in entries)
    if ids != EXPECTED_CONFIG_IDS:
        raise ContractValidationError(
            f"配置 ID/顺序必须为 {EXPECTED_CONFIG_IDS!r}，收到 {ids!r}"
        )
    by_id = {str(entry["config_id"]): entry for entry in entries}
    entry_fields = {"config_id", "algorithm", "reward_mode", "algorithm_params"}
    if any(set(entry) != entry_fields for entry in entries):
        raise ContractValidationError("RL 配置条目字段集合不正确")

    for config_id in EXPECTED_CONFIG_IDS[:6]:
        if by_id[config_id]["algorithm"] != Algorithm.Q_LEARNING.value:
            raise ContractValidationError(f"{config_id} 必须使用 q_learning")
    for config_id in EXPECTED_CONFIG_IDS[6:]:
        if by_id[config_id]["algorithm"] != Algorithm.DQN.value:
            raise ContractValidationError(f"{config_id} 必须使用 dqn")

    if by_id["q_native"]["reward_mode"] != RewardMode.NATIVE.value:
        raise ContractValidationError("q_native 必须使用 native 奖励")
    if by_id["dqn_native"]["reward_mode"] != RewardMode.NATIVE.value:
        raise ContractValidationError("dqn_native 必须使用 native 奖励")
    for config_id in (
        "q_shaped",
        "q_alpha_low",
        "q_alpha_high",
        "q_epsilon_fast",
        "q_epsilon_slow",
        "dqn_shaped",
    ):
        if by_id[config_id]["reward_mode"] != RewardMode.POSITION_ANGLE.value:
            raise ContractValidationError(f"{config_id} 必须使用 position_angle 奖励")

    q_base = dict(by_id["q_shaped"]["algorithm_params"])
    expected_q_base = {
        "bins": [4, 6, 10, 10],
        "bounds": [
            [-2.4, 2.4], [-3.0, 3.0],
            [-0.20943951023931953, 0.20943951023931953], [-3.5, 3.5],
        ],
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "discretization": "equal_width_clip_floor",
        "q_initialization": "zeros",
        "greedy_tie_breaking": "controller_rng_uniform_among_maxima",
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon_schedule": "linear_by_global_step",
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_steps": 80000,
    }
    if q_base != expected_q_base:
        raise ContractValidationError("q_shaped 基准参数不完整或不正确")
    expected_changes = {
        "q_native": {},
        "q_alpha_low": {"alpha": 0.05},
        "q_alpha_high": {"alpha": 0.2},
        "q_epsilon_fast": {"epsilon_decay_steps": 40000},
        "q_epsilon_slow": {"epsilon_decay_steps": 100000},
    }
    for config_id, changes in expected_changes.items():
        expected_params = {**q_base, **changes}
        if by_id[config_id]["algorithm_params"] != expected_params:
            raise ContractValidationError(f"{config_id} 违反 Q-learning 单因素设计")
    dqn_params = by_id["dqn_shaped"]["algorithm_params"]
    expected_dqn_params = {
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "observation_dtype": "float32",
        "observation_normalization": False,
        "hidden_sizes": [128, 128],
        "hidden_activation": "ReLU",
        "output_activation": "identity",
        "network_initialization": "torch_nn_linear_default",
        "replay_capacity": 10000,
        "replay_sampling": "uniform_without_replacement",
        "batch_size": 128,
        "optimize_min_replay_size": 128,
        "train_frequency_steps": 1,
        "gradient_steps_per_update": 1,
        "gamma": 0.99,
        "learning_rate": 0.0003,
        "target_tau": 0.005,
        "target_update_frequency": "every_environment_step",
        "epsilon_schedule": "exponential_by_global_step",
        "epsilon_start": 0.9,
        "epsilon_end": 0.01,
        "epsilon_decay_constant": 2500,
        "greedy_tie_breaking": "lowest_action_index",
        "optimizer": "AdamW",
        "optimizer_betas": [0.9, 0.999],
        "optimizer_epsilon": 1e-08,
        "optimizer_weight_decay": 0.01,
        "amsgrad": True,
        "loss": "SmoothL1Loss",
        "loss_beta": 1.0,
        "loss_reduction": "mean",
        "gradient_clip_mode": "value",
        "gradient_clip_value": 100.0,
    }
    if dqn_params != expected_dqn_params:
        raise ContractValidationError("dqn_shaped 参数不完整或不正确")
    if by_id["dqn_native"]["algorithm_params"] != dqn_params:
        raise ContractValidationError("两个 DQN 配置除 reward_mode 外必须完全相同")

    baseline_ids = tuple(item["config_id"] for item in payload["baselines"])
    if baseline_ids != ("random_baseline", "quantized_lqr"):
        raise ContractValidationError("基线 ID/顺序必须为 random_baseline、quantized_lqr")
    if payload["baselines"][0].get("action_rng_seeds") != [0, 1, 2, 3, 4]:
        raise ContractValidationError("random_baseline 动作 RNG 种子必须为 0..4")
    expected_lqr_params = {
        "state_order": ["x", "x_dot", "theta", "theta_dot"],
        "linearization_point": [0.0, 0.0, 0.0, 0.0],
        "discretization": "forward_euler",
        "time_step": 0.02,
        "dare_solver": "scipy.linalg.solve_discrete_are",
        "q_diagonal": [0.1736111111111111, 0.0, 22.797266319526, 0.0],
        "r_diagonal": [0.01],
        "action_mapping": "int((-K @ state) >= 0)",
        "required_controllability_rank": 4,
        "dare_residual_frobenius_max": 1e-08,
        "reference_gain": [-3.61264698, -6.5591744, -68.49096996, -14.09735162],
        "reference_gain_absolute_tolerance": 1e-06,
    }
    if payload["baselines"][1].get("algorithm_params") != expected_lqr_params:
        raise ContractValidationError("quantized_lqr 参数不完整或不正确")


@runtime_checkable
class Controller(Protocol):
    """所有控制器必须遵循的最小接口。"""

    def act(self, observation: Sequence[float], explore: bool) -> int:
        """根据四维状态返回离散动作 0 或 1。"""


@runtime_checkable
class Learner(Controller, Protocol):
    """Q-learning 与 DQN 共同的学习接口。"""

    def learn(self, transition: Transition) -> Mapping[str, float | None]:
        """消费一次 transition，并返回可记录的学习诊断量。"""

    def save(self, path: str | Path) -> None:
        """保存可复现的完整检查点。"""

    def load(self, path: str | Path) -> None:
        """恢复完整检查点；评价时不得改变模型参数。"""
