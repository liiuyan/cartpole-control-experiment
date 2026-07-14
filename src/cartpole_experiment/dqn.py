"""DQN 的网络、经验回放与控制器实现。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .contracts import Transition
from .errors import ContractValidationError
from .q_learning import params_sha256


class ReplayBuffer:
    """容量固定、使用每个运行独立随机源的经验回放接口。"""

    def __init__(self, capacity: int, seed: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ContractValidationError("ReplayBuffer capacity 必须为正整数")
        if type(seed) is not int or seed < 0:
            raise ContractValidationError("ReplayBuffer seed 必须为非负 Python int")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.observations = np.zeros((capacity, 4), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, 4), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)
        self.truncated = np.zeros(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(self, transition: Transition) -> None:
        self.observations[self.position] = np.asarray(transition.observation, dtype=np.float32)
        self.actions[self.position] = transition.action
        self.rewards[self.position] = np.float32(transition.train_reward)
        self.next_observations[self.position] = np.asarray(
            transition.next_observation,
            dtype=np.float32,
        )
        self.terminated[self.position] = transition.terminated
        self.truncated[self.position] = transition.truncated
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if type(batch_size) is not int or batch_size <= 0:
            raise ContractValidationError("batch_size 必须为正整数")
        if self.size < batch_size:
            raise ContractValidationError("ReplayBuffer 样本不足")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return {
            "observations": self.observations[indices].copy(),
            "actions": self.actions[indices].copy(),
            "rewards": self.rewards[indices].copy(),
            "next_observations": self.next_observations[indices].copy(),
            "terminated": self.terminated[indices].copy(),
            "truncated": self.truncated[indices].copy(),
            "indices": indices.copy(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "observations": self.observations.copy(),
            "actions": self.actions.copy(),
            "rewards": self.rewards.copy(),
            "next_observations": self.next_observations.copy(),
            "terminated": self.terminated.copy(),
            "truncated": self.truncated.copy(),
            "position": self.position,
            "size": self.size,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ContractValidationError("ReplayBuffer capacity 不匹配")
        for name, array in (
            ("observations", self.observations),
            ("actions", self.actions),
            ("rewards", self.rewards),
            ("next_observations", self.next_observations),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
        ):
            loaded = np.asarray(state[name])
            if loaded.shape != array.shape:
                raise ContractValidationError(f"ReplayBuffer {name} 形状不匹配")
            array[...] = loaded
        self.position = int(state["position"])
        self.size = int(state["size"])
        if not 0 <= self.position < self.capacity or not 0 <= self.size <= self.capacity:
            raise ContractValidationError("ReplayBuffer 指针或 size 不合法")
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state["rng_state"]


class DQNController:
    """后续实现应包含在线网络、目标网络、优化器和完整 RNG 状态。"""

    def __init__(self, params: Mapping[str, Any], seed: int, device: str = "cpu") -> None:
        self.params = _validate_params(params)
        if type(seed) is not int or seed < 0:
            raise ContractValidationError("DQN seed 必须是非负 Python int")
        if device != "cpu":
            raise ContractValidationError("DQN device 必须为 cpu")
        torch.set_num_threads(1)
        self.seed = seed
        self.device = torch.device("cpu")
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.policy_net = DQNNetwork().to(self.device)
        self.target_net = DQNNetwork().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        for parameter in self.target_net.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(),
            lr=self.params["learning_rate"],
            betas=tuple(self.params["optimizer_betas"]),
            eps=self.params["optimizer_epsilon"],
            weight_decay=self.params["optimizer_weight_decay"],
            amsgrad=self.params["amsgrad"],
        )
        self.loss_fn = nn.SmoothL1Loss(
            beta=self.params["loss_beta"],
            reduction=self.params["loss_reduction"],
        )
        self.replay = ReplayBuffer(self.params["replay_capacity"], seed)
        self.global_step = 0
        self.optimizer_step_count = 0
        self.target_update_count = 0
        self.last_loss: float | None = None

    def act(self, observation: Sequence[float], explore: bool) -> int:
        obs = _observation_tensor(observation, self.device).unsqueeze(0)
        if explore and self.rng.random() < self.epsilon(self.global_step):
            return int(self.rng.integers(0, 2))
        with torch.inference_mode():
            q_values = self.policy_net(obs)
            _require_finite_tensor(q_values, "DQN q_values")
            return int(torch.max(q_values, dim=1).indices.item())

    def learn(self, transition: Transition) -> Mapping[str, float | None]:
        self.replay.push(transition)
        loss: float | None = None
        if len(self.replay) >= self.params["batch_size"]:
            loss = self._optimize_once()
        self._soft_update_target()
        self.global_step += 1
        self.target_update_count += 1
        self.last_loss = loss
        return {
            "epsilon": self.epsilon(self.global_step),
            "alpha": None,
            "loss": loss,
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ContractValidationError(f"检查点已存在，拒绝覆盖: {destination}")
        tmp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        checkpoint = {
            "algorithm": "dqn",
            "params": _jsonable(self.params),
            "params_sha256": params_sha256(self.params),
            "seed": self.seed,
            "global_step": self.global_step,
            "optimizer_step_count": self.optimizer_step_count,
            "target_update_count": self.target_update_count,
            "last_loss": self.last_loss,
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "replay_state": self.replay.state_dict(),
            "numpy_rng_state": self.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
        }
        try:
            torch.save(checkpoint, tmp)
            tmp.replace(destination)
        finally:
            if tmp.exists():
                tmp.unlink()

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        if checkpoint.get("algorithm") != "dqn":
            raise ContractValidationError("检查点算法不是 dqn")
        if checkpoint.get("params_sha256") != params_sha256(self.params):
            raise ContractValidationError("检查点参数指纹与当前 DQN 控制器不一致")
        self.policy_net.load_state_dict(checkpoint["policy_state"])
        self.target_net.load_state_dict(checkpoint["target_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.replay.load_state_dict(checkpoint["replay_state"])
        self.seed = int(checkpoint["seed"])
        self.global_step = int(checkpoint["global_step"])
        self.optimizer_step_count = int(checkpoint["optimizer_step_count"])
        self.target_update_count = int(checkpoint["target_update_count"])
        self.last_loss = checkpoint["last_loss"]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = checkpoint["numpy_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        for parameter in self.target_net.parameters():
            parameter.requires_grad_(False)
        self._validate_finite_parameters()

    def epsilon(self, step: int | None = None) -> float:
        t = self.global_step if step is None else step
        return dqn_epsilon(
            t,
            start=self.params["epsilon_start"],
            end=self.params["epsilon_end"],
            decay_constant=self.params["epsilon_decay_constant"],
        )

    def _optimize_once(self) -> float:
        batch = self.replay.sample(self.params["batch_size"])
        observations = torch.as_tensor(batch["observations"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_observations = torch.as_tensor(
            batch["next_observations"],
            dtype=torch.float32,
            device=self.device,
        )
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.bool, device=self.device)

        current_q = self.policy_net(observations).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_observations).max(dim=1).values
            target_q = bellman_targets(rewards, next_q, terminated, self.params["gamma"])
        loss = self.loss_fn(current_q, target_q)
        _require_finite_tensor(loss, "DQN loss")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_value_(
            self.policy_net.parameters(),
            self.params["gradient_clip_value"],
        )
        for parameter in self.policy_net.parameters():
            if parameter.grad is not None:
                _require_finite_tensor(parameter.grad, "DQN gradient")
        self.optimizer.step()
        self.optimizer_step_count += 1
        self._validate_finite_parameters()
        return float(loss.detach().cpu().item())

    def _soft_update_target(self) -> None:
        tau = self.params["target_tau"]
        with torch.no_grad():
            for target_parameter, policy_parameter in zip(
                self.target_net.parameters(),
                self.policy_net.parameters(),
            ):
                target_parameter.mul_(1.0 - tau).add_(policy_parameter, alpha=tau)

    def _validate_finite_parameters(self) -> None:
        for name, parameter in self.policy_net.named_parameters():
            _require_finite_tensor(parameter, f"policy_net.{name}")
        for name, parameter in self.target_net.named_parameters():
            _require_finite_tensor(parameter, f"target_net.{name}")


class DQNNetwork(nn.Module):
    """固定 4 -> 128 -> ReLU -> 128 -> ReLU -> 2 MLP。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.net(observation.to(dtype=torch.float32))


def dqn_epsilon(step: int, *, start: float, end: float, decay_constant: int) -> float:
    if type(step) is not int or step < 0:
        raise ContractValidationError("DQN epsilon step 必须是非负 Python int")
    if decay_constant <= 0:
        raise ContractValidationError("DQN epsilon_decay_constant 必须为正数")
    return float(end + (start - end) * math.exp(-step / decay_constant))


def bellman_targets(
    rewards: torch.Tensor,
    next_q: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """DQN Bellman target；时间截断不参与自举屏蔽。"""

    return rewards + gamma * (~terminated).to(dtype=rewards.dtype) * next_q


def expected_optimizer_steps(train_steps: int, batch_size: int) -> int:
    if train_steps <= 0 or batch_size <= 0:
        raise ContractValidationError("train_steps 和 batch_size 必须为正数")
    return max(0, train_steps - batch_size + 1)


def _observation_tensor(observation: Sequence[float], device: torch.device) -> torch.Tensor:
    if len(observation) != 4:
        raise ContractValidationError("DQN observation 必须恰好包含 4 个元素")
    values = [float(item) for item in observation]
    if not all(math.isfinite(item) for item in values):
        raise ContractValidationError("DQN observation 必须全部为有限数")
    return torch.tensor(values, dtype=torch.float32, device=device)


def _require_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise ContractValidationError(f"{name} 包含 NaN 或 Inf")


def _validate_params(params: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "state_order",
        "observation_dtype",
        "observation_normalization",
        "hidden_sizes",
        "hidden_activation",
        "output_activation",
        "network_initialization",
        "replay_capacity",
        "replay_sampling",
        "batch_size",
        "optimize_min_replay_size",
        "train_frequency_steps",
        "gradient_steps_per_update",
        "gamma",
        "learning_rate",
        "target_tau",
        "target_update_frequency",
        "epsilon_schedule",
        "epsilon_start",
        "epsilon_end",
        "epsilon_decay_constant",
        "greedy_tie_breaking",
        "optimizer",
        "optimizer_betas",
        "optimizer_epsilon",
        "optimizer_weight_decay",
        "amsgrad",
        "loss",
        "loss_beta",
        "loss_reduction",
        "gradient_clip_mode",
        "gradient_clip_value",
    }
    if set(params) != required:
        raise ContractValidationError("DQN 参数字段集合不正确")
    result = {
        "state_order": tuple(params["state_order"]),
        "observation_dtype": params["observation_dtype"],
        "observation_normalization": bool(params["observation_normalization"]),
        "hidden_sizes": tuple(int(item) for item in params["hidden_sizes"]),
        "hidden_activation": params["hidden_activation"],
        "output_activation": params["output_activation"],
        "network_initialization": params["network_initialization"],
        "replay_capacity": int(params["replay_capacity"]),
        "replay_sampling": params["replay_sampling"],
        "batch_size": int(params["batch_size"]),
        "optimize_min_replay_size": int(params["optimize_min_replay_size"]),
        "train_frequency_steps": int(params["train_frequency_steps"]),
        "gradient_steps_per_update": int(params["gradient_steps_per_update"]),
        "gamma": float(params["gamma"]),
        "learning_rate": float(params["learning_rate"]),
        "target_tau": float(params["target_tau"]),
        "target_update_frequency": params["target_update_frequency"],
        "epsilon_schedule": params["epsilon_schedule"],
        "epsilon_start": float(params["epsilon_start"]),
        "epsilon_end": float(params["epsilon_end"]),
        "epsilon_decay_constant": int(params["epsilon_decay_constant"]),
        "greedy_tie_breaking": params["greedy_tie_breaking"],
        "optimizer": params["optimizer"],
        "optimizer_betas": tuple(float(item) for item in params["optimizer_betas"]),
        "optimizer_epsilon": float(params["optimizer_epsilon"]),
        "optimizer_weight_decay": float(params["optimizer_weight_decay"]),
        "amsgrad": bool(params["amsgrad"]),
        "loss": params["loss"],
        "loss_beta": float(params["loss_beta"]),
        "loss_reduction": params["loss_reduction"],
        "gradient_clip_mode": params["gradient_clip_mode"],
        "gradient_clip_value": float(params["gradient_clip_value"]),
    }
    expected = {
        "state_order": ("x", "x_dot", "theta", "theta_dot"),
        "observation_dtype": "float32",
        "observation_normalization": False,
        "hidden_sizes": (128, 128),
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
        "optimizer_betas": (0.9, 0.999),
        "optimizer_epsilon": 1e-08,
        "optimizer_weight_decay": 0.01,
        "amsgrad": True,
        "loss": "SmoothL1Loss",
        "loss_beta": 1.0,
        "loss_reduction": "mean",
        "gradient_clip_mode": "value",
        "gradient_clip_value": 100.0,
    }
    for key, expected_value in expected.items():
        if result[key] != expected_value:
            raise ContractValidationError(f"DQN {key} 与预注册矩阵不一致")
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
