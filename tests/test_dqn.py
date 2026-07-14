"""T04 DQN 单元测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.contracts import Transition  # noqa: E402
from cartpole_experiment.dqn import (  # noqa: E402
    DQNController,
    DQNNetwork,
    ReplayBuffer,
    bellman_targets,
    dqn_epsilon,
    expected_optimizer_steps,
)
from cartpole_experiment.errors import ContractValidationError  # noqa: E402


def dqn_params() -> dict[str, object]:
    payload = json.loads(
        (PROJECT_ROOT / "configs/experiment_matrix.json").read_text(encoding="utf-8")
    )
    for entry in payload["configs"]:
        if entry["config_id"] == "dqn_shaped":
            return entry["algorithm_params"]
    raise AssertionError("dqn_shaped missing")


def transition(index: int, *, terminated: bool = False, truncated: bool = False) -> Transition:
    value = index / 1000.0
    return Transition(
        observation=(value, 0.0, 0.0, 0.0),
        action=index % 2,
        train_reward=1.0,
        raw_reward=1.0,
        next_observation=(value + 0.01, 0.0, 0.0, 0.0),
        terminated=terminated,
        truncated=truncated,
    )


class DQNNetworkTests(unittest.TestCase):
    def test_network_shape_and_layers(self) -> None:
        network = DQNNetwork()
        layers = list(network.net)
        self.assertIsInstance(layers[0], nn.Linear)
        self.assertEqual((layers[0].in_features, layers[0].out_features), (4, 128))
        self.assertIsInstance(layers[1], nn.ReLU)
        self.assertEqual((layers[2].in_features, layers[2].out_features), (128, 128))
        self.assertIsInstance(layers[3], nn.ReLU)
        self.assertEqual((layers[4].in_features, layers[4].out_features), (128, 2))
        self.assertEqual(network(torch.zeros(4)).shape, (2,))
        self.assertEqual(network(torch.zeros(3, 4)).shape, (3, 2))

    def test_epsilon_formula(self) -> None:
        self.assertEqual(dqn_epsilon(0, start=0.9, end=0.01, decay_constant=2500), 0.9)
        self.assertAlmostEqual(
            dqn_epsilon(2500, start=0.9, end=0.01, decay_constant=2500),
            0.01 + 0.89 / math.e,
        )
        values = [
            dqn_epsilon(step, start=0.9, end=0.01, decay_constant=2500)
            for step in (0, 100, 1000, 10000)
        ]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreaterEqual(values[-1], 0.01)

    def test_bellman_target_masks_only_terminated(self) -> None:
        rewards = torch.tensor([1.0, 1.0, 1.0])
        next_q = torch.tensor([10.0, 10.0, 10.0])
        terminated = torch.tensor([False, True, False])
        targets = bellman_targets(rewards, next_q, terminated, gamma=0.99)
        self.assertTrue(torch.allclose(targets, torch.tensor([10.9, 1.0, 10.9])))

    def test_expected_optimizer_step_count(self) -> None:
        self.assertEqual(expected_optimizer_steps(127, 128), 0)
        self.assertEqual(expected_optimizer_steps(128, 128), 1)
        self.assertEqual(expected_optimizer_steps(100000, 128), 99873)


class ReplayBufferTests(unittest.TestCase):
    def test_fifo_overwrite_and_sampling_without_replacement(self) -> None:
        buffer = ReplayBuffer(capacity=3, seed=0)
        for index in range(5):
            buffer.push(transition(index))
        self.assertEqual(len(buffer), 3)
        self.assertEqual(buffer.position, 2)
        sample = buffer.sample(3)
        self.assertEqual(len(set(sample["indices"].tolist())), 3)
        with self.assertRaises(ContractValidationError):
            buffer.sample(4)


class DQNControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = dqn_params()

    def test_initial_target_matches_policy_and_has_no_grad(self) -> None:
        controller = DQNController(self.params, seed=0)
        for policy, target in zip(controller.policy_net.parameters(), controller.target_net.parameters()):
            self.assertTrue(torch.equal(policy, target))
            self.assertFalse(target.requires_grad)

    def test_act_uses_lowest_index_for_greedy_tie(self) -> None:
        controller = DQNController(self.params, seed=0)
        for parameter in controller.policy_net.parameters():
            parameter.data.zero_()
        action = controller.act((0.0, 0.0, 0.0, 0.0), explore=False)
        self.assertEqual(action, 0)

    def test_optimization_starts_at_128th_transition(self) -> None:
        controller = DQNController(self.params, seed=0)
        for index in range(127):
            metrics = controller.learn(transition(index))
            self.assertIsNone(metrics["loss"])
        self.assertEqual(controller.optimizer_step_count, 0)
        self.assertEqual(controller.target_update_count, 127)
        metrics = controller.learn(transition(127))
        self.assertIsNotNone(metrics["loss"])
        self.assertEqual(controller.optimizer_step_count, 1)
        self.assertEqual(controller.target_update_count, 128)

    def test_truncated_transition_keeps_bootstrap_path(self) -> None:
        controller = DQNController(self.params, seed=0)
        for index in range(127):
            controller.learn(transition(index))
        metrics = controller.learn(transition(127, terminated=False, truncated=True))
        self.assertIsNotNone(metrics["loss"])
        self.assertEqual(controller.optimizer_step_count, 1)
        batch = controller.replay.sample(128)
        self.assertIn(True, batch["truncated"].tolist())
        self.assertIn(False, batch["terminated"].tolist())

    def test_soft_update_formula(self) -> None:
        controller = DQNController(self.params, seed=0)
        with torch.no_grad():
            for parameter in controller.policy_net.parameters():
                parameter.fill_(2.0)
            for parameter in controller.target_net.parameters():
                parameter.fill_(1.0)
        controller._soft_update_target()
        for parameter in controller.target_net.parameters():
            self.assertTrue(torch.allclose(parameter, torch.full_like(parameter, 1.005)))

    def test_save_and_load_round_trip(self) -> None:
        controller = DQNController(self.params, seed=0)
        for index in range(128):
            controller.learn(transition(index))
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "dqn.pt"
            controller.save(checkpoint)
            with self.assertRaises(ContractValidationError):
                controller.save(checkpoint)
            loaded = DQNController(self.params, seed=999)
            loaded.load(checkpoint)
            for loaded_param, original_param in zip(
                loaded.policy_net.parameters(),
                controller.policy_net.parameters(),
            ):
                self.assertTrue(torch.allclose(loaded_param, original_param))
            self.assertEqual(loaded.global_step, controller.global_step)
            self.assertEqual(loaded.optimizer_step_count, controller.optimizer_step_count)
            self.assertEqual(len(loaded.replay), len(controller.replay))

    def test_load_rejects_parameter_mismatch(self) -> None:
        controller = DQNController(self.params, seed=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "dqn.pt"
            controller.save(checkpoint)
            other = dict(self.params)
            other["learning_rate"] = 0.001
            with self.assertRaises(ContractValidationError):
                DQNController(other, seed=0).load(checkpoint)

    def test_non_finite_observation_fails(self) -> None:
        controller = DQNController(self.params, seed=0)
        with self.assertRaises(ContractValidationError):
            controller.act((0.0, np.nan, 0.0, 0.0), explore=False)


if __name__ == "__main__":
    unittest.main()
