"""T03 Q-learning 单元测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.contracts import Transition  # noqa: E402
from cartpole_experiment.errors import ContractValidationError  # noqa: E402
from cartpole_experiment.q_learning import (  # noqa: E402
    QLearningController,
    discretize_observation,
    linear_epsilon,
    td_update,
)


def matrix_params(config_id: str = "q_shaped") -> dict[str, object]:
    payload = json.loads(
        (PROJECT_ROOT / "configs/experiment_matrix.json").read_text(encoding="utf-8")
    )
    for entry in payload["configs"]:
        if entry["config_id"] == config_id:
            return entry["algorithm_params"]
    raise AssertionError(f"missing config {config_id}")


class DiscretizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = matrix_params()
        self.bins = self.params["bins"]
        self.bounds = self.params["bounds"]

    def test_shape_and_origin_index(self) -> None:
        self.assertEqual(
            discretize_observation((0.0, 0.0, 0.0, 0.0), bins=self.bins, bounds=self.bounds),
            (2, 3, 5, 5),
        )

    def test_low_and_high_endpoints(self) -> None:
        low = tuple(pair[0] for pair in self.bounds)  # type: ignore[index]
        high = tuple(pair[1] for pair in self.bounds)  # type: ignore[index]
        self.assertEqual(discretize_observation(low, bins=self.bins, bounds=self.bounds), (0, 0, 0, 0))
        self.assertEqual(discretize_observation(high, bins=self.bins, bounds=self.bounds), (3, 5, 9, 9))

    def test_internal_boundaries_map_to_right_bin(self) -> None:
        for dim, (low, high) in enumerate(self.bounds):  # type: ignore[assignment]
            bin_count = self.bins[dim]  # type: ignore[index]
            for k in range(1, bin_count):
                boundary = low + k * (high - low) / bin_count
                observation = [0.0, 0.0, 0.0, 0.0]
                observation[dim] = boundary
                self.assertEqual(
                    discretize_observation(observation, bins=self.bins, bounds=self.bounds)[dim],
                    k,
                )
                observation[dim] = np.nextafter(boundary, -math.inf)
                self.assertEqual(
                    discretize_observation(observation, bins=self.bins, bounds=self.bounds)[dim],
                    k - 1,
                )

    def test_out_of_bounds_values_are_clipped(self) -> None:
        self.assertEqual(
            discretize_observation((-999.0, -999.0, -999.0, -999.0), bins=self.bins, bounds=self.bounds),
            (0, 0, 0, 0),
        )
        self.assertEqual(
            discretize_observation((999.0, 999.0, 999.0, 999.0), bins=self.bins, bounds=self.bounds),
            (3, 5, 9, 9),
        )

    def test_non_finite_observation_fails(self) -> None:
        with self.assertRaises(ContractValidationError):
            discretize_observation((0.0, float("nan"), 0.0, 0.0), bins=self.bins, bounds=self.bounds)


class ScheduleAndUpdateTests(unittest.TestCase):
    def test_linear_epsilon_endpoints(self) -> None:
        for decay in (40000, 80000, 100000):
            self.assertEqual(linear_epsilon(0, start=1.0, end=0.05, decay_steps=decay), 1.0)
            self.assertAlmostEqual(
                linear_epsilon(decay // 2, start=1.0, end=0.05, decay_steps=decay),
                0.525,
            )
            self.assertEqual(
                linear_epsilon(decay, start=1.0, end=0.05, decay_steps=decay),
                0.05,
            )
            self.assertEqual(
                linear_epsilon(decay + 1, start=1.0, end=0.05, decay_steps=decay),
                0.05,
            )

    def test_td_update_alpha_boundaries(self) -> None:
        self.assertEqual(td_update(3.0, 10.0, 0.0), 3.0)
        self.assertEqual(td_update(3.0, 10.0, 1.0), 10.0)
        self.assertEqual(td_update(3.0, 10.0, 0.5), 6.5)


class QLearningControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = matrix_params("q_shaped")

    def test_q_table_shape_and_epsilon(self) -> None:
        controller = QLearningController(self.params, seed=0)
        self.assertEqual(controller.q_table.shape, (4, 6, 10, 10, 2))
        self.assertEqual(controller.epsilon(0), 1.0)
        self.assertEqual(controller.epsilon(80000), 0.05)

    def test_true_termination_does_not_bootstrap(self) -> None:
        controller = QLearningController(self.params, seed=0)
        transition = Transition(
            observation=(0.0, 0.0, 0.0, 0.0),
            action=1,
            train_reward=-1.0,
            raw_reward=1.0,
            next_observation=(0.0, 0.0, 0.0, 0.0),
            terminated=True,
            truncated=False,
        )
        metrics = controller.learn(transition)
        state = discretize_observation(
            transition.observation,
            bins=self.params["bins"],  # type: ignore[arg-type]
            bounds=self.params["bounds"],  # type: ignore[arg-type]
        )
        self.assertAlmostEqual(controller.q_table[state + (1,)], -0.1)
        self.assertEqual(metrics["alpha"], 0.1)
        self.assertEqual(controller.update_count, 1)

    def test_truncation_still_bootstraps(self) -> None:
        controller = QLearningController(self.params, seed=0)
        next_state = discretize_observation(
            (1.3, 0.0, 0.0, 0.0),
            bins=self.params["bins"],  # type: ignore[arg-type]
            bounds=self.params["bounds"],  # type: ignore[arg-type]
        )
        controller.q_table[next_state + (0,)] = 2.0
        transition = Transition(
            observation=(0.0, 0.0, 0.0, 0.0),
            action=0,
            train_reward=1.0,
            raw_reward=1.0,
            next_observation=(1.3, 0.0, 0.0, 0.0),
            terminated=False,
            truncated=True,
        )
        controller.learn(transition)
        state = discretize_observation(
            transition.observation,
            bins=self.params["bins"],  # type: ignore[arg-type]
            bounds=self.params["bounds"],  # type: ignore[arg-type]
        )
        self.assertAlmostEqual(controller.q_table[state + (0,)], 0.298)

    def test_act_returns_python_int_and_is_reproducible_for_same_seed(self) -> None:
        first = QLearningController(self.params, seed=123)
        second = QLearningController(self.params, seed=123)
        actions_first = [first.act((0.0, 0.0, 0.0, 0.0), explore=False) for _ in range(10)]
        actions_second = [second.act((0.0, 0.0, 0.0, 0.0), explore=False) for _ in range(10)]
        self.assertEqual(actions_first, actions_second)
        self.assertTrue(all(type(action) is int and action in (0, 1) for action in actions_first))

    def test_save_and_load_round_trip(self) -> None:
        controller = QLearningController(self.params, seed=0)
        controller.learn(
            Transition(
                observation=(0.0, 0.0, 0.0, 0.0),
                action=1,
                train_reward=1.0,
                raw_reward=1.0,
                next_observation=(0.1, 0.0, 0.0, 0.0),
                terminated=False,
                truncated=False,
            )
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "q_checkpoint.npz"
            controller.save(checkpoint)
            with self.assertRaises(ContractValidationError):
                controller.save(checkpoint)
            loaded = QLearningController(self.params, seed=999)
            loaded.load(checkpoint)
            np.testing.assert_allclose(loaded.q_table, controller.q_table)
            self.assertEqual(loaded.global_step, controller.global_step)
            self.assertEqual(loaded.update_count, controller.update_count)
            self.assertEqual(
                loaded.act((0.0, 0.0, 0.0, 0.0), explore=True),
                controller.act((0.0, 0.0, 0.0, 0.0), explore=True),
            )

    def test_load_rejects_parameter_mismatch(self) -> None:
        controller = QLearningController(self.params, seed=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "q_checkpoint.npz"
            controller.save(checkpoint)
            other_params = matrix_params("q_alpha_high")
            with self.assertRaises(ContractValidationError):
                QLearningController(other_params, seed=0).load(checkpoint)


if __name__ == "__main__":
    unittest.main()
