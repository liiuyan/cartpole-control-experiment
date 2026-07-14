"""T01 CartPole-v1 环境契约测试。"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.environment import (  # noqa: E402
    MAX_EPISODE_STEPS,
    THETA_TERMINATION_ABS_RADIANS,
    X_TERMINATION_ABS,
    cartpole_contract_facts,
    make_environment,
)
from cartpole_experiment.errors import ContractValidationError  # noqa: E402


HAS_GYMNASIUM = importlib.util.find_spec("gymnasium") is not None


@unittest.skipUnless(HAS_GYMNASIUM, "Gymnasium 运行依赖尚未安装")
class CartPoleEnvironmentTests(unittest.TestCase):
    def test_create_and_reset_cartpole_v1(self) -> None:
        env = make_environment(seed=0)
        try:
            observation, info = env.reset()
            self.assertEqual(env.spec.id, "CartPole-v1")
            self.assertEqual(env.observation_space.shape, (4,))
            self.assertEqual(str(env.observation_space.dtype), "float32")
            self.assertEqual(env.action_space.n, 2)
            self.assertEqual(observation.shape, (4,))
            self.assertEqual(str(observation.dtype), "float32")
            self.assertEqual(info, {})
            self.assertTrue(all(math.isfinite(float(item)) for item in observation))
        finally:
            env.close()

    def test_time_limit_and_native_thresholds_are_preserved(self) -> None:
        env = make_environment(seed=0)
        try:
            self.assertEqual(env.spec.max_episode_steps, MAX_EPISODE_STEPS)
            self.assertEqual(env.env._max_episode_steps, MAX_EPISODE_STEPS)
            self.assertTrue(math.isclose(env.unwrapped.x_threshold, X_TERMINATION_ABS))
            self.assertTrue(
                math.isclose(
                    env.unwrapped.theta_threshold_radians,
                    THETA_TERMINATION_ABS_RADIANS,
                )
            )
            self.assertTrue(
                math.isclose(env.unwrapped.theta_threshold_radians, math.pi / 15)
            )
            self.assertTrue(math.isclose(env.unwrapped.force_mag, 10.0))
            self.assertTrue(math.isclose(env.unwrapped.tau, 0.02))
        finally:
            env.close()

    def test_fixed_seed_reset_is_reproducible(self) -> None:
        env_a = make_environment(seed=123)
        env_b = make_environment(seed=123)
        try:
            obs_a, _ = env_a.reset()
            obs_b, _ = env_b.reset()
            self.assertEqual(
                tuple(float(item) for item in obs_a),
                tuple(float(item) for item in obs_b),
            )
        finally:
            env_a.close()
            env_b.close()

    def test_invalid_actions_are_rejected_before_env_step(self) -> None:
        env = make_environment(seed=0)
        try:
            env.reset()
            for action in (2, -1, True, False, 1.0):
                with self.subTest(action=action), self.assertRaises(
                    ContractValidationError
                ):
                    env.step(action)  # type: ignore[arg-type]
        finally:
            env.close()

    def test_step_returns_native_reward_and_separate_flags(self) -> None:
        env = make_environment(seed=0)
        try:
            env.reset()
            next_observation, raw_reward, terminated, truncated, info = env.step(0)
            self.assertEqual(next_observation.shape, (4,))
            self.assertEqual(str(next_observation.dtype), "float32")
            self.assertEqual(raw_reward, 1.0)
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
            self.assertIsInstance(info, dict)
        finally:
            env.close()

    def test_contract_facts_match_experiment_matrix(self) -> None:
        facts = cartpole_contract_facts()
        self.assertEqual(facts["id"], "CartPole-v1")
        self.assertEqual(facts["max_episode_steps"], 500)
        self.assertEqual(facts["x_termination_abs"], 2.4)
        self.assertEqual(facts["theta_termination_abs_radians"], math.pi / 15)
        self.assertEqual(facts["action_force"], {0: -10.0, 1: 10.0})
        self.assertEqual(
            facts["physics"],
            {
                "gravity": 9.8,
                "mass_cart": 1.0,
                "mass_pole": 0.1,
                "length_half_pole": 0.5,
                "force_magnitude": 10.0,
                "time_step": 0.02,
                "kinematics_integrator": "euler",
            },
        )


if __name__ == "__main__":
    unittest.main()
