"""无需第三方依赖即可运行的框架合同自检。"""

from __future__ import annotations

import sys
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.contracts import (  # noqa: E402
    EXPECTED_CONFIG_IDS,
    EpisodeRecord,
    EvaluationRecord,
    ExperimentConfig,
    TrajectoryStepRecord,
    Transition,
    load_experiment_configs,
)
from cartpole_experiment.errors import ContractValidationError  # noqa: E402


class TransitionContractTests(unittest.TestCase):
    def test_terminated_and_truncated_are_independent(self) -> None:
        transition = Transition(
            observation=(0.0, 0.0, 0.0, 0.0),
            action=1,
            train_reward=1.0,
            raw_reward=1.0,
            next_observation=(0.1, 0.2, 0.01, 0.02),
            terminated=False,
            truncated=True,
        )
        self.assertFalse(transition.terminated)
        self.assertTrue(transition.truncated)

    def test_invalid_action_is_rejected(self) -> None:
        with self.assertRaises(ContractValidationError):
            Transition((0.0,) * 4, 2, 1.0, 1.0, (0.0,) * 4, False, False)
        with self.assertRaises(ContractValidationError):
            Transition((0.0,) * 4, True, 1.0, 1.0, (0.0,) * 4, False, False)


class ConfigContractTests(unittest.TestCase):
    def test_registered_matrix_expands_to_eight_configs(self) -> None:
        configs = load_experiment_configs(PROJECT_ROOT / "configs/experiment_matrix.json")
        self.assertEqual(len(configs), 8)
        self.assertEqual(tuple(config.config_id for config in configs), EXPECTED_CONFIG_IDS)
        self.assertEqual({config.train_steps for config in configs}, {100000})
        self.assertTrue(all(len(config.train_seeds) == 5 for config in configs))
        self.assertTrue(all(len(config.final_eval_seeds) == 100 for config in configs))
        with self.assertRaises(TypeError):
            configs[0].algorithm_params["alpha"] = 9.9  # type: ignore[index]

    def test_seed_groups_must_be_pairwise_disjoint(self) -> None:
        with self.assertRaises(ContractValidationError):
            ExperimentConfig(
                config_id="q_shaped",
                algorithm="q_learning",
                reward_mode="position_angle",
                train_steps=100000,
                train_seeds=(0,),
                checkpoint_steps=(0, 100000),
                periodic_eval_seeds=(0,),
                final_eval_seeds=(20000,),
                algorithm_params={"alpha": 0.1},
            )


class RecordContractTests(unittest.TestCase):
    def test_budget_cutoff_is_a_record_layer_truncation(self) -> None:
        record = EpisodeRecord(
            run_id="q_shaped_seed0",
            config_id="q_shaped",
            algorithm="q_learning",
            reward_mode="position_angle",
            train_seed=0,
            episode_index=10,
            global_step_start=99980,
            global_step_end=100000,
            episode_length=20,
            raw_return=20.0,
            train_return=19.0,
            terminated=False,
            truncated=True,
            termination_reason="budget_cutoff",
            epsilon=0.05,
            alpha=0.1,
            mean_loss=None,
            wall_time_seconds=0.1,
            x_rms=0.1,
            theta_rms=0.02,
            max_abs_x=0.2,
            max_abs_theta=0.04,
            action_switch_rate=0.5,
        )
        self.assertEqual(record.to_dict()["termination_reason"], "budget_cutoff")

        for updates in (
            {"epsilon": None},
            {"train_seed": 99},
            {"config_id": "dqn_native"},
            {"raw_return": True},
        ):
            with self.subTest(updates=updates), self.assertRaises(ContractValidationError):
                EpisodeRecord(**{**record.to_dict(), **updates})

    def test_success_definition_is_enforced(self) -> None:
        record = EvaluationRecord(
            run_id="q_shaped_seed0_step100000",
            config_id="q_shaped",
            algorithm="q_learning",
            reward_mode="position_angle",
            train_seed=0,
            checkpoint_step=100000,
            eval_seed=20000,
            episode_index=0,
            episode_length=500,
            raw_return=500.0,
            success=True,
            terminated=False,
            truncated=True,
            x_rms=0.1,
            theta_rms=0.02,
            max_abs_x=0.2,
            max_abs_theta=0.04,
            action_switch_rate=0.5,
            wall_time_seconds=0.1,
        )
        self.assertTrue(record.success)

        with self.assertRaises(ContractValidationError):
            EvaluationRecord(
                **{**record.to_dict(), "success": False}
            )
        for updates in (
            {"config_id": "q_native", "reward_mode": "position_angle"},
            {"checkpoint_step": 123},
            {"action_switch_rate": True},
        ):
            with self.subTest(updates=updates), self.assertRaises(ContractValidationError):
                EvaluationRecord(**{**record.to_dict(), **updates})

    def test_random_seed_field_carries_action_rng_seed(self) -> None:
        record = EvaluationRecord(
            run_id="random_action_seed0",
            config_id="random_baseline",
            algorithm="random",
            reward_mode="native",
            train_seed=0,
            checkpoint_step=0,
            eval_seed=20000,
            episode_index=0,
            episode_length=10,
            raw_return=10.0,
            success=False,
            terminated=True,
            truncated=False,
            x_rms=0.1,
            theta_rms=0.1,
            max_abs_x=0.2,
            max_abs_theta=0.21,
            action_switch_rate=0.5,
            wall_time_seconds=0.01,
        )
        self.assertEqual(record.train_seed, 0)

    def test_smoke_evaluation_uses_only_registered_temporary_tuple(self) -> None:
        record = EvaluationRecord(
            run_id="smoke_eval_q_shaped_seed0",
            config_id="q_shaped",
            algorithm="q_learning",
            reward_mode="position_angle",
            train_seed=0,
            checkpoint_step=2000,
            eval_seed=1,
            episode_index=0,
            episode_length=10,
            raw_return=10.0,
            success=False,
            terminated=True,
            truncated=False,
            x_rms=0.1,
            theta_rms=0.1,
            max_abs_x=0.2,
            max_abs_theta=0.21,
            action_switch_rate=0.5,
            wall_time_seconds=0.01,
        )
        self.assertEqual(record.checkpoint_step, 2000)

    def test_representative_trajectory_contract_is_fixed(self) -> None:
        step = TrajectoryStepRecord(
            run_id="q_shaped_seed0_step100000",
            config_id="q_shaped",
            algorithm="q_learning",
            reward_mode="position_angle",
            train_seed=0,
            checkpoint_step=100000,
            eval_seed=20000,
            episode_index=0,
            step_index=0,
            x=0.0,
            x_dot=0.0,
            theta=0.0,
            theta_dot=0.0,
            action=1,
            raw_reward=1.0,
            next_x=0.0,
            next_x_dot=0.1,
            next_theta=0.0,
            next_theta_dot=-0.1,
            terminated=False,
            truncated=False,
        )
        self.assertEqual(step.to_dict()["eval_seed"], 20000)


if __name__ == "__main__":
    unittest.main()
