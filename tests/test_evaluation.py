"""T07 评价器、轨迹和只读性测试。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.contracts import load_experiment_configs  # noqa: E402
from cartpole_experiment.dqn import DQNController  # noqa: E402
from cartpole_experiment.errors import ContractValidationError  # noqa: E402
from cartpole_experiment.evaluation import (  # noqa: E402
    RandomPolicyController,
    controller_state_digest,
    evaluate_controller,
    generate_representative_media,
    run_smoke_evaluation,
)
from cartpole_experiment.q_learning import QLearningController  # noqa: E402


def config_by_id(config_id: str):
    return next(
        config
        for config in load_experiment_configs(PROJECT_ROOT / "configs/experiment_matrix.json")
        if config.config_id == config_id
    )


class RecordingController:
    def __init__(self, action: int = 0) -> None:
        self.action = action
        self.explore_flags: list[bool] = []
        self.learn_calls = 0

    def act(self, observation, explore: bool = False) -> int:
        del observation
        self.explore_flags.append(explore)
        return self.action

    def learn(self, transition) -> None:
        del transition
        self.learn_calls += 1
        raise AssertionError("评价器不得调用 learn()")


class EvaluationTests(unittest.TestCase):
    def test_evaluate_controller_uses_no_exploration_or_learning(self) -> None:
        controller = RecordingController(action=0)
        run = evaluate_controller(
            controller,
            run_id="smoke_eval_q_shaped_seed0",
            config_id="q_shaped",
            algorithm="q_learning",
            reward_mode="position_angle",
            train_seed=0,
            checkpoint_step=2000,
            eval_seeds=(1,),
            preserve_controller=False,
        )
        self.assertEqual(len(run.records), 1)
        self.assertTrue(controller.explore_flags)
        self.assertEqual(set(controller.explore_flags), {False})
        self.assertEqual(controller.learn_calls, 0)
        record = run.records[0]
        self.assertEqual(record.raw_return, float(record.episode_length))
        self.assertEqual(record.success, record.episode_length == 500 and record.truncated and not record.terminated)

    def test_q_learning_evaluation_preserves_supplied_controller_state(self) -> None:
        config = config_by_id("q_shaped")
        controller = QLearningController(config.algorithm_params, seed=0)
        before = controller_state_digest(controller)
        evaluate_controller(
            controller,
            run_id="smoke_eval_q_shaped_seed0",
            config_id=config.config_id,
            algorithm=config.algorithm,
            reward_mode=config.reward_mode,
            train_seed=0,
            checkpoint_step=2000,
            eval_seeds=(1,),
        )
        self.assertEqual(controller_state_digest(controller), before)
        self.assertEqual(controller.global_step, 0)

    def test_dqn_evaluation_preserves_network_optimizer_replay_and_rng(self) -> None:
        config = config_by_id("dqn_shaped")
        controller = DQNController(config.algorithm_params, seed=0)
        controller.global_step = 2000
        before = controller_state_digest(controller)
        evaluate_controller(
            controller,
            run_id="smoke_eval_dqn_shaped_seed0",
            config_id=config.config_id,
            algorithm=config.algorithm,
            reward_mode=config.reward_mode,
            train_seed=0,
            checkpoint_step=2000,
            eval_seeds=(1,),
        )
        self.assertEqual(controller_state_digest(controller), before)
        self.assertEqual(controller.optimizer_step_count, 0)
        self.assertEqual(len(controller.replay), 0)

    def test_representative_random_trajectory_is_contiguous(self) -> None:
        run = evaluate_controller(
            RandomPolicyController(0),
            run_id="representative_random_seed0",
            config_id="random_baseline",
            algorithm="random",
            reward_mode="native",
            train_seed=0,
            checkpoint_step=0,
            eval_seeds=(20000,),
            preserve_controller=False,
            capture_trajectory=True,
        )
        record = run.records[0]
        self.assertEqual(len(run.trajectories), record.episode_length)
        self.assertEqual([step.step_index for step in run.trajectories], list(range(record.episode_length)))
        self.assertEqual(run.trajectories[-1].terminated, record.terminated)
        self.assertEqual(run.trajectories[-1].truncated, record.truncated)

    def test_duplicate_eval_seeds_are_rejected(self) -> None:
        with self.assertRaises(ContractValidationError):
            evaluate_controller(
                RecordingController(),
                run_id="smoke_eval_q_shaped_seed0",
                config_id="q_shaped",
                algorithm="q_learning",
                reward_mode="position_angle",
                train_seed=0,
                checkpoint_step=2000,
                eval_seeds=(1, 1),
                preserve_controller=False,
            )

    def test_smoke_evaluation_writes_csv_and_metadata(self) -> None:
        config = config_by_id("q_shaped")
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "checkpoint_002000.npz"
            controller = QLearningController(config.algorithm_params, seed=0)
            controller.global_step = 2000
            controller.save(checkpoint)

            paths = run_smoke_evaluation(
                config,
                train_seed=0,
                checkpoint_path=checkpoint,
                source_run_id="smoke_training_q_shaped_seed0",
                output_root=tmpdir,
                matrix_path=PROJECT_ROOT / "configs/experiment_matrix.json",
                run_id="smoke_eval_q_shaped_seed0",
            )
            with Path(paths["evaluations"]).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            metadata = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["eval_seed"], "1")
        self.assertEqual(rows[0]["checkpoint_step"], "2000")
        self.assertEqual(metadata["run_kind"], "smoke_evaluation")
        self.assertFalse(metadata["formal"])
        self.assertEqual(metadata["source_run_id"], "smoke_training_q_shaped_seed0")

    def test_representative_media_manifest_writes_to_temporary_results(self) -> None:
        q_config = config_by_id("q_shaped")
        dqn_config = config_by_id("dqn_shaped")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_training_metadata(root, "q_source_run", q_config, 0)
            self._write_training_metadata(root, "dqn_source_run", dqn_config, 0)

            q_controller = QLearningController(q_config.algorithm_params, seed=0)
            q_controller.global_step = 100000
            q_controller.save(root / "checkpoints/q_source_run/checkpoint_100000.npz")

            dqn_controller = DQNController(dqn_config.algorithm_params, seed=0)
            dqn_controller.global_step = 100000
            dqn_controller.save(root / "checkpoints/dqn_source_run/checkpoint_100000.pt")

            generate_representative_media(PROJECT_ROOT / "configs/experiment_matrix.json", root)

            trajectory_path = root / "evaluations/representative_trajectories.csv"
            manifest_path = root / "media/representative_media_manifest.json"
            with trajectory_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertGreater(len(rows), 0)
        self.assertEqual(manifest["representative_eval_seed"], 20000)
        self.assertEqual({item["config_id"] for item in manifest["subjects"]}, {
            "q_shaped",
            "dqn_shaped",
            "random_baseline",
            "quantized_lqr",
        })

    def test_formal_cli_evaluate_rejects_pending_p01(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "pending_state.json"
            state = json.loads((PROJECT_ROOT / "state/project_state.json").read_text(encoding="utf-8"))
            state["phase"] = "benchmark_complete_waiting_p01"
            state["p01_execution_host"] = {
                "status": "pending",
                "selected_host": None,
                "benchmark_summary_path": None,
                "hardware_fingerprint_sha256": None,
                "approved_by": None,
                "approved_at_utc": None,
            }
            state_path.write_text(json.dumps(state), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cartpole_experiment",
                    "evaluate",
                    "--matrix",
                    str(PROJECT_ROOT / "configs/experiment_matrix.json"),
                    "--state",
                    str(state_path),
                    "--results-root",
                    tmpdir,
                    "--phase",
                    "periodic",
                ],
                cwd=PROJECT_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("P01", result.stderr)

    def _write_training_metadata(self, root: Path, run_id: str, config, train_seed: int) -> None:
        raw = root / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": run_id,
            "run_kind": "training",
            "status": "completed",
            "formal": True,
            "config_id": config.config_id,
            "algorithm": config.algorithm,
            "reward_mode": config.reward_mode,
            "train_seed": train_seed,
            "train_steps": config.train_steps,
        }
        (raw / f"{run_id}_metadata.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )


if __name__ == "__main__":
    unittest.main()
