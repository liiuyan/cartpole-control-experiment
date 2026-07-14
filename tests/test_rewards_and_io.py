"""T02 奖励函数与基础产物写入测试。"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.contracts import EpisodeRecord  # noqa: E402
from cartpole_experiment.errors import ContractValidationError  # noqa: E402
from cartpole_experiment.rewards import (  # noqa: E402
    THETA_NORMALIZATION_RADIANS,
    compute_train_reward,
)
from cartpole_experiment.runner import (  # noqa: E402
    atomic_write_csv_records,
    atomic_write_json,
    make_run_id,
    sha256_file,
)


class RewardFunctionTests(unittest.TestCase):
    def test_native_reward_preserves_raw_reward(self) -> None:
        self.assertEqual(
            compute_train_reward(
                "native",
                next_observation=(9.0, 0.0, 9.0, 0.0),
                raw_reward=1.0,
                terminated=True,
            ),
            1.0,
        )

    def test_position_angle_boundaries(self) -> None:
        cases = (
            ((0.0, 0.0, 0.0, 0.0), 1.0),
            ((2.4, 0.0, 0.0, 0.0), 0.5),
            ((0.0, 0.0, THETA_NORMALIZATION_RADIANS, 0.0), 0.5),
            ((2.4, 0.0, THETA_NORMALIZATION_RADIANS, 0.0), 0.0),
            ((9.9, 0.0, 9.9, 0.0), 0.0),
            ((-2.4, 3.0, -THETA_NORMALIZATION_RADIANS, -3.0), 0.0),
        )
        for observation, expected in cases:
            with self.subTest(observation=observation):
                self.assertAlmostEqual(
                    compute_train_reward(
                        "position_angle",
                        next_observation=observation,
                        raw_reward=1.0,
                        terminated=False,
                    ),
                    expected,
                )

    def test_position_angle_ignores_velocity_terms(self) -> None:
        base = compute_train_reward(
            "position_angle",
            next_observation=(0.2, -99.0, 0.01, 42.0),
            raw_reward=1.0,
            terminated=False,
        )
        changed_velocities = compute_train_reward(
            "position_angle",
            next_observation=(0.2, 99.0, 0.01, -42.0),
            raw_reward=1.0,
            terminated=False,
        )
        self.assertEqual(base, changed_velocities)

    def test_true_termination_overrides_shaping(self) -> None:
        self.assertEqual(
            compute_train_reward(
                "position_angle",
                next_observation=(0.0, 0.0, 0.0, 0.0),
                raw_reward=1.0,
                terminated=True,
            ),
            -1.0,
        )

    def test_invalid_reward_inputs_fail(self) -> None:
        invalid_calls = (
            dict(reward_mode="missing", next_observation=(0.0,) * 4, raw_reward=1.0, terminated=False),
            dict(reward_mode="native", next_observation=(0.0,) * 4, raw_reward=True, terminated=False),
            dict(reward_mode="position_angle", next_observation=(0.0,) * 3, raw_reward=1.0, terminated=False),
            dict(reward_mode="position_angle", next_observation=(float("nan"), 0.0, 0.0, 0.0), raw_reward=1.0, terminated=False),
            dict(reward_mode="position_angle", next_observation=(0.0,) * 4, raw_reward=1.0, terminated=1),
        )
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs), self.assertRaises(ContractValidationError):
                compute_train_reward(**kwargs)  # type: ignore[arg-type]


class OutputWriterTests(unittest.TestCase):
    def test_make_run_id_is_timestamped_and_seeded(self) -> None:
        run_id = make_run_id(
            "q_shaped",
            0,
            now=datetime(2026, 7, 13, 12, 0, 1, 123456, tzinfo=timezone.utc),
        )
        self.assertEqual(run_id, "20260713T120001123456Z_q_shaped_seed-0")

    def test_atomic_json_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "metadata.json"
            atomic_write_json(path, {"schema_version": "1.0.0"})
            self.assertTrue(path.is_file())
            with self.assertRaises(ContractValidationError):
                atomic_write_json(path, {"schema_version": "1.0.0"})
            self.assertFalse(any(path.parent.glob(".*.tmp-*")))

    def test_atomic_csv_preserves_field_order_and_nulls(self) -> None:
        record = EpisodeRecord(
            run_id="run0",
            config_id="q_shaped",
            algorithm="q_learning",
            reward_mode="position_angle",
            train_seed=0,
            episode_index=0,
            global_step_start=0,
            global_step_end=10,
            episode_length=10,
            raw_return=10.0,
            train_return=9.0,
            terminated=True,
            truncated=False,
            termination_reason="theta_limit",
            epsilon=1.0,
            alpha=0.1,
            mean_loss=None,
            wall_time_seconds=0.1,
            x_rms=0.1,
            theta_rms=0.1,
            max_abs_x=0.2,
            max_abs_theta=0.2,
            action_switch_rate=0.5,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "episodes.csv"
            atomic_write_csv_records(path, [record])
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["schema_version"], "1.0.0")
            self.assertEqual(rows[0]["terminated"], "true")
            self.assertEqual(rows[0]["truncated"], "false")
            self.assertEqual(rows[0]["mean_loss"], "")
            with self.assertRaises(ContractValidationError):
                atomic_write_csv_records(path, [record])

    def test_sha256_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "payload.json"
            path.write_text(json.dumps({"a": 1}), encoding="utf-8")
            self.assertEqual(len(sha256_file(path)), 64)


if __name__ == "__main__":
    unittest.main()
