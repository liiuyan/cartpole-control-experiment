"""T06 训练运行器与检查点测试。"""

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
from cartpole_experiment.errors import ContractValidationError  # noqa: E402
from cartpole_experiment.runner import run_training_job  # noqa: E402


def q_shaped_config():
    return next(
        config
        for config in load_experiment_configs(PROJECT_ROOT / "configs/experiment_matrix.json")
        if config.config_id == "q_shaped"
    )


class RunnerTests(unittest.TestCase):
    def test_short_training_writes_budget_cutoff_and_checkpoints(self) -> None:
        config = q_shaped_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = run_training_job(
                config,
                train_seed=0,
                output_root=tmpdir,
                train_steps=5,
                checkpoint_steps=(0, 5),
                formal=False,
                run_kind="smoke_training",
                run_id="unit_q_shaped_seed0",
            )
            with Path(paths["episodes"]).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["global_step_start"], "0")
            self.assertEqual(rows[0]["global_step_end"], "5")
            self.assertEqual(rows[0]["episode_length"], "5")
            self.assertEqual(rows[0]["raw_return"], "5.0")
            self.assertEqual(rows[0]["terminated"], "false")
            self.assertEqual(rows[0]["truncated"], "true")
            self.assertEqual(rows[0]["termination_reason"], "budget_cutoff")

            checkpoints = sorted((Path(tmpdir) / "checkpoints/unit_q_shaped_seed0").glob("*"))
            self.assertEqual([path.name for path in checkpoints], ["checkpoint_000000.npz", "checkpoint_000005.npz"])

    def test_nonformal_training_refuses_project_results_root(self) -> None:
        with self.assertRaises(ContractValidationError):
            run_training_job(
                q_shaped_config(),
                train_seed=0,
                output_root=PROJECT_ROOT / "results",
                train_steps=1,
                checkpoint_steps=(0, 1),
                formal=False,
                run_kind="smoke_training",
                run_id="should_not_write",
            )

    def test_formal_cli_rejects_pending_p01(self) -> None:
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
                    "train",
                    "--matrix",
                    str(PROJECT_ROOT / "configs/experiment_matrix.json"),
                    "--state",
                    str(state_path),
                    "--config-id",
                    "q_shaped",
                    "--seed",
                    "0",
                    "--output-root",
                    tmpdir,
                ],
                cwd=PROJECT_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("P01", result.stderr)


if __name__ == "__main__":
    unittest.main()
