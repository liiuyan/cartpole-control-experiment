"""T08 benchmark 摘要与 P01 门禁记录测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.errors import ContractValidationError  # noqa: E402
from cartpole_experiment.runner import (  # noqa: E402
    approve_execution_host,
    build_benchmark_summary,
    hardware_fingerprint_sha256,
    run_benchmark,
)


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_summary_fingerprint_and_projection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = build_benchmark_summary(
                host_kind="local",
                hardware=hardware_sample(),
                matrix_path=PROJECT_ROOT / "configs/experiment_matrix.json",
                output_root=tmpdir,
                runs=[
                    {
                        "config_id": "q_shaped",
                        "algorithm": "q_learning",
                        "train_seed": 0,
                        "train_steps": 10000,
                        "wall_time_seconds": 10.0,
                        "steps_per_second": 1000.0,
                        "peak_rss_bytes": 100,
                        "checkpoint_bytes": 20,
                    },
                    {
                        "config_id": "dqn_shaped",
                        "algorithm": "dqn",
                        "train_seed": 0,
                        "train_steps": 10000,
                        "wall_time_seconds": 100.0,
                        "steps_per_second": 100.0,
                        "peak_rss_bytes": 200,
                        "checkpoint_bytes": 200,
                    },
                ],
            )
        self.assertEqual(summary["hardware_fingerprint_sha256"], hardware_fingerprint_sha256(hardware_sample()))
        self.assertEqual(summary["projected_total_wall_time_seconds"], 13000.0)
        self.assertEqual(summary["projected_storage_bytes"], 14300)
        self.assertEqual([run["config_id"] for run in summary["runs"]], ["q_shaped", "dqn_shaped"])

    def test_benchmark_rejects_project_results_output_root(self) -> None:
        with self.assertRaises(ContractValidationError):
            run_benchmark(
                PROJECT_ROOT / "configs/experiment_matrix.json",
                PROJECT_ROOT / "results" / "benchmark_tmp",
            )

    def test_approve_execution_updates_only_p01_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            (temp_root / "results/summary").mkdir(parents=True)
            state_path = temp_root / "state.json"
            state = json.loads((PROJECT_ROOT / "state/project_state.json").read_text(encoding="utf-8"))
            state["phase"] = "benchmark_complete_waiting_p01"
            state_path.write_text(json.dumps(state), encoding="utf-8")

            summary = build_benchmark_summary(
                host_kind="local",
                hardware=hardware_sample(),
                matrix_path=PROJECT_ROOT / "configs/experiment_matrix.json",
                output_root=temp_root,
                runs=fake_runs(),
            )
            summary_path = temp_root / "results/summary/benchmark_local.json"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")

            previous = Path.cwd()
            try:
                os.chdir(temp_root)
                approve_execution_host(
                    state_path,
                    host="local",
                    benchmark_summary_path=summary_path,
                    hardware_fingerprint=summary["hardware_fingerprint_sha256"],
                    approved_by="unit-test",
                )
            finally:
                os.chdir(previous)

            updated = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["phase"], "formal_execution_approved")
        self.assertEqual(updated["p01_execution_host"]["status"], "approved")
        self.assertEqual(updated["p01_execution_host"]["selected_host"], "local")
        self.assertEqual(updated["p01_execution_host"]["benchmark_summary_path"], "results/summary/benchmark_local.json")
        self.assertEqual(updated["p02_repository"], state["p02_repository"])


def hardware_sample() -> dict[str, object]:
    return {
        "os": "Darwin",
        "os_version": "25.0.0",
        "architecture": "arm64",
        "cpu": "arm64",
        "logical_cores": 10,
        "physical_cores": None,
        "memory_bytes": None,
        "device": "cpu",
        "torch_num_threads": 1,
    }


def fake_runs() -> list[dict[str, object]]:
    return [
        {
            "config_id": "q_shaped",
            "algorithm": "q_learning",
            "train_seed": 0,
            "train_steps": 10000,
            "wall_time_seconds": 1.0,
            "steps_per_second": 10000.0,
            "peak_rss_bytes": 1,
            "checkpoint_bytes": 1,
        },
        {
            "config_id": "dqn_shaped",
            "algorithm": "dqn",
            "train_seed": 0,
            "train_steps": 10000,
            "wall_time_seconds": 2.0,
            "steps_per_second": 5000.0,
            "peak_rss_bytes": 1,
            "checkpoint_bytes": 1,
        },
    ]


if __name__ == "__main__":
    unittest.main()
