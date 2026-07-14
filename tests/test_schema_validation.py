"""T02 Draft 2020-12 JSON Schema 验证测试。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.contracts import (  # noqa: E402
    EpisodeRecord,
    EvaluationRecord,
    TrajectoryStepRecord,
)
from cartpole_experiment.runner import (  # noqa: E402
    build_run_metadata,
    collect_platform_info,
    sha256_file,
)


HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None
if HAS_JSONSCHEMA:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource


@unittest.skipUnless(HAS_JSONSCHEMA, "jsonschema dev/QA 依赖尚未安装")
class Draft202012SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schemas = {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((PROJECT_ROOT / "schemas").glob("*.json"))
        }
        resources = [
            (schema["$id"], Resource.from_contents(schema))
            for schema in cls.schemas.values()
        ]
        cls.registry = Registry().with_resources(resources)
        cls.version = importlib.metadata.version("jsonschema")

    def validator(self, schema_name: str) -> Draft202012Validator:
        return Draft202012Validator(
            self.schemas[schema_name],
            registry=self.registry,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )

    def assert_valid(self, schema_name: str, instance: object) -> None:
        self.validator(schema_name).validate(instance)

    def assert_invalid(self, schema_name: str, instance: object) -> None:
        with self.assertRaises(Exception):
            self.validator(schema_name).validate(instance)

    def test_validator_version_is_locked(self) -> None:
        self.assertEqual(self.version, "4.26.0")
        self.assertEqual(
            Draft202012Validator.META_SCHEMA["$id"],
            "https://json-schema.org/draft/2020-12/schema",
        )

    def test_all_project_schemas_are_valid_draft202012_schemas(self) -> None:
        for name, schema in self.schemas.items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)

    def test_registered_config_state_and_report_metadata_validate(self) -> None:
        self.assert_valid(
            "experiment_matrix.schema.json",
            json.loads((PROJECT_ROOT / "configs/experiment_matrix.json").read_text(encoding="utf-8")),
        )
        self.assert_valid(
            "project_state.schema.json",
            json.loads((PROJECT_ROOT / "state/project_state.json").read_text(encoding="utf-8")),
        )
        self.assert_valid(
            "report_metadata.schema.json",
            json.loads((PROJECT_ROOT / "configs/report_metadata.json").read_text(encoding="utf-8")),
        )

    def test_record_and_metadata_positive_samples_validate(self) -> None:
        self.assert_valid("episode_record.schema.json", episode_sample())
        self.assert_valid("evaluation_record.schema.json", evaluation_sample())
        self.assert_valid("trajectory_step_record.schema.json", trajectory_sample())
        self.assert_valid("run_metadata.schema.json", run_metadata_sample())
        self.assert_valid("benchmark_summary.schema.json", benchmark_summary_sample())

    def test_additional_properties_are_rejected(self) -> None:
        payload = episode_sample()
        payload["unexpected"] = 1
        self.assert_invalid("episode_record.schema.json", payload)

    def test_required_fields_are_enforced(self) -> None:
        payload = run_metadata_sample()
        payload.pop("source_run_id")
        self.assert_invalid("run_metadata.schema.json", payload)

    def test_enum_and_mapping_mismatches_are_rejected(self) -> None:
        payload = evaluation_sample()
        payload["config_id"] = "q_native"
        self.assert_invalid("evaluation_record.schema.json", payload)

    def test_null_semantics_are_enforced(self) -> None:
        payload = trajectory_sample()
        payload["train_seed"] = None
        self.assert_invalid("trajectory_step_record.schema.json", payload)

    def test_project_state_gate_consistency_is_enforced(self) -> None:
        payload = json.loads((PROJECT_ROOT / "state/project_state.json").read_text(encoding="utf-8"))
        payload["phase"] = "complete"
        payload["p02_repository"] = {
            "status": "pending",
            "repository_url": None,
            "repository_commit": None,
            "approved_by": None,
            "approved_at_utc": None,
        }
        self.assert_invalid("project_state.schema.json", payload)


def matrix_payload() -> dict[str, object]:
    return json.loads((PROJECT_ROOT / "configs/experiment_matrix.json").read_text(encoding="utf-8"))


def q_shaped_entry() -> dict[str, object]:
    for entry in matrix_payload()["configs"]:  # type: ignore[index]
        if entry["config_id"] == "q_shaped":
            return deepcopy(entry)
    raise AssertionError("q_shaped missing")


def episode_sample() -> dict[str, object]:
    return EpisodeRecord(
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
    ).to_dict()


def evaluation_sample() -> dict[str, object]:
    return EvaluationRecord(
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
        max_abs_theta=0.2,
        action_switch_rate=0.5,
        wall_time_seconds=0.1,
    ).to_dict()


def trajectory_sample() -> dict[str, object]:
    return TrajectoryStepRecord(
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
    ).to_dict()


def run_metadata_sample() -> dict[str, object]:
    matrix = matrix_payload()
    entry = q_shaped_entry()
    return build_run_metadata(
        run_id="smoke_training_q_shaped_seed0",
        run_kind="smoke_training",
        formal=False,
        config_id="q_shaped",
        algorithm="q_learning",
        reward_mode="position_angle",
        train_seed=0,
        train_steps=2000,
        checkpoint_step=None,
        algorithm_params=entry["algorithm_params"],  # type: ignore[arg-type]
        environment=matrix["environment"],  # type: ignore[arg-type]
        command=["cartpole-experiment", "smoke-test"],
        started_at_utc="2026-07-13T12:00:00Z",
        ended_at_utc="2026-07-13T12:00:01Z",
        status="completed",
        exit_code=0,
        source_run_id=None,
        supersedes_run_id=None,
        matrix_sha256=sha256_file(PROJECT_ROOT / "configs/experiment_matrix.json"),
        config_sha256="1" * 64,
        source_manifest_sha256="2" * 64,
        git_commit=None,
    )


def benchmark_summary_sample() -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "formal": False,
        "host_kind": "local",
        "hardware": collect_platform_info(),
        "hardware_fingerprint_sha256": "3" * 64,
        "matrix_sha256": sha256_file(PROJECT_ROOT / "configs/experiment_matrix.json"),
        "git_commit": None,
        "source_manifest_sha256": "4" * 64,
        "created_at_utc": "2026-07-13T12:00:00Z",
        "output_root": "/tmp/cartpole-benchmark",
        "peak_rss_method": "resource.getrusage_ru_maxrss_normalized_to_bytes",
        "runs": [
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
        ],
        "projected_total_wall_time_seconds": 10.0,
        "projected_storage_bytes": 1,
    }


if __name__ == "__main__":
    unittest.main()
