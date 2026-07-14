"""T11 报告输入包测试。"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from cartpole_experiment.reporting import prepare_report_inputs  # noqa: E402


class ReportingInputTests(unittest.TestCase):
    def test_prepare_report_inputs_writes_traceability_and_waiting_p02_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            project = Path(tmpdir) / "cartpole_experiment"
            workspace = project.parent
            results = project / "results"
            for name in ("configs", "results/summary", "results/figures", "results/media", "results/evaluations"):
                (project / name).mkdir(parents=True, exist_ok=True)
            (workspace / "任务1实验报告参考模板.docx").write_bytes(b"template")
            metadata_path = project / "configs/report_metadata.json"
            metadata_path.write_text(json.dumps(_metadata(), ensure_ascii=False), encoding="utf-8")
            _write_required_results(results)

            manifest_path = prepare_report_inputs(metadata_path, results)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            with (results / "report/numeric_traceability.csv").open(encoding="utf-8", newline="") as handle:
                numeric_rows = list(csv.DictReader(handle))
            with (results / "report/scoring_coverage.csv").open(encoding="utf-8", newline="") as handle:
                scoring_rows = list(csv.DictReader(handle))

        self.assertEqual(manifest["report_status"], "candidate_waiting_p02")
        self.assertEqual(manifest["repository_url_status"], "not_provided")
        self.assertIn("F8", manifest["figure_ids"])
        self.assertTrue(any(row["claim_key"] == "q_shaped episode_length_mean" for row in numeric_rows))
        self.assertEqual(
            next(row for row in scoring_rows if row["id"] == "B3")["status"],
            "waiting_p02",
        )

    def test_prepare_report_inputs_accepts_verified_repository_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            project = Path(tmpdir) / "cartpole_experiment"
            workspace = project.parent
            results = project / "results"
            for name in ("configs", "results/summary", "results/figures", "results/media", "results/evaluations"):
                (project / name).mkdir(parents=True, exist_ok=True)
            (workspace / "任务1实验报告参考模板.docx").write_bytes(b"template")
            metadata_path = project / "configs/report_metadata.json"
            metadata_path.write_text(json.dumps(_metadata(), ensure_ascii=False), encoding="utf-8")
            _write_required_results(results)

            url = "https://github.com/liiuyan/cartpole-control-experiment"
            manifest_path = prepare_report_inputs(metadata_path, results, repository_url=url)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            with (results / "report/scoring_coverage.csv").open(encoding="utf-8", newline="") as handle:
                scoring_rows = list(csv.DictReader(handle))

        self.assertEqual(manifest["report_status"], "final_with_b3_inputs_ready")
        self.assertEqual(manifest["repository_url_status"], "verified_provided")
        self.assertEqual(manifest["repository_url"], url)
        self.assertEqual(next(row for row in scoring_rows if row["id"] == "B3")["status"], "covered")


def _metadata() -> dict[str, object]:
    return {
        "$schema": "../schemas/report_metadata.schema.json",
        "schema_version": "1.0.0",
        "title": "任务1实验报告（基于强化学习的倒立摆控制）",
        "student_name": "李厚言",
        "student_id": "24013443",
        "class_name": "智机试验2402",
        "target_page_min": 18,
        "target_page_max": 24,
        "citation_style": "GB/T 7714 顺序编码制",
        "template_path": "../任务1实验报告参考模板.docx",
        "output_filename": "任务1实验报告_基于强化学习的倒立摆控制_李厚言_24013443.docx",
        "output_path": "../任务1实验报告_基于强化学习的倒立摆控制_李厚言_24013443.docx",
    }


def _write_required_results(results: Path) -> None:
    summary = results / "summary"
    figures = results / "figures"
    media = results / "media"
    evaluations = results / "evaluations"
    _write_json(summary / "audit_report.json", {
        "status": "passed",
        "warnings": [],
        "matrix_sha256": "1" * 64,
        "source_manifest_sha256": "2" * 64,
        "counts": {"training_metadata_json": 40},
        "row_counts": {"blind_rows": 4000},
    })
    _write_json(summary / "benchmark_local.json", {
        "projected_total_wall_time_seconds": 10.0,
        "projected_storage_bytes": 100,
        "runs": [
            {"config_id": "q_shaped", "steps_per_second": 1000.0, "peak_rss_bytes": 10},
            {"config_id": "dqn_shaped", "steps_per_second": 100.0, "peak_rss_bytes": 20},
        ],
    })
    _write_json(summary / "source_manifest_current.json", {"files": []})
    figure_entries = []
    for index in range(1, 9):
        outputs = []
        for ext in ("png", "svg"):
            path = figures / f"F{index}.{ext}"
            path.write_bytes(f"figure-{index}-{ext}".encode("utf-8"))
            outputs.append({"path": f"figures/{path.name}", "sha256": _sha(path)})
        figure_entries.append({"figure_id": f"F{index}", "outputs": outputs})
    _write_json(summary / "figure_manifest.json", {"figures": figure_entries})
    _write_csv(summary / "table_t1_environment_parameters.csv", ["parameter", "value", "unit", "source"], [["max_episode_steps", "500", "steps", "unit"]])
    _write_csv(summary / "table_t2_method_parameters.csv", ["method", "key_parameter", "value", "note"], [["Q-learning", "alpha/gamma", "0.1/0.99", "unit"]])
    _write_csv(summary / "table_t3_experiment_matrix.csv", ["config_id", "train_steps"], [["q_shaped", "100000"]])
    _write_csv(
        summary / "table_t4_final_blind_metrics.csv",
        [
            "config_id", "episode_length_mean", "episode_length_std_across_units",
            "episode_length_within_unit_std_mean", "success_rate_mean", "theta_rms_mean",
            "x_rms_mean", "action_switch_rate_mean", "aulc_mean",
        ],
        [["q_shaped", "500", "0", "0", "1", "0.02", "0.1", "0.5", "0.6"]],
    )
    _write_csv(summary / "aulc_summary.csv", ["config_id", "aulc_std_across_seeds"], [["q_shaped", "0.01"]])
    for name in ("periodic_config_checkpoint_summary.csv", "periodic_seed_checkpoint_summary.csv", "blind_seed_summary.csv", "training_time_summary.csv"):
        _write_csv(summary / name, ["field"], [["value"]])
    _write_json(media / "representative_media_manifest.json", {"subjects": []})
    _write_csv(evaluations / "representative_trajectories.csv", ["field"], [["value"]])


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
