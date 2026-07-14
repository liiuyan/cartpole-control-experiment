"""已审计报告输入包与外部 Documents 工作流的边界接口。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urlparse
from typing import Any, Mapping, Sequence

from .errors import ContractValidationError, FrameworkOnlyError
from .runner import atomic_write_csv_records, atomic_write_json, sha256_file


REQUIRED_SUMMARY_FILES = (
    "audit_report.json",
    "benchmark_local.json",
    "figure_manifest.json",
    "source_manifest_current.json",
    "table_t1_environment_parameters.csv",
    "table_t2_method_parameters.csv",
    "table_t3_experiment_matrix.csv",
    "table_t4_final_blind_metrics.csv",
    "periodic_config_checkpoint_summary.csv",
    "periodic_seed_checkpoint_summary.csv",
    "blind_seed_summary.csv",
    "aulc_summary.csv",
    "training_time_summary.csv",
)
REQUIRED_FIGURE_IDS = tuple(f"F{index}" for index in range(1, 9))


def prepare_report_inputs(
    metadata_path: str | Path,
    results_root: str | Path,
    *,
    repository_url: str | None = None,
    without_b3: bool = False,
) -> Path:
    """生成可追溯的报告输入 manifest；不负责训练或凭空编写结论。"""

    if repository_url and without_b3:
        raise ContractValidationError("repository_url 与 without_b3 不能同时使用")
    if repository_url is not None:
        _validate_repository_url(repository_url)

    metadata_path = Path(metadata_path)
    root = Path(results_root)
    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    metadata = _load_json(metadata_path)
    _validate_report_metadata(metadata)
    audit = _load_json(root / "summary" / "audit_report.json")
    if audit.get("status") != "passed":
        raise ContractValidationError("报告输入包要求 audit_report.json status=passed")
    figure_manifest = _load_json(root / "summary" / "figure_manifest.json")
    _validate_figure_manifest(root, figure_manifest)
    required_files = _required_input_files(metadata_path, root, metadata, figure_manifest)

    numeric_path = report_dir / "numeric_traceability.csv"
    scoring_path = report_dir / "scoring_coverage.csv"
    atomic_write_csv_records(numeric_path, _numeric_traceability_rows(root), overwrite=True)
    atomic_write_csv_records(
        scoring_path,
        _scoring_coverage_rows(repository_url=repository_url, without_b3=without_b3),
        overwrite=True,
    )
    required_files.extend([numeric_path, scoring_path])

    if repository_url:
        report_status = "final_with_b3_inputs_ready"
        repository_url_status = "verified_provided"
        notes = [
            "本 manifest 准备最终报告输入包；DOCX 生成与逐页渲染由外部 Documents 工作流完成。",
            f"真实代码仓库 URL 已由 T12 验证并写入最终报告附录：{repository_url}",
        ]
    elif without_b3:
        report_status = "final_without_b3_inputs_ready"
        repository_url_status = "waived_by_user"
        notes = [
            "本 manifest 准备用户明确放弃 B3 后的最终报告输入包；DOCX 生成与逐页渲染由外部 Documents 工作流完成。",
            "用户已明确放弃代码开源加分；最终报告不得包含示例链接、占位链接或开源完成声明。",
        ]
    else:
        report_status = "candidate_waiting_p02"
        repository_url_status = "not_provided"
        notes = [
            "本 manifest 只准备候选报告输入包；DOCX 生成与逐页渲染由外部 Documents 工作流完成。",
            "仓库 URL 尚未提供，候选报告不得写示例链接、占位链接或开源完成声明。",
        ]

    manifest = {
        "schema_version": "1.0.0",
        "report_status": report_status,
        "repository_url_status": repository_url_status,
        "repository_url": repository_url,
        "metadata": {
            "title": metadata["title"],
            "student_name": metadata["student_name"],
            "student_id": metadata["student_id"],
            "class_name": metadata["class_name"],
            "template_path": metadata["template_path"],
            "output_path": metadata["output_path"],
            "target_page_min": metadata["target_page_min"],
            "target_page_max": metadata["target_page_max"],
        },
        "audit_status": audit["status"],
        "audit_warnings": audit.get("warnings", []),
        "matrix_sha256": audit["matrix_sha256"],
        "source_manifest_sha256": audit["source_manifest_sha256"],
        "figure_ids": [item["figure_id"] for item in figure_manifest["figures"]],
        "traceability_files": [
            {"kind": "numeric_traceability", "path": str(numeric_path.relative_to(root)), "sha256": sha256_file(numeric_path)},
            {"kind": "scoring_coverage", "path": str(scoring_path.relative_to(root)), "sha256": sha256_file(scoring_path)},
        ],
        "input_files": [
            {"path": _relative_to_results_or_cwd(path, root), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in sorted(set(required_files), key=lambda item: item.as_posix())
        ],
        "notes": notes,
    }
    output = report_dir / "report_input_manifest.json"
    atomic_write_json(output, manifest, overwrite=True)
    return output


def build_report(
    metadata_path: str | Path,
    results_root: str | Path,
    repository_url: str | None,
) -> Path:
    """由具备 Documents 能力的外部工作流生成 DOCX。

    项目精确运行依赖不包含 DOCX/渲染库；普通 Python 环境不得把此槽位
    伪装成已经完成的报告生成器。
    """

    raise FrameworkOnlyError("报告生成尚未实现；不得在无真实结果时生成正文")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ContractValidationError(f"缺少报告输入文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ContractValidationError(f"缺少报告输入文件: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_report_metadata(metadata: Mapping[str, Any]) -> None:
    expected = {
        "schema_version": "1.0.0",
        "title": "任务1实验报告（基于强化学习的倒立摆控制）",
        "student_name": "李厚言",
        "student_id": "24013443",
        "class_name": "智机试验2402",
        "target_page_min": 18,
        "target_page_max": 24,
        "template_path": "../任务1实验报告参考模板.docx",
        "output_filename": "任务1实验报告_基于强化学习的倒立摆控制_李厚言_24013443.docx",
        "output_path": "../任务1实验报告_基于强化学习的倒立摆控制_李厚言_24013443.docx",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ContractValidationError(f"报告元数据字段不符合预注册值: {key}")


def _validate_figure_manifest(root: Path, manifest: Mapping[str, Any]) -> None:
    figures = manifest.get("figures")
    if not isinstance(figures, list):
        raise ContractValidationError("figure_manifest.json 缺少 figures")
    ids = tuple(item.get("figure_id") for item in figures)
    if ids != REQUIRED_FIGURE_IDS:
        raise ContractValidationError(f"图表 ID 不完整或顺序错误: {ids}")
    for item in figures:
        for output in item.get("outputs", []):
            path = root / output["path"]
            if not path.is_file():
                raise ContractValidationError(f"图表输出不存在: {path}")
            if sha256_file(path) != output["sha256"]:
                raise ContractValidationError(f"图表哈希不匹配: {path}")


def _required_input_files(
    metadata_path: Path,
    root: Path,
    metadata: Mapping[str, Any],
    figure_manifest: Mapping[str, Any],
) -> list[Path]:
    files = [metadata_path]
    project_root = metadata_path.parent.parent if metadata_path.parent.name == "configs" else metadata_path.parent
    template = (project_root / metadata["template_path"]).resolve()
    if not template.is_file():
        raise ContractValidationError(f"报告模板不存在: {template}")
    files.append(template)
    for name in REQUIRED_SUMMARY_FILES:
        path = root / "summary" / name
        if not path.is_file():
            raise ContractValidationError(f"缺少 T11 汇总输入: {path}")
        files.append(path)
    media_manifest = root / "media" / "representative_media_manifest.json"
    trajectory = root / "evaluations" / "representative_trajectories.csv"
    for path in (media_manifest, trajectory):
        if not path.is_file():
            raise ContractValidationError(f"缺少 T11 媒体输入: {path}")
        files.append(path)
    for item in figure_manifest["figures"]:
        files.extend(root / output["path"] for output in item["outputs"])
    return files


def _numeric_traceability_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_trace_environment(root))
    rows.extend(_trace_methods_and_matrix(root))
    rows.extend(_trace_final_metrics(root))
    rows.extend(_trace_aulc(root))
    rows.extend(_trace_benchmark(root))
    rows.extend(_trace_audit(root))
    return rows


def _trace_environment(root: Path) -> list[dict[str, Any]]:
    path = root / "summary" / "table_t1_environment_parameters.csv"
    return [
        _trace_row("T1", "environment", row["parameter"], row["value"], row["unit"], path, f"parameter={row['parameter']}")
        for row in _read_csv(path)
    ]


def _trace_methods_and_matrix(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    t2 = root / "summary" / "table_t2_method_parameters.csv"
    for row in _read_csv(t2):
        rows.append(_trace_row("T2", "method", f"{row['method']} {row['key_parameter']}", row["value"], "", t2, f"method={row['method']}; key={row['key_parameter']}"))
    t3 = root / "summary" / "table_t3_experiment_matrix.csv"
    for row in _read_csv(t3):
        rows.append(_trace_row("T3", "matrix", f"{row['config_id']} train_steps", row["train_steps"], "steps", t3, f"config_id={row['config_id']}"))
    return rows


def _trace_final_metrics(root: Path) -> list[dict[str, Any]]:
    path = root / "summary" / "table_t4_final_blind_metrics.csv"
    fields = (
        ("episode_length_mean", "steps"),
        ("episode_length_std_across_units", "steps"),
        ("episode_length_within_unit_std_mean", "steps"),
        ("success_rate_mean", "fraction"),
        ("theta_rms_mean", "rad"),
        ("x_rms_mean", "m"),
        ("action_switch_rate_mean", "fraction"),
        ("aulc_mean", "normalized_auc"),
    )
    rows: list[dict[str, Any]] = []
    for row in _read_csv(path):
        for field, unit in fields:
            if row.get(field, "") != "":
                rows.append(_trace_row("T4", "final_blind_metric", f"{row['config_id']} {field}", row[field], unit, path, f"config_id={row['config_id']}; field={field}"))
    return rows


def _trace_aulc(root: Path) -> list[dict[str, Any]]:
    path = root / "summary" / "aulc_summary.csv"
    rows = []
    for row in _read_csv(path):
        rows.append(_trace_row("AULC", "learning_speed", f"{row['config_id']} aulc_std_across_seeds", row["aulc_std_across_seeds"], "normalized_auc", path, f"config_id={row['config_id']}"))
    return rows


def _trace_benchmark(root: Path) -> list[dict[str, Any]]:
    path = root / "summary" / "benchmark_local.json"
    benchmark = _load_json(path)
    rows = [
        _trace_row("benchmark", "resource", "projected_total_wall_time_seconds", benchmark["projected_total_wall_time_seconds"], "s", path, "projected_total_wall_time_seconds"),
        _trace_row("benchmark", "resource", "projected_storage_bytes", benchmark["projected_storage_bytes"], "bytes", path, "projected_storage_bytes"),
    ]
    for item in benchmark["runs"]:
        prefix = item["config_id"]
        rows.append(_trace_row("benchmark", "resource", f"{prefix} steps_per_second", item["steps_per_second"], "steps/s", path, f"runs.config_id={prefix}"))
        rows.append(_trace_row("benchmark", "resource", f"{prefix} peak_rss_bytes", item["peak_rss_bytes"], "bytes", path, f"runs.config_id={prefix}"))
    return rows


def _trace_audit(root: Path) -> list[dict[str, Any]]:
    path = root / "summary" / "audit_report.json"
    audit = _load_json(path)
    rows = []
    for key, value in audit["counts"].items():
        rows.append(_trace_row("audit", "coverage_count", key, value, "files", path, f"counts.{key}"))
    for key, value in audit["row_counts"].items():
        rows.append(_trace_row("audit", "coverage_count", key, value, "rows", path, f"row_counts.{key}"))
    return rows


def _trace_row(section: str, category: str, claim_key: str, value: Any, unit: str, source_path: Path, locator: str) -> dict[str, Any]:
    return {
        "report_section": section,
        "category": category,
        "claim_key": claim_key,
        "value": value,
        "unit": unit,
        "source_file": source_path.as_posix(),
        "source_sha256": sha256_file(source_path),
        "locator": locator,
    }


def _validate_repository_url(repository_url: str) -> None:
    parsed = urlparse(repository_url)
    if parsed.scheme != "https" or not parsed.netloc or not parsed.path.strip("/"):
        raise ContractValidationError("repository_url 必须是真实 https 仓库 URL")
    lowered = repository_url.lower()
    forbidden = ("example.com", "yourname", "待填写", "real_url")
    if any(token in lowered for token in forbidden):
        raise ContractValidationError("repository_url 不能是示例、占位或规范参数名")


def _scoring_coverage_rows(
    *,
    repository_url: str | None = None,
    without_b3: bool = False,
) -> Sequence[Mapping[str, Any]]:
    if repository_url and without_b3:
        raise ContractValidationError("repository_url 与 without_b3 不能同时使用")
    if repository_url:
        r1_status = "final_evidence_ready"
        b3 = {
            "id": "B3",
            "item": "代码开源",
            "status": "covered",
            "evidence": f"Verified public repository URL: {repository_url}",
        }
    elif without_b3:
        r1_status = "final_evidence_ready_without_b3"
        b3 = {
            "id": "B3",
            "item": "代码开源",
            "status": "waived",
            "evidence": "User explicitly waived B3; final report must not claim code-open-source credit",
        }
    else:
        r1_status = "candidate_evidence_ready"
        b3 = {
            "id": "B3",
            "item": "代码开源",
            "status": "waiting_p02",
            "evidence": "No repository URL provided; candidate report must not claim B3",
        }
    return [
        {"id": "R1", "item": "格式规范", "status": r1_status, "evidence": "report_input_manifest + DOCX full-page render QA"},
        {"id": "R2", "item": "环境与空间", "status": "covered", "evidence": "T1, F1, smoke/unit tests"},
        {"id": "R3", "item": "奖励函数", "status": "covered", "evidence": "reward source, unit tests, F3 native/shaped ablation"},
        {"id": "R4", "item": "训练可视化", "status": "covered", "evidence": "F2, F3, periodic summaries"},
        {"id": "R5", "item": "参数作用", "status": "covered", "evidence": "F4 alpha, F5 epsilon, T3 matrix"},
        {"id": "R6", "item": "训练前后", "status": "covered", "evidence": "F6, F7, F8, blind summaries, media manifest"},
        {"id": "B1", "item": "多 RL 算法", "status": "covered", "evidence": "q_shaped vs dqn_shaped in F2/F6/T4/AULC"},
        {"id": "B2", "item": "传统控制", "status": "covered", "evidence": "LQR diagnostics/tests and T4/F6/F7/F8"},
        b3,
    ]


def _relative_to_results_or_cwd(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        try:
            return path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            return path.as_posix()
