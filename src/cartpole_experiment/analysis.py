"""审计、统计汇总和图表生成接口。"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .contracts import EXPECTED_CONFIG_IDS, FORMAL_CHECKPOINT_STEPS, load_experiment_configs
from .errors import ContractValidationError
from .runner import atomic_write_csv_records, atomic_write_json, sha256_file


SUMMARY_FILES = {
    "T1": "table_t1_environment_parameters.csv",
    "T2": "table_t2_method_parameters.csv",
    "T3": "table_t3_experiment_matrix.csv",
    "T4": "table_t4_final_blind_metrics.csv",
    "periodic_seed": "periodic_seed_checkpoint_summary.csv",
    "periodic_config": "periodic_config_checkpoint_summary.csv",
    "blind_seed": "blind_seed_summary.csv",
    "aulc": "aulc_summary.csv",
    "training_time": "training_time_summary.csv",
}
FIGURE_IDS = tuple(f"F{index}" for index in range(1, 9))


def audit_results(matrix_path: str | Path, results_root: str | Path) -> Path:
    """检查交互步数、种子、评价覆盖、NaN 和禁止项。"""

    matrix_path = Path(matrix_path)
    root = Path(results_root)
    summary_dir = root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    data = _load_all_records(root)
    configs = load_experiment_configs(matrix_path)
    errors: list[str] = []
    warnings: list[str] = []

    _audit_training(configs, root, data, errors, warnings)
    _audit_evaluations(data, errors)
    _audit_numeric(data, errors, warnings)

    status = "passed" if not errors else "failed"
    audit = {
        "schema_version": "1.0.0",
        "created_at_utc": _utc_now(),
        "status": status,
        "matrix_sha256": sha256_file(matrix_path),
        "source_manifest_sha256": _source_manifest_sha256(root),
        "counts": {
            "training_episode_csv": len(list((root / "raw").glob("*_episodes.csv"))),
            "training_metadata_json": len(list((root / "raw").glob("*_metadata.json"))),
            "checkpoint_files": len(list((root / "checkpoints").glob("*/*"))),
            "periodic_csv": len(list((root / "evaluations").glob("*_periodic.csv"))),
            "blind_csv": len(list((root / "evaluations").glob("*_blind.csv"))),
            "baseline_csv": len(list((root / "evaluations").glob("*_baseline.csv"))),
            "evaluation_metadata_json": len(list((root / "evaluations").glob("*_metadata.json"))),
        },
        "row_counts": {
            "training_episode_rows": len(data["training_rows"]),
            "periodic_rows": len(data["periodic_rows"]),
            "blind_rows": len(data["blind_rows"]),
            "baseline_rows": len(data["baseline_rows"]),
        },
        "warnings": warnings,
        "errors": errors,
    }
    output = summary_dir / "audit_report.json"
    atomic_write_json(output, audit, overwrite=True)
    if errors:
        raise ContractValidationError(f"审计失败，详见 {output}")
    return output


def build_summaries_and_figures(
    matrix_path: str | Path,
    results_root: str | Path,
) -> None:
    """仅从只读原始日志重建汇总表和全部图表。"""

    matrix_path = Path(matrix_path)
    root = Path(results_root)
    audit_results(matrix_path, root)
    root.joinpath("summary").mkdir(parents=True, exist_ok=True)
    root.joinpath("figures").mkdir(parents=True, exist_ok=True)
    root.joinpath("media").mkdir(parents=True, exist_ok=True)

    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    data = _load_all_records(root)
    periodic_seed = _periodic_seed_summary(data["periodic_rows"])
    periodic_config = _periodic_config_summary(periodic_seed)
    blind_seed = _blind_seed_summary(data["blind_rows"], data["baseline_rows"])
    aulc = _aulc_summary(periodic_seed)
    t4 = _final_metrics_table(blind_seed, aulc)
    training_time = _training_time_summary(data["training_metadata"])

    _write_summary_tables(root, matrix, periodic_seed, periodic_config, blind_seed, aulc, t4, training_time)
    build_media_artifacts(matrix_path, root)
    figure_outputs = _make_figures(root, matrix, periodic_config, blind_seed, aulc)
    _write_figure_manifest(root, figure_outputs, matrix_path)


def build_media_artifacts(matrix_path: str | Path, results_root: str | Path) -> None:
    """生成固定代表轨迹、关键帧、GIF 和媒体 manifest。"""

    root = Path(results_root)
    from .evaluation import generate_representative_media

    generate_representative_media(matrix_path, root)
    trajectories = _read_csv(root / "evaluations" / "representative_trajectories.csv")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in trajectories:
        grouped[str(row["config_id"])].append(row)

    media_files: list[dict[str, Any]] = []
    for config_id, rows in sorted(grouped.items()):
        media_files.extend(_write_representative_media_for_subject(root, config_id, rows))
    manifest_path = root / "media" / "representative_media_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["media_files"] = media_files
    manifest["updated_at_utc"] = _utc_now()
    atomic_write_json(manifest_path, manifest, overwrite=True)


def _load_all_records(root: Path) -> dict[str, Any]:
    training_rows = []
    for path in sorted((root / "raw").glob("*_episodes.csv")):
        training_rows.extend(_with_path(_read_csv(path), path))
    training_metadata = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "raw").glob("*_metadata.json"))
    ]
    periodic_rows = []
    for path in sorted((root / "evaluations").glob("*_periodic.csv")):
        periodic_rows.extend(_with_path(_read_csv(path), path))
    blind_rows = []
    for path in sorted((root / "evaluations").glob("*_blind.csv")):
        blind_rows.extend(_with_path(_read_csv(path), path))
    baseline_rows = []
    for path in sorted((root / "evaluations").glob("*_baseline.csv")):
        baseline_rows.extend(_with_path(_read_csv(path), path))
    evaluation_metadata = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "evaluations").glob("*_metadata.json"))
    ]
    return {
        "training_rows": training_rows,
        "training_metadata": training_metadata,
        "periodic_rows": periodic_rows,
        "blind_rows": blind_rows,
        "baseline_rows": baseline_rows,
        "evaluation_metadata": evaluation_metadata,
    }


def _audit_training(configs: Sequence[Any], root: Path, data: Mapping[str, Any], errors: list[str], warnings: list[str]) -> None:
    metadata = data["training_metadata"]
    if len(metadata) != 40:
        errors.append(f"训练元数据期望 40 个，实际 {len(metadata)} 个")
    combo = Counter((item["config_id"], item["train_seed"]) for item in metadata)
    for config in configs:
        for seed in config.train_seeds:
            if combo[(config.config_id, seed)] != 1:
                errors.append(f"训练配置/种子缺失或重复: {config.config_id}/{seed}")
    run_ids = [item["run_id"] for item in metadata]
    if len(run_ids) != len(set(run_ids)):
        errors.append("训练 run_id 重复")
    meta_by_run = {item["run_id"]: item for item in metadata}
    rows_by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data["training_rows"]:
        rows_by_run[row["run_id"]].append(row)
    unknown_rows = []
    for run_id, rows in rows_by_run.items():
        if run_id not in meta_by_run:
            errors.append(f"训练记录缺少元数据: {run_id}")
            continue
        if not rows:
            errors.append(f"训练记录为空: {run_id}")
            continue
        if _int(rows[0]["global_step_start"]) != 0 or _int(rows[-1]["global_step_end"]) != 100000:
            errors.append(f"训练步数边界错误: {run_id}")
        for left, right in zip(rows[:-1], rows[1:]):
            if _int(left["global_step_end"]) != _int(right["global_step_start"]):
                errors.append(f"训练步数有缺口或重叠: {run_id}")
                break
        if sum(1 for row in rows if row["termination_reason"] == "budget_cutoff") != 1:
            errors.append(f"训练 run 必须且只能有一个 budget_cutoff 末回合: {run_id}")
        unknown_rows.extend(row for row in rows if row["termination_reason"] == "unknown")
        ext = ".npz" if meta_by_run[run_id]["algorithm"] == "q_learning" else ".pt"
        expected = [f"checkpoint_{step:06d}{ext}" for step in FORMAL_CHECKPOINT_STEPS]
        actual = sorted(path.name for path in (root / "checkpoints" / run_id).glob("*"))
        if actual != expected:
            errors.append(f"checkpoint 集合错误: {run_id}")
    if unknown_rows:
        warnings.append(
            f"训练记录包含 {len(unknown_rows)} 条 unknown termination_reason；原始记录保留，报告中需说明。"
        )


def _audit_evaluations(data: Mapping[str, Any], errors: list[str]) -> None:
    if len(data["periodic_rows"]) != 8800:
        errors.append(f"周期评价行数期望 8800，实际 {len(data['periodic_rows'])}")
    if len(data["blind_rows"]) != 4000:
        errors.append(f"RL 盲测行数期望 4000，实际 {len(data['blind_rows'])}")
    if len(data["baseline_rows"]) != 600:
        errors.append(f"基线行数期望 600，实际 {len(data['baseline_rows'])}")
    periodic_groups = _group_rows(data["periodic_rows"], ("run_id", "checkpoint_step"))
    for key, rows in periodic_groups.items():
        seeds = sorted(_int(row["eval_seed"]) for row in rows)
        if seeds != list(range(10000, 10020)):
            errors.append(f"周期评价种子覆盖错误: {key}")
    blind_groups = _group_rows(data["blind_rows"], ("run_id",))
    for key, rows in blind_groups.items():
        seeds = sorted(_int(row["eval_seed"]) for row in rows)
        if seeds != list(range(20000, 20100)):
            errors.append(f"盲测种子覆盖错误: {key}")
    baseline_combo = Counter((row["config_id"], row["train_seed"] or "null", row["eval_seed"]) for row in data["baseline_rows"])
    for seed in range(5):
        for eval_seed in range(20000, 20100):
            if baseline_combo[("random_baseline", str(seed), str(eval_seed))] != 1:
                errors.append(f"随机基线覆盖错误: action_seed={seed}, eval_seed={eval_seed}")
                return
    for eval_seed in range(20000, 20100):
        if baseline_combo[("quantized_lqr", "null", str(eval_seed))] != 1:
            errors.append(f"LQR 覆盖错误: eval_seed={eval_seed}")
            return
    meta_by_run = {item["run_id"]: item for item in data["training_metadata"]}
    for item in data["evaluation_metadata"]:
        if item["run_kind"] in {"periodic_evaluation", "blind_evaluation"}:
            source = item.get("source_run_id")
            if source not in meta_by_run:
                errors.append(f"RL 评价缺少有效 source_run_id: {item['run_id']}")


def _audit_numeric(data: Mapping[str, Any], errors: list[str], warnings: list[str]) -> None:
    training_numeric = (
        "raw_return", "train_return", "epsilon", "wall_time_seconds", "x_rms",
        "theta_rms", "max_abs_x", "max_abs_theta", "action_switch_rate",
    )
    for row in data["training_rows"]:
        _check_finite(row, training_numeric, errors)
        if not math.isclose(_float(row["raw_return"]), _float(row["episode_length"]), abs_tol=1e-9):
            errors.append(f"训练 raw_return != episode_length: {row['_source_path']}")
        if row["reward_mode"] == "native" and not math.isclose(_float(row["train_return"]), _float(row["raw_return"]), abs_tol=1e-9):
            errors.append(f"native train_return != raw_return: {row['_source_path']}")
        if row["termination_reason"] == "time_limit" and not (
            row["episode_length"] == "500" and row["terminated"] == "false" and row["truncated"] == "true"
        ):
            errors.append(f"time_limit 语义错误: {row['_source_path']}")
    eval_numeric = (
        "episode_length", "raw_return", "x_rms", "theta_rms", "max_abs_x",
        "max_abs_theta", "action_switch_rate", "wall_time_seconds",
    )
    for row in [*data["periodic_rows"], *data["blind_rows"], *data["baseline_rows"]]:
        _check_finite(row, eval_numeric, errors)
        if not math.isclose(_float(row["raw_return"]), _float(row["episode_length"]), abs_tol=1e-9):
            errors.append(f"评价 raw_return != episode_length: {row['_source_path']}")
        expected_success = row["episode_length"] == "500" and row["terminated"] == "false" and row["truncated"] == "true"
        if (row["success"] == "true") != expected_success:
            errors.append(f"success 定义错误: {row['_source_path']}")
    if warnings:
        return


def _periodic_seed_summary(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    grouped = _group_rows(rows, ("config_id", "algorithm", "reward_mode", "train_seed", "checkpoint_step"))
    summary = []
    for key, items in grouped.items():
        config_id, algorithm, reward_mode, train_seed, checkpoint_step = key
        lengths = [_float(row["episode_length"]) for row in items]
        success = [1.0 if row["success"] == "true" else 0.0 for row in items]
        summary.append(
            {
                "config_id": config_id,
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "train_seed": _int(train_seed),
                "checkpoint_step": _int(checkpoint_step),
                "source_rows": len(items),
                "episode_length_mean": _mean(lengths),
                "episode_length_std": _sample_std(lengths),
                "success_rate": _mean(success),
            }
        )
    return sorted(summary, key=lambda row: (row["config_id"], row["train_seed"], row["checkpoint_step"]))


def _periodic_config_summary(seed_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in seed_rows:
        grouped[(row["config_id"], row["algorithm"], row["reward_mode"], row["checkpoint_step"])].append(row)
    result = []
    for key, rows in grouped.items():
        config_id, algorithm, reward_mode, checkpoint_step = key
        means = [float(row["episode_length_mean"]) for row in rows]
        successes = [float(row["success_rate"]) for row in rows]
        result.append(
            {
                "config_id": config_id,
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "checkpoint_step": checkpoint_step,
                "train_seed_count": len(rows),
                "episode_length_mean_across_seeds": _mean(means),
                "episode_length_std_across_seeds": _sample_std(means),
                "success_rate_mean_across_seeds": _mean(successes),
                "success_rate_std_across_seeds": _sample_std(successes),
            }
        )
    return sorted(result, key=lambda row: (row["config_id"], row["checkpoint_step"]))


def _blind_seed_summary(blind_rows: Sequence[Mapping[str, str]], baseline_rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    rows = [*blind_rows, *baseline_rows]
    grouped = _group_rows(rows, ("config_id", "algorithm", "reward_mode", "train_seed"))
    result = []
    for key, items in grouped.items():
        config_id, algorithm, reward_mode, train_seed = key
        lengths = [_float(row["episode_length"]) for row in items]
        raw_returns = [_float(row["raw_return"]) for row in items]
        success = [1.0 if row["success"] == "true" else 0.0 for row in items]
        result.append(
            {
                "config_id": config_id,
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "statistical_unit": _statistical_unit(algorithm),
                "train_seed_or_action_seed": "" if train_seed == "" else _int(train_seed),
                "source_rows": len(items),
                "episode_length_mean": _mean(lengths),
                "episode_length_std": _sample_std(lengths),
                "episode_length_median": _median(lengths),
                "raw_return_mean": _mean(raw_returns),
                "raw_return_std": _sample_std(raw_returns),
                "raw_return_median": _median(raw_returns),
                "success_rate": _mean(success),
                "x_rms_mean": _mean([_float(row["x_rms"]) for row in items]),
                "theta_rms_mean": _mean([_float(row["theta_rms"]) for row in items]),
                "max_abs_x_mean": _mean([_float(row["max_abs_x"]) for row in items]),
                "max_abs_theta_mean": _mean([_float(row["max_abs_theta"]) for row in items]),
                "action_switch_rate_mean": _mean([_float(row["action_switch_rate"]) for row in items]),
            }
        )
    return sorted(result, key=lambda row: (row["config_id"], str(row["train_seed_or_action_seed"])))


def _aulc_summary(seed_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in seed_rows:
        grouped[(row["config_id"], row["algorithm"], row["reward_mode"], row["train_seed"])].append(row)
    per_seed = []
    for key, rows in grouped.items():
        config_id, algorithm, reward_mode, train_seed = key
        ordered = sorted(rows, key=lambda row: int(row["checkpoint_step"]))
        x = np.asarray([float(row["checkpoint_step"]) for row in ordered], dtype=np.float64)
        y = np.asarray([float(row["episode_length_mean"]) / 500.0 for row in ordered], dtype=np.float64)
        aulc = float(np.trapezoid(y, x) / 100000.0)
        per_seed.append(
            {
                "config_id": config_id,
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "train_seed": int(train_seed),
                "source_checkpoints": len(ordered),
                "aulc": aulc,
            }
        )
    by_config = defaultdict(list)
    for row in per_seed:
        by_config[(row["config_id"], row["algorithm"], row["reward_mode"])].append(row)
    result = []
    for key, rows in by_config.items():
        config_id, algorithm, reward_mode = key
        values = [float(row["aulc"]) for row in rows]
        result.append(
            {
                "config_id": config_id,
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "train_seed_count": len(rows),
                "aulc_mean": _mean(values),
                "aulc_std_across_seeds": _sample_std(values),
                "seed_0": _seed_value(rows, 0, "aulc"),
                "seed_1": _seed_value(rows, 1, "aulc"),
                "seed_2": _seed_value(rows, 2, "aulc"),
                "seed_3": _seed_value(rows, 3, "aulc"),
                "seed_4": _seed_value(rows, 4, "aulc"),
            }
        )
    return sorted(result, key=lambda row: row["config_id"])


def _final_metrics_table(seed_rows: Sequence[Mapping[str, Any]], aulc_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    aulc_by_config = {row["config_id"]: row for row in aulc_rows}
    grouped = defaultdict(list)
    for row in seed_rows:
        grouped[(row["config_id"], row["algorithm"], row["reward_mode"], row["statistical_unit"])].append(row)
    table = []
    for key, rows in grouped.items():
        config_id, algorithm, reward_mode, unit = key
        length_means = [float(row["episode_length_mean"]) for row in rows]
        length_within_unit_std = [float(row["episode_length_std"]) for row in rows]
        length_medians = [float(row["episode_length_median"]) for row in rows]
        raw_return_means = [float(row["raw_return_mean"]) for row in rows]
        raw_return_within_unit_std = [float(row["raw_return_std"]) for row in rows]
        raw_return_medians = [float(row["raw_return_median"]) for row in rows]
        success_rates = [float(row["success_rate"]) for row in rows]
        x_rms = [float(row["x_rms_mean"]) for row in rows]
        theta = [float(row["theta_rms_mean"]) for row in rows]
        max_abs_x = [float(row["max_abs_x_mean"]) for row in rows]
        max_abs_theta = [float(row["max_abs_theta_mean"]) for row in rows]
        action_switch = [float(row["action_switch_rate_mean"]) for row in rows]
        table.append(
            {
                "config_id": config_id,
                "algorithm": algorithm,
                "reward_mode": reward_mode,
                "statistical_unit": unit,
                "unit_count": len(rows),
                "source_rows": sum(int(row["source_rows"]) for row in rows),
                "episode_length_mean": _mean(length_means),
                "episode_length_std_across_units": _sample_std(length_means),
                "episode_length_within_unit_std_mean": _mean(length_within_unit_std),
                "episode_length_median_mean": _mean(length_medians),
                "raw_return_mean": _mean(raw_return_means),
                "raw_return_std_across_units": _sample_std(raw_return_means),
                "raw_return_within_unit_std_mean": _mean(raw_return_within_unit_std),
                "raw_return_median_mean": _mean(raw_return_medians),
                "success_rate_mean": _mean(success_rates),
                "success_rate_std_across_units": _sample_std(success_rates),
                "x_rms_mean": _mean(x_rms),
                "theta_rms_mean": _mean(theta),
                "max_abs_x_mean": _mean(max_abs_x),
                "max_abs_theta_mean": _mean(max_abs_theta),
                "action_switch_rate_mean": _mean(action_switch),
                "aulc_mean": aulc_by_config.get(config_id, {}).get("aulc_mean", ""),
                "aulc_std_across_seeds": aulc_by_config.get(config_id, {}).get("aulc_std_across_seeds", ""),
                "table_note": _table_note(algorithm),
            }
        )
    return sorted(table, key=lambda row: _config_sort_key(row["config_id"]))


def _training_time_summary(metadata: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in metadata:
        start = _parse_time(item["started_at_utc"])
        end = _parse_time(item["ended_at_utc"])
        rows.append(
            {
                "config_id": item["config_id"],
                "algorithm": item["algorithm"],
                "train_seed": item["train_seed"],
                "wall_time_seconds": (end - start).total_seconds(),
                "train_steps": item["train_steps"],
                "run_id": item["run_id"],
            }
        )
    return sorted(rows, key=lambda row: (row["config_id"], row["train_seed"]))


def _write_summary_tables(
    root: Path,
    matrix: Mapping[str, Any],
    periodic_seed: Sequence[Mapping[str, Any]],
    periodic_config: Sequence[Mapping[str, Any]],
    blind_seed: Sequence[Mapping[str, Any]],
    aulc: Sequence[Mapping[str, Any]],
    t4: Sequence[Mapping[str, Any]],
    training_time: Sequence[Mapping[str, Any]],
) -> None:
    summary = root / "summary"
    atomic_write_csv_records(summary / SUMMARY_FILES["T1"], _table_t1(matrix), overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["T2"], _table_t2(matrix), overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["T3"], _table_t3(matrix), overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["T4"], t4, overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["periodic_seed"], periodic_seed, overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["periodic_config"], periodic_config, overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["blind_seed"], blind_seed, overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["aulc"], aulc, overwrite=True)
    atomic_write_csv_records(summary / SUMMARY_FILES["training_time"], training_time, overwrite=True)


def _table_t1(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    env = matrix["environment"]
    physics = env["physics"]
    return [
        {"parameter": "environment_id", "value": env["id"], "unit": "", "source": "experiment_matrix"},
        {"parameter": "max_episode_steps", "value": env["max_episode_steps"], "unit": "steps", "source": "CartPole-v1 TimeLimit"},
        {"parameter": "x_termination_abs", "value": env["x_termination_abs"], "unit": "m", "source": "CartPole-v1"},
        {"parameter": "theta_termination_abs", "value": env["theta_termination_abs_radians"], "unit": "rad", "source": "CartPole-v1"},
        {"parameter": "action_0_force", "value": env["action_force"]["0"], "unit": "N", "source": "CartPole-v1"},
        {"parameter": "action_1_force", "value": env["action_force"]["1"], "unit": "N", "source": "CartPole-v1"},
        {"parameter": "time_step", "value": physics["time_step"], "unit": "s", "source": "CartPole-v1"},
        {"parameter": "gravity", "value": physics["gravity"], "unit": "m/s^2", "source": "CartPole-v1"},
    ]


def _table_t2(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    q = next(item for item in matrix["configs"] if item["config_id"] == "q_shaped")
    dqn = next(item for item in matrix["configs"] if item["config_id"] == "dqn_shaped")
    lqr = next(item for item in matrix["baselines"] if item["config_id"] == "quantized_lqr")
    return [
        {"method": "Q-learning", "key_parameter": "bins", "value": str(q["algorithm_params"]["bins"]), "note": "tabular discretization"},
        {"method": "Q-learning", "key_parameter": "alpha/gamma", "value": f"{q['algorithm_params']['alpha']}/{q['algorithm_params']['gamma']}", "note": "q_shaped reference"},
        {"method": "DQN", "key_parameter": "network", "value": "4-128-128-2", "note": "ReLU hidden layers"},
        {"method": "DQN", "key_parameter": "optimizer/loss", "value": "AdamW/SmoothL1", "note": "pre-registered parameters"},
        {"method": "Quantized LQR", "key_parameter": "K", "value": str(lqr["algorithm_params"]["reference_gain"]), "note": "u=-Kx, then binary action"},
        {"method": "Random baseline", "key_parameter": "action_rng_seeds", "value": str(matrix["baselines"][0]["action_rng_seeds"]), "note": "independent action RNG"},
    ]


def _table_t3(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in matrix["configs"]:
        params = item["algorithm_params"]
        rows.append(
            {
                "config_id": item["config_id"],
                "algorithm": item["algorithm"],
                "reward_mode": item["reward_mode"],
                "alpha": params.get("alpha", ""),
                "epsilon_decay": params.get("epsilon_decay_steps", params.get("epsilon_decay_constant", "")),
                "learning_rate": params.get("learning_rate", ""),
                "train_steps": matrix["execution"]["train_steps"],
                "train_seeds": str(matrix["execution"]["train_seeds"]),
            }
        )
    return rows


def _make_figures(root: Path, matrix: Mapping[str, Any], periodic_config: Sequence[Mapping[str, Any]], blind_seed: Sequence[Mapping[str, Any]], aulc: Sequence[Mapping[str, Any]]) -> dict[str, list[Path]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    outputs: dict[str, list[Path]] = {}
    outputs["F1"] = _save_figure(root, "F1_cartpole_schematic", _figure_f1)
    outputs["F2"] = _save_figure(root, "F2_learning_curve_shaped", lambda: _figure_f2(periodic_config))
    outputs["F3"] = _save_figure(root, "F3_reward_ablation", lambda: _figure_f3(blind_seed))
    outputs["F4"] = _save_figure(root, "F4_q_alpha_sensitivity", lambda: _figure_sensitivity(blind_seed, aulc, ["q_alpha_low", "q_shaped", "q_alpha_high"], "alpha"))
    outputs["F5"] = _save_figure(root, "F5_q_epsilon_sensitivity", lambda: _figure_sensitivity(blind_seed, aulc, ["q_epsilon_fast", "q_shaped", "q_epsilon_slow"], "epsilon decay"))
    outputs["F6"] = _save_figure(root, "F6_final_performance", lambda: _figure_f6(blind_seed))
    outputs["F7"] = _save_figure(root, "F7_representative_keyframes", lambda: _figure_f7(root))
    outputs["F8"] = _save_figure(root, "F8_representative_trajectories", lambda: _figure_f8(root))
    return outputs


def _save_figure(root: Path, stem: str, factory: Any) -> list[Path]:
    import matplotlib.pyplot as plt

    fig = factory()
    paths = [root / "figures" / f"{stem}.png", root / "figures" / f"{stem}.svg"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _figure_f1():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.6, 2.7)
    ax.axis("off")
    ax.plot([-2.6, 2.6], [0, 0], color="black", lw=1.2)
    cart = Rectangle((-0.45, 0.05), 0.9, 0.35, facecolor="#d9e8f5", edgecolor="#243b53", lw=1.5)
    ax.add_patch(cart)
    ax.plot([0, 0.8], [0.4, 2.1], color="#9b2226", lw=4)
    ax.scatter([0], [0.4], s=45, color="#243b53")
    ax.annotate("action 0: -10 N", xy=(-0.45, 0.22), xytext=(-2.4, 0.75), arrowprops={"arrowstyle": "->"}, ha="left")
    ax.annotate("action 1: +10 N", xy=(0.45, 0.22), xytext=(1.05, 0.75), arrowprops={"arrowstyle": "->"}, ha="left")
    ax.text(-2.6, 2.35, "state = [x, x_dot, theta, theta_dot]", fontsize=10)
    ax.text(-2.6, 2.05, "Agent observes state -> selects binary force -> environment returns next state and reward", fontsize=9)
    ax.text(-0.18, -0.28, "x", fontsize=10)
    ax.text(0.92, 1.75, "theta", fontsize=10)
    return fig


def _figure_f2(periodic: Sequence[Mapping[str, Any]]):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for config_id, color, marker in (("q_shaped", "#1f77b4", "o"), ("dqn_shaped", "#d62728", "s")):
        rows = sorted([row for row in periodic if row["config_id"] == config_id], key=lambda row: int(row["checkpoint_step"]))
        x = np.asarray([row["checkpoint_step"] for row in rows], dtype=np.float64)
        mean = np.asarray([row["episode_length_mean_across_seeds"] for row in rows], dtype=np.float64)
        std = np.asarray([row["episode_length_std_across_seeds"] for row in rows], dtype=np.float64)
        ax.plot(x, mean, label=config_id, color=color, marker=marker)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel("Periodic evaluation episode length (steps)")
    ax.set_title("F2 Shaped Q-learning and DQN learning curves")
    ax.set_ylim(0, 520)
    ax.legend()
    return fig


def _figure_f3(seed_rows: Sequence[Mapping[str, Any]]):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True)
    pairs = [("Q-learning", ["q_native", "q_shaped"]), ("DQN", ["dqn_native", "dqn_shaped"])]
    for ax, (title, ids) in zip(axes, pairs):
        means = [_metric_for_config(seed_rows, config_id, "episode_length_mean") for config_id in ids]
        success = [_metric_for_config(seed_rows, config_id, "success_rate") * 500 for config_id in ids]
        x = np.arange(len(ids))
        ax.bar(x - 0.18, means, width=0.36, label="length mean")
        ax.bar(x + 0.18, success, width=0.36, label="success rate x500")
        ax.set_xticks(x, ids, rotation=20)
        ax.set_title(title)
        ax.set_ylim(0, 520)
    axes[0].set_ylabel("Blind evaluation scale (steps)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("F3 Native vs shaped reward ablation")
    return fig


def _figure_sensitivity(seed_rows: Sequence[Mapping[str, Any]], aulc: Sequence[Mapping[str, Any]], config_ids: Sequence[str], label: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8))
    x = np.arange(len(config_ids))
    for index, config_id in enumerate(config_ids):
        unit_rows = [row for row in seed_rows if row["config_id"] == config_id]
        values = [float(row["episode_length_mean"]) for row in unit_rows]
        axes[0].scatter([index] * len(values), values, color="#1f77b4", alpha=0.75)
        axes[0].errorbar(index, _mean(values), yerr=_sample_std(values), color="black", capsize=4, fmt="o")
        aulc_row = next(row for row in aulc if row["config_id"] == config_id)
        seed_values = [float(aulc_row[f"seed_{seed}"]) for seed in range(5)]
        axes[1].scatter([index] * len(seed_values), seed_values, color="#2a9d8f", alpha=0.75)
        axes[1].errorbar(index, _mean(seed_values), yerr=_sample_std(seed_values), color="black", capsize=4, fmt="o")
    for ax in axes:
        ax.set_xticks(x, config_ids, rotation=20)
    axes[0].set_ylabel("Blind episode length mean (steps)")
    axes[1].set_ylabel("AULC")
    axes[0].set_title("Final blind performance")
    axes[1].set_title("Periodic learning speed")
    fig.suptitle(f"{'F4' if label == 'alpha' else 'F5'} Q-learning {label} sensitivity")
    return fig


def _figure_f6(seed_rows: Sequence[Mapping[str, Any]]):
    import matplotlib.pyplot as plt

    ids = ["random_baseline", "q_shaped", "dqn_shaped", "quantized_lqr"]
    length = [_metric_for_config(seed_rows, config_id, "episode_length_mean") for config_id in ids]
    success = [_metric_for_config(seed_rows, config_id, "success_rate") for config_id in ids]
    x = np.arange(len(ids))
    fig, ax1 = plt.subplots(figsize=(7.2, 4.0))
    ax2 = ax1.twinx()
    ax1.bar(x - 0.18, length, width=0.36, color="#4c78a8", label="episode length")
    ax2.bar(x + 0.18, success, width=0.36, color="#f58518", label="success rate")
    ax1.set_xticks(x, ids, rotation=20)
    ax1.set_ylabel("Episode length mean (steps)")
    ax2.set_ylabel("Success rate")
    ax1.set_ylim(0, 520)
    ax2.set_ylim(0, 1.05)
    ax1.set_title("F6 Final performance on fixed blind seeds")
    return fig


def _figure_f7(root: Path):
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    files = sorted((root / "media").glob("*_keyframes.png"))
    if not files:
        raise ContractValidationError("缺少代表 keyframe 媒体")
    fig, axes = plt.subplots(len(files), 1, figsize=(7.2, 2.2 * len(files)))
    axes = np.atleast_1d(axes)
    for ax, path in zip(axes, files):
        ax.imshow(mpimg.imread(path))
        ax.set_title(path.name.replace("_keyframes.png", ""))
        ax.axis("off")
    fig.suptitle("F7 Representative keyframes at eval_seed=20000")
    return fig


def _figure_f8(root: Path):
    import matplotlib.pyplot as plt

    rows = _read_csv(root / "evaluations" / "representative_trajectories.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["config_id"]].append(row)
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.0), sharex=True)
    for config_id, items in sorted(grouped.items()):
        items = sorted(items, key=lambda row: _int(row["step_index"]))
        steps = [_int(row["step_index"]) for row in items]
        axes[0].plot(steps, [_float(row["x"]) for row in items], label=config_id)
        axes[1].plot(steps, [_float(row["theta"]) for row in items], label=config_id)
        axes[2].step(steps, [_int(row["action"]) for row in items], where="post", label=config_id)
    axes[0].set_ylabel("x (m)")
    axes[1].set_ylabel("theta (rad)")
    axes[2].set_ylabel("action")
    axes[2].set_xlabel("Step index")
    axes[0].set_title("F8 Representative state/action trajectories, eval_seed=20000")
    axes[0].legend(fontsize=7, ncol=2)
    return fig


def _write_representative_media_for_subject(root: Path, config_id: str, rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    import imageio.v2 as imageio

    from .environment import make_environment

    rows = sorted(rows, key=lambda row: _int(row["step_index"]))
    env = make_environment(seed=20000, render_mode="rgb_array")
    frames = []
    try:
        env.reset()
        frames.append(env.render())
        for row in rows:
            _ = env.step(_int(row["action"]))
            frames.append(env.render())
            if row["terminated"] == "true" or row["truncated"] == "true":
                break
    finally:
        env.close()
    if not frames:
        raise ContractValidationError(f"无法生成代表媒体: {config_id}")
    indices = sorted(set([0, len(frames) // 2, len(frames) - 1]))
    keyframes = [frames[index] for index in indices]
    gif_path = root / "media" / f"{config_id}_representative.gif"
    keyframe_path = root / "media" / f"{config_id}_keyframes.png"
    imageio.mimsave(gif_path, frames, fps=30)
    _save_keyframe_strip(keyframe_path, keyframes, indices, config_id)
    return [
        {"config_id": config_id, "kind": "gif", "path": str(gif_path.relative_to(root)), "sha256": sha256_file(gif_path), "frame_count": len(frames)},
        {"config_id": config_id, "kind": "keyframes", "path": str(keyframe_path.relative_to(root)), "sha256": sha256_file(keyframe_path), "frame_indices": indices},
    ]


def _save_keyframe_strip(path: Path, frames: Sequence[Any], indices: Sequence[int], title: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(frames), figsize=(2.5 * len(frames), 2.2))
    axes = np.atleast_1d(axes)
    for ax, frame, index in zip(axes, frames, indices):
        ax.imshow(frame)
        ax.set_title(f"step {index}")
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_figure_manifest(root: Path, outputs: Mapping[str, Sequence[Path]], matrix_path: Path) -> None:
    summary_inputs = [root / "summary" / name for name in SUMMARY_FILES.values()]
    raw_inputs = sorted((root / "raw").glob("*")) + sorted((root / "evaluations").glob("*"))
    entries = []
    for figure_id, paths in outputs.items():
        entries.append(
            {
                "figure_id": figure_id,
                "outputs": [
                    {"path": str(path.relative_to(root)), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
                    for path in paths
                ],
                "command": "python -m cartpole_experiment summarize --matrix configs/experiment_matrix.json --state state/project_state.json --results-root results",
                "source_manifest_sha256": _source_manifest_sha256(root),
                "matrix_sha256": sha256_file(matrix_path),
                "input_files": [
                    {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
                    for path in summary_inputs
                    if path.exists()
                ],
            }
        )
    manifest = {
        "schema_version": "1.0.0",
        "created_at_utc": _utc_now(),
        "figure_count": len(entries),
        "figures": entries,
        "raw_input_file_count": len(raw_inputs),
        "raw_input_manifest_sha256": _sha256_records(raw_inputs, root),
    }
    atomic_write_json(root / "summary" / "figure_manifest.json", manifest, overwrite=True)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _with_path(rows: Sequence[dict[str, str]], path: Path) -> list[dict[str, str]]:
    return [{**row, "_source_path": str(path)} for row in rows]


def _group_rows(rows: Sequence[Mapping[str, str]], keys: Sequence[str]) -> dict[tuple[str, ...], list[Mapping[str, str]]]:
    grouped: dict[tuple[str, ...], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row[key]) for key in keys)].append(row)
    return grouped


def _check_finite(row: Mapping[str, str], fields: Iterable[str], errors: list[str]) -> None:
    for field in fields:
        try:
            value = float(row[field])
        except (TypeError, ValueError):
            errors.append(f"非数值字段: {row.get('_source_path')}::{field}")
            continue
        if not math.isfinite(value):
            errors.append(f"非有限字段: {row.get('_source_path')}::{field}")


def _float(value: Any) -> float:
    return float(value)


def _int(value: Any) -> int:
    return int(value)


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _sample_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _metric_for_config(rows: Sequence[Mapping[str, Any]], config_id: str, field: str) -> float:
    values = [float(row[field]) for row in rows if row["config_id"] == config_id]
    if not values:
        raise ContractValidationError(f"缺少 {config_id} 的 {field}")
    return _mean(values)


def _seed_value(rows: Sequence[Mapping[str, Any]], seed: int, field: str) -> float:
    for row in rows:
        if int(row["train_seed"]) == seed:
            return float(row[field])
    raise ContractValidationError(f"缺少 seed={seed} 的 {field}")


def _statistical_unit(algorithm: str) -> str:
    if algorithm in {"q_learning", "dqn"}:
        return "training_seed"
    if algorithm == "random":
        return "action_rng_seed"
    return "fixed_controller"


def _table_note(algorithm: str) -> str:
    if algorithm in {"q_learning", "dqn"}:
        return "RL: 先按每个训练 seed 的 100 个盲测回合汇总，再跨 5 个训练 seed 汇总"
    if algorithm == "random":
        return "Random: 先按每个动作 RNG seed 的 100 个盲测回合汇总，再跨 5 个动作 seed 汇总"
    return "LQR: 单一确定性控制器在 100 个固定初态上回合级汇总，无训练 seed 方差"


def _config_sort_key(config_id: str) -> tuple[int, str]:
    order = {config: index for index, config in enumerate((*EXPECTED_CONFIG_IDS, "random_baseline", "quantized_lqr"))}
    return (order.get(config_id, 999), config_id)


def _source_manifest_sha256(root: Path) -> str:
    manifest = root / "summary" / "source_manifest_current.json"
    if manifest.exists():
        return sha256_file(manifest)
    return "0" * 64


def _sha256_records(paths: Sequence[Path], root: Path) -> str:
    payload = [
        {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
        for path in paths
        if path.is_file()
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
