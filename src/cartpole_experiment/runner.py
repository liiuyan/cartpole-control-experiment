"""单次训练与实验矩阵调度接口及基础产物写入工具。"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import Algorithm, EpisodeRecord, ExperimentConfig, Transition
from .environment import (
    MAX_EPISODE_STEPS,
    THETA_TERMINATION_ABS_RADIANS,
    X_TERMINATION_ABS,
    make_environment,
)
from .errors import ContractValidationError, FrameworkOnlyError
from .dqn import DQNController
from .q_learning import QLearningController
from .rewards import compute_train_reward


BENCHMARK_CONFIG_IDS = ("q_shaped", "dqn_shaped")
BENCHMARK_TRAIN_SEED = 0
BENCHMARK_TRAIN_STEPS = 10000
PEAK_RSS_METHOD = "resource.getrusage_ru_maxrss_normalized_to_bytes"


def sha256_file(path: str | Path) -> str:
    """计算文件 SHA-256，用于运行快照、配置和图表 manifest。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_run_id(config_id: str, seed: int | None, *, now: datetime | None = None) -> str:
    """生成可读且足够唯一的 run_id，不把它作为随机源。"""

    if not config_id or "/" in config_id or ".." in config_id:
        raise ContractValidationError("config_id 不适合作为 run_id 片段")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ContractValidationError("seed 必须是非负 Python int 或 null")
    instant = now or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        raise ContractValidationError("run_id 时间必须带时区")
    stamp = instant.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    seed_part = "seed-none" if seed is None else f"seed-{seed}"
    return f"{stamp}_{config_id}_{seed_part}"


def atomic_write_json(path: str | Path, payload: Mapping[str, Any], *, overwrite: bool = False) -> None:
    """同目录临时文件加原子替换写 JSON，默认拒绝覆盖。"""

    destination = _prepare_output_path(path, overwrite=overwrite)
    tmp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_csv_records(
    path: str | Path,
    records: Sequence[Mapping[str, Any] | Any],
    *,
    fieldnames: Sequence[str] | None = None,
    overwrite: bool = False,
) -> None:
    """原子写出已验证记录；``None`` 写为空字段，布尔值写小写文本。"""

    if not records:
        raise ContractValidationError("CSV records 不得为空")
    rows = [_row_from_record(record) for record in records]
    columns = list(fieldnames) if fieldnames is not None else list(rows[0])
    if not columns:
        raise ContractValidationError("CSV fieldnames 不得为空")
    for row in rows:
        missing = [field for field in columns if field not in row]
        if missing:
            raise ContractValidationError(f"CSV 记录缺少字段: {missing}")
        extra = [field for field in row if field not in columns]
        if extra:
            raise ContractValidationError(f"CSV 记录含未知字段: {extra}")

    destination = _prepare_output_path(path, overwrite=overwrite)
    tmp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: _csv_scalar(row[field]) for field in columns})
        tmp.replace(destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def build_run_metadata(
    *,
    run_id: str,
    run_kind: str,
    formal: bool,
    config_id: str,
    algorithm: str,
    reward_mode: str,
    train_seed: int | None,
    train_steps: int | None,
    checkpoint_step: int | None,
    algorithm_params: Mapping[str, Any],
    environment: Mapping[str, Any],
    command: Sequence[str],
    started_at_utc: str,
    ended_at_utc: str | None,
    status: str,
    exit_code: int | None,
    source_run_id: str | None,
    supersedes_run_id: str | None,
    matrix_sha256: str,
    config_sha256: str,
    source_manifest_sha256: str,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """构造符合 ``run_metadata.schema.json`` 的运行快照骨架。"""

    if not command:
        raise ContractValidationError("运行元数据 command 不得为空")
    return {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "run_kind": run_kind,
        "formal": formal,
        "config_id": config_id,
        "algorithm": algorithm,
        "reward_mode": reward_mode,
        "train_seed": train_seed,
        "train_steps": train_steps,
        "checkpoint_step": checkpoint_step,
        "algorithm_params": dict(algorithm_params),
        "environment": dict(environment),
        "software": collect_software_versions(),
        "platform": collect_platform_info(),
        "provenance": {
            "git_commit": git_commit,
            "source_manifest_sha256": source_manifest_sha256,
            "matrix_sha256": matrix_sha256,
            "config_sha256": config_sha256,
        },
        "command": list(command),
        "started_at_utc": started_at_utc,
        "ended_at_utc": ended_at_utc,
        "status": status,
        "exit_code": exit_code,
        "source_run_id": source_run_id,
        "supersedes_run_id": supersedes_run_id,
    }


def collect_software_versions() -> dict[str, str]:
    """采集锁定运行依赖版本；只在创建运行快照时导入重依赖。"""

    import gymnasium
    import imageio
    import matplotlib
    import numpy
    import pygame
    import scipy
    import torch

    return {
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "matplotlib": matplotlib.__version__,
        "scipy": scipy.__version__,
        "pygame": pygame.version.ver,
        "imageio": imageio.__version__,
    }


def collect_platform_info() -> dict[str, object]:
    """采集平台信息；正式训练入口会另外强制 PyTorch 线程数为 1。"""

    import torch

    torch.set_num_threads(1)
    return {
        "os": platform.system(),
        "os_version": platform.release(),
        "architecture": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count() or 1,
        "physical_cores": None,
        "memory_bytes": None,
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
    }


def _prepare_output_path(path: str | Path, *, overwrite: bool) -> Path:
    destination = Path(path)
    if not destination.parent.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise ContractValidationError(f"输出文件已存在，拒绝覆盖: {destination}")
    return destination


def _row_from_record(record: Mapping[str, Any] | Any) -> dict[str, Any]:
    if hasattr(record, "to_dict"):
        row = record.to_dict()
    elif isinstance(record, Mapping):
        row = dict(record)
    else:
        raise ContractValidationError("CSV record 必须是 Mapping 或提供 to_dict()")
    return {str(key): value for key, value in row.items()}


def _csv_scalar(value: Any) -> str | int | float:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return value
    raise ContractValidationError(f"CSV 字段只允许标量，收到 {type(value).__name__}")


def run_training(
    config: ExperimentConfig,
    train_seed: int,
    output_root: str | Path,
    *,
    matrix_path: str | Path | None = None,
) -> None:
    """按单一配置和单一预注册种子运行训练并原子写出产物。"""

    run_training_job(
        config,
        train_seed=train_seed,
        output_root=output_root,
        train_steps=config.train_steps,
        checkpoint_steps=config.checkpoint_steps,
        formal=True,
        run_kind="training",
        matrix_sha256_value=(sha256_file(matrix_path) if matrix_path is not None else "0" * 64),
        source_manifest_sha256_value=source_manifest_sha256(),
    )


def run_matrix(matrix_path: str | Path, output_root: str | Path) -> None:
    """运行完整预注册矩阵；不得早停、跳过失败配置或挑选结果。"""

    from .contracts import load_experiment_configs

    for config in load_experiment_configs(matrix_path):
        for train_seed in config.train_seeds:
            run_training(config, train_seed, output_root, matrix_path=matrix_path)


def run_benchmark(
    matrix_path: str | Path,
    output_root: str | Path,
    *,
    host_kind: str = "local",
) -> Path:
    """运行固定的 q_shaped/dqn_shaped 10000 步资源 benchmark。"""

    if host_kind not in {"local", "server"}:
        raise ContractValidationError("host_kind 必须为 local 或 server")
    root = Path(output_root)
    _ensure_benchmark_output_root(root)
    from .contracts import load_experiment_configs

    configs = {config.config_id: config for config in load_experiment_configs(matrix_path)}
    missing = [config_id for config_id in BENCHMARK_CONFIG_IDS if config_id not in configs]
    if missing:
        raise ContractValidationError(f"benchmark 缺少预注册配置: {missing}")

    hardware = collect_platform_info()
    runs: list[dict[str, Any]] = []
    for config_id in BENCHMARK_CONFIG_IDS:
        config = configs[config_id]
        run_id = make_run_id(f"benchmark_{config.config_id}", BENCHMARK_TRAIN_SEED)
        before = time.monotonic()
        paths = run_training_job(
            config,
            train_seed=BENCHMARK_TRAIN_SEED,
            output_root=root,
            train_steps=BENCHMARK_TRAIN_STEPS,
            checkpoint_steps=(0, BENCHMARK_TRAIN_STEPS),
            formal=False,
            run_kind="benchmark",
            run_id=run_id,
        )
        wall_seconds = time.monotonic() - before
        runs.append(
            {
                "config_id": config.config_id,
                "algorithm": config.algorithm,
                "train_seed": BENCHMARK_TRAIN_SEED,
                "train_steps": BENCHMARK_TRAIN_STEPS,
                "wall_time_seconds": wall_seconds,
                "steps_per_second": BENCHMARK_TRAIN_STEPS / wall_seconds,
                "peak_rss_bytes": normalized_peak_rss_bytes(),
                "checkpoint_bytes": checkpoint_tree_bytes(root / "checkpoints" / run_id),
                "_artifact_bytes": sum(path.stat().st_size for path in paths.values()),
            }
        )

    summary = build_benchmark_summary(
        host_kind=host_kind,
        hardware=hardware,
        matrix_path=matrix_path,
        output_root=root,
        runs=runs,
    )
    summary_path = root / "benchmark_summary.json"
    atomic_write_json(summary_path, summary)
    return summary_path


def build_benchmark_summary(
    *,
    host_kind: str,
    hardware: Mapping[str, Any],
    matrix_path: str | Path,
    output_root: str | Path,
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """构造符合 ``benchmark_summary.schema.json`` 的资源测试摘要。"""

    if tuple(run["config_id"] for run in runs) != BENCHMARK_CONFIG_IDS:
        raise ContractValidationError("benchmark runs 顺序必须为 q_shaped、dqn_shaped")
    public_runs: list[dict[str, Any]] = []
    by_config = {str(run["config_id"]): run for run in runs}
    for config_id in BENCHMARK_CONFIG_IDS:
        run = by_config[config_id]
        public_runs.append(
            {
                "config_id": config_id,
                "algorithm": str(run["algorithm"]),
                "train_seed": int(run["train_seed"]),
                "train_steps": int(run["train_steps"]),
                "wall_time_seconds": float(run["wall_time_seconds"]),
                "steps_per_second": float(run["steps_per_second"]),
                "peak_rss_bytes": int(run["peak_rss_bytes"]),
                "checkpoint_bytes": int(run["checkpoint_bytes"]),
            }
        )
    q = by_config["q_shaped"]
    dqn = by_config["dqn_shaped"]
    q_formal_runs = 6 * 5
    dqn_formal_runs = 2 * 5
    step_scale = 100000 / BENCHMARK_TRAIN_STEPS
    checkpoint_scale = 11 / 2
    projected_wall = (
        float(q["wall_time_seconds"]) * step_scale * q_formal_runs
        + float(dqn["wall_time_seconds"]) * step_scale * dqn_formal_runs
    )
    projected_storage = int(
        math.ceil(
            int(q["checkpoint_bytes"]) * checkpoint_scale * q_formal_runs
            + int(dqn["checkpoint_bytes"]) * checkpoint_scale * dqn_formal_runs
        )
    )
    return {
        "schema_version": "1.0.0",
        "formal": False,
        "host_kind": host_kind,
        "hardware": dict(hardware),
        "hardware_fingerprint_sha256": hardware_fingerprint_sha256(hardware),
        "matrix_sha256": sha256_file(matrix_path),
        "git_commit": current_git_commit(),
        "source_manifest_sha256": source_manifest_sha256(),
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "output_root": str(Path(output_root).resolve()),
        "peak_rss_method": PEAK_RSS_METHOD,
        "runs": public_runs,
        "projected_total_wall_time_seconds": projected_wall,
        "projected_storage_bytes": projected_storage,
    }


def approve_execution_host(
    state_path: str | Path,
    *,
    host: str,
    benchmark_summary_path: str | Path,
    hardware_fingerprint: str,
    approved_by: str,
) -> None:
    """在用户明确确认后，把 P01 执行主机选择写入项目状态。"""

    if host not in {"local", "server"}:
        raise ContractValidationError("P01 host 必须为 local 或 server")
    if not approved_by:
        raise ContractValidationError("approved_by 不得为空")
    summary_path = Path(benchmark_summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("host_kind") != host:
        raise ContractValidationError("benchmark summary 的 host_kind 与批准 host 不一致")
    if summary.get("hardware_fingerprint_sha256") != hardware_fingerprint:
        raise ContractValidationError("hardware fingerprint 与 benchmark summary 不一致")
    if hardware_fingerprint != hardware_fingerprint_sha256(summary["hardware"]):
        raise ContractValidationError("benchmark summary 的硬件指纹无法重算验证")
    project_root = Path.cwd().resolve()
    resolved_summary = summary_path.resolve()
    try:
        relative_summary = resolved_summary.relative_to(project_root)
    except ValueError as exc:
        raise ContractValidationError("批准使用的 benchmark summary 必须位于项目目录内") from exc
    if not str(relative_summary).startswith("results/summary/"):
        raise ContractValidationError("批准使用的 benchmark summary 必须位于 results/summary/")

    path = Path(state_path)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["phase"] = "formal_execution_approved"
    approved_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    state["p01_execution_host"] = {
        "status": "approved",
        "selected_host": host,
        "benchmark_summary_path": str(relative_summary),
        "hardware_fingerprint_sha256": hardware_fingerprint,
        "approved_by": approved_by,
        "approved_at_utc": approved_at,
    }
    state["last_updated_at_utc"] = approved_at
    state["notes"].append(
        f"P01 approved: host={host}, benchmark_summary={relative_summary}, approved_by={approved_by}."
    )
    atomic_write_json(path, state, overwrite=True)


def run_training_job(
    config: ExperimentConfig,
    *,
    train_seed: int,
    output_root: str | Path,
    train_steps: int,
    checkpoint_steps: Sequence[int],
    formal: bool,
    run_kind: str,
    run_id: str | None = None,
    matrix_sha256_value: str | None = None,
    source_manifest_sha256_value: str | None = None,
) -> dict[str, Path]:
    """训练核心循环；测试/短跑调用者必须使用临时 output_root。"""

    if train_seed not in config.train_seeds:
        raise ContractValidationError("train_seed 不在配置预注册集合中")
    if type(train_steps) is not int or train_steps <= 0:
        raise ContractValidationError("train_steps 必须是正整数")
    if not checkpoint_steps or checkpoint_steps[0] != 0 or checkpoint_steps[-1] != train_steps:
        raise ContractValidationError("checkpoint_steps 必须从 0 到 train_steps")

    root = Path(output_root)
    _ensure_output_root_safe(root, formal=formal)
    learner = create_learner(config, train_seed)
    env = make_environment(seed=train_seed)
    run_id = run_id or make_run_id(config.config_id, train_seed)
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    episode_records: list[EpisodeRecord] = []
    checkpoint_paths: list[str] = []
    status = "started"
    exit_code: int | None = None
    try:
        _save_checkpoint(learner, root, run_id, config.algorithm, 0, checkpoint_paths)
        observation, _ = env.reset()
        episode_index = 0
        episode_start = 0
        episode_states: list[Sequence[float]] = [observation]
        episode_actions: list[int] = []
        raw_return = 0.0
        train_return = 0.0
        episode_losses: list[float] = []
        episode_metrics: Mapping[str, float | None] = {"epsilon": None, "alpha": None}
        wall_start = time.monotonic()

        global_step = 0
        checkpoint_set = set(checkpoint_steps)
        while global_step < train_steps:
            action = learner.act(observation, explore=True)
            next_observation, raw_reward, terminated, truncated, _ = env.step(action)
            train_reward = compute_train_reward(
                config.reward_mode,
                next_observation=next_observation,
                raw_reward=raw_reward,
                terminated=terminated,
            )
            transition = _transition(
                observation,
                action,
                train_reward,
                raw_reward,
                next_observation,
                terminated,
                truncated,
            )
            episode_metrics = learner.learn(transition)
            loss = episode_metrics.get("loss")
            if loss is not None:
                episode_losses.append(float(loss))

            global_step += 1
            episode_states.append(next_observation)
            episode_actions.append(action)
            raw_return += raw_reward
            train_return += train_reward

            if global_step in checkpoint_set:
                _save_checkpoint(
                    learner,
                    root,
                    run_id,
                    config.algorithm,
                    global_step,
                    checkpoint_paths,
                )

            episode_done = terminated or truncated
            budget_done = global_step == train_steps
            if episode_done or budget_done:
                record_terminated = bool(terminated)
                record_truncated = bool(truncated)
                budget_cutoff = budget_done and not episode_done
                if budget_cutoff:
                    record_terminated = False
                    record_truncated = True
                wall_seconds = time.monotonic() - wall_start
                episode_records.append(
                    _episode_record(
                        run_id=run_id,
                        config=config,
                        train_seed=train_seed,
                        episode_index=episode_index,
                        global_step_start=episode_start,
                        global_step_end=global_step,
                        raw_return=raw_return,
                        train_return=train_return,
                        terminated=record_terminated,
                        truncated=record_truncated,
                        termination_reason=infer_termination_reason(
                            next_observation,
                            terminated=record_terminated,
                            truncated=record_truncated,
                            episode_length=global_step - episode_start,
                            budget_cutoff=budget_cutoff,
                        ),
                        epsilon=episode_metrics.get("epsilon"),
                        alpha=episode_metrics.get("alpha"),
                        mean_loss=(
                            float(sum(episode_losses) / len(episode_losses))
                            if episode_losses
                            else None
                        ),
                        wall_time_seconds=wall_seconds,
                        states=episode_states,
                        actions=episode_actions,
                    )
                )
                episode_index += 1
                if not budget_done:
                    observation, _ = env.reset()
                    episode_start = global_step
                    episode_states = [observation]
                    episode_actions = []
                    raw_return = 0.0
                    train_return = 0.0
                    episode_losses = []
                    wall_start = time.monotonic()
                    continue
            observation = next_observation

        raw_path = root / "raw" / f"{run_id}_episodes.csv"
        atomic_write_csv_records(raw_path, episode_records)
        metadata_path = root / "raw" / f"{run_id}_metadata.json"
        ended = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        metadata = build_run_metadata(
            run_id=run_id,
            run_kind=run_kind,
            formal=formal,
            config_id=config.config_id,
            algorithm=config.algorithm,
            reward_mode=config.reward_mode,
            train_seed=train_seed,
            train_steps=train_steps,
            checkpoint_step=None,
            algorithm_params=config.algorithm_params,
            environment=default_environment_metadata(),
            command=["run_training_job", config.config_id, str(train_seed), str(train_steps)],
            started_at_utc=started,
            ended_at_utc=ended,
            status="completed",
            exit_code=0,
            source_run_id=None,
            supersedes_run_id=None,
            matrix_sha256=matrix_sha256_value or "0" * 64,
            config_sha256=config_sha256(config),
            source_manifest_sha256=source_manifest_sha256_value or "0" * 64,
            git_commit=None,
        )
        atomic_write_json(metadata_path, metadata)
        status = "completed"
        exit_code = 0
        return {"episodes": raw_path, "metadata": metadata_path}
    except Exception:
        status = "failed"
        exit_code = 1
        raise
    finally:
        env.close()
        del status, exit_code


def create_learner(config: ExperimentConfig, train_seed: int) -> Any:
    if config.algorithm == Algorithm.Q_LEARNING.value:
        return QLearningController(config.algorithm_params, train_seed)
    if config.algorithm == Algorithm.DQN.value:
        return DQNController(config.algorithm_params, train_seed, device="cpu")
    raise ContractValidationError(f"不支持的可训练算法: {config.algorithm}")


def infer_termination_reason(
    next_observation: Sequence[float],
    *,
    terminated: bool,
    truncated: bool,
    episode_length: int,
    budget_cutoff: bool = False,
) -> str:
    if budget_cutoff:
        return "budget_cutoff"
    x = float(next_observation[0])
    theta = float(next_observation[2])
    x_failed = abs(x) > X_TERMINATION_ABS
    theta_failed = abs(theta) > THETA_TERMINATION_ABS_RADIANS
    if terminated and x_failed and not theta_failed:
        return "x_limit"
    if terminated and theta_failed and not x_failed:
        return "theta_limit"
    if truncated and not terminated and episode_length == MAX_EPISODE_STEPS:
        return "time_limit"
    return "unknown"


def config_sha256(config: ExperimentConfig) -> str:
    payload = {
        "config_id": config.config_id,
        "algorithm": config.algorithm,
        "reward_mode": config.reward_mode,
        "train_steps": config.train_steps,
        "train_seeds": list(config.train_seeds),
        "checkpoint_steps": list(config.checkpoint_steps),
        "periodic_eval_seeds": list(config.periodic_eval_seeds),
        "final_eval_seeds": list(config.final_eval_seeds),
        "algorithm_params": _jsonable(config.algorithm_params),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def default_environment_metadata() -> dict[str, Any]:
    return {
        "id": "CartPole-v1",
        "library": "gymnasium",
        "library_version": "1.3.0",
        "max_episode_steps": 500,
        "x_termination_abs": 2.4,
        "theta_termination_abs_radians": 0.20943951023931953,
        "action_force": {"0": -10.0, "1": 10.0},
        "physics": {
            "gravity": 9.8,
            "mass_cart": 1.0,
            "mass_pole": 0.1,
            "length_half_pole": 0.5,
            "force_magnitude": 10.0,
            "time_step": 0.02,
            "kinematics_integrator": "euler",
        },
    }


def _transition(
    observation: Sequence[float],
    action: int,
    train_reward: float,
    raw_reward: float,
    next_observation: Sequence[float],
    terminated: bool,
    truncated: bool,
) -> Transition:
    return Transition(
        observation=tuple(float(item) for item in observation),  # type: ignore[arg-type]
        action=action,
        train_reward=train_reward,
        raw_reward=raw_reward,
        next_observation=tuple(float(item) for item in next_observation),  # type: ignore[arg-type]
        terminated=terminated,
        truncated=truncated,
    )


def _episode_record(
    *,
    run_id: str,
    config: ExperimentConfig,
    train_seed: int,
    episode_index: int,
    global_step_start: int,
    global_step_end: int,
    raw_return: float,
    train_return: float,
    terminated: bool,
    truncated: bool,
    termination_reason: str,
    epsilon: float | None,
    alpha: float | None,
    mean_loss: float | None,
    wall_time_seconds: float,
    states: Sequence[Sequence[float]],
    actions: Sequence[int],
) -> EpisodeRecord:
    if epsilon is None:
        raise ContractValidationError("EpisodeRecord epsilon 不得为空")
    state_array = np.asarray(states, dtype=np.float64)
    if state_array.ndim != 2 or state_array.shape[1] != 4:
        raise ContractValidationError("轨迹状态必须是 N×4")
    action_switch_rate = 0.0
    if len(actions) > 1:
        switches = sum(1 for left, right in zip(actions[:-1], actions[1:]) if left != right)
        action_switch_rate = switches / (len(actions) - 1)
    return EpisodeRecord(
        run_id=run_id,
        config_id=config.config_id,
        algorithm=config.algorithm,
        reward_mode=config.reward_mode,
        train_seed=train_seed,
        episode_index=episode_index,
        global_step_start=global_step_start,
        global_step_end=global_step_end,
        episode_length=global_step_end - global_step_start,
        raw_return=float(raw_return),
        train_return=float(train_return),
        terminated=terminated,
        truncated=truncated,
        termination_reason=termination_reason,
        epsilon=float(epsilon),
        alpha=alpha,
        mean_loss=mean_loss,
        wall_time_seconds=wall_time_seconds,
        x_rms=float(np.sqrt(np.mean(np.square(state_array[:, 0])))),
        theta_rms=float(np.sqrt(np.mean(np.square(state_array[:, 2])))),
        max_abs_x=float(np.max(np.abs(state_array[:, 0]))),
        max_abs_theta=float(np.max(np.abs(state_array[:, 2]))),
        action_switch_rate=float(action_switch_rate),
    )


def _save_checkpoint(
    learner: Any,
    output_root: Path,
    run_id: str,
    algorithm: str,
    checkpoint_step: int,
    checkpoint_paths: list[str],
) -> None:
    extension = ".npz" if algorithm == Algorithm.Q_LEARNING.value else ".pt"
    path = (
        output_root
        / "checkpoints"
        / run_id
        / f"checkpoint_{checkpoint_step:06d}{extension}"
    )
    learner.save(path)
    checkpoint_paths.append(str(path.relative_to(output_root)))


def _ensure_output_root_safe(output_root: Path, *, formal: bool) -> None:
    resolved = output_root.resolve()
    project_results = (Path.cwd() / "results").resolve()
    if not formal and resolved == project_results:
        raise ContractValidationError("非正式短跑/测试不得写入项目 results 根目录")
    output_root.mkdir(parents=True, exist_ok=True)


def _ensure_benchmark_output_root(output_root: Path) -> None:
    if not output_root.is_absolute():
        raise ContractValidationError("benchmark output_root 必须是绝对路径")
    resolved = output_root.resolve()
    project_results = (Path.cwd() / "results").resolve()
    if resolved == project_results or project_results in resolved.parents:
        raise ContractValidationError("benchmark 原始产物不得写入项目 results 目录")
    resolved.mkdir(parents=True, exist_ok=True)
    if any(resolved.iterdir()):
        raise ContractValidationError("benchmark output_root 必须为空目录")


def normalized_peak_rss_bytes() -> int:
    """按预注册口径读取并归一化 ru_maxrss。"""

    try:
        import resource
    except ImportError as exc:
        raise ContractValidationError("当前平台不支持 resource.getrusage") from exc
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if raw <= 0:
        raise ContractValidationError("ru_maxrss 必须为正数")
    if sys.platform.startswith("linux"):
        return raw * 1024
    return raw


def checkpoint_tree_bytes(path: str | Path) -> int:
    root = Path(path)
    if not root.is_dir():
        raise ContractValidationError(f"checkpoint 目录不存在: {root}")
    total = sum(item.stat().st_size for item in root.rglob("*") if item.is_file())
    if total <= 0:
        raise ContractValidationError("checkpoint_bytes 必须为正数")
    return int(total)


def hardware_fingerprint_sha256(hardware: Mapping[str, Any]) -> str:
    encoded = json.dumps(hardware, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def current_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path.cwd(),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
    commit = result.stdout.strip()
    if result.returncode != 0 or not commit:
        return None
    return commit


def source_manifest_sha256() -> str:
    summary_dir = Path.cwd() / "results" / "summary"
    for name in ("source_manifest_current.json", "source_inventory.json"):
        manifest = summary_dir / name
        if manifest.exists():
            return sha256_file(manifest)
    return "0" * 64


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
