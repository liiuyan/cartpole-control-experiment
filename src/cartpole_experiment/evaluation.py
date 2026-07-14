"""周期评价、最终盲测和固定轨迹媒体接口。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .contracts import (
    Algorithm,
    EvaluationRecord,
    ExperimentConfig,
    FORMAL_CHECKPOINT_STEPS,
    RewardMode,
    TrajectoryStepRecord,
    load_experiment_configs,
)
from .environment import make_environment
from .errors import ContractValidationError


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """一次评价任务的内存产物。"""

    records: tuple[EvaluationRecord, ...]
    trajectories: tuple[TrajectoryStepRecord, ...] = ()


class RandomPolicyController:
    """评价专用随机基线；动作 RNG 独立于环境 seed 和训练 RNG。"""

    def __init__(self, seed: int) -> None:
        if type(seed) is not int or seed < 0:
            raise ContractValidationError("随机基线 seed 必须是非负 Python int")
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def act(self, observation: Sequence[float], explore: bool = False) -> int:
        del observation, explore
        return int(self.rng.integers(0, 2))


def evaluate_controller(
    controller: Any,
    *,
    run_id: str,
    config_id: str,
    algorithm: str,
    reward_mode: str,
    train_seed: int | None,
    checkpoint_step: int,
    eval_seeds: Sequence[int],
    preserve_controller: bool = True,
    capture_trajectory: bool = False,
) -> EvaluationRun:
    """按固定评价种子无探索运行控制器，返回逐回合记录。

    默认会先复制控制器，确保评价不改变传入对象的模型、回放池或 RNG。
    正式 checkpoint 评价可传 ``preserve_controller=False``，因为调用方已经从
    检查点创建了隔离评价副本。
    """

    if not run_id:
        raise ContractValidationError("评价 run_id 不得为空")
    if not eval_seeds:
        raise ContractValidationError("评价种子集合不得为空")
    if len(set(eval_seeds)) != len(eval_seeds):
        raise ContractValidationError("评价种子不得重复")
    if capture_trajectory and tuple(eval_seeds) != (20000,):
        raise ContractValidationError("代表轨迹只能捕获 eval_seed=20000")

    subject = _clone_controller(controller) if preserve_controller else controller
    records: list[EvaluationRecord] = []
    trajectories: list[TrajectoryStepRecord] = []
    for episode_index, eval_seed in enumerate(eval_seeds):
        record, steps = _evaluate_episode(
            subject,
            run_id=run_id,
            config_id=config_id,
            algorithm=algorithm,
            reward_mode=reward_mode,
            train_seed=train_seed,
            checkpoint_step=checkpoint_step,
            eval_seed=eval_seed,
            episode_index=episode_index,
            capture_trajectory=capture_trajectory,
        )
        records.append(record)
        trajectories.extend(steps)
    return EvaluationRun(tuple(records), tuple(trajectories))


def run_smoke_evaluation(
    config: ExperimentConfig,
    *,
    train_seed: int,
    checkpoint_path: str | Path,
    source_run_id: str,
    output_root: str | Path,
    matrix_path: str | Path,
    run_id: str | None = None,
) -> dict[str, Path]:
    """评价 G2 2000 步短跑 checkpoint；固定 eval_seed=1。"""

    if train_seed not in config.train_seeds:
        raise ContractValidationError("smoke 训练 seed 不在预注册集合中")
    controller = load_controller_from_checkpoint(
        config,
        train_seed=train_seed,
        checkpoint_path=checkpoint_path,
        checkpoint_step=2000,
    )
    run_id = run_id or _evaluation_run_id(config.config_id, train_seed, 2000, "smoke")
    run = evaluate_controller(
        controller,
        run_id=run_id,
        config_id=config.config_id,
        algorithm=config.algorithm,
        reward_mode=config.reward_mode,
        train_seed=train_seed,
        checkpoint_step=2000,
        eval_seeds=(1,),
        preserve_controller=False,
    )
    return _write_evaluation_outputs(
        run,
        output_root=output_root,
        suffix="smoke",
        run_kind="smoke_evaluation",
        formal=False,
        config_id=config.config_id,
        algorithm=config.algorithm,
        reward_mode=config.reward_mode,
        train_seed=train_seed,
        train_steps=2000,
        checkpoint_step=2000,
        algorithm_params=config.algorithm_params,
        source_run_id=source_run_id,
        matrix_path=matrix_path,
        config_fingerprint=_config_fingerprint(config),
        command=["run_smoke_evaluation", config.config_id, str(train_seed)],
    )


def evaluate_checkpoints(
    matrix_path: str | Path,
    results_root: str | Path,
    phase: str,
) -> None:
    """按 ``periodic`` 或 ``blind`` 协议关闭探索和梯度评价检查点。"""

    if phase not in {"periodic", "blind"}:
        raise ContractValidationError("phase 必须为 periodic 或 blind")
    configs = load_experiment_configs(matrix_path)
    root = Path(results_root)
    if phase == "periodic":
        for config in configs:
            for train_seed in config.train_seeds:
                source_run_id = _find_completed_training_run(root, config, train_seed)
                for checkpoint_step in config.checkpoint_steps:
                    _run_rl_checkpoint_evaluation(
                        config,
                        train_seed=train_seed,
                        checkpoint_step=checkpoint_step,
                        eval_seeds=config.periodic_eval_seeds,
                        phase=phase,
                        source_run_id=source_run_id,
                        output_root=root,
                        matrix_path=matrix_path,
                    )
        return

    for config in configs:
        for train_seed in config.train_seeds:
            source_run_id = _find_completed_training_run(root, config, train_seed)
            _run_rl_checkpoint_evaluation(
                config,
                train_seed=train_seed,
                checkpoint_step=config.train_steps,
                eval_seeds=config.final_eval_seeds,
                phase=phase,
                source_run_id=source_run_id,
                output_root=root,
                matrix_path=matrix_path,
            )
    _run_baseline_evaluations(matrix_path, root)


def generate_representative_media(matrix_path: str | Path, results_root: str | Path) -> None:
    """只使用固定 train seed=0、eval seed=20000 生成代表轨迹和媒体 manifest。"""

    root = Path(results_root)
    configs = {config.config_id: config for config in load_experiment_configs(matrix_path)}
    trajectories: list[TrajectoryStepRecord] = []
    subjects: list[tuple[Any, str, str, str, int | None, int, Mapping[str, Any], str | None]] = []

    for config_id in ("q_shaped", "dqn_shaped"):
        config = configs[config_id]
        source_run_id = _find_completed_training_run(root, config, 0)
        checkpoint_path = _checkpoint_path(root, source_run_id, config.algorithm, config.train_steps)
        controller = load_controller_from_checkpoint(
            config,
            train_seed=0,
            checkpoint_path=checkpoint_path,
            checkpoint_step=config.train_steps,
        )
        subjects.append(
            (
                controller,
                config.config_id,
                config.algorithm,
                config.reward_mode,
                0,
                config.train_steps,
                config.algorithm_params,
                source_run_id,
            )
        )

    baselines = _baseline_entries(matrix_path)
    random_seed = int(baselines["random_baseline"]["action_rng_seeds"][0])
    subjects.append(
        (
            RandomPolicyController(random_seed),
            "random_baseline",
            Algorithm.RANDOM.value,
            RewardMode.NATIVE.value,
            random_seed,
            0,
            {},
            None,
        )
    )
    from .lqr import QuantizedLQRController

    subjects.append(
        (
            QuantizedLQRController(baselines["quantized_lqr"]["algorithm_params"]),
            "quantized_lqr",
            Algorithm.LQR.value,
            RewardMode.NATIVE.value,
            None,
            0,
            baselines["quantized_lqr"]["algorithm_params"],
            None,
        )
    )

    manifest_subjects: list[dict[str, Any]] = []
    for controller, config_id, algorithm, reward_mode, train_seed, checkpoint_step, _, source_run_id in subjects:
        run_id = _evaluation_run_id(config_id, train_seed, checkpoint_step, "representative")
        run = evaluate_controller(
            controller,
            run_id=run_id,
            config_id=config_id,
            algorithm=algorithm,
            reward_mode=reward_mode,
            train_seed=train_seed,
            checkpoint_step=checkpoint_step,
            eval_seeds=(20000,),
            preserve_controller=False,
            capture_trajectory=True,
        )
        trajectories.extend(run.trajectories)
        manifest_subjects.append(
            {
                "run_id": run_id,
                "config_id": config_id,
                "algorithm": algorithm,
                "train_seed": train_seed,
                "checkpoint_step": checkpoint_step,
                "source_run_id": source_run_id,
                "trajectory_steps": len(run.trajectories),
            }
        )

    from .runner import atomic_write_csv_records, atomic_write_json

    trajectory_path = root / "evaluations" / "representative_trajectories.csv"
    atomic_write_csv_records(trajectory_path, trajectories, overwrite=True)
    manifest = {
        "schema_version": "1.0.0",
        "created_at_utc": _utc_now(),
        "matrix_sha256": _sha256_file(matrix_path),
        "representative_eval_seed": 20000,
        "trajectory_csv": str(trajectory_path.relative_to(root)),
        "subjects": manifest_subjects,
        "media_files": [],
    }
    atomic_write_json(root / "media" / "representative_media_manifest.json", manifest, overwrite=True)


def load_controller_from_checkpoint(
    config: ExperimentConfig,
    *,
    train_seed: int,
    checkpoint_path: str | Path,
    checkpoint_step: int,
) -> Any:
    """按配置创建隔离控制器并加载指定 checkpoint。"""

    if train_seed not in config.train_seeds:
        raise ContractValidationError("checkpoint 训练 seed 不在预注册集合中")
    if checkpoint_step not in {*FORMAL_CHECKPOINT_STEPS, 2000}:
        raise ContractValidationError("checkpoint_step 不在允许集合中")
    if config.algorithm == Algorithm.Q_LEARNING.value:
        from .q_learning import QLearningController

        controller = QLearningController(config.algorithm_params, train_seed)
    elif config.algorithm == Algorithm.DQN.value:
        from .dqn import DQNController

        controller = DQNController(config.algorithm_params, train_seed, device="cpu")
    else:
        raise ContractValidationError("只有 RL 配置可从 checkpoint 加载")
    controller.load(checkpoint_path)
    if int(getattr(controller, "global_step")) != checkpoint_step:
        raise ContractValidationError("checkpoint 内 global_step 与文件步数不一致")
    return controller


def controller_state_digest(controller: Any) -> str:
    """生成控制器状态摘要，用于评价只读性测试。"""

    digest = hashlib.sha256()
    digest.update(type(controller).__name__.encode("utf-8"))
    if isinstance(controller, RandomPolicyController):
        digest.update(str(controller.seed).encode("utf-8"))
        digest.update(json.dumps(controller.rng.bit_generator.state, sort_keys=True).encode("utf-8"))
        return digest.hexdigest()
    if hasattr(controller, "q_table"):
        digest.update(np.asarray(controller.q_table).tobytes())
        digest.update(str(getattr(controller, "global_step")).encode("utf-8"))
        digest.update(str(getattr(controller, "update_count")).encode("utf-8"))
        digest.update(json.dumps(controller.rng.bit_generator.state, sort_keys=True).encode("utf-8"))
        return digest.hexdigest()
    if hasattr(controller, "policy_net"):
        import torch

        for network_name in ("policy_net", "target_net"):
            network = getattr(controller, network_name)
            for name, tensor in sorted(network.state_dict().items()):
                digest.update(f"{network_name}.{name}".encode("utf-8"))
                digest.update(tensor.detach().cpu().numpy().tobytes())
        buffer = io.BytesIO()
        torch.save(controller.optimizer.state_dict(), buffer)
        digest.update(buffer.getvalue())
        replay_state = controller.replay.state_dict()
        for name in ("observations", "actions", "rewards", "next_observations", "terminated", "truncated"):
            digest.update(np.asarray(replay_state[name]).tobytes())
        for name in ("position", "size"):
            digest.update(str(replay_state[name]).encode("utf-8"))
        digest.update(json.dumps(replay_state["rng_state"], sort_keys=True).encode("utf-8"))
        for name in ("global_step", "optimizer_step_count", "target_update_count", "last_loss"):
            digest.update(str(getattr(controller, name)).encode("utf-8"))
        return digest.hexdigest()
    if hasattr(controller, "diagnostics"):
        digest.update(json.dumps(dict(controller.diagnostics()), sort_keys=True).encode("utf-8"))
        return digest.hexdigest()
    raise ContractValidationError(f"不支持的控制器摘要类型: {type(controller).__name__}")


def _evaluate_episode(
    controller: Any,
    *,
    run_id: str,
    config_id: str,
    algorithm: str,
    reward_mode: str,
    train_seed: int | None,
    checkpoint_step: int,
    eval_seed: int,
    episode_index: int,
    capture_trajectory: bool,
) -> tuple[EvaluationRecord, tuple[TrajectoryStepRecord, ...]]:
    env = make_environment(seed=eval_seed)
    try:
        observation, _ = env.reset()
        states: list[Sequence[float]] = [observation]
        actions: list[int] = []
        trajectory: list[TrajectoryStepRecord] = []
        raw_return = 0.0
        terminated = False
        truncated = False
        wall_start = time.monotonic()
        with _inference_mode(controller):
            for step_index in range(500):
                action = controller.act(observation, explore=False)
                next_observation, raw_reward, terminated, truncated, _ = env.step(action)
                actions.append(action)
                raw_return += raw_reward
                states.append(next_observation)
                if capture_trajectory:
                    trajectory.append(
                        _trajectory_record(
                            run_id=run_id,
                            config_id=config_id,
                            algorithm=algorithm,
                            reward_mode=reward_mode,
                            train_seed=train_seed,
                            checkpoint_step=checkpoint_step,
                            eval_seed=eval_seed,
                            episode_index=episode_index,
                            step_index=step_index,
                            observation=observation,
                            action=action,
                            raw_reward=raw_reward,
                            next_observation=next_observation,
                            terminated=terminated,
                            truncated=truncated,
                        )
                    )
                observation = next_observation
                if terminated or truncated:
                    break
        if not (terminated or truncated):
            raise ContractValidationError("评价回合 500 步后未收到 terminated/truncated")
        wall_seconds = time.monotonic() - wall_start
        record = _evaluation_record(
            run_id=run_id,
            config_id=config_id,
            algorithm=algorithm,
            reward_mode=reward_mode,
            train_seed=train_seed,
            checkpoint_step=checkpoint_step,
            eval_seed=eval_seed,
            episode_index=episode_index,
            raw_return=raw_return,
            terminated=terminated,
            truncated=truncated,
            wall_time_seconds=wall_seconds,
            states=states,
            actions=actions,
        )
        return record, tuple(trajectory)
    finally:
        env.close()


def _evaluation_record(
    *,
    run_id: str,
    config_id: str,
    algorithm: str,
    reward_mode: str,
    train_seed: int | None,
    checkpoint_step: int,
    eval_seed: int,
    episode_index: int,
    raw_return: float,
    terminated: bool,
    truncated: bool,
    wall_time_seconds: float,
    states: Sequence[Sequence[float]],
    actions: Sequence[int],
) -> EvaluationRecord:
    state_array = np.asarray(states, dtype=np.float64)
    if state_array.ndim != 2 or state_array.shape[1] != 4:
        raise ContractValidationError("评价状态轨迹必须是 N×4")
    if not actions:
        raise ContractValidationError("评价回合至少需要一个动作")
    switch_rate = _action_switch_rate(actions)
    episode_length = len(actions)
    return EvaluationRecord(
        run_id=run_id,
        config_id=config_id,
        algorithm=algorithm,
        reward_mode=reward_mode,
        train_seed=train_seed,
        checkpoint_step=checkpoint_step,
        eval_seed=eval_seed,
        episode_index=episode_index,
        episode_length=episode_length,
        raw_return=float(raw_return),
        success=episode_length == 500 and truncated and not terminated,
        terminated=terminated,
        truncated=truncated,
        x_rms=float(np.sqrt(np.mean(np.square(state_array[:, 0])))),
        theta_rms=float(np.sqrt(np.mean(np.square(state_array[:, 2])))),
        max_abs_x=float(np.max(np.abs(state_array[:, 0]))),
        max_abs_theta=float(np.max(np.abs(state_array[:, 2]))),
        action_switch_rate=switch_rate,
        wall_time_seconds=wall_time_seconds,
    )


def _trajectory_record(
    *,
    run_id: str,
    config_id: str,
    algorithm: str,
    reward_mode: str,
    train_seed: int | None,
    checkpoint_step: int,
    eval_seed: int,
    episode_index: int,
    step_index: int,
    observation: Sequence[float],
    action: int,
    raw_reward: float,
    next_observation: Sequence[float],
    terminated: bool,
    truncated: bool,
) -> TrajectoryStepRecord:
    return TrajectoryStepRecord(
        run_id=run_id,
        config_id=config_id,
        algorithm=algorithm,
        reward_mode=reward_mode,
        train_seed=train_seed,
        checkpoint_step=checkpoint_step,
        eval_seed=eval_seed,
        episode_index=episode_index,
        step_index=step_index,
        x=float(observation[0]),
        x_dot=float(observation[1]),
        theta=float(observation[2]),
        theta_dot=float(observation[3]),
        action=action,
        raw_reward=raw_reward,
        next_x=float(next_observation[0]),
        next_x_dot=float(next_observation[1]),
        next_theta=float(next_observation[2]),
        next_theta_dot=float(next_observation[3]),
        terminated=terminated,
        truncated=truncated,
    )


def _action_switch_rate(actions: Sequence[int]) -> float:
    if len(actions) <= 1:
        return 0.0
    switches = sum(1 for left, right in zip(actions[:-1], actions[1:]) if left != right)
    return float(switches / (len(actions) - 1))


def _clone_controller(controller: Any) -> Any:
    if isinstance(controller, RandomPolicyController):
        clone = RandomPolicyController(controller.seed)
        clone.rng.bit_generator.state = _rng_state_copy(controller.rng)
        return clone
    if hasattr(controller, "q_table"):
        from .q_learning import QLearningController

        clone = QLearningController(controller.params, controller.seed)
        clone.q_table = np.array(controller.q_table, copy=True)
        clone.global_step = int(controller.global_step)
        clone.update_count = int(controller.update_count)
        clone.rng = np.random.default_rng()
        clone.rng.bit_generator.state = _rng_state_copy(controller.rng)
        return clone
    if hasattr(controller, "policy_net"):
        from .dqn import DQNController
        import torch

        torch_state = torch.get_rng_state()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "controller.pt"
            controller.save(checkpoint)
            clone = DQNController(controller.params, controller.seed, device="cpu")
            try:
                clone.load(checkpoint)
            finally:
                torch.set_rng_state(torch_state)
        return clone
    if hasattr(controller, "diagnostics"):
        return controller
    raise ContractValidationError(f"无法复制评价控制器类型: {type(controller).__name__}")


def _rng_state_copy(rng: np.random.Generator) -> dict[str, Any]:
    return json.loads(json.dumps(rng.bit_generator.state))


@contextmanager
def _inference_mode(controller: Any) -> Iterator[None]:
    if hasattr(controller, "policy_net"):
        import torch

        was_training = bool(controller.policy_net.training)
        controller.policy_net.eval()
        try:
            with torch.inference_mode():
                yield
        finally:
            controller.policy_net.train(was_training)
        return
    yield


def _run_rl_checkpoint_evaluation(
    config: ExperimentConfig,
    *,
    train_seed: int,
    checkpoint_step: int,
    eval_seeds: Sequence[int],
    phase: str,
    source_run_id: str,
    output_root: Path,
    matrix_path: str | Path,
) -> dict[str, Path]:
    checkpoint_path = _checkpoint_path(output_root, source_run_id, config.algorithm, checkpoint_step)
    controller = load_controller_from_checkpoint(
        config,
        train_seed=train_seed,
        checkpoint_path=checkpoint_path,
        checkpoint_step=checkpoint_step,
    )
    run_kind = "periodic_evaluation" if phase == "periodic" else "blind_evaluation"
    run_id = _evaluation_run_id(config.config_id, train_seed, checkpoint_step, phase)
    run = evaluate_controller(
        controller,
        run_id=run_id,
        config_id=config.config_id,
        algorithm=config.algorithm,
        reward_mode=config.reward_mode,
        train_seed=train_seed,
        checkpoint_step=checkpoint_step,
        eval_seeds=eval_seeds,
        preserve_controller=False,
    )
    return _write_evaluation_outputs(
        run,
        output_root=output_root,
        suffix=phase,
        run_kind=run_kind,
        formal=True,
        config_id=config.config_id,
        algorithm=config.algorithm,
        reward_mode=config.reward_mode,
        train_seed=train_seed,
        train_steps=config.train_steps,
        checkpoint_step=checkpoint_step,
        algorithm_params=config.algorithm_params,
        source_run_id=source_run_id,
        matrix_path=matrix_path,
        config_fingerprint=_config_fingerprint(config),
        command=[
            "evaluate_checkpoints",
            phase,
            config.config_id,
            str(train_seed),
            str(checkpoint_step),
        ],
    )


def _run_baseline_evaluations(matrix_path: str | Path, output_root: Path) -> None:
    baselines = _baseline_entries(matrix_path)
    final_eval_seeds = tuple(range(20000, 20100))
    for action_seed in baselines["random_baseline"]["action_rng_seeds"]:
        seed = int(action_seed)
        controller = RandomPolicyController(seed)
        run_id = _evaluation_run_id("random_baseline", seed, 0, "baseline")
        run = evaluate_controller(
            controller,
            run_id=run_id,
            config_id="random_baseline",
            algorithm=Algorithm.RANDOM.value,
            reward_mode=RewardMode.NATIVE.value,
            train_seed=seed,
            checkpoint_step=0,
            eval_seeds=final_eval_seeds,
            preserve_controller=False,
        )
        _write_evaluation_outputs(
            run,
            output_root=output_root,
            suffix="baseline",
            run_kind="baseline_evaluation",
            formal=True,
            config_id="random_baseline",
            algorithm=Algorithm.RANDOM.value,
            reward_mode=RewardMode.NATIVE.value,
            train_seed=seed,
            train_steps=None,
            checkpoint_step=0,
            algorithm_params={},
            source_run_id=None,
            matrix_path=matrix_path,
            config_fingerprint=_sha256_payload({"config_id": "random_baseline", "seed": seed}),
            command=["evaluate_checkpoints", "blind", "random_baseline", str(seed)],
        )

    from .lqr import QuantizedLQRController

    lqr_params = baselines["quantized_lqr"]["algorithm_params"]
    controller = QuantizedLQRController(lqr_params)
    run_id = _evaluation_run_id("quantized_lqr", None, 0, "baseline")
    run = evaluate_controller(
        controller,
        run_id=run_id,
        config_id="quantized_lqr",
        algorithm=Algorithm.LQR.value,
        reward_mode=RewardMode.NATIVE.value,
        train_seed=None,
        checkpoint_step=0,
        eval_seeds=final_eval_seeds,
        preserve_controller=False,
    )
    _write_evaluation_outputs(
        run,
        output_root=output_root,
        suffix="baseline",
        run_kind="baseline_evaluation",
        formal=True,
        config_id="quantized_lqr",
        algorithm=Algorithm.LQR.value,
        reward_mode=RewardMode.NATIVE.value,
        train_seed=None,
        train_steps=None,
        checkpoint_step=0,
        algorithm_params=lqr_params,
        source_run_id=None,
        matrix_path=matrix_path,
        config_fingerprint=_sha256_payload({"config_id": "quantized_lqr", "params": lqr_params}),
        command=["evaluate_checkpoints", "blind", "quantized_lqr"],
    )


def _write_evaluation_outputs(
    run: EvaluationRun,
    *,
    output_root: str | Path,
    suffix: str,
    run_kind: str,
    formal: bool,
    config_id: str,
    algorithm: str,
    reward_mode: str,
    train_seed: int | None,
    train_steps: int | None,
    checkpoint_step: int,
    algorithm_params: Mapping[str, Any],
    source_run_id: str | None,
    matrix_path: str | Path,
    config_fingerprint: str,
    command: Sequence[str],
) -> dict[str, Path]:
    if not run.records:
        raise ContractValidationError("评价输出不得为空")
    from .runner import (
        atomic_write_csv_records,
        atomic_write_json,
        build_run_metadata,
        default_environment_metadata,
    )

    output_root = Path(output_root)
    run_id = run.records[0].run_id
    if any(record.run_id != run_id for record in run.records):
        raise ContractValidationError("同一评价输出中 run_id 不一致")
    started = _utc_now()
    csv_path = output_root / "evaluations" / f"{run_id}_{suffix}.csv"
    atomic_write_csv_records(csv_path, run.records)
    ended = _utc_now()
    metadata = build_run_metadata(
        run_id=run_id,
        run_kind=run_kind,
        formal=formal,
        config_id=config_id,
        algorithm=algorithm,
        reward_mode=reward_mode,
        train_seed=train_seed,
        train_steps=train_steps,
        checkpoint_step=checkpoint_step,
        algorithm_params=algorithm_params,
        environment=default_environment_metadata(),
        command=command,
        started_at_utc=started,
        ended_at_utc=ended,
        status="completed",
        exit_code=0,
        source_run_id=source_run_id,
        supersedes_run_id=None,
        matrix_sha256=_sha256_file(matrix_path),
        config_sha256=config_fingerprint,
        source_manifest_sha256=_source_manifest_sha256(),
        git_commit=None,
    )
    metadata_path = output_root / "evaluations" / f"{run_id}_metadata.json"
    atomic_write_json(metadata_path, metadata)
    return {"evaluations": csv_path, "metadata": metadata_path}


def _find_completed_training_run(
    results_root: Path,
    config: ExperimentConfig,
    train_seed: int,
) -> str:
    candidates: list[str] = []
    for path in sorted((results_root / "raw").glob("*_metadata.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("run_kind") == "training"
            and payload.get("status") == "completed"
            and payload.get("formal") is True
            and payload.get("config_id") == config.config_id
            and payload.get("algorithm") == config.algorithm
            and payload.get("reward_mode") == config.reward_mode
            and payload.get("train_seed") == train_seed
            and payload.get("train_steps") == config.train_steps
        ):
            candidates.append(str(payload["run_id"]))
    if len(candidates) != 1:
        raise ContractValidationError(
            f"期望 {config.config_id}/seed={train_seed} 恰有一个正式训练元数据，实际 {len(candidates)} 个"
        )
    return candidates[0]


def _checkpoint_path(
    results_root: Path,
    source_run_id: str,
    algorithm: str,
    checkpoint_step: int,
) -> Path:
    extension = ".npz" if algorithm == Algorithm.Q_LEARNING.value else ".pt"
    path = results_root / "checkpoints" / source_run_id / f"checkpoint_{checkpoint_step:06d}{extension}"
    if not path.exists():
        raise ContractValidationError(f"缺少 checkpoint: {path}")
    return path


def _baseline_entries(matrix_path: str | Path) -> dict[str, Mapping[str, Any]]:
    load_experiment_configs(matrix_path)
    payload = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    return {str(item["config_id"]): item for item in payload["baselines"]}


def _evaluation_run_id(
    config_id: str,
    train_seed: int | None,
    checkpoint_step: int,
    phase: str,
) -> str:
    from .runner import make_run_id

    return f"{make_run_id(config_id, train_seed)}_step-{checkpoint_step:06d}_{phase}"


def _config_fingerprint(config: ExperimentConfig) -> str:
    from .runner import config_sha256

    return config_sha256(config)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_payload(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _source_manifest_sha256() -> str:
    manifest = Path.cwd() / "results" / "summary" / "source_inventory.json"
    if manifest.exists():
        return _sha256_file(manifest)
    return "0" * 64


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
