"""统一命令行入口；框架阶段仅开放合同检查。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .contracts import load_experiment_configs
from .errors import ContractValidationError, FrameworkOnlyError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cartpole-experiment",
        description="CartPole 强化学习实验的预注册统一入口",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="验证并展开实验矩阵")
    validate.add_argument("matrix", type=Path)

    validate_state = subparsers.add_parser("validate-state", help="检查项目阶段与人工门禁状态")
    validate_state.add_argument("state", type=Path)

    smoke = subparsers.add_parser("smoke-test", help="运行固定的 2×2000 步确定性短跑")
    smoke.add_argument("--matrix", type=Path, required=True)
    smoke.add_argument("--state", type=Path, required=True)
    smoke.add_argument("--output-root", type=Path, required=True)

    benchmark = subparsers.add_parser("benchmark", help="运行固定的 2×10000 步资源测试")
    benchmark.add_argument("--matrix", type=Path, required=True)
    benchmark.add_argument("--state", type=Path, required=True)
    benchmark.add_argument("--output-root", type=Path, required=True)

    approval = subparsers.add_parser("approve-execution", help="在用户明确确认后记录 P01")
    approval.add_argument("--state", type=Path, required=True)
    approval.add_argument("--host", choices=("local", "server"), required=True)
    approval.add_argument("--benchmark-summary", type=Path, required=True)
    approval.add_argument("--hardware-fingerprint", required=True)
    approval.add_argument("--approved-by", required=True)

    train = subparsers.add_parser("train", help="运行一个配置—种子训练作业")
    train.add_argument("--matrix", type=Path, required=True)
    train.add_argument("--state", type=Path, required=True)
    train.add_argument("--config-id", required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--output-root", type=Path, required=True)

    matrix = subparsers.add_parser("matrix", help="运行全部预注册训练作业")
    matrix.add_argument("--matrix", dest="matrix_path", type=Path, required=True)
    matrix.add_argument("--state", type=Path, required=True)
    matrix.add_argument("--output-root", type=Path, required=True)

    evaluate = subparsers.add_parser("evaluate", help="执行周期评价或最终盲测")
    evaluate.add_argument("--matrix", type=Path, required=True)
    evaluate.add_argument("--state", type=Path, required=True)
    evaluate.add_argument("--results-root", type=Path, required=True)
    evaluate.add_argument("--phase", choices=("periodic", "blind"), required=True)

    for name, help_text in (
        ("audit", "审计实验完整性"),
        ("summarize", "生成汇总表和图表"),
        ("media", "生成固定种子媒体"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--matrix", type=Path, required=True)
        command.add_argument("--state", type=Path, required=True)
        command.add_argument("--results-root", type=Path, required=True)

    report = subparsers.add_parser("report", help="生成并校验候选或最终 DOCX")
    report.add_argument("--metadata", type=Path, required=True)
    report.add_argument("--state", type=Path, required=True)
    report.add_argument("--results-root", type=Path, required=True)
    report_mode = report.add_mutually_exclusive_group(required=True)
    report_mode.add_argument("--repository-url")
    report_mode.add_argument(
        "--draft",
        action="store_true",
        help="无仓库 URL 时只生成未声称开源的候选稿",
    )
    report_mode.add_argument(
        "--without-b3",
        action="store_true",
        help="仅在用户明确放弃开源加分且状态为 waived 时生成无链接最终版",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate-config":
        configs = load_experiment_configs(args.matrix)
        print(f"配置合同有效：{len(configs)} 个 RL 配置")
        return 0
    if args.command == "validate-state":
        payload = json.loads(args.state.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0.0" or "phase" not in payload:
            raise ValueError("项目状态缺少受支持的 schema_version 或 phase")
        print(f"项目状态可解析：phase={payload['phase']}")
        return 0
    if args.command == "benchmark":
        from .runner import run_benchmark

        _validate_state_file(args.state)
        summary_path = run_benchmark(args.matrix, args.output_root, host_kind="local")
        print(f"benchmark 完成：{summary_path}")
        return 0
    if args.command == "approve-execution":
        from .runner import approve_execution_host

        approve_execution_host(
            args.state,
            host=args.host,
            benchmark_summary_path=args.benchmark_summary,
            hardware_fingerprint=args.hardware_fingerprint,
            approved_by=args.approved_by,
        )
        print(f"P01 执行主机已批准：host={args.host}")
        return 0
    if args.command == "train":
        from .runner import run_training

        _require_p01_approved(args.state)
        config = _select_config(args.matrix, args.config_id)
        if args.seed not in config.train_seeds:
            raise ContractValidationError("训练 seed 不在预注册集合中")
        run_training(config, args.seed, args.output_root, matrix_path=args.matrix)
        print(f"训练完成：config_id={config.config_id}, seed={args.seed}")
        return 0
    if args.command == "matrix":
        from .runner import run_matrix

        _require_p01_approved(args.state)
        run_matrix(args.matrix_path, args.output_root)
        print("完整矩阵训练完成")
        return 0
    if args.command == "evaluate":
        from .evaluation import evaluate_checkpoints

        _require_p01_approved(args.state)
        evaluate_checkpoints(args.matrix, args.results_root, args.phase)
        print(f"评价完成：phase={args.phase}")
        return 0
    if args.command == "audit":
        from .analysis import audit_results

        _require_p01_approved(args.state)
        output = audit_results(args.matrix, args.results_root)
        print(f"审计完成：{output}")
        return 0
    if args.command == "summarize":
        from .analysis import build_summaries_and_figures

        _require_p01_approved(args.state)
        build_summaries_and_figures(args.matrix, args.results_root)
        print("汇总表与图表已生成")
        return 0
    if args.command == "media":
        from .analysis import build_media_artifacts

        _require_p01_approved(args.state)
        audit_path = args.results_root / "summary" / "audit_report.json"
        if not audit_path.is_file():
            raise ContractValidationError("media 需要先通过 audit 或 summarize 生成 audit_report.json")
        build_media_artifacts(args.matrix, args.results_root)
        print("代表轨迹、关键帧与 GIF 已生成")
        return 0
    if args.command == "report":
        from .reporting import prepare_report_inputs

        _require_p01_approved(args.state)
        if args.repository_url:
            _require_p02_approved(args.state, args.repository_url)
        if args.without_b3:
            _require_p02_waived(args.state)
        output = prepare_report_inputs(
            args.metadata,
            args.results_root,
            repository_url=args.repository_url,
            without_b3=args.without_b3,
        )
        print(f"报告输入包已生成：{output}")
        return 0
    raise FrameworkOnlyError(
        f"命令 {args.command!r} 已预留但尚未实现；请先完成 TASKS.md 对应任务"
    )


def _select_config(matrix_path: Path, config_id: str):
    for config in load_experiment_configs(matrix_path):
        if config.config_id == config_id:
            return config
    raise ContractValidationError(f"未知 config_id: {config_id}")


def _require_p01_approved(state_path: Path) -> None:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    p01 = state.get("p01_execution_host", {})
    if p01.get("status") != "approved":
        raise ContractValidationError("P01 执行主机尚未批准，拒绝正式 train/matrix/evaluate/media")
    from .runner import collect_platform_info, hardware_fingerprint_sha256

    current = hardware_fingerprint_sha256(collect_platform_info())
    approved = p01.get("hardware_fingerprint_sha256")
    if current != approved:
        raise ContractValidationError("当前硬件指纹与 P01 批准记录不一致")
    summary_path = p01.get("benchmark_summary_path")
    if not summary_path or not Path(summary_path).is_file():
        raise ContractValidationError("P01 benchmark summary 路径不存在")
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if summary.get("hardware_fingerprint_sha256") != approved:
        raise ContractValidationError("P01 benchmark summary 与批准硬件指纹不一致")


def _validate_state_file(state_path: Path) -> None:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("schema_version") != "1.0.0" or "phase" not in state:
        raise ContractValidationError("项目状态缺少受支持的 schema_version 或 phase")


def _require_p02_approved(state_path: Path, repository_url: str) -> None:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    p02 = state.get("p02_repository", {})
    if state.get("phase") != "complete" or p02.get("status") != "approved":
        raise ContractValidationError("P02 仓库门禁尚未批准，拒绝生成含开源声明的最终报告输入包")
    if p02.get("repository_url") != repository_url:
        raise ContractValidationError("命令行 repository URL 与 P02 批准记录不一致")
    if not p02.get("repository_commit"):
        raise ContractValidationError("P02 批准记录缺少 repository_commit")


def _require_p02_waived(state_path: Path) -> None:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    p02 = state.get("p02_repository", {})
    if state.get("phase") != "complete_without_b3" or p02.get("status") != "waived":
        raise ContractValidationError("without-b3 只允许在用户明确放弃 B3 且 P02=waived 后执行")
