"""CartPole 实验框架的公共契约。

当前仓库阶段只提供接口和数据结构，不提供训练算法实现。后续实施者应遵循
``docs/``、``configs/`` 与 ``schemas/`` 中的合同补全各模块。
"""

from .contracts import (
    Algorithm,
    Controller,
    EpisodeRecord,
    EvaluationRecord,
    ExperimentConfig,
    Learner,
    RewardMode,
    TerminationReason,
    TrajectoryStepRecord,
    Transition,
)

__all__ = [
    "Algorithm",
    "Controller",
    "EpisodeRecord",
    "EvaluationRecord",
    "ExperimentConfig",
    "Learner",
    "RewardMode",
    "TerminationReason",
    "TrajectoryStepRecord",
    "Transition",
]

__version__ = "0.1.0"
