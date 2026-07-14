# CartPole 强化学习倒立摆控制实验

本仓库是“基于强化学习的倒立摆控制”课程任务的完整实验工程，包含预注册实验矩阵、Q-learning、DQN、随机策略、量化 LQR、训练/评价 runner、审计脚本、统计图表、代表媒体、报告输入包和可复现实验结果。

项目严格使用 Gymnasium `CartPole-v1` 原生规则：小车位置边界 `|x| > 2.4 m`、摆角边界 `|theta| > 0.20943951023931953 rad`（约 12°）、最长 500 步。任务材料中的 15°只作为背景说明，没有用于修改环境。

## 当前状态

| 项目 | 状态 |
|---|---|
| Q-learning、DQN、随机策略、量化 LQR | 已实现 |
| 8 个 RL 配置 × 5 个训练 seed | 已完成正式训练 |
| 固定检查点 | 440 个 |
| 周期评价 | 8800 行 |
| 最终 RL 盲测 | 4000 行 |
| 随机/LQR 基线盲测 | 600 行 |
| T1-T4 汇总表、F1-F8 图表、代表 GIF/轨迹 | 已生成 |
| 最终 DOCX 报告 | 已写入真实仓库 URL 并完成 T12 全页渲染 QA |
| Public 代码仓库 | <https://github.com/liiuyan/cartpole-control-experiment> |

实验审计报告为 `results/summary/audit_report.json`。当前审计状态为 `passed`，但保留一个数据质量警告：训练记录中有 44 条 `unknown termination_reason`，原始记录未被手工改写，报告中已说明。

## 安装

需要 Python `3.13.5`。建议把虚拟环境放在项目目录外。

```bash
cd cartpole_experiment
python3.13 -m venv /tmp/cartpole-24013443-venv
source /tmp/cartpole-24013443-venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
```

精确依赖锁定在 `requirements.txt`、`requirements-dev.txt` 和 `pyproject.toml`。

## 快速验证

```bash
python -m unittest discover -s tests -v
python -m cartpole_experiment validate-config configs/experiment_matrix.json
python -m cartpole_experiment validate-state state/project_state.json
python -m cartpole_experiment audit \
  --matrix configs/experiment_matrix.json \
  --state state/project_state.json \
  --results-root results
```

完整 T12 测试日志见 `results/summary/t12_final_unittest.log`。

## 复现实验

正式实验使用 `state/project_state.json` 中的 P01 执行主机门禁。若要从零重新运行完整矩阵，先确认本机硬件指纹和 P01 记录一致，再执行：

```bash
python -m cartpole_experiment matrix \
  --matrix configs/experiment_matrix.json \
  --state state/project_state.json \
  --output-root results

python -m cartpole_experiment evaluate \
  --matrix configs/experiment_matrix.json \
  --state state/project_state.json \
  --results-root results \
  --phase periodic

python -m cartpole_experiment evaluate \
  --matrix configs/experiment_matrix.json \
  --state state/project_state.json \
  --results-root results \
  --phase blind

python -m cartpole_experiment summarize \
  --matrix configs/experiment_matrix.json \
  --state state/project_state.json \
  --results-root results
```

这些命令会读取预注册矩阵，不会根据结果挑选 seed、检查点或配置。

## 数据说明

主要结果目录：

- `results/raw/`：40 个正式训练 run 的逐回合 CSV 和元数据 JSON。
- `results/checkpoints/`：每个训练 run 的 11 个固定检查点。
- `results/evaluations/`：周期评价、最终盲测、基线评价和代表轨迹。
- `results/summary/`：审计报告、T1-T4 汇总表、AULC、训练时间、测试日志和 source manifest。
- `results/figures/`：报告图 F1-F8，含 PNG 和 SVG。
- `results/media/`：固定代表种子的 GIF、关键帧和 media manifest。
- `results/report/`：报告输入 manifest、数字溯源表、评分覆盖表和 DOCX QA 记录。

所有报告数字应优先从 `results/report/numeric_traceability.csv` 追溯；该文件记录了数值、单位、来源文件 SHA-256 和定位信息。

## 报告

最终报告文件位于工作区根目录：

```text
../任务1实验报告_基于强化学习的倒立摆控制_李厚言_24013443.docx
```

报告使用 `../任务1实验报告参考模板.docx` 作为骨架。模板原文件不在本仓库内，也未被修改。T12 最终报告已写入真实 public 仓库 URL，并完成 21 页逐页渲染 QA。

## 工程结构

```text
cartpole_experiment/
├── configs/                  # 实验矩阵与报告元数据
├── docs/                     # 需求、架构、实验、数据、报告、验收规范
├── schemas/                  # JSON Schema
├── src/cartpole_experiment/  # 实验实现
├── tests/                    # 单元测试
├── state/                    # P01/P02 门禁与项目阶段
└── results/                  # 真实运行结果、图表、媒体和报告输入包
```

## 关键原则

- 评价指标只使用原生 `raw_return`、回合长度、成功率和状态指标，不用塑形奖励冒充性能。
- 训练回合以 `terminated or truncated` 结束，但 Bellman 自举只屏蔽 `terminated`。
- 不删除失败种子，不挑最好检查点，不手工修改原始 CSV。
- `audit`、`summarize` 和 `report --repository-url` 都从已保存结果重建派生产物。
