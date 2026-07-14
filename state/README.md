# 项目状态与人工门禁

`project_state.json` 是唯一可变的阶段/批准记录，不是实验超参数配置。

- P01 只有在实施者提交真实 benchmark、用户明确选择本地或服务器后，才可由 `approve-execution` 写为 `approved`；实施者不得替用户批准。
- P02 默认等待用户发布真实仓库。用户也可以明确放弃 B3，此时才可写为 `waived`；沉默不等于放弃。
- 每次变更都必须更新时间、批准人和证据路径，并通过 `project_state.schema.json`。
- 算法参数、种子或训练预算不得写入本文件作为覆盖；它们只来自 `configs/experiment_matrix.json`。
- 手工把状态改为 `approved` 而没有匹配的 benchmark 摘要、硬件指纹和用户确认，审计必须判失败。
