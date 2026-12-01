# 版本改动记录

## 数据集标签

全量实验使用 **`data-v1`** 的数据集和 Rubric，算法版本为 `v1.5-freeze`。

| 标签与提交 | 相对上一版的主要改动 |
| --- | --- |
| **data-v1** · `1684e07` | 审查全部 164 道题，清理 32 道题的评分判据。仅改写 `conv-49_emotional_noise_01.0` 的题干，移除会话编号和对早期态度的提示。同步更新数据集哈希与 QC，归档构建脚本和人工评审材料。 |
| **locomo10-evo-v1** · `528f293` | 首次合并 10 段 LoCoMo 演化对话，共 102 个案例、164 道 QA。7 段 `unseen_test` 含 72 例、116 题，3 段 `dev_upgraded` 含 30 例、48 题。归档逐题 Rubric、QC 与旧集升级对照。 |

`data-v1` 空记忆双模板共答对 3/328（0.91%），其中情绪噪声为 0/40，有界临时例外配对双对数在两个模板下均为 0/21。两位人工评审各答 80 题，平均准确率为 99.375%（159/160），50 个案例的动作标签一致性 κ 为 0.975。[数据集](data/locomo10_evo_v1.json) · [Rubric](data/rubrics_v1.json) · [最终 QC 与 SHA-256](data/locomo10_evo_v1.qc.json)

## 算法标签

**v1.5 的基线为 `v1.4-freeze`，本次冻结的配置为 `v1.4.1-read36`（步骤 A）。**

按版本从新到旧排列。Mini-Dev v3 共 48 题。原版 LoCoMo 列采用 `conv-41/47/48` 三段对话的 Cat 1–4，共 493 题。点击分数可查看该版本的评测摘要。

| 标签与提交 | 该版本的主要改动 | Mini-Dev v3 | 原版 LoCoMo 子集 |
| --- | --- | --- | --- |
| **v1.5-freeze** | 修正 Channel B 的主体归属，收窄同轮涟漪伴随子句的判定。活跃临时覆盖置于上下文末尾，各类查询统一使用 36 条基线上限，去重阈值为 0.94。 | [42/48 · 87.50%](results/v141-read36-cDiySDBs/mini_table.md) | [363/493 · 73.63%](results/v141-read36-cDiySDBs/official_table.md) |
| **v1.4-freeze** · 实验代码 `5015ec2` | 清理开发集特化规则和示例，调整领域标签，新增防回归测试。使用新缓存重跑主实验、五项消融及全量 LoCoMo（1112/1540，72.21%）。[完整结果](v1.4-实验结果.md) | [40/48 · 83.33%](results/v14-5015ec2-fresh/minidev/scores.json) | [371/493 · 75.25%](results/v14-5015ec2-fresh/locomo10/scores.json) |
| **v1.3-freeze** · `11aefa0` | 关闭已到期的临时事件窗，阻止后续陈述被并入旧事件；区分已持续的时长与未来有效期。修正关闭 Belief Gate 时的写入和读取逻辑，归档全本地 Qwen3-8B 主实验及[五项消融](results/dual-axis-v13-ablations/ablation_summary.md)。 | [42/48 · 87.50%](results/dual-axis-v13-main/summary.txt) | 本标签未归档该项成绩 |
| **v1.2.1-cloud-reader** · `8af65b4` | 在 v1.2 上增加云端 Reader 选项。本行成绩使用 Qwen3-8B 写入、gpt-6-luna 回答。新增支持断点续跑的五项消融脚本，可导出 Markdown 和 LaTeX 表格。 | [40/48 · 83.33%](results/dual-axis-v12-main-luna-reader/summary.txt) | [371/493 · 75.25%](results/dual-axis-v12-orig-locomo-luna-reader/summary.txt) |
| **v1.2-freeze** · `2c7e7f6` | 补齐时间跨度处理，在 Channel A 修订时保护已完成的历史事件；检索时降低同一会话后续候选的边际得分，增加跨会话证据覆盖。写入与回答均使用本地 Qwen3-8B。 | [39/48 · 81.25%](results/dual-axis-v12-main-submod/summary.txt) | [362/493 · 73.43%](results/dual-axis-v12-orig-locomo-submod/summary.txt) |
| **v1.1-freeze** · `46c9409` | 首个冻结基线。实现时间与事件双轴记忆、双通道写入和分区检索，并支持从有效记忆条目通过 `P_leaf` 回溯原始对话。 | [39/48 · 81.25%](results/dual-axis-v11-main-r48/summary.txt) | [340/493 · 68.97%](results/dual-axis-v11-orig-locomo/summary.txt) |

## v1.4 实验代码

`feat/v1.4-no-overfit` 从 `v1.3-freeze` 分出。本次评测使用以下两次代码提交。

- `f14641c` 清理针对开发集编写的提示示例、说话人停用词和正则规则，并增加检查此类硬编码的测试。
- `5015ec2` 将粗粒度领域标签从 `pet` 改为 `household`，同步更新测试。
