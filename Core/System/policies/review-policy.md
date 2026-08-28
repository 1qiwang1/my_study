# 审核策略（Review Policy）

默认模式是：**低风险维护自动执行，高影响修改进入 review**。

## 通常可以自动执行

- 创建 source notes
- 创建 research notes / questions / outputs
- 添加 backlinks 与 index entries
- 追加有证据支持的内容
- 补齐明显缺失的 metadata
- 不改变结论含义的小型措辞修正

## 必须 review

- 删除 canonical knowledge
- 推翻或实质性增强/削弱已有结论
- 整体替换高价值 synthesis
- 合并或拆分重要 Core notes
- 修改稳定 ID 或 ownership，且可能破坏已有引用
- 将存在歧义或高影响的知识晋升到 Core
- 修改 ontology、schemas、policies 或 Agent contract

## Review Queue 表示方式

在尚未实现专用 Sidecar queue 之前，把待审核操作记录在相关 Topic research note 中，或记录为 `Sidecar/logs/` 下按日期命名的 Markdown 文件，并至少包含：

- proposed action
- affected files
- reason
- evidence
- expected impact
- rollback approach

对于破坏性操作，不能把“长期没有收到人工回复”解释成默认批准。
