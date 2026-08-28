# 工作流：编译 Topic（Compile Topic）

## 目的

把 Topic 中新增或发生变化的原始资料，增量编译为可检索、可引用、可持续维护的知识，而不是简单做一次性摘要。

核心链路：

`raw → sources → knowledge → indexes → questions/research candidates`

## 输入

- 一个 Topic，例如 `/Topics/ai-agents/`
- 该 Topic `raw/` 中新增或发生变化的原始资料
- 已有 source notes、knowledge notes 与 indexes

## 增量原则

默认只处理新增或发生变化的资料。不要因为一次增量编译而重写整个 Topic。

如果 Sidecar 已维护 hash、mtime 或 compile manifest，优先使用 Sidecar 判断变化；否则基于文件路径、已有 source note 的 `raw_path` 与人工指定范围判断。

## 编译流程

1. 阅读 `/AGENTS.md`、`/Core/System/system.yaml` 和 Topic manifest。
2. 确认本次编译范围：哪些 raw 文件是新增或发生变化的。
3. 对每个 raw artifact：
   - 保留原始证据，不静默改写 raw；
   - 创建或更新对应 `source` note；
   - 标准化作者、来源类型、发布日期、URL、raw_path 等元数据；
   - 记录无法确定的元数据，不要猜测。
4. 从 source 中提取可验证的重要事实、术语、实体、概念和争议点。
5. 在创建新 knowledge note 前，先搜索 Topic 与 Core 中是否已有 owner note。
6. 若已有 owner note：
   - 添加新的证据；
   - 更新受新证据影响的 synthesis；
   - 保留 conflicting evidence 与 uncertainty；
   - 不因单一新来源整体覆盖既有综合结论。
7. 若不存在 owner note，且内容值得长期保存，再创建新的 concept/entity/method/framework 或 Topic knowledge note。
8. 更新 Topic indexes 与必要 backlinks。
9. 把无法解决但值得研究的问题写入 `questions/`。
10. 如新来源暴露出需要综合分析的问题，创建 research candidate，而不是在 source summary 中展开长篇推理。
11. 标记潜在的 Core promotion candidates，但按 promotion workflow 处理。
12. 运行结构与知识健康检查。

## 编译产物

一次成功编译通常可能产生：

- 0-N 个 source notes
- 0-N 个更新后的 knowledge notes
- 少量真正必要的新 knowledge notes
- 更新后的 indexes/backlinks
- 新 questions 或 research candidates
- 可选的 Sidecar compile state/log

编译的目标不是“每篇 source 都生成一堆新笔记”，而是让现有知识结构吸收新证据。

## 不允许的行为

- 不要直接把 raw 全文改写成 canonical knowledge。
- 不要把摘要中的推断自动升级为 fact。
- 不要为了“覆盖率”机械创建低价值概念页。
- 不要在 Topic 与 Core 同时维护语义相同的 canonical 页面。
- 不要因为某个 output 已经有答案，就跳过 source 与 knowledge 的归档。

## 完成标准

本次新增/变更的 raw 已被追踪到 source notes；重要新证据已经进入正确 owner knowledge；indexes 已更新；未解决问题被记录；没有引入明显重复、失效引用或无来源的重要 claim。
