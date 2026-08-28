# V2 小升级说明

V2 不改变 `Core / Topics / Sidecar` 顶层架构，只补齐知识闭环。

## 新增 1：Compile Topic

新增 `workflows/compile-topic.md`。新 raw 默认增量编译为 source notes，并让重要证据进入已有 knowledge owner，而不是机械生成摘要堆。

## 新增 2：Q&A Artifact

新增 `schemas/qa.schema.md` 与 `templates/QA.md`。复杂问答保存到 `outputs/qa/`，但仍属于 `output`，不是 canonical knowledge。

## 新增 3：Output → Knowledge

新增 `workflows/distill-output-to-knowledge.md`。Output 中的 durable findings 必须显式提炼回写，并在 frontmatter 记录 `knowledge_writeback` 状态。

## 新增 4：正式 Health Check

Health Check 固化为七类：Consistency、Completeness、Connectivity、Provenance、Freshness、Duplication、Knowledge Gaps。新增 Health Report schema/template，并推荐保存在 `outputs/health/`。

## 兼容性

- 顶层目录不变。
- 主要 YAML key 和机器字段保持英文。
- Sidecar 仍然全部可重建。
- V1 的 `output` 在 V2 中应补 `artifact_type`；本包中的示例已升级。
