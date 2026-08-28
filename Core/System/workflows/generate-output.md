# 工作流：生成 Output

1. 明确受众、决策/使用场景和输出格式。
2. 阅读相关 research notes 和 canonical knowledge；不要只依赖旧 outputs。
3. 当准确性重要时，把关键 claim 追溯到 sources。
4. 在对应 Topic 的 `outputs/` 下生成所需 Q&A / memo / report / visualization / content 等。
5. 使用合适的 `artifact_type`，并将 output 标记为 `draft` 或 `final`。
6. 初始设置 `knowledge_writeback: pending`。
7. 识别本次综合过程中产生的长期新洞见、冲突证据、新问题或可复用方法。
8. 若存在 durable findings，执行 [[Core/System/workflows/distill-output-to-knowledge|Output → Knowledge 回写工作流]]。
9. 若明确不存在长期可复用内容，设置 `knowledge_writeback: none`。
10. 将 output 链接到其 research 与 source 基础。

Outputs 是知识之上的场景化视图；它们不能取代 canonical evidence，也不能改变知识 ownership。
