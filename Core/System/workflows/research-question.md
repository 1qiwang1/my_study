# 工作流：研究问题

## 输入

一个 research question 或 analytical task。

## 流程

1. 阅读 Topic manifest / scope / status。
2. 搜索该 Topic 已有 indexes 与 knowledge。
3. 搜索相关 Core indexes / knowledge。
4. 明确当前知识与所需答案之间的 gap。
5. 根据需要检查已有 source notes 与 raw evidence。
6. 只有在现有材料不足、且 Agent 拥有相应权限与工具时，才获取外部证据。
7. 创建或更新 research note，并明确分离 evidence、analysis、counterevidence 和 uncertainty。
8. 以与证据匹配的 confidence level 回答问题。
9. 如果答案值得长期保留，可按 `qa.schema.md` 写入 `outputs/qa/`。
10. 将 durable findings 写入 Topic knowledge 或形成 Core promotion candidate；可以通过 `distill-output-to-knowledge` 统一完成，不要把所有价值只留在 Q&A/output 中。
11. 更新 question status、indexes 和 backlinks。
12. 明确记录尚未解决的问题。
13. 运行相关 health checks。

## 完成标准

答案有来源支持、不确定性清晰可见、长期发现已经归档，而且下一次处理相关问题时，仓库比之前更容易使用。
