# 工作流：从 Output 提炼并回写 Knowledge

## 目的

把 Q&A、memo、report、visualization brief 等一次性或场景化产物中的长期价值，提炼到正确的 canonical knowledge owner 中。

核心原则：

> Output 是 research artifact / delivery artifact，不自动等同于 canonical knowledge。

## 什么时候执行

以下任一情况成立时执行：

- Q&A 得出了可复用的新结论；
- report 综合了多来源证据并修正了已有认识；
- output 发现了新的冲突证据、概念关系或开放问题；
- output 中存在未来同类任务会重复使用的稳定分析框架。

## 流程

1. 读取 output 及其 `research_ids`、`source_ids`、相关 knowledge links。
2. 把内容拆成四类：
   - durable fact
   - durable synthesis / interpretation
   - temporary context
   - hypothesis / open question
3. 对每一项 durable finding，搜索当前 canonical owner。
4. 如果 owner 已存在：
   - 把 finding 与 provenance 写入该 note；
   - 必要时更新 `updated`、confidence、相关 evidence；
   - 如与旧结论冲突，保留冲突和时间/条件边界。
5. 如果 owner 不存在：
   - 判断是否值得新建 Topic knowledge；
   - 若属于跨 Topic 稳定知识，则创建 promotion candidate，而不是直接复制到 Core。
6. 把 hypothesis / open question 写入 research 或 questions，不要伪装成确定结论。
7. 更新 indexes 与 backlinks。
8. 在 output frontmatter 中记录：
   - `knowledge_writeback: completed`
   - `knowledge_updates: [...]`
   - `writeback_date: YYYY-MM-DD`
9. 若没有任何长期可复用内容，明确记录 `knowledge_writeback: none`，避免重复检查。

## Q&A 特别规则

Q&A 默认保存在 `outputs/qa/`。Q&A 可以包含推理和综合，但仍是场景化 artifact。

不要因为某个 Q&A 写得完整，就把它当作唯一事实来源。真正的长期知识应进入 Topic `knowledge/` 或 Core owner note，并继续追溯到 source/evidence。

## 完成标准

Output 的长期价值已经进入正确 owner；场景性内容仍留在 output；新的不确定性进入 research/questions；provenance 没有丢失；output 清楚记录了是否完成回写。
