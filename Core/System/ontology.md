# 知识本体（Knowledge Ontology）

本系统刻意保持较小的 ontology。只有当现有 note type 无法表达一个真正稳定、长期有意义的区别时，才新增类型。

## 证据层

### Raw artifact
保存在采集它的 Topic 中的原始或仅经过最小转换的证据对象。例如：PDF、网页剪藏、图片、数据集快照、repository export。

### Source note
围绕某个原始资料或外部来源建立的 Markdown 封装。记录 provenance、书目信息、来源摘要、提取出的关键 claim，以及本地 raw artifact 的链接（如果存在）。

## 知识层

### Knowledge

Topic 内维护的综合知识，使用 `type: knowledge`。AI Infra 主题通过 `sub_area`
字段标记子领域（`compute` / `training` / `inference` / `mlops` /
`storage-network` / `cost` / `foundation`），物理路径投影到
`Topics/ai-infra/knowledge/<sub_area>/`。Knowledge 是跨证据的综合，不是单篇
来源的摘要。

### Concept
可复用的概念、机制、原理或技术性观念。

### Entity
持续存在的现实对象，例如人物、组织、产品、模型、标准、数据集或机构。

### Method
用于分析、研究、测量、评估或构建某件事的可重复方法。

### Framework
用于组织概念、比较选项或支持跨情境决策的结构化视角。

## 研究层

### Question
尚未解决的研究问题。状态可以是 backlog、to-research、answered、parked 或
invalidated。

### Research note
一个有时间边界的研究过程，综合多个 sources / knowledge notes 来回答问题或探索假设。
`research_type` 区分：`survey`（技术调研）、`eval`（选型对比）、`experiment`
（实验记录）、`paper`（论文精读）。

### Review

针对一段时间、一个项目或一次故障的结构化复盘，使用 `type: review`。
`review_type` 区分：`incident`（故障复盘）、`project`（项目复盘）、`monthly`
（月度回顾）。复盘中的改进项与长期结论应回写 Knowledge。

### Output
面向交付的产物，例如 memo、report、design-doc、article、slides、weekly、QA、
health report、visualization、content 等。Output 是派生视图；其中形成的长期
发现必须回写到 knowledge notes。

## 认识论标签

需要时，在正文中明确使用：

- Fact（事实）
- Interpretation（解释）
- Hypothesis（假设）
- Open question（开放问题）

Note 的 `confidence` 字段用于概括该 note 当前整体支持程度，但不能替代逐条 claim 的 provenance。
