# 工作流：知识健康检查

## 目的

像代码库做 lint / CI 一样，定期识别知识技术债。除非用户明确要求全 Vault 审计，否则优先检查当前 Topic 或当前任务相关范围。

推荐把报告保存在：`Topics/<topic>/outputs/health/`。

## 七类正式检查

### 1. Consistency（一致性）

- 同一概念是否存在互相冲突的定义
- 不同 canonical notes 是否给出矛盾数值或结论
- 同一术语是否被用于不同含义而未区分
- 新证据是否已经使旧 synthesis 失效

### 2. Completeness（完整性）

- typed note 是否缺关键 frontmatter
- concept 是否缺定义、证据或适用边界
- research 是否缺 uncertainty / counterevidence
- important claim 是否缺 provenance

### 3. Connectivity（连接性）

- 是否存在高价值孤儿笔记
- 是否存在明显缺失的 backlinks / related concepts
- indexes 是否覆盖实际存在的重要 notes

不要机械要求每篇笔记达到固定链接数；连接质量比数量重要。

### 4. Provenance（来源追溯）

- fact 是否能追溯到 source
- source note 是否能定位 raw evidence 或外部原始来源
- interpretation 是否被误写成 source-supported fact
- output 回写 knowledge 时是否保留了证据链

### 5. Freshness（时效性）

- 时效性事实是否已经过期
- 最近新增 source 是否尚未 compile
- 旧结论是否需要基于新证据重新评估

### 6. Duplication（重复与漂移）

- 是否存在高度相似的 canonical notes
- Topic 与 Core 是否出现双重 canonical ownership
- 概念是否因命名变化产生语义重复

### 7. Knowledge Gaps（知识缺口）

- 是否有反复被问到的问题却没有 owner knowledge
- 哪些重要概念只有 source summary，没有 synthesis
- 哪些 research repeatedly 指向同一未解决问题
- 哪些 Topic notes 已具备 Core 晋升资格
- outputs 中是否存在尚未回写的 durable findings

## 结构检查

同时检查：

- 必需控制文件是否存在
- Topic manifests 是否存在
- note types / owners 是否有效
- 是否存在失效的显式路径链接
- 是否存在重复 stable IDs

可以运行：

`python Sidecar/tools/validate_kb.py`

## 输出

使用 `health_report` schema 创建按日期命名的报告，例如：

`Topics/ai-agents/outputs/health/2026-08-13-health-report.md`

报告至少包含：Summary、七类检查结果、Recommended Actions、Requires Human Review。

## 修复规则

- 低风险索引、backlink、明显 metadata 缺失可按权限直接修复。
- 不要静默删除内容、合并重要 Core 页面或推翻重大结论。
- 需要 review 的修复只写入建议和 review queue / report。
