# AI Infra Topic Agent Contract

## 主题身份

- topic: `ai-infra`
- owner: `topic:ai-infra`
- 子领域（`sub_area`）：`compute` / `training` / `inference` / `mlops` / `storage-network` / `cost` / `foundation`

## 常用指令

- "编译一下新资料"：执行 Compile Topic（raw → sources → knowledge）
- "处理一下 inbox"：分类 raw/inbox，写入高置信度元数据后运行 Auto Router
- "研究这个问题"：先读 Topic 与 Core 已有 Knowledge/Sources，再创建 research note（survey / eval / experiment / paper）
- "沉淀这次工作到知识库"：把 Codex 会话的结论性产出写成 output（memo / report / design-doc / article），并回写 durable findings

## 边界

- Raw 是证据，不可静默改写；实验产物保留在 `raw/assets/projects/`。
- Output 不自动成为 Knowledge；长期发现必须执行 `distill-output-to-knowledge`。
- 子领域增删需同步更新本文件与 `system/manifest.yaml`、路由规则。
