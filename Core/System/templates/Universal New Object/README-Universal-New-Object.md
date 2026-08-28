# AI-native Knowledge System — Universal New Object Templater V1

这是 AI-native Knowledge System 的统一人工创建入口。

目标只有一个：**人只声明“这是什么”，Auto Router 负责“它应该住哪里”。**

## 1. 安装

将压缩包内容合并到你的 AI-native Knowledge System Vault 根目录。不会替换 Topics、Core 或 Sidecar 中现有业务内容；主要新增：

```text
Core/System/templates/Universal New Object/
├── Universal New Object.md
└── scripts/
    └── ai_native_new_object.js
```

前提：已经安装并启用 Obsidian 社区插件 **Templater**。

在 Templater 设置中：

- Template folder location 推荐设置为：`Core/System/templates`
- Script files folder location 设置为：`Core/System/templates/Universal New Object/scripts`

然后给 `Universal New Object.md` 配置一个快捷入口。推荐把它作为你人工创建知识对象时的唯一入口。

> Templater 当前的 Script User Functions 主要适合桌面端使用；如果你在移动端创建文档，建议先使用 Quick Capture / Inbox，再让 Agent 分类。

## 2. 使用体验

启动 Universal New Object 后，第一层只问：

```text
Content / 内容创作
Question / 研究问题
Research / 深度研究
Knowledge / 长期知识
Idea / 灵感
Output / 交付物
Review / 复盘分析
Source / 手工来源
Quick Capture / 不确定
```

如果 Vault 里有多个 `Topics/<topic>/`，模板会自动读取真实 Topic 列表并让你选择；如果只有一个 Topic，则自动使用它。

接着只询问会影响语义或路由的必要字段，然后：

1. 生成 Stable ID。
2. 写入 Auto Router 兼容 Frontmatter。
3. 使用标题重命名当前笔记。
4. 不决定最终路径。
5. 后续交给 Auto Router `scan → fix → doctor` 归位。

## 3. 与 Auto Router V1 的对象映射

### Content

支持：

```yaml
type: content
status: draft | published
platform: general | blog | wechat | internal
```

草稿支持 `general / blog / wechat / internal`；`published` 只允许：

- `wechat` → `outputs/content/published/公众号/`
- `xiaohongshu` → `outputs/content/published/小红书/`
- `channels` → `outputs/content/published/视频号/`

草稿统一进入 `outputs/content/`，`platform` 只是保留内容目标平台语义。

### Question

```yaml
type: question
status: backlog | to-research | answered | parked
```

对应你现有四个 Question 状态目录。

### Research

Research 支持四种类型：

```yaml
type: research
research_type: survey | eval | experiment | paper
```

分别进入 `research/surveys/`、`research/evals/`、`research/experiments/`、
`research/papers/`。可附加 `sub_area` 标记子领域（compute / training /
inference / mlops / storage-network / cost / foundation）。

### Knowledge

```yaml
type: knowledge
```

只属于 Topic Knowledge。可附加 `sub_area` 归入 `knowledge/<sub_area>/`。
模板不会写 `scope: core`、`promotion_approved` 或 `core_kind`，因此不会触发 Core 晋升。

### Output

```yaml
type: output
artifact_type: report | design-doc | memo | article | slides | weekly | qa | visualization
status: draft | final
knowledge_writeback: pending
```

分别进入 `outputs/reports/`、`outputs/design-docs/`、`outputs/memos/`、
`outputs/articles/`、`outputs/slides/`、`outputs/weekly/`、`outputs/qa/`、
`outputs/visualizations/`。

### Idea

```yaml
type: raw
inbox_type: idea
```

进入 `raw/inbox/ideas/`。

### Review

支持：

```text
incident（故障复盘）
project（项目复盘）
monthly（月度回顾）
```

对应 `research/reviews/incident/`、`research/reviews/project/`、
`research/reviews/monthly/`。

### Source

支持：

```text
article
community
github
official-doc
paper
product
report
video
```

创建时可以选择：

- 直接归入对应 Source 分类；
- 先设置 `status: to-read`，进入 `sources/to-read/`。

### Quick Capture

你不想分类时使用：

```yaml
type: raw
inbox_type: scratch
routing_status: needs-classification
routing_confidence: 0
```

它会进入 `raw/inbox/scratch/`，以后让 Agent 重新判断语义。

## 4. Stable ID

不同对象前缀：

```text
Content       CNT-
Question      Q-
Research      RES-
Knowledge     KNO-
Idea          IDEA-
Output        OUT-
Review        REV-
Source        SRC-
Quick Capture CAP-
```

示例：

```text
CNT-20260813-180607123-8F2A
```

Stable ID 与文件名、路径无关。以后文件重命名或被 Auto Router 移动，ID 不变。

## 5. 推荐日常流程

### 明确知道自己要创建什么

```text
快捷键
↓
Universal New Object
↓
选择对象类型
↓
填写极少量必要信息
↓
开始写
↓
Auto Router 归位
```

例如：调研一个推理引擎选型问题 → `Research → 选型对比`；写一份方案 →
`Output → 设计文档`；写一篇技术博客 → `Content → 技术博客`。

### 只是突然想到一件事

```text
Universal New Object
↓
Quick Capture
↓
写下来
↓
以后告诉 Agent：处理一下 inbox
```

## 6. 推荐给 Agent 的后续命令

写完一批文档以后：

> 执行 AI-native Knowledge Router。先 scan，再 dry-run；没有冲突后执行 fix，最后 doctor。禁止自动 Promotion 到 Core，无法可靠判断的内容保留人工审核。

如果只是 Quick Capture：

> 处理一下当前 Topic 的 inbox。先判断 Quick Capture 的真实语义并补齐 metadata，再执行 Auto Router；低置信度内容不要猜。

## 7. 设计原则

```text
Templater = Object Factory
Agent     = Semantic Intelligence
Auto Router = File System Controller
Doctor    = System Auditor
Obsidian  = Human Interface
```

人不需要记住每一个目录。

你只需要决定：**我现在正在创建什么？**
