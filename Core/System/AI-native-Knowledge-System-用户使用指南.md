# AI-native Knowledge System — 用户使用指南

> 版本：2026-08-29（AI Infra 版）  
> 适用：当前最新版 AI-native Knowledge System + Web Clipper + Universal New Object Templater + Auto Router

## 先看结论：你以后不用“管理文件夹”了

这套系统的玩法可以压缩成一句话：

> **你负责输入、判断和产出；AI 负责理解；Router 负责归位；Doctor 负责检查。**

你日常真正需要记住的，不再是路径，而是四个动作：

```text
外部资料 → Web Clipper
自己创建 → Universal New Object
不想分类 → Quick Capture
想整理 → Auto Router / Agent
```

---

# 一、整套系统由什么组成

六个角色：

1. **Obsidian**：你的界面，读写搜索链接浏览。
2. **Web Clipper**：外部资料入口。`ai-infra` 主题的文章剪藏后直接进入：
   `Topics/ai-infra/raw/articles/`，并自动写入 `type: raw`、`topic: ai-infra`、
   `source_type: article`、`compile_status: pending` 等元数据。
3. **Universal New Object Templater**：你自己创建对象的统一入口。选择对象类型后，
   只需填写少量必要信息，自动生成 Stable ID 和元数据，路径交给 Router。
4. **Agent**：理解语义——这个东西到底是 Idea、Question、Knowledge、Research、
   Output 还是 Source。
5. **Auto Router**：根据 metadata 计算唯一正确路径，只在安全条件下归位。
6. **Doctor**：给整个系统体检（乱放、无法路由、缺元数据、重复 ID、断链、孤立附件等）。

---

# 二、Core / Topics / Sidecar 到底是什么

```text
Topics  = 我正在研究、积累什么（日常 90% 的活动区域）
Core    = 跨主题长期沉淀的通用认知
Sidecar = AI 和系统为了工作而维护的可重建状态
```

当前主主题：

```text
Topics/ai-infra/
├── raw/           原始材料（articles / papers / inbox / assets）
├── sources/       外部来源 source notes
├── knowledge/     综合知识（按子领域）
├── questions/     问题（backlog / to-research / answered / parked）
├── research/      调研、选型、实验、论文精读、复盘
└── outputs/       报告、设计文档、文章、分享、周报、QA、健康报告
```

子领域（`sub_area`）：`compute`（算力集群）、`training`（训练系统）、
`inference`（推理系统）、`mlops`（平台工具链）、`storage-network`（存储网络）、
`cost`（成本容量）、`foundation`（GPU/CUDA/互联底层机制）。

Core 前期不用主动整理；只有知识被多个 Topic 反复使用、足够通用、稳定、证据可靠，
才考虑晋升到 Core。Router 默认不会自动把东西丢进 Core，这是故意的。

`Topics/self-media/` 保留为归档主题，以后做图文并茂文档时可复用其素材。

---

# 三、三个输入通道

## 1. Codex 工作（主输入）

Codex 会话的结论不要留在聊天记录里。做完一件事后对 Agent 说：

> 沉淀这次工作到知识库。

Agent 会按类型归档：调研/选型 → research；方案/设计 → output（design-doc）；
实验结论 → research（experiment）+ 回写 knowledge；稳定结论 → knowledge。
AI 产出的结论必须能追溯到外部 source，不能成为唯一证据来源。

## 2. Web Clipper（博客 / 文档）

看到值得保存的文章直接剪藏，模板选 `AI-native KS · AI Infra · Raw Article`，
进入 `Topics/ai-infra/raw/articles/`。不要剪藏时急着总结。

## 3. 论文 PDF

PDF 放入 `Topics/ai-infra/raw/assets/pdf/`，随后让 Agent 建 paper 类型的
source 或 research（论文精读）笔记。

不想分类的随手记录走 Quick Capture，进入 `raw/inbox/scratch/`，以后让 Agent 处理。

---

# 四、输出层与回流闭环

你产出的结论性文档/报告，形式不限：

```text
report      结论性报告
design-doc  方案 / RFC
memo        备忘
article     技术文章
slides      分享材料
weekly      周报
```

用 Universal New Object 选 `Output`，选择类型后自动写入
`knowledge_writeback: pending`。输出不是终点：

```text
外部输入 → raw → source → knowledge
                                 ↓
              question → research → output（报告 / 文档 / 文章）
                                 ↓
              durable findings 回写 knowledge ← 成为下一次调研的输入
```

Output 中稳定、可复用、证据充分的洞见，必须显式回写 Knowledge，而不是整篇复制。

---

# 五、常见问题怎么处理

## 看到一个复杂问题

Universal New Object → `Question`。状态：`backlog`（待处理）→ `to-research`
（值得认真研究）→ `answered`（已解答）→ `parked`（暂缓）。目录只是状态的投影，
改 metadata 就行，不用搬文件。

## 想认真研究一个问题

告诉 Agent：

> 研究这个问题。优先使用系统里已有的 Knowledge 和 Sources，证据不足时再扩展研究。

Research 应该区分事实与推断、保留反例、写清不确定性、提出开放问题。

## 新资料积累了一些

告诉 Agent：

> 编译一下 ai-infra 里 compile_status: pending 的新资料。

Agent 按 `raw → source → knowledge → indexes` 增量编译，避免重复概念。

## 想写文章 / 图文文档

Universal New Object → `Content`，平台选 `blog`（技术博客）、`wechat`、
`internal`（内部文档）或 `general`。图解素材放在 `raw/assets/images/`，
正文里用 Obsidian 的嵌入图片语法引用图解。

## 想复盘

Universal New Object → `Review`：`incident`（故障复盘）、`project`（项目复盘）、
`monthly`（月度回顾）。复盘中的改进项要带验证方式，长期结论回写 Knowledge（runbook）。

---

# 六、最常用的指令

1. > 处理一下 ai-infra inbox。
2. > 编译一下 ai-infra 里新的 Raw。
3. > 研究这个问题，优先使用已有 Knowledge 和 Sources。
4. > 基于这个 Research 写一份报告 / 设计文档。
5. > 把这次 Output 里稳定的新洞见写回 Knowledge。
6. > 整理一下 Knowledge System，按 Auto Router 规范执行。
7. > 只检查，不修改，跑 scan 和 doctor。

不需要记 Python 命令，让 Agent 执行即可。

---

# 七、日常节奏

- **每天**：好资料 → Web Clipper；自己写 → Universal New Object；突发想法 → Quick Capture。
- **每几天**：Inbox 有内容时 → 处理 inbox。
- **每周**：编译新增 Raw；看看有没有值得继续研究的问题；周报用 `Output → weekly`。
- **每两周/每月**：跑一遍整理 + Doctor 检查。

---

# 八、这套系统不是什么

不是收藏夹、稍后读工具、复杂文件夹体系或标签管理法。它是：

> **一个可以被 AI 持续维护、被规则约束、被人类长期使用的外部认知系统。**

最后记住五个角色：

```text
Obsidian              = 你的界面
Templater / Web Clipper = 输入入口
Agent                 = 语义理解
Auto Router           = 文件系统控制器
Doctor                = 系统审计员
```

而你负责：什么值得进入系统、什么值得相信、什么值得继续研究、什么值得发布、什么最终值得成为长期认知。


<!-- DOCS-SYNC:USER-GUIDE:START -->
## 当前系统状态（Docs Sync 自动维护）

> 这一小节由系统根据当前 Vault 自动生成。它只同步会影响你实际使用方式的公开事实；正文其他部分仍由人维护。

- Public fingerprint: `34dcc7ef0b8b283df3f1d534c7eb3751daf8d689aecc7b53199f822aec1f0795`
- 当前 Topics：ai-infra, demo, self-media
- Auto Router：已检测到
- Universal New Object：已检测到
- Docs Sync：已检测到

### 当前可自动归位的主要对象
- `raw + source_type=article` → `Topics/{topic}/raw/articles`
- `raw + source_type=paper` → `Topics/{topic}/raw/papers`
- `raw + inbox_type=idea` → `Topics/{topic}/raw/inbox/ideas`
- `raw + inbox_type=link` → `Topics/{topic}/raw/inbox/links`
- `raw + inbox_type=scratch` → `Topics/{topic}/raw/inbox/scratch`
- `raw + status=to-organize` → `Topics/{topic}/raw/inbox/to-organize`
- `source + status=to-read` → `Topics/{topic}/sources/to-read`
- `source + source_type=article` → `Topics/{topic}/sources/articles`
- `source + source_type=community` → `Topics/{topic}/sources/community`
- `source + source_type=github` → `Topics/{topic}/sources/github`
- `source + source_type=official-doc` → `Topics/{topic}/sources/official-docs`
- `source + source_type=paper` → `Topics/{topic}/sources/papers`
- `source + source_type=product` → `Topics/{topic}/sources/product`
- `source + source_type=report` → `Topics/{topic}/sources/reports`
- `source + source_type=video` → `Topics/{topic}/sources/videos`
- `knowledge + sub_area=compute` → `Topics/{topic}/knowledge/compute`
- `knowledge + sub_area=training` → `Topics/{topic}/knowledge/training`
- `knowledge + sub_area=inference` → `Topics/{topic}/knowledge/inference`
- `knowledge + sub_area=mlops` → `Topics/{topic}/knowledge/mlops`
- `knowledge + sub_area=storage-network` → `Topics/{topic}/knowledge/storage-network`
- `knowledge + sub_area=cost` → `Topics/{topic}/knowledge/cost`
- `knowledge + sub_area=foundation` → `Topics/{topic}/knowledge/foundation`
- `type=knowledge` → `Topics/{topic}/knowledge`
- `question + status=backlog` → `Topics/{topic}/questions/backlog`
- `question + status=to-research` → `Topics/{topic}/questions/to-research`
- `question + status=answered` → `Topics/{topic}/questions/answered`
- `question + status=parked` → `Topics/{topic}/questions/parked`
- `research + research_type=survey` → `Topics/{topic}/research/surveys`
- `research + research_type=eval` → `Topics/{topic}/research/evals`
- `research + research_type=experiment` → `Topics/{topic}/research/experiments`
- `research + research_type=paper` → `Topics/{topic}/research/papers`
- `review + review_type=incident` → `Topics/{topic}/research/reviews/incident`
- `review + review_type=project` → `Topics/{topic}/research/reviews/project`
- `review + review_type=monthly` → `Topics/{topic}/research/reviews/monthly`
- `output + artifact_type=qa` → `Topics/{topic}/outputs/qa`
- `output + artifact_type=health` → `Topics/{topic}/outputs/health`
- `output + artifact_type=report` → `Topics/{topic}/outputs/reports`
- `output + artifact_type=visualization` → `Topics/{topic}/outputs/visualizations`
- `output + artifact_type=design-doc` → `Topics/{topic}/outputs/design-docs`
- `output + artifact_type=article` → `Topics/{topic}/outputs/articles`
- `output + artifact_type=slides` → `Topics/{topic}/outputs/slides`
- `output + artifact_type=weekly` → `Topics/{topic}/outputs/weekly`
- `output + artifact_type=memo` → `Topics/{topic}/outputs/memos`
- `output + artifact_type=content` → `Topics/{topic}/outputs/content`
- `output + artifact_type=content + platform=wechat + status=final` → `Topics/{topic}/outputs/content/published/公众号`
- `output + artifact_type=content + platform=xiaohongshu + status=final` → `Topics/{topic}/outputs/content/published/小红书`
- `output + artifact_type=content + platform=channels + status=final` → `Topics/{topic}/outputs/content/published/视频号`
- `content + status=draft` → `Topics/{topic}/outputs/content`
- `content + platform=wechat + status=published` → `Topics/{topic}/outputs/content/published/公众号`
- `content + platform=xiaohongshu + status=published` → `Topics/{topic}/outputs/content/published/小红书`
- `content + platform=channels + status=published` → `Topics/{topic}/outputs/content/published/视频号`

### 当前模板入口

- Concept.md, Entity.md, Health Report.md, Output.md, QA.md, Question.md, Research.md, Source.md, Universal New Object, ai-infra, self-media, web-clipper

> 如果这一节和正文中的旧示例冲突，以这一节和实际 Routing Rules 为准。
<!-- DOCS-SYNC:USER-GUIDE:END -->
