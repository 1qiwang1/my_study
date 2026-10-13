# AGENTS.md — 知识库协作约定

本文件定义 AI(Codex)在本仓库整理知识时必须遵循的规则。核心方案见 [[知识库迭代机制方案]]。

## 仓库定位

- 个人 AI Infra 学习知识库(分布式训练 / 推理 / 集合通信 / 算子 / CUDA 与 GPU 架构)
- Obsidian 笔记库,Markdown 为主,附件统一放 `Assets/`

## 目录结构

```text
my_study/
├── raw/               # 源码层(只读)
│   ├── ai-infra/      #   飞书导入的外部知识库文档
│   └── clippings/     #   网页剪藏(统一入口;frontmatter 带 ingested: true/false)
├── wiki/             # 编译层:AI 产出的知识卡片
│   ├── concepts/     #   概念卡(按模块分文件夹:通信/训练/推理/算子/CUDA与GPU/论文/基础知识)
│   ├── summaries/    #   单篇资料摘要
│   ├── MOCs/         #   主题地图
│   ├── index.md      #   总导航
│   └── .ingested.json#   摄入追踪
├── output/           # 产物层:按体裁分类
│   ├── 论文精读/     #   论文精读(命名 xxx-论文精读-日期;含 论文精读-索引.md)
│   ├── 技术报告/     #   深度分析与工程报告
│   ├── 教程指南/     #   教程/指南/课程复刻
│   ├── charts/       #   交互式 HTML 图表
│   └── images/       #   课程复刻自带插图(被 教程指南/ 以 ../images/ 引用)
└── Assets/           # 所有附件统一存放
```

## 六个操作(用户口令触发)

1. **摄入 Ingest** — 用户说"摄入 xxx":读取 raw 材料,提取核心概念 → 创建/更新概念卡和摘要 → 打标签 → 更新 MOC 与 index.md(含「待办与知识缺口」清单)→ 更新 `.ingested.json` → 给 raw 标记 `ingested: true` → 报告变更清单 → git commit。不修改 raw 原始文件,但允许新增文件。
2. **查询 Query** — 用户提问时,先看 `wiki/index.md` 和 MOC,再深入概念卡,必要时回溯 raw 原文,最后给出带双链来源的回答。
3. **归档 File Back** — 用户说"存进 wiki":把对话中的新洞察追加到对应概念卡,更新来源与 `last_reviewed`。
4. **自检 Lint** — 用户说"体检/自检":检查断链、孤立页、矛盾内容、过时信息、知识缺口,输出报告和修复建议。
5. **生成 Generate** — 用户说"生成/写一篇":基于 wiki 概念卡创作原创内容到 `output/`,附来源追溯。
6. **复习 Review** — 用户说"复习":扫描超过 30 天未更新 `last_reviewed` 的概念卡,按最久未复习排序生成清单。每次摄入/归档/生成完成后,顺带报告超过 30 天未复习的概念卡数量。

## 概念卡规范

- 模板见 `wiki/concepts/_概念卡模板.md`
- 概念卡按模块归入 `wiki/concepts/<模块>/` 子文件夹,模块与 MOC 一一对应
- 一张卡只讲一个概念,先写"一句话定义",再列核心要点
- 必须与其他概念卡建立双链,形成知识图谱
- frontmatter 必填:`title`、`tags`、`status`、`last_reviewed`、`sources`
- 来源写 raw 文件路径(如 `raw/clippings/xxx.md`、`raw/ai-infra/...`),可加原始链接
- 每个概念卡留"待深挖"区,沉淀知识缺口

## 附件规则

- 所有附件(图片、文件)一律下载/保存到项目根目录 `Assets/`
- 笔记内用 Obsidian 嵌入语法 `![[Assets/文件名]]` 引用

## 红线

- `raw/clippings/` 和 `raw/ai-infra/` 中的原始文件**只读**,不编辑不删除
- 结构性迁移(移动文件夹、改名、重构目录)必须先征得用户同意
- 不删除用户笔记;确需删除时先确认
- 每次摄入/归档完成后,报告"改了哪些文件、新建了哪些概念卡"
- 每次摄入 / File Back / Generate 完成后执行 git add + commit,提交信息说明本轮变更
- **提交的默认语义**:用户说“提交”时,默认指完成 `git add + commit` 后继续 `git push` 到当前分支对应的远程分支;只有用户明确说“仅本地提交”或“不要推送”时才停在本地 commit
- raw 只读但允许新增文件(如 output 精品文章放回 raw 再摄入)
