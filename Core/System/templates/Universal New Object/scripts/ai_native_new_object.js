const OBJECT_SPECS = {
  content: { label: 'Content / 图文内容', prefix: 'CNT', type: 'content', reason: 'Universal New Object / Content' },
  question: { label: 'Question / 研究问题', prefix: 'Q', type: 'question', reason: 'Universal New Object / Question' },
  research: { label: 'Research / 深度研究', prefix: 'RES', type: 'research', reason: 'Universal New Object / Research' },
  knowledge: { label: 'Knowledge / 长期知识', prefix: 'KNO', type: 'knowledge', reason: 'Universal New Object / Knowledge' },
  idea: { label: 'Idea / 灵感', prefix: 'IDEA', type: 'raw', reason: 'Universal New Object / Idea' },
  output: { label: 'Output / 交付物', prefix: 'OUT', type: 'output', reason: 'Universal New Object / Output' },
  review: { label: 'Review / 复盘分析', prefix: 'REV', type: 'review', reason: 'Universal New Object / Review' },
  source: { label: 'Source / 手工来源', prefix: 'SRC', type: 'source', reason: 'Universal New Object / Source' },
  'quick-capture': { label: 'Quick Capture / 不确定', prefix: 'CAP', type: 'raw', reason: 'Quick Capture，等待 Agent 语义分类' },
};

const CONTENT_PLATFORMS = [
  ['通用 / 未定', 'general'],
  ['技术博客', 'blog'],
  ['微信公众号', 'wechat'],
  ['内部文档', 'internal'],
];

const QUESTION_STATUSES = [
  ['Backlog / 待处理', 'backlog'],
  ['To Research / 待研究', 'to-research'],
  ['Answered / 已解答', 'answered'],
  ['Parked / 暂缓', 'parked'],
];

const RESEARCH_TYPES = [
  ['技术调研', 'survey'],
  ['选型对比', 'eval'],
  ['实验记录', 'experiment'],
  ['论文精读', 'paper'],
];

const REVIEW_TYPES = [
  ['故障复盘', 'incident'],
  ['项目复盘', 'project'],
  ['月度回顾', 'monthly'],
];

const SOURCE_TYPES = [
  ['文章', 'article'],
  ['社区', 'community'],
  ['GitHub', 'github'],
  ['官方文档', 'official-doc'],
  ['论文', 'paper'],
  ['产品', 'product'],
  ['报告', 'report'],
  ['视频', 'video'],
];

const OUTPUT_ARTIFACT_TYPES = [
  ['结论性报告', 'report'],
  ['设计文档 / RFC', 'design-doc'],
  ['备忘', 'memo'],
  ['技术文章', 'article'],
  ['分享材料', 'slides'],
  ['周报', 'weekly'],
  ['QA', 'qa'],
  ['可视化', 'visualization'],
];

const SUB_AREAS = [
  ['通用（跨子领域）', ''],
  ['算力与集群', 'compute'],
  ['训练系统', 'training'],
  ['推理系统', 'inference'],
  ['平台与工具链 / MLOps', 'mlops'],
  ['存储与网络', 'storage-network'],
  ['成本与容量', 'cost'],
  ['GPU / CUDA / 互联等底层机制', 'foundation'],
];

function pad(value, width = 2) {
  return String(value).padStart(width, '0');
}

function formatDate(date) {
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function formatDateTime(date) {
  return `${formatDate(date)} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function generateStableId(prefix, now = new Date(), random = Math.random) {
  const stamp = [
    now.getFullYear(),
    pad(now.getMonth() + 1),
    pad(now.getDate()),
    '-',
    pad(now.getHours()),
    pad(now.getMinutes()),
    pad(now.getSeconds()),
    pad(now.getMilliseconds(), 3),
  ].join('');
  const n = Math.max(0, Math.min(0.999999999, Number(random())));
  const suffix = Math.floor(n * 0x10000).toString(16).toUpperCase().padStart(4, '0');
  return `${prefix}-${stamp}-${suffix}`;
}

function yamlQuote(value) {
  const escaped = String(value)
    .replace(/\\/g, '\\\\')
    .replace(/"/g, '\\"')
    .replace(/\r/g, '\\r')
    .replace(/\n/g, '\\n');
  return `"${escaped}"`;
}

function yamlValue(value) {
  if (value === null) return 'null';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  return yamlQuote(value);
}

function sanitizeTitle(value) {
  return String(value || '')
    .trim()
    .replace(/[\\/:*?"<>|]+/g, '-')
    .replace(/\s+/g, ' ')
    .replace(/-+/g, '-')
    .replace(/^[-. ]+|[-. ]+$/g, '')
    .slice(0, 120);
}

function listTopicNames(topicsFolder) {
  if (!topicsFolder || !Array.isArray(topicsFolder.children)) return [];
  return topicsFolder.children
    .filter((child) => Array.isArray(child.children))
    .map((child) => child.name)
    .filter((name) => name && !name.startsWith('_') && !name.startsWith('.'))
    .sort((a, b) => a.localeCompare(b));
}

function assertOneOf(value, allowed, field) {
  if (!allowed.includes(value)) {
    throw new Error(`${field} 不支持: ${value}`);
  }
}

function buildMetadata(input) {
  const { kind, topic, title } = input;
  const spec = OBJECT_SPECS[kind];
  if (!spec) throw new Error(`未知对象类型: ${kind}`);
  if (!topic) throw new Error('topic 不能为空');
  if (!title) throw new Error('title 不能为空');

  const now = input.now || new Date();
  const random = input.random || Math.random;
  const meta = {
    id: generateStableId(spec.prefix, now, random),
    type: spec.type,
    topic,
    owner: `topic:${topic}`,
    title,
  };

  if (kind === 'content') {
    const status = input.status || 'draft';
    assertOneOf(status, ['draft', 'published'], 'content.status');
    if (status === 'published') {
      assertOneOf(input.platform, ['wechat', 'xiaohongshu', 'channels'], 'content.platform');
    } else if (input.platform) {
      assertOneOf(input.platform, ['general', 'blog', 'wechat', 'internal', 'xiaohongshu', 'channels'], 'content.platform');
    }
    meta.status = status;
    if (input.platform) meta.platform = input.platform;
    if (status === 'published') meta.published_at = input.published_at || formatDate(now);
    if (input.sub_area) meta.sub_area = input.sub_area;
  }

  if (kind === 'question') {
    const status = input.status || 'backlog';
    assertOneOf(status, QUESTION_STATUSES.map((x) => x[1]), 'question.status');
    meta.status = status;
  }

  if (kind === 'research') {
    assertOneOf(input.research_type, RESEARCH_TYPES.map((x) => x[1]), 'research.research_type');
    meta.research_type = input.research_type;
    if (input.sub_area) meta.sub_area = input.sub_area;
  }

  if (kind === 'knowledge') {
    if (input.sub_area) meta.sub_area = input.sub_area;
  }

  if (kind === 'output') {
    assertOneOf(input.artifact_type, OUTPUT_ARTIFACT_TYPES.map((x) => x[1]), 'output.artifact_type');
    meta.artifact_type = input.artifact_type;
    meta.status = input.status || 'draft';
    meta.knowledge_writeback = 'pending';
    if (input.sub_area) meta.sub_area = input.sub_area;
  }

  if (kind === 'idea') {
    meta.inbox_type = 'idea';
  }

  if (kind === 'review') {
    assertOneOf(input.review_type, REVIEW_TYPES.map((x) => x[1]), 'review.review_type');
    meta.review_type = input.review_type;
  }

  if (kind === 'source') {
    assertOneOf(input.source_type, SOURCE_TYPES.map((x) => x[1]), 'source.source_type');
    meta.source_type = input.source_type;
    if (input.source_status === 'to-read') meta.status = 'to-read';
    if (input.source_title) meta.source_title = input.source_title;
    if (input.url) meta.url = input.url;
    if (input.authors) meta.authors = input.authors;
    if (input.published) meta.published = input.published;
  }

  if (kind === 'quick-capture') {
    meta.inbox_type = 'scratch';
    meta.routing_status = 'needs-classification';
  }

  meta.created_at = formatDateTime(now);
  meta.updated_at = formatDateTime(now);
  meta.routing_confidence = kind === 'quick-capture' ? 0.0 : 1.0;
  meta.routing_reason = spec.reason;
  return meta;
}

function renderFrontmatter(meta) {
  const lines = ['---'];
  for (const [key, value] of Object.entries(meta)) {
    if (value === undefined || value === '') continue;
    lines.push(`${key}: ${yamlValue(value)}`);
  }
  lines.push('---');
  return lines.join('\n');
}

function bodyFor(kind, meta) {
  const title = meta.title;
  switch (kind) {
    case 'content': {
      if (meta.platform === 'general') {
        return `# ${title}

## 核心内容


## 素材与证据引用
- 关联知识卡片：
- 事实来源：
- 图解 / 配图：

## 发布记录
`;
      } else if (meta.platform === 'blog') {
        return `# ${title}

## 核心主张


## 技术正文


## 图解 / 配图占位
- ［配图 1｜说明］
- ［配图 2｜说明］

## 素材与证据引用
- 关联知识卡片：
- 事实来源：

## 发布检查
- [ ] 结论可追溯到 sources
- [ ] 图解已放入 raw/assets/images
`;
      } else if (meta.platform === 'wechat') {
        return `# ${title}

## 0. 核心主张与反直觉脊梁
- **核心主张**：
- **反直觉脊梁**：
- **读者 First Step**：

---

## 1. 微信公众号正文
> 结构提示：段落 2–4 行短段落，动词小标题，金句加粗。

### 候选标题（8选1，wechat-title-generator）
1. 
2. 

### 正文内容


---

## 2. 配图与发布检查
- [ ] 移动端短段落与动词小标题到位
- [ ] 标题 8 选 1 已定（硬约束：无引号/冒号/破折号）
- [ ] 已过 humanizer 去 AI 味
- [ ] mp-draft-push 推送至草稿箱
`;
      } else if (meta.platform === 'internal') {
        return `# ${title}

## 背景


## 内容


## 相关链接


## 分发记录
`;
      } else if (meta.platform === 'xiaohongshu') {
        return `# ${title}

## 0. 核心定位与关键词
- **受众人群**：
- **三层关键词矩阵**：核心词 / 场景词 / 长尾词

---

## 1. 笔记内容规划
- **封面标题 Hook（强冲突）**：
- **正文（CES 互动引导，赞1/藏1/评4/转4/关8）**：

### 笔记正文


---

## 2. 话题与发布检查
- **话题标签 Tags**：#
- **发布时点**：
- **黄金 3 小时互动话术**：
- [ ] 标注「AI 辅助创作」且人工改写 ≥30%
`;
      } else if (meta.platform === 'channels') {
        return `# ${title}

## 0. 视频定位与钩子
- **前 3 秒黄金钩子**：
- **核心痛点**：

---

## 1. 分镜与口播成稿
| 镜头/画面 | 景别/时长 | 口播文案 |
|---|---|---|
| 01 开篇冲突 | 特写 / 3s | |
| 02 展开论证 | 中景 / 15s | |
| 03 解决方案 | 特写 / 10s | |
| 04 引导关注 | 全景 / 5s | |

---

## 2. 发布文案与标签
- **视频描述**：
- **话题标签**：#
`;
      }
      return `# ${title}\n\n## 核心目标\n\n\n## 正文\n\n\n## 素材 / 证据\n\n\n## 发布记录\n`;
    }
    case 'question':
      return `# ${title}\n\n## 问题\n\n${title}\n\n## 为什么值得研究\n\n\n## 已知背景\n\n\n## 下一步\n`;
    case 'research':
      if (meta.research_type === 'eval') {
        return `# ${title}\n\n## 需求与约束\n\n\n## 候选方案\n\n\n## 评估维度\n\n\n## 对比与证据\n\n\n## 决策与理由\n\n\n## 回看节点\n\n\n## 不确定性\n`;
      }
      if (meta.research_type === 'experiment') {
        return `# ${title}\n\n## 假设\n\n\n## 环境与配置\n\n\n## 方法与步骤\n\n\n## 结果\n\n\n## 结论\n\n\n## 回写 Knowledge 的发现\n`;
      }
      if (meta.research_type === 'paper') {
        return `# ${title}\n\n## 论文问题\n\n\n## 方法\n\n\n## 实验\n\n\n## 局限\n\n\n## 对 AI Infra 的意义\n`;
      }
      return `# ${title}\n\n## 调研问题\n\n\n## 现状\n\n\n## 证据\n\n\n## 分析\n\n\n## 结论\n\n\n## 不确定性 / 后续问题\n`;
    case 'knowledge':
      return `# ${title}\n\n## 定义\n\n\n## 当前理解\n\n\n## 证据\n\n\n## 反例 / 争议\n\n\n## 不确定性\n\n\n## 开放问题\n\n\n## 来源\n`;
    case 'idea':
      return `# ${title}\n\n## 灵感\n\n\n## 为什么可能有价值\n\n\n## 下一步\n`;
    case 'output':
      return `# ${title}\n\n## 背景\n\n\n## 结论\n\n\n## 证据 / 分析\n\n\n## 后续动作\n\n\n## knowledge_writeback 记录\n`;
    case 'review':
      if (meta.review_type === 'incident') {
        return `# ${title}\n\n## 时间线\n\n\n## 影响\n\n\n## 根因\n\n\n## 止损动作\n\n\n## 改进项与验证\n\n\n## 回写 Knowledge（runbook）\n`;
      }
      return `# ${title}\n\n## 观察\n\n\n## 数据 / 证据\n\n\n## 判断\n\n\n## 下一步动作\n`;
    case 'source':
      return `# ${title}\n\n## 来源说明\n\n\n## 关键内容\n\n\n## 备注\n`;
    case 'quick-capture':
      return `# ${title}\n\n`;
    default:
      return `# ${title}\n`;
  }
}

function renderNote(kind, meta) {
  return `${renderFrontmatter(meta)}\n\n${bodyFor(kind, meta)}`;
}

async function choose(tp, pairs, placeholder) {
  return tp.system.suggester(
    pairs.map((x) => x[0]),
    pairs.map((x) => x[1]),
    true,
    placeholder,
  );
}

async function requiredPrompt(tp, label, defaultValue = '') {
  const value = await tp.system.prompt(label, defaultValue, true, false, true);
  if (value == null || !String(value).trim()) throw new Error(`${label} 不能为空`);
  return String(value).trim();
}

async function optionalPrompt(tp, label, defaultValue = '') {
  const value = await tp.system.prompt(label, defaultValue, false, false, true);
  return value == null ? '' : String(value).trim();
}

async function discoverTopic(tp) {
  const obsidianApp = tp.app || globalThis.app;
  if (!obsidianApp || !obsidianApp.vault) throw new Error('无法访问 Obsidian Vault');
  const topicsFolder = obsidianApp.vault.getAbstractFileByPath('Topics');
  const topics = listTopicNames(topicsFolder);
  if (!topics.length) throw new Error('Topics/ 下没有可用 Topic');
  if (topics.length === 1) return topics[0];
  return tp.system.suggester(topics, topics, true, '选择 Topic');
}

async function collectInputs(tp, kind, topic, title) {
  const input = { kind, topic, title };

  if (kind === 'content') {
    input.status = await choose(tp, [['草稿', 'draft'], ['已发布', 'published']], 'Content 状态');
    const platforms = input.status === 'published'
      ? [['微信公众号', 'wechat'], ['小红书', 'xiaohongshu'], ['视频号 / 短视频', 'channels']]
      : CONTENT_PLATFORMS;
    input.platform = await choose(tp, platforms, '发布平台');
    if (input.status === 'published') {
      input.published_at = await optionalPrompt(tp, '发布日期 YYYY-MM-DD（留空=今天）', '');
    }
    const sub = await choose(tp, SUB_AREAS, '子领域（可选）');
    if (sub) input.sub_area = sub;
  }

  if (kind === 'question') {
    input.status = await choose(tp, QUESTION_STATUSES, 'Question 状态');
  }

  if (kind === 'research') {
    input.research_type = await choose(tp, RESEARCH_TYPES, 'Research 类型');
    const sub = await choose(tp, SUB_AREAS, '子领域（可选）');
    if (sub) input.sub_area = sub;
  }

  if (kind === 'knowledge') {
    const sub = await choose(tp, SUB_AREAS, '子领域（可选）');
    if (sub) input.sub_area = sub;
  }

  if (kind === 'output') {
    input.artifact_type = await choose(tp, OUTPUT_ARTIFACT_TYPES, 'Output 类型');
    input.status = await choose(tp, [['草稿', 'draft'], ['定稿', 'final']], 'Output 状态');
    const sub = await choose(tp, SUB_AREAS, '子领域（可选）');
    if (sub) input.sub_area = sub;
  }

  if (kind === 'review') {
    input.review_type = await choose(tp, REVIEW_TYPES, 'Review 类型');
  }

  if (kind === 'source') {
    input.source_type = await choose(tp, SOURCE_TYPES, 'Source 类型');
    const queue = await choose(tp, [['直接归入来源分类', 'direct'], ['先放 To Read', 'to-read']], 'Source 处理方式');
    if (queue === 'to-read') input.source_status = 'to-read';
    input.source_title = title;
    input.url = await optionalPrompt(tp, 'URL（可留空）');
    input.authors = await optionalPrompt(tp, '作者（可留空）');
    input.published = await optionalPrompt(tp, '发布时间（可留空）');
  }

  return input;
}

async function aiNativeNewObject(tp) {
  const pairs = Object.entries(OBJECT_SPECS).map(([key, spec]) => [spec.label, key]);
  const kind = await choose(tp, pairs, 'AI-native Knowledge System · 新建对象');
  const topic = await discoverTopic(tp);
  const title = await requiredPrompt(tp, '标题');
  const input = await collectInputs(tp, kind, topic, title);
  const meta = buildMetadata(input);
  const safeTitle = sanitizeTitle(title) || meta.id;
  await tp.file.rename(safeTitle);
  return renderNote(kind, meta);
}

aiNativeNewObject.OBJECT_SPECS = OBJECT_SPECS;
aiNativeNewObject.buildMetadata = buildMetadata;
aiNativeNewObject.generateStableId = generateStableId;
aiNativeNewObject.renderNote = renderNote;
aiNativeNewObject.yamlQuote = yamlQuote;
aiNativeNewObject.listTopicNames = listTopicNames;
aiNativeNewObject.sanitizeTitle = sanitizeTitle;
aiNativeNewObject.renderFrontmatter = renderFrontmatter;
aiNativeNewObject.bodyFor = bodyFor;

module.exports = aiNativeNewObject;
