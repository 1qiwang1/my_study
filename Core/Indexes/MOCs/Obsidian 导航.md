---
类型: MOC
主题: Obsidian
---

# 🧭 Obsidian 专题导航

> Obsidian 知识体系、实用插件、配置教程与工作流索引。

---

## 📌 核心知识笔记
```dataview
TABLE 领域, 创建日期
FROM "Core/Concepts/Obsidian"
SORT file.ctime DESC
```

## 📚 参考资料
```dataview
TABLE 资料类型, 来源, 阅读状态
FROM "Topics/self-media/sources"
WHERE contains(主题, "Obsidian") or contains(file.tags, "#Obsidian")
```

## 💡 相关内容项目
```dataview
TABLE 状态, 平台, 创建日期
FROM "Topics/self-media/research/content-projects"
WHERE contains(主题, "Obsidian")
```
