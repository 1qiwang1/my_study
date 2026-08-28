# 工作流：导入 Source

## 输入

与某个 Topic 有关的 source artifact、URL、网页剪藏、论文、数据集、repository snapshot、图片或其他证据对象。

## 流程

1. 确定 owning Topic。
2. 本地 artifact 放入该 Topic 的 `raw/`，不要重写其证据内容。
3. 使用稳定标识符、URL、标题/作者/日期、hash 或其他合适 fingerprint 检查该 source 是否已存在。
4. 使用 source schema，在 Topic 的 `sources/` 中创建或更新 `source` note。
5. 只总结来源真正支持的内容，并记录局限与不确定性。
6. 提取重要 claim，并保留足够的位置/上下文信息，使其可以追溯回 source。
7. 在相关时，把 source note 链接到已有 Topic / Core knowledge。
8. 新发现的问题应创建 research question，而不是静默编造答案。
9. 更新 Topic source index。
10. 不要仅因为一个 source 已被 ingest 就将它晋升到 Core。

## 完成标准

Source 可重新定位、可追溯到证据、可从 index 找到，并与相关 knowledge 建立链接，同时没有制造重复 canonical note。
