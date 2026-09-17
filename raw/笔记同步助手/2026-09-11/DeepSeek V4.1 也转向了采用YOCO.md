---
author: 董力
source: AI整理 - 小红书
url: https://www.xiaohongshu.com/discovery/item/6aa265ec0000000011038b2e?app_platform=ios&app_version=9.45&share_from_user_hidden=true&xsec_source=app_share&type=normal&xsec_token=CBw_ncjC4P9_QrTg6h1ezTqZIvdJ1iCIVfWk5Bp3VmVpQ=&author_share=1&xhsshare=WeixinSession&shareRedId=N0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8&apptime=1789058953&share_id=8f5a99a2f72e45dd9cf773664c46ef41&track_code=AJJkBQENA83&xstag=1
saved: 2026-09-11 00:50:10
tags:
  - 笔记同步助手
id: 5afc8238-80ba-4543-beb1-a5812b159e16
---

# DeepSeek V4.1 也转向了采用YOCO

![[Assets/154d4a201e01b4cc8be7d86f2326c817_MD5.jpg|Image]]![[Assets/c93524b8e75b01cc29a033a6aa01e463_MD5.jpg|Image]]

DeepSeek V4.1 Flash 也转向了采用YOCO (You Only Cache Once; https://arxiv.org/abs/2405.05254) 作为模型架构的灵魂，继承了YOCO 在Prefill 和KV Cache 上的数量级优势。我们的判断是领域已经进入了模型架构创新的下半场，大家会从component创新走向layout创新（比如YOCO从逻辑上拆开了Prefill和Decode）。对于想尝试YOCO的团队，我们提供了全家桶帮助大家一步到位：  
Universal YOCO: https://arxiv.org/abs/2604.01220 (Looped版本YOCO)  
YOCO-Sparse: https://arxiv.org/abs/2606.06467 (YOCO + Sparse Attention)

---

### 评论

-   **A**: 挺好，消除信息差了\[棒R\] 大家别再雕花 linear + sparse 的结构了。
    -   **B**: 雕花太考验技术了\[啤酒R\]\[啤酒R\]
-   **C**: 梁子又成梁圣了\[捂嘴笑R\]\[捂嘴笑R\]
    -   **B**: \[笑哭R\]\[笑哭R\]
-   **D**: 太厉害了，架构，算法，数据各个层面都是
    -   **B**: 全栈了\[飞吻R\]\[飞吻R\]
-   **E**: @点点yoco 会提升缓存命中吗
    -   **F**: ai回复已生成
-   **G**: 严肃学习！🫡
    -   **B**: \[啤酒R\]\[啤酒R\]

AI整理设置可以[点此调整](https://my.bijitongbu.site/settings)

---

内容效果不满意？[点此反馈](https://feedback.notebooksyncer.com/feedback/a4294947-2d87-4755-bbc9-f661ea3e3d75?u=https%3A%2F%2Fwww.xiaohongshu.com%2Fdiscovery%2Fitem%2F6aa265ec0000000011038b2e%3Fapp_platform%3Dios%26app_version%3D9.45%26share_from_user_hidden%3Dtrue%26xsec_source%3Dapp_share%26type%3Dnormal%26xsec_token%3DCBw_ncjC4P9_QrTg6h1ezTqZIvdJ1iCIVfWk5Bp3VmVpQ%3D%26author_share%3D1%26xhsshare%3DWeixinSession%26shareRedId%3DN0ozRUVLOTs2NzUyOTgwNjc1OTk2Szk8%26apptime%3D1789058953%26share_id%3D8f5a99a2f72e45dd9cf773664c46ef41%26track_code%3DAJJkBQENA83%26xstag%3D1&s=vtoa)