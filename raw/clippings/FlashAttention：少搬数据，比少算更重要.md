---
title: "FlashAttention：少搬数据，比少算更重要"
source: "https://www.xiaohongshu.com/explore/6a872c11000000003b016f65?xsec_token=CBUPQzk-37IQ4xnxBxox77rgTKc2lDuhFV3FU5d8wvcSI=&xsec_source=app_share"
author:
  - "[[Rain.]]"
published: 2026-08-22
created: 2026-08-22
description: "FlashAttention 把问题放在 Attention 公式之外：数据该怎样穿过 GPU 的内存层级。 	 标准实现依次计算 S=QKᵀ、P=softmax(S)、O=PV。短短三步会启动多个 kernel，并把 S、P 两个 N×N 矩阵写入 HBM，再读回做 softmax、dropout 和下一次矩阵乘。A100 的片上 SRAM 估计带宽约 19 TB/s，HBM 只有 1.5–2.0 TB/s。算力等待数据时，墙钟时间由搬运主导。 	 FlashAttention 将 Q、K、V 切成能放进 SRAM 的小块，在片上连续完成 QKᵀ→mask→softmax→dropout→PV，完整注意力矩阵不再落入 HBM。难点来自 softmax 的全行归一化：后续 key 可能带来更大的分数，已经算好的结果必须随之修正。 	 它为每行维护最大值 m、指数和 ℓ 与部分输出 O。新块到来后，先取 m′=max(m,m̂)，再将旧、新两部分按 exp(m−m′) 与 exp(m̂−m′) 缩放，更新 ℓ 和 O。这个 online softmax 只是改变求值顺序，最终结果与标准 Attention 完全一致。 	 反向传播更见功力。前向只保存 O、m、ℓ 和随机数状态；反向在 SRAM 中重算 S、P，并利用 Dᵢ=PᵢᵀdPᵢ=dOᵢᵀOᵢ 计算 softmax 梯度。多出的计算换走了 N×N 中间量的读写。 	 论文微基准中，FlashAttention 的计算量从 66.6 增至 75.2 GFLOPs，HBM 读写却从 40.3 GB 降到 4.4 GB，时间由 41.7 ms 缩至 7.3 ms。它仍有 O(N²d) 计算，额外显存则降到 O(N)；更长上下文由此成为可实践的选择。 	 这篇论文留下了一条很硬的经验：优化模型，既要看算了多少，也要看数据走了多远。 	 #FlashAttention #大模型 #论文精读 #cuda"
tags:
  - "clippings"
ingested: true
---
- [RED](https://www.xiaohongshu.com/red_video)
- [直播](https://www.xiaohongshu.com/livelist?channel_id=0&channel_type=web_live_list)
- [发布](https://creator.xiaohongshu.com/publish/publish?source=official)

更多

关于我们

![FlashAttention：少搬数据，比少算更重要](https://sns-webpic-qc.xhscdn.com/202608222306/c489938bf3b61e610a7dd14553e9daca/1040g0083243mav9q0o6g5q3m6ugnhcs0128cvlo!nd_dft_wlteh_webp_3)


![[Pasted image 20260822231058.png]]


![[Pasted image 20260822231112.png]]


![[Pasted image 20260822231124.png]]

![[Pasted image 20260822231135.png]]

![[Pasted image 20260822231143.png]]
[Rain.](https://www.xiaohongshu.com/user/profile/687637a1000000001e00b380?channel_type=web_note_detail_r10&parent_page_channel_type=web_profile_board&xsec_token=ABiZ2z88sWysSNeynXFy_Ln8ZpQHP64Dl1GsYl9OgLokU=&xsec_source=pc_user)

FlashAttention 把问题放在 Attention 公式之外：数据该怎样穿过 GPU 的内存层级。 标准实现依次计算 S=QKᵀ、P=softmax(S)、O=PV。短短三步会启动多个 kernel，并把 S、P 两个 N×N 矩阵写入 HBM，再读回做 softmax、dropout 和下一次矩阵乘。A100 的片上 SRAM 估计带宽约 19 TB/s，HBM 只有 1.5–2.0 TB/s。算力等待数据时，墙钟时间由搬运主导。 FlashAttention 将 Q、K、V 切成能放进 SRAM 的小块，在片上连续完成 QKᵀ→mask→softmax→dropout→PV，完整注意力矩阵不再落入 HBM。难点来自 softmax 的全行归一化：后续 key 可能带来更大的分数，已经算好的结果必须随之修正。 它为每行维护最大值 m、指数和 ℓ 与部分输出 O。新块到来后，先取 m′=max(m,m̂)，再将旧、新两部分按 exp(m−m′) 与 exp(m̂−m′) 缩放，更新 ℓ 和 O。这个 online softmax 只是改变求值顺序，最终结果与标准 Attention 完全一致。 反向传播更见功力。前向只保存 O、m、ℓ 和随机数状态；反向在 SRAM 中重算 S、P，并利用 Dᵢ=PᵢᵀdPᵢ=dOᵢᵀOᵢ 计算 softmax 梯度。多出的计算换走了 N×N 中间量的读写。 论文微基准中，FlashAttention 的计算量从 66.6 增至 75.2 GFLOPs，HBM 读写却从 40.3 GB 降到 4.4 GB，时间由 41.7 ms 缩至 7.3 ms。它仍有 O(N²d) 计算，额外显存则降到 O(N)；更长上下文由此成为可实践的选择。 这篇论文留下了一条很硬的经验：优化模型，既要看算了多少，也要看数据走了多远。 [#FlashAttention](https://www.xiaohongshu.com/search_result?keyword=FlashAttention&type=54&source=web_note_detail_r10) [#大模型](https://www.xiaohongshu.com/search_result?keyword=%25E5%25A4%25A7%25E6%25A8%25A1%25E5%259E%258B&type=54&source=web_note_detail_r10) [#论文精读](https://www.xiaohongshu.com/search_result?keyword=%25E8%25AE%25BA%25E6%2596%2587%25E7%25B2%25BE%25E8%25AF%25BB&type=54&source=web_note_detail_r10) [#cuda](https://www.xiaohongshu.com/search_result?keyword=cuda&type=54&source=web_note_detail_r10)

加载中