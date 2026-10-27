---
title: LSA 与 Multimem 寻址与同步
tags: [AI-Infra, 通信, NCCL, Device-API, CUDA]
aliases: [NCCL LSA, Load/Store Accessible, Multimem, symmetric VA, lsaFlatBase]
status: active
last_reviewed: 2026-08-23
last_verified: 2026-10-27
sources:
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/multimem__funcs.h
  - https://github.com/NVIDIA/nccl/blob/73cf112295c33aee2b895f329f592f2a9b4b0f97/src/include/nccl_device/impl/lsa_barrier__funcs.h
  - https://docs.nvidia.com/cuda/parallel-thread-execution/
  - Codex 对话：2026-08-23 LSA 与 Multimem 全流程梳理
  - 本机 NCCL 2.30.7-1 源码（~/Code/nccl）
---

# LSA 与 Multimem 寻址与同步

一句话定义:LSA 是 NCCL Device API 的节点内基础——把 LSA 域内 peer GPU 的显存映射进本地扁平 VA,device 端普通 load/store 直达 peer;Multimem 使用映射到一组设备内存位置的多映射地址(sm90+)，通过相应指令向该组存储或读取并归约；组不默认等于整机所有GPU。

## 名称与适用范围

这里的NCCL LSA指Load/Store Accessible域，不固定扩写为Local Symmetric Addressing；它与 [[wiki/concepts/论文/FlashMemory LSA 前瞻稀疏注意力]] 的Lookahead Sparse Attention不是同一概念。检索歧义见 [[wiki/MOCs/通信#术语与检索入口]]。

## 核心要点

- **LSA 域(team)**:连续 rank、各节点 GPU 数相等的 gcd 规则;`LSA_TEAM_SIZE` 可覆盖;每 rank 记 `lsaSelf/lsaSize/nLsaTeams`
- **bigSize**:每 rank 对称 VA 段大小,取所有 peer 显存最大值、4GB 对齐;`stride4G = bigSize>>32`
- **Host 建域流程**:`ncclDevrInitOnce`(算 team/bigSize)→ `ncclCommWindowRegister`/`ncclDevrWindowRegisterInGroup`(collective:注册 → intra-node allgather 交换 mem handle → `cuMemAddressReserve` 预留 `lsaSize×bigSize` 扁平 VA(`lsaFlatBase`)→ import+map 各 rank 物理段 → 填 `ncclWindow_vidmem` 入 window table)→ `ncclDevCommCreate`(`symTeamObtain` 建 multicast 组、分配资源缓冲、内联 resourceWindow)
- **Device 寻址**:`ncclSymPtr<T> = {window, offset}` 不可直接解引用;`localPtr()` 自己、`lsaPtr(peer)` LSA 域内 peer、`peerPtr(worldRank)` 世界 rank 换算、`multimemPtr(mm)` 多播地址;拿到真实地址后就是普通 ld/st
- **Multimem 原语**(`impl/multimem__funcs.h`):`multimem.ld_reduce.global.add.{f64,f32,v2/v4.f32,f16x2/bf16x2/fp8,s32,u32,u64}`(一条指令读所有 peer 并硬件求和)、`multimem.st.global.{b32,b64,v4.f32}`;**只支持 OpSum、无 int8/uint8、sm90 以下编译期 assert**
- **LSA barrier 双模式**:unicast(arrive 向每个 peer 的 inbox 写 epoch+1,wait 轮询自己的槽)vs multimem(arrive 用 `multimem.red.release.sys.add.u32` 让所有副本 +1,wait 读本地副本 ≥ epoch+nRanks);CTK<12.6 强制回落 unicast(ptxas WAR)
- **缓冲布局**:LSA barrier 资源 = `(3×nBarriers + nBarriers×nRanks)×4B`(epoch 区 + multicast inbox + unicast inbox 矩阵);资源 handle 按 128B 对齐
- **Multimem 前置**:NVLS 支持、CTK≥12.1(cuMulticast)、barrier 多播路径 CTK≥12.6、multicast 不能绑定含 sysmem 段的内存;`reqs->lsaMultimem=true` 才会建组
- **示例**:`docs/examples/06_device_api/01_allreduce_lsa`(LSA 直读归约 + LSA barrier)、`07_kernel_fusion/01/02/03/04`(rmsnorm 的 lsa/multimem/gin/hybrid 变体)

## 指令内存序与多映射地址限制

同版`lsa_barrier__funcs.h`的unicast arrive先`coop.sync()`，按order执行release fence，再relaxed写peer inbox；wait按acquire部分读取自己的inbox并在结束时协作组同步。Multimem arrive按order使用release或relaxed的`multimem.red`，wait读取本地副本，不用普通load直接读multimem地址。order=relaxed不能继续当成完整payload发布/获取保证。

PTX规定multimem地址只可由支持的`multimem.*`访问。公共helper的1/2 B store在本版受实验宏保护，不能将其中普通store分支推广为可移植用法；向量store也不是全组原子快照。2026-10-27仅核验这些指令/同步边界、pointer和barrier源码；其余历史布局/支持矩阵并非本次全量重验。具体例子、源码与限制见 [[output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议]] §5.6、§7.1。

## 图示

![[Assets/LSA-Multimem-地址模型.svg]]

*LSA 扁平地址空间、ncclSymPtr 四种映射与 Multimem 多播(自绘)*

## 与其他概念的关系

- 宿主:[[NCCL Device API]]、[[GIN 设备发起网络通信]](GIN 是跨节点对应物,window 里同时存 lsaFlatBase 与 ginWins)
- 内核使用:[[AGxLL_R 内核数据流]](bcast 落对端 L2)、[[Symmetric Memory 与 Symmetric Kernel]]
- 测试视角:[[nccl-tests D0-D4 Device API 路径]](D1/D2=LSA,D3/D4=Multimem)
- 延迟证据:[[H20 与远端 GPU GMEM 延迟]]

## 待深挖(知识缺口)

- `peerPtr` 在跨 team/rail 边界时的换算细节与限制
- Multimem 与 NVLS 组在 H20(无 NVSwitch 直连?)上的实际可达带宽
- RMA/CE 路径(ce_coll.cc、rma_ce.cc)与 LSA store 的竞争关系
