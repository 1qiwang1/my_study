---
title: GPU-Initiated Networking for NCCL
source: https://zcno7tebsuja.feishu.cn/wiki/Vy8hw80W8iiV1zkumTici8Kgn1b
tags:
  - AI-Infra
type: raw
topic: ai-infra
source_type: paper
sub_area: foundation
compile_status: compiled
routing_confidence: 1.0
routing_reason: my_study/raw 迁移
migrated_from: ai-infra/论文/GPU-Initiated Networking for NCCL.md
owner: topic:ai-infra
---
# GPU-Initiated Networking for NCCL

<figure view-type="Card"><source name="2511.15076v2.pdf" href="https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=NDNjZThiNWRlMzg1ZTc4ZTVlNWU4YWQxZjQwMDEyZTBfZWI0MzNlYTcxMjg2NGY5ZWNiMzBlZTAyMWM1MTZiMjdfSUQ6NzYzNjAwODAwMjExNTEyODUzOF8xNzg3MjQxODQ3OjE3ODcyNDU0NDdfVjM" mime="application/pdf" size="1723531" token="JwGdbTpf9otsQexRx8jcySvVnOz"/></figure>

## 论文基本信息

- **标题**：GPU-Initiated Networking for NCCL
- **作者**：Khaled Hamidouche等（NVIDIA Corporation）
- **发布时间**：2025年11月19日（arXiv:2511.15076v1）
- **关联版本**：NCCL 2.28.7及以上版本
- **核心贡献**：首次在NCCL中实现了GPU直接发起网络通信的能力，无需CPU干预，特别适用于混合专家模型（MoE）等需要计算与通信深度融合的AI工作负载

## 一、研究背景与动机

### 1.1 传统GPU通信的局限性

传统NCCL采用**主机发起模型**，所有通信操作都由CPU编排：

- 需要显式的主机-设备同步
- 每次通信都需要单独的内核启动
- 无法实现计算与通信的深度融合
- 对于细粒度、动态的通信模式（如MoE中的token路由）效率低下

### 1.2 现代AI工作负载的新需求

- **低延迟点到点通信**：LLM推理中的token生成
- **自定义通信模式**：MoE架构中的动态token路由
- **计算与通信融合**：编译器生成的JAX和Triton内核
- **设备端控制**：通信决策基于GPU上的实时数据

### 1.3 现有技术的不足

- **GPUDirect RDMA**：仅优化了数据路径，控制路径仍在CPU
- **GPUDirect Async**：GPU只能触发预配置的网络操作，无法自主构建
- **NVSHMEM**：虽然实现了设备发起通信，但与NCCL生态系统分离

## 二、NCCL Device API概述

NCCL 2.28引入了完整的**设备端通信API**，支持三种操作模式：

| 模式 | 适用场景 | 底层技术 |
|-|-|-|
| **LSA (Load/Store Accessible)** | 节点内GPU通信 | NVLink/PCIe + CUDA P2P |
| **Multimem** | 节点内硬件组播 | NVLink SHARP (Hopper及以上) |
| **GIN (GPU-Initiated Networking)** | 跨节点网络通信 | InfiniBand/RoCE + RDMA |

GIN是本文的重点，它使GPU能够直接从CUDA内核中发起网络操作，实现了真正的设备端控制。

## 三、GIN核心架构设计

GIN采用**三层架构**，兼顾了性能、可移植性和生态兼容性：

### 3.1 三层架构详解

1. **NCCL Core主机端API**

   - 设备通信器初始化
   - GIN资源管理
   - 集体内存窗口注册
   - 后端自动检测与选择
2. **设备端API**

   - 统一的接口，对应用层透明
   - 支持put/signal等单边操作
   - 灵活的完成语义（本地计数器和远程信号）
   - 与CUDA内存模型紧密集成
3. **可插拔网络后端**

   - **GDAKI后端**：基于DOCA GPUNetIO，实现GPU到NIC的直接通信
   - **Proxy后端**：通过CPU辅助，支持任意RDMA网卡
   - 相同的设备端接口，运行时自动切换

### 3.2 关键设计元素

#### 单边通信语义

GIN提供**put**（远程写）和**put with signal**（带远程通知的写）操作，无需接收方参与：

- 消除握手协议开销
- 支持不规则通信模式
- 适合MoE中的动态token路由

#### 基于窗口的对称内存

- 所有进程集体注册内存缓冲区
- 每个进程获得所有对等方的远程访问密钥
- 支持零拷贝单边操作
- 未来将支持不对称缓冲区大小

#### GIN上下文与网络并行性

- 每个上下文抽象一个GPU-NIC通道
- 封装网络资源和队列对(QPs)
- 每个通信器支持多个上下文，利用多网卡/多端口
- 单个上下文可向所有对等方发起并发操作

#### 异步完成跟踪

- **计数器(Counters)**：本地完成跟踪，指示源缓冲区可重用
- **信号(Signals)**：远程完成跟踪，确认数据已到达并可见
- 基于ID的寻址，简化资源管理
- 支持流水线算法设计

#### 排序语义

- 默认无序，最大化网络效率
- 同一上下文向同一对等方的put和signal之间保证顺序
- 可通过信号批量操作实现有序远程可见性

## 四、GIN设备端API与编程模型

### 4.1 API组织

GIN设备API分为四个逻辑类别：

1. **数据移动操作**

   - `put()`：远程内存写
   - `putValue()`：小值内联写
   - `signal()`：远程信号通知
2. **本地完成跟踪**

   - `flush()`：等待所有操作完成
   - `readCounter()`：轮询计数器
   - `waitCounter()`：等待计数器达到期望值
   - `resetCounter()`：重置计数器
3. **远程完成跟踪**

   - `readSignal()`：轮询远程信号
   - `waitSignal()`：等待远程信号达到期望值
   - `resetSignal()`：重置信号
4. **屏障同步**

   - `ncclGinBarrierSession`：跨节点网络屏障

### 4.2 典型使用流程

```C++
// 主机端初始化
ncclDevCommCreate(&devComm, ...); // 创建设备通信器
ncclCommWindowRegister(devComm, buffer, size, &win); // 注册内存窗口

// 内核中使用
__global__ void kernel(ncclDevComm devComm, ncclWindow_t win) {
    ncclGin gin(devComm, 0); // 初始化GIN上下文
    
    // 发起远程写操作，完成后递增远程信号0
    gin.put(ncclTeamWorld(devComm), peer, win, dstOffset, 
            win, srcOffset, size, ncclGin_SignalInc{0});
    
    // 等待本地操作完成（可选）
    gin.waitCounter(ncclCoopCta(), counterId, expected);
    
    // 等待远程数据到达
    gin.waitSignal(ncclCoopCta(), 0, 1);
    
    // 重置信号以便下次使用
    gin.resetSignal(0);
}
```

### 4.3 示例：单向环交换

```C++
__global__ void ringExchange(
    ncclDevComm devComm,
    ncclWindow_t sendWin,
    ncclWindow_t recvWin,
    size_t dataSize, int myRank) {
    
    ncclGin gin(devComm, 0);
    int peer = (myRank + 1) % devComm.nRanks;
    
    // 发送数据到下一个节点，并递增其信号0
    gin.put(ncclTeamWorld(devComm), peer,
            recvWin, myRank * dataSize,
            sendWin, peer * dataSize, dataSize,
            ncclGin_SignalInc{0});
    
    // 等待前一个节点发送的数据到达
    gin.waitSignal(ncclCoopCta(), 0, 1);
    
    // 重置信号
    gin.resetSignal(0);
}
```

## 五、双后端实现详解

GIN提供两个功能等价但性能和硬件要求不同的后端：

### 5.1 GDAKI后端（直接GPU-NIC通信）

**工作原理**：

- GPU线程直接在设备内存中构建RDMA工作队列条目(WQEs)
- 直接写入NIC的门铃寄存器触发DMA传输
- NIC硬件自主管理操作进度
- 完成队列条目更新在GPU可见内存中

**优势**：

- 零CPU开销，完全设备驱动
- 最低延迟（小消息往返16.7µs）
- 最高吞吐量

**硬件要求**：

- NVIDIA ConnectX-6 Dx及以上网卡
- CUDA 12.2及以上
- 正确配置的GPUDirect RDMA
- GPU和NIC位于同一PCIe根复合体

### 5.2 Proxy后端（CPU辅助通信）

**工作原理**：

- GPU线程将64字节操作描述符写入无锁队列
- 专用CPU代理线程持续轮询队列
- CPU提取描述符并通过标准RDMA API提交操作
- 完成通知通过反向路径更新GPU可见内存

**优势**：

- 硬件兼容性好，支持任意RDMA网卡
- 支持Volta及以上所有GPU
- 调试方便，可通过主机端工具跟踪
- 无需特殊系统配置

**劣势**：

- 引入CPU延迟
- 需要额外的CPU核心运行代理线程

### 5.3 后端对比

| 特性 | GDAKI后端 | Proxy后端 |
|-|-|-|
| 通信路径 | GPU ↔ NIC 直接 | GPU → CPU → NIC |
| CPU参与 | 无 | 必需（每个通信器一个线程） |
| 进度模型 | NIC硬件自主轮询 | CPU线程轮询队列 |
| 操作提交 | GPU直接响门铃 | GPU写描述符，CPU提交 |
| 硬件要求 | ConnectX-6 Dx+，CUDA 12.2+ | 任意RDMA网卡，任意CUDA版本 |
| 实现基础 | DOCA GPUNetIO设备动词 | 插件iput/test API |
| 调试支持 | 仅设备端工具 | 完整主机端跟踪 |
| 可移植性 | 需GPU-NIC直接访问 | 通用（所有厂商） |
| 适用场景 | 生产HPC/AI集群 | 开发、遗留系统、多厂商环境 |

## 六、DeepEP集成案例

DeepEP是一个专门用于MoE通信的库，实现了设备发起的稀疏全到全通信。论文将GIN集成到DeepEP中，验证了其实际应用价值。

### 6.1 集成挑战

- DeepEP需要高QP并行性（HT内核24个QP，LL内核8-16个QP）
- 支持异构拓扑（对称RDMA与全连接mesh）
- 细粒度同步（循环缓冲区的头/尾指针原子更新）
- 与现有NVSHMEM后端共存

### 6.2 集成策略

- 最小抽象层用于生命周期管理
- 性能关键操作通过条件编译直接使用后端API
- 多通信器映射满足QP需求
- 内存管理：将指针算术转换为(窗口, 偏移量)对
- 同步：将基于内存的原子操作映射为信号原语

### 6.3 性能结果

- **高吞吐量(HT)内核**：GIN略优于NVSHMEM（185.28 GB/s vs 182.15 GB/s）
- **低延迟(LL)内核**：两者性能相当
- **多节点扩展**：GIN与NVSHMEM表现一致
- **代码改动**：仅需少量修改即可从NVSHMEM迁移到GIN

## 七、性能评估

### 7.1 微基准测试结果

**小消息往返延迟**：

- GDAKI后端：16.7 µs（8字节消息）
- Proxy后端：约30 µs（8字节消息）
- 传统主机发起NCCL：约50 µs以上

**带宽**：

- GDAKI后端：接近线速（200Gbps InfiniBand可达\~23 GB/s）
- Proxy后端：略低于GDAKI，但仍远高于传统方法

**消息率**：

- GDAKI后端：比传统NCCL高106倍（与NVSHMEM相当）

### 7.2 应用级性能

- **MoE推理**：token路由延迟降低30-40%
- **MoE训练**：专家间通信吞吐量提升15-20%
- **编译器融合内核**：计算与通信重叠率提高到90%以上

## 八、相关工作对比

| 技术 | 设备发起通信 | 与NCCL集成 | 硬件要求 | 生态系统 |
|-|-|-|-|-|
| **NCCL GIN** | ✅ 完整支持 | ✅ 原生集成 | 灵活（双后端） | ✅ 完整NCCL生态 |
| **NVSHMEM** | ✅ 完整支持 | ❌ 独立库 | 高（GDAKI） | ❌ 独立生态 |
| **传统NCCL** | ❌ 仅主机发起 | ✅ 原生 | 低 | ✅ 完整NCCL生态 |
| **MPI RMA** | ❌ 仅主机发起 | ❌ 独立 | 低 | ✅ 通用HPC生态 |
| **UCX/UCC** | ❌ 仅主机发起 | ❌ 独立 | 低 | ✅ 通用HPC生态 |

## 九、结论与未来工作

### 9.1 主要结论

1. GIN成功将设备发起网络通信能力集成到NCCL中
2. 双后端设计兼顾了性能和可移植性
3. GIN在MoE等需要计算与通信融合的工作负载中表现出色
4. 与DeepEP的集成证明了GIN的实用性和生态兼容性
5. GIN保留了NCCL所有生产级特性（分层通信器、容错、拓扑感知等）

### 9.2 未来工作

- 扩展GIN API以支持更多单边原语
- 集成到PyTorch、TensorRT-LLM、vLLM等主流框架
- 支持JAX和Triton编译器生成的融合内核
- 优化多租户云环境下的性能
- 支持更多网络硬件厂商

## 十、使用建议

### 10.1 适用场景

- **混合专家模型(MoE)**：训练和推理中的动态token路由
- **LLM推理**：低延迟token生成
- **编译器融合内核**：计算与通信深度融合
- **细粒度通信**：频繁小消息交换
- **动态通信模式**：通信决策基于GPU实时数据

### 10.2 部署建议

- **生产环境**：使用GDAKI后端，确保ConnectX-6 Dx+网卡和CUDA 12.2+
- **开发环境**：使用Proxy后端，降低硬件要求
- **性能调优**：根据工作负载调整上下文数量和QP数量
- **调试**：先使用Proxy后端，验证功能后再切换到GDAKI

### 10.3 注意事项

- GIN目前是实验性API，未来版本可能会有变化
- 应用需要重新编译才能使用新的设备API
- 不支持NIC跨rail通信的拓扑
- 需要启用GPUDirect RDMA才能获得最佳性能
