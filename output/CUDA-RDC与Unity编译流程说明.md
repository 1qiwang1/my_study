---
title: CUDA RDC 与 Unity 编译流程说明
tags: [AI-Infra, CUDA, RDC, NVCC, NVLink, 编译, 链接]
status: active
last_reviewed: 2026-09-30
sources:
  - "[[wiki/MOCs/CUDA与GPU]]"
  - "[[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]"
  - "[[wiki/concepts/CUDA与GPU/CUDA 编程要点]]"
  - "https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html"
  - "https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html"
---

# CUDA RDC 与 Unity 编译流程说明

> 本文解释 CUDA RDC（Relocatable Device Code，可重定位设备代码）与 Unity／非分离式设备编译的步骤、链接边界和适用场景。核心问题不是“有没有多个源文件”，而是：**GPU 代码是在编译前合并，还是在分别编译后再由 `nvlink` 链接。**

## 1. 先给结论

- **RDC／分离编译**：多个 CUDA 编译单元分别产生可重定位 Device Code，再由 `nvlink` 解析跨编译单元的 GPU 符号。
- **Unity／非分离编译**：先把设备实现聚合到同一个 CUDA 编译单元，编译器一次看到全部 Device 定义，通常不需要独立的 Device Link。
- 两条路径最终都还需要 **Host Link**；区别在于是否存在独立的 **Device Link**。

```text
RDC：   源码分开 → 分开编译 → Device Link → Host Link
Unity： 源码合并 → 整体编译 ─────────────→ Host Link
```

## 2. 必须先区分的三个对象

### 2.1 CUDA 编译单元

一个 `.cu` 文件经过预处理后形成一个 CUDA translation unit。它可以同时包含 Host 代码、`__global__` kernel、`__device__` 函数和设备变量。

`nvcc` 会把 Host 部分交给 Host Compiler，把 Device 部分交给 CUDA Device Compiler。CUDA 的 Host／Device 执行空间可结合 [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]] 理解。

### 2.2 Device Link

Device Link 由 `nvlink` 完成，负责解析不同对象文件里的 GPU 符号，例如：

- 一个 `.cu` 调用另一个 `.cu` 定义的 `__device__` 函数；
- 一个 `.cu` 引用另一个 `.cu` 定义的设备变量；
- 合并各对象中嵌入的可重定位 Device Code。

### 2.3 Host Link

Host Link 负责普通 CPU 符号和库依赖，例如 C/C++ 函数、CUDA Runtime，以及最终可执行文件或共享库。

因此，Device Link 和 Host Link 不是同一件事。Device Link 成功也不代表最终 `.so` 或可执行文件已经生成。

## 3. 图一：RDC 分离编译流程

```mermaid
flowchart TD
    subgraph S1["① 多个独立 CUDA 编译单元"]
        A["math.cu<br/>定义 __device__ gpu_add()"]
        B["kernel.cu<br/>声明并调用 gpu_add()"]
    end

    subgraph S2["② 分别编译：允许暂时存在未解析设备符号"]
        A -->|"nvcc -dc<br/>即 -rdc=true -c"| AO["math.o<br/>Host 对象 + 可重定位 Device Code"]
        B -->|"nvcc -dc<br/>即 -rdc=true -c"| BO["kernel.o<br/>Host 对象 + 可重定位 Device Code<br/>gpu_add 地址尚未确定"]
    end

    subgraph S3["③ Device Link"]
        AO --> NVLINK["nvlink<br/>解析 GPU 符号<br/>完成设备地址重定位"]
        BO --> NVLINK
        NVLINK --> DL["device_link.o<br/>内嵌完整可执行 Device Code"]
    end

    subgraph S4["④ Host Link"]
        AO --> HOST["Host Linker"]
        BO --> HOST
        DL --> HOST
        RT["CUDA Runtime<br/>libcudart"] --> HOST
        HOST --> APP["最终程序或共享库"]
    end
```

RDC 中的“Relocatable”表示：编译某个 `.cu` 时，允许暂时不知道外部 Device 符号的最终地址，并把需要修正的位置保留到 `nvlink` 阶段。

### 3.1 最小代码示例

`math.cu`：

```cpp
__device__ float gpu_add(float a, float b) {
  return a + b;
}
```

`kernel.cu`：

```cpp
#include <cuda_runtime.h>

__device__ float gpu_add(float, float);

__global__ void kernel(float* output) {
  *output = gpu_add(1.0f, 2.0f);
}

int main() {
  float* output = nullptr;
  cudaMalloc(&output, sizeof(float));
  kernel<<<1, 1>>>(output);
  cudaDeviceSynchronize();
  cudaFree(output);
  return 0;
}
```

分别编译并让 `nvcc` 自动完成 Device Link 和 Host Link：

```bash
nvcc -dc math.cu -o math.o
nvcc -dc kernel.cu -o kernel.o
nvcc math.o kernel.o -o app
```

其中：

```text
-dc = --device-c = -rdc=true -c
```

最后一条 `nvcc` 命令会隐式调用所需的设备链接和主机链接。也可以显式拆开：

```bash
nvcc -dlink math.o kernel.o -o device_link.o
g++ math.o kernel.o device_link.o \
  -L"${CUDA_HOME}/lib64" -lcudart -o app
```

## 4. 图二：Unity 非分离编译流程

```mermaid
flowchart TD
    subgraph U1["① 原始 CUDA Device 源码"]
        A["math.cu<br/>定义 gpu_add()"]
        B["kernel.cu<br/>调用 gpu_add()"]
        C["其他 Device 源文件"]
    end

    subgraph U2["② 编译前聚合"]
        A --> MERGE["include／代码生成／Unity 聚合"]
        B --> MERGE
        C --> MERGE
        MERGE --> UNITY["device_unity.cu<br/>一个完整 CUDA 编译单元"]
    end

    subgraph U3["③ 整体编译"]
        UNITY -->|"nvcc -c<br/>-rdc=false"| UO["device_unity.o<br/>Host 对象 + 完整可执行 Device Code"]
        NOTE["编译器已经看到<br/>全部设备函数定义"] -.-> UO
    end

    subgraph U4["④ 直接进行 Host Link"]
        UO --> HOST["Host Linker"]
        HO["其他 Host 对象文件"] --> HOST
        RT["CUDA Runtime<br/>libcudart"] --> HOST
        HOST --> APP["最终程序或共享库"]
    end

    SKIP["没有跨编译单元的 Device 符号<br/>不需要独立 nvlink 阶段"] -.-> HOST
```

Unity 的关键动作发生在编译前：通过生成聚合源文件、`#include` 设备实现或其他构建机制，把原本分散的 Device 代码放入同一个 translation unit。

编译器一次就能看到 `gpu_add()` 的声明、定义和调用，因此可以在当前编译单元内完成符号解析，并直接生成完整 Device Code：

```bash
nvcc -c device_unity.cu -o device_unity.o
```

随后只需把 `device_unity.o` 和其他 Host 对象链接成最终产物。

## 5. 两条路径逐项对照

| 对比项 | RDC／分离编译 | Unity／非分离编译 |
| --- | --- | --- |
| Device 源码组织 | 多个独立 `.cu` 编译单元 | 编译前聚合为一个大编译单元 |
| 编译选项 | `-dc` 或 `-rdc=true -c` | 通常为普通 `-c`、`-rdc=false` |
| 中间 Device Code | 可重定位，允许未解析 Device 符号 | 当前单元内已经闭合的可执行 Device Code |
| 跨文件设备调用 | 由 `nvlink` 解析 | 聚合后变成同一编译单元内部调用 |
| 独立 Device Link | 需要 | 通常不需要 |
| 最终 Host Link | 需要 | 需要 |
| 模块化 | 强，适合大型库和独立组件 | 源码耦合较强，聚合单元可能很大 |
| 编译并行度 | 各 `.cu` 可分别编译 | Unity 单元本身难以并行编译 |
| 跨单元优化 | 可能受限，可用 Device LTO 缓解 | 编译器能直接看到整个 Unity 单元 |
| 增量构建 | 修改一个 `.cu` 通常只重编相关对象 | 修改聚合内容可能重编整个 Unity 单元 |

## 6. RDC 与 `-fPIC` 不是一回事

两者都有“可重定位”的语感，但处理对象不同：

| 机制 | 处理对象 | 解决的问题 |
| --- | --- | --- |
| `-rdc=true` | GPU／Device Code | 跨 CUDA 编译单元解析设备符号 |
| `-dlink` | GPU／Device Link | 把可重定位 Device Code 链接成可执行 Device Code |
| `-fPIC` | CPU／Host Code | 生成适合装入共享库的 Host 位置无关代码 |

在 Linux 上构建包含分离 CUDA Device Code 的 `.so` 时，两套要求可能同时存在：

```bash
nvcc -dc -Xcompiler=-fPIC math.cu -o math.o
nvcc -dc -Xcompiler=-fPIC kernel.cu -o kernel.o
nvcc -dlink -Xcompiler=-fPIC math.o kernel.o -o device_link.o
nvcc -shared math.o kernel.o device_link.o -o libexample.so
```

这里 `-rdc=true` 负责 GPU 符号，`-fPIC` 负责共享库中的 Host 代码；二者不能互相替代。

## 7. 常见错误及其定位

### 7.1 只有调用方开启 RDC

如果参与跨 `.cu` Device 调用的对象没有使用兼容的 RDC 方式生成，可能在 `nvlink` 阶段出现未定义设备符号或对象不兼容。应核对每个相关 `.cu` 的真实 `nvcc` 命令，而不只检查最终链接命令。

### 7.2 使用普通 Host Linker，但漏掉 Device Link

下面这种流程可能缺少 `device_link.o`：

```text
nvcc -dc → a.o / b.o → 直接交给 g++
```

修复方式是最终链接继续使用 `nvcc`，让它自动调用 `nvlink`；或者先显式执行 `nvcc -dlink`，再把产生的对象交给 Host Linker。

### 7.3 把 `.so` 当成 Device Link 输入

`nvlink` 能读取静态库格式（Linux 的 `.a`、Windows 的 `.lib`），但不会从动态库 `.so`／`.dll` 中解析 Device Code。因此，不能假设在最终应用链接时，再跨两个已经生成的 `.so` 补做设备符号解析；需要在生成相关库时就把 Device Link 边界设计清楚。

### 7.4 RDC 能链接，但性能发生变化

分离编译可能阻断普通编译阶段的跨 translation unit 内联，留下真实 Device Function Call。可按以下顺序确认：

1. 先验证功能和符号链接正确；
2. 再检查生成代码和调用关系；
3. 如果确有跨单元优化损失，考虑在编译和链接阶段一致启用 Device LTO（`-dlto`）；
4. 用真实 benchmark 验证，而不是仅根据编译选项推断性能。

## 8. 放回 NCCL Unity Build 语境理解

在 NCCL 一类拥有大量 Device 模板和生成代码的工程中，可以把两条构建路径抽象成：

```text
RDC 路径：
多个 Device 对象 → nvlink → Device Link Glue → Host 共享库链接

Unity 路径：
Device 源码／实例聚合 → device_unity.o → Host 共享库链接
```

因此，判断一个 NCCL 构建是否真正走 Unity／非分离路径，不能只看是否生成了某个 `.o`，而应同时确认：

1. 最终 Device 源码是否被聚合到同一编译单元；
2. 聚合对象是否使用非 RDC 方式生成；
3. 构建清单中是否省略普通 Device Link Glue；
4. 最终 `.so` 是否实际包含该对象；
5. 测试程序是否加载了目标 `.so` 并正确执行 collective。

这与 [[wiki/concepts/CUDA与GPU/CUDA 编程要点]] 中的 CUDA 实践层、[[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]] 中的 Host／Device 执行空间形成上下游关系：前者描述如何写 kernel，本文描述多个 Device 编译单元如何形成最终可执行设备代码。

## 9. 选择建议

优先选择 RDC，如果：

- Device 代码需要清晰的模块边界；
- 多个 `.cu` 之间存在设备函数或设备变量引用；
- 希望保留独立编译和增量构建能力；
- 工程已经正确管理 `nvlink` 和 Device LTO。

优先考虑 Unity，如果：

- 希望避免独立 Device Link；
- 设备代码能够安全聚合，没有宏、匿名命名空间或重复定义冲突；
- 更看重单个编译单元内的可见性和优化机会；
- 能接受更大的编译单元和较粗的增量重编粒度。

两条路径没有绝对优劣。正确选择取决于代码规模、构建系统、符号边界、编译耗时和实测性能。

## 10. 来源追溯

### 知识库内关联

- [[wiki/MOCs/CUDA与GPU]]：CUDA 与 GPU 主题导航。
- [[wiki/concepts/CUDA与GPU/GPGPU 编程模型与架构]]：Host／Device 执行空间、kernel 和 GPU 执行模型。
- [[wiki/concepts/CUDA与GPU/CUDA 编程要点]]：CUDA 编程实践入口。

### NVIDIA 官方资料

- [CUDA Programming Guide：NVCC 与 Separate Compilation](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html)
- [CUDA Compiler Driver NVCC：Using Separate Compilation in CUDA](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#using-separate-compilation-in-cuda)
- [CUDA Compiler Driver NVCC：编译阶段选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#options-for-specifying-the-compilation-phase)

## 11. 待验证与知识边界

- 本文描述的是 CUDA/NVCC 通用编译机制；具体工程可能通过 CMake、Makefile 或代码生成器封装这些步骤，应以最终展开的真实编译和链接命令为准。
- RDC 与 Unity 的性能差异不能只从构建模式推出，需要在相同代码生成目标、LTO 配置和计时边界下实测。
- 不同 CUDA Toolkit 版本可能调整符号链接和 LTO 细节，版本敏感行为应查对应版本的 NVCC 文档。
