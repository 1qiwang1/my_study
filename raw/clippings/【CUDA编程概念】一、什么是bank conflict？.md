---
title: "【CUDA编程概念】一、什么是bank conflict？"
source: "https://zhuanlan.zhihu.com/p/659142274"
author:
  - "[[likewind1993]]"
published:
created: 2026-08-23
description: "前言搜了不少答案，大多是在避免Bank Conflict，很难找到一个关于Bank Conflict的详细定义，这里找了些资料来尝试解释下（可能理解也有偏差，欢迎指出）； 一、基础概念先简单复习下相关概念 GPU调度执行流程：SM…"
tags:
  - "clippings"
ingested: true
---
[收录于 · CUDA编程](https://www.zhihu.com/column/c_1691473661058670592)

275 人赞同了该文章

## 前言

搜了不少答案，大多是在避免Bank Conflict，很难找到一个关于Bank Conflict的详细定义，这里找了些资料来尝试解释下（可能理解也有偏差，欢迎指出）；

## 一、基础概念

先简单复习下相关概念

**GPU调度执行流程：**

- SM调度单位为一个 [warp](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=warp&zhida_source=entity) （一个warp内32个Thread）
- [shared\_memory](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=shared_memory&zhida_source=entity) 可以 被一个warp中的所有（32个） [线程](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=%E7%BA%BF%E7%A8%8B&zhida_source=entity) 进行访问

**GPU中的Shared Memory：**

先看段 [cuda-c-programming-guide](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-c-programming-guide/index.html%3Fhighlight%3Dbank%23shared-memory-5-x) 中关于shared memory及bank的介绍：

> Shared memory has 32 banks that are organized such that successive 32-bit words map to successive banks. Each bank has a bandwidth of 32 bits per clock cycle.

即：

- shared\_memory 映射到大小相等的32个Bank上，Bank的数据读取带宽为32bit / cycle；

**Shared Memory到Bank的 [映射](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=2&q=%E6%98%A0%E5%B0%84&zhida_source=entity) 方式：**

- [连续映射](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=%E8%BF%9E%E7%BB%AD%E6%98%A0%E5%B0%84&zhida_source=entity) （即原文的 **successive 32-bit words map to successive banks** ），按4Byte或者8Byte 映射到同一个Bank，可通过 [cudaDeviceSetSharedMemConfig](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html%23group__CUDART__DEVICE_1ga4f3f8a422968f9524012f43ba852058) 配置（cudaSharedMemBankSizeFourByte 或者 cudaSharedMemBankSizeEightByte ），也可以通过 [cudaDeviceGetSharedMemConfig](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html%23group__CUDART__DEVICE_1g318e21528985458de8613d87da832b42) 返回当前配置

**PS：这里BankSize并不是指某个Bank的实际大小，指的是连续BankSize数据映射到同一个Bank上**

举例：对 [shared memory](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=2&q=shared+memory&zhida_source=entity) 访问addr的 [逻辑地址](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=%E9%80%BB%E8%BE%91%E5%9C%B0%E5%9D%80&zhida_source=entity) ，实际映射到BankIndex为：

$$
B a n k I n d e x = （ a d d r / B a n k S i z e ） \% B a n k N u m （ 32 ）
$$

所以，Bank中的数据是 [分层组织](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=%E5%88%86%E5%B1%82%E7%BB%84%E7%BB%87&zhida_source=entity) 的，借用 [CUDA Shared Memory](https://link.zhihu.com/?target=https%3A//www.cnblogs.com/1024incn/p/4605502.html) 这篇博客中的图来做个示意（图中BankSize = 4Byte），在这种情况下， **Bank0的实际大小是 4Byte \* 层数**

![](https://pic1.zhimg.com/v2-7cb74504a5c7b81130bc6ad4d562220c_1440w.jpg)

关于访问shared memory中Bank的介绍， [《Using Shared Memory in CUDA C/C++》](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/using-shared-memory-cuda-cc/) 里还有一段：

> To achieve high memory bandwidth for concurrent accesses, shared memory is divided into equally sized memory modules (banks) that can be accessed simultaneously. Therefore, any memory load or store of n addresses that spans b distinct memory banks can be serviced simultaneously, yielding an effective bandwidth that is b times as high as the bandwidth of a single bank.  
> \--- 《Using Shared Memory in CUDA C/C++》

有了上述的背景概念后，我们可以对读写过程先算下理论 [时间复杂度](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=%E6%97%B6%E9%97%B4%E5%A4%8D%E6%9D%82%E5%BA%A6&zhida_source=entity) ：

**假设读写shared memory次数为** **， 一次读写的时间复杂度为** **，那么读写** **次所需时间复杂度为**

**假设shared\_memory被分成** **块Bank，并且可以被进行同时访问，那么理想情况下，读写** **次所需的时间复杂度为** **，**

## 二、Bank Conflict

这里先贴张图，来自 [cuda-c-programming-guide](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-c-programming-guide/index.html%23shared-memory-5-x) ，下图中 **左边没有Bank Conflict | 中间存在Bank Conflict，称为2-way Bank Conflict | 右边没有Bank Conflict**

![](https://pica.zhimg.com/v2-bda838be655464250983e4b723c2f1be_1440w.jpg)

这里有个问题，当不同线程读写同一个Bank中的数据时，会发生什么？

回到 [《Using Shared Memory in CUDA C/C++》](https://link.zhihu.com/?target=https%3A//developer.nvidia.com/blog/using-shared-memory-cuda-cc/) ：

> However, if multiple threads’ requested addresses map to the same memory bank, the accesses are serialized. The hardware splits a [conflicting](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=conflicting&zhida_source=entity) memory request into as many separate conflict-free requests as necessary, decreasing the effective bandwidth by a factor equal to the number of colliding memory requests. An exception is the case where all threads in a warp address the same shared memory address, resulting in a broadcast. Devices of compute capability 2.0 and higher have the additional ability to multicast shared [memory accesses](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=memory+accesses&zhida_source=entity), meaning that multiple accesses to the same location by any number of threads within a warp are served simultaneously.  
> \--- 《Using Shared Memory in CUDA C/C++》

上面主要有两点：

- 当多个线程读写同一个Bank中的数据时，会由硬件把内存读写请求，拆分成 **conflict-free requests** ，进行顺序读写
- 特别地，当一个warp中的 **所有线程** 读写 **同一个地址** 时，会触发 **broadcast** 机制，此时不会退化成顺序读写

注：上面提到触发 [broadcast机制](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=broadcast%E6%9C%BA%E5%88%B6&zhida_source=entity) 的条件是 **all** threads acess **same address** ，但在翻阅cuda-c-programming-guide以及最新版本的 [NVProfGuide](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 时，发现只要是 **多个** thread **读写** 就会触发broadcast（不需要All）

另外关于读写同一地址时的行为，在 [NVProfGuide](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 里，给出了更明确的流程：

> When multiple threads make the same read access, one thread receives the data and then broadcasts it to the other threads. When multiple threads write to the same location, only one thread succeeds in the write; which thread that succeeds is undefined.

即，

- 多个线程读同一个数据时，仅有一个线程读，然后broadcast到其他线程
- 多个线程写同一个数据时，仅会有一个线程写成功（不过这里没有提及是否会将写操作执行多次（即a. 多个线程写入，最后一个线程随机写完; or b. 随机挑选一个线程执行写入），具体流程存疑）

如 [cuda-c-programming-guide](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-c-programming-guide/index.html%23shared-memory-5-x) 中给了BroadCast示意图： **左边模拟随机访问 | 中间Thread 3,4,6,7,9访问Bank5中同一个地址 | 右边多个Thread访问 Bank12, Bank20 触发广播机制**

依据Bank Conflict 的定义以及BroadCast的触发条件 来看，该图中的左/中/右三种访问形式， **均没有“Bank Conflict”情况**

![](https://picx.zhimg.com/v2-58cf88e53e0c0501b51d320ddc1927a1_1440w.jpg)

所以，这里用一句话解释什么是Bank Conflict：

**在访问shared memory时，因多个线程读写同一个Bank中的不同数据地址时，导致shared memory 并发读写 退化 成顺序读写的现象叫做Bank Conflict；**

特别地， **当同一个Bank的内存访问请求数为** **时，叫做M-way Bank Conflict；**

回到开始读写次的理论时间复杂度 ， **我们可以看到，当存在M-way Bank Conflict时，时间复杂度变成** **（退化了M倍）** ；

## 三、如何发现存在Bank Conflict？

关于检测 Bank Conflict ， 目前 [NVProf工具](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 已经可以检测出某段 [Kernel函数](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=1&q=Kernel%E5%87%BD%E6%95%B0&zhida_source=entity) 存在Bank Conflict）

> Updates in 2023.2  
> ...  
> Added support for rules to highlight individual source lines. Lines with global/local memory access with high excessive sector counts and shared accesses with many **bank conflicts** are automatically detected and highlighted.  
> ...

另关于如何避免Bank Conflict的解法（如在 [CUDA Best Practices里提到的增加Padding等](https://link.zhihu.com/?target=https%3A//docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html%3Fhighlight%3Dbank%2520conflict%23shared-memory-and-memory-banks) ）

## 参考资料

感兴趣的读者，可以参考下其他人对 [bank conflict](https://zhida.zhihu.com/search?content_id=234604547&content_type=Article&match_order=2&q=bank+conflict&zhida_source=entity) 的定义

- stackoverflow：什么是bank conflict？： [stackoverflow.com/quest](https://link.zhihu.com/?target=https%3A//stackoverflow.com/questions/3841877/what-is-a-bank-conflict-doing-cuda-opencl-programming)

编辑于 2024-10-04 21:00・上海[豆包AI工作任务模式-自动化办公助手多场景任务一键运行](http://www.doubao.com/download/desktop?ug_apk_token=NNyLj&ad_platform_id=zhihu_feed_lead&ug_callback_url=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3Db83e1ca3-d26b-4768-8db7-20628e46bcb2%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBChcdTkjKhBmSgE2ewBGcVh8CG5jJXlBf1dTMi0FCSEIKQh3bXsCl6qKd4OZ&cb=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3Db83e1ca3-d26b-4768-8db7-20628e46bcb2%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBChcdTkjKhBmSgE2ewBGcVh8CG5jJXlBf1dTMi0FCSEIKQh3bXsCl6qKd4OZ&ug_semver=v1.0.0&spu=biz%3D0%26ci%3D3805666%26si%3Dbd6ccd54-0f70-4a60-9e7d-0bba5bd1c047%26ts%3D1787471197%26zid%3D1629)

[

下达指令设置定时任务，即可按预设流程自动执行，浏览器操作、代码执行、文件生成一句话启动，助力高效办公。

](http://www.doubao.com/download/desktop?ug_apk_token=NNyLj&ad_platform_id=zhihu_feed_lead&ug_callback_url=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3Db83e1ca3-d26b-4768-8db7-20628e46bcb2%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBChcdTkjKhBmSgE2ewBGcVh8CG5jJXlBf1dTMi0FCSEIKQh3bXsCl6qKd4OZ&cb=https%3A%2F%2Fsugar.zhihu.com%2Fplutus_adreaper_callback%3Fsi%3Db83e1ca3-d26b-4768-8db7-20628e46bcb2%26os%3D3%26zid%3D1629%26zaid%3D3785715%26zcid%3D3805666%26cid%3D3805666%26event%3D__EVENTTYPE__%26value%3D__EVENTVALUE__%26score%3D__EVENTSCORE__%26ts%3D__TIMESTAMP__%26cts%3D__TS__%26mh%3D5fa57fc3afb1fe464745d37fb20ba675%26adv%3D784532%26ocg%3D0%26cp%3D0%26ocs%3D0%26aic%3D0%26atp%3D0%26ct%3D0%26ed%3DGiBNJgVzfCMmUW9XFyEvRA8xBGxJICwkOhh0FlwxKw1ZY0gnWzUoISkYf1UXISFcCiIEeh4yNyw9GGJBRCUlVFZ0DngJcmN3ehFkUwBkfwNZY1YkXSo-fXwSalYDZn4HX2NVPwVxbXh_F2RVBmRqQh4sBChcdTkjKhBmSgE2ewBGcVh8CG5jJXlBf1dTMi0FCSEIKQh3bXsCl6qKd4OZ&ug_semver=v1.0.0&spu=biz%3D0%26ci%3D3805666%26si%3Dbd6ccd54-0f70-4a60-9e7d-0bba5bd1c047%26ts%3D1787471197%26zid%3D1629)

赞同 275