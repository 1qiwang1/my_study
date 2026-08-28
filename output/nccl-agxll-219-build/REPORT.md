# AGxLL_R phase trace build on 219

- Date: 2026-08-24
- Host: `172.31.128.219`
- Container: `weicheng_sccl_test`
- Source: `/workspace/nccl-2.30.7-1`
- Backup: `/workspace/nccl-2.30.7-1/.codex-backups/agxll_phase_trace_20260824_01`
- Build log: `/workspace/nccl-2.30.7-1/build_agxll_phase_trace_20260824.log`
- Result: success

Build command:

```bash
make -j"$(nproc)" src.build \
  CUDA_HOME=/usr/local/cuda \
  NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"
```

Modified source files:

```text
src/device/symmetric/all_reduce.cuh
src/include/nccl_device/ll_a2a.h
src/include/nccl_device/impl/ll_a2a__funcs.h
```

Trace CSV field order:

```text
AGXLL_PHASE_TRACE,
rank,block,thread,epoch,
kernelBegin,loadBegin,loadDone,
bcastReturn,bcastDone,
recvReduceDone,
storeBegin,storeReturn,storeDone,
endEpochDone,
pollRoundsTotal,pollRoundsMax,pollCalls,pollWrapEvents,pollAborted
```

Only the aligned AGxLL_R path is instrumented. Output is limited to block 0,
epoch 0, but it is emitted for every kernel invocation. Use a one-iteration
diagnostic run; do not treat this build as baseline performance.

Build verification:

```text
BUILD_LOG_ERRORS=0
libnccl.so.2.30.7 sha256:
9719fa9a0162313f8286e815ae0d4d025be06e9963578de2ac587106af9631fd
all_reduce_perf resolves libnccl.so.2 from:
/workspace/nccl-2.30.7-1/build/lib/libnccl.so.2
```
