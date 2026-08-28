// Low-perturbation recvReduce polling-round counter for NCCL 2.30.7.
//
// This is a source-integration sketch for a separate diagnostic build.
// Keep the original recvUnrolled()/recvReduce() methods unchanged and add
// counted overloads. Do not use this build to report phase latency.

#pragma once

struct ncclAgxllPollCount {
  uint64_t roundsTotal;  // sum of while-body executions across recvUnrolled calls
  uint32_t roundsMax;    // maximum rounds used by one recvUnrolled call
  uint32_t calls;        // number of recvUnrolled batches
  uint32_t wrapEvents;   // number of existing 10,000-step slow paths
  uint32_t aborted;      // nonzero only if abortFlag ended a polling loop
};

struct alignas(16) ncclAgxllPollTrace {
  ncclAgxllPollCount poll;
  uint32_t rank;
  uint32_t block;
  uint32_t thread;
  uint32_t epoch;
};

// Counted counterpart of nccl::utility::testAbort().
//
// The common path retains the existing ++steps operation. It does not add a
// second per-poll counter increment. Only the already-existing 10,000-step
// slow path increments wrapEvents.
static NCCL_DEVICE_INLINE bool ncclAgxllTestAbortCounted(
    uint32_t* abortFlag,
    uint32_t& steps,
    uint32_t& wrapEvents) {
  constexpr uint32_t maxSteps = 10000;
  if (++steps < maxSteps) {
    return false;
  }

  steps = 0;
  wrapEvents += 1;
  return abortFlag != nullptr &&
    cuda::atomic_ref<uint32_t>{*abortFlag}.load(
      cuda::memory_order_relaxed) != 0;
}

/*
Add these declarations next to the original methods in
src/include/nccl_device/ll_a2a.h:

  template <int MinEltCount, int MaxEltCount, typename T>
  NCCL_DEVICE_INLINE void recvUnrolledCounted(
    int eltStart, int eltCount, int eltStride,
    T (&vals)[MaxEltCount], ncclAgxllPollCount& count);

  template <int Unroll, typename Elt, typename EltToAcc, typename Reduce>
  NCCL_DEVICE_INLINE auto recvReduceCounted(
    int eltStart, int eltCount, int eltStride,
    EltToAcc eltToAcc, Reduce red, ncclAgxllPollCount& count)
    -> decltype(eltToAcc(nccl::utility::declval<Elt>()));

Add a counted overload next to ncclLLA2ASession<Coop>::recvUnrolled(). The load
and epoch-check body marked ORIGINAL is copied byte-for-byte from the existing
method.

template <typename Coop>
template <int MinEltCount, int MaxEltCount, typename T>
NCCL_DEVICE_INLINE void ncclLLA2ASession<Coop>::recvUnrolledCounted(
    int eltStart,
    int eltCount,
    int eltStride,
    T (&elts)[MaxEltCount],
    ncclAgxllPollCount& count) {
  using nccl::utility::divUp;

  uint4* buf = (uint4*)ncclGetResourceBufferLocalPointer(
    this->comm, this->handle.bufHandle);
  buf += this->slotsOffset + eltStart;

  uint32_t steps = 0;
  uint32_t callWraps = 0;
  bool aborted = false;
  uint4 tmp[MaxEltCount][divUp(sizeof(T), 8)];

  NVCC_PRAGMA_UNROLL_DISABLED
  while (!(aborted = ncclAgxllTestAbortCounted(
             this->comm.abortFlag, steps, callWraps))) {

    NVCC_PRAGMA_UNROLL_AUTO
    for (int u = 0; u < MaxEltCount; u++) {
      if (u < MinEltCount || u < eltCount) {
#if __CUDA_ARCH__ >= 700
        NVCC_PRAGMA_UNROLL_AUTO
        for (int v = 0; v < divUp(sizeof(T), 8); v++) {
          asm volatile("ld.relaxed.sys.v4.u32 {%0,%1,%2,%3},[%4];"
                       : "=r"(tmp[u][v].x), "=r"(tmp[u][v].y),
                         "=r"(tmp[u][v].z), "=r"(tmp[u][v].w)
                       : "l"(buf + u * eltStride + v * this->pitch)
                       : "memory");
        }
#else
        NVCC_PRAGMA_UNROLL_AUTO
        for (int v = 0; v < divUp(sizeof(T), 8); v++) {
          asm volatile("ld.volatile.v4.u32 {%0,%1,%2,%3},[%4];"
                       : "=r"(tmp[u][v].x), "=r"(tmp[u][v].y),
                         "=r"(tmp[u][v].z), "=r"(tmp[u][v].w)
                       : "l"(buf + u * eltStride + v * this->pitch)
                       : "memory");
        }
#endif
      }
    }

    bool okAll = true;
    NVCC_PRAGMA_UNROLL_AUTO
    for (int u = 0; u < MaxEltCount; u++) {
      NVCC_PRAGMA_UNROLL_AUTO
      for (int v = 0; v < divUp(sizeof(T), 8); v++) {
        if (u < MinEltCount || u < eltCount) {
          bool ok = tmp[u][v].y == this->epoch &&
                    tmp[u][v].w == this->epoch;
          okAll &= ok;
        }
      }
    }
    if (__builtin_expect(okAll, true)) break;
  }

  // testAbort is evaluated before the polling loads. If it observes abort,
  // that final test must not be counted as a polling/load round.
  uint64_t callRounds = uint64_t(callWraps) * 10000u + steps;
  if (aborted) callRounds -= 1;

  count.roundsTotal += callRounds;
  count.roundsMax = max(count.roundsMax, uint32_t(callRounds));
  count.calls += 1;
  count.wrapEvents += callWraps;
  count.aborted |= uint32_t(aborted);

  NVCC_PRAGMA_UNROLL_AUTO
  for (int u = 0; u < MaxEltCount; u++) {
    if (MinEltCount <= u && u == eltCount) break;
    union {
      T val;
      uint32_t u32[divUp(sizeof(T), 8)][2];
    };
    NVCC_PRAGMA_UNROLL_AUTO
    for (int v = 0; v < divUp(sizeof(T), 8); v++) {
      u32[v][0] = tmp[u][v].x;
      u32[v][1] = tmp[u][v].z;
    }
    elts[u] = val;
  }
}

Add a counted overload next to recvReduce(). It is identical to the original
except that both recvUnrolled calls route to recvUnrolledCounted and share the
same ncclAgxllPollCount record:

template <typename Coop>
template <int Unroll, typename Elt, typename EltToAcc, typename Reduce>
NCCL_DEVICE_INLINE auto ncclLLA2ASession<Coop>::recvReduceCounted(
    int eltStart,
    int eltCount,
    int eltStride,
    EltToAcc eltToAcc,
    Reduce reduce,
    ncclAgxllPollCount& poll)
  -> decltype(eltToAcc(nccl::utility::declval<Elt>())) {
  using Acc = decltype(eltToAcc(nccl::utility::declval<Elt>()));
  Acc acc;
  int i = 0;

  NVCC_PRAGMA_UNROLL_DISABLED
  for (; i + Unroll <= eltCount; i += Unroll) {
    Elt got[Unroll];
    this->template recvUnrolledCounted<Unroll>(
      eltStart + i * eltStride, Unroll, eltStride, got, poll);
    Acc acc0 = eltToAcc(got[0]);
    acc = i == 0 ? acc0 : reduce(acc, acc0);
    NVCC_PRAGMA_UNROLL_AUTO
    for (int j = 1; j < Unroll; j++) {
      acc = reduce(acc, eltToAcc(got[j]));
    }
  }

  if (i < eltCount) {
    Elt got[Unroll];
    this->template recvUnrolledCounted<1>(
      eltStart + i * eltStride, eltCount - i, eltStride, got, poll);
    Acc acc0 = eltToAcc(got[0]);
    acc = i == 0 ? acc0 : reduce(acc, acc0);
    NVCC_PRAGMA_UNROLL_AUTO
    for (int j = 1; j < Unroll - 1; j++) {
      if (i + j < eltCount) acc = reduce(acc, eltToAcc(got[j]));
    }
  }
  return acc;
}

AGxLL_R diagnostic call site:

  ncclAgxllPollCount poll = {};
  AccPack out = lla2a.template recvReduceCounted<8, Pack>(
    t, nRanks, nIterPacks,
    [&] __device__(Pack x) -> AccPack {
      return applyCast<T, Acc>(x);
    },
    [&] __device__(AccPack a, AccPack b) -> AccPack {
      return applyReduce(red, a, b);
    },
    poll);

  // Save only after endEpoch() into a separate diagnostic trace buffer:
  if (pollTrace != nullptr && traceIndex < pollTraceCapacity) {
    ncclAgxllPollTrace rec;
    rec.poll = poll;
    rec.rank = rank;
    rec.block = blockIdx.x;
    rec.thread = threadIdx.x;
    rec.epoch = epochIndex;
    pollTrace[traceIndex] = rec;
  }
*/
