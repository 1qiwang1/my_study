// AGxLL_R major-phase timing prototype for NCCL 2.30.7.
//
// Device-side core only. The production kernel still needs a trace pointer and
// capacity passed through isolated work arguments before this can be compiled.

#pragma once

struct alignas(16) ncclAgxllPhaseTrace {
  uint64_t kernelBegin;       // function entry
  uint64_t loadBegin;         // all setup before load has finished
  uint64_t loadDone;          // loaded Pack is consumed by a dependency
  uint64_t bcastReturn;       // bcast() call returned
  uint64_t bcastDone;         // source thread crossed system-scope fence
  uint64_t recvReduceDone;    // returned AccPack is dependency-consumed
  uint64_t storeReturn;       // storePack() instructions have been issued
  uint64_t storeDone;         // output stores crossed system-scope fence
  uint64_t endEpochDone;      // CTA-wide endEpoch() returned
  uint32_t rank;
  uint32_t block;
  uint32_t thread;
  uint32_t epoch;
};

static __device__ __forceinline__ uint64_t ncclAgxllReadGlobalTimer() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}

// BytePack<N> exposes u64[]. Consuming every 64-bit lane prevents the compiler
// from placing the following timestamp before production of the Pack value.
// This adds only empty inline-asm dependencies; it does not add a GMEM access.
template <int Bytes>
static __device__ __forceinline__ void ncclAgxllDependentConsume(
    BytePack<Bytes> const& value) {
  static_assert(Bytes % 8 == 0, "AGxLL_R trace expects 8-byte lanes");
  #pragma unroll
  for (int i = 0; i < Bytes / 8; i++) {
    asm volatile("" :: "l"(value.u64[i]) : "memory");
  }
}

/*
Instrumented aligned-path skeleton inside
ncclSymkRun_AllReduce_AGxLL_R_impl<Red, T>().

The trace store is deliberately after endEpoch(). For the first experiment,
run exactly one full 4 KiB epoch (512 threads * 8 B) so each active thread
writes exactly one record and there is no later epoch to perturb.

  uint64_t const kernelBegin = ncclAgxllReadGlobalTimer();

  // Original handler/session/type setup remains unchanged here.
  ncclSymkArgsHandler handler{args};
  ncclLLA2ASession<ncclCoopCta> lla2a(...);
  ...

  handler.singleWork<T>([&] __device__(...) {
    // Original nPacks, pointers, alignment and CTA setup remains unchanged.
    ...
    int epochIndex = 0;

    if (__builtin_expect(packAligned, true)) {
      NVCC_PRAGMA_UNROLL_DISABLED
      while (0 < nPacks) {
        ncclAgxllPhaseTrace rec;
        bool const active = t < nPacks;

        if (active) {
          rec.kernelBegin = kernelBegin;
          rec.rank = rank;
          rec.block = blockIdx.x;
          rec.thread = threadIdx.x;
          rec.epoch = epochIndex;

          int const nIterPacks = min(nPacks, tn);

          // [0] PRE: function entry -> immediately before loadPack().
          rec.loadBegin = ncclAgxllReadGlobalTimer();

          // [1] LOAD: local symmetric input GMEM/L2 -> thread register Pack.
          Pack inp = loadPack<Pack>((Pack*)input, t, nPacks);
          ncclAgxllDependentConsume(inp);
          rec.loadDone = ncclAgxllReadGlobalTimer();

          // [2a] BCAST issue/return boundary.
          lla2a.bcast(nIterPacks * rank + t, inp);
          rec.bcastReturn = ncclAgxllReadGlobalTimer();

          // [2b] BCAST source-completion proxy. Every active producer thread
          // must execute this; a thread-0-only fence is insufficient.
          __threadfence_system();
          rec.bcastDone = ncclAgxllReadGlobalTimer();

          // [3] RECV_REDUCE: includes LL polling, peer loads and reduction.
          AccPack out = lla2a.template recvReduce<8, Pack>(
            t, nRanks, nIterPacks,
            [&] __device__(Pack x) -> AccPack {
              return applyCast<T, Acc>(x);
            },
            [&] __device__(AccPack a, AccPack b) -> AccPack {
              return applyReduce(red, a, b);
            });
          ncclAgxllDependentConsume(out);
          rec.recvReduceDone = ncclAgxllReadGlobalTimer();

          // [4a] STORE issue/return boundary.
          storePack((Pack*)output, t, nPacks, applyCast<Acc, T>(out));
          rec.storeReturn = ncclAgxllReadGlobalTimer();

          // [4b] STORE completion/visibility proxy for local output stores.
          __threadfence_system();
          rec.storeDone = ncclAgxllReadGlobalTimer();
        }

        // [5] END_EPOCH: all CTA threads participate; includes CTA skew/wait.
        lla2a.endEpoch(cta);
        uint64_t const endEpochDone = ncclAgxllReadGlobalTimer();

        // Commit only after the measured collective path. The real integration
        // must bounds-check traceIndex against traceCapacity.
        if (active && trace != nullptr) {
          rec.endEpochDone = endEpochDone;
          size_t const traceIndex =
            (size_t(blockIdx.x) * blockDim.x + threadIdx.x);
          if (traceIndex < traceCapacity) trace[traceIndex] = rec;
        }

        input += tn * EltPerPack;
        output += tn * EltPerPack;
        nPacks -= tn;
        epochIndex++;
      }
    }
  });
*/

