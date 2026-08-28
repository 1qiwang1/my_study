// Diagnostic prototype for NCCL 2.30.7 AGxLL_R.
//
// Scope of this first reviewable version:
//   * 8 ranks
//   * one CTA
//   * one aligned 4 KiB epoch
//   * Pack == BytePack<8>
//
// This is deliberately kept outside the baseline NCCL checkout.  The trace
// pointer plumbing into ncclSymkDevWorkArgs is intentionally left to a second
// patch after the device-side protocol has been reviewed.

#pragma once

struct alignas(16) ncclAgxllBcastTraceRecord {
  uint64_t kernelEntry;
  uint64_t loadBegin;
  uint64_t loadDone;
  uint64_t bcastBegin;
  uint64_t bcastReturn;
  uint64_t recvVisible;
  uint64_t allPeersObserved;
  uint64_t reduceDone;
  uint64_t storeReturn;
  uint64_t epochDone;
  uint32_t payloadChecksum;
  uint32_t rank;
  uint32_t block;
  uint32_t thread;
  uint32_t epoch;
  uint32_t flags;
};

enum : uint32_t {
  ncclAgxllTraceValid = 1u << 0,
  ncclAgxllTraceUnsupportedConfig = 1u << 1,
};

struct ncclAgxllDependentStamp {
  uint64_t time;
  uint32_t checksum;
};

static __device__ __forceinline__ uint64_t ncclAgxllReadGlobalTimer() {
  uint64_t ans;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ans) :: "memory");
  return ans;
}

// The xor consumes both 32-bit halves produced by the preceding 64-bit load.
// The timer read is kept after that dependency marker in the same volatile PTX
// block.  checksum must eventually be written to the trace sink so that the
// dependency result remains externally observable.
static __device__ __forceinline__ ncclAgxllDependentStamp
ncclAgxllStampAfterPack8(BytePack<8> pack) {
  ncclAgxllDependentStamp ans;
  asm volatile(
    "{\n\t"
    "  xor.b32 %0, %2, %3;\n\t"
    "  mov.u64 %1, %%globaltimer;\n\t"
    "}\n"
    : "=r"(ans.checksum), "=l"(ans.time)
    : "r"(pack.u32[0]), "r"(pack.u32[1])
    : "memory");
  return ans;
}

// recvUnrolled() returns eight Pack values for the 8-rank experiment.  Fold
// every payload word into one live checksum before sampling recvVisible.  This
// makes recvVisible a payload-to-register boundary, not merely a point after
// the epoch comparison in source code.
static __device__ __forceinline__ ncclAgxllDependentStamp
ncclAgxllStampAfterRecv8(BytePack<8> const (&got)[8]) {
  uint32_t dep = 0;
  NVCC_PRAGMA_UNROLL_AUTO
  for (int r = 0; r < 8; r++) {
    asm volatile("xor.b32 %0, %0, %1;" : "+r"(dep) : "r"(got[r].u32[0]) : "memory");
    asm volatile("xor.b32 %0, %0, %1;" : "+r"(dep) : "r"(got[r].u32[1]) : "memory");
  }

  ncclAgxllDependentStamp ans;
  // Keep one final emitted ALU dependency in the same PTX block as the timer.
  asm volatile(
    "{\n\t"
    "  xor.b32 %0, %2, 0;\n\t"
    "  mov.u64 %1, %%globaltimer;\n\t"
    "}\n"
    : "=r"(ans.checksum), "=l"(ans.time)
    : "r"(dep)
    : "memory");
  return ans;
}

// This is the proposed traced specialization.  It is not a replacement for
// the production ncclSymkRun_AllReduce_AGxLL_R implementation.
template <template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclSymkRun_AllReduce_AGxLL_R_BcastTrace(
    ncclSymkDevWorkArgs const* args,
    ncclAgxllBcastTraceRecord* trace,
    size_t traceCapacity) {
  uint64_t const kernelEntry = ncclAgxllReadGlobalTimer();

  ncclSymkArgsHandler handler{args};
  ncclLLA2ASession<ncclCoopCta> lla2a(
    ncclCoopCta(), handler.comm, ncclTeamLsa(handler.comm), handler.lsaLLA2A,
    blockIdx.x, ncclSymkMaxThreads, /*multimem=*/false, handler.comm.lsaMultimem);

  // The barrier is an aggregate ACK.  A rank is allowed to arrive only after
  // every thread in its CTA has observed all eight current-epoch LL records.
  ncclLsaBarrierSession<ncclCoopCta> observedBar{
    ncclCoopCta(), handler.comm, ncclTeamTagLsa(), blockIdx.x};

  int const rank = handler.comm.rank;
  int const nRanks = handler.comm.nRanks;
  using Acc = typename ncclSymkAccumType<Red, T, /*nvls=*/false>::Type;
  using Pack = BytePack<8>;
  using AccPack = BytePack<8 * sizeof(Acc) / sizeof(T)>;
  constexpr int EltPerPack = 8 / sizeof(T);
  Red<Acc> red(handler.devWork->redOpArg);

  handler.singleWork<T>([&] __device__(int nElts, int, ncclSymPtr<T> inputPtr, ncclSymPtr<T> outputPtr) {
    int const nPacks = divUp(nElts, EltPerPack);
    T* input = (T*)inputPtr.localPtr();
    T* output = (T*)outputPtr.localPtr();
    bool const packAligned =
      8 <= alignof(T) ||
      (nElts * sizeof(T) | (uintptr_t)input | (uintptr_t)output) % 8 == 0;

    int const t = threadIdx.x;
    int const tn = ncclSymkMaxThreads;
    size_t const traceIndex = size_t(blockIdx.x) * blockDim.x + t;
    bool const canWriteTrace = trace != nullptr && traceIndex < traceCapacity;

    ncclAgxllBcastTraceRecord rec{};
    rec.kernelEntry = kernelEntry;
    rec.rank = rank;
    rec.block = blockIdx.x;
    rec.thread = t;
    rec.epoch = 0;

    // Keep the first implementation intentionally narrow.  All ranks take the
    // same branch because the tested collective configuration is uniform.
    bool const supported =
      nRanks == 8 && gridDim.x == 1 && blockDim.x == ncclSymkMaxThreads &&
      nPacks == tn && packAligned && sizeof(T) == 4 && sizeof(Pack) == 8;

    if (!supported) {
      rec.flags = ncclAgxllTraceUnsupportedConfig;
      if (canWriteTrace) trace[traceIndex] = rec;
      return;
    }

    int const nIterPacks = nPacks;
    rec.loadBegin = ncclAgxllReadGlobalTimer();

    Pack inp = loadPack<Pack>((Pack*)input, t, nPacks);
    ncclAgxllDependentStamp loadStamp = ncclAgxllStampAfterPack8(inp);
    rec.loadDone = loadStamp.time;
    rec.bcastBegin = loadStamp.time;

    lla2a.bcast(/*slot=*/nIterPacks * rank + t, inp);
    rec.bcastReturn = ncclAgxllReadGlobalTimer();

    // Observe all source ranks locally, but do not reduce yet.  This exposes
    // the exact boundary needed by the aggregate ACK barrier.
    Pack got[8];
    lla2a.template recvUnrolled</*MinEltCount=*/8, /*MaxEltCount=*/8>(
      /*eltStart=*/t,
      /*eltCount=*/nRanks,
      /*eltStride=*/nIterPacks,
      got);

    ncclAgxllDependentStamp recvStamp = ncclAgxllStampAfterRecv8(got);
    rec.recvVisible = recvStamp.time;
    rec.payloadChecksum = loadStamp.checksum ^ recvStamp.checksum;

    // arrive() begins with a CTA-local sync, so a rank cannot publish its
    // arrival until every CTA thread has completed recvUnrolled and the live
    // payload dependency above.  The cross-rank wait then acts as an aggregate
    // ACK.  acq_rel is intentionally stronger than the minimum rendezvous
    // order because this is the strict diagnostic variant.
    observedBar.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
    rec.allPeersObserved = ncclAgxllReadGlobalTimer();

    AccPack out = applyCast<T, Acc>(got[0]);
    NVCC_PRAGMA_UNROLL_AUTO
    for (int r = 1; r < 8; r++) {
      out = applyReduce(red, out, applyCast<T, Acc>(got[r]));
    }

    // Include the output cast in reduceDone, leaving storeReturn-reduceDone as
    // close as possible to the actual storePack issue path.
    Pack storeValue = applyCast<Acc, T>(out);
    ncclAgxllDependentStamp reduceStamp = ncclAgxllStampAfterPack8(storeValue);
    rec.reduceDone = reduceStamp.time;
    rec.payloadChecksum ^= reduceStamp.checksum;

    storePack((Pack*)output, t, nPacks, storeValue);
    rec.storeReturn = ncclAgxllReadGlobalTimer();

    lla2a.endEpoch(ncclCoopCta());
    rec.epochDone = ncclAgxllReadGlobalTimer();
    rec.flags = ncclAgxllTraceValid;

    // The trace write occurs after all timed stages.  For the one-epoch 4 KiB
    // experiment it cannot perturb a later epoch.
    if (canWriteTrace) trace[traceIndex] = rec;
  });
}
