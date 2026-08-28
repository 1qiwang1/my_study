// Minimal AGxLL_R bcast timing prototype for NCCL 2.30.7.
//
// This file only implements the device-side timing block.  The traced kernel
// must receive `trace` and `traceCapacity` through separate host plumbing.
// The production AGxLL_R checkout is not modified by this prototype.

#pragma once

struct alignas(16) ncclAgxllBcastFenceTrace {
  uint64_t bcastBegin;
  uint64_t bcastReturn;
  uint64_t bcastSysFenced;
  uint32_t rank;
  uint32_t block;
  uint32_t thread;
  uint32_t epoch;
};

static __device__ __forceinline__ uint64_t ncclAgxllGlobalTimer() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}

// Call this block in place of the original two-line bcast sequence:
//
//   Pack inp = loadPack<Pack>(...);
//   lla2a.bcast(..., inp);
//
// Every active thread must execute __threadfence_system().  A fence executed
// only by thread 0 would not order the stores issued by the other threads.
template <typename Lla2a, typename Pack>
static __device__ __forceinline__ ncclAgxllBcastFenceTrace
ncclAgxllTraceBcastSystemFence(
    Lla2a& lla2a,
    int slot,
    Pack inp,
    int rank,
    int epoch) {
  ncclAgxllBcastFenceTrace rec;
  rec.rank = rank;
  rec.block = blockIdx.x;
  rec.thread = threadIdx.x;
  rec.epoch = epoch;

  rec.bcastBegin = ncclAgxllGlobalTimer();

  lla2a.bcast(slot, inp);

  // This timestamp is the source-side instruction-return boundary.  It does
  // not prove that the peer has observed the store.
  rec.bcastReturn = ncclAgxllGlobalTimer();

  // Establish a system-scope ordering/visibility boundary for all bcast
  // stores previously issued by this CUDA thread.
  __threadfence_system();

  rec.bcastSysFenced = ncclAgxllGlobalTimer();
  return rec;
}

// Intended integration inside the existing aligned branch:
//
//   int epochIndex = 0;
//   while (0 < nPacks) {
//     ncclAgxllBcastFenceTrace rec;
//     bool active = t < nPacks;
//     if (active) {
//       int nIterPacks = min(nPacks, tn);
//       Pack inp = loadPack<Pack>((Pack*)input, t, nPacks);
//       rec = ncclAgxllTraceBcastSystemFence(
//         lla2a, nIterPacks * rank + t, inp, rank, epochIndex);
//       AccPack out = lla2a.template recvReduce<8, Pack>(...);
//       storePack((Pack*)output, t, nPacks, applyCast<Acc, T>(out));
//     }
//
//     lla2a.endEpoch(cta);
//
//     if (active && trace != nullptr) {
//       trace[blockIdx.x * blockDim.x + t] = rec;
//     }
//
//     input += tn * EltPerPack;
//     output += tn * EltPerPack;
//     nPacks -= tn;
//     epochIndex++;
//   }
