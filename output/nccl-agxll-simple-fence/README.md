# Minimal AGxLL_R bcast fence trace

The measured values are:

```text
bcast_issue = bcastReturn - bcastBegin
bcast_fence_tail = bcastSysFenced - bcastReturn
bcast_sys_fenced = bcastSysFenced - bcastBegin
```

`bcast_sys_fenced` means that the calling CUDA thread has crossed a
system-scope ordering/visibility boundary for its earlier bcast stores.  It
does not prove that a peer thread has already loaded the LL record.

All active threads execute the fence.  For the first 4 KiB, one-CTA experiment,
the report can retain all 512 thread records or reduce them into 16 per-warp
records after collection.  The CTA envelope is:

```text
cta_bcast_begin = min(thread.bcastBegin)
cta_bcast_sys_fenced = max(thread.bcastSysFenced)
cta_bcast_sys_fenced_span = cta_bcast_sys_fenced - cta_bcast_begin
```

This version deliberately contains no remote ACK, no extra cross-rank barrier,
and no changes to `recvReduce()`.

## Full major-phase version

See `agxll_full_phase_trace_source.cuh`. Its raw per-thread intervals are:

```text
pre              = loadBegin       - kernelBegin
load             = loadDone        - loadBegin
bcast_issue      = bcastReturn     - loadDone
bcast_fence_tail = bcastDone       - bcastReturn
bcast_completed  = bcastDone       - loadDone
recv_reduce      = recvReduceDone  - bcastDone
store_issue      = storeReturn     - recvReduceDone
store_fence_tail = storeDone       - storeReturn
store_completed  = storeDone       - recvReduceDone
end_epoch        = endEpochDone    - storeDone
```

`loadDone` and `recvReduceDone` use a dependency consume so the timestamp
cannot be placed before production of the returned pack. `bcastDone` and
`storeDone` include `__threadfence_system()` and therefore measure a stronger
source-side completion/visibility proxy instead of merely timing the inline
function's return. They still do not prove that a peer consumer has executed a
load. `end_epoch` includes CTA arrival skew and barrier/session-finalization
cost.

## recvReduce polling rounds

See `agxll_recvreduce_poll_counter_source.cuh`. One polling round means one
execution of the `recvUnrolled()` while-body: load every active LL slot in that
batch and test both epoch fields. With `Unroll=8`, an 8-rank recvReduce normally
has one polling call; a 16-rank recvReduce normally has two calls. Therefore the
trace keeps `roundsTotal`, `roundsMax`, and `calls` instead of reporting one
ambiguous scalar.

The original `testAbort()` already increments `steps` every polling attempt and
resets it every 10,000 attempts. The counted version reuses that increment and
adds only a wrap counter on the existing 10,000-step slow path. This minimizes
hot-loop perturbation, but it is still a diagnostic build: the extra live state
can change register allocation, so phase latency must come from the separate
timing build. Compare generated SASS/register count before accepting the poll
distribution as non-perturbing.
