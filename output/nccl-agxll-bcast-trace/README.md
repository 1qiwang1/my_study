# AGxLL_R bcast remote-observation trace prototype

This prototype selects an existing `ncclLsaBarrierSession` as an aggregate
ACK mechanism instead of allocating one ACK record per 8-byte LL slot.

The critical sequence is:

```text
source thread: bcast(data, epoch)
all destination threads: recvUnrolled() observes all current-epoch records
destination CTA: local sync inside observedBar.arrive()
all ranks: observedBar.sync(acq_rel)
source timestamp: allPeersObserved
```

For every source rank, `allPeersObserved` proves that every participating rank's
corresponding CTA reached a point after reading and validating all source LL
records.  It does not claim that data was physically written into peer HBM.
The completion point is peer-observable coherent memory plus a successful
payload load.

## Metrics

```text
pre_load_setup = loadBegin - kernelEntry
load_to_use = loadDone - loadBegin
bcast_issue = bcastReturn - bcastBegin
local_all_sources_visible = recvVisible - bcastBegin
bcast_all_peers_observed_upper = allPeersObserved - bcastBegin
aggregate_ack_overhead_tail = allPeersObserved - recvVisible
reduce_compute = reduceDone - allPeersObserved
store_issue = storeReturn - reduceDone
epoch_sync = epochDone - storeReturn
```

`bcast_all_peers_observed_upper` is intentionally named as an upper bound.  It
contains peer progress skew, destination polling, and the aggregate barrier ACK
cost.  It is stronger evidence than a source-side fence, but it is not a pure
one-way NVLink transaction latency.

## Review scope

The first version only accepts:

- eight ranks;
- one CTA of `ncclSymkMaxThreads` threads;
- one aligned 4 KiB epoch;
- the float32/sum path where `Pack` and `AccPack` are both eight bytes.

The baseline checkout on 172.31.128.219 is untouched.  After review, a separate
patch is still required to pass `trace` and `traceCapacity` through
`ncclSymkDevWorkArgs`, allocate/copy the trace buffer in the test harness, and
register or compile-select the traced specialization.

Before accepting measurements, inspect final sm90 SASS and verify:

1. `LD.E.64` feeds the dependency XOR before the `%globaltimer` read;
2. all eight received payloads feed the checksum before `recvVisible`;
3. the observed barrier occurs before reduction;
4. trace stores occur after all timed stages;
5. there are no unexpected local-memory spills.

