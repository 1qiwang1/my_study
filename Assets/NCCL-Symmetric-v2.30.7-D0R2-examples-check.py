"""Original CPU abstraction: no CUDA, PTX memory-order or device validation."""
from collections import deque
assert 16 * 8192 == 64 * 2048 == 128 * 1024
assert [((f + 1) * 4 >> 16) * 256 for f in [32767, 65535]] == [512, 1024]
assert {t + 8 * r for r in range(4) for t in range(8)} == set(range(32))
for ranks, epochs in [(2, 5), (3, 5), (4, 5)]:
    initial = (0,) * ranks
    queue, seen = deque([initial]), {initial}
    while queue:
        state = queue.popleft()
        for rank, step in enumerate(state):
            if step == 2 * epochs:
                continue
            epoch = step // 2
            if step % 2 == 0:
                # Reuse parity half only after all peers completed epoch-2.
                if epoch >= 2:
                    assert all(s // 2 >= epoch - 1 for s in state)
            elif not all(s >= 2 * epoch + 1 for s in state):
                continue
            nxt = list(state)
            nxt[rank] += 1
            nxt = tuple(nxt)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    print(ranks, epochs, len(seen))
