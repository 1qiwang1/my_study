#!/usr/bin/env python3
"""Bounded SPSC slot-reuse model, NOT a CUDA memory-model simulator.

Each action is sequentially consistent and indivisible. Publication ordering is
assumed. Only explicit slot credit is varied. Run with Python 3, no GPU required.
The model has no cache, weak ordering, atomics scope, async-copy or GPU scheduler.
"""
from collections import deque


def explore(capacity, epochs, use_credit):
    # (producer epoch/phase, consumer epoch/phase, payload, ready, done)
    # P: 0=write, 1=publish; C: 0=acquire, 1=read, 2=ack.
    zero = (0,) * capacity
    initial = (1, 0, 1, 0, zero, zero, zero)
    queue = deque([(initial, ())])
    seen = {initial}
    terminals = 0

    def updated(values, index, value):
        return values[:index] + (value,) + values[index + 1:]

    while queue:
        state, trace = queue.popleft()
        pe, pp, ce, cp, payload, ready, done = state
        if pe > epochs and ce > epochs:
            terminals += 1
            continue
        successors = []
        if pe <= epochs:
            slot = (pe - 1) % capacity
            if pp == 0:
                old = payload[slot]
                free = old == 0 or done[slot] == old
                if free or not use_credit:
                    event = f'P write e{pe} -> slot{slot}'
                    if not free:
                        return len(seen), trace + (event,), f'overwrite live e{old}'
                    successors.append(((pe, 1, ce, cp,
                                        updated(payload, slot, pe), ready, done), event))
            else:
                successors.append(((pe + 1, 0, ce, cp, payload,
                                    updated(ready, slot, pe), done), f'P release ready=e{pe}'))
        if ce <= epochs:
            slot = (ce - 1) % capacity
            if cp == 0 and ready[slot] == ce:
                successors.append(((pe, pp, ce, 1, payload, ready, done),
                                   f'C acquire ready=e{ce}'))
            elif cp == 1:
                if payload[slot] != ce:
                    return len(seen), trace + (f'C read e{ce}',), 'wrong payload generation'
                successors.append(((pe, pp, ce, 2, payload, ready, done), f'C read e{ce}'))
            elif cp == 2:
                successors.append(((pe, pp, ce + 1, 0, payload, ready,
                                    updated(done, slot, ce)), f'C release done=e{ce}'))
        if not successors:
            return len(seen), trace, 'nonterminal dead end'
        for nxt, event in successors:
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, trace + (event,)))
    assert terminals > 0
    return len(seen), (), None


def main():
    for capacity in (1, 2, 3):
        for epochs in (1, 4, 5):
            states, _, error = explore(capacity, epochs, True)
            assert error is None, (capacity, epochs, error)
            print(f'ACK capacity={capacity}, epochs={epochs}: {states} states, no violation')
    for capacity in (1, 2):
        states, trace, error = explore(capacity, 4, False)
        assert error and error.startswith('overwrite live'), (capacity, error)
        print(f'NO_ACK capacity={capacity}, epochs=4: counterexample ({states} states)')
        print('  ' + ' -> '.join(trace) + ' -> ' + error)
    print('PASS: 9 ACK cases and 2 expected counterexamples. CUDA/GPU not tested.')


if __name__ == '__main__':
    main()
