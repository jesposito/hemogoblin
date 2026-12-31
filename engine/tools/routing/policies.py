#!/usr/bin/env python3
"""Which experts a host tier should keep. Usage: policies.py <ranking trace> <scored trace>

Replays the fetches a card pool leaves over (scored trace) through host tiers of several sizes:
least recently used from empty; the same started with the ranking trace's most fetched experts;
and a tier that pins the most fetched experts in a share of its slots, the rest least recently
used. The ranking never comes from the scored trace. 'ceiling' is the share of fetches that are
not an expert's first, the most any tier that starts empty can hold.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import read
from rank import fetched
from tiers import Lru

SLOT = 2_711_552  # bytes of one tier slot: the widest pair plus alignment, as opened on the card


def hits(stream, slots, pinned=(), seed=()):
    pinned = set(pinned)
    lru = Lru(max(1, slots - len(pinned)))
    lru.call(list(reversed(seed)))
    return sum(1 for k in stream if k in pinned or not lru.call([k]))


def first_calls(calls, n):
    seen, out = Counter(), []
    for block, ids in calls:
        if seen[block] < n:
            seen[block] += 1
            out.append((block, ids))
    return out


def main(rank_path, path):
    ranking, calls = read(rank_path), read(path)
    small = fetched(first_calls(calls, 32), 16)
    n = 8 * 10**9 // SLOT
    lru = Lru(n)
    passes = [sum(1 for k in small if not lru.call([k])) for _ in range(2)]
    print(f"First 32 calls a block, 16 card slots, 8 GB ({n} slots): {len(small)} fetches, {len(set(small))} different experts; "
          f"hits {passes[0]} then {passes[1]}; ceiling from empty {len(small) - len(set(small))}\n")
    print("Whole scored trace, share of fetches held (%):")
    print("card  tier    slots  ceiling   LRU  LRU seeded  pin 25%  pin 50%  pin 75%  pin 90%  pin all")
    for card in (16, 64, 224):
        order = [k for k, _ in Counter(fetched(ranking, card)).most_common()]
        stream = fetched(calls, card)
        share = lambda h: 100 * h / len(stream)
        for gb in (4, 8, 16):
            n = gb * 10**9 // SLOT
            row = [hits(stream, n), hits(stream, n, seed=order[:n])]
            row += [hits(stream, n, order[:int(n * p)], order[int(n * p):n]) for p in (0.25, 0.5, 0.75, 0.9)]
            row.append(sum(1 for k in stream if k in set_of(order, n)))
            print(f"{card:4d}  {gb:2d} GB  {n:5d}  {share(len(stream) - len(set(stream))):6.1f}  "
                  + "  ".join(f"{share(h):6.1f}" for h in row), flush=True)


_sets = {}


def set_of(order, n):
    key = (id(order), n)
    if key not in _sets:
        _sets[key] = set(order[:n])
    return _sets[key]


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
