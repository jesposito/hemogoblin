#!/usr/bin/env python3
"""Experts ranked by how often a small pool has to fetch them.

  rank.py <trace> <slots>                      prints a hemo-routing 1 list, count = fetches
  rank.py <trace> <slots> --score <trace2> [--chat]
        picks a fixed set from <trace> for several byte budgets and reports the share of
        <trace2>'s fetches it covers, beside a least-recently-used tier of the same size.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import load, read
from tiers import PAIR, SLOT, Lru


def fetched(calls, slots):
    """-> the (block, expert) fetches of an empty pool of `slots` a block, in order."""
    pools, out = {}, []
    for block, ids in calls:
        out += [(block, e) for e in pools.setdefault(block, Lru(slots)).call(ids)]
    return out


def main(argv):
    slots = int(argv[2])
    rank = Counter(fetched(read(argv[1]), slots)).most_common()
    if "--score" not in argv:
        print("hemo-routing 1")
        for (block, expert), n in rank:
            print(block, expert, n)
        return
    test = fetched(read(argv[argv.index("--score") + 1]), slots)
    print(f"{len(rank)} experts fetched at least once in the first trace; {len(test)} fetches to cover in the second\n")
    print("budget   experts held (exact size / card-size slots)   fixed set from trace 1   least recently used, empty start")
    for gb in (4, 8, 12, 16):
        row = []
        for size in (PAIR, SLOT):
            n = gb * 10**9 // size
            fixed = {key for key, _ in rank[:n]}
            lru = Lru(n)
            hits = sum(1 for key in test if not lru.call([key]))
            row.append((n, 100 * sum(1 for key in test if key in fixed) / len(test), 100 * hits / len(test)))
        print(f"{gb:3d} GB   {row[0][0]:6d} / {row[1][0]:6d}   {row[0][1]:5.1f} % / {row[1][1]:5.1f} %   {row[0][2]:5.1f} % / {row[1][2]:5.1f} %")


if __name__ == "__main__":
    main(sys.argv)
