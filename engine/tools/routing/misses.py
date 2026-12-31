#!/usr/bin/env python3
"""Per-call missing expert lists for a fetch bench. Usage: misses.py <trace> <slots> <block>...

Replays the trace through an empty least-recently-used pool of <slots> for each named block
and prints, per expert-layer call in trace order, the ids the pool had to fetch:
'hemo-misses 1', then '<block> <id> <id> ...' (a call with nothing missing prints the block alone).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import read
from tiers import Lru

calls, slots, blocks = read(sys.argv[1]), int(sys.argv[2]), [int(b) for b in sys.argv[3:]]
pools = {b: Lru(slots) for b in blocks}
print("hemo-misses 1")
for block, ids in calls:
    if block in pools:
        print(block, *pools[block].call(ids))
