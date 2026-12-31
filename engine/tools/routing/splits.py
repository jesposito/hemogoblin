#!/usr/bin/env python3
"""Uneven expert slots per block. Usage: splits.py <trace> [--chat]

For each total, hands out slots one at a time to the block whose misses drop most (floor 10 a
block), chosen on half the prompts, and scores the split on the other half against the equal
split. Both halves take a turn as the scored one.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import load
from tiers import PAIR, Lru

FLOOR, EXPERTS = 10, 512


def curve(prompts, block):
    """misses[s] for a pool of s slots, from least-recently-used stack distances."""
    stack, deeper = [], [0] * (EXPERTS + 2)
    for p in prompts:
        for tok in p:
            for e in tok[block]:
                depth = stack.index(e) + 1 if e in stack else EXPERTS + 1
                if depth <= EXPERTS:
                    stack.remove(e)
                stack.insert(0, e)
                deeper[depth] += 1
    # An access at depth d misses every pool smaller than d.
    misses, running = [0] * (EXPERTS + 1), 0
    for s in range(EXPERTS, -1, -1):
        running += deeper[s + 1]
        misses[s] = running
    return misses


def greedy(curves, total):
    split = {b: FLOOR for b in curves}
    for _ in range(total - FLOOR * len(curves)):
        best = max((b for b in curves if split[b] < EXPERTS), key=lambda b: curves[b][split[b]] - curves[b][split[b] + 1])
        split[best] += 1
    return split


def score(prompts, split):
    pools = {b: Lru(s) for b, s in split.items()}
    return sum(len(pools[b].call(tok[b])) for p in prompts for tok in p for b in split)


def main(path):
    prompts = load(path, '--chat' in sys.argv)
    blocks = sorted(prompts[0][0])
    halves = [[p for i, p in enumerate(prompts) if i % 2 == f] for f in (0, 1)]
    curves = [{b: curve(h, b) for b in blocks} for h in halves]
    tokens = sum(len(p) for p in prompts)
    print(f"{len(prompts)} prompts, {tokens} tokens, {len(blocks)} blocks; split chosen on one half, scored on the other, both ways\n")
    print("slots a block  equal: misses/token  MB/token   uneven: misses/token  MB/token   change")
    shown = {}
    for per in (16, 32, 64, 128, 224):
        equal = uneven = 0
        for f in (0, 1):
            split = greedy(curves[f], per * len(blocks))
            shown[(per, f)] = split
            equal += score(halves[1 - f], {b: per for b in blocks})
            uneven += score(halves[1 - f], split)
        e, u = equal / tokens, uneven / tokens
        print(f"{per:13d}  {e:18.1f}  {e * PAIR / 1e6:8.0f}   {u:19.1f}  {u * PAIR / 1e6:8.0f}   {100 * (u - e) / e:+5.1f} %")
    print("\nThe splits (slots for blocks " + " ".join(str(b) for b in blocks) + "), one line per half they were chosen on:")
    for (per, f), split in shown.items():
        print(f"{per:4d}/{f}: " + " ".join(f"{split[b]:3d}" for b in blocks))


if __name__ == "__main__":
    main(sys.argv[1])
