#!/usr/bin/env python3
"""Checking several tokens in one batch. Usage: groups.py <chat trace>

Fetches needed when the generated tokens of a reply are run through the expert pools in groups
of 2, 4 or 8, against one token at a time with a pool of the same size. A group's experts are
touched together, so one that several tokens of the group pick is fetched once; a group whose
different experts do not fit a block's pool is cut into the largest runs that do.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import read, turns_of
from tiers import Lru


def fetches(convs, blocks, slots, group):
    total = rounds = 0
    for conv in convs:
        pools = {b: Lru(slots) for b in blocks}
        for prefill, said in conv:
            for tok in prefill:
                for b in blocks:
                    pools[b].call(tok[b])
            for at in range(0, len(said), group):
                for b in blocks:
                    run = []
                    for tok in said[at:at + group]:
                        if len(set(run) | set(tok[b])) > slots:
                            total += len(pools[b].call(list(dict.fromkeys(run))))
                            rounds += 1
                            run = []
                        run += tok[b]
                    total += len(pools[b].call(list(dict.fromkeys(run))))
                    rounds += 1
    return total, rounds


def main(path):
    convs = turns_of(read(path))
    blocks = sorted(convs[0][0][0][0])
    said = sum(len(s) for c in convs for _, s in c)
    print(f"{len(convs)} conversations, {said} generated tokens; pools carry on through a conversation\n")
    print("slots  group  fetches a token  of one-at-a-time  uploads a block per group")
    for slots in (16, 64, 224):
        alone, _ = fetches(convs, blocks, slots, 1)
        for group in (1, 2, 4, 8):
            f, rounds = fetches(convs, blocks, slots, group)
            per_group = rounds / len(blocks) / (said / group)
            print(f"{slots:5d}  {group:5d}  {f / said:15.1f}  {100 * f / alone:15.1f}%  {per_group:8.2f}")
    print("\nThree conversations, all still inside the model's thinking preamble: a small sample.")


if __name__ == "__main__":
    main(sys.argv[1])
