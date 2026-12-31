#!/usr/bin/env python3
"""Misses at the start of a reply. Usage: firsts.py <chat trace>

For every turn of a chat trace, taken as a reply that starts cold: misses while the prompt is
fed, in the first 20 generated tokens, and after them, for pools that start empty, start with
the most used experts of the OTHER conversations, or continue from the previous turn.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import hottest, read, turns_of
from tiers import PAIR, Lru

FIRST = 20


def run(pools, tokens, blocks):
    return sum(len(pools[b].call(tok[b])) for tok in tokens for b in blocks)


def main(path):
    convs = turns_of(read(path))
    blocks = sorted(convs[0][0][0][0])
    picks = len(blocks) * len(convs[0][0][0][0][blocks[0]])
    turns = sum(len(c) for c in convs)
    print(f"{len(convs)} conversations, {turns} turns; prompt tokens per turn {[len(f) for c in convs for f, _ in c]}, "
          f"{len(convs[0][0][1])} generated tokens a turn (the first comes from the prompt pass)\n")
    print("Misses per token (of %d picks). 'hot' pools start with the most used experts of the other conversations." % picks)
    print("slots  start      while feeding the prompt   first %d generated   later generated" % FIRST)
    for slots in (16, 64, 128, 224, 320):
        for start in ("empty", "hot", "previous turn"):
            fed = fed_n = first = first_n = later = later_n = 0
            for ci, conv in enumerate(convs):
                others = [[tok for f, s in c for tok in f + s] for cj, c in enumerate(convs) if cj != ci]
                hot = hottest(others, blocks)
                kept = None
                for ti, (prefill, said) in enumerate(conv):
                    if start == "previous turn":
                        if kept is None:
                            kept = {b: Lru(slots) for b in blocks}
                            run(kept, prefill + said, blocks)
                            continue
                        pools = kept
                    else:
                        pools = {b: Lru(slots) for b in blocks}
                        if start == "hot":
                            for b in blocks:
                                pools[b].call(list(reversed(hot[b][:slots])))
                    fed += run(pools, prefill, blocks); fed_n += len(prefill)
                    first += run(pools, said[:FIRST], blocks); first_n += len(said[:FIRST])
                    later += run(pools, said[FIRST:], blocks); later_n += len(said[FIRST:])
            cell = lambda m, n: f"{m / n:6.1f} ({100 * m / n / picks:4.1f} %, {m / n * PAIR / 1e6:4.0f} MB)"
            print(f"{slots:5d}  {start:13s}  {cell(fed, fed_n)}   {cell(first, first_n)}   {cell(later, later_n)}")
    print("\nEvery turn feeds the whole chat again, so later turns repeat earlier prompt text. Three conversations: a small sample.")


if __name__ == "__main__":
    main(sys.argv[1])
