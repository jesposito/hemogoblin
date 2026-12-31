#!/usr/bin/env python3
"""A host tier with slots of several widths against one with equal slots.

  widths.py <prompt trace> <chat trace> <sizes: a line a block, "block up down" in bytes>

`equal`: every slot fits the widest expert. `widths`: the first 64 do, then each piece of 8 slots is
cut for the expert the list wants next, and a miss takes the least recently used slot that is wide
enough. `perfect`: any expert may take any place, only bytes count. As in the engine's filling, three
quarters of the slots keep the top of the list. Conversations, lists and rounds as in memory.py.
"""
import sys
from collections import Counter, OrderedDict
from predict import read, prompts_of, turns_of
from memory import missing, rounds

BLOCK, FIRST, PIECE = 4096, 64, 8

class Tier:
    """Classes of slots by width; each an order of use of the experts in it, oldest first."""
    def __init__(self, budget, ranked, width, equal):
        self.width, self.wide, self.left = width, max(width.values()), budget
        self.used, self.empty, self.where, self.kept, self.clock = {}, Counter(), {}, set(), 0
        self.grow(self.wide, FIRST)
        for k in ranked:
            if not self.free(k) and not self.grow(self.wide if equal else width[k], PIECE): break
            self.put(k, self.free(k))
        self.slots = len(self.where) + sum(self.empty.values())
        for k in ranked[:self.slots * 3 // 4]:
            # One wide slot must stay in use for others, or a wide miss would find none.
            c = self.where.get(k)
            if c is None or c == self.wide and len(self.used[c]) + self.empty[c] <= 1: continue
            self.used[c].pop(k); self.kept.add(k)

    def grow(self, w, n):
        if n * w + BLOCK > self.left: return False
        self.left -= n * w + BLOCK
        self.empty[w] += n; self.used.setdefault(w, OrderedDict())
        return True

    def free(self, k): return min((w for w, n in self.empty.items() if n and w >= self.width[k]), default=None)

    def put(self, k, w):
        self.empty[w] -= 1
        self.where[k] = w
        self.used[w][k] = self.clock

    def ask(self, k):
        """-> was it held"""
        self.clock += 1
        w = self.where.get(k)
        if w is not None:
            if k not in self.kept: self.used[w][k] = self.clock; self.used[w].move_to_end(k)
            return True
        w = self.free(k)
        if w is None:
            w = min((c for c, q in self.used.items() if c >= self.width[k] and q), key=lambda c: next(iter(self.used[c].values())))
            old, _ = self.used[w].popitem(last=False)
            del self.where[old]; self.empty[w] += 1
        self.put(k, w)
        return False

class Perfect:
    def __init__(self, budget, ranked, width, _):
        self.width, self.room, self.used, self.kept = width, budget, OrderedDict(), set()
        for k in ranked:
            if width[k] > self.room: break
            self.room -= width[k]; self.used[k] = 1
        self.slots = len(self.used)
        for k in ranked[:self.slots * 3 // 4]: del self.used[k]; self.kept.add(k)

    def ask(self, k):
        if k in self.kept: return True
        hit = k in self.used
        if hit: self.used.move_to_end(k); return True
        while self.width[k] > self.room: self.room += self.width[self.used.popitem(last=False)[0]]
        self.room -= self.width[k]; self.used[k] = 1
        return False

def main():
    prompts, chats = prompts_of(read(sys.argv[1])), turns_of(read(sys.argv[2]))
    # A range starts anywhere in a block, so each half needs one more than its length.
    halves = {int(b): (int(u), int(d)) for b, u, d in map(str.split, open(sys.argv[3]))}
    pages = lambda n: (n + 2 * (BLOCK - 1)) // BLOCK * BLOCK
    every = [(b, e) for b in chats[0][0][0][0] for e in range(512)]
    width = {(b, e): pages(halves[b][0]) + pages(halves[b][1]) for b, e in every}
    size = {k: sum(halves[k[0]]) for k in every}
    print('widths, blocks:', dict(sorted(Counter(width[b, 0] for b in halves).items())), 'all experts', round(sum(size.values()) / 2**30, 2), 'GiB')
    words = sum(len(said) for c in chats for _, said in c)
    print('slots GiB  design    held  | reply token: reads, MB from the drive | prompts: MB in all')
    for slots in (64, 288):
        calls = [list(missing(list(rounds(c)), slots)) for c in chats]
        base = [Counter(k for _, m in missing(list(rounds([(p, [])])), slots) for k in m) for p in prompts]
        own = [Counter(k for _, m in c for k in m) for c in calls]
        for gib in (8, 16, 20):
            for name, make, equal in (('equal', Tier, True), ('widths', Tier, False), ('perfect', Perfect, False)):
                reads, moved, held = Counter(), Counter(), 0
                for i, c in enumerate(calls):
                    n = Counter()
                    for x in base + [x for j, x in enumerate(own) if j != i]: n.update(x)
                    t = make(gib * 2**30, sorted(every, key=lambda k: (-n[k], k)), width, equal)
                    held = t.slots
                    for reply, miss in c:
                        for k in miss:
                            if not t.ask(k): reads[reply] += 1; moved[reply] += size[k]
                print(f'{slots:5} {gib:3}  {name:8} {held:6}  | {reads[True] / words:6.1f} {moved[True] / words / 1e6:7.1f} | {moved[False] / 1e6:8.0f}')

if __name__ == '__main__': main()
