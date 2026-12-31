#!/usr/bin/env python3
"""How card slots and a host tier share the experts of a voice chat.

  memory.py <prompt trace> <chat trace>

Every conversation starts with empty card pools, kept from turn to turn, and a tier filled from a
list of misses counted on the other conversations and the prompts, never on the one scored. Later
misses replace the least recently used. A turn reads only its new tokens, 32 at a time.
Times are arithmetic from measured rates, not a run.
"""
import sys
from collections import Counter, OrderedDict
from predict import read, prompts_of, turns_of

EXPERT, SLOT = 2.244e6, 2711616
COMPUTE, LINK, DRIVE = 0.0135, 11.5e9, 2.33e9  # s a token, bytes/s from RAM, bytes/s from the drive

def rounds(chat):
    """-> (is it reply, experts by block) for each call."""
    seen = 0
    for fed, said in chat:
        new = fed[seen:]
        for i in range(0, len(new), 32):
            yield False, {b: list(dict.fromkeys(e for t in new[i:i + 32] for e in t[b])) for b in new[0]}
        for t in said: yield True, t
        seen = len(fed) + len(said)

def missing(calls, slots):
    pools, out = {}, []
    for reply, call in calls:
        miss = []
        for b, ids in call.items():
            pool = pools.setdefault(b, OrderedDict())
            for e in ids:
                if e in pool: pool.move_to_end(e)
                else: miss.append((b, e)); pool[e] = 1
            while len(pool) > slots: pool.popitem(last=False)
        out.append((reply, miss))
    return out

def tiered(calls, ranked, room):
    held = OrderedDict((k, 1) for k in reversed(ranked[:room]))
    count = Counter()
    for reply, miss in calls:
        for k in miss:
            hit = k in held
            count[reply, hit] += 1
            if hit: held.move_to_end(k)
            else:
                held[k] = 1
                if len(held) > room: held.popitem(last=False)
    return count

def main():
    prompts = [[(prompt, [])] for prompt in prompts_of(read(sys.argv[1]))]
    chats = turns_of(read(sys.argv[2]))
    every = [(b, e) for b in chats[0][0][0][0] for e in range(512)]
    words = sum(len(said) for c in chats for _, said in c)
    fresh = sum(1 for c in chats for reply, _ in rounds(c) if not reply)
    print(f'{len(chats)} conversations, {words} reply tokens, {fresh} prompt rounds of up to 32 tokens')
    print('slots  tier GiB  experts  a reply token: misses  from RAM  from drive  drive MB   tokens/s | tight: experts  drive MB  tokens/s')
    for slots in (16, 64, 128, 224, 288):
        base = [missing(list(rounds(p)), slots) for p in prompts]
        talk = [missing(list(rounds(c)), slots) for c in chats]
        counts = [Counter(k for _, m in t for k in m) for t in base + talk]
        lists = []
        for i in range(len(talk)):
            total = Counter()
            for j, c in enumerate(counts):
                if j != len(base) + i: total.update(c)
            lists.append(sorted(every, key=lambda k: (-total[k], k)))
        def score(room):
            n = Counter()
            for t, l in zip(talk, lists): n.update(tiered(t, l, room))
            ram, drive = n[True, True] / words, n[True, False] / words
            return ram, drive, 1 / (COMPUTE + ram * EXPERT / LINK + drive * EXPERT / DRIVE)
        for gib in (8, 12, 16, 20, 24, 28, 0):
            loose, tight = ((len(every),) * 2 if not gib else (int(gib * 2**30 // SLOT), int(gib * 2**30 // EXPERT)))
            loose, tight = min(loose, len(every)), min(tight, len(every))
            (r, d, v), (_, d2, v2) = score(loose), score(tight)
            print(f'{slots:5} {gib or "all":>9} {loose:8} {r + d:22.1f} {100 * r / (r + d):8.0f} % {100 * d / (r + d):9.0f} % {d * EXPERT / 1e6:9.0f} {v:10.1f} |'
                  f' {tight:14} {d2 * EXPERT / 1e6:9.0f} {v2:9.1f}')

if __name__ == '__main__': main()
