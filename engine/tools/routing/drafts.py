#!/usr/bin/env python3
"""Expert reads when several tokens are checked in one step.

  drafts.py <prompt trace> <chat trace>

288 card slots a block, empty at first; RAM filled from a list that leaves out the conversation
scored, and keeping a copy of what the card loads. The text is all conversations in a row, the
scored one first. A step checks `width` tokens and keeps some; the others still fetch. For those
stand the experts of the token at the same place in the unrelated prompts, which the text never
contains. Real wrong drafts are likelier to resemble the right token, so this is on the high side.
Times are arithmetic.
"""
import sys
from collections import Counter
from predict import read, prompts_of, turns_of
from memory import EXPERT, SLOT, COMPUTE, LINK, DRIVE, missing, rounds
from exclusive import Memory

SLOTS, MORE = 288, 0.0057  # s for each further token in a step, measured by the expert layer's owner

def main():
    prompts = prompts_of(read(sys.argv[1]))
    chats = turns_of(read(sys.argv[2]))
    every = [(b, e) for b in chats[0][0][0][0] for e in range(512)]
    base = [Counter(k for _, m in missing(list(rounds([(p, [])])), SLOTS) for k in m) for p in prompts]
    own = [Counter(k for _, m in missing(list(rounds(c)), SLOTS) for k in m) for c in chats]
    whole = [[t for part in c[-1] for t in part] for c in chats]
    wrong = [t for p in prompts for t in p]
    runs = []
    for i in range(len(chats)):
        n = Counter()
        for c in base + [c for j, c in enumerate(own) if j != i]: n.update(c)
        runs.append((sorted(every, key=lambda k: (-n[k], k)), [t for w in whole[i:] + whole[:i] for t in w]))

    def play(room, width=1, kept=1.0, split=300):
        """-> per kept token, before and after `split`: (from the drive, from RAM, steps)"""
        sums, tokens = Counter(), Counter()
        for ranked, text in runs:
            m, at, due = Memory(SLOTS, room, ranked, True), 0, 0.0
            while at < len(text):
                due += kept
                good = min(int(due + 1e-9), len(text) - at)
                due -= int(due + 1e-9)
                step = text[at:at + good] + [wrong[(at + j) % len(wrong)] for j in range(good, width)]
                drive, ram, _ = m.call({b: list(dict.fromkeys(e for t in step for e in t[b])) for b in step[0]})
                late = at >= split
                for name, v in (('drive', drive), ('ram', ram), ('steps', 1)): sums[late, name] += v
                tokens[late] += good
                at += good
        return [tuple(sums[late, n] / tokens[late] for n in ('drive', 'ram', 'steps')) for late in (False, True)]

    loose, tight = (lambda gib: int(gib * 2**30 // SLOT)), (lambda gib: int(gib * 2**30 // EXPERT))
    print(f'{len(runs)} orders of {len(runs[0][1])} tokens\n1. one token a step, experts a token: first 300 tokens drive, RAM | after them drive, RAM')
    for name, room in (('16 GiB', loose(16)), ('20 GiB', loose(20)), ('24 GiB', loose(24)), ('16 GiB tight', tight(16))):
        (d, r, _), (d2, r2, _) = play(room)
        print(f'   {name:13} {room:6} held   {d:5.1f} {r:5.1f} | {d2:5.1f} {r2:5.1f}')
    print('2. 16 GiB, experts for each token kept: first 300 tokens drive, RAM | after them drive, RAM | ms a kept token after them, and with further tokens free')
    for width, kept in ((1, 1.0), (2, 1.5), (2, 2.0), (3, 1.5), (3, 2.0), (3, 2.5), (4, 1.5), (4, 2.0), (4, 2.5)):
        (d, r, _), (d2, r2, s) = play(loose(16), width, kept)
        fetch = d2 * EXPERT / DRIVE + r2 * EXPERT / LINK
        print(f'   {width} checked, {kept} kept   {d:5.1f} {r:5.1f} | {d2:5.1f} {r2:5.1f} | {1e3 * (fetch + s * (COMPUTE + (width - 1) * MORE)):5.1f} {1e3 * (fetch + s * COMPUTE):5.1f}')

if __name__ == '__main__': main()
