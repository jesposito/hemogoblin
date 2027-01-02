#!/usr/bin/env python3
"""Does a tier list made from the beginnings of chats save drive reads before the first word?

  openings.py <prompt trace> <chat trace> [slots] [experts in RAM]

The card starts empty, as after another model had it. Each text is scored with a list counted on
all the others: on everything they fetched, on their first tokens only, or on the first tokens
with the rest of the room filled by the usual list. Prints drive reads, RAM hits and milliseconds
for the first tokens of a text and for all of it. Times are arithmetic from fitted costs, not a run.
"""
import sys
from collections import Counter
from memory import missing, tiered
from predict import prompts_of, read, turns_of

DRIVE, RAM = 0.75, 0.16  # ms an expert, fitted on card runs
OPENING = 96

def calls(tokens):
    """One text as read by the engine: every token as prompt, 32 at a time."""
    return [(False, {b: list(dict.fromkeys(e for t in tokens[i:i + 32] for e in t[b])) for b in tokens[0]})
            for i in range(0, len(tokens), 32)]

def order(counts, every):
    return sorted(every, key=lambda k: (-counts[k], k))

def main(argv):
    slots, room = int(argv[3]) if len(argv) > 3 else 288, int(argv[4]) if len(argv) > 4 else 6328
    texts = [list(p) for p in prompts_of(read(argv[1]))]
    texts += [[t for fed, said in chat[:1] for t in fed + said] for chat in turns_of(read(argv[2]))]
    every = [(b, e) for b in texts[0][0] for e in range(512)]
    whole = [Counter(k for _, m in missing(calls(t), slots) for k in m) for t in texts]
    first = [Counter(k for _, m in missing(calls(t[:OPENING]), slots) for k in m) for t in texts]
    used = [Counter((b, e) for t in text for b in t for e in t[b]) for text in texts]
    print(f'{len(texts)} texts, {slots} slots, {room} of {len(every)} experts in RAM; lengths {[len(t) for t in texts]}')
    print('first tokens  list                    drive   RAM     ms')
    for length in (32, 64, OPENING, 10**6):
        for name, weigh in (('fetches of whole texts', lambda j: whole[j]), ('uses in whole texts', lambda j: used[j]),
                            ('uses in openings, rest', lambda j: Counter({k: 1000 * n for k, n in first[j].items()}) + used[j])):
            total = Counter()
            for i, text in enumerate(texts):
                counts = Counter()
                for j in range(len(texts)):
                    if j != i: counts.update(weigh(j))
                total.update(tiered(missing(calls(text[:length]), slots), order(counts, every), room))
            ram, drive = total[False, True] / len(texts), total[False, False] / len(texts)
            print(f'{"all" if length == 10**6 else length:>12}  {name:22} {drive:6.0f} {ram:5.0f} {drive * DRIVE + ram * RAM:6.0f}')

if __name__ == '__main__': main(sys.argv)
