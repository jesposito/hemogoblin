#!/usr/bin/env python3
"""Card and RAM never hold the same expert: a miss found in RAM changes places with the card's
least recently used one.

  exclusive.py <prompt trace> <chat trace>

RAM starts with a list of misses counted on the other conversations and the prompts, never on the
one scored; the card starts empty, as after another model's turn. Experts are packed tight. Reads
from the drive go to the card. What the card gives up goes to RAM, whose oldest is dropped if full.
For comparison `both`: RAM keeps a copy of what the card loads, as the engine's tier does.
"""
import sys
from collections import Counter, OrderedDict
from predict import read, prompts_of, turns_of
from memory import EXPERT, missing, rounds

BLOCKS = 28

class Memory:
    def __init__(self, slots, room, ranked, both=False):
        self.slots, self.room, self.both = slots, room, both
        self.ram = OrderedDict((k, 1) for k in reversed(ranked[:room]))
        self.card = {}

    def keep(self, key):
        self.ram[key] = 1
        if len(self.ram) > self.room: self.ram.popitem(last=False)

    def call(self, picks):
        """-> (experts from the drive, from RAM, copied from the card to RAM)"""
        drive = moved = back = 0
        for b, ids in picks.items():
            pool = self.card.setdefault(b, OrderedDict())
            for e in ids:
                if e in pool: pool.move_to_end(e); continue
                if self.ram.pop((b, e), None): moved += 1
                else: drive += 1
                if self.both: self.keep((b, e))
                pool[e] = 1
            while len(pool) > self.slots:
                old, _ = pool.popitem(last=False)
                if not self.both: self.keep((b, old)); back += 1
        return drive, moved, back

def feed(m, tokens, width):
    total = [0, 0, 0]
    for i in range(0, len(tokens), width):
        part = tokens[i:i + width]
        picks = {b: list(dict.fromkeys(e for t in part for e in t[b])) for b in part[0]}
        total = [a + b for a, b in zip(total, m.call(picks))]
    return total

def main():
    prompts = prompts_of(read(sys.argv[1]))
    chats = turns_of(read(sys.argv[2]))
    every = [(b, e) for b in chats[0][0][0][0] for e in range(512)]
    assert len(every) == BLOCKS * 512
    talks = [list(rounds(c)) for c in chats]
    mb = lambda n: n * EXPERT / 1e6
    for slots in (128, 288):
        base = [Counter(k for _, m in missing(list(rounds([(p, [])])), slots) for k in m) for p in prompts]
        own = [Counter(k for _, m in missing(t, slots) for k in m) for t in talks]
        def ranked(skip):
            n = Counter()
            for c in base + [c for i, c in enumerate(own) if i != skip]: n.update(c)
            return sorted(every, key=lambda k: (-n[k], k))
        lists = [ranked(i) for i in range(len(chats))]
        rest = BLOCKS * (512 - slots)
        print(f'\n{slots} slots a block, {mb(BLOCKS * slots) / 1e3:.1f} GB on the card; the other {rest} experts take {rest * EXPERT / 2**30:.1f} GiB')

        # 1. Everything held: the card starts with the list's first experts of each block.
        words = swaps = 0
        for talk, l in zip(talks, lists):
            m = Memory(slots, rest, [])
            for b, e in l:
                pool = m.card.setdefault(b, OrderedDict())
                if len(pool) < slots:
                    pool[e] = 1; pool.move_to_end(e, last=False)
                else: m.ram[b, e] = 1
            for reply, picks in talk:
                d, moved, _ = m.call(picks)
                assert d == 0
                if reply: words += 1; swaps += moved
        print(f'  1. everything held, card full: {swaps / words:.1f} swaps a reply token, {mb(swaps / words):.0f} MB each way')

        # 2. A first answer after another model's turn. 25 tokens: the end of a turn's prompt, then its
        # reply. 250 tokens: the start of a conversation's last turn, its earlier replies included.
        # 3. One long text: the scored conversation, then the others, then the prompts.
        whole = [[t for part in c[-1] for t in part] for c in chats]
        cases = {25: [(i, fed[-25:], said) for i, c in enumerate(chats) for fed, said in c if len(fed) >= 25],
                 250: [(i, w[:250], w[250:]) for i, w in enumerate(whole) if len(w) >= 280]}
        print('  GiB  design     25 tokens: prompt, 20 words, later a word | 250 tokens: same           | long text, MB a token in tokens 1-100, 101-200, 201-400, 401-800, 801-1600')
        for gib in (13, 16, 24):
            room = min(int(gib * 2**30 // EXPERT), len(every))
            for both in (True, False):
                line = f"  {gib:3}  {'both     ' if both else 'exclusive'}"
                for n, list_of in cases.items():
                    got = Counter()
                    for i, asked, said in list_of:
                        m = Memory(slots, room, lists[i], both)
                        got['prompt'] += feed(m, asked, 32)[0]
                        got['first'] += feed(m, said[:20], 1)[0]
                        got['rest'] += feed(m, said[20:], 1)[0]; got['words'] += len(said[20:])
                    k = len(list_of)
                    line += f" | {k} cases {mb(got['prompt'] / k):6.0f} {mb(got['first'] / k):5.0f} {mb(got['rest'] / max(got['words'], 1)):5.1f}" if k else ' | no case'
                spans, sums = ((0, 100), (100, 200), (200, 400), (400, 800), (800, 1600)), Counter()
                for i in range(len(chats)):
                    m = Memory(slots, room, lists[i], both)
                    text = [t for w in whole[i:] + whole[:i] for t in w] + [t for p in prompts for t in p]
                    reads = [m.call(t)[0] for t in text]
                    for a, b in spans: sums[a, b] += sum(reads[a:b]) / (b - a) / len(chats)
                print(line + ' | ' + '  '.join(f'{mb(sums[s]):5.1f}' for s in spans))

if __name__ == '__main__': main()
