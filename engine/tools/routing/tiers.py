#!/usr/bin/env python3
"""Two replays of a hemo-trace 1 file. Usage: tiers.py <trace> [--chat]

1. A pinned host tier of capped size in front of the page cache: of the experts the card's
   small pools have to fetch, how many are already in pinned memory.
2. Borrowing card space for a voice turn: misses in the first tokens of a turn that starts with
   empty pools of 64, 128 or 224 slots, and what it costs to refill the lender afterwards.
"""
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import hottest, load

PAIR = 2_250_000  # bytes of one expert on the host, the average fetch measured on the card run
SLOT = 2_703_360  # bytes of one pool slot on the card (sized for the widest block)
REFILL = 7.5e9  # measured bytes per second, host to card


class Lru:
    def __init__(self, slots):
        self.slots, self.held = slots, OrderedDict()

    def call(self, keys):
        """Touch the resident keys first, then load the missing ones; -> the missing ones."""
        missing = [k for k in keys if k not in self.held]
        for k in keys:
            if k in self.held:
                self.held.move_to_end(k)
        for k in missing:
            if len(self.held) >= self.slots:
                self.held.popitem(last=False)
            self.held[k] = True
        return missing


def host_tier(prompts, card_slots, cap_bytes, warm):
    """-> (fetches from the host, of which found in the pinned tier), scored on held-out prompts."""
    blocks = sorted(prompts[0][0])
    fetched = found = 0
    for fold in (0, 1):
        train = [p for i, p in enumerate(prompts) if i % 2 == fold]
        test = [p for i, p in enumerate(prompts) if i % 2 != fold]
        tier = Lru(cap_bytes // PAIR)
        if warm:
            hot = hottest(train, blocks)
            rank = sorted(((n, b, e) for b in blocks for n, e in enumerate(hot[b])))
            # Least hot first, so the hottest are the last to be pushed out.
            tier.call([(b, e) for _, b, e in reversed(rank[:tier.slots])])
        pools = {b: Lru(card_slots) for b in blocks}
        for p in test:
            for tok in p:
                for b in blocks:
                    need = [(b, e) for e in pools[b].call(tok[b])]
                    fetched += len(need)
                    found += len(need) - len(tier.call(need))
    return fetched, found


def turn_misses(prompts, slots, tokens):
    """Mean misses over the first `tokens` tokens of a turn that starts with empty pools.
    A turn longer than a prompt runs on into the next prompt."""
    blocks = sorted(prompts[0][0])
    total = picks = 0
    for start in range(len(prompts)):
        stream = [tok for p in prompts[start:] + prompts[:start] for tok in p][:tokens]
        pools = {b: Lru(slots) for b in blocks}
        for tok in stream:
            for b in blocks:
                total += len(pools[b].call(tok[b]))
                picks += len(tok[b])
    return total / len(prompts), picks / len(prompts)


def main(path):
    prompts = load(path, '--chat' in sys.argv)
    blocks = sorted(prompts[0][0])
    used = len({(b, e) for p in prompts for tok in p for b in blocks for e in tok[b]})
    print(f"{len(prompts)} prompts, {sum(len(p) for p in prompts)} tokens, {used} distinct experts "
          f"({used * PAIR / 1e9:.1f} GB of {len(blocks) * 512 * PAIR / 1e9:.1f} GB)\n")
    print("1. Pinned host tier in front of the page cache (card pools of 16 slots a block; scored on")
    print("   the half of the prompts the tier's starting contents were not chosen from):")
    print("   cap    experts  hits, empty start  hits, started with the other half's hottest")
    for gb in (4, 8, 12, 16, 24):
        f, cold = host_tier(prompts, 16, gb * 10**9, False)
        _, warm = host_tier(prompts, 16, gb * 10**9, True)
        print(f"   {gb:2d} GB  {gb * 10**9 // PAIR:6d}  {100 * cold / f:15.1f}%  {100 * warm / f:10.1f}%"
              f"   ({f / 2 / sum(len(p) for p in prompts) * 2:.0f} fetches a token)")
    print("\n1b. The same tier cut into uniform slots of the card's slot size (%d bytes, the widest pair)," % SLOT)
    print("    hits from an empty start, for card pools of 16, 64 and 224 slots a block (fetches a token in brackets):")
    for gb in (4, 8, 12, 16, 24):
        cells = []
        for card in (16, 64, 224):
            f, hit = host_tier(prompts, card, gb * 10**9 // SLOT * PAIR, False)
            cells.append(f"{100 * hit / f:5.1f}% ({f / sum(len(p) for p in prompts):5.1f})")
        print(f"   {gb:2d} GB  {gb * 10**9 // SLOT:6d} slots  " + "  ".join(cells))
    print("\n2. Borrowing card space for a voice turn (pools start empty; 16 slots are the voice model's own):")
    print("   slots  borrowed   refill   misses in the first 20 / 50 / 100 tokens (of picks)   MB fetched")
    for slots in (16, 64, 128, 224):
        borrowed = (slots - 16) * len(blocks) * SLOT
        cells, mb = [], []
        for n in (20, 50, 100):
            m, picks = turn_misses(prompts, slots, n)
            cells.append(f"{m:5.0f} ({100 * m / picks:4.1f} %)")
            mb.append(f"{m * PAIR / 1e6:5.0f}")
        print(f"   {slots:5d}  {borrowed / 1e9:5.2f} GB  {borrowed / REFILL:5.2f} s  {' / '.join(cells)}   {' / '.join(mb)}")
    print("\nNo turn in this trace is 100 tokens long: the 100-token column runs on into the next prompt.")


if __name__ == "__main__":
    main(sys.argv[1])
