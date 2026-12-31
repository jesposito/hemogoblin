#!/usr/bin/env python3
"""How predictable is expert routing? Reads a hemo-trace 1 file and prints four tables.

Usage: predict.py <trace> [--chat]

The trace lists expert-layer calls in the order the engine made them. A prompt is fed block by
block (each block's line repeats once per prompt token), generated tokens one at a time. So a
"pass" is a run of ascending blocks; its width is how often each block repeats; a pass wider
than one token starts a new prompt.
"""
import sys
from collections import Counter, defaultdict


class Turn(list):
    """The tokens of one prompt; `width` is how many of them were fed in the first pass."""
    width = 0


def read(path):
    lines = open(path).read().split("\n")
    assert lines[0] == "hemo-trace 1", "not a hemo-trace 1 file"
    return [(int(f[0]), [int(x) for x in f[1:]]) for f in (l.split() for l in lines[1:] if l)]


def prompts_of(calls):
    """-> list of prompts, each a list of tokens, each a dict block -> picked ids."""
    passes, i = [], 0
    while i < len(calls):
        runs, last = [], -1
        while i < len(calls) and calls[i][0] > last:
            block, j = calls[i][0], i
            while j < len(calls) and calls[j][0] == block:
                j += 1
            runs.append((block, [ids for _, ids in calls[i:j]]))
            last, i = block, j
        width = len(runs[0][1])
        assert all(len(r) == width for _, r in runs), "a pass with uneven block runs"
        passes.append([{b: r[t] for b, r in runs} for t in range(width)])
    out = []
    for p in passes:
        if len(p) > 1 or not out:
            out.append(Turn())
            out[-1].width = len(p)
        out[-1].extend(p)
    return out


def turns_of(calls):
    """For a chat trace, where every turn feeds the whole chat again and then generates:
    -> list of conversations, each a list of turns, each (prefill tokens, generated tokens)."""
    out, last = [], None
    for p in prompts_of(calls):
        # prompts_of starts a new prompt at every pass wider than one token: that pass is the prefill.
        width = p.width
        if last is None or width < last:
            out.append([])
        out[-1].append((p[:width], p[width:]))
        last = width
    return out




def load(path, chat=False):
    """The prompts of a trace. With `chat`, one prompt per conversation (all its turns joined),
    so that a split by prompt never puts one conversation on both sides."""
    calls = read(path)
    if not chat:
        return prompts_of(calls)
    return [[tok for fed, said in conv for tok in fed + said] for conv in turns_of(calls)]


def hottest(train, blocks):
    """block -> ids by how often the training prompts picked them, most first."""
    c = {b: Counter() for b in blocks}
    for p in train:
        for tok in p:
            for b in blocks:
                c[b].update(tok[b])
    return {b: [i for i, _ in c[b].most_common()] for b in blocks}


def cooccur(train, pairs):
    """pairs yields (key, given ids, target ids); -> key -> given id -> Counter of targets."""
    table = defaultdict(lambda: defaultdict(Counter))
    for key, given, target in pairs(train):
        for a in given:
            table[key][a].update(target)
    return table


def guess(table, key, given, hot, k):
    score = Counter()
    for a in given:
        for b, n in table[key][a].items():
            score[b] += n
    ranked = [b for b, _ in score.most_common()]
    seen = set(ranked)
    return (ranked + [h for h in hot if h not in seen])[:k]


def recall(picked, guessed):
    return len(set(picked) & set(guessed)) / len(picked)


def evaluate(prompts, pairs, target_block, ks=(10, 20, 40)):
    """Two folds: train on even prompts and score odd, then the reverse. -> k -> (model, baseline)."""
    blocks = sorted(prompts[0][0])
    got = {k: [0.0, 0.0, 0] for k in ks}
    for fold in (0, 1):
        train = [p for i, p in enumerate(prompts) if i % 2 == fold]
        test = [p for i, p in enumerate(prompts) if i % 2 != fold]
        hot, table = hottest(train, blocks), cooccur(train, pairs)
        for key, given, target in pairs(test):
            for k in ks:
                h = hot[target_block(key)]
                got[k][0] += recall(target, guess(table, key, given, h, k))
                got[k][1] += recall(target, h[:k])
                got[k][2] += 1
    return {k: (v[0] / v[2], v[1] / v[2]) for k, v in got.items()}


def layer_pairs(step):
    def pairs(prompts):
        for p in prompts:
            blocks = sorted(p[0])
            for tok in p:
                for n in range(len(blocks) - step):
                    yield (blocks[n], blocks[n + step]), tok[blocks[n]], tok[blocks[n + step]]
    return pairs


def token_pairs(prompts):
    for p in prompts:
        for t in range(1, len(p)):
            for b in p[t]:
                yield b, p[t - 1][b], p[t][b]


def runs(positions, gap):
    """Separate reads for experts at these positions when neighbours up to `gap` apart merge."""
    s = sorted(positions)
    return 1 + sum(1 for a, b in zip(s, s[1:]) if b - a > gap + 1)


def co_use_order(train, block):
    """Chain experts so that ones picked together sit together: start at the most picked,
    then keep appending the unplaced expert most often picked with the last few placed."""
    together, count = defaultdict(Counter), Counter()
    for p in train:
        for tok in p:
            ids = tok[block]
            count.update(ids)
            for a in ids:
                for b in ids:
                    if a != b:
                        together[a][b] += 1
    left = set(count)
    order = [count.most_common(1)[0][0]]
    left.discard(order[0])
    while left:
        score = Counter()
        for back, a in enumerate(reversed(order[-4:])):
            for b, n in together[a].items():
                if b in left:
                    score[b] += n / (back + 1)
        nxt = score.most_common(1)[0][0] if score else max(left, key=lambda x: count[x])
        order.append(nxt)
        left.discard(nxt)
    return order


def main(path):
    prompts = load(path, '--chat' in sys.argv)
    blocks = sorted(prompts[0][0])
    tokens = sum(len(p) for p in prompts)
    k = len(prompts[0][0][blocks[0]])
    print(f"{len(prompts)} prompts, {tokens} tokens, {len(blocks)} expert blocks, {k} experts picked a block")
    print(f"tokens per prompt: {[len(p) for p in prompts]}")
    print("Every score below trains on half the prompts and is scored on the other half, both ways.\n")

    same = [len(set(p[t][b]) & set(p[t - 1][b])) for p in prompts for t in range(1, len(p)) for b in blocks]
    print(f"1. Same block, previous token: {sum(same) / len(same):.2f} of {k} experts are the same "
          f"({100 * sum(same) / len(same) / k:.1f} %); none the same in {100 * same.count(0) / len(same):.1f} % of cases")

    def show(title, res):
        print(title)
        print("   guesses  co-use table  hottest only  gain")
        for kk, (m, b) in res.items():
            print(f"   {kk:7d}  {100 * m:11.1f}%  {100 * b:11.1f}%  {100 * (m - b):+5.1f}")

    print("\n2. Recall of a block's picks, guessed from an earlier block of the same token:")
    show("   from block L to L+1", evaluate(prompts, layer_pairs(1), lambda key: key[1]))
    show("   from block L to L+2", evaluate(prompts, layer_pairs(2), lambda key: key[1]))
    print("\n3. Recall of a block's picks, guessed from the same block of the previous token:")
    show("   token t-1 to t", evaluate(prompts, token_pairs, lambda key: key))

    print("\n4. Separate reads per cold token per bank tensor (all 10 experts of a block missing):")
    for gap in (0, 1, 3):
        today = shuffled = n = 0
        for fold in (0, 1):
            train = [p for i, p in enumerate(prompts) if i % 2 == fold]
            test = [p for i, p in enumerate(prompts) if i % 2 != fold]
            for b in blocks:
                order = co_use_order(train, b)
                place = {e: i for i, e in enumerate(order)}
                for p in test:
                    for tok in p:
                        today += runs(tok[b], gap)
                        # An expert never picked in training keeps a place of its own at the end.
                        shuffled += runs([place.get(e, len(order) + e) for e in tok[b]], gap)
                        n += 1
        note = "adjacent only" if gap == 0 else f"reading up to {gap} unwanted experts between"
        print(f"   {note:42s} file order {today / n:5.2f}   co-use order {shuffled / n:5.2f}   of {k}")
    print("\nSmall sample: a dozen prompts and a few hundred tokens. Treat every figure as a first look.")


if __name__ == "__main__":
    main(sys.argv[1])
