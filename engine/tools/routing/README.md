# Routing prompts and replay scripts

Twelve short prompts, one per line, used to record which experts the voice model's router
picks on varied text: explanation, fiction, a public-domain opening line (Jane Austen, 1813),
code, history, translation, arithmetic, a recipe, a comparison table, verse, a technical
walk-through and a supportive conversation. All other lines were written for this file.

Each prompt goes through the model's chat template and the model then generates a fixed
number of tokens. Twelve prompts are enough to see how routing spreads over kinds of text and
too few to stand for one person's real use: treat the pool sizes they suggest as a first cut.

## conversations.txt

Four conversations of three user turns each, separated by blank lines: gardening advice, a
public-domain sentence (Abraham Lincoln, 1863) explained and restyled, code with follow-ups,
and a speech drafted and revised. Everything except the quoted sentence was written for this
file. The model answers each turn with the earlier turns and its own answers in the context,
so the trace covers follow-up turns and text well past the opening of the model's thinking.

## The scripts

`predict.py <trace>` prints how predictable the routing is; `tiers.py <trace>` replays a
pinned host tier of capped size and a voice turn on borrowed card space. Both read a
`hemo-trace 1` file, use the CPU only and finish in under a minute.

`misses.py <trace> <slots> <block>...` writes the experts an empty pool of that size has to
fetch, call by call, for a fetch bench.

`splits.py <trace>` compares an equal slot count per block with a greedy uneven split of the
same total, chosen on half the prompts and scored on the other half.

`memory.py <prompt trace> <chat trace>` replays card slots and host tier sizes together and
estimates the drive reads and speed of each combination.

`policies.py <ranking trace> <scored trace>` compares what a host tier should keep: least
recently used, the same started with popular experts, or a kept share of them.

`rank.py` writes the experts fetched most, `firsts.py` counts the misses of a turn's first
generated tokens, and `groups.py` counts distinct experts when tokens run together. Each
script's opening comment gives its arguments.

The traces these scripts read are recorded from a model on the card and are not part of the
repository. Record one with the engine's routing recorder (`eng-routing`).

`openings.py <prompt trace> <chat trace>` asks whether a tier list made from the beginnings of
chats saves drive reads before the first word. `exclusive.py` compares card and RAM with and
without duplicates, `widths.py` slots of several widths, and `drafts.py` the experts fetched when
several tokens are checked in one step.
