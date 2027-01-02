# eng-nano-gpu: the Nano target on the card

`nano_gpu` composes the Nano model on one `eng_gpu.Session` from the GPU leaves:
`nano_delta_gpu` (GDP mixer), `nanoattn_gpu` (sparse attention) and `nanomoe_gpu` (experts).
The three residual streams stay on the device between blocks. The CPU reference is `nano`
(../eng-nano).

```blood
let m = nano.bind(arch.describe(file.metadata()?, file.tensors())?, nano.File { bytes: file.bytes(), kernel: .Ordered })?
let bytes = nano_gpu.required(m, capacity) + nano_gpu.state_bytes(m, capacity, history, slots)?
let s = eng_gpu.new_session(bytes + margin)?
let g = nano_gpu.upload(mut s, m, capacity, history)?  // most tokens a call, most a sequence
let st = nano_gpu.State.new(mut s, g, m, slots)?       // one sequence; slots: experts kept a block
let logits = g.eval(mut s, m, mut st, ids)?            // last row; g.prefill gives every row
let next = g.greedy(mut s, m, mut st, [id])?           // argmax on the device, one u32 back
st.reset()?                                            // new prompt; the expert pools keep what they hold
```

`m` and its mapping must outlive `g` and `st`. Two things still come from the mapping on each
call: the embedding rows, and any expert a token is routed to that no pool slot holds.

`slots` is how many experts each expert block keeps on the card, clamped to between the number
a token uses and all of them. A token routes to 10 experts in each of 28 blocks on the real
model, so a small pool evicts and refetches on every token: at 16 slots the real model ran at
2.5 tokens/s, at 224 slots the same sequence fetched nothing on its second pass.

`State.new(..., slots, ranked)` shares the same card memory among the blocks by need. `ranked`
names experts as (block, expert), most used first. Each block starts with half of `slots` and gets
one more for every expert the list names beyond that, until the memory of `slots` each is used up.
The results keep every bit. On the real model with 288 slots, 12 short answers missed 6.0 experts a
token where equal blocks missed 10.2, and a token took 12.21 ms where it took 12.66.

## Where each step runs

| Step | Runs |
|---|---|
| Embedding row into three streams | host row, one upload a call |
| Stream read and RMS norm, stream write with retention | device (`read_norm`, `write_streams`) |
| GDP mixer and its history | device (`nano_delta_gpu`) |
| Sparse attention and its cells | device (`nanoattn_gpu`) |
| Dense feed-forward: up, squared clamped activation, down | device |
| Experts: routing, chosen experts, shared expert | device (`nanomoe_gpu`); the chosen ids are read back each block to fetch absent experts |
| Head read, norm, logits, argmax | device |

In calls of up to 32 tokens an expert block runs on two streams. Its routed experts read the
state from before the mixer, so the mixer, its write, the second read and the shared expert run on
a second stream beside the router, the ids and the chosen experts. They join before the two
branches are added. The logits keep every bit. `State.aside` switches it off.

Kernels of this package are in `kernels/nano.cu`; `make ptx` rebuilds the embedded
`nano_ptx.blood`.

## How close to the reference, and why three kinds of claim

Sparse attention stores each key and value as BF16 and each indexer key as FP8. Rounding to
those codes is a step: an input that differs from the reference in its last bit can land a
stored code one step away, and one such code moves the attention output by up to about 5e-5
at real widths (measured on the CPU package by moving the input 1e-7: four of 6,144 codes
changed). The device adds a row's products in a different order than the reference, so its
floats differ in the last bit before the first store. After the first store an absolute bar on
every tap is therefore not something any device order can promise. The claims are:

- **Bit-exact:** nothing in the assembled model. (The leaves are tested on the reference's own
  inputs in their own packages, to 1e-4, and attention's stored codes are then all equal.)
- **Token-exact:** the attended cells, the expert ids and the greedy next id are the
  reference's, at every position of every fixture and on the real file.
- **Tolerance:** every tap before the first store is within 1e-4 absolute. After it, taps and
  logits are within 3e-4 of the tap's largest value, and at most 16 stored codes of a sequence
  differ from the reference's.

## Tests

All need a card and `HEMO_GPU_TEST=1`; without it they print that they skipped.

- `oracle_tests.blood`: `models/ref-nano` (all F32, d=64) and `models/ref-nano-quant` (stored
  encodings, d=256) against the pinned Strata host oracle. Every device tap of a 12-token
  prefill, the logits, 12 single steps, the public prefill and the device argmax, all to 1e-4
  absolute; the arena used stays inside `required + state_bytes`. Seen on an RTX 3090: 4.8e-7
  and 9.5e-7 on prefill, 2.4e-7 and 3.3e-7 on steps.
- `assembled_tests.blood` (also `NANO_GPU_GEOM=1`): `models/ref-nano/geom`, real widths, one
  GDP + dense block and one sparse attention + expert block. Asserts the three claims above,
  then runs the same model with one head read weight off by 2 % and asserts that it fails
  them. Seen: 1.7e-5 before the first store; 7.6e-5 of the tap's largest value after it; 7
  stored codes differ; cells, expert ids and greedy ids identical; logits 1.9e-5 of the
  largest logit. The wrong-gain run: 1.4e-3 and 1.5e-3.
- `window_tests.blood` (`NANO_GPU_FULL=1`, an announced window only): the real file. Feeds
  `NANO_IDS` then the CPU package's greedy ids `NANO_WANT` one at a time and asserts the
  card's next id is the CPU's at every step. Seen: 18 of 18.
- `profile_tests.blood` (`NANO_GPU_PROFILE=1`, a window only): the same sequence twice without
  clearing the pools, timed by block kind with a sync after each, with the driver's fetch,
  launch and sync counts. `NANO_MARGINS=1` prints the three
  largest logits at every step.
- `aside_tests.blood`: both small models with 1, 2, 3, 8 and 12 tokens a call, few card slots, with
  and without a host tier, 20 times each. Asserts the bits of one stream, and that every expert
  block of every call used the second one.
- `head_bench_tests.blood` (`NANO_GPU_BENCH=1`): the head's product at the real shape on made-up
  weights, exact and int8, with the difference.

## No int8 mode

There was one, with inputs rounded to 8 bits. It was removed: once the exact rows shared their
decoding, a prompt step of 32 tokens cost 1.042 times one of 31 with rounding and 1.039 times
without (31 is below the size at which it rounded), so no gain was left. Of 450 words after three
public texts it chose 446 as the exact mode did. One run, RTX 3090.

## Other hooks

- `State.routes` is a `routing.Recorder`, off by default. Switched on, every expert block's
  chosen ids are noted a token. `route_tests.blood` (`NANO_ROUTE_OUT=<file>`, a window only)
  writes a trace for prompts (`NANO_ROUTE_TEXT`, a prompt a line) or conversations
  (`NANO_ROUTE_CHAT`, turns a line, conversations parted by blank lines) run through the
  model's chat template. Later turns see the decoded answers encoded again, not the ids.
- `State.score_top`, zero by default. Above zero, every expert block also notes each token's
  that many best router scores in `State.scores`; the route test writes them with
  `NANO_ROUTE_SCORES=32`. It costs two downloads a block.
- `Model.prewarm(s, m, st, block, ids)` loads experts into a block's pool ahead of use.
- `State.workers`, zero by default: missing experts are loaded one by one, with the host asked
  to read ahead for the round's misses. Above zero, that many host threads gather a block's
  missing experts for one copy. Running a model therefore needs `load.Memory` and a tasks
  provider besides the driver.

## Speed, as measured so far

Real file, RTX 3090, 224 slots a pool (17.2 GB arena), single-token steps fed the CPU run's
ids, with every expert already on the card. The first two rows have no added syncs; the rest
come from the profile, which adds two a block, so they sum to more. Milliseconds a token, the
better of two runs.

| | exact |
|---|---|
| ms a token | 18.9 |
| tokens/s | 52.8 |
| greedy ids equal to the CPU's | 18 of 18 |
| experts (28 blocks) | 9.6 |
| GDP (32 blocks) | 6.5 |
| head | 1.7 |
| attention (8 blocks) | 1.2 |
| dense (4 blocks) | 0.7 |

A cold first pass over the same 18 calls fetches 1,863 experts, 4.18 GB. From a file not in the
page cache that took 7.9 s with read-ahead and 11.7 s without, one run each.

### Two streams

Real file, RTX 3090, 224 slots a pool, a host tier of 8 GiB, two public texts, 100 calls of each
size a pass, six passes each way in alternating order. Milliseconds a call, means:

| | one stream | two streams | saved |
|---|---|---|---|
| one token | 18.06 | 15.56 | 13.9 % |
| two tokens | 27.57 | 24.08 | 12.7 % |

Reading both texts, 640 tokens in all, medians of six passes each way, in milliseconds:

| | one stream | two streams | saved |
|---|---|---|---|
| 16 tokens a call | 5,453 | 5,010 | 8.1 % |
| 32 tokens a call | 5,026 | 4,634 | 7.8 % |

Two streams were faster in every neighbouring pair of passes at all four sizes, and every logit
compared had the same bits: 78,643,200 at one and two tokens, 335,544,320 at 16 and 32. Calls of
more than 32 tokens run on one stream and have not been compared.

### Long prompts in passes

With `fast` and a host tier, `upload` takes a `span`: a call may then hold that many tokens, 8,192 in the
server where the card plan fits and 4,096 otherwise, and goes block by block. Inside a block it runs in pieces of `capacity`, and each expert is
copied to the card at most once for all pieces. `cancelled` is asked before every block. Passes longer than 4,096 also ask halfway through routing and the finish and between expert rounds. `eval_keep` copies each recurrent layer at the given piece boundary and returns that place only after the whole pass succeeds. Attention history stays on the card and is truncated when the place is used. A call that was
stopped or failed leaves the sequence torn and wipes its partial copy; only `rewind`, `restore`, `reset` or `forget` makes it usable again.

Real file, RTX 3090, 288 slots a pool, a host tier of 16 GiB, one chat after the other. Seconds to the
first word, the time at the client, means of two runs each, in separate sessions. Both in fast mode. Before: calls of
256 tokens. Now: passes of 4,096 in pieces of 512, with the expert tiles and the two-pass recurrence.

| prompt tokens | before | now |
|---|---|---|
| 4,424, made-up diary | 13.3 | 3.7 |
| 16,855, made-up diary | 46.3 | 8.5 |
| 3,619, licence text | 12.7 | 2.8 |
| 14,433, licence text | 45.8 | 8.7 |

Measured on 1 January 2027, while the card's driver still held back its tensor cores. Runs on
2 January without that limit, in another test, took longer: 12.7 and 13.5 s for the 14,433 tokens, 9.6 and 9.7 s
for the 16,855.

Fast mode rounds, so a few answers use other words than exact mode. On 14 questions and 18 details to
be found in texts of 16,000 and 32,000 tokens it did as well as exact mode: 11 and 18 right, against 11 and 18.

### On real text, with experts missing

The figures above have every expert on the card, which a conversation does not. This is 128 words
written after a 388-token prompt, exact mode, public text, same words at every setting.

**The host tier was filled beforehand.** The run first read another text of 1,073 tokens, ranked the
experts by how often that text asked for them, and filled the tier in that order (2 to 4 s) before
the clock started. A fresh start does not have that: the tier then opens with 64 slots, about 166
MiB, and holds nothing. Measured at 288 slots with 8 GiB locked but empty, and the file outside the
page cache: the prompt in 7.0 s and 35.1 tokens/s; the same conversation again 2.9 s and 52.0. The
tier was full by the end of that second one, 15.9 s after the start of the first.

| slots a pool | host tier | tokens/s | missing a word | the prompt |
|---|---|---|---|---|
| 16 | 4 GiB | 10.8 | 131 | 6.5 s |
| 64 | 4 GiB | 17.7 | 72 | 5.2 s |
| 128 | 4 GiB | 21.8 | 46 | 4.2 s |
| 224 | 4 GiB | 36.9 | 22 | 3.8 s |
| 64 | 8 GiB | 22.1 | 72 | 4.7 s |
| 288 | 8 GiB | 50.5 | 14.5 | 3.1 s |

One run each on one RTX 3090; the last one gave 46.8 in an earlier run on a busy machine. Without a
tier the same prompt took 1.7 to 2.6 minutes from a file outside the page cache.

A new question of 26 tokens in that conversation, exact mode, 8 GiB tier, until its first word:

| | 64 slots | 288 slots |
|---|---|---|
| chat still on the card | 0.75 s | 0.45 s |
| chat restored, card slots empty | 0.84 to 0.98 s | 1.24 to 1.31 s |

The second row may be too good: the tier had met the question before. The same question straight
after its own answer takes 0.32 and 0.18 s, because its experts are still on the card; that is not
what a new question costs.

## Saving a conversation

`st.save(mut s)?` copies a conversation to host memory, `st.restore(mut s, saved)?` continues it
after the model has left the card and come back. The copy is only read, so one may start many
conversations. The new state may have another batch size, history or number of expert slots, as
long as the conversation fits. A copy that does not fit, is wiped or comes from another model shape
is refused and the present conversation stays; if the transfer itself fails, the state is empty.
Marks made before the save stay good. The copy does not know which weights made it: keep that with
it. It is never written to disk. `saved.wipe()` zeroes it.

The test saves after 7 of 12 tokens, closes the session and continues twice in a new one with
another batch size and slot count: the logits and the state are the same bit for bit, on the float
and the quantised reference model. It was not run on the real model, and no test
makes a transfer fail halfway. It needs `HEMO_GPU_TEST=1`.

## Filling empty card slots while idle

After loading, `st.fill_slots(mut s, path, ranked)?` takes experts as (block, expert), most used
first, for card slots that hold nothing; it needs an open host tier and returns "" or why it can
not. `fill_step` then does the slots first and the tier after them, 8 experts a step, so check for
a request before each step. Nothing is pushed out, on the card or in the tier: the reads go through
8 slots of locked memory of their own, freed at the end. The most used experts are given up last.

## Growing the host tier without a ranking

`fill` grows the tier only as its ranked list needs room. For a tier that fills by use alone, call
`grow_step` between calls until it returns false: each adds one piece of empty memory, reads
nothing and ranks nothing. `next_piece()` is what the next one would lock, to check against the
memory the machine should keep. `tier_slots()` gives the slots that hold an expert and all slots;
`tier_bytes()` is memory, used or not. Only misses fill the empty slots, so a short conversation
may never fill a large tier: do not wait for a full one before serving.

## Keeping the host tier while the model is away

`st.take_tier(mut s, identity)?` hands out the open tier before a state is dropped, and
`give_tier` puts it into the next state in place of `open_tier`, with every expert still in memory.
The counts behind `asked` start again at zero when it is taken, so read them first, and a filling
under way ends: call `fill` on the next state. The memory
belongs to the session: call `held.close(mut s)?` before closing that, when memory gets short, and
when conversations are to be forgotten, since which experts it holds follows from what was said.
A state gets the tier only with the `identity` of the model file it was taken with and experts at
the same places; otherwise it comes back, to be closed.

`open_held(mut s, m, path, tensors, identity, budget)` opens such a tier from the model file alone,
with no `State`: it can then be filled while another model has the card. `held.fill(ranked)`,
`fill_step`, `next_piece` and `slots` do there what `fill`, `fill_step`, `next_piece` and `tier_slots`
do on a state. A filling ends whenever the tier changes hands; call `fill` again, experts already
held are not read twice. `track_asked(false)`, on a state or a held tier, zeroes the
counts behind `asked` and stops counting; it stays with the tier, and a newly opened one counts.

## Forgetting a conversation

`g.forget(mut s, mut st)?` ends the conversation and writes zeroes over every buffer on the
card that was computed from it. Call `s.wipe_transfers()` once afterwards: it clears the shared
transfer memory and waits for the card. Only when both have succeeded are the bytes gone. If
either fails, some may remain; close the session, which frees all of it.
Weights stay, and so do the experts on the card and in the host tier. Which experts are held
is still a trace of what was asked; close the session to lose that too.

What it does not reach, and who must clear it:

- marks and saved copies;
- the prompt and answer as text or token ids, which the caller holds;
- anything the operating system wrote to swap, and any log or file the caller made.

The test forgets two different conversations and compares the whole arena after each, so a byte
of either left in any buffer shows. It needs `HEMO_GPU_TEST=1`.

## Not done

- One sequence a state, and the pools belong to the state: a second sequence would hold its own.
- Speculative decoding hooks.
- The gathered copy (`State.workers` above zero) has not been timed in the whole model.
- A long prompt has not been timed.
