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
  launch and sync counts. `NANO_FAST=1` runs the int8 mode; `NANO_MARGINS=1` prints the three
  largest logits at every step.
- `head_bench_tests.blood` (`NANO_GPU_BENCH=1`): the head's product at the real shape on made-up
  weights, exact and int8, with the difference.

## The int8-activation mode

`upload(..., fast = true)` and `state_bytes(..., fast = true)` choose it for the whole model; it
is off by default and cannot be switched after upload, because the expert and attention work
areas are built for one mode. With it, the head, the dense feed-forward, the GDP matrices, the
expert products and the attention's `q` and output use the driver's `fast_rows` wherever it has
a kernel for the matrix type. The routers and the attention's K, V and indexer rows stay exact,
so the experts chosen for a given input and the stored codes for a given input do not change.
`exact_kinds(m)` names the types left exact for lack of a kernel (on the real file: the GDP's
BF16 `alpha` and `beta`). This mode is not exact: see the measured ids below. Without it,
attention sums K and V in the reference's order.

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

## Speed, as measured so far

Real file, RTX 3090, 224 slots a pool (17.2 GB arena), single-token steps fed the CPU run's
ids, with the profile's extra syncs, second (warm) pass.

| | exact | int8 activations |
|---|---|---|
| ms a token | 33.8 | 19.9 |
| tokens/s | 29.6 | 50.2 |
| greedy ids equal to the CPU's | 18 of 18 | 16 of 18 |
| experts (28 blocks) | 21.8 | 12.1 |
| GDP (32 blocks) | 6.8 | 5.1 |
| head | 3.4 | 1.0 |
| attention (8 blocks) | 1.2 | 1.2 |
| dense (4 blocks) | 0.6 | 0.5 |

The exact head in that run still used a kernel since removed; on the driver's product the head
alone measured 1.5 ms, not yet rerun inside the model. Which two positions differ in the int8
mode, and by what logit margin, has not been measured: `NANO_MARGINS=1` prints it. An earlier
cold pass fetched 1,863 experts, 4.18 GB, in 1.17 s with the file mostly in the page cache. A
cold disk has not been measured.

## Not done

- One sequence a state, and the pools belong to the state: a second sequence would hold its own.
- Speculative decoding hooks.
- Per-package choice of the int8 mode, to find which part moves the two ids.
- All of a block's missing experts in one copy.
