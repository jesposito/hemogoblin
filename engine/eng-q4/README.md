# eng-q4

The Qwen4Exp model put together from its pieces (`eng-arch/SPEC.md` build items 1, 10 and 11).

- `q4.bind(arch, Files { first, second, addon })` turns the mapped files into named matrix
  views. Every large tensor stays as stored, a `quant.Matrix` over the mapping; small F32
  tensors (norms, convolution taps, decay terms) are decoded. `arch` comes from `arch.describe`
  for one file or `arch.split` for the two shards.
- `q4.State.new(model, slots)` holds what one sequence keeps between tokens: recurrent state or
  keys and values per cache slot, the n-gram window, scratch.
- `model.start(tokens)` gives the four-stream residual; `model.block(mut state, phys, slot,
  tokens, mut x, workers)` runs one block on a run of tokens: n-gram embedding where the block
  has one, attention mixer, recurrent or indexed attention, injection, feed-forward mixer,
  experts, injection. `model.logits(mut state, x, mut out, workers)` is the output head.
- `model.eval(mut state, tokens, workers)` runs every block once and returns the last logits.
  `model.hidden(...)` returns every token's finished residual instead, and
  `model.embedding(token, mut out)` one unscaled embedding row. `state.clone()` is a snapshot to
  replay from.
- `q4.bind_loop(arch.loop_plan(arch, addon, passes)?, files)` binds the loop add-on for two or
  more passes. `model.looped(loop, mut state, tokens, workers)` is `eval` with the core blocks
  repeated: `model.enter` makes each extra pass's starting residual, `model.steer` applies the
  cross-pass mixer before the blocks that have one, and `loop.slot` gives every repeat its own
  cache slot. `State.new(model, loop.slots)`.

The pieces are `q4moe` (mixer, experts, head), `recurrent`, `attention` and `q4_ple`, all taking
weights through `forward.Mat`.

## Checked

`blood check . && blood lint . && blood test .` Against llama.cpp 4066b9d with the loop patch on
the fabricated `models/ref-qwen4/tiny.gguf` (64 wide, 4 streams, 4 blocks), plain mode: the
residual after every block for a 16-token prefill (largest difference 3.1e-6), all 16 rows of
logits (1.5e-6), and the same logits fed one token a call (9.5e-7). Without the folder the tests
print a skip note.

Two and three passes against the `loop2` and `loop3` dumps: each entry residual, the mixer
before block 3 on each pass, the residual after every slot (largest difference 8.5e-6), all
prefill logits (3.8e-6) and decode logits through `looped` (2.7e-6). Two mutations each fail
these tests: using plane 0 on every pass, and letting a repeat share the first pass's slot.

The quantised fixture `models/ref-qwen4/quant/tiny.gguf` (IQ3_S, IQ4_XS, Q4_K, Q8_0, Q6_K,
IQ4_NL, BF16), left quantised in the mapping, against llama.cpp's dumps for the decoded copy
in `exact/`: plain, two and three passes, prefill and decode, largest difference 1.1e-5.

`bind` checks every tensor it binds against the sizes in the header settings and names the
first one that is missing or misshapen. With `Q4_FIRST`, `Q4_SECOND` and `Q4_LOOP` set to the
two Qwen4-35B shards and the loop add-on, one test binds the real model through `arch.split`
with `Files { decode: false }`, which reads no weight byte of the shards: 40 blocks, 4 streams
of 2048, vocabulary 248320, and the loop plans for 2 and 3 passes (blocks 12..28, 56 and 72
slots, omega 0). Of the 912 tensors, 882 are bound; the 30 left are block 40, the draft
(NextN) block, which ordinary logits do not use.

## Real weights

`smoke_tests.blood` is the driver: `Q4_FIRST`, `Q4_SECOND`, `Q4_LOOP`, `Q4_IDS` (prompt token
ids), `Q4_PASSES`, `Q4_STEPS`, run with `BLOOD_TEST_TIMEOUT_MS=2400000 blood test . --release
-k "real weights" --show-output`. It prints greedy ids, top-5 logits and seconds a step, and
checks that one token a call gives the prefill's logits. `Q4_TAPS=dir` compares each block's
residual with llama.cpp dumps in that folder.

One run each on the Qwen4-35B shards, CPU, 8 threads, an 8-id prompt and 8 greedy steps:
plain 0.29 to 0.34 s a token, three passes 0.50 to 0.63 s; prefill equals decode exactly in
both. llama.cpp 4066b9d with the loop patch on the same files took 0.13 and 0.24 s.

The outputs do not equal llama.cpp's on these files, and are not expected to: with quantised
weights llama.cpp also rounds the activations to 8 bits inside each dot product, and this
engine keeps them as floats. On the tiny fixture llama.cpp differs from itself by 0.03 after
block 0 and 0.2 after block 3 between the quantised file and its decoded copy. On the real
model the first greedy id agreed and the second did not (the prompt was arbitrary ids, with
near-tied candidates); each block, started from llama.cpp's own residual, came within 0.2 to
3.4 percent relative RMS of llama.cpp's output, with none standing out. That is consistent
with rounding and does not prove the real-size graph exact.

## Not done

- LoopCD is written (`loop.omega`) and never run: the add-on's table is zero and no dump has it
  on. Overriding passes or omega from main-model metadata or a command line is not wired.
- One sequence per `State`; no truncation (recurrent state cannot be rewound; clone instead).

## Blood limitations met

- A function that returns a borrowed view (`from { f }`) cannot be called with a temporary or
  local string among its arguments: lowering refuses with `BorrowedReturn` or `LenderKilled`.
  `bind` therefore resolves each name to a copyable `arch.Location` first (`find`) and makes
  the view from that (`view`).
- An enum whose variants hold borrowed matrices could not be returned either, so the recurrent
  and indexed weights live in two vectors with an index in each block.

For plain NextN verification on a state with one slot per target block, call
`model.verify(mut state, ids, workers)?` with a nonempty batch. Use
`v.hidden` for every residual row and `v.bytes()` for the rollback payload.
Immediately call `state.keep(model, move v, k)?` for 0 through ids.len()
accepted inputs. Full acceptance retains the live state. A shorter prefix
restores the selected recurrent matrices and convolution rows, undoes PLE
ring writes and truncates attention without copying KV or replaying tokens.

## Matching llama.cpp on quantised files

`Files { ggml: true }` binds the model with llama.cpp's arithmetic for quantised
weights: each dot product rounds the activations to 8 bits first, as ggml does, and
the recurrent blocks use ggml's order of operations. The default (`false`) keeps full
precision and is what the oracle tests at 1e-4 use.

On the quantised fixture against llama.cpp's own dumps, the largest differences move
from 0.031 to 6.0e-7 at block 0 and from 0.131 to 0.014 on the prefill logits. Later
blocks do not reach 1e-6: a last-digit difference going into a block can tip an 8-bit
rounding inside it, so the remaining gap is rounding noise that two builds of llama.cpp
would also show.

On the real model the switch does not bring the output closer to llama.cpp. Over four
runs of 32 tokens fed llama.cpp's own choices, exact mode picked the same token 125 times
of 128 and this mode 124. Exact is the default and the mode that gets tuned; this one
stays as a diagnostic.

## Real block shapes and long prompts

`models/ref-qwen4/geom` is an F32 model with the real model's block shapes. q4 equals
llama.cpp on it at 1e-4: plain, two and three passes, prefill and one token a call
(largest difference seen 3.5e-6 on the 16-token runs). The loop case there is slow, so it runs
only with `Q4_GEOM=1` and `--timeout 300`.

On 2105 and on 4200 tokens the largest difference is 4.4e-5, at token 1810. That one is a jump in
the model, not an error: the per-layer embedding gate is
`sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, which steps from 0.49975 to 0.50025 as `s`
crosses zero, and at that token `s` is within 1e-6 of zero. Any two engines can land on
different sides. Expect a few of these in a long prompt, each fading within about
eight tokens.

Past 2048 tokens the indexer keeps the 512 best-scoring groups of four tokens. Many
groups score exactly zero, and which of those stay is whatever `std::partial_sort`
leaves in llama.cpp's CPU top-k. `attention.top_pools` follows the same walk, so the
kept set is the same. llama.cpp on a GPU uses another top-k and may keep other tied
groups. The long test is gated because it takes minutes:
`Q4_LONG=1 blood test eng-q4 --release -k "4200 tokens"` (`Q4_LONG=2` for the 4200-token run).
