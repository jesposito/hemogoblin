# q4_gpu

The Qwen4Exp model on one `eng_gpu.Session`, composed from the GPU pieces. The residual
streams stay on the device between blocks. It follows the CPU composition `q4`
([../eng-q4](../eng-q4/README.md)) call for call and uploads from a model `q4.bind` made, so
`q4` stays the one place that knows tensor names and shapes.

```blood
let m = q4.bind(arch, q4.Files { first, second, addon })?
let s = eng_gpu.new_session(bytes)?
let g = q4_gpu.upload(mut s, m, first, capacity)?            // capacity: most tokens a call
let st = q4_gpu.State.new(mut s, g, m, g.slots(), history)?  // history: most tokens a sequence
let logits = g.eval(mut s, m, mut st, tokens, workers)?      // or g.greedy(...) -> u32
```

- `upload` copies every tensor the main blocks and the head use into the arena in its stored
  encoding. `first` is the mapped file the blocks live in (the recurrent blocks are uploaded
  through `recurrent_gpu.upload_gguf`, which reads that file's own table).
- `g.start` decodes the tokens' embedding rows on the device into `g.x`, once per stream.
  `g.block(mut s, m, mut st, phys, slot, tokens, workers)` runs one block there: n-gram
  embedding where the block has one, attention mixer, recurrent or indexed attention,
  injection, feed-forward mixer, experts, injection. `g.logits(mut s, n, count)` leaves the
  last `count` tokens' logits in `g.scores`.
- `g.eval` returns the last token's logits; `g.greedy` picks the next token on the device and
  brings back one `u32` instead of `vocab` floats.
- `upload_loop(mut s, g, m, q4.bind_loop(..)?)` and `g.looped(mut s, m, loop, mut st, tokens,
  workers)` repeat the core as the loop add-on says, with `g.enter` and `g.steer` as in `q4`
  and their kernels in `kernels/q4.cu` (`make ptx` refreshes `q4_ptx.blood`). `State.new` then
  takes `loop.runs(g.layers)`.
- `State.new` is told which block each cache slot runs, and gives the recurrent cache and the
  attention cache only the slots of their own kind. `st.reset()` starts a new prompt.
- `upload(.., only: [3, 24])` uploads just those blocks, without embedding or head, to check
  real blocks beside other tenants of the card: put a residual in `g.x` and call `g.block`.
- `g.pick(mut s, n)` is the likeliest next token after a pass, chosen on the device;
  `g.greedy_all` returns one for every token of a pass, with the residuals left in `g.x`.
- The draft (NextN) block: `upload_draft(mut s, g, layer)` from a bound `nextn.Layer`,
  `DraftState.new(mut s, config, indexer, history)` with `len`, `reset` and `truncate`,
  `g.draft` (rows of `d.hidden` in, draft residuals out, logits in `g.scores`),
  `g.draft_catch_up` (history only) and `g.draft_greedy` (one step of a chain).

The pieces: `q4moe_gpu` (mixers, experts, head), `recurrent_gpu`, `q4_attn_gpu`, `q4_ple_gpu`.

## What still touches the host

- The n-gram table stays in the mapped file (`q4_ple_gpu.Table.Host`): the real one is 11.5 GB.
  Each token's gathered rows are decoded on the host and uploaded, 4 * `embed` floats.
- `State.new(.., history: 0)` runs indexed attention on the host through `attention`, with
  the mixer output and the branch crossing each call. It is the fallback, not the default.
- Token ids go up; logits or one token id come down.

## Checked

`blood check . && blood lint . && blood test .` (the GPU test skips without the gate).
`HEMO_GPU_TEST=1 blood test . --show-output`, on an RTX 3090, against llama.cpp 4066b9d with
the loop patch, on `models/ref-qwen4/tiny.gguf` (all F32) and on `quant/tiny.gguf` (IQ3_S,
IQ4_XS, Q4_K, Q8_0, Q6_K, IQ4_NL, BF16) against the dumps of its exact-float twin:

- plain: the starting residual (equal), the residual after every block, all 16 rows of
  prefill logits, and the logits fed one token a call;
- two and three passes: each entry residual, the mixer before block 3 on each pass, the
  residual after every slot, prefill logits, and step logits through `looped`;
- `greedy` one token a call gives the argmax of `eval`'s logits.

Largest difference 1.1e-5 (a loop slot of the quantised model); logits within 5.4e-6. The
same run with `Q4_GPU_ATTN=0` (host attention) also passes. The process peaked at 322 MiB.

The draft block (`draft_tests.blood`, same gate) against stock llama.cpp's MTP dumps on both
tiny models: the 16-row prefill and one row a call, hidden rows and logits, within 3.4e-6;
catch-up of 11 positions then the rest, and again after truncating back to 11; a 16-step
chain feeding itself gives llama.cpp's ids; `greedy_all` gives the argmax of every prefill row.

## Real weights

`Q4_GPU_REAL=1` with `Q4_FIRST`, `Q4_SECOND` and `Q4_DUMPS` (`real_tests.blood`) uploads four
blocks of the real model (1.82 GB, process peak 2258 MiB beside the live models) and runs
each from llama.cpp's residual for ids 1000 .. 8000 against the CPU package `q4` on the same
input, 8 tokens:

| block | kind | max abs diff from `q4` | largest value | one-token call |
| --- | --- | --- | --- | --- |
| 0 | recurrent, IQ3_S experts | 3.9e-7 | 1.36 | 1.16 ms |
| 1 | recurrent, n-gram embedding | 3.9e-7 | 1.36 | 2.0 ms |
| 3 | indexed attention, IQ3_S | 3.0e-7 | 1.37 | 3.4 ms |
| 24 | recurrent, IQ4_XS experts | 9.5e-7 | 22.1 | 0.95 ms |

One run; the times are host wall clock over 20 calls on a shared card. By them a token is
about 66 ms through 40 blocks: the mixers and experts are about 0.49 ms of each block.

`window_tests.blood` (`Q4_GPU_FULL=1`, run by `models/ref-build-eng-q4-moe/window-run.sh real`)
is the whole real model, both shards and the loop add-on, on an emptied RTX 3090. One run:

- header sizing 19.76 GB; 18.94 GB uploaded in 18.7 s; 19.12 GB of arena used at the end;
  process peak 19472 MiB;
- each of the 40 blocks from llama.cpp's residual (ids 1000 .. 8000) against the CPU package's
  output saved by `prep_tests.blood`: worst difference 2.85e-7 of the largest value;
- greedy decoding after "The capital of France is", 32 tokens: the ids equal the CPU
  package's in plain mode and with three passes, and fed the CPU's ids the card picks the
  CPU's next id at 32 of 32 steps in both;
- plain: 5-token prefill in 0.16 s, decode 18.1 tokens a second; three passes: 0.25 s and
  10.3 tokens a second. llama.cpp on the same card decodes plain at about 15.6.

The session refuses an arena above 90% of free memory, and `blood test` stops a case after
30 s unless `--timeout` raises it; the script handles both.

## Not done

- Prefill is one launch chain a token inside attention, so it does not scale with batch yet; no long real prompt has been timed.
- Verifying a batch of proposed tokens and keeping a prefix needs the recurrent cache to
  restore an earlier state, which it cannot yet. Attention and the draft cache can truncate.
- LoopCD (a non-zero omega) is refused, as no file or dump has it on.
- One sequence per `State`.
