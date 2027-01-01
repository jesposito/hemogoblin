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
- `g.feed` runs `g.start_from` and every block, and leaves scoring to its caller.
- `g.eval` is `g.feed` and the last token's logits; `g.greedy` picks the next token on the device and
  brings back one `u32` instead of `vocab` floats.
- `upload_loop(mut s, g, m, q4.bind_loop(..)?)` and `g.looped(mut s, m, loop, mut st, tokens,
  workers)` repeat the core as the loop add-on says, with `g.enter` and `g.steer` as in `q4`
  and their kernels in `kernels/q4.cu` (`make ptx` refreshes `q4_ptx.blood`). `State.new` then
  takes `loop.runs(g.layers)`.
- In fast mode with device attention and all experts resident, `g.feed` and `g.looped` warm up on
  one single-token call. Later single tokens automatically replay runs of recurrent
  blocks, including the mixers, steering and experts. Each pass uses its own state
  slots. Block zero, the host n-gram lookup and indexed attention stay eager.
  Batches, route recording, verification, cold state and stale or declined captures
  use the ordinary calls. A launch failure propagates because it may have changed state.
  In a measured loop-3 run, uploading the 18 graphs used 8 MiB outside the arena.
  That is about 3% of a 256 MiB reserve. The run itself set aside 160 MiB.
  The increase at upload can vary with the driver.
  At 1,000, 4,000 and 30,000 tokens replay saved 6.4%, 6.2% and 5.7% of mean step time.
  The 204 greedy IDs and all final residual bits matched on the same input tokens.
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

## Sizing prompt chunks

For a model without a loop the server tries `EXPERT_ROWS` (1,024), then
`PREFILL_ROWS` (512) and smaller batches to fit the available arena. In a call
of more than 512 tokens each block runs everything up to its experts in parts
of 512, then the int8 experts take the whole call at once. Exact mode and
blocks with an expert pool run their experts in parts of 512 too. The indexed cache processes up to 64 rows at a time
within each chunk. Batches of eight or more share the projection weights
across input rows. For 256-wide indexed heads the cache stores consecutive key
positions together within each channel. Values remain in token order.

For one plain sequence add `prefill_bytes(m, rows, runs(m), history)?` to
`required(first_tensors, addon_tensors, m.layers, 0)`. For a repeated core
use `loop_runs(m, l)` in place of `runs(m)` and add `loop_work_bytes(m, l, rows)`.
Pass the same host embedding choice to `required` and `upload`.

The optional argument `score_rows` of `prefill_bytes` and `upload`
defaults to zero, reserving logits for every row. Keep that default for
drafts and verification. Pass 1 to both calls for final-row serving. At
512 rows and 248,320 vocabulary entries this saves 507,566,080 bytes.
`verify_greedy` checks the limit before it starts a verification batch.

## Indexed attention storage

Pass the same final `CacheFormat` to `prefill_bytes`, `state_bytes` and
`State.new`. The default is `.F32`. Use `.F16` to store the device keys,
values and raw and pooled index keys as half precision. The model upload
is shared across formats. The recurrent state, query projections, softmax
and attention sums stay in F32. The format has no effect on host attention.

Each four-token pool has one pooled key. Keeping the raw keys too lets
verification discard a suffix ending inside a pool and recompute its key.
The three-pass model has 18 indexed slots. Per slot and token, averaged
over complete pools, it stores 512 key values, 512 attention values, 128
index values and 32 pooled values. That costs 85,248 bytes per token across
slots in F32 or 42,624 in F16. At 65,536 tokens the compact pooled layout
saves 432 MiB in F32. F16 saves another 2,664 MiB of persistent storage.
Conversion needs 160 KiB of shared scratch at 64 rows.

For the long geometry comparison, set `Q4_GPU_GEOM=1` and `QWEN4_REF` to
the F32 fixture root. To test both cache formats, also set `QWEN4_HALF` to
a second root containing `geom/long/prefill/logits.f32` from llama.cpp with
both cache types set to F16. Each format must match every reference argmax
and stay within 1e-4 on every logit.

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

## Forgetting a conversation

`g.forget(mut s, mut st, l)?` ends the conversation and writes zeroes over every buffer on the
card that was computed from it. Call `s.wipe_transfers()` once afterwards: it clears the shared
transfer memory and waits for the card. Only when both have succeeded are the bytes gone. If
either fails, some may remain; close the session, which frees all of it.
Weights and pooled experts stay. Which experts are held is still a trace of what was asked;
close the session to lose that too.

What it does not reach, and who must clear it:

- marks, saved conversations and a `Draft`, which has buffers of its own;
- the prompt and answer as text or token ids, which the caller holds;
- anything the operating system wrote to swap, and any log or file the caller made.

The test forgets two different conversations and compares the whole arena after each, so a byte
of either left in any buffer shows. It needs `HEMO_GPU_TEST=1`.

## Not done

- LoopCD (a non-zero omega) is refused, as no file or dump has it on.
- One sequence per `State`.

## The loop's own products in fast mode

Between passes the loop runs five pairs of small F32 products of rank 128 (`loop.blood`). Exact mode
keeps the reference's order of sums, which is slow for so little work. Fast mode has kernels of
its own (`quick.blood`, `kernels/quick.cu`), timed here at the real shapes on an RTX 3090:

| product | tokens | exact | fast | apart from exact, relative |
| --- | --- | --- | --- | --- |
| 8192 inputs to 128 | 1 | 63 us | 5.9 us | 3e-7 |
| 8192 inputs to 128 | 512 | 3,746 us | 83 us | 4e-4 |
| 128 inputs to 8192 | 1 | 7.7 us | 4.2 us | 1e-7 |
| 128 inputs to 8192 | 512 | 182 us | 64 us | 4e-4 |

From 2 to 63 tokens the products down to 128 keep the exact kernel, 36 us at 20 tokens against about
80 us for the fast one at any size up to 250. At whole multiples of 64 the exact one takes 2.9 ms
or more.
