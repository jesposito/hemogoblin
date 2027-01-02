# eng-nano-attn-gpu

Package `nanoattn_gpu`: Nano's sparse multi-query attention on an `eng_gpu.Session`. The CPU
reference, with the maths written out, is `eng-nano-attn` (`nanoattn`).

One key head and one value head are shared by all query heads. Each cached cell holds a key and
a value as BF16 and a small indexer key as FP8 E4M3. A token that sees at most `top_k` cells
attends all of them; past that an indexer scores every cell and the token attends the `top_k`
best, equal scores going to the lower cell. The newest cell competes like any other.

## API

```blood
pub struct Shape { embed, heads, head_size, index_heads, index_size, top_k: u64, ln_eps: f32,
                   tokens: u64,   // most tokens in one call
                   cells: u64 }   // most cells a cache used with this work area may hold
pub struct Weights { q, k, v, output, index_q, index_k, index_proj: eng_gpu.Matrix,
                     index_q_norm, index_q_bias, index_k_norm, index_k_bias: eng_gpu.DevicePtr<f32> }
pub fn Work.new(mut s, shape) -> Work              // kernels and scratch, once per session and shape
pub fn Cache.new(mut s, shape, cells) -> Cache     // one sequence of one block
pub fn Cache.len(c) -> u64
pub fn Cache.reset(mut c)                          // new prompt
pub fn Cache.truncate(mut c, len)                  // forget cells from len on
pub fn Cache.wipe(mut c, mut s)                    // new prompt, and zero the whole cache
pub fn Work.wipe(w, mut s)                         // zero the working buffers
pub fn Cache.snapshot(c, mut s) -> Snapshot        // host copy of the filled cells
pub fn Cache.validate(c, snapshot)                 // fails if restore would refuse it
pub fn Cache.restore(mut c, mut s, snapshot)       // only reads the snapshot
pub fn Snapshot.bytes / len / same / wipe          // wipe zeroes it
pub fn eval(mut s, w, m, mut cache, x, out, tokens)
pub fn selected(mut s, w, t) -> Vec<u32>           // cells token t of the last eval attended
pub fn Cache.codes(c, mut s) -> Codes              // stored BF16 keys/values and FP8 indexer codes
pub fn Cache.flips(c, mut s, keys, values, index) -> Flips   // codes that differ from encoding these f32 rows
pub fn work_bytes(shape) -> u64                    // arena bytes of Work.new, no session needed
pub fn cache_bytes(shape, cells) -> u64            // arena bytes of Cache.new
```

Every failure is an `eng_gpu.Error`. One call takes 1 to `Shape.tokens` tokens, in order, and
the cache must have room for them (`cache.len() + tokens <= cells`); more is refused, not split.

`eval` is `nanoattn.Cache.eval`: `tokens` consecutive rows of `x` join the cache and `out` gets
one `attn_output` row a token. A cell costs `4 * head_size + index_size` bytes (1,152 at the
real shape). One call is six or seven launches, or ten or eleven from 24 tokens on, and two matrix products. `x` must be 16-byte
aligned, as whole session allocations are; a token then gets the same floats, bit for bit, alone
or in any batch:

1. `nattn_xnorm`: LayerNorm of `x` for the indexer's query.
2. The query through the driver's `Session.vector_rows`, and `nattn_project` for the other five
   projections, one block a row. Keys and values go straight into the
   cache as BF16. From 24 tokens a call on, `kernels/project.cu` takes these five in a launch
   each with the same bits: a block holds eight rows and eight or sixteen tokens, so a weight is
   decoded once for all of them. Refresh its PTX with `make project`.
   With `Shape.fast`, calls of 64 tokens and more run keys, values and both index matrices in one
   launch of the 64 by 64 tile of `eng-q4-ple-gpu` if all four are BF16, and through the driver's
   `reading_rows` otherwise; `kernels/tiles.cu`, `make tiles`.
   The inputs are rounded there, so a cell's codes depend on whether its call had 64 tokens.
3. `nattn_key`: LayerNorm of the indexer key, stored as FP8.
4. `nattn_score`: for tokens that see more than `top_k` cells, a score for each cell. Skipped
   when no token of the call does.
5. `nattn_select`: finds the `top_k`-th best score a bit at a time (32 counting passes), then
   lists the chosen cells lowest first.
6. `nattn_attend`: per token and query head, softmax over the chosen cells and the weighted sum
   of values.
7. `attn_output` through `vector_rows`.

With `Shape.fast`, the query and the output of calls of 64 tokens and more take the driver's 8-bit tiles.

Once a call sees more than 24 cells, steps 4 to 6 run in `kernels/lookback.cu`, which spreads them
over the whole card and adds every sum in the same order, so the floats are the same bits:
`look_score` and `look_dots` take a thread for each cell, `look_select` shares the choice between
all threads of a block, and `look_blend` loads the next 32 cells while it adds the current ones. It
takes 4 indexer heads, heads in fours of 256 values, an indexer size in sixteens and `top_k` up to
2,048. Other shapes keep the one-block kernels.

From 16 tokens a call on, with 16 heads, `look_dots_all` reads each chosen key once for all heads and
`look_blend_four` each value once for four. The floats are the same bits.

Scratch per token of a call: `4 * cells` bytes of scores and `4 * heads * top_k` of
probabilities dominate, about 0.4 MB a token at 16 heads, `top_k` 2,048 and 65,536 cells. Keep
`Shape.tokens` small for long caches, or lower `Shape.cells` to the context actually served.

## Where it can differ from the CPU

The key and value rows are rounded to BF16 for the cache, so a projection that lands a hair on
the other side of a rounding boundary stores the neighbouring code, and one such code moves
`u_mix` by about 5e-5 at the real widths. The oracle adds a row's products left to right; the
kernels therefore do the same for the K and V rows (products in parallel, one thread adding),
and keep the faster regrouped sum for the query and the indexer. `quant.Matrix` on the CPU
needs `.with_kernel(.Ordered)` to agree to the same level. `Shape.ordered: true` asks for
this; the default is the faster regrouped sum, under which a stored code can land one step
away. Measured on an RTX 3090 (31 December 2026, one block at the real widths, one token a
call, two runs each): 341 and 382 microseconds a token ordered, 324 and 336 regrouped.

The indexer key is not covered by that: its LayerNorm sums in parallel, so a key that lands
exactly on an FP8 rounding boundary can round the other way, and two cells whose indexer scores
are equal to the last bit can swap places at the `top_k` cut. That changes which cells are
chosen, never a stored value. The fixtures do not show it (selected cells are identical on all
four); real weights over a long context may, rarely.

## Tests

`nanoattn_gpu_tests.blood`, both gated on `HEMO_GPU_TEST=1`:

- Block 2 of `models/ref-nano` (F32) and `models/ref-nano-quant` (Q4_K, Q8_0, IQ4_XS, IQ3_S and
  BF16 matrices, varying LayerNorm weights and biases): prefill against the CPU package on the
  same mapped weights and the oracle's `u_mix`, tolerance 1e-4; selected cells equal to the
  oracle's for every token; one token at a time equals prefill bit for bit; a snapshot after 7
  tokens restored into another cache, a truncate to 7 and a reset all replay bit for bit; a
  full cache refuses another token; `top_k` one smaller misses the oracle (negative control).
- `Cache.wipe` and `Work.wipe`: after a truncate to one cell, every byte of the cache and of the
  working buffers reads back as zero, and the same prompt gives the same floats.
- The selector at the real width: 2,060 tokens at `top_k` 2,048 on the boundary fixture
  (`models/ref-build-eng-nano-sparse/boundary`), 64 tokens a call, the last 24 tokens' `u_mix`
  and selected cells against the oracle.

- `lookback_tests.blood`: the spread kernels against the one-block ones at Nano's real shape, every
  bit, over 1 to 4,096 stored cells (16,384 with `HEMO_GPU_BENCH=1`) and 1, 2 and 33 tokens a call,
  with tied scores, with all scores equal, and with one stored value changed as a negative control.

- The shared kernels against the spread ones, every bit, for 1 to 512 tokens a call after 24 to 16,000 cells.

Every scratch, output and cache buffer sits between guards (NaN floats, 0xa5 bytes) that are
checked afterwards.

- With `HEMO_GPU_GEOM=1` as well, block 1 of `models/ref-nano/geom`: Nano's real widths on
  synthetic weights (16 heads of 256, a 4 x 128 indexer, `top_k` 2,048) over 12 tokens. Observed,
  one run: 1.8e-6 from the oracle, selected cells identical; 354 MiB peak for the process. The
  CPU package under its default fused row sum is 5.4e-5 from both: see below.

Observed on an RTX 3090, one run, 31 December 2026: all pass; largest difference 2.3e-9 from the
CPU package and 9.3e-9 from the oracle on the two fixtures, 1.6e-9 on the boundary fixture;
selected cells identical everywhere; guards intact; 266 MiB peak for the process.

Regenerate the embedded PTX with `make ptx` and `make lookback` (needs `nvcc`; compile only).

## Not tested

- More than 2,060 cells against the oracle; more than 16,384 at all.
- Several sequences or blocks sharing one work area (it should work: the cache is a parameter).

## Speed

The look back alone, eight blocks of made-up cells, one token a call, medians on an RTX 3090
(1 January 2027), one-block kernels against spread: 0.17 and 0.15 ms after 32 cells, 2.68 and 0.49
after 1,024, 8.11 and 1.15 after 4,096, 17.1 and 1.74 after 16,384. A whole step of the real model,
one token: 11.5 and 9.1 ms after 1,024 cells, 17.7 and 9.5 after 4,096.

The kernels shared between heads, one block after 16,000 made-up cells, medians on an RTX 3090
(1 January 2027): `look_dots` and `look_dots_all` 0.98 and 0.49 ms for 256 tokens, `look_blend` and
`look_blend_four` 2.37 and 1.12. Together they take 0.78 of the time at 16 tokens and more at 8 or fewer.

On an RTX 3090 on 31 December 2026, at the real widths with made-up weights, one block and one
token with the cache growing to 400 cells: 168 microseconds with `Shape.ordered`, 144 without.
