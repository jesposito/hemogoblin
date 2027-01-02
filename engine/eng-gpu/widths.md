# Generic GPU prompt dispatch

This is a source audit of project and launch_projection in [forward.blood](driver/forward.blood), load_fast in [fast.blood](driver/fast.blood) and gg_shape in [upstream.blood](driver/upstream.blood). A cell describes one matrix at 512 tokens on Ampere with normal aligned pointers and enough activation scratch. Format means GGML tensor type. Mixed files can take several paths within one block.

| Set | Equal input and output widths | rows / 128 integral | k / 256 integral |
|---|---|---|---|
| A | 576, 960, 1600 | no | no |
| B | 1152 | yes | no |
| C | 1536, 2304, 2560, 3072, 3584 | yes | yes |

| Fast mode | A | B | C |
|---|---|---|---|
| F32, F16 | dense_half64 | dense_half | dense_half |
| BF16 | half_gemm | half_gemm | half_gemm |
| Q4_1, Q5_1 | half_gemm | prefill | prefill |
| Q4_0, Q5_0 | local MMQ | local MMQ | local MMQ |
| IQ4_NL | local MMQ | local MMQ | upstream MMQ |
| Q8_0 | local MMQ | upstream MMQ, final half step | upstream MMQ |
| Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS | invalid | invalid | upstream MMQ |
| IQ2_XXS, IQ2_XS | invalid | invalid | local MMQ |
| Q2_K | invalid | invalid | prefill |
| Q3_K | invalid | invalid | upstream MMQ |

| Exact mode | A | B | C |
|---|---|---|---|
| F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL | batched_rows | prefill | prefill |
| Q8_0 | batched_rows | serial_tiles | serial_tiles |
| Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS | invalid | invalid | prompt tiles |
| Q2_K, Q3_K, Q5_K, IQ2_XXS, IQ2_XS, IQ2_S | invalid | invalid | prefill |

For a rectangular projection, take the block validity from k, the input width. A 256-element format needs k divisible by 256. The number of output rows can be arbitrary. For example, 1536 to 576 is valid for every format. Upstream MMQ accepts partial 128-row tiles on Q4_K, Q5_K and Q8_0. Its other types fall back to local MMQ on such outputs. Exact mode uses batched_rows on all partial 128-row tiles. The dense_half kernel needs a complete 128-row output, a complete 64-token batch and k divisible by 32. The 64-row variant uses the same alignment, token and input checks. It handles F16 and F32 in set A and rectangular products with the same output remainder. On SmolLM2 135M that includes 192-row K and V as well as 576-row Q, O and down. Gate and up have 1536 rows.

At a single token, plain_f16 and plain_f32 handle these widths in both modes. Each warp preserves the original dot order by keeping the same lane assignment and issuing 16 terms per lane before the remainder. For fused Q/K/V the query width must equal the embedding width and the three weights must use the same format. The final vocabulary projection uses one token even after a prompt.

The reference at llama.cpp 050ee92d0 rejects these prompt lengths in ggml/src/ggml-cuda/mmf.cu line 176 and calls cuBLAS in ggml-cuda.cu lines 2629, 1739 and 1775. For single-token F16 and F32, mmvf.cu lines 128, 160 and 433–451 use paired reads and one block per row. The 64-row kernel reuses the local panel loader and the existing F32 accumulate instruction. No new upstream code was copied.

## Phi-3.5 mini Q2_K prompt measurements

For Q2_K, Q4_1 and Q5_1, fast mode uses the normal F32 prefill kernel when the output divides evenly into tiles of 128 rows by 64 tokens and there are enough tiles to keep the card busy. The minimum is 56 tiles for input widths of 4,096 or more and 64 tiles for narrower inputs. It unpacks each weight once for 64 tokens. The half_gemm kernel unpacks it once per eight tokens. Fast mode keeps that kernel for multi-token calls with fewer tiles or a partial tile.

On Phi-3.5 mini Q2_K with a 1,024-token context, the projections affected by this rule all have input width 3,072. These are median prompt times in milliseconds on an RTX 3090, using repeated prompt IDs and rotating the order of the runs.

| Tokens | Normal | Fast with half_gemm | Fast with the tile rule | Timed trials per mode |
|---|---:|---:|---:|---:|
| 64 | 426.7 | 153.2 | 160.9 | 9 |
| 128 | 432.8 | 264.6 | 204.1 | 5 |
| 512 | 724.2 | 1,162.9 | 534.2 | 5 |

The 64-token case took 5% longer than the previous fast path after five seconds of warm-up. Both fast versions matched normal mode on eight greedy choices per length given the same histories. At 512 tokens the largest absolute logit difference from normal mode rose from 0.377 to 0.476. Other prompts can give different choices.

## SmolLM2 135M prompt measurements

The 64-row tile replaces half_gemm on five of seven projections per layer. On an RTX 3090, the 512-token fast prompt rate rose from 25,827 to 48,508 tokens/s on F16 and from 21,683 to 32,119 on F32 across runs. The tile produced identical output bits to half_gemm on both types. All 32 greedy IDs matched llama.cpp CUDA for both files.

The [comparison script](bench/compare.sh) excludes the first of three trials per round and takes the median of six remaining rates. F16 reference trials after warmup were 32,197 and 77,604, 32,264 and 72,196, 31,677 and 75,385 tokens/s. The median of 52,230 averages the two middle rates across the gap between the slow and fast trials. A 7% deficit against that midpoint says little about which engine is faster on a given run. On F32 the corresponding rates were 28,679 and 69,518, 28,160 and 67,293, 31,799 and 70,681, with a median of 49,546.

## Q8_0 with 128 token columns

For dense 512-token calls, the fast kernel uses 128 columns when the input
width is at least 512 and divisible by 256. Both the complete and final
partial row tiles must support 57,856 bytes of dynamic shared memory.
If either opt-in fails, the driver keeps 64 columns. Products split across
the input dimension also keep 64 columns.

On an RTX 3090, the 12,352 by 2,048 input projection took 388 µs at 64
columns and 302 µs at 128. This includes activation packing. All 6,324,224
output values matched bit for bit on the representable test inputs at
that batch size. The 8,192 by 256 product took about
56 µs at either width and keeps 64 columns.

## Wide dense tiles

Wide tiles need 57,856 bytes of shared memory. At 512 tokens, Q4_K,
Q5_K, Q6_K, IQ4_NL and IQ4_XS products use 128 columns by one rule. It needs
output rows divisible by 128 and an input width of at least 2,560,
divisible by 256.

1. Count the tiles: `rows / 128 * 4`. Below three quarters of the
   card's multiprocessors, keep the earlier dispatch.
2. If the last wave of tiles fills at least 90 percent of the
   multiprocessors, run one block per tile.
3. Otherwise split the input with Stream-K, provided the input width is
   at least 4,096, `rows * width` is at least 12,582,912 and the partial
   sums fit. If not, run one block per tile. An input narrower
   than 4,096 keeps the earlier dispatch when that wave leaves the card
   more than a quarter idle.

The multiprocessor count is read from the device. The thresholds were
fitted on an RTX 3090 with 82 of them; other cards are untested.
On 53 measured products at 512 tokens the rule's choice is within
3 percent of the fastest one, except Q6_K at 1,024 × 5,120
(128 µs against 123 µs).

The 6,656 × 19,968 Q4_K product also uses a wide tile at 100 tokens.
The extra 28 packed blocks fit in the 64-block allowance at the end
of the input. The packing buffer has room for a 21,504-wide input and
one partial tile per multiprocessor. If only the packed inputs fit, the
wide kernel runs without Stream-K.

For these products, passing `split=false` to `Session.fast_rows`
restores the previous unsplit dispatch and chunk sizes. In a comparison
on two texts, the new schedule kept every tested Qwen3 4B logit identical.
On Qwen3.5 9B it kept 31 of 32 greedy choices after 512 tokens and 32 of
32 after 4,096. Both runs used the previous schedule’s token history.
The old choice led by 0.023 at the one disagreement.

With the larger packing buffer, Qwen3.8 27B kept 32 of 32 greedy
choices at each prompt length. Muse kept 31 of 32 after 512 tokens
and 32 of 32 after 4,096. The previous schedule's choice led the new
choice by 0.145 at the disagreement. Both schedules followed the
previous token history. Logits changed even when the choices agreed.

The general rule also allows Q4_K, Q5_K and IQ4_XS to use 128 columns
at 512 tokens and on 240- or 208-token pieces. It requires at least
5,120 output rows, an input width of at least 512 divisible by 256
and no split reduction. Q4_K and Q5_K support a partial final row tile.
IQ4_XS needs entire groups of 128 rows.

In paired RTX 3090 runs at 512 tokens, all 17 comparisons with 64 columns
matched bit for bit on the test inputs. The 64-column tile won on short
outputs. Timings varied on the 17,408 × 5,120 Q5_K projection. In the
later 512-token trials the wide tile took a median of 1,019 µs
against 1,316 µs for the previous schedule.
The default now uses 128 columns there. Passing `split=false` keeps
64 columns for that projection.

## Paired gate and up projections

For a single token in fast mode, the Qwen3.5 family can pack the input
once and compute `SiLU(gate) * up` in one product launch. Both matrices
must have the same dimensions and format (Q4_K, Q5_K, IQ4_NL or IQ4_XS).
The input width must be at least 4,096, divisible by 256 and fit the
activation buffer. If `Session.fast_swiglu` returns false the output is
untouched and the caller runs separate products. Fast mode can differ
in the low bits from those separate products.

## Stream-K rounding in fast mode

Stream-K splits the inner sum across blocks. Batch size can change both
the choice to split and the order in which the partial sums are added.
Exact mode and routed products never use this reduction. For a dense
control run, pass `false` as the last argument to
`s.fast_rows(m, x, y, n, .None, 1, 1, false)?`. This uses the original token
chunks and keeps activation packing in place.

The [rounding test](driver/stream_round_tests.blood) compares eight calls
of 64 tokens with one call of 512 on the same inputs. It uses pseudorandom
floats in [−1, 1] and a separate scale for each Q8_0 weight block. These
RTX 3090 results used the 64-column kernel before the 128-column variant
was enabled. Each count is the number of output floats whose bits changed
between batch sizes with the default policy.

| Projection | Rows × input width | Batch sizes split | Changed floats |
|---|---:|---|---:|
| Query | 8,192 × 2,048 | Neither | 0 of 4,194,304 |
| Key | 512 × 2,048 | Both | 182,645 of 262,144 |
| Value | 512 × 2,048 | Both | 182,750 of 262,144 |
| Output | 2,048 × 4,096 | 64 only | 909,262 of 1,048,576 |

The largest absolute change was 0.00003433, or 3.88 × 10⁻⁷ of the peak
absolute reference value. Individual results near zero can have much
larger relative changes. At 64 tokens, switching the split on and off
changed one output by 67% of its own magnitude. With splitting disabled,
all four projections matched bit for bit across the two batch sizes in
this test.

Small changes can affect generation. In a separate 2,560-token coder
run, projecting 64 rows at a time chose token 307 and projecting 512
chose 293. With the split disabled, both chose 293.

## Q8_0 with 128 weights left

The new path applies only to dense Q8_0 calls with 512 tokens, a multiple of 128 output rows and an input width that leaves 128 weights after complete 256-weight panels. At that input width other batch sizes and partial row tiles keep the local kernel. The regular upstream kernel reads eight 32-weight blocks per iteration. An input width of 1,152 has 36 blocks. The final step loads exactly four blocks of codes, their four scales and one 128-value activation panel. It does not pad the weights or cross into the next row. Adjacent thread blocks work on the same weight rows and different token columns.

These are synthetic GPU timings in microseconds per 512-token call on an RTX 3090, including activation packing. Each cell averages two runs of 40 calls. The two paths gave identical outputs on the representable test inputs.

| Output rows | Input width | Local MMQ | Guarded final step |
|---:|---:|---:|---:|
| 1,152 | 896 | 42.2 | 33.0 |
| 1,152 | 1,152 | 53.9 | 42.9 |
| 6,912 | 896 | 185.3 | 173.4 |
| 6,912 | 1,152 | 238.1 | 220.8 |

The first version scheduled adjacent blocks on different weight rows and checked every activation load. With 6,912 output rows it took 250 and 319 microseconds at widths 896 and 1,152 respectively, slower than the local kernel. The table shows the revised schedule.

## Paired decode and prompt comparison

On the same GPU, the unrolled single-token path and the once-per-matrix F32 conversion gave the following medians in tokens/s. Each model matched all 32 llama.cpp CUDA greedy IDs. Against the preceding engine version, both modes on both files reproduced the 64 greedy IDs, all 64 logit rows and the final 512-token prompt logits byte for byte.

| SmolLM2 135M | Exact decode | Fast decode | CUDA reference decode | Fast prompt | CUDA reference prompt |
|---|---:|---:|---:|---:|---:|
| F16 | 888 | 958 | 730 | 48,652 | 54,244 |
| F32 | 738 | 788 | 642 | 44,007 | 51,944 |

The reference prompt timings again fell into two widely separated groups. The comparison above uses their median. The engine keeps the original F32 weights for decoding. Fast prompt conversion borrows the gate buffer during attention and the query and attention output buffers during the feed-forward projections, with no extra allocation. If those buffers are too short, misaligned or overlap the input or output, the tile loader converts individual panels.

## Two Q8_0 blocks in the last panel

For an input width of 256 times an integer plus 64, the dense fast kernel
loads only the two remaining 32-weight blocks and zeroes the other two
in shared memory. Activation packing rounds up to 128 values and reads
only the original row. No padding is required after the weight tensor.

`Session.fast_rows` uses this tile for 16 through 512 tokens with at least
1,024 output rows in multiples of 128 and enough aligned scratch. The
generic forward path retains its 64-token threshold. The routed expert
path is unchanged.

On an RTX 3090 with synthetic weights at the Gemma 4 26B down projection
shape (2,112 inputs and 2,816 outputs), median times in microseconds were

| Tokens | Previous product | Guarded tile |
|---:|---:|---:|
| 16 | 133 | 58 |
| 32 | 259 | 62 |
| 64 | 457 | 61 |
| 512 | 3,622 | 201 |

The peak absolute output difference was below 0.000048. On losslessly
quantizable inputs, varying the guard bytes around the tensor and the
input left every output bit equal to the reference.
