# Nano GDP on CUDA

This package implements the recurrent mixer between the normalized stream read and the stream write. The caller owns the device session, input and output. Keep one uploaded layer per physical mixer and one cache for all recurrent slots.

```blood
let c = m.layout.shape
let cache = nano_delta_gpu.Cache.new(mut s, c, m.route.eps, m.layout.gdp_slots, sequences, capacity)?
let layer = nano_delta_gpu.upload(mut s, w)?
cache.eval(mut s, slot, sequence, layer, x, out, tokens)?
```

Here `w` is the bound `nano.Gdp` in the block's mixer. `x` and `out` are `eng_gpu.DevicePtr<f32>` with at least `tokens * m.embed` values each, token-major. `capacity` is the maximum tokens per call. `cache.reset(slot, sequence)?` and `cache.reset_sequence(sequence)?` clear state on the next evaluation. Each slot and sequence advances independently.

## Saving a sequence

Use `cache.snapshot_bytes(sequence)` for the payload budget. With no verification pending, `cache.snapshot(mut s, sequence)?` captures every active slot's convolution history and matrix in host memory. `cache.empty_snapshot(sequence)?` starts an empty copy and `cache.copy_snapshot(mut s, sequence, slot, mut saved)?` adds one slot; a failed or duplicate copy wipes it. Call `cache.validate(sequence, saved)?` on every component before restoring with `cache.restore(mut s, sequence, saved)?`. The caller checks model identity. The batch capacity and target sequence number may change. Compare raw payload bits with `saved.same(other)` and clear each owned copy with `saved.wipe()`.

`cache.wipe(mut s)?` invalidates all sequences and queues zeros over every cache and scratch allocation. The model owner synchronizes the session after clearing all components and closes it if clearing fails. Uploaded weights remain resident. Host snapshots and driver transfer buffers require separate erasure.

## Computation

The layer preserves the GGUF encoding of each projection. Adjacent input matrices with the same encoding share storage. For one token with aligned input, `eng_gpu.Session.vector_many` reads up to five of these matrices in one launch. Every GDP block in the target fits, including blocks with different Q, K, V, gate and control encodings. This gives three launches per block for the default decode path, covering input projections, the recurrent update and the output projection. In the default mode, each larger batch uses the same reduction order as one token. Aligned batches use `vector_rows` for both inputs and output. Unaligned input uses `project_many` for one token and `batched_rows` with warp reduction for several. This keeps the replay of a partially accepted batch exact.

With `fast`, aligned batches of 64 tokens and more take the driver's 8-bit tiles for these products. Shorter ones stay exact.

With `fast`, batches of 256 words and more also take two other launches for the matrix (`kernels/rule.cu`). The first works out what every 16 words do to a matrix, for all of them at once and without knowing the matrix. The second carries the matrix through these rules, ten at a time. The numbers are kept as a BF16 value and its rounding rest, so results differ from the exact launches in the last digits. This takes 11.8 MB of working room for 24 heads. Wiping the cache clears it. A card that cannot load these kernels keeps the exact launches.

The kernel reads all resulting rows in GGUF order. K, V, beta and their filter taps run over heads first, then over three updates. The oracle orders them by head, with updates contiguous, so the tests permute those taps for comparison.

For a short batch one 128-thread block owns one head. From four words on, four launches give the same bits and fill the card: the channel filters, the unit vectors of Q and K, the matrix and the norm of each head. Only the matrix goes word by word. Its rows do not depend on one another, so a block takes sixteen of them and keeps them in registers for the whole batch. The first two launches work in place, so the projections are gone afterwards. Verification and traces always use the one-block kernel.

The kernel reuses the Qwen four-tap channel filter, SiLU and eight-lane dot reduction. Nano uses a rectangular value-by-key state. It applies one decay per token followed by three sequential delta corrections, so each prediction reads the previous corrected state. The normalized query includes the inverse square root of the key width. SiLU gating precedes the per-head RMS normalization, and the norm weight spans every value channel. The output projection writes the branch result. The two compiled key/value widths are 32/16 for the tiny fixtures and 128/64 for the full geometry.

## Budget and rollback

Use `layer_bytes(w)` for upload and `cache_bytes(c, slots, sequences, capacity)?` for an upper bound on the cache. Both include alignment. CUDA context and module memory are separate.

For 24 heads of width 128/64, each slot stores 50,688 raw history values and 196,608 matrix elements. The 32 recurrent slots use 31,653,888 bytes per sequence. Projection and gated scratch add 80,256 bytes per token of batch capacity, shared across slots and sequences.

The cache uses `recurrent_gpu.History` for device checkpoints. Call `cache.reserve_verify(mut s, max_rows)?` once, then `cache.begin_verify(sequence, n)?`. Evaluate each participating slot once on all n proposals. Call `cache.finish_verify(mut s, kept)?` with the accepted prefix length. Keeping all n costs no copies. Rejecting all with zero also restores cold slots. `cache.verify_bytes()` reports the reserved payload, one set of slots per candidate for the sequence under verification.

## Verification

Build from the embedded PTX. Offline regeneration uses CUDA 12.6 with `make ptx` targeting compute_50 with fmad disabled.

```sh
export BLOOD_THREADS=4 BLOOD_JOBS=2 BLOOD_NO_VERDICT_CACHE=1
export NANO_REF="$PWD/../models/ref-nano" NANO_QUANT_REF="$PWD/../models/ref-nano-quant"
blood check .
blood lint .
HEMO_GPU_TEST=0 blood test . --release --show-output
```

On a shared card, check free memory before the hardware command. Set `NANO_GEOM="$NANO_REF/geom"` to include the fabricated production-width block. The test maps its fixture and reads the GDP matrices, small parameters and reference taps. It never uploads expert banks.

```sh
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader) &&
  [ "${free%% *}" -ge 4500 ] &&
  HEMO_GPU_TEST=1 NANO_GEOM="$NANO_REF/geom" blood test . --engine native --release --timeout 180 --show-output
```

The test compares 12 prefill rows and 12 steps against Strata on projected channels, convolved Q/K/V, history, state, head readout, gated values and mixer output. It also checks exact replay after accepting 0, 2 or 5 of 5 proposals. The absolute tolerance is 1e-4.

| Fixture | Maximum absolute tap error |
|---|---:|
| ref-nano | 7.46e-8 |
| ref-nano-quant | 1.94e-7 |
| ref-nano/geom | 6.20e-6 |

The RTX 3090 run used 45,770,784 arena bytes and sampled 322 MiB process memory. These are fabricated-weight results.

## Decode timing

`HEMO_GPU_BENCH=1` runs the full-width fixture in an exclusive window. The benchmark checks three launches for the first token and compares its output to the reference before timing seven groups of 128 single-token calls. It excludes the surrounding stream operations, expert feed-forward and output head.

The 32 trained blocks use 29 distinct combinations of projection encodings.
With finite seeded weights in those layouts, the combined vector projection
matched independent vector rows bit for bit. The largest CPU state or output
difference was 4.18e-7. The sum of 32 individual block timings dropped from
5.04 to 2.60 ms. In those runs input projections took 4.34 and 1.86 ms
respectively. Separate vector launches took 2.52 ms for the same inputs.
The recurrent update took 0.315 ms and the output projection 0.235 ms.
These totals exclude the surrounding stream operations.

On the earlier warp reduction, the shared driver took a median 178.87 µs per GDP block in the three-launch test. The trained model's 32 GDP blocks together took 6.76 ms per warm single-token step with the surrounding stream operations included. Reduced-precision activation products brought that to 5.13 ms. The complete model matched the CPU's greedy choices at 18 of 18 positions in the default mode and 16 of 18 in the reduced-precision run. That run enabled reduced precision in several components, so it does not isolate the cause of either difference.

In the prototype comparison on the RTX 3090, the fabricated full-width block went from 506.48 to 210.75 µs per token. A second synthetic block matching the first trained block's matrix shapes and encodings went from 767.75 to 231.12 µs. Neither test read trained weight payloads. The following medians cover individual full-width fixture matrices. The combined launch also avoids separate calls for the five input matrices.

| Projection | Encoding | Original warp, µs | Unrolled warp, µs | One thread per span, µs |
|---|---|---:|---:|---:|
| Q | IQ4_XS | 130.81 | 28.44 | 47.83 |
| K | IQ3_S | 276.96 | 119.64 | 177.78 |
| V | Q4_K | 39.40 | 28.92 | 112.37 |
| Gate | Q8_0 | 9.95 | 9.90 | 53.39 |
| Alpha and beta | BF16 | 46.64 | 4.64 | 7.85 |
| Output | Q8_0 | 12.02 | 12.46 | 48.17 |

All unrolled warp outputs matched the original projection bits, including seeded IQ2_XS, IQ2_S and IQ3_XXS rows absent from this fixture. The span prototype used a different summation order. Its largest absolute difference over the table was below 7.2e-7.
