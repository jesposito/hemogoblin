# quant

`quant` multiplies a GGUF matrix by an f32 vector on one CPU thread. It
borrows the mapped bytes, decodes one group at a time and writes to the
caller’s output. The default uses f32 activations and keeps the weights packed.

```blood
let model = weights.open(path)?
defer { model.close() ?? () }
let w = quant.matrix(model, "blk.0.ffn_down.weight")?
let y: Vec<f32> = Vec.filled(w.outputs(), 0.0)
w.matvec(x, mut y)?
```

- `quant.matrix(model, name)?` returns a borrowed `quant.Matrix` and can fail
  with `weights.Error` or `quant.Error`. Keep the model open while using it.
  The tensor must have rank two in GGML order `[inputs, outputs]`.
- `quant.Matrix.from_bytes(payload, kind, inputs, outputs)?` accepts a mapped
  slice without padding, a GGML type ID (`u32`) and two `u64` dimensions.
  It checks the byte length and whole-block row width before returning a view.
- For a contiguous rank-three `[inputs, outputs, experts]` tensor use
  `quant.expert(model, name, id)?` or bind `let bank = quant.experts(model, name)?`
  once and select `bank.expert(id)?` on each route. The returned `Matrix`
  borrows a single plane. Use `bank.folded()` to borrow all planes as one
  matrix with `outputs * count` rows. Expert e starts at row `e * outputs`.
  The bank and matrix both borrow the mapping.
  `bank.count()` gives the exclusive upper bound on zero-based IDs.
  `quant.Experts.from_bytes(payload, kind, inputs, outputs, count)?` validates
  raw planes. Invalid IDs fail with `quant.Error.RowRange`.
- `w.row(r, mut out)?` decodes one zero-based row into exactly `w.inputs()`
  floats with no allocation. It checks the row index before the output size.
- `w.matvec(x, mut out)?` requires `w.inputs()` floats in `x` and `w.outputs()`
  in `out`. `w.rows(x, first, count, mut out)?` writes the half-open range
  `[first, first + count)` to a slice of exactly `count` floats. Both calls
  fail with `quant.Error` on an invalid shape or range, before any write.
  Workers can share `w` and `x` and pass disjoint output slices.
- `quant.Matrix` implements `forward.Mat`. Its trait method uses the output length
  as the row count and asserts on an invalid input length or row range.
- Both methods take an optional last argument of type `quant.Kernel`.
  The default `.Fused` uses four SIMD FMA accumulators with the reduction
  order of `forward.dot`. `.Ordered` multiplies in SIMD and adds products
  in column order. `.Scalar` performs both steps in scalar f32.
- Supported formats are F32, F16, BF16, NVFP4, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
  Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS,
  TQ1_0 and TQ2_0. For Q8_0 each 32-value block supplies one half-precision scale.
  Two signed 16-byte loads widen to four groups of eight f32 codes. Each
  group is scaled before the FMA to preserve the decoded-weight rounding.

Blood 0.0.28 exposes no AVX2 or F16C probes in `std.cpu`. The code uses
portable `std.simd` operations. The default x86-64-v3 release probe emitted
`vcvtph2ps`, signed vector widening and `vfmadd231ps`. Build with
`BLOOD_CPU=generic` for CPUs below the default target. Selecting `.Scalar`
does not change the binary's minimum CPU requirement.

## Correctness

Run from `eng-quant`. Set `QUANT_MODELS` to require the real-model tests.
Without it, missing files under the project's `models/` are skipped.

```sh
export BLOOD_JOBS=4 BLOOD_THREADS=4 BLOOD_NO_VERDICT_CACHE=1
export QUANT_MODELS="$PWD/../models"
blood check .
blood lint .
blood test .
blood test . --release --show-output
BLOOD_CPU=generic blood test . --release --show-output
```

On ten SmolLM2-135M-Instruct matrices, every fused output matched
`forward.dot` on the corresponding `weights.values` row. Ordered and scalar
outputs matched the plain left-to-right dot exactly. The default also passed
`abs(got - plain) <= 1e-5 * sum(abs(w[i] * x[i])) + 1e-8`. The largest
observed error divided by that sum was 1.73e-7. Tests enforce zero heap
allocations during matvec, exercise every packed column with basis vectors
and split a matrix into four disjoint chunks with a short final chunk.

The packed tests check Q2_K, Q3_K, TQ1_0, TQ2_0, NVFP4, Q1_0, Q2_0, Q4_1, Q5_0
and Q5_1 against ggml. Each fixture covers eight rows of 2048 weights in two
expert planes. The tests compare decoded row digests, ordered dot bits and
native CPU dot bits. The default fused path must match `forward.dot` applied
to the decoded row. Run `models/zoo/ref/types/run.sh` from the project root
to regenerate the reference bytes with the loop build at 4066b9d.

The IQ and BF16 fixtures use SHA-256 digests of little-endian f32 rows
from gguf-py at 4066b9d. Reproduce with
`PYTHONPATH=../models/ref-qwen4/llama.cpp/gguf-py python3 fixtures.py`.
The first IQ3_S row covers all 512 grid entries and the first IQ4_XS row
all 64 scale codes. Each format exercises both expert planes, partial
ranges, row decoding and all three matvec kernels. If the Qwen4 oracle
exists under `models/ref-qwen4/`, tests also compare all eight mapped
gate experts against the original F32 tensor. The ggml codebooks in
`iq.blood` are covered by `LICENSE-ggml`.

## Single-thread timings

Microseconds per matvec on an Intel Core i9-10850K, Blood 0.0.28 release,
pinned to logical CPU 4. Each entry is the median of three runs. Each run
warms the path once and reports the median of nine samples, five calls per
sample for feed-forward weights and one for embeddings. File opening,
expansion and allocation are outside the timer. Before is the ordered SIMD
kernel. After is the fused default. The two f32 reference columns use
the same tensor expanded with `weights.values` before timing.

| Outputs × inputs | Stored | Before µs | After µs | Speedup | Scalar µs | Plain f32 µs | forward.dot µs |
|---|---|---:|---:|---:|---:|---:|---:|
| 576 × 1536 | F32 | 824.8 | 114.0 | 7.24× | 841.3 | 850.1 | 72.0 |
| 576 × 1536 | F16 | 771.8 | 113.0 | 6.83× | 935.2 | 845.0 | 88.3 |
| 576 × 1536 | Q8_0 | 748.1 | 123.0 | 6.08× | 885.7 | 857.2 | 79.1 |
| 576 × 1536 | Q4_0 | 746.9 | 188.7 | 3.96× | 1,874.1 | 852.1 | 76.3 |
| 576 × 1536 | Q4_1 | 760.9 | 210.2 | 3.62× | 1,927.0 | 907.4 | 82.6 |
| 576 × 1536 | Q4_K | 844.6 | 215.0 | 3.93× | 1,047.2 | 835.1 | 68.1 |
| 576 × 1536 | Q5_K | 821.8 | 285.9 | 2.87× | 1,595.7 | 833.4 | 92.3 |
| 576 × 1536 | Q6_K | 780.3 | 296.2 | 2.63× | 1,476.2 | 872.4 | 85.1 |
| 1536 × 576 | Q5_0 | 794.1 | 256.9 | 3.09× | 3,137.0 | 793.2 | 94.8 |
| 1536 × 576 | Q5_1 | 835.6 | 260.2 | 3.21× | 3,193.0 | 845.7 | 88.3 |
| 49152 × 576 | F32 | 29,901.3 | 9,452.1 | 3.16× | 28,803.5 | 29,124.3 | 7,934.3 |
| 49152 × 576 | F16 | 26,761.2 | 6,776.2 | 3.95× | 31,502.6 | 28,611.1 | 7,769.8 |
| 49152 × 576 | Q8_0 | 24,745.0 | 6,198.4 | 3.99× | 30,257.2 | 28,549.8 | 8,589.4 |

The 49,152 × 576 Q8_0 projection took 6.20 ms versus 8.59 ms for
pre-expanded `forward.dot`. A separate release process mapping the Q8_0
file and running that projection peaked at 32,960 KiB RSS. Smaller
feed-forward matrices ran faster with pre-expanded `forward.dot`.
These are warm measurements on this host, with no throughput guarantee.

The cases in `benchmark_tests.blood` use real tensor layouts. Q5_0 and
Q5_1 occur on the gate matrix in the opposite orientation to the down
matrix. All quantized files tested here store the embeddings as Q8_0.
The K formats require a multiple of 256 inputs, so 576-wide rows cannot
use them.

```sh
export QUANT_MODELS="$PWD/../models"
export BLOOD_JOBS=1 BLOOD_THREADS=1 BLOOD_NO_VERDICT_CACHE=1 QUANT_BENCH=1
for run in 1 2 3; do
    blood test . -k 'single thread matvec' --release --show-output --timeout 120
done
```

## GGML CPU compatibility

Use `w.matvec(x, mut out, .Ggml)?` or pass the same kernel to rows. For
`forward.Mat`, select `w.with_kernel(.Ggml)` locally, or pass `.Ggml` as
the fifth argument of `quant.Matrix.from_bytes` when returning the view from
a binder. Explicit arguments override the view default. A new view defaults
to `.Fused`. The mode leaves row gathers and the original bytes unchanged.
`w.kind()` is the GGML type ID and `w.bytes()` covers exactly this view.

For one column of a multi-token product use
`w.rows(x, first, count, mut out, .Ggml, true)?`. The final flag selects the
single-accumulator IQ4_NL matrix order. The default keeps the two sums used
by the one-token dot. See the engine README for the last-layer convention.

The reference is llama.cpp 4066b9d, Linux x86-64 with AVX2, F16C and FMA.
Q8_0 and Q8_1 use 32-value groups with half scales and ties-to-even.
Q8_K uses the first signed peak in 256 values, a signed reciprocal scale
and sums per 16 bytes. F16 uses float activations in this revision. BF16
converts the input to BF16. For widths above 8192 the integer path repacks
bounded tiles per row, preserving the accumulator order with zero heap
allocations. Native kernels on other architectures can group sums differently.

Build the native fixture from models/ref-qwen4 after build.sh.

```sh
c++ -O2 -std=c++17 -Illama.cpp/ggml/include vec-ref.cpp -Lbuild/bin -Wl,-rpath,'$ORIGIN/build/bin' -lggml-cpu -lggml-base -o vec-ref
./vec-ref
```

Set QUANT_Q4 to the absolute models/ref-qwen4/quant directory. The step
test drives 512 projections at their recorded inputs. All had zero max
absolute error here. Native llama.cpp itself differs between batch schedules.

`Matrix.over(columns)` marks a view as part of a product over several tokens.
Only `.Ggml` reads it. At 4066b9d on AVX2, ggml adds F32, BF16 and IQ4_NL
products in another order from 2 columns on (F32 and BF16 only when the row
count is a multiple of 4), and K-quants in a third from 8 columns on. The
last is ported for Q2_K to Q6_K, IQ3_S and IQ4_XS, not for the 1 and 2 bit IQ types or IQ3_XXS, and build 050ee92d0 does not have it.
For a mixture of experts, `forward.Mat.routed` takes the number of tokens that picked the
expert: from 8 it uses that third order, and below 8, or for F32, BF16 and IQ4_NL, it goes one
token at a time, whatever mark the view carries.
Expected words come from `models/ref-qwen4/mulmat-ref.cpp`.

Single-thread microseconds on an i9-10850K, release, 512 rows of width
2048, synthetic packed bytes, median of nine groups of five calls. Run
`QUANT_BENCH=1 blood test . -k 'GGML versus' --release --show-output`.
Both modes read the same stored weights. Timing varies with host load.

| Type | Fused | Ggml |
|---|---:|---:|
| F32 | 467 | 509 |
| F16 | 213 | 252 |
| Q4_0 | 266 | 197 |
| Q4_1 | 249 | 212 |
| Q5_0 | 310 | 261 |
| Q5_1 | 329 | 291 |
| Q8_0 | 182 | 183 |
| Q4_K | 276 | 294 |
| Q5_K | 352 | 366 |
| Q6_K | 549 | 335 |
| IQ4_NL | 205 | 195 |
| IQ3_S | 435 | 384 |
| IQ4_XS | 301 | 257 |
| BF16 | 252 | 204 |

## Nano low-bit banks

The same constructors, row, matvec, folded expert and forward.Mat paths
accept IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18) and IQ2_S (22). They have
256 values per block and 66, 74, 98 and 82 bytes respectively. Reproduce
the lookup tables with `python3 grids.py ../models/ref-qwen4/llama.cpp/ggml/src/ggml-common.h > grids.blood`.
The reference SHA-256 values in iq_tests.blood come from fixtures.py
with the pinned gguf-py. vec-ref.cpp also exercises all four native GGML dots.
