# NVIDIA compute from Blood 0.0.29

The [resident backend](driver/device.blood) runs LLaMA, dense Qwen2.5, dense Qwen3,
Gemma 3 text and Phi-3 GGUF files
on a selected CUDA adapter (visible index 0 by default). It accepts the same `forward.Config`, tensor names and
`forward.Weights` source as [the CPU reference](../eng-forward/forward.blood).
The executable remains CPU-only until the caller explicitly enters a GPU API.
No CUDA toolkit or Python is needed at runtime.

### Split rotary attention

Pass the same `forward.Config` to planning and upload. For `qwen2`, set
`rope_split` and `attn_bias`. The driver adds the full query, key and value
bias vectors before rotation. For `qwen3`, set `rope_split` and `qk_norm`.
Supply `head_size` when the key width differs from `embed / heads`. The
query projection and attention result each use `heads × head_size`
channels. Each query and key head has its own RMS calculation, with a
gain vector shared across heads of that type.

For packed Gemma 3 files set `rope_split` and `qk_norm`. The driver reads
the local window and rotation settings from the header and applies
embedding scaling, post norms and GELU gating. For Phi-3 set `rope_split`
without biases or Q/K norms. The packed loader splits the fused QKV and
gate/up tensors at row boundaries. The reserved context selects the short
or long rotation factors for the lifetime of the cache.

The [split kernel](kernels/split.cuh) puts each rotary pair next to each
other in Q and K before the existing rotation. Cached keys use this
internal order. Values keep their original channel order. The driver
accepts even head widths up to 256 and F32 biases or gains. Use individual
resident calls for these models. Multi-model grouped decode does not
support split pairs. The `qwen3moe` and hybrid architectures need their
own decoders.

For a fast prompt with 128-wide split heads, Q/K gains and no biases,
the driver can normalize and rotate each head in one warp. This keeps
the same reduction order as the separate kernels. Single-token calls,
replay with a cursor and unaligned buffers keep the separate path.

### One-token expert products

For a single token, `Session.fast_vectors` multiplies one row by several matrices and
writes its int8 codes once. It can also add a residual branch and normalize the row in the
same launch. It returns false, and writes nothing, for a format, width or alignment it
does not take. The products come from llama.cpp's row kernels, which add in another order
than `fast_rows`: at most 2.2e-7 of the largest value apart in our card tests.

For a single token, `Session.fast_router` runs one warp per F32 router
row when the width is a multiple of 32. It keeps the same dot product
order as `vector_rows`. The caller falls back if it returns false.

`Session.fast_norm_products` normalizes and packs one input for two to
four projections. It accepts all Q8_0 matrices at widths divisible by 32,
or Q4_K matrices with at most one Q6_K at widths divisible by 256.

For a single token, `Session.fused_experts` takes a Q4_K gate/up bank
and a Q5_1 or Q8_0 down bank. It packs the input once, reads the selected
experts by ID and packs the GELU product for the down projection.
The down width must be a multiple of 32. No extra down bytes are read.
Use `fused_expert_scratch` to size the temporary buffer in floats.
The 2,816-wide model with eight selections and 704 hidden units needs
1,584 floats. Check `supports_fused_experts` before dispatch. The
multi-token path still needs the padding returned by `fused_padding`.

## RTX 3090 results

See [the 1.7B comparison](bench/README.md) for the current kernels,
CPU parity, the llama.cpp CUDA baseline and launch timings.

### 135M measurements before decode fusion

SmolLM2-135M-Instruct on driver 580.178.04, Blood 0.0.28 release build,
512 cache positions. Each model matched its own CPU greedy sequence for
32 tokens. F32 also matched the [saved llama.cpp IDs](../engine/testdata/ref_tokens.txt).
The maximum error covers all 32 × 49,152 logits per file.

| GGUF | Tensor payload bytes | Device arena bytes | Process MiB | Max absolute error | Decode tokens/s | 512-token prompt tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 538,060,032 | 582,429,952 | 812 | 1.91e-5 | 211 / 140 | 4,445 / 3,191 |
| F16 | 269,100,288 | 313,470,208 | 556 | 1.91e-5 | 198 / 132 | 4,366 / 2,916 |
| Q8_0 | 143,025,408 | 187,395,328 | 436 | 2.67e-5 | 186 / 131 | 4,338 / 3,149 |
| Q4_K_M | 103,668,480 | 148,038,400 | 398 | 2.10e-5 | 230 / 169 | 3,925 / 2,867 |

Each rate shows two separate runs on the shared card, each the median of
three trials. Rates varied substantially between runs with the same embedded
PTX. The arena adds 44,369,920 bytes for the cache and working space.
Process memory includes CUDA overhead and was sampled after decode.
Peak usage was not measured.

[The benchmark](driver/smol_tests.blood) uses one CPU worker with
`eng-weights` float values from the same file. It uploads the GGUF once.
Decode starts after the five-token prompt “The capital of France is”.
The first prediction comes from that prompt. Timing covers 31 single-token
evaluations including host greedy selection and logit downloads.
Prefill times one call on the 32 saved IDs repeated 16 times, including
the final logits. Both timings exclude upload, comparison and sampling
of process memory.

One 512-token batch and a 257 + 255 split gave identical final logits.
For Q4_K_M and Q8_0 the maximum absolute differences from a separate
512-token CPU run were 8.11e-6 and 1.05e-5 respectively. Q4_0 and Q5_K_M
also passed the split and 32-step comparisons, with maximum decode errors
of 2.38e-5 and 1.81e-5. These files exercise mixed tensor encodings.
For example, the Q4_K_M file has 166 Q5_0, 16 Q4_K, 14 Q6_K, 15 Q8_0
and 61 F32 tensors.

[The seeded tiny model](driver/forward_tests.blood) covers tied F32 and
untied F16 storage, grouped heads, rectangular projections and partial warps.
After eight prompt tokens the maximum CPU differences were 3.58e-7 and
1.87e-7 respectively. It also compares every incremental step after reset.
The tiny model uses weights exactly representable in F16.

### 135M profile before decode fusion

[Nsight Systems measurements](decode-profile.csv) cover 93 single-token
steps per format in separate profiling runs. Each step launches 513 kernels.
The original 211 calls to `project` account for 79% of active kernel time in F32,
82% in F16, 83% in Q8_0 and 77% in Q4_K_M. These are short contexts.

In Q4_K_M the feed-forward projections took 1.310 ms per token, attention
projections 1.115 ms and logits 0.141 ms. RMSNorm came next at 0.319 ms.
The kernels ran for 3.329 ms over a 4.068 ms span from first launch start
to final kernel end. The gaps include scheduling delays on a shared GPU.

Doubling projection speed alone would reduce that span to 2.785 ms, a
1.46× speedup. Halving the span would take, for example, 3× faster
projections and a further 0.324 ms saved elsewhere. End-to-end speed
also depends on the host and transfers. Start with specialised projection
kernels for each block format, vector loads and sharing scales across lanes,
preserving F32 accumulation order. Combine Q/K/V and gate/up launches,
then measure CUDA graph replay with a variable position. For greedy-only
callers a device argmax could avoid a 192 KiB download per step.
The [1.7B experiment](bench/README.md) tests the format specialisation,
launch fusion and device argmax ideas.

## Using a resident model

[Session and portability](SESSION.md) covers independent operations, GPU
selection by index or UUID and custom PTX for model-specific work.

Add `Dep { name: "forward" }` and `Dep { name: "eng_gpu", allow_ffi: true }`
to the caller and declare `ffi: Ffi {}` there. At the entry point use
`provide { std.Unsafe, eng_gpu.Driver }`. Pass the whole mapped file to
[`upload_gguf`](driver/packed.blood), for example
`eng_gpu.upload_gguf(file.bytes(), config, 512)?` with a `weights.Model`.
The mapping can be closed after upload. The following pattern releases
the device on both success and failure.

```blood
pub fn evaluate(bytes: [u8], config: forward.Config, ids: [u32]) -> Vec<f32>
    needs { std.Unsafe, eng_gpu.Driver } fails { eng_gpu.Error } {
    let d = eng_gpu.upload_gguf(bytes, config, 512)?
    let result = try d.eval(ids)
    d.close()?
    match move result {
        .Ok(logits) => logits,
        .Err(e) => fail e,
    }
}
```

For generation, keep the linear `Device` alive across calls to `d.eval(tokens)`.
Use `d.len()` for the current prefix length and `d.capacity()` for its limit.
`d.truncate(n)?` keeps the first n tokens and rejects attempts to extend
the cache. `d.reset()` starts a new sequence without reallocating.
`d.resident_bytes()` reports the entire device arena.
For greedy decoding use `d.greedy(tokens, count)?`. It returns exactly
`count` token IDs in one transfer, including any special tokens. Only the
last ID remains to be appended to the cache. Pass that ID as input when
continuing. A nonempty prompt and at least one prediction are required.
A prompt of length P with N predictions needs P + N − 1 free cache slots.
For streaming with a stop condition, request one prediction at a time.
Consume the device once with `d.close()?`.

For dense weights, use
`eng_gpu.upload(model, capacity, .F32)?` with a `forward.Model` or
`eng_gpu.load(source, config, capacity, .F32)?`. The latter calls `forward.load`
and can also fail with `forward.LoadError`. Both dense constructors accept `.F16`
for embedding and projection weights. Norm weights, activations, RoPE
coefficients, KV cache and accumulation remain F32, with double reductions
for RMSNorm and softmax.

Each Device owns one context, a core module, an optional fast module and an arena. The arena holds all
weights, scratch vectors reused across layers, RoPE tables and layer-major
KV storage. The driver measures free memory after context creation and module loading
and leaves a fixed 512 MiB reserve. Choose capacity
to cover prompt and decode. Invalid IDs and overlong requests fail before
any cache update. Reset changes only the cursor. Subsequent tokens overwrite
their KV slots before attention reads them. A pinned host buffer stages the
prompt and final readback. Each call makes the CUDA context current on the
calling thread, then pops it. Keep one owner and serialise calls.

[Forward evaluation](driver/forward.blood) processes up to 512 prompt positions
at a time and downloads only the last logits. Query row `i` can
attend to the existing prefix and rows 0 through `i`. The default score buffer
reserves `heads × capacity × chunk_rows` floats. The driver reduces the
chunk size to keep that product within 134,217,728 elements. For 32 heads
at 32,768 tokens it processes 128 rows at a time. In exact mode, when at
least 64 rows fit, each pass takes a multiple of 64 and leaves the tail
for a separate pass. With 16 heads and capacity 22,528 the score buffer
fits 372 rows, so a 372-token prompt runs as 320 rows followed by 52.
For Qwen2.5 the three projection biases are applied before rotation.

GGUF loading copies the tensor data including padding once. Each matrix
keeps its own GGML type. Embedding and projection kernels decode F32, F16,
Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and BF16 into registers.
Norm vectors can be F32, F16 or BF16. The default uses F32 activations.
Complete tiles of 128 outputs by 64 tokens reuse decoded weights and inputs
through shared memory. Tiled accumulation changes the order of floating-point
operations. On Qwen3 0.6B Q4_K_M, reading 372 tokens in one pass or in
passes of 320 and 52 changed the final logits by at most 0.000048 in one
test. The automatic split matched the explicit split bit for bit. All
eight greedy choices on the same histories agreed, but a close tie can
change the chosen token.
For other batches with more than one token, the shared `batched_rows`
kernel decodes a row once per group of up to eight input vectors.

For single tokens [the kernels](kernels/block.cu) use one warp per
projection row. The [vector kernels](kernels/vector.cuh) load four floats
at a time and combine partial sums within a warp. Exact mode keeps F32
activations and accumulation. The order of operations can differ between
batch sizes and from the CPU. For a fixed row reduction across batch sizes,
see [vector_rows](SESSION.md). Attention maps each query head to its KV group
and normalises only the visible prefix. SwiGLU fuses SiLU and multiplication.
The driver loads [embedded PTX](driver/block_ptx.blood) once. To regenerate
it offline after changing the CUDA source, run `make -C eng-gpu ptx` with
CUDA 12.6. The core PTX targets `sm_50` and the optional fast module targets `sm_80`. Both require PTX 8.5 support.

### Reading a prompt whole or one token at a time

The CPU reference preserves the same bits across these two ways of
reading a prompt. GPU `.Exact` can produce different low bits. In a
Q8_0 projection with 12,352 rows and 2,048 columns, the same input
produced different bits in 10,519 rows when run alone and in a batch
of 512. Against a double-precision sum, the largest absolute errors
were 5.63e-8 and 7.35e-8 respectively. Both were below 8e-8 on this
seeded input. This measurement gives no general bound on model logits.

The [projection dispatcher](driver/forward.blood) uses a vector
reduction for one token and a warp reduction for partial tiles in a
batch. Complete 128-row by 64-token tiles can instead accumulate
columns from left to right. A test that used that order on the first
12,288 rows at every batch size and a warp on the remaining 64 agreed
bit for bit across sizes 1 through 512. Its RMS error rose from 1.90e-8
to 9.61e-8 and single-token time rose from 34 to 1,299 microseconds.
The driver keeps the original dispatch.

Other projections can change order too. These are dispatch differences
identified from tensor shapes and source. Only the case above was
measured in that probe. Dimensions are output rows × input columns.

| Qwen4 projection | Shape | Where the order can change |
| --- | --- | --- |
| Recurrent output, Q8_0 | 2,048 × 4,096 | Single-vector, warp and full-tile paths. The recurrent layer explicitly requests warp reduction for some shorter prompts. |
| Mixer down and up, Q8_0 | 260 × 8,192 and 8,192 × 256 | A single vector uses grouped sums. At eight tokens the mixer requests warp reduction. |
| Per-layer embedding key and value, BF16 | 8,192 × 2,048 and 2,048 × 2,048 | Single-vector, warp and full-tile paths. |
| Loop projections, F32 | 128 × 16,384, 128 × 8,192 and 8,192 × 128 | Complete tiles use serial accumulation. |
| Output head, Q6_K | 248,320 × 2,048 | Applies when scoring multiple positions together. Last-position scoring always sends one vector. |

For generic projections, 16-byte aligned input at widths divisible by
256 can select a grouped single-vector sum for the 13 formats in
[`vector_dot`](kernels/vector.cuh). Q4_K also needs a four-byte aligned
weight pointer. Other single vectors use the ordinary warp sum. The
full-tile path requires a width divisible by 32. Indexed attention
selects the same quarter-row or warp order for its small and large
exact projections.

## Selecting fast mode

The default is `.Exact`. To opt in, supply the adapter and mode to
`eng_gpu.upload_gguf(file.bytes(), config, capacity, .Index { index: 0 }, .Fast)?`.
The dense `upload` and `load` constructors accept the same two trailing
arguments. The independent Session projections keep their F32 behaviour.
Use `d.mode()` to check what was selected. Fast loads a separate
[sm_80 module](kernels/fast.cu) only on compute capability 8.0 and above.
The int8 m16n8k32 instruction determines this minimum. An older device
recomputes the F32 memory requirement and can refuse an oversized request.

`eng_gpu.plan_gguf(bytes, config, capacity, mode)?` validates all required
weight names, shapes, GGML layouts and byte ranges without touching CUDA.
It returns the arena size for the requested mode, excluding the driver
context and the pinned host buffer. Upload checks available device memory
again after loading the modules.

Fast mode keeps the original GGUF payload resident. It quantises activations
in groups of 32 for Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K and the supported IQ
matrices. Larger batches use signed int8 tensor-core instructions. The
smaller matrix-vector path uses packed byte dot products. Q2_K, Q4_1 and
Q5_1 use the normal F32 projection when the output divides evenly into
tiles of 128 rows by 64 tokens and there are at least 64 tiles, or 56
for inputs at least 4,096 values wide. Smaller batches and partial tiles
keep the half-precision product for multi-token calls. A change
in rounding can affect which token wins a close tie.
Other batched projections with a suitable inner dimension round operands
to F16 and accumulate into F32. Irregular widths fall back to F32.
See [prompt kernels by width and tensor type](widths.md) for the tile
sizes and the measurements on SmolLM2 135M.

Fast RMS normalization sums squares in F32 with a pair of warp reductions.
Widths below 3,584 use 512 threads, wider rows use 1,024. The reduction
order for a given width stays fixed across prompt batches and single steps.
Exact mode retains the F64 sum of rounded squares. `Session.fast_rms` accepts
contiguous F32 rows, one F32 gain vector and an output that may alias the input exactly.

In a 512-token synthetic prompt followed by 256 forced tokens, the following
fast-mode results include full logit readback. Match counts compare each
greedy pick to exact mode on the same history. A lower logit error need
not mean more matching picks.

| Model (Q4_K_M) | Tokens/s before → after | Matches before → after | Relative L2 before → after |
|---|---:|---:|---:|
| Qwen3 4B | 199.7 → 220.0 | 245 → 243 | 0.0259 → 0.0233 |
| Qwen3.5 9B | 94.6 → 100.8 | 250 → 247 | 0.0171 → 0.0175 |

On Qwen3 4B, six earlier misses became matches and eight matches became
misses. The largest gap between the best exact logit and the exact logit
of the fast pick rose from 0.047 to 0.233. On Qwen3.5 9B, one miss became
a match and four matches became misses. The largest gap stayed at 0.130.

In both modes, single-token F16 and F32 matrices with a multiple of 32
input channels use [one warp per output](kernels/plain.cuh). Each lane
can load 16 terms ahead while retaining the original F32 accumulation
order. Gate and up projections of the same type share their input and
apply SwiGLU before writing the result.

At 512 tokens, fast F32 projections can convert the weight matrix once
for all token tiles. The converted weights occupy unused activation
space until the projection finishes. If the matrix does not fit, each
tile converts its own panel. Both use the same F16 rounding and the
same arena size.

For head widths 64 and 128 the cache holds F16 keys and values. Attention
uses an online softmax and retains no quadratic score matrix. Prompts longer
than 512 positions advance in causal chunks within one call, with a single
logit readback. The cache still grows linearly with capacity and attention
work still grows quadratically with sequence length. A memory plan alone
does not establish accuracy or throughput beyond a model's training context.

For batches of at least 16 tokens with a multiple of four query heads per
key/value head, [prompt attention](kernels/prompt_flash.cuh) shares each
16-position tile of keys and values across four query heads. Each warp
computes one head and masks positions after the query. Smaller batches
and other head groupings keep the single-warp kernel.

During single-token decoding, [split attention](kernels/sequence.cuh) assigns
each block a range of cached positions. A second launch combines the partial
weighted sums and denominators after rescaling them to a common maximum.
The partial results use the idle feed-forward gate buffer. The driver keeps
the single-block path when fewer than two ranges fit. Other head widths
use the original F32 attention and score buffer.

With four query heads per KV head, [grouped decoding](kernels/shared_kv.cuh)
reads a key and value once for several queries. At width 64, four heads
share each read from 1,024 visible positions. At width 128, two heads
share each read from 65 positions. Graph replay chooses the path from the
current cursor and reserves enough blocks for either path.


[Switching and interleaved decoding](bench/SWITCH.md) covers resident
sets, transfer measurements and memory limits. See [Session](SESSION.md)
for the API.

## Checks from the shared workspace root

```sh
export BLOOD_JOBS=2 BLOOD_THREADS=4
blood check eng-gpu
blood lint eng-gpu
blood test eng-gpu
blood test eng-gpu --engine native
out=$(mktemp -d)
blood build gpu_probe.main -o "$out/gpu_probe"
"$out/gpu_probe"
```

Only an exact `HEMO_GPU_TEST=1` enables hardware comparisons. Reserve an
approved window for any real model, including the SmolLM2 examples. Run one test
process at a time and check the free-memory reading before every run. For
the shared 3090, wait if it shows less than 3,000 MiB. Keep usage under
2,500 MiB. This example selects one SmolLM2 file on this single-card host.

```sh
source eng-gpu/bench/guard.sh
gpu_preflight 4500 &&
  HEMO_GPU_TEST=1 BLOOD_JOBS=2 BLOOD_THREADS=4 BLOOD_NO_VERDICT_CACHE=1 \
  blood test eng-gpu/driver --engine native --release --timeout 180 \
    --show-output -k 'Q4_K_M packed'
```

Use `1.7B Q4_K_M scale` for the larger file, with `--timeout 360`.
Other selectors are `F32 packed`, `f16 packed`, `Q8_0 packed`, `Q4_0 packed`
and `Q5_K_M packed`. Add `HEMO_VERIFY_LONG=1` to the guarded command for
the extra CPU comparison on 512 tokens. To capture a decode trace instead,
add `HEMO_PROFILE_DECODE=1` and prefix `blood test` in that command with
`nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite --output="$out/decode"`.
Use [the 1.7B profiler](bench/profile.cjs) with the larger model. The
[original query](decode-profile.sql) documents the older 30-layer launch
order used for the historical 135M results.

For the tiny model substitute `resident tiny`. For the discovery examples
use `gpu scale`, `gpu matmul` or `gpu matvec` individually. Without the
gate, `--show-output` explicitly reports skipped hardware comparisons.

## Discovery

The default command calls `getpid()` through libc. The tests check that value
against Blood's PID, exercise C function pointers with CPU stand-ins and cover
loader, symbol and driver failures. With the gate unset they never open CUDA.

`"$out/gpu_probe" --cuda` opens `libcuda.so.1`. It resolves two symbols,
checks for null addresses, calls [cuInit(0)](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__INITIALIZE.html)
and then [cuDeviceGetCount](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__DEVICE.html)
on success, and closes the handle. Exit codes are 0 for success (including zero
devices), 1 for a probe failure and 2 for invalid arguments.

On this host, `nvidia-smi` reported an RTX 3090, compute capability 8.6 and
driver 580.178.04. The opt-in command printed

```text
cuInit(0) = 0, cuDeviceGetCount = 0, devices = 1
```

`readelf -d "$out/gpu_probe"` listed only `libc.so.6` as a required library.
The before and after snapshots of compute PIDs matched.

## Running the kernel tests

The [three arithmetic tests](driver/compute_tests.blood) exercise the single-call API.
A skipped comparison only checks the CPU side.
Each comparison uses an absolute tolerance of
`1e-4` against a Blood CPU loop.

| Operation | Inputs | Requested device bytes |
| --- | --- | ---: |
| Scale by −2.5 | 1,024 floats, processed in place on the device | 4,096 |
| Row-major matmul | 17 × 13 and 13 × 19 | 3,164 |
| Plain f32 matvec | 131 × 23 and 23 | 12,668 |

The byte counts cover the live device buffers. After synchronisation and
readback, before cleanup, the tests query [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
for the test PID's GPU memory in MiB, which also reflects context overhead.
Each hardware test reported 258 MiB on the 3090. Missing process data is reported as unavailable.

## Compute API

[compute.blood](driver/compute.blood) accepts a closed set of operations.
All arrays are contiguous f32. The input lengths must match the dimensions,
and every flattened element count must be positive and fit in u32.
Pass an empty second input for scale. The result is a new host vector.

```blood
provide { std.Unsafe, eng_gpu.Driver } {
    let a: Vec<f32> = [3.0, 4.0]
    let x: Vec<f32> = [5.0, 6.0]
    let y = eng_gpu.compute(.Matvec { m: 1, k: 2 }, a, x)?
    // y[0] should be 39.0
}
```

The other operations are `.Scale { factor: -2.5 }` and
`.Matmul { m: 17, k: 13, n: 19 }` for A[m,k] × B[k,n].
Explicit calls to `compute` default to visible device 0. The environment gate applies
to tests only. The CLI never calls `compute`.

The driver resolves all symbols before creating the context. It loads
[embedded PTX 7.1](driver/kernels.blood) for `sm_50`, looks up the entry point,
allocates and uploads the data, then [launches](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__EXEC.html)
128 threads per block. The parameter array holds pointers to aligned host
slots, one per device pointer or scalar. Each thread computes one output.
The driver synchronises and copies the result back. A linear owner records
each successful acquisition and releases allocations, module and context in
reverse order on success and failure. Cleanup continues after errors. The
function belongs to the module and expires on unload.

Offline checks assembled the embedded PTX with CUDA 12.6 `ptxas`. A temporary
CPU library exercised the host ABI and returned CPU products. Fault injection
covered all 18 calls in the matmul path, including cleanup.


## Blood API and grants

The [CLI](main.blood) and [driver package](driver/driver.blood) are separate
workspace members. To reuse the driver, include `eng-gpu/driver` and `eng-forward` in the caller's
workspace. Two additional functions in namespace `eng_gpu` are

```blood
pub fn device_count() -> i32 needs { std.Unsafe, Driver } fails { Error }
pub fn compute(op: Op, a: [f32], b: [f32]) -> Vec<f32> needs { std.Unsafe, Driver } fails { Error }
```

The caller's package needs these fields. The empty local FFI declaration
authorises the root to provide `std.Unsafe`. The dependency grant alone failed
the compiler's service check. A separate consumer with both fields built.

```blood
deps: [Dep { name: "eng_gpu", allow_ffi: true }]
ffi: Ffi {}
```

In the program's entry point, propagate `eng_gpu.Error` with `?` or catch it and
read its `message`. [main.blood](main.blood) shows the latter.

```blood
provide { std.Unsafe, eng_gpu.Driver } {
    let count = eng_gpu.device_count()?
    // Use count here.
}
```

For a direct C call, declare the exact symbol in `ffi.symbols` and provide the
extern service. For example, the CLI declares `"getpid"` and uses

```blood
priv extern service Process {
    fn pid() -> i32 = "getpid";
}
```

For optional libraries, [driver/package.blood](driver/package.blood) links
`dl` and lists `dlopen`, `dlsym`, `dlclose` and the literal `"@indirect"`.
A wildcard excludes `@indirect`. `malloc` and `free` own host parameter storage.
The remaining symbols are CPU test fixtures.
`c"cuInit"` supplies a terminated C string. An operation such as
`@indirect priv fn count(fp: u64, mut devices: i32) -> i32` calls the address
in `fp`, passing just an `int *` to C. The return value is a CUDA status.
Keep addresses private. Foreign code has host process privileges. For
transitive FFI dependencies use the root's matching `Grant` with
`allow_ffi: true` as described in `blood guide packages` and `blood guide ffi`.

I also built a separate executable taking symbol addresses with `@c_symbol`
and typed `std.ffi.CFn` results. Its link configuration was

```blood
ffi: Ffi {
    symbols: ["cuInit", "cuModuleLoadData", "cuLaunchKernel",
              "cublasCreate_v2", "cublasGemmEx", "vkCmdDispatch"]
    linux: Link { libs: ["cuda", "cublas", "vulkan"] }
}
```

`readelf --dyn-syms -W` showed all six imports. The executable was never run.
`-lcublas` may need `LIBRARY_PATH` set to the CUDA `lib64` directory for `blood build`.
Blood rejected that absolute path in `lib_dirs`. Dynamic lookup avoids the
build-time dependency on those development libraries.

## Kernel production and remaining work

These commands ran entirely offline with CUDA 12.6 and glslang 15.1. Both
sources multiply each of the first `n` floats by a scalar. The generated files
are alternative build outputs. The driver embeds its own PTX directly.

```sh
out=$(mktemp -d)
nvcc --ptx -arch=compute_86 kernels/scale.cu -o "$out/scale.ptx"
ptxas -arch=sm_86 "$out/scale.ptx" -o "$out/scale.cubin"
glslangValidator -V kernels/scale.comp -o "$out/scale.spv"
spirv-val "$out/scale.spv"
```

* **CUDA driver and PTX.** [nvcc](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-compiler-driver-nvcc/index.html)
  emitted PTX 8.5 for `sm_86`. The assembler accepted it. The driver can JIT
  [NUL-terminated PTX](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__MODULE.html)
  without invoking nvcc. The driver must support the PTX version and target.
  Handwritten PTX is also valid. A cubin can skip PTX compilation on compatible
  cards. The resident backend reuses its context and buffers across calls.
* **cuBLAS.** The local `cublas_v2.h` maps `cublasCreate` to `cublasCreate_v2`.
  [Creating a handle](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html)
  uses resources in the current CUDA context. Reuse a handle for that context.
  `cublasGemmEx` needs supported input types, strides, layout and accumulation
  precision. Custom GGUF quantisation layouts need conversion or a specialised
  kernel. Dequantising whole weights can consume much more VRAM. Measure dense
  prefill separately from single-token decode.
* **Vulkan compute.** The validated SPIR-V has entry `main`, workgroup size
  128, a storage buffer at set 0 binding 0 and push constants for count and
  multiplier. It needs a compute queue, memory and descriptor management,
  shader module, pipeline, command recording, barriers and fences around
  [vkCmdDispatch](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdDispatch.html).
  This is worth considering for other GPU vendors. It adds more host code for
  the first NVIDIA target.


## Fit with Blood's packages

I matched the inspected source files to the Git blobs in v0.0.28
(`c3b7430d`). The installed compiler's `blood map --sig 'std.*gpu*'` returned
no matches.

* [gpu.Gpu](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/gpu/service.blood)
  models buffers, compute pipelines, bind groups, dispatch and fences.
  [Gpu.Sim](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/gpu/sim/state.blood)
  records dispatches. It cannot check kernel arithmetic. The
  [linear handles](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/gpu/handles.blood)
  have private fields. The service anticipates an in-package bridge for a
  native provider. Its formats include SPIR-V and omit PTX. Use a small
  engine-owned compute service for now. Borrow the lifetime model and
  consider reusing the lease tracker for asynchronous buffer reuse.
* [pkg/shader](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/shader/README.md)
  handles WGSL fragment shaders, uniforms, Metal output and CPU previews.
  It doesn't compile tensor kernels to PTX or SPIR-V.
* [pkg/blas/cblas](https://github.com/anomalyco/blood/blob/v0.0.28/pkg/blas/cblas/package.blood)
  demonstrates narrow native bindings and grants for CPU BLAS. cuBLAS needs
  its own device buffers and context-aware calls.

### Regenerating the fast quantized products

Run `make upstream LLAMA_DIR=path/to/llama.cpp` with a local Git checkout
containing the revision in `kernels/upstream.py`. The script checks the
MIT license and builds the selected CUDA kernels into embedded PTX.
Normal builds need only the embedded module. See [NOTICE](NOTICE) for
the exact source files and revision.

The C entry points in `kernels/upstream.cu` use ggml's Q8 activation
packers, MMVQ and MMQ. The generator changes their declarations to inline
device functions and keeps their bodies unchanged. It omits ggml's host
tensor and pool code, the FP4 packers and the separate multi-token MoE
launcher. The driver supplies dense or routed pointers directly. For small
dense products the driver can split the input dimension across blocks.
It uses the upstream stream-k reduction when fewer than two waves of
tiles fill under 90 percent of the available multiprocessors and there
is room for the partial sums beyond the last padded activation tile.
The split requires at least 1,024 input values in full 256-value panels.
At half a wave or more, it requires at least 4,096 input values. For
64-column tiles at 512 or more tokens, that latter threshold rises to
more than 5,120. Some [dense products](widths.md#wide-dense-tiles)
use a measured 128-column schedule instead. A split can change the
last bits of fast-mode sums. Exact mode keeps its original order.
For a dense comparison, `s.fast_rows(m, x, y, n, .None, 1, 1, false)?`
disables Stream-K and uses the original token chunks. See the
[rounding measurements](widths.md#stream-k-rounding-in-fast-mode).

`s.reading_rows(m, x, y, n, fast)?` chooses for a prompt: with `fast` and from 64 tokens on, 8-bit
tiles without Stream-K where there is one for the shape, and `vector_rows` otherwise. A token's floats
do not change with the other tokens of such a call. A call too long for
the tiles runs in pieces of 64 to 512 tokens, if the width is a multiple of 256 up to 32,768.
`Stats.exact_reads` counts the successfully queued products of 64 or more tokens that asked for `fast`
and still ran `vector_rows`. IQ2_XXS and IQ2_XS have no llama.cpp tile, so from
64 tokens on `fast_rows` takes the 64 x 64 tile of `kernels/fast.cu` for them.

The generic fast driver selects MMQ for Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS,
IQ3_S, IQ2_S, IQ4_NL and IQ4_XS with more than eight tokens, a width divisible by
256, aligned inputs and space for the final activation tile. Q8_0, Q4_K and
Q5_K handle partial 128-row tiles. The other types require whole tiles.
On first use `Session.fast_rows` tries to reserve space for 512 packed
inputs of width 19,968 and one 128 × 128 tile of partial sums per
multiprocessor. On an RTX 3090 this takes 16,884,736 bytes. If memory
is short, it retries at width 12,288 (12,461,056 bytes on that card),
then with 5 MiB plus 32 KiB per multiprocessor, then 5 MiB alone.
The generic model uses its existing activation buffer.

With a wide kernel and enough packing space, these down projections
can process 512 tokens in one product (output rows × input width).

| Shape | Formats |
| --- | --- |
| 4,096 × 12,288 | Q4_K, Q6_K |
| 5,120 × 17,408 | Q4_K, Q5_K, Q6_K, IQ4_XS |
| 6,656 × 19,968 | Q4_K |

Otherwise, inputs above 512 × 8,192 floats split along token boundaries
for widths divisible by 256 up to 32,768. For example, 512 vectors of
width 17,408 run in pieces of 240, 208 and 64. Call `s.uses_mmq(m, x, tokens)`
to check dense dispatch for a valid input on a supported device. Single-token
decode uses MMVQ for dense Q3_K and Q5_K and for supported Q6_K and IQ
matrices. In `Session.fast_rows`, dense Q3_K calls of two through eight
tokens use the exact product. Q3_K with routing IDs is unsupported. Generic batches of
two through 63 keep the previous fast path. `Session.fast_rows` also
uses MMVQ for Q6_K, IQ3_XXS, IQ3_S, IQ2_S and IQ4_XS on short batches
and routed products. On Q4_K the eight-column MMVQ path applies to
dense products with at least 4096 output rows and an even row count.
Fallback kernels handle other widths, alignments and batch sizes.

Dense Q4_K, Q5_K, Q6_K and NVFP4 products of 4 to 24 tokens with at least 2,048 inputs
use llama.cpp's few-row kernel in `.Fast` mode, in `project` and in `Session.fast_rows`.
`uses_mmq` does not report it.
It packs the input in groups of eight tokens. Its sums differ in the last bits from those
of the tiles and the row kernels.

In the comparison on an RTX 3090, SmolLM2-1.7B Q4_K_M prefill at 512
tokens measured 7,213 tokens/s with the previous fast kernels and
15,556 with the upstream products. The llama.cpp CUDA reference measured
15,531 in the same window. These are medians of three trials. The
comparison build used upstream products for short calls too.

For single-token Q4_K decode, one launch handles Q, K and V (including
a Q6_K V). Another reads each activation group once for the gate and up
rows and computes SwiGLU. Q4_K residual projections add directly to the
residual. The rotary kernel can write the half-precision cache directly.

On SmolLM2-1.7B Q4_K_M the median of five 31-step decode trials was
312 tokens/s before these changes, 369 with the fused products and
upstream MMVQ, and 407 with graph replay enabled. The CUDA reference
measured 381 in the same run. All 64 greedy IDs matched the earlier fast
path on that prompt. MMVQ changed the logits (peak difference 0.2845
on the first decode step), while replay matched eager execution exactly.

**The fast four-prompt greedy test still fails.** Both fast versions
matched 117 of 128 IDs across the four common prefixes. On the 61-token
prompt the first difference came at prediction 22, with ID 2779 against
the CUDA reference's 4149. The reference gap was 0.0180645. The largest
absolute logit error in the upstream comparison was 1.472, below the
2.0 limit. The test still requires all 128 greedy IDs. Use exact mode
for correctness checks.
