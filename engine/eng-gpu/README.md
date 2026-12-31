# NVIDIA compute from Blood 0.0.28

The [resident backend](driver/device.blood) runs the LLaMA-family forward pass
on a selected CUDA adapter (visible index 0 by default). It accepts the same `forward.Config`, tensor names and
`forward.Weights` source as [the CPU reference](../eng-forward/forward.blood).
The executable remains CPU-only until the caller explicitly enters a GPU API.
No CUDA toolkit or Python is needed at runtime.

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

[Forward evaluation](driver/forward.blood) submits all prompt positions
together per layer and downloads only the last logits. Query row `i` can
attend to the existing prefix and rows 0 through `i`. The default score buffer
reserves `heads × capacity²` floats, which limits long contexts.
The implementation covers the bias-free CPU architecture.

GGUF loading copies the tensor data including padding once. Each matrix
keeps its own GGML type. Embedding and projection kernels decode F32, F16,
Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and BF16 into registers.
Norm vectors can be F32, F16 or BF16. The default uses F32 activations.
Complete tiles of 128 outputs by 64 tokens reuse decoded weights and inputs
through shared memory. Tiled accumulation changes the order of floating-point
operations. A prompt split across tiles may have slightly different logits.
For other batches with more than one token, the shared `batched_rows`
kernel decodes a row once per group of up to eight input vectors.

For single tokens [the kernels](kernels/block.cu) use one warp per
projection row with the CPU dot reduction order. Attention maps each query head to its KV group
and normalises only the visible prefix. SwiGLU fuses SiLU and multiplication.
The driver loads [embedded PTX](driver/block_ptx.blood) once. To regenerate
it offline after changing the CUDA source, run `make -C eng-gpu ptx` with
CUDA 12.6. The core PTX targets `sm_50` and the optional fast module targets `sm_80`. Both require PTX 8.5 support.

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
smaller matrix-vector path uses packed byte dot products. For other formats
with a suitable inner dimension, batched projections round operands to
F16 and accumulate into F32. Irregular widths fall back to F32.

For head widths 64 and 128 the cache holds F16 keys and values. Attention
uses an online softmax and retains no quadratic score matrix. Prompts longer
than 512 positions advance in causal chunks within one call, with a single
logit readback. The cache still grows linearly with capacity and attention
work still grows quadratically with sequence length. A memory plan alone
does not establish accuracy or throughput beyond a model's training context.
Other head widths use the original F32 attention and score buffer.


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
