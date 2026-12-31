# SmolLM2-1.7B-Instruct Q4_K_M on the RTX 3090

## Exclusive card run on 31 December 2026

[window.sh](window.sh) ran on one RTX 3090 with no other process on
the card. All three implementations produced the same 32
greedy IDs on “The capital of France is”. The table gives medians of
three trials, with rates in tokens/s and sampled process memory in MiB.

| Implementation | Device greedy decode or llama.cpp greedy | 512-token prefill | GPU MiB |
| --- | ---: | ---: | ---: |
| Blood tiled F32 | 164.71 | 1,696.80 | 1,536 |
| Blood fast | 193.58 | 3,727.88 | 1,422 |
| llama.cpp CUDA | 252.61 | 9,630.52 | 1,502 |

The host load average was about 35. The llama.cpp decode trials ranged
from 190.48 to 276.97, so treat decode rates as indicative. Fast prefill
was 2.20× the F32 rate, with a further 2.58× needed to match llama.cpp.
The fast device arena was 1,218,783,232 bytes. The timed prototype used
MMQ for batches above one, Q8_1 for single rows and F16 fused attention.
The run predates the short-batch dispatch and long-context changes. The
log is not in the repository.

## Tiled F32 prefill

On the shared RTX 3090, the portable build went from 453 to 1,430 tokens/s
for a 512-token prompt. The new rate is the median of 1,497, 1,417 and
1,430. The same run reached 134.52 tokens/s with host argmax and 146.57
with device argmax. All 32 greedy tokens matched the CPU, with a maximum
absolute logit difference of 3.34e-5. A 257 + 255 split differed from a
single 512-token batch by at most 9.16e-5. The process sample was 1,536 MiB.
A fresh llama.cpp run gave 9,464 tokens/s prefill and 232.33 decode.

[The prefill profiler](prefill.cjs) shows where tiling helped. On a development
build, computing the score matrix took 5.13 ms, down from 103 ms per prompt.
Projection still took 279 ms. These timings include profiling overhead and
precede the warp softmax change.

## Earlier measurements before tiling

Rates below are tokens/s. Each pair gives two unprofiled runs, each the
median of three trials. Device greedy improved decode by roughly 3× over
the original host-greedy path. Prefill remains the largest gap.

| Implementation | Decode | 512-token prefill | GPU process MiB |
| --- | ---: | ---: | ---: |
| Blood before, host greedy | 46.73 / 42.93 | 298.64 / 264.12 | 1,534 |
| Blood after, host greedy | 111.92 / 122.36 | 472.90 / 491.94 | 1,534 |
| Blood after, device greedy | 141.11 / 137.09 | same prefill | 1,534 |
| llama.cpp CUDA | 188.71 / 197.42 | 9,212.73 / 9,343.52 | 1,502 |

llama.cpp reported 25/25 layers offloaded. It retained a 78.75 MiB
CPU-mapped model buffer and used 96 MiB of F16 KV storage on CUDA.
Blood uses F32 KV and ordered F32 arithmetic. The 32 greedy IDs also
matched llama.cpp on this prompt. The timings compare the implementations
as run, with different numerical paths. The Blood runs overlapped the
CPU build of the CUDA reference on separate cores. The llama.cpp runs
followed the build. Process memory was sampled after the reference prefill.

## Inputs and correctness

I used [bartowski's Q4_K_M GGUF](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/blob/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf).
The downloaded SHA-256 matched `77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7`.
The 24 layers have 32 query heads, 32 KV heads and a width of 2,048.
The file contains 144 Q4_K matrices, 25 Q6_K matrices and 49 F32 vectors.

Both GPU APIs returned the same 32 greedy IDs as the CPU float forward pass
on this file. I also checked all 32 against `engine.mapped` in an isolated
CPU run. The maximum absolute error across 32 × 49,152 returned logits
against `forward.load` with `weights.Model.values` was 3.34e-5.
The CPU float model is used only by the comparison test.
Splitting a 512-token prompt after token 257 gave the same final logits as
the single batch. The split exercises the partial-tile fallback.

The GPU stores 1,053,827,072 bytes of weights including alignment padding.
With a 512-token capacity the arena is 1,339,369,472 bytes, including
285,542,400 bytes of KV, scores, activations and other working space.
Process memory sampled after decode was 1,534 MiB unprofiled and 1,562 MiB
under Nsight Systems. These readings include context overhead and are
samples. Peak usage was not measured.

## Method

Blood 0.0.28 release and [the llama.cpp adapter](reference.cpp) use the
same [fixture](../../engine/testdata/ref_tokens.txt). The prompt is
`504 3575 282 4649 314` (“The capital of France is”). Decode timing covers
31 further evaluations after the prompt, for 32 predictions including
special IDs. With the logits API, each timed iteration chooses the next ID
on the host and returns a full logit row. With `d.greedy`, the GPU chooses
the first ID during prompt evaluation, then returns the next 31 IDs in
a single transfer. Neither path stops early at EOS.

For prefill both programs use the fixture's second line repeated 16 times.
After a 257 + 255 warm-up, each timed call starts at position zero, evaluates
512 tokens in one batch and returns the final logits. Timings exclude file
I/O, model upload, CPU reference generation, comparisons and profiling.
This was a shared GPU. The tests ran one process at a time.

## Decode profile

[Raw measurements](profile.txt) are means in microseconds per token over
93 steps in separate Nsight Systems runs. The table groups fused residual
adds with their output projections. Before fusion, the adds were separate
`combine` launches.

| GPU work, µs/token | Original logits | Fused logits | Device greedy |
| --- | ---: | ---: | ---: |
| Embedding | 1.90 | 1.83 | 2.01 |
| RMSNorm | 638.90 | 645.59 | 555.31 |
| Attention projections | 3,705.94 | 1,203.91 | 1,270.99 |
| RoPE | 63.37 | 44.30 | 44.34 |
| Attention scores | 54.68 | 60.47 | 60.51 |
| Softmax | 114.97 | 116.24 | 136.35 |
| Attention value sum | 65.92 | 66.32 | 74.34 |
| Feed-forward projections | 12,308.91 | 3,118.61 | 3,864.19 |
| Elementwise operations | 124.13 | 50.68 | 50.88 |
| Vocabulary projection | 929.54 | 443.65 | 202.09 |
| Argmax | — | — | 95.91 |
| Total active kernel time | 18,008.26 | 5,751.58 | 6,356.93 |
| Gaps between kernels | 1,087.04 | 796.93 | 756.12 |

Feed-forward projections dominated both versions. The original projections
including attention and logits used 94% of active kernel time. The new
logits path spends 83% there, with 54% in the feed-forward projections
alone. The main changes are format-specific decoding of eight groups
per superblock with ordered F32 FMAs, joint Q/K/V, gate/up and RoPE
launches, and folding residual adds into output projections. Prefill reuses
weights and activations in 8-token by 4-output tiles. The timing compares
the changes together and cannot attribute the gain to fusion alone.

| Host and transfer timing, µs/token | Original logits | Fused logits | Device greedy |
| --- | ---: | ---: | ---: |
| Kernel launches per token | 411 | 267 | 268 |
| Time in cuLaunchKernel | 1,510.63 | 904.81 | 6,067.67 |
| First launch start to final launch return | 1,641.79 | 991.07 | 6,167.18 |
| Explicit cuCtxSynchronize | 17,934.52 | — | — |
| Synchronous readback API | 122.47 | 6,166.06 | 964.41 |
| GPU copy time | 20.24 | 18.61 | 0.07 |
| Last kernel end to host return | 250.70 | 113.03 | 12.12 |
| First launch to completed download | 19,732.82 | 7,157.95 | 7,131.62 |

Host and GPU intervals overlap. The blocking read into pinned memory now
waits for queued work, so adding its duration to kernel time would count
the same work twice. For greedy decoding, enqueueing 31 steps in a row
moves much of that waiting into the launch calls. The entire 31-token
sequence downloads 124 bytes, versus 196,608 bytes per step with logits.
The greedy figures divide each sequence by 31. The profile excludes the
host's logit scan, context push/pop and any time outside these API bounds.

## Reproduce

From the workspace root, build the reference against the local llama.cpp
checkout (tested at `050ee92d04c2e1f639025786dea701c70e7d4204`).

```sh
ref="$PWD/models/ref-build-gpu"
src="$HOME/llm/llama.cpp"
cmake -S "$src" -B "$ref" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$ref" --target llama -j 2
g++ -std=c++17 -O3 -Wall -Wextra -I"$src/include" -I"$src/ggml/include" \
    eng-gpu/bench/reference.cpp -L"$ref/bin" -Wl,-rpath,"$ref/bin" -lllama -o "$ref/reference"
```

Run real weights only when nothing else uses the card. On a single-card
host run only one test process at a time, with 4,500 MiB free before
each test and a 2,500 MiB per-process budget. `HEMO_WINDOW=open` tells the scripts the card is free.

```sh
run_on_shared_card() {
    source eng-gpu/bench/guard.sh
    gpu_preflight 4500 && "$@"
}
run_on_shared_card "$ref/reference" models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf \
    engine/testdata/ref_tokens.txt
run_on_shared_card env HEMO_GPU_TEST=1 BLOOD_NO_VERDICT_CACHE=1 BLOOD_JOBS=2 BLOOD_THREADS=4 \
    blood test eng-gpu/driver -k '1.7B Q4_K_M scale' --engine native --release \
    --timeout 360 --show-output
```

For the profile run, insert the following command prefix before `blood test`
in the guarded invocation above. Choose a fresh output basename each time.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite --output="$ref/decode"
```

[The analysis script](profile.cjs) reads the SQLite export with Node 24.
Run `node eng-gpu/bench/profile.cjs "$ref/decode.sqlite"`. It uses launch
correlation IDs, excludes prompt batches, and checks the sample count and
launch order assumptions. The original measurements predate the kernel changes.

## Release benchmark and fast oracle

Use the reference build above, then build the Blood CLI from the workspace
root. The planning command only reads the model. The benchmark requires a
reserved GPU window and runs the two Blood modes and llama.cpp in sequence.
The memory samples come from the child PID and may miss brief peaks.

The probe prints both 512-token arena sizes and the mapped file size.
Before each stage the runner requires room for the file plus 6 GiB of
available host memory. On the GPU it requires the planned arena rounded
up to MiB plus 1,024 MiB, with a minimum of 4,500 MiB free. The runner
checks the actual Blood mode and arena size against the plan. For
llama.cpp it uses the larger Blood arena as an estimate and checks the
log for full layer offload. Run `bash eng-gpu/bench/budget.test.sh` to
check the limits without a GPU.

```sh
blood build gpu_probe.main --release -o "$ref/gpu_probe"
model=models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf
"$ref/gpu_probe" --plan "$model"
env HEMO_GPU_TEST=1 timeout -k 3 75 bash eng-gpu/bench/window.sh "$model" engine/testdata/ref_tokens.txt
```

Pass any supported LLaMA-family GGUF and a matching two-line ID file.
The first line contains the prompt, the second exactly 32 continuation
IDs. An optional third path provides 32 rows of little-endian F32 logits
in vocabulary order. Both Blood modes compare those rows under the same
teacher-forced prefix. The timed runs use greedy decoding independently.
A tab-separated manifest of these arguments works with `bench/zoo.sh`.
A row beginning with `switch` followed by two model paths measures a
pair of packed files with the [switch harness](SWITCH.md). The script prints greedy agreement for each mode. Its exit
status measures execution success, while the gated tests assert parity.

For a fresh four-prompt oracle, run the following in an exclusive slot.
The optional third argument to `reference` saves text IDs and little-endian
F32 logits for all 128 steps, plus the final logit row for the 512-token
fixture. Regenerate these files after changing the model or reference.

```sh
run_on_shared_card "$ref/reference" "$model" \
    engine/testdata/ref_tokens.txt "$ref/fast"
run_on_shared_card env HEMO_GPU_TEST=1 HEMO_GPU_ROOT="$PWD" \
    BLOOD_NO_VERDICT_CACHE=1 BLOOD_JOBS=2 BLOOD_THREADS=4 blood test eng-gpu/driver \
    -k 'gpu fast reference' --engine native --release --timeout 360 --show-output
```

The test feeds each reference token to both paths for the logit comparison
and measures a separate free-running greedy sequence. The independent
`gpu fast packed and half tiles` and `gpu fast grouped attention` tests
need no model files.

### Four-prompt results

A later fast kernel reached 6061 prefill tokens/s in a separate shared-card
run. That run failed the strict four-prompt test. The first three sequences
matched for 32 tokens. On the 61-token prompt the first difference came at
prediction 22 (reference ID 4149, fast ID 2779, reference gap 0.0180645).
The maximum absolute logit error across the 128 teacher-forced rows was
1.00433 and the 512-token prompt error was 1.36042. Keep the exact mode
for correctness checks. The fast test still requires all 128 greedy IDs.

## Interleaved comparisons

[Model coverage and card budgets](COVERAGE.md) lists which GGUF files can
use this probe, which need a different decoder and how to size larger runs.

Use the two release binaries built above. On an exclusive GPU, run
`bash eng-gpu/bench/compare.sh models/compare.tsv` from the workspace
root with the window flag supplied by the operator. The script needs
Bash, Node.js and the same tools as `window.sh`.

Each manifest row contains a GGUF path and an ID fixture path separated
by a tab. An optional third field labels a row `public model` or
`small control`. Use the former for the public results table. Rows
starting with `switch` are skipped so an existing zoo manifest also works.
The ID file contains a prompt on line one and 32 continuation IDs on line
two. Each engine repeats the continuation to make the 512-token input.
The decode rate covers 31 steps after the first token.

Each model runs in three rounds. Exact, fast and llama.cpp CUDA rotate
through first, second and third position. Each process runs three
decode trials and three prefill trials. Discard the first trial of each
metric in each process and take the median of the six remaining rates.
The report includes all six rates and the positions where the 32 greedy
IDs differ from llama.cpp. It rejects missing trials, changes to the
greedy sequence within an implementation and silent mode or replay
fallback. Run `node eng-gpu/bench/compare.test.cjs` for a device-free
check of the report.
