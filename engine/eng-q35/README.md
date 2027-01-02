# Qwen35 text decoder

[GRAPH.md](GRAPH.md) describes the target pass, the optional NextN block and the llama.cpp reference. The decoder accepts token IDs. It validates the draft descriptors and runs the target layers only.

## Load and evaluate

Open a single GGUF with `weights.open(path)?`. Use `q35.describe(file)?` for a descriptor-only check. It uses `arch.describe`, checks every expected tensor by name, rank, dimensions, encoding and byte extent, and rejects extra names. The supported layout has a separate output head, unscaled text RoPE, F32 norms and convolution parameters, and F32, Q4_K or Q6_K projections. The header reports the number bound and the split between target attention types. Its `target_bytes` and `draft_bytes` fields count packed tensor data, excluding alignment, workspace and cache memory.

For CPU inference keep the file open while the model borrows its packed rows. Only the small F32 vectors and convolution kernels are copied. Each state belongs to one model and sequence.

```blood
let m = q35.load(file)?
let st = q35.State.new(m)?
let prompt = m.eval(mut st, ids, 4)?
let next = forward.greedy(prompt)
let logits = m.eval(mut st, [next], 4)?
```

Calls append a nonempty batch and return the final row of logits. The worker count defaults to one and is bounded at eight, with a four-worker limit in the recurrent branch. Use `q35.load(file, .Ggml)?` for GGML-compatible activation quantization and recurrent arithmetic. The default `.Fused` keeps activations in floating point. Use `st.len()` for the position, `st.reset()?` to start over, and `st.clone()` to take an independent CPU snapshot.

GPU decoding defaults to floating-point activations. Pass a final `true` to `q35.upload` or `q35.upload_bound` to use int8 activations for supported recurrent, attention, feed-forward and vocabulary projections. Other products keep floating-point activations. The choice applies to the whole cache and can change token selection. Read `g.fast` to check the requested mode.

In fast mode a single token adds the residual, normalizes the row and writes its int8 codes
in one launch, and every matrix that reads the row shares those codes. On an RTX 3090, 300
steps each way in one process, a step of Qwen3.8 27B took 0.53 ms less after 1,124 tokens
(standard error 0.13) and 0.60 ms less after 4,096 (0.11), about 2.5 percent. For Qwen3.5 9B
and Ornith 1.5 9B the difference was within the noise. Exact mode is unchanged.

In fast mode `q35.upload_bound` also takes `.F16` as its last argument and keeps keys and values in half precision. Exact mode refuses it and always keeps F32. In 300 steps each way on an RTX 3090, F16 saved these milliseconds a step (standard error in brackets):

| model | after 1,124 tokens | after 4,096 tokens |
|---|---:|---:|
| Qwen3.5 9B | 0.06 (0.06) | 0.17 (0.03) |
| Ornith 1.5 9B | 0.11 (0.13) | 0.20 (0.05) |
| Qwen3.8 27B | 0.02 (0.08) | 0.35 (0.04) |

The gain at 1,124 tokens is within the noise. Over 2,000 steps of a text of more than 1,000 words, fast mode picked the same token as exact mode 1,934 times with F32 and 1,933 with F16 on the 9B, 1,903 and 1,904 on Ornith, and 1,968 and 1,971 on the 27B.

Fast mode can replay a single token after one eager step has loaded the kernels. This requires a batch capacity of at least two IDs and dense attention, F32 or F16, with 256 channels per head, four or six query heads per KV head and at least 512 visible positions including the new token. The graph reads the current token and position from the existing ID buffer. The host advances all attention lengths together after reading the logits. Batches, shorter prefixes, unsupported shapes, declined captures and replaced graphs use eager execution. A driver error propagates to the caller.

GPU inference takes an existing `eng_gpu.Session`. Choose a context limit for the KV cache and a maximum batch for activation buffers. Use `q35.gpu_bytes(file, context, batch)?` before upload to reserve an upper bound for the packed target, state, scratch and alignment. This header-only calculation excludes CUDA context and module overhead. Upload copies the target's packed projections once. Use the same session for the lifetime of the decoder.

```blood
let g = q35.upload(mut s, file, context, batch)?
let prompt = g.eval(mut s, ids)?
let logits = g.eval(mut s, [forward.greedy(prompt)])?
```

For an existing bound CPU model use `m.gpu_bytes(context, batch)?` and `q35.upload_bound(mut s, m, context, batch)?`. The latter copies the mapped matrix payloads directly and reuses the small decoded vectors. No file handle crosses the worker boundary.

The recurrent state, KV histories, residuals and scratch stay on the card. Only IDs and the final logit row cross the device boundary in normal evaluation. Use `g.len()` and `g.reset()?` for sequence management. Reset after a failed launch before replaying a prefix. A cloned GPU handle would share device storage, so use separate uploads for independent sequences.

## Checks

Run from eng-q35. The reference directory contains the synthetic fixture scripts, the CPU-only llama.cpp runner and its taps. Set Q35_REF explicitly to require these files. Q35_HEADER enables the optional 27B descriptor check and never feeds its file to the evaluator.

```sh
export BLOOD_JOBS=2 BLOOD_THREADS=4 BLOOD_NO_VERDICT_CACHE=1
export Q35_REF="$PWD/../models/ref-qwen35"
blood check .
blood lint .
HEMO_GPU_TEST=0 blood test . --show-output
```

The F32 checks compare every target block residual and all logits for a 16-token prefill and 16 single-token steps with absolute tolerance 1e-4. They also compare the greedy choices and a 12-token continuation seeded with the first four IDs. The second synthetic file exercises the packed matrix types with 128-wide recurrent and 256-wide full heads.

Check free memory immediately before the run. Use 4500 MiB as the minimum when sharing a parity slot and keep 2500 MiB free. This test uses an 8 MiB session arena and a 500 MiB process limit.

```sh
nvidia-smi --query-gpu=memory.free --format=csv,noheader
HEMO_GPU_TEST=1 blood test . --engine native --release --timeout 180 --show-output
```

### Two llama.cpp versions

The two modes follow different llama.cpp builds, which do not agree with each other in every bit.

| | `.Fused` (default) and the GPU | `.Ggml` |
|---|---|---|
| Follows | `050ee92`, within a tolerance | `4066b9d`, bit for bit where tested |
| Query and key norm in recurrent blocks | `x / max(sqrt(sum), eps)` | `x / sqrt(sum + eps)`, as an RMS norm and a scale |
| Same logits however a prompt is split | yes, where tested | no, and neither has llama.cpp |

The norm is a difference in the formula, so it grows when a query or key is small. `4066b9d` also
computes softplus as `log1pf(expf(x))` where `050ee92` has `logf(1 + expf(x))`, and adds Q4_K and
Q6_K products in another order from 8 tokens a call. Compare `.Ggml` with `4066b9d` only.

`stage_tests.blood` checks every stage, the stored state and all logits of the packed fixture
against `packed/`, written by `dump-file` in the reference directory. It covers 16 tokens in one
call and 16 calls of one. That dump asks for every row. A chat asks for the last one, and llama.cpp
then drops the others before the last block's feed-forward, which changes its sum order; a second
test covers that with prompts of 5 to 36 tokens on `packed-wide.gguf`.

Matrices may be F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ3_S or IQ4_XS. Small files of each packed
type have the bits of `4066b9d`, a token a call and with the prompt in one call.
The real Qwen3.6 27B (Q4_K_M) has the same bits as `4066b9d` in all 16 rows compared: 8 after a
20-token prompt fed one token a call, and 8 after the same prompt in one call. The numbers below are
all against `050ee92`.

## Real Qwen3.6 27B

Run the mapped model only when nothing else uses the card. The reference scripts and logs are not in the repository. The Q4_K_M file with native MTP binds 866 of 866 tensors. This run used the 64 target layers. The reference is CPU-only llama.cpp `050ee92` with mmap, eight threads, F32 KV, flash attention disabled and no weight repacking.

The request was “Explain why the sky looks blue.” with thinking disabled. The file's chat template rendered to the same 100 bytes in both engines. Encoding gave the same 20 IDs and decoding restored the original bytes. All runs read the saved llama.cpp prompt IDs for the model comparison.

| CPU run | Prompt seconds | Decode seconds/token | Greedy IDs matching llama.cpp step |
|---|---:|---:|---:|
| llama.cpp prefill | 83.62 | 2.370 | 32/32 |
| llama.cpp single steps | 40.90 | 1.107 | 32/32 |
| Blood .Fused prefill | 73.53 | 3.611 | 32/32 |

Blood also ran the prompt one token at a time in 77.36 seconds. All 248,320 final prompt logits matched the batched result exactly. Projecting 32 successive greedy choices gave the same IDs as both reference runs. Across the 32 distributions the maximum absolute error was 0.67810 against llama.cpp step and 1.02025 against llama.cpp prefill. Relative RMS differences were 2.66% and 2.90%. The two reference runs differed by up to 0.91463.

In a separate .Ggml run the two Blood prompt paths also matched exactly. The final prompt logits differed by up to 0.66582 against llama.cpp step and 0.73841 against llama.cpp prefill. The coordinator stopped the continuation to protect the live workload. No 32-token result is available for .Ggml. The host was busy and cache residency varied between runs, so these wall times are unsuitable for a speed comparison.

### Real GPU comparison

On the RTX 3090, the second window attempt completed in 70.13 seconds including 64.64 seconds for upload. The first attempt timed out after 110 seconds while reading the mapped file. The successful run used the same 20 input IDs and 32 greedy steps as the CPU. It measured 19.44 prefill tokens/s and 13.95 decode tokens/s. The process peaked at 16,642 MiB GPU and 15,994 MiB host RSS in the monitor. The 16 GiB session used 16,735,260,784 bytes including trace storage against a 16,735,275,016-byte estimate.

All 32 greedy IDs matched Blood .Fused and both llama.cpp runs. The maximum absolute logit error against .Fused was 2.44e-5 across the shared continuation. Reset and replay gave identical prompt logits. Five of 64 block residuals exceeded 1e-4 absolute error, with the largest at block 63 (1.984e-4). The worst relative RMS error was 1.047e-6 at block 61. The GPU probe was prebuilt before the eight-lane recurrent kernel change.

The later server upload path was checked separately on the synthetic fixtures. In the gated release run, the F32 model's largest absolute logit difference from llama.cpp was 1.67e-6, with all 16 greedy choices and 12 generated IDs matching. The packed Q4_K/Q6_K model used `upload_bound` and matched the Blood CPU logits within 3.58e-7 in prefill and single steps.

## Clearing GPU state

`g.mark(mut s)?` notes the present place and `g.rewind(mut s, mark)?` goes back to it. A mark copies the recurrent state to host memory, `g.mark_bytes()` bytes whatever the length of the sequence. Keys and values stay on the card and are only shortened. A reset, a wipe or a rewind to an earlier mark ends it, and `g.reaches(mark)` tells. A refused mark changes nothing.

`Gpu.state_bytes()` counts live attention and recurrent payload bytes. `Gpu.wipe(mut s)?` resets the position, discards pending output, clears the entire cache and activation buffers, and synchronizes through the driver's transfer wipe. Stop readers first. If any operation fails, close the session. Weights stay resident after a successful wipe.
