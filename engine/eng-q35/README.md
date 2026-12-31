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
