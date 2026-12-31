# q4moe_gpu

The Qwen4Exp hyper-connection mixer, output head and mixture-of-experts feed-forward on an
`eng_gpu.Session`. It mirrors the batch forms of the CPU package `q4moe`
([../eng-q4-moe](../eng-q4-moe/README.md)): every buffer is a slice of the session arena
holding one token after another.

```blood
let s = eng_gpu.new_session(bytes)?
let w = q4moe_gpu.Work.new(mut s, q4moe_gpu.Shape { d, streams, rank, experts, used, ff, shared_ff, tokens })?
let gate = q4moe_gpu.matrix(mut s, tensor_bytes, kind, ff * experts, d)?   // an expert bank, whole
q4moe_gpu.mix(mut s, w, attn, x, mixed, logits, tokens)?
// ... attention on `mixed`, giving `branch` ...
q4moe_gpu.inject(mut s, w, x, branch, logits, tokens)?
q4moe_gpu.mix(mut s, w, ffn, x, mixed, logits, tokens)?
q4moe_gpu.moe(mut s, w, experts, mixed, branch, tokens)?    // w.ids, w.weights: the routes
q4moe_gpu.inject(mut s, w, x, branch, logits, tokens)?
q4moe_gpu.head(mut s, w, top, output, x, vocab_logits, tokens)?
```

- Weights are `eng_gpu.Matrix` (`eng_gpu.matrix` uploads a tensor in its GGUF encoding);
  `floats` uploads `f32` values (the norms). An expert tensor is one matrix with
  `rows = outputs * experts`.
- `Work.new` loads the kernels and allocates the working buffers for up to `shape.tokens`
  tokens a call. Nothing is freed before `s.close()`.
- `mix` is two launches: the norm fused into the down rows, then the up rows with the gated
  mean. The fallback `moe` path uses four launches for router logits with the shared expert's hidden layer; softmax and top
  `used` (likeliest first, ties to the lower id), one block a token; the chosen experts' gate
  and up rows with SwiGLU; every down row with the shared expert and the weighted sum. Only
  the chosen experts' rows are read, and nothing crosses to the host. A row is cut over four
  warps when a quarter of it is a whole number of stored blocks, through `dot()` from
  `eng-gpu/kernels/weight.cuh`.
- For 8 to 512 tokens, `moe` groups routes by expert if the width is a multiple of 1024,
  there are at most 512 experts and the number of routes reaches the expert count.
  Each tile shares decoded weights across up to eight routes and preserves the fallback sum order.
- `mix_tiled`, `moe_tiled` and `head_tiled` are the earlier forms on the session's own
  projections (5 and 11 launches). They are faster for `mix` at 16 tokens a call.
- Kernels are in `kernels/q4moe.cu`, built for `compute_50`/`sm_50` and embedded as
  `q4moe_ptx.blood`. `make ptx` refreshes it (needs the CUDA toolkit; never at run time).

## Checks

```sh
blood check . && blood lint . && blood test . --show-output          # GPU tests skip
HEMO_GPU_TEST=1 blood test . --show-output                             # needs the card
HEMO_GPU_BENCH=1 blood test . --show-output                            # timing, 1.5 GiB
```

The gated test runs both fabricated models, `tiny.gguf` (all F32) and `quant/tiny.gguf`
(IQ3_S and IQ4_XS expert gate and up, Q4_K down, Q8_0 shared, Q6_K head), block by block in
the plain, loop2 and loop3 runs, the 16-token prefill and all sixteen one-token steps of
each: attention mixer and its injection, feed-forward mixer, experts, injection and head,
each from the tap before it. On an RTX 3090 the largest difference was 3.0e-7 from `q4moe`
and 4.8e-7 from llama.cpp's taps, with the same expert ids in the same order. The process
peaked at 306 MiB. Breaking the mean factor made the earliest prefill-only version fail
(difference 5.2); that control has not been repeated on the fused kernels.

## Timing

`bench_tests.blood` times the calls at the real shapes (4 x 2048 streams, rank 256, 256
experts x 512, top 8, 248320 logits) on noise in the real encodings: Q8_0 mixers and shared
expert, F32 routers, IQ3_S or IQ4_XS expert gate and up, Q4_K expert down, Q6_K output.
Runs on an RTX 3090 shared with other loaded models, host wall clock around repeated calls
and one `sync`, in microseconds a token. "First" is the first run of the tiled forms;
"tiled" and "fused" come from one later run, so compare those two columns with each other.

| call | first, 1 token | tiled, 1 token | fused, 1 token | tiled, 16 tokens | fused, 16 tokens |
| --- | --- | --- | --- | --- | --- |
| `mix` | 314 | 165 | 65 | 21 | 36 |
| `inject` | 15 | 4.0 | 4.0 | 1.2 | 1.2 |
| `moe`, IQ3_S experts | 990 | 602 | 355 | 239 | 271 |
| `moe`, IQ4_XS experts | 726 | 567 | 356 | 234 | 253 |
| `head` | 2449 | 1518 | 1305 to 1515 | 604 | 580 |

The `moe` figures at one token are from the run after the route kernel was made parallel
(412 and 451 before it). One IQ3_S `moe` splits as 20 (router and shared hidden), 20 (route),
211 (chosen experts' hidden layers) and 74 (down and sum).

A block is two `mix`, two `inject` and one `moe`: about 0.49 ms a token one at a time, so
about 20 ms for 41 blocks plus 1.3 to 1.5 ms for the head, before attention. The tiled forms
gave about 0.94 ms a block in the same run. The process peaked at 1458 MiB with 1116 MB
resident. The same call moved by up to 2x between runs, so read these as one sample each.

Not done: `inject` is still its own launch; the head is a plain matrix product over all
248320 rows; the real model's weights have not been through this package.
