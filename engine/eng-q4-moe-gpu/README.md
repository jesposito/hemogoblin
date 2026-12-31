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
- `mix` is five launches: norm, down rows, sigmoid, up rows, gated mean. The norm sums in doubles in exact mode and in floats in fast mode, with the one-token norm's kernel. The fallback `moe` path uses four launches for router logits with the shared expert's hidden layer; softmax and top
  `used` (likeliest first, ties to the lower id), one block a token; the chosen experts' gate
  and up rows with SwiGLU; every down row with the shared expert and the weighted sum. Only
  the chosen experts' rows are read, and nothing crosses to the host. A row is cut over four
  warps when a quarter of it is a whole number of stored blocks, through `dot()` from
  `eng-gpu/kernels/weight.cuh`.
- For 8 to 512 tokens, `moe` groups routes by expert if the width is a multiple of 1024,
  there are at most 512 experts and the number of routes reaches the expert count.
  Each tile shares decoded weights across up to eight routes and preserves the fallback sum order.
- Up to 1,024 tokens go into one `moe` call where `joins` says so: fast mode, with the int8
  product for all three expert matrices.
- `joins_mix` allows a fast Q8_0 block mixer to process 1,024 rows together for four
  streams of width 2,048 and rank 256. The normalized input and gates fit side by side in
  the expert output buffer when the model uses at least eight experts per token. The low
  rank rows reuse expert packing space. Neither buffer is live across a mixer call.
  Smaller allocations can still split the down product. Its partial sums can change the
  last bits. Exact mode keeps the 512-row limit.
- The gate, up and down rows of a grouped call run in `moe_stripes`: a block reads its tile's
  inputs once and keeps them in registers for 32 rows. There is one kernel a format and row
  split, each with the faster width, 8 routes for IQ3_S and IQ4_XS and 4 for Q4_K. Other
  formats and sizes use the session's `batched_rows`. Both give the same bits.
- `moe_tiled` and `head_tiled` are the earlier forms on the session's own projections.
- Kernels are in `kernels/q4moe.cu`, built for `compute_50`/`sm_50` and embedded as
  `q4moe_ptx.blood`. `make ptx` refreshes it (needs the CUDA toolkit; never at run time).
  It was built with the `eng-gpu/kernels/weight.cuh` from before NVFP4 (kind 40) was added, SHA-256
  `b9324b4f4c92...`. With today's header `make ptx` also changes `hc_down`, `hc_up`, `moe_first`,
  `moe_gather`, `moe_hidden` and `moe_out`: test those on the card too, or pass
  `WEIGHT=` a directory with the earlier header and today's `row_tiles.cuh`.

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

### One token in fast mode

Writing takes one token at a time, too few rows for the tiled forms, so fast mode has kernels of
its own (`one.blood`, `kernels/one.cu`). Exact mode never runs them. On real shapes, a call:

| call | exact | fast | apart from exact, relative |
| --- | --- | --- | --- |
| `moe`, IQ3_S experts | 155 us | 48 to 53 us | 0.9 % |
| `moe`, IQ4_XS experts | 117 us | 45 us | 0.9 % |
| `mix` | 27.6 us, five launches | 18.8 us, three launches | 8e-8 |

The experts multiply 8-bit integers; the mixers stay in floats. On the whole model, after reading
512 tokens of text either way, exact and fast writing chose the same 32 tokens. After 512 made-up
tokens read exactly, fast writing agreed at 29 of 32, each miss a choice exact mode made by less
than 0.25 in the logits. After an exact read of 4,096 made-up tokens all 32 agreed, with the largest
logit difference of the three runs, 3.9.

### Why there is no setting between exact and fast

Of all fast mode's pieces the mixers move the state most, so keeping their batch products in
floats was the obvious middle setting. Measured on the whole model against exact mode, reading 512
tokens of public text in one call:

| mixers' products kept exact | tokens/s | largest logit difference | recurrent state, mean | keys and values, mean |
| --- | --- | --- | --- | --- |
| none, fast mode | 1,257 | 2.2 | 8.3 % | 13.3 % |
| `down` | 1,019 | 1.6 | 8.5 % | 14.2 % |
| `up` | 845 | 1.4 | 7.5 % | 11.6 % |
| both | 726 | 1.4 | 7.5 % | 11.5 % |

It costs 19 to 42 % of the speed. The logits come somewhat closer, but the state hardly does,
because the other pieces drift nearly as far by themselves. So there are two settings.

llama.cpp drifts as much between its own batch sizes. The same text, 512 tokens in one call:

| compared | recurrent state, mean / worst | keys and values, mean / worst |
| --- | --- | --- |
| llama.cpp, 512 a call against 1 a call | 7.6 / 17.9 % | 12.8 / 39.7 % |
| this engine, fast against exact | 8.3 / 18.2 % | 13.3 / 43.2 % |

The two rows have different baselines, so they show the same scale and do not rank the engines.
In both, the next 32 greedy tokens after that text stayed the same.

Not done: `inject` is still its own launch; the head is a plain matrix product over all
248320 rows; the real model's weights have not been through this package.
