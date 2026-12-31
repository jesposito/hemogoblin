# q4moe

The parts of a Qwen4Exp block that keep nothing between tokens: the four-stream
hyper-connection mixer with injection, the output head, and the mixture-of-experts
feed-forward (eng-arch/SPEC.md, "Hyper-connections and the output" and "Mixture of experts
and NextN"). One token per call, `f32` slices in and out, no file I/O.

```blood
let s = q4moe.Scratch.new()                      // buffers, sized on first use
let mixed: Vec<f32> = Vec.filled(d, 0.0f32)
let logits: Vec<f32> = Vec.filled(streams, 0.0f32)
q4moe.mix(attn, x, mut s, mut mixed, mut logits, workers)   // x: streams * d, stream after stream
// ... run the attention branch on `mixed`, giving `branch` ...
q4moe.inject(mut x, branch, logits)
q4moe.mix(ffn, x, mut s, mut mixed, mut logits, workers)
q4moe.moe(experts, 8, mixed, mut s, mut branch, workers)    // s.order, s.weights: the route taken
q4moe.inject(mut x, branch, logits)
q4moe.head(top, output, x, mut s, mut vocab_logits, workers)
```

- Every matrix comes in as an `M: forward.Mat` (`inputs()`, `outputs()`,
  `rows(x, first, mut out)`). `forward.Dense { w, inputs }` is the row-major `f32` one;
  eng-quant supplies the mapped, possibly quantised one.
- `Mixer<M> { norm, down, up }`: `hc_attn_*`, `hc_ffn_*` or `output_hc_*`. `down` is
  `*_down_inject` (rank rows, then one injection row a stream); for the head it is `*_down`
  and `mix` takes an empty `logits`.
- `Moe<M> { router, gate, up, down, shared_router, shared_gate, shared_up, shared_down }`.
  The `*_exps` tensors come in as one matrix each with the expert dimension folded into the
  rows, which is GGUF's byte order: expert `e` is rows `[e * ff, (e + 1) * ff)` of `gate` and
  `up`, rows `[e * d, (e + 1) * d)` of `down`. Every `rows` call stays inside one expert.
  From a file that is `quant.experts(model, name)?.folded()`.
- `mix_all`, `inject_all`, `moe_all`, `head_all` take several tokens, one after another in
  each slice, and split the tokens over the threads. They return the one-token floats.
- `route(mut probs, mut order, mut weights)` is the router on its own: softmax in place, the
  `order.len()` likeliest experts, likeliest first, and their shares.
- `workers` splits a product by row over at most `MAX_WORKERS` (4) threads once it is big
  enough; results are the same floats on any count.

## Checks

```sh
export BLOOD_JOBS=4 BLOOD_THREADS=4 BLOOD_NO_VERDICT_CACHE=1
blood check . && blood lint . && blood test . --show-output
```

- `q4moe_tests.blood`: a hand-worked case for each equation, with the arithmetic in comments.
- `numpy_tests.blood`: three tokens through attention mixer, injection, FFN mixer, experts,
  injection and head against `ref/numpy_ref.py`, a float64 implementation written from the SPEC
  alone. Tolerance 1e-5.
- `topk_tests.blood`: tie-heavy router rows against real `std::sort` (`ref/topk.cpp`).
- `parity_tests.blood`: llama.cpp 4066b9d plus the loop patch on the fabricated `tiny.gguf`,
  from the taps in `models/ref-qwen4` (plain, loop2 and loop3 prefill, 16 tokens). Each piece
  starts from the tap before it and is compared with the tap after it, including the expert
  ids in order, for the 16-token prefill and the sixteen one-token steps. Skips when the
  folder is absent unless `Q4MOE_REF` is set.
- `mapped_tests.blood`: the same weights as mapped `quant.Matrix` views (expert banks as
  `quant.experts(..)?.folded()`), batched on 4 threads, must give the floats of the decoded
  rows.

Not covered: matrices in a quantised type (the tiny model is all F32; eng-quant tests the
decoders), the real 256-expert model, and llama.cpp's order among exactly tied probabilities past 16 experts (see `route`).
