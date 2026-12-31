# forward

The transformer forward pass on CPU for decoder-only LLaMA-family models: RMSNorm, grouped-query
attention with RoPE, SwiGLU, a tied or untied output head, a KV cache, and token samplers.
Pure Blood, `caps: []`, no dependencies outside `std`.

```blood
let m = forward.load(weights_source, config)?      // fails { forward.LoadError }
let cache = forward.Cache.new(config.layers)
let logits = m.eval(mut cache, prompt_ids)?        // needs { std.tasks.Tasks } fails { forward.BadToken }
loop {
    let t = forward.greedy(logits)                 // or forward.sample(logits, history, s, mut rng)
    logits = m.eval(mut cache, [t])?
}
```

- `forward.Config { layers, heads, kv_heads, embed, ff, vocab, rope_base, norm_eps }`.
- `forward.Weights` is the one thing a loader implements:
  `fn tensor(w: Self, name: str) -> Option<forward.Tensor>`, where `Tensor { shape, data }` has
  `shape` in GGUF order (a matrix is `[inputs, outputs]`) and `data` as `Vec<f32>`. Names are the
  GGUF ones (`token_embd.weight`, `blk.N.attn_q.weight`, `output_norm.weight`, ...). A model
  without `output.weight` gets a head tied to `token_embd.weight`.
- `m.eval(mut cache, tokens)` feeds all the tokens in one pass and returns the logits after the
  last one. It is `m.advance(mut cache, tokens)` then `m.logits(hidden)`. `cache.len` is the
  number of tokens fed.
- Threads: every pass `needs { std.tasks.Tasks }` (`provide { std.tasks.PoolTasks }` at the
  root). `m.workers` is how many threads a matrix product or attention pass may be split across;
  `load` sets it to `forward.MAX_WORKERS` (8) and a larger value is capped there. Results are
  the same floats for any worker count and for one pass or several.
- Samplers: `greedy(logits)`, and `sample(logits, history, Sampling, mut rng)` which applies
  repetition penalty, top-k, top-p, min-p and temperature in llama.cpp's order, then draws with
  `std.rand.seeded(seed)`. `Sampling.plain()` has every filter off. The steps (`penalize`,
  `candidates`, `top_k`, `top_p`, `min_p`, `probabilities`, `pick`) are public.

The `engine` package next door loads a GGUF file into this through `weights`, and holds the
llama.cpp comparison tests and their measurements.

- Other weight storage: `advance`, `logits` and `eval` are also free functions over any model
  that implements `forward.Rows` (one matrix product, by block and `forward.Part`) and
  `forward.Weighted` (config, workers, an embedding row, a norm). `forward.Model` implements
  both; `engine.Mapped` does for weights left quantised in a mapped file.
  `forward.product(m, layer, part, x, n, mut out, workers)` is the threaded product over such a
  model, and `forward.matmul(w, x, n, mut out, workers)` the same over a bare `f32` matrix.

Not done: bias tensors, RoPE scaling, any architecture other than the plain LLaMA block.

## Tests

`blood check . && blood lint . && blood test .` from this directory. They are hand-worked cases
for each layer type, a random 2-layer grouped-query model checked against a separate float64
numpy implementation, thread and batch equivalence, and each sampler step.

`forward.Mat` is the matrix trait the Qwen4 pieces share: `inputs()`, `outputs()` and
`rows(x, first, mut out)`, one dot product a row, for weights in any stored form. `forward.Dense
{ w, inputs }` is the plain `f32` one, and `forward.apply(m, x, first, mut out, workers)` runs a
`Mat` over threads. `Cache.keep(n)` forgets every token after the first `n`.

## Matching llama.cpp's bits

`Config.attn_ggml` (default false) makes attention add its sums in the order llama.cpp's
CPU build does: `dot_ggml`, `exp_ggml`, `softmax_ggml` and `attend_ggml` in `ggml.blood`.
The attention is the same; only the rounding of the last bit moves. It exists so a
quantised file can be compared with llama.cpp bit for bit, where a last-bit difference
would otherwise flip an 8-bit rounding in the next product. `engine.mapped_with(file,
.Ggml)` turns it on together with the matching matrix kernel.

The order was read from ggml at 4066b9d on AVX2 with FMA, no flash attention, F32 cache,
and is tested against that build's own layer-0 values (`testdata/ggml_attn_*.f32`, from
SmolLM2-135M F32). In llama.cpp the order depends on the call: one new token sums its
values four lanes of eight at a time, several new tokens use one lane of eight. Another
llama.cpp build, a GPU, flash attention or an F16 cache each add in their own order.

The same switch covers the two other places where that build rounds differently from the
plain path. `rope_ggml` uses the C library's sine and cosine (`sincos_arm`, a port of Arm
Optimized Routines' `sinf` and `cosf`, which glibc's are; Blood's own differ in the last
bit on about one angle in sixty) and fuses each rotation the way the compiler did there,
`fma(a, c, -(b * s))` and `fma(a, s, b * c)`. `silu_ggml` uses ggml's vector `exp`. Both are
tested on llama.cpp's own before and after values (`testdata/ggml_rope.f32`,
`testdata/ggml_silu.f32`), and `sincos_arm` against glibc 2.39 on 13 million angles.

What was run: SmolLM2-135M-Instruct in Q8_0, opened with `engine.mapped_with(file, .Ggml)`
on the CPU, against one llama.cpp build (commit 050ee92d0, CPU only, 2 threads, F32 cache,
no flash attention, context 256, and with llama.cpp's CPU repacking of weights turned off:
`use_extra_bufts = false`. Stock llama.cpp repacks some formats, Q4_K and IQ4_NL among them,
and then multiplies them in another order). Whole logit rows were compared by their largest absolute
difference. With every token fed as a single step: 36 rows, all 0.0. With a batch of 5 and
then single steps: 32 rows, all 0.0, with one worker and with two on our side. Before RoPE
and SiLU were covered the first gap (0.48) came at the seventh position. Separately, every
stage of block 0 has the bits of a second llama.cpp build (4066b9d) for nine single steps.

A wider run on the same reference build, following its tokens for 2 prompts of 32 steps,
is recorded in `ZOO.md`: the files that came out bit-equal include Llama 3.2 1B, which
uses RoPE frequency factors, and Qwen3 0.6B, which uses the per-head norms. All nine
quantised files in that run are now bit-equal; F16 files differ by a few hundredths.

`exp_arm` is the C library's scalar `exp`, ported from Arm Optimized Routines' `expf` and
equal to glibc 2.39 on 23 million values. `sigmoid_ggml` and the tail of `silu_row_ggml`
(widths that are not a multiple of 8) use it.

Not run: other llama.cpp builds or thread counts, batches other than 5. This is equality with llama.cpp as built on one machine:
its compiler chose those fused multiplies and its C library those sines. Another build
can differ from it in the same small ways.

`log1p_c` is the C library's `log1pf` for inputs of 0 and up, and `tanh_c` its `tanhf`, both ported from FreeBSD (Sun's notice is in the files).
`log_arm` is the C library's `logf` for inputs of 1 and up, ported from Arm Optimized Routines.
`sincosf.blood`, `expf.blood` and `logf.blood` are under Arm's MIT licence: `LICENSE.arm-optimized-routines`.

## Wider attention heads and Gemma 3

A nonzero `Config.head_size` gives the channel count of each head. Zero derives
it from `embed / heads`. A query then has `heads * head_size` channels, and
the attention output matrix projects those channels back to `embed`. With
`Config.qk_norm`, each head has its own RMS reduction before RoPE. All query
heads use the same query gain vector, and all key heads share the key gain.

`engine.settings(file)?` returns both `Config` and `Variant`. The generic
loaders apply them together. `forward.load_variant` also accepts them directly.
GGUF has no dedicated switches for GELU, input scaling or query scaling in
these files. The loader infers them from the pair of post norms plus Q/K gains.
It multiplies token embeddings by `sqrt(embed)` and scales queries before the
dot by `1 / sqrt(head_size)`. The 62-block layout uses `embed / heads` in
place of `head_size` for that scale. With a window, every sixth layer defaults
to full attention and local RoPE defaults to base 10000. These rules follow
[llama.cpp gemma3.cpp at 050ee92d0](https://github.com/ggml-org/llama.cpp/blob/050ee92d04c2e1f639025786dea701c70e7d4204/src/models/gemma3.cpp).
The cache retains all keys so that truncating a long prefill preserves the
history visible from the new position.

With `attn_ggml`, a windowed layer sums the visible slice. llama.cpp sums
a padded cache with masked positions. This changes SIMD lane assignments,
so Gemma 3 has no bitwise parity guarantee. On Gemma-3-270M-it converted
from Q4_K_M to F16, the CPU matched all 32 greedy tokens on each of two
prompts. Maximum absolute error across each prompt's 32 logit rows was
0.04068 and 0.08158 respectively. The synthetic F32 tests run by default.
Set `ZOO_F16=1` to exercise the public F16 conversions in `models/zoo/f16`
against the first and last reference rows of the first prompt.
