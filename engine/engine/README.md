# engine

Loads a GGUF model through `weights` into `forward` and generates tokens with a streaming
callback.

The command line is the `engine-cli` package next door.

```blood
let file = engine.open(path)?                 // needs { std.sys.Fs } fails { std.sys.IoError, engine.Error }
defer { file.close() ?? () }
let m = engine.model(file)?                   // fails { engine.Error }
let cache = forward.Cache.new(m.config.layers)
let out = engine.generate(m, mut cache, prompt_ids, options) { t => send(t) }?
```

- `engine.open(path)` gives the open `weights.Model`; `engine.config(file)` reads
  `forward.Config` from its metadata and `engine.model(file)` decodes every tensor into a
  `forward.Model`, which outlives the file. `file.bytes()` is what a tokenizer reads.
- `engine.mapped(file)` is the model to use: an `engine.Mapped` whose matrices stay as the file
  stores them (F32, F16, Q8_0, Q4_K and the other types `quant` reads) and are multiplied
  straight from the mapping. Only the norm weights are decoded. It borrows `file`. It runs
  through `forward.eval(m, mut cache, ids)` and `engine.generate`, as `forward.Model` does.
- `engine.mapped_at(file, kernel, context)` is `mapped` for the context you actually serve.
  A Phi-3 file carries short and long RoPE factors and uses the long ones past its original
  context length, as llama.cpp does. `mapped` and `mapped_with` take the file's own context
  length (131072 for Phi-3.5), which picks the long factors; llama.cpp at a context of 4096
  picks the short ones. A server should call `mapped_at` with its real context.
- `engine.model` (every tensor decoded) does not read fused tensors: it refuses a Phi-3 file.
- `engine.resume(m, mut cache, prompt, fed, options, emit)` is `generate` for a cache that
  already holds the first `fed` tokens of the prompt (`cache.keep(n)` cuts one back), and
  `engine.drive(prompt, fed, options, feed, emit)` is the same loop over any evaluator given as
  a closure from new tokens to logits.
- `engine.generate(m, mut cache, prompt, Options { sampling, max_tokens, stop, seed }, emit)`
  feeds the prompt in one pass, then calls `emit(token) -> bool` with each token as it is
  chosen; `false` ends the run. A stop token ends it without being emitted. It returns the
  tokens. It `needs { std.tasks.Tasks }` and fails `forward.BadToken`.
- `engine.chat_ids(tokenizer, bytes, text)` is the token ids of one user message in the model's
  chat template.

## What was measured

Reference: llama.cpp commit `050ee92d0`, CPU-only build, SmolLM2-135M-Instruct F32, prompt
"The capital of France is" (5 tokens), written by `testdata/dump.cpp`.

- Through the real `weights` package, with the prompt in one pass on 8 threads: the largest
  logit difference over two full rows (49152 logits each, after the prompt and after 31 more
  tokens) is `1.7e-5`, and 32 greedy tokens match exactly, on 8 threads and on 1.
- That reference run has flash attention off and an F32 KV cache. llama.cpp's defaults (flash
  attention on, F16 KV cache) round keys and values to half precision, which moves llama.cpp's
  own logits by up to `0.0143` on this prompt, measured against a float64 numpy implementation
  that `forward` matches. The 32 greedy tokens are the same either way.
- Q8_0 weights decoded to `f32` do not match llama.cpp token for token: llama.cpp quantises the
  activations too for a Q8_0 matrix product, and its greedy output departs at the fifth token.

### Quantised weights left in the mapping

`engine.mapped` against `engine.model` (every weight decoded to `f32` first) on the same file,
prompt "The capital of France is": the logits are identical, bit for bit, and so are 32 greedy
tokens, for Q8_0 and Q4_K_M. The tests assert a difference under `1e-3` and equal tokens.

Peak resident memory and speed, release build, 40-token prompt then 48 tokens, one run each on a
busy machine (load average 12 to 15), so the speeds are rough:

| File | Weights | Peak RSS | Prompt, 8 threads | Generation, 1 thread | Generation, 8 threads |
| --- | --- | --- | --- | --- | --- |
| F32, 540 MB | mapped | 538 MB | 153 tokens/s | 27 tokens/s | 30 tokens/s |
| F32 | decoded | 1063 MB | 181 tokens/s | | 30 tokens/s |
| Q8_0, 145 MB | mapped | 152 MB | 193 tokens/s | 29 tokens/s | 54 tokens/s |
| Q8_0 | decoded | 677 MB | | | |
| Q4_K_M, 105 MB | mapped | 113 MB | 148 tokens/s | 31 tokens/s | 43 tokens/s |
| Q4_K_M | decoded | 638 MB | | 30 tokens/s | |

Blank cells were not captured. Resident memory for a mapped model is mostly the file's own pages,
which the system can drop and read again. The smaller files generate faster on 8 threads because
less memory moves per token.

### Threads and batching, F32

Speed on an i9-10850K## Tests

`blood check . && blood lint . && blood test . --show-output`, from here or from the workspace
root. The llama.cpp tests need `models/SmolLM2-135M-Instruct-F32.gguf` and print a skip note
when it is missing. Make it from the public f16 file:

```sh
llama-quantize --allow-requantize SmolLM2-135M-Instruct-f16.gguf SmolLM2-135M-Instruct-F32.gguf F32
```

### Column order during prefill

`Rows.rows` receives `batched = true` when its input is one column of a
multi-token product. In `.Ggml` mode, IQ4_NL then accumulates consecutive
blocks in one SIMD sum, following the CPU matrix kernel in
[llamafile sgemm.cpp](https://github.com/ggml-org/llama.cpp/blob/050ee92d04c2e1f639025786dea701c70e7d4204/ggml/src/ggml-cpu/llamafile/sgemm.cpp).
The one-token kernel alternates two sums. For a reference requesting only
the last token's logits, llama.cpp selects that row before the final FFN.
The forward pass therefore uses the one-token order for each row of that
FFN. With fused QKV weights, it scales rotated queries before the dot,
as in the CPU [Phi-3 graph](https://github.com/ggml-org/llama.cpp/blob/050ee92d04c2e1f639025786dea701c70e7d4204/src/models/phi3.cpp).
