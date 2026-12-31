# Model zoo gate

Goal: any standard decoder model runs in this one engine, so nobody picks an engine per model.
This file is the scoreboard: what each public model does today against llama.cpp, how that was
measured, and what is still missing.

## Where it stands (31 Dec 2026)

Five families run on the one generic CPU path, each switched on by what the file's metadata and
tensor names say: LLaMA, Qwen2.5, Qwen3, Gemma 3 and Phi-3, plus Llama 3.2's frequency
factors. A file with a feature the engine does not know is refused with the name of that
feature.

With ggml's order of operations in the quantised products, attention, RoPE and SiLU
(`engine.mapped_with(file, .Ggml)`, code in `eng-forward/ggml.blood`), all nine quantised
files give the same logits as llama.cpp (CPU, weight repacking off, see below) to the last
bit, on both prompts and all 64 rows: SmolLM2 Q8_0 and Q4_K_M, TinyLlama, TinyMistral,
Llama 3.2 IQ3_M, Qwen2.5 Q2_K, Qwen3 Q4_K_M, Gemma 3 Q4_K_M and Phi-3.5 Q2_K. Dense F16 files
differ by 0.01 to 0.08 and the F32 file by 2e-5; llama.cpp's F16 sum order is not ported.

The last two to fall were the 2-bit files, found by the `eng-quant` owner: ggml sums IQ4_NL
with one accumulator in a multi-column product and two in a single-row one, and llama.cpp's
Phi-3 graph scales the rotated query before the dot instead of scaling the score.

Not done: `arch.describe` still answers `Unsupported` for all of these (the generic path does
not use it); TinyMistral has no template in the file
and llama.cpp's default is not implemented; the GPU path runs the LLaMA family only (see GPU).

## How each model was checked

- Reference: llama.cpp commit `050ee92d0`, the CPU-only build under `models/ref-qwen35`, driven
  by `models/zoo/ref/ref.cpp`: F32 KV cache, flash attention off, 2 threads, context 256, and `use_extra_bufts = false`,
  which turns off llama.cpp's CPU repacking of weights. A stock llama.cpp run repacks some
  types (Q4_K, Q4_0, IQ4_NL) on this kind of CPU and multiplies them in another order, so
  "bit-equal" below means equal to llama.cpp with repacking off. Stock settings were not
  compared.
- Tokens: 6 texts, each encoded two ways (with the model's BOS rule, and with special tokens
  parsed), compared id for id. Case 10 is the text `<s>[INST] <|im_start|>user <|endoftext|></s>`
  with special tokens NOT parsed; case 11 is the same text with them parsed.
- Chat: the file's own template rendered for one user message, and for a system plus a user
  message, compared byte for byte with llama.cpp's Jinja rendering, then as ids.
- Forward: two prompts ("The capital of France is", and the one-message chat prompt), 32 greedy
  tokens each. The engine is fed llama.cpp's tokens, so every one of the 32 rows of logits is
  comparable even after a different choice. `engine.mapped_with` with the `quant` `.Ggml` kernel.
- The gate is a test file kept outside the packages (one test a model), not in the repo.
  One run, on a busy machine. Nothing ran on a GPU.

## The table

One gate run on the tree of 31 Dec 2026, with the Qwen2.5 and Phi-3.5 rows rerun later that
day after their fixes. Forward cells give greedy agreement on the two prompts
and the largest logit difference for each prompt over its 32 rows. "llama.cpp vs itself" is
the same reference model fed the prompt one token at a time instead of in one batch: the
spread llama.cpp has with itself on that file (greedy agreement and largest difference, per
prompt for the newer rows, the larger of the two for the first seven). The engine follows
whichever way it is fed, so it matches the batch reference when given the batch.

| Model, file | `general.architecture` | `arch.describe` | Tokens | Chat template | Forward, engine vs llama.cpp | llama.cpp vs itself |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-135M F32 | llama | Unsupported | 12/12 | same bytes and ids | 32/32, 32/32; 2.1e-5, 2.4e-5 | 32/32, 32/32; 3.1e-5 |
| SmolLM2-135M F16 | llama | Unsupported | 12/12 | same | 32/32, 32/32; 0.038, 0.025 | 32/32, 32/32; 0.029 |
| SmolLM2-135M Q8_0 | llama | Unsupported | 12/12 | same | 32/32, 32/32; **0.0** (bit-equal) | 32/32, 31/32; 1.03 |
| SmolLM2-135M Q4_K_M | llama | Unsupported | 12/12 | same | 32/32, 32/32; **0.0** (bit-equal) | 32/32, 31/32; 0.86 |
| TinyLlama-1.1B-Chat Q4_K_M | llama | Unsupported | 12/12 | same | 32/32, 32/32; **0.0** (bit-equal) | 32/32, 32/32; 0.88 |
| TinyMistral-248M q4_k_m | llama | Unsupported | 12/12 | refused: file has no template; llama.cpp falls back to a default | 32/32, 32/32; **0.0** (bit-equal) | 31/32, 32/32; 0.24 |
| Llama-3.2-1B IQ3_M | llama | Unsupported | 12/12 | same; `engine.chat_ids` now keeps one BOS as llama.cpp does | 32/32, 32/32; **0.0** (bit-equal) | 31/32, 32/32; 0.89 |
| Qwen2.5-0.5B Q2_K | qwen2 | Unsupported | 12/12 | same | 32/32, 32/32; **0.0** (bit-equal) | 32/32, 30/32; 1.76, 0.86 |
| Qwen2.5-0.5B F16 (made from the Q2_K file with `engine/testdata/to_f16.py`) | qwen2 | Unsupported | 12/12 | same | 32/32, 32/32; 0.030, 0.014 | 32/32, 32/32; 0.036, 0.015 |
| Qwen3-0.6B Q4_K_M | qwen3 | Unsupported | 12/12 | same | 32/32, 32/32; **0.0** (bit-equal) | 32/32, 28/32; 1.32, 1.72 |
| Qwen3-0.6B F16 (made from the Q4_K_M file) | qwen3 | Unsupported | 12/12 | same | 32/32, 32/32; 0.013, 0.019 | 32/32, 32/32; 0.021, 0.021 |
| Gemma-3-270M-it Q4_K_M | gemma3 | Unsupported | 12/12 | same (the `%` operator was missing; added) | 32/32, 32/32; **0.0** (bit-equal) | 31/32, 31/32; 2.23, 3.59 |
| Gemma-3-270M-it F16 (made from the Q4_K_M file) | gemma3 | Unsupported | 12/12 | same | 32/32, 32/32; 0.041, 0.082 | 32/32, 32/32; 0.059, 0.077 |
| Phi-3.5-mini Q2_K | phi3 | Unsupported | 12/12 | same | 32/32, 32/32; **0.0** (bit-equal; at context 256, as the reference) | 32/32, 30/32; 2.08, 3.41 |

## Earlier notes from the same day

Kept as a record of how the path got here. Where a note disagrees with the table above, the
table is right.


- Qwen2.5 is in the repo: attention biases and split-pair RoPE as config data, refusal by
  feature name. Repo counts after landing: eng-forward 29/29, engine 14/14, eng-model 3/3,
  server 9/9, eng-q4 15/15.
- The forward cells above are from the first run. A rerun on the current tree (new stored
  types, attention summed in ggml's order with the `.Ggml` kernel) gave the same size of
  difference on quantised files: 0.2 to 1.4 logits, 0 to 3 of 32 ids.
- Why it is still not exact: on SmolLM2 Q8_0 the engine is now bit-equal to llama.cpp, difference
  0.0, for the first 6 attended positions, fed as single steps or as a batch of 5 plus one step.
  The first difference (0.48) comes when one new token attends over 7 positions. Open, in
  `eng-forward`.

- Phi-3 support is in the repo, proven on small random F32 files against llama.cpp at 1e-4
  (`engine/rope_tests.blood`, files made by `engine/testdata/rope_fixture.py`): query, key and
  value in one tensor and gate and up in one tensor, read as row ranges of the stored tensor;
  short or long RoPE frequency factors chosen by context, and the attention factor. The real
  Phi-3.5 Q2_K file then ran on the CPU: greedy 32 of 32 and 31 of 32 against llama.cpp (first
  miss at token 25 of the second prompt), largest logit difference 1.98 and 2.54. That size of
  difference is in the range the other 2-bit file shows (Qwen2.5 Q2_K: 2.42), but llama.cpp
  against itself was not measured on this file, so it is not yet shown to be noise.
  `engine.model` (the decoded path) refuses Phi; `engine.mapped` is the path.
- Llama 3.2 was wrong before, not just noisy: its `rope_freqs.weight` (factors from 1 to 32)
  was ignored. With the factors applied the largest logit difference goes from 1.09 and 1.24 to
  0.81 and 0.88 (llama.cpp against itself on that file: 0.78 and 0.89); greedy ids 30 and 31 of
  32 before, 29 and 31 after. The card driver applies the factors too now (not yet rerun on the card).
- Qwen3 and Gemma 3 are in the repo (per-head norms and key length; Gemma's extra norms,
  embedding scale and sliding window), and run in the gate above.

## GPU

From one run on an RTX 3090 with nothing else on the card, 31 Dec 2026, exact path. The log is
not in the repository and the numbers were not rerun for this page. Prefill is the median over a 512-token prompt. Ids and logits are teacher-forced
against the CPU llama.cpp reference for the first prompt only (`run-0`). Switch time is the
repeat load, direct then buffered. The card refuses Qwen2.5 and every later family for now.

| Model, file | Prefill tok/s | Decode tok/s | Greedy ids vs llama.cpp | Max logit diff | Switch ms (direct / buffered) |
| --- | --- | --- | --- | --- | --- |
| SmolLM2-135M F32 | 8315 | 319 | 32/32 | 2.3e-5 | 153.72 / 71.48 |
| SmolLM2-135M F16 | 5035 | 278 | 32/32 | 0.038 | 80.09 / 36.61 |
| SmolLM2-135M Q8_0 | 8523 | 316 | 31/32 | 0.97 | 43.03 / 23.04 |
| SmolLM2-135M Q4_K_M | 6632 | 331 | 31/32 | 1.42 | 33.77 / 13.54 |
| TinyLlama-1.1B Q4_K_M | 2362 | 245 | 32/32 | 1.01 | 190.11 / 81.92 |
| TinyMistral-248M q4_k_m | 8271 | 688 | 32/32 | 0.33 | 46.16 / 24.56 |
| Llama-3.2-1B IQ3_M, first run (wrong maths on our side: the file's `rope_freqs.weight` was ignored) | 1528 | 98 | 30/32 | 0.92 | 186.38 / 88.30 |
| Llama-3.2-1B IQ3_M, later run with the factors applied, exact path | 1947 | 217 | 30/32 | 0.85 | not reported |
| Llama-3.2-1B IQ3_M, same run, fast path | 16043 | 378 | 30/32 | 0.93 | not reported |

In that later run llama.cpp on the same card gave 26105 prefill and 483 decode on this file.
These are the driver owner's reported medians; not rerun for this page. No switch times were
taken in that run. The card's exact path keeps activations in F32, while ggml quantises them
to 8 bits before a product with quantised weights, so on quantised files it differs from
llama.cpp by precision as well as by order of sums; the CPU path with the ggml kernel does
the same as ggml and is the one that is bit-equal.

### Dense Qwen on the GPU

Medians of three trials in the same session, with a 512-token prompt.
Agreement and maximum absolute logit differences use the 32 teacher-forced
choices from the first CPU llama.cpp prompt for each file.

| File | Mode | Prefill tok/s | Decode tok/s | Agreed | Peak difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B Q2_K | Exact | 3442 | 229 | 32/32 | 1.763 |
| Qwen2.5 0.5B Q2_K | Fast | 6880 | 367 | 32/32 | 1.821 |
| Qwen2.5 0.5B F16 | Exact | 3721 | 199 | 32/32 | 0.030 |
| Qwen2.5 0.5B F16 | Fast | 23279 | 315 | 32/32 | 0.063 |
| Qwen3 0.6B Q4_K_M | Exact | 9240 | 595 | 32/32 | 1.393 |
| Qwen3 0.6B Q4_K_M | Fast | 28486 | 662 | 31/32 | 1.437 |
| Qwen3 0.6B F16 | Exact | 3432 | 154 | 32/32 | 0.013 |
| Qwen3 0.6B F16 | Fast | 18388 | 243 | 32/32 | 0.026 |

Across the same 32 prefixes, the exact GPU run on each F16 expansion differed
from llama.cpp on that expansion by at most 0.030 and 0.013, while llama.cpp
on the original quantized files differed from its own F16 runs by 1.78 and
1.40 respectively, so this comparison cannot isolate activation rounding.

### Gemma 3 and Phi-3 on the GPU

The 512-token prefill and decode rates are medians of three trials on the
same card. The agreement and peak absolute logit difference use 32 choices
on llama.cpp CPU’s saved prefixes for prompt zero. The last column gives
the sampled peak device memory in MiB.

| File | Mode | Prefill tok/s | Decode tok/s | Agreed | Peak difference | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 270M Q4_K_M | Exact | 14095 | 417 | 32/32 | 2.737 | 540 |
| Gemma 3 270M Q4_K_M | Fast | 45385 | 648 | 32/32 | 3.348 | 536 |
| Gemma 3 270M F16 | Exact | 9021 | 662 | 32/32 | 0.054 | 816 |
| Gemma 3 270M F16 | Fast | 38477 | 571 | 32/32 | 0.038 | 812 |
| Phi-3.5 Mini Q2_K | Exact | 715 | 45 | 32/32 | 7.511 | 2090 |
| Phi-3.5 Mini Q2_K | Fast | 288 | 40 | 32/32 | 7.531 | 2088 |

In free generation against llama.cpp CUDA, both modes matched all 32 tokens
on Gemma 3 F16 and Phi-3.5 Q2_K. Gemma 3 Q4_K_M split at token three
after IDs 9079 and 236761. Both modes chose 108 and llama.cpp CUDA chose
107. The CPU reference itself switched winners. Reading the prompt in one
batch gave 108 a lead of 0.282341 over 107. Reading one token at a time
gave 107 a lead of 0.034172 over 108. Both margins fall within the
[comparison rule](eng-model/rows_tests.blood) for a near tie. The RMS
difference between those CPU rows was 0.382742 across all 262,144 logits.
The common prefix ends there, so later free-running logits cannot establish
agreement on the same input.

### What the card needs for each family

The CPU path does all of these; `eng-forward/forward.blood` (`advance`) and
`engine/engine.blood` (`mapped_at`) are the reference. Until each is done the card must keep
refusing the file (`eng-gpu/driver/packed.blood:95-109`, `device.blood:59`).

| Family | What to add on the card | Where the CPU does it | Reference to test against |
| --- | --- | --- | --- |
| Llama 3.2 | Divide the angle of RoPE pair `i` by `rope_freqs.weight[i]` (`head/2` values, F32) before cos and sin, for queries and keys. Pairs are neighbours. | `rope_scaled`, called from `rope_rows` | `engine/testdata/llama_freqs.gguf` and `.f32` (F32, 12 steps); `models/zoo/ref/out/llama32` |
| Qwen2.5 | Add `blk.N.attn_q.bias`, `attn_k.bias`, `attn_v.bias` (F32) to the three projections before RoPE (`Config.attn_bias`). RoPE pairs element `i` with `i + head/2` (`Config.rope_split`). | `add_bias` in `Rows` for `.Q/.K/.V`; `rope_split` | `engine/testdata/qwen25_*`, file `models/zoo/f16/qwen25-f16.gguf` |
| Qwen3 | Head width is `Config.head_size` when not 0, so the query projection is `embed -> heads * head_size` and the output projection takes that width back to `embed`. With `Config.qk_norm`, RMS-normalise each head of the query and of the key with `blk.N.attn_q_norm.weight` and `attn_k_norm.weight` (`head_size` values) after the projection and before RoPE. Split RoPE. | `norm_heads` in `advance` | `engine/testdata/qwen3.gguf` and `.f32` (F32); `models/zoo/f16/qwen3-f16.gguf` |
| Phi-3 | Query, key and value are rows `0..q`, `q..q+kv`, `q+kv..q+2kv` of `blk.N.attn_qkv.weight`; gate is rows `0..ff` and up is rows `ff..2ff` of `blk.N.ffn_up.weight` (gate is the SiLU side). Rows are whole quantisation blocks, so each range is an ordinary matrix at a byte offset. RoPE: split pairs, angle of pair `i` divided by `rope_factors_short.weight[i]`, or `rope_factors_long` when the context is over `rope.scaling.original_context_length`; then cos and sin both multiplied by `rope.scaling.attn_factor`. | `rows_of` and `mapped_at` in the engine; `rope_scaled` | `engine/testdata/phi3_short.gguf`, `phi3_long.gguf` and `.f32` (F32) |

## What each family needed

Written before the work; all of the forward items below are now done on the CPU path. Kept
for the description of each family's differences.

### Per family

Read from each file's header (settings and tensor names of block 0). Where a line depends on
how llama.cpp builds the graph, it says "llama.cpp graph" and was read, not run.

**Quantised files, all families.** Traced on SmolLM2 Q8_0, and it is not a wrong product.

- One product at a time (`models/zoo/ref/mat.cpp`, native ggml): `quant`'s `.Ggml` kernel gives
  the same floats as ggml, difference 0.0, on `attn_q`, `ffn_up` and the embedding table used as
  the head, for one input and for a batch of five, in the Q8_0 and the Q4_K_M file. The default
  kernel is 0.2 to 0.7 off on the same products, because ggml rounds the inputs to 8 bits first.
- Whole model, fed the same way as llama.cpp (`probe.cpp`): with `.Ggml` the logits are
  identical, difference 0.0, after one token and after two. From the third token they are about
  0.5 apart. That is the first point where attention adds up three or more positions, and the
  engine adds them in another order than ggml. The last-bit difference then flips 8-bit
  roundings in the following products and grows to quantisation-noise size.
- llama.cpp does the same to itself: one batch against single steps differs by 0.2 to 1.0 on
  every quantised file, 0.03 on F16, 3e-5 on F32 (last column).

So the engine sits inside llama.cpp's own spread on four of the five quantised rows and above
it on SmolLM2 Q4_K_M (1.68 against 0.86) and Llama 3.2 (1.28 against 0.89). Greedy ids are not
all the same, for the engine or for llama.cpp against itself: 0 to 2 of 32 change. Exact
quantised parity would need the attention sums in ggml's order; that is a change to
`eng-forward`'s attention, not to `quant`. A new family's graph is best proven on an F32 or
F16 file, where the difference is 3e-5 or 0.04 and any graph mistake shows.

**Qwen2.5, done and in the repo.** Two features, both config
data: query, key and value biases, found by the tensors being there; and RoPE that pairs
element `i` with `i + head/2`. The file does not record the pairing (llama.cpp hardcodes it per
architecture), so that one comes from a two-row name table and an unlisted name is refused.
The Q2_K file loads too, now that `quant` decodes Q3_K.

**Qwen2.5 (`qwen2`).** Missing: attention biases. Block 0 has `attn_q.bias`, `attn_k.bias`,
`attn_v.bias`. Otherwise the LLaMA block (RMS pre-norm, SwiGLU, RoPE base 1e6, tied head).

**Qwen3 (`qwen3`).** Missing: per-head RMS norm on queries and keys (`attn_q_norm.weight`,
`attn_k_norm.weight`, 128 wide), and a head size that is not `embed / heads`
(`attention.key_length` 128 with 16 heads on a 1024-wide model, so `attn_q` is 1024 by 2048).

**Gemma 3 (`gemma3`).** Missing: the same query/key norm and `key_length` (256); a norm after
attention and after the feed-forward (`post_attention_norm`, `post_ffw_norm`); and from the
llama.cpp graph: embeddings scaled by sqrt(embed), GELU in place of SiLU, a sliding window
(`attention.sliding_window` 512) on most layers with a second RoPE base for them. Tokenizer:
one case differed, fixed since (cases 10 and 11 below). Template: one Jinja construct `eng_tokens` does not parse.

**Phi-3.5 (`phi3`).** Missing: fused weights (`attn_qkv.weight` 3072 by 9216 holds Q, K and V;
`ffn_up.weight` 3072 by 16384 holds gate and up), and RoPE scaling
(`rope.scaling.attn_factor`, `rope_factors_long`, `rope_factors_short`). Tokenizer: one
case differed, fixed since (cases 10 and 11 below).

**Llama 3.2 and other `llama` files.** They run. Two things to fix: `rope_freqs.weight` is in
the file and ignored (`engine.config` says RoPE scaling keys are not read); and
`engine.chat_ids` encodes the rendered template with BOS added, so a template that writes its
own BOS gets two (read from the code; llama.cpp drops the template's).

**TinyMistral.** No `tokenizer.chat_template` in the file: llama.cpp uses a built-in default,
`eng_tokens` refuses. One tokenizer case differed, fixed since (below).

**Tokenizer cases 10 and 11.** Five files missed one of these, the text made of other models'
control tokens. They mark tokens such as `</s>` as ordinary text and llama.cpp corrects them by
name; `eng_tokens` now does too, and all 12 match on every model (the F16 files share the
vocabulary of the file they were made from). Two differences from llama.cpp are on purpose. In a
chat, control tokens typed by a user, returned by a tool or quoted by the
assistant stay text. And an ordinary `</s>`, which
is also HTML's closing tag, does not end a reply.

## Models and licences

Public downloads under `models/zoo/` (git-ignored, 3.0 GB in all):

| File | From | Licence |
| --- | --- | --- |
| gemma-3-270m-it-Q4_K_M.gguf, 253 MB | unsloth/gemma-3-270m-it-GGUF | Gemma terms of use |
| Qwen3-0.6B-Q4_K_M.gguf, 397 MB | unsloth/Qwen3-0.6B-GGUF | Apache-2.0 |
| tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf, 669 MB | TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF | Apache-2.0 |
| tinymistral-248m.q4_k_m.gguf, 157 MB | afrideva/TinyMistral-248M-GGUF | Apache-2.0 |
| Phi-3.5-mini-instruct-Q2_K.gguf, 1.42 GB | bartowski/Phi-3.5-mini-instruct-GGUF | MIT |

Already under `models/`: SmolLM2-135M-Instruct (Apache-2.0), Qwen2.5-0.5B-Instruct Q2_K
(Apache-2.0, from its header), Llama-3.2-1B-Instruct IQ3_M (Llama 3.2 community licence, from
its header).

## Next (as written at the start; see the top for what is left)

1. Decide whether attention should sum in ggml's order (exact quantised parity).
2. The generic path keyed on features read from the file, not on the architecture name, added
   to `forward.Config` as data with defaults that leave today's LLaMA results unchanged. One
   family per change, each with its llama.cpp dump: Qwen2.5 biases, then Qwen3 query/key norm
   and head size, then Gemma 3, then Phi-3 fused weights and RoPE scaling.
3. A file with a feature the path does not know is refused by name of the feature.

## Stored weight types (ggml matrix coverage)

From the `eng-quant` checks, not rerun for this page.

The CPU path accepts 25 stored weight types through `quant.Matrix`, including folded expert banks. All 25 have native CPU dot tests. The GPU column counts 20 implementations in `eng-gpu/kernels/weight.cuh` and its driver. It describes storage support, with hardware checks for the two newest kernels still pending. The GPU uses its own arithmetic. The CPU `.Ggml` column refers to `w.with_kernel(.Ggml)` through `forward.Mat`. A type that ggml uses for activations or scalar data need not provide a weight dot.

| ID | GGML type | CPU row | CPU .Ggml | GPU | Example zoo file | CPU evidence |
|---:|---|---|---|---|---|---|
| 0 | F32 | yes | yes | yes | SmolLM2 F32, all norms | S |
| 1 | F16 | yes | yes | yes | SmolLM2 f16, zoo F16 conversions | S |
| 2 | Q4_0 | yes | yes | yes | SmolLM2 Q4_0 | S |
| 3 | Q4_1 | yes | yes | yes | SmolLM2 Q4_0 | P |
| 6 | Q5_0 | yes | yes | yes | Qwen2.5 Q2_K, Gemma 3 Q4_K_M | P |
| 7 | Q5_1 | yes | yes | yes | SmolLM2 Q5_K_M | P |
| 8 | Q8_0 | yes | yes | yes | SmolLM2 Q8_0, Qwen2.5 Q2_K | S |
| 9 | Q8_1 | no | no | no | - | activation |
| 10 | Q2_K | yes | yes | pending¹ | Phi-3.5 Q2_K | P |
| 11 | Q3_K | yes | yes | pending¹ | Phi-3.5 Q2_K, Qwen2.5 Q2_K | P + real |
| 12 | Q4_K | yes | yes | yes | Qwen3, Gemma 3, TinyLlama and TinyMistral Q4_K_M | S |
| 13 | Q5_K | yes | yes | yes | SmolLM2 Q5_K_M | S |
| 14 | Q6_K | yes | yes | yes | Qwen3 Q4_K_M, Phi-3.5 Q2_K | S |
| 15 | Q8_K | no | no | no | - | activation |
| 16 | IQ2_XXS | yes | yes | yes | - | I |
| 17 | IQ2_XS | yes | yes | yes | - | I |
| 18 | IQ3_XXS | yes | yes | yes | - | I |
| 19 | IQ1_S | no | no | no | - | - |
| 20 | IQ4_NL | yes | yes | yes | Qwen2.5 Q2_K | I |
| 21 | IQ3_S | yes | yes | yes | Llama 3.2 IQ3_M | I |
| 22 | IQ2_S | yes | yes | yes | - | I |
| 23 | IQ4_XS | yes | yes | yes | - | I |
| 24 | I8 | no | no | no | - | scalar |
| 25 | I16 | no | no | no | - | scalar |
| 26 | I32 | no | no | no | - | scalar |
| 27 | I64 | no | no | no | - | scalar |
| 28 | F64 | no | no | no | - | scalar |
| 29 | IQ1_M | no | no | no | - | - |
| 30 | BF16 | yes | yes | yes | - | I |
| 34 | TQ1_0 | yes | yes | no | - | P |
| 35 | TQ2_0 | yes | yes | no | - | P |
| 39 | MXFP4 | no | no | no | - | - |
| 40 | NVFP4 | yes | yes | no | - | P |
| 41 | Q1_0 | yes | yes | no | - | P |
| 42 | Q2_0 | yes | yes | no | - | P, 4066b9d only |
| 43 | F8_E4M3 | no | no | no | - | - |
| 143 | PTQ1_0 | no | no | no | - | upstream only |

¹ GPU code and fixture test landed for 10 and 11. Hardware parity is pending. File examples come from tensor headers. Qwen2.5-0.5B-Instruct-Q2_K contains types 0, 6, 8, 11 and 20. Phi-3.5-mini-instruct-Q2_K contains 0, 10, 11 and 14.

Every supported CPU type matched all eight native 2048-column ggml dots bit for bit on this host. SIMD dispatch can change the last bits on another CPU. The letters describe additional checks.

- **S** covers SmolLM2 row and dot checks in `eng-quant/reference_tests.blood` and `matrix_tests.blood`.
- **I** covers gguf-py decoded row digests, expert planes and float products in `eng-quant/iq_tests.blood`.
- **P** covers ggml decoded row digests, ordered scalar products and native CPU dots in `eng-quant/packed_tests.blood`. Each fixture also checks the fused dot against `forward.dot`. The two builds 050ee92d0 and 4066b9d gave identical fixture bytes for 3, 6, 7, 10, 11, 34, 35 and 41. The newer build also supplies 42. Regenerate with `models/zoo/ref/types/run.sh`.
- **Real** covers Qwen2.5 `blk.0.ffn_down.weight` against `models/zoo/ref/mat` at 050ee92d0. All 4,480 native f32 outputs matched bitwise for five input vectors.

The [ggml enum](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) and [type traits](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml.c) include types beyond the local snapshots. The zoo build at 050ee92d0 ends at 41 and the loop build at 4066b9d ends at 43. IDs 4, 5, 31 to 33 and 36 to 38 are retired. The table covers stored matrix views. A separate decoder in `weights.values` supports a smaller subset.
