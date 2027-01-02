# Gemma 4 and Muse Glimmer text decoder

Runs Gemma 4 GGUF files on the processor or an NVIDIA card: the dense models, and those with a mixture of experts beside the dense feed-forward. It takes token ids; `eng-model` adds the tokenizer and chat template.

Muse Glimmer 1.5 (`muse-glimmer`) runs through the same blocks. `load` picks the loader from the file's architecture, and `Config.kind` holds the differences: a normed embedding, a sigmoid gate on the heads' output, SiLU, rotation in the windowed layers only, its own output head and a scale on the logits.

```blood
let m = gemma4.load(file)?
let st = gemma4.State.new(m)
let logits = m.eval(mut st, ids, 4)?
```

Keep the file open while the model is used, because the matrices are read in place. `gemma4.load(file, .Ggml)?` sums matrix products in llama.cpp's order. Attention, RoPE and the experts' softmax always follow it. `st.keep(n)` drops every token after the first `n`.

`load` refuses files that share keys and values between layers or have per-layer embeddings (E2B and E4B), a separate output head, or any tensor it does not know.

A windowed layer keeps the keys and values of every token, although it reads only the last `window` of them. That makes `keep` exact at any length and costs memory in long chats.

## On the card

```blood
let bytes = m.gpu_bytes(8192, 512)?
let s = eng_gpu.new_session(bytes)?
let g = m.upload(mut s, 8192, 512)?
let logits = g.eval(mut s, ids)?
```

`gpu_bytes` and `upload` take the longest sequence and the most tokens a call may bring. A `Gpu` holds one sequence. Call `reset` to start over, also after an error, or `wipe` to zero what the sequence left on the card as well. `truncate(len)` forgets only the tokens after the first `len`. It says false and changes nothing if a windowed layer has already dropped rows the next token must see, and then `reset` and reading again is the way.

A windowed layer keeps room for two windows and one call. When that fills, the rows still in sight move to the front, so its memory stops growing with the context. The other layers keep every row.

Gemma turns value `i` of a head together with value `i + head / 2`, and the driver's kernel turns neighbours. `upload` therefore reorders the rows of the query and key matrices. Those are copied from the mapped file, and several tasks fetch their pages first. These sit before `loan_start`. The bytes from there to `loan_end` hold no conversation data.

In fast mode the RMS norms over the full embedding width and over each attention head sum in single precision. From 21 tokens on, the expert router runs as a tiled product with both factors rounded to TF32. When decoding one token, the attention projections share the normalized input and its int8 codes if the matrices use Q4_K with at most one Q6_K matrix. Gemma shares the codes across the gate and up projections too. Muse instead combines the feed-forward gate, up projection and SiLU when both matrices support the paired product. Exact mode keeps its original reduction and separate products.

With `fast`, matrix products round their inputs to int8 where the driver has a kernel for the type and width. So do the experts, including single-token calls on the 26B model. Attention then packs keys and values to half floats for calls of 16 tokens or more, and one token splits the rows it sees over many blocks. Calls of 2 to 15 tokens, and head widths other than 128, 256 and 512, keep the exact attention.

## Checks

`models/ref-gemma4/generate.py` writes four small files: dense and with experts, F32 and packed. With `.Ggml`, every layer's output and every logit has the same bits as llama.cpp 4066b9d for a 16-token prompt, in one call and a token a call, with one and two workers. So do the logits after a 100-token prompt and three more tokens, where the window has moved on.

```sh
export GEMMA4_REF="$PWD/models/ref-gemma4"
blood test eng-gemma4 --release
```

`models/ref-muse/generate.py` writes the Muse Glimmer files for the same checks, F32 and packed; `MUSE_REF` names their directory.

The tests are skipped when those files are absent.

`models/arrivals/stages.py MODEL OUTDIR` runs the same comparison on a real file, stage by stage, and prints the first one that differs.

The card test needs `HEMO_GPU_TEST=1` and compares the card with the processor on the same small files: the stages both keep, the logits, and a prompt long enough to move the windowed rows. The gap is relative to the largest value.

| Files | Exact, seen | Exact, allowed | Fast, seen | Fast, allowed |
|---|---|---|---|---|
| Gemma 4, F32 | 0.00028 | 0.003 | 0.00028 | 0.003 |
| Gemma 4, packed | 0.0012 | 0.003 | 0.27 | 0.65 |
| Gemma 4 with experts, packed | 0.00067 | 0.003 | 0.76 | 0.85 |
| Muse Glimmer, F32 | 0.0000013 | 0.00001 | 0.0000013 | 0.00001 |
| Muse Glimmer, packed | 0.0000013 | 0.00001 | 0.043 | 0.052 |

Gemma's exact limits are wider because its GELU rounds the input to half precision, so a change in the last bit can move a value by a thousandth. The packed files hold random weights, which int8 rounding moves a long way, and it can make the router choose another expert. The test therefore measures how far llama.cpp's own int8 products move the processor over the same tokens, and the card may not drift further. The first layer has the same rule alone, because no earlier error is carried into it: 0.029 of 0.055, 0.040 of 0.066 and 0.016 of 0.019 for the three packed files. At least 12 of 14 greedy tokens must also agree; 13 or 14 did.

### One-token replay

Fast models with supported attention shapes run the first single-token call
normally. Later steps can use one CUDA graph. The token ID, absolute cache
position and sliding-window position change on the device. Prompts, window
compaction, rotation table uploads and logits readback stay outside the graph.
Unsupported layouts or a clean capture refusal keep the ordinary path.
A driver error still reaches the caller. Use `g.replay_enabled(s)` to inspect
the choice. Exact mode never records.

For one token, adjacent queries can read the same keys and values.
Heads of width 128 use pairs below 1,792 visible tokens. Heads of width
512 use pairs below 2,816. From those points on, groups of eight share
the read if the heads divide evenly and scratch permits. The graph is
recorded again when the prefix crosses a threshold in either direction.
Long 512-wide parts store two softmax factors per query head and visible
row after the partial vectors in the existing score buffer. Width 256
continues to use one query per block.

The grouped attention tests use `HEMO_GPU_TEST=1`. The replay crossing
test also reads `dense.gguf` and `muse.gguf` from `GEMMA_GROUP_REF`.
These are small fixtures with eight query heads per global K/V head,
at least 256 vocabulary entries and 3,200 positions. The test compares
logits and live K/V values across each threshold, then resets and repeats.

The model arena reserves at least three input words and reuses the attention
output for temporary keys and values. On a 24 GiB card, graph upload used
another 6 MiB for Gemma 12B and 8 MiB for Gemma 26B and Muse. Those are
observations from one build and driver, not fixed allocation sizes.
