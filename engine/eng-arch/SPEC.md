# Decoder architectures and the Qwen4 loop

## Evidence and scope

**[H] read-from-header** covers GGUF metadata, names, shapes, types, offsets and counts derived from them. **[C] read-from-code** covers implementation and accompanying build documentation. **[G] guess** covers engineering estimates and recommendations. Labels on headings, paragraphs and table captions apply to their lists, formulas and rows. A combined label applies source behavior to the particular header. There is one explicitly identified value check on the public loop add-on. No large model payload was read, no inference was run and no GPU was used.

**[C] Source key**

* **A** is [upstream llama.cpp at 4066b9d406ec1dd4f82809cd735f515adca607ce](https://github.com/ggml-org/llama.cpp/blob/4066b9d406ec1dd4f82809cd735f515adca607ce/src/models/qwen4exp.cpp), the exact commit in `BUILD.txt`. This commit is present in public upstream. Paths below start at its root. The complete `qwen4exp-loop.patch` passes `git apply --check --cached` against that commit. The patch supplies the loop graph separately.
* **P** is the supplied `qwen4exp-loop.patch`, with `README.md`, `NOTICE.md` and `BUILD.txt`. The notice credits [Jason Titus](https://github.com/jasontitus/loopedqwen) for the method and [v2.2 weights](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/bdabe89e) (revision `bdabe89e`, MIT). The build is the loop4 server repacked with updated weights.
* **B** and **C4** are the installed llama.cpp checkout at `050ee92d04c2e1f639025786dea701c70e7d4204`, `src/models/qwen35.cpp` and `src/models/gemma4.cpp` respectively. References to line numbers use these revisions.
* **F** is `eng-forward/forward.blood`, especially `load`, `rope`, `advance` and `logits`. **F** takes a single hidden vector, unscaled token rows, head width `embed/heads`, separate bias-free Q, K, V matrices, adjacent-pair full-head RoPE, causal grouped-query attention (GQA), attention/output projection and a residual add. It uses weighted RMSNorm before each branch, dense `down(SiLU(gate(x)) * up(x))`, another residual add and a final RMSNorm with tied or separate logits. All three targets need changes to this path.

**[H] Header overview**. Each file is GGUF v3. Shapes in this document follow GGML order, fastest dimension first. `[in,out,E]` means E consecutive expert matrices. Counts include any prediction block. The inventory at the end gives every tensor name, its block indices and its storage type.

| Input | `general.architecture` | Tensors | `block_count` | `embedding_length` | `context_length` | Token rows |
|---|---|---:|---:|---:|---:|---:|
| (a) Qwen4-35B-A3B Q3_K_XL | qwen4exp | 911 + 1 | 41 | 2048 | 1048576 | 248320 |
| Loop add-on | qwen4exp | 53 | absent | absent | absent | absent |
| (b) Qwen3.6-27B heretic v2 Native MTP i1-Q4_K_M | qwen35 | 866 | 65 | 5120 | 262144 | 248320 |
| (c) Gemma 4 Ortenzya 31B Q4_K_M | gemma4 | 833 | 60 | 5376 | 262144 | 262144 |

**[H]** Prefix decoder keys below with `general.architecture` plus a dot. All three set `attention.layer_norm_rms_epsilon` to the f32 representation of 1e-6. No explicit `rope.scaling.type`, `rope.scaling.factor` or `rope.scaling.original_context_length` occurs. No Q/K/V, attention output, FFN or LM-head projection has a bias tensor. Both Qwens have recurrent `ssm_dt.bias`. No model has an output bias. Tokenizer metadata gives `tokenizer.ggml.model/pre` of `gpt2/qwen4` and `gpt2/qwen35` respectively. Gemma has `tokenizer.ggml.model=gemma4`.

**[C]** Write `R(x)=sqrt(mean(x²)+1e-6)`, `N(x,w)=w*x/R(x)`, and `M(x,y)=x*R(y)/R(x)`. Use the scale as stored. All reductions are over the channel width of the indicated vector, independently for each token. `*` between vectors is elementwise. A tensor stem in the graph descriptions means its `.weight` unless an exact name is given. Block stems have prefix `blk.i.` with zero-based i. Matrix application below means one dot per output row.

## (a) Qwen4-35B-A3B

### Split files and dispatch

**[H]** `Q3_K_XL-00001-of-00002.gguf` has 70 keys, 911 descriptors and data starting at byte 11006560. `Q3_K_XL-00002-of-00002.gguf` has only three keys and a single `per_layer_token_embd.weight` at byte 192, `[128,160003584]` IQ4_NL, 11520258048 bytes. `split.no` is U16 0 then 1, `split.count` is U16 2 and `split.tensors.count` is I32 912 in both. The filename does not predict the codecs. There are **zero Q3_K tensors**. The first shard contains 412 Q8_0, 335 F32, 57 Q4_K, 48 IQ3_S, 32 IQ4_XS, 24 BF16 and one each of F16, Q6_K and IQ4_NL.

**[C]** `arch.split(first, second)?` checks indices, totals, duplicate names and the PLE bounds. Get model settings from shard zero. Keep each mapping separate and use the location's absolute byte offset within its source file. The loop add-on has `general.type=looped-qwen4-loop` and is a separate namespace of tensors outside the 912. `weights.open` and the architecture APIs only inspect the headers. For inference keep mappings alive for every borrowed view. Gather individual rows from the second shard.

**[H+C]** `nextn_predict_layers=1` leaves 40 main blocks. `attention.recurrent_layers` is ten repetitions of true,true,true,false then false. `full_attention_interval=4` gives the same schedule. `attention.compress_ratios` is ten repetitions of 0,0,0,4 then 4. Thus 30 main blocks run gated delta attention, ten run indexed attention at 3,7,…,39 and the separate NextN block 40 is indexed too. `ple.layers=[1]` marks just the second block. No sliding window. A `load_arch_hparams` lines 26–173 gives explicit flags precedence over the interval and requires PLE on recurrent layers.

### Hyper-connections and the output

**[H+C]** A lines 360–588. `hyper_connection.count=4`, `hyper_connection.low_rank=256`. Repeat the unscaled `token_embd` row into four identical 2048-wide streams. For each block apply the optional PLE addition first. Each branch has its own mixer, `hc_attn_*` then `hc_ffn_*`, operating on the latest residual X. These replace F's two plain pre-norms and residual adds.

1. Normalize each stream with its own 2048 entries of `*_norm`, then flatten to U of width 8192, stream-major.
2. Project `*_down_inject(U)/4`. Its first 256 entries are L and its last four are injection logits J. Compute `G = *_up(SiLU(L))`.
3. Feed the branch the 2048-vector `mean_streams(reshape(U * sigmoid(G)))`. With branch output B, write each stream as `X_s + 2*sigmoid(J_s)*B`.
4. For the final head, use `output_hc_norm`, `output_hc_down` (256 outputs divided by four) and `output_hc_up`. Perform the same gated mean without injection. Apply separate Q6_K `output.weight` directly. There is no extra `output_norm`, embedding multiplier or logit cap. The plain graph exports the flat 8192-wide residual before the head for NextN.

### PLE lookup and addition

**[H+C]** A lines 1291–1520, `llama-model.h` and `llama-model.cpp` for optional table scale. `ple.ngram_size=3`, `ple.heads_per_ngram=8`, `embedding_length_per_layer_input=128`, `ple.conv_kernel=4`. `ple.eos_token_id=248044` and `ple.image_token_id=248056`. The three U64 multipliers and sixteen U64 offsets and moduli are in the key inventory below.

1. Use the current token, then the two preceding IDs of the same sequence, including tokens earlier in the current batch. Substitute image ID for embedding inputs. A missing or EOS predecessor sets that and all older positions to EOS. A current EOS retains its own context.
2. For n=2 and then n=3 compute the XOR of `uint64(token[j])*ple.layer_multipliers[j]` for j in `[0,n)` with unsigned wrap. For g=0…7 let `h=8*(n-2)+g`. Gather row `ple.head_offsets[h] + mixed % ple.head_vocab_sizes[h]`. Flatten the sixteen 128-value rows in order. This header has no extra PLE scale tensor.
3. In block 1 project this 2048-vector through `ple_key` (four streams) and `ple_value` (one). Normalize the key and incoming hidden streams with `ple_norm_key` and `ple_norm_query`. For each stream compute `s=dot(key,query)/sqrt(2048)`, then `g=sigmoid(sign(s)*sqrt(max(abs(s),1e-6)))`. Broadcast the value and multiply by g to form V.
4. Stream-normalize V with `ple_norm_conv`. For each channel sum its four `ple_conv1d` taps at offsets −9, −6, −3, 0 respectively. Keep nine normalized rows per sequence across calls, independent of the regular recurrent convolution. Return `X + (V + SiLU(conv))` before the attention mixer.

### Recurrent attention shared by the Qwen families

**[H]** The five `ssm.` keys and projected channel widths are as follows.

| Setting | Qwen4Exp | Qwen35 |
|---|---:|---:|
| `conv_kernel` | 4 | 4 |
| `state_size` | 128 | 128 |
| `group_count` | 16 | 16 |
| `time_step_rank` | 32 | 48 |
| `inner_size` | 4096 | 6144 |
| Q + K + V channels | 2048 + 2048 + 4096 | 2048 + 2048 + 6144 |

**[H+C]** A lines 685–729 and 1099–1230, `src/models/models.h` lines 14–18, `src/models/delta-net-base.cpp`, CPU `ggml/src/ggml-cpu/ops.cpp` lines 11293–11498. B lines 228–482 and its CPU `ggml_compute_forward_l2_norm_f32`. These blocks use recurrent state in place of a growing attention KV history. There is no RoPE or softmax in this branch.

* Qwen4 uses `attn_qkv_gate`, split into contiguous Q,K,V then Z, and `ssm_beta_alpha` split into beta then alpha. Qwen35 uses `attn_qkv`, separate `attn_gate` for Z, `ssm_beta` and `ssm_alpha`.
* Apply causal channelwise `ssm_conv1d` over the last three raw QKV rows and the current row, then SiLU. Split Q,K,V into 128-wide heads. Normalize Q,K per head. At A's revision divide by `sqrt(sum(x²)+eps)`. At B's local revision divide by `max(sqrt(sum(x²)),eps)`. This is a source revision detail.
* For value head h use Q,K head `h % 16`. Set `b=sigmoid(beta_h)` and `g=ssm_a[h]*softplus(alpha_h+ssm_dt.bias[h])`. The file already supplies the decay coefficient. Start each sequence with zero state. With S arranged as [value,key], update `S ← exp(g)*S`, `d=b*(v-S k)`, `S ← S + d kᵀ`, then `o=S q/sqrt(128)`. Preserve one 128×128 state per value head per slot per sequence.
* Compute `N(o,ssm_norm)` per head. Multiply by `sigmoid(Z)` for A and `SiLU(Z)` for B. Flatten and apply `ssm_out`. Keep Z outside the convolution.

### Gated softmax attention and the indexer

**[H+C]** A lines 1022–1098, B lines 257–336, both `llama-model.cpp` RoPE dispatchers and CPU `rotate_pairs`. `attention.head_count/head_count_kv` are 16/2 for A and 24/4 for B. Both have `attention.key_length=value_length=256`, independent of hidden width. For each query head `attn_q` emits 256 Q values immediately followed by 256 gate values. `attn_k` and `attn_v` are separate. Apply per-head weighted RMSNorm to Q and K via `attn_q_norm` and `attn_k_norm`. V is unnormalized. Use IMRoPE with `rope.dimension_count=64`, `rope.dimension_sections=[11,11,10,0]` and `rope.freq_base=10000000`. Pair j with j+32 for j=0…31, leaving the remaining channels unchanged. Interleave temporal, height and width positions across frequency indices, with identical positions for ordinary text. The unscaled text angle is `pos * base^(-2j/64)`. Group contiguous query heads by KV head. Compute causal softmax of the allowed QK dots scaled by 1/16, combine V, multiply the concatenated head result by the elementwise sigmoid of the gates and apply `attn_output`.

**[H+C]** A lines 731–1021, `src/llama-memory-hybrid-idx.cpp` especially `set_input_kpool`, CPU `ggml_compute_forward_lightning_indexer`. Qwen4's `attention.indexer.head_count=4`, `.key_length=128`, `.top_k=2048`. Indexed attention (QSA) selects **groups of tokens** independently of expert routing.

1. Keep the indexer cache aligned with the normal KV cells. Project each mixed input with `indexer.k_proj`. For a complete group of four consecutive cells of the same sequence, average the four raw 128-wide keys, apply `indexer.k_norm` and the layer's RoPE at the first member's position. The last member's cell holds the pooled result.
2. Project `indexer.q_proj` to four 128-wide heads, apply `indexer.q_norm` and RoPE at the query. Each visible complete pool scores `sum_h max(dot(q_h,k_pool),0)/sqrt(128)`. Mask future, foreign and padding pools.
3. Select up to 512 pools by score, discard masked selections, expand selected pools to all four members and also keep the query's incomplete causal tail of zero to three cells. The ordinary attention uses the original K,V and this mask. With at most 512 complete visible pools every eligible token survives. The implementation falls back to ordinary attention if there is no pool input or the layer ratio is zero.

### Mixture of experts and NextN

**[H+C]** A lines 1231–1286, `src/llama-graph.cpp` `build_moe_ffn` and `src/llama-hparams.h`. All 41 blocks have `expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=512` and `expert_shared_feed_forward_length=512`. Apply F32 `ffn_gate_inp` to the FFN mix. Softmax over experts, choose the top eight probabilities per token, divide by their sum clamped below at 6.103515625e-5. No router bias or extra weights multiplier here. Expert e uses slice e of `ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps`, with gate/up `[2048,512,256]` and down `[512,2048,256]`. Compute each selected SwiGLU and sum its down projection weighted by the normalized probability. Add one parallel SwiGLU using `ffn_{gate,up,down}_shexp` multiplied by `sigmoid(dot(ffn_gate_inp_shexp,x))`. Return the total to the FFN injection step. The shared expert is always evaluated.

**[H+C]** A lines 590–683. Block 40 is a separate single multi-token prediction (MTP) graph. Apply `nextn.hnorm` over the flat 8192-wide hidden state, then reshape to four streams. Normalize the unscaled next-token embedding with `nextn.enorm` and repeat it. Concatenate [embedding, hidden] per stream and project each 4096-vector via `nextn.eh_proj` to 2048. Run the indexed attention and MoE block with the usual two HC updates. Keep the new flat state for subsequent drafts. Use `nextn.hc_head_{norm,down,up}` and the base `output`. Ordinary target logits stop after the 40 main blocks. P rejects simultaneous looping and MTP.

## (a) Repeated core with the v2.2 add-on

**[H]** `looped-qwen4-loop.gguf` has `qwen4exp.loop.start=12`, `.end=28` and `.count=3`. The 53 tensors are all F32. There is one `loop.info.weight` of length 10. Each family `loop2` and `loop3` has six entry tensors and five tensors at each of blocks 15, 19, 23 and 27. Entry and mixer ranks are 128. There are no families 4 through 8.

**[C] Runtime settings and direct check of the permitted add-on**. P lines 1–39 and 193–274 read `loop.info.weight` as 4–10 F32 values. I read its ten values with gguf-py to verify the defaults. This observation comes from the small tensor payload, beyond the header.

```text
[start, end, passes, omega2, omega3, omega4, omega5, omega6, omega7, omega8]
[   12,  28,      3,      0,      0,      0,      0,      0,      0,      0]
```

**[C]** `--loop-file F` adds F to the extra shards like `--shard F`. Plain default is one pass. The loader reads the first three info values if present, then applies main-model `qwen4exp.loop.{count,start,end}` and overrides. `--loop N` sets the count override, validated from 1 to 8. Only length 10 enables an omega lookup at index `3+N-2` for N in 2…8. Main-model `qwen4exp.loop.cd_omega` and `--loop-cd W` override that result. The three environment equivalents are `LLAMA_ARG_LOOP_FILE`, `LLAMA_ARG_LOOP` and `LLAMA_ARG_LOOP_CD`. The CLI help still mentions 0.20 and 0.15. The observed table and v2.2 README agree on **LoopCD off**.

**[H+C]** P lines 119–188, 193–359. One pass takes the ordinary graph. More passes require `loopN.entry_a.weight`, `0 < start < end ≤ n_phys`, no MTP load and at most `LLAMA_MAX_LAYERS` (512 here) slots. P skips inactive families and the info tensor at graph construction. It infers each rank from the A matrix and rejects selected mixers outside the core. `n_phys=40` excludes NextN. The patch reuses its slot number for the first extra block. The repeated physical layers share weights only. Each slot needs its own recurrent, attention and indexer history, with copied layer settings. P disables the scheduler's selective expert-copy optimization for shared layers. Routing can change on every pass.

| [H+C] CLI | Execution order, inclusive indices | Active parameter planes | Slots | Recurrent / indexed |
|---|---|---|---:|---:|
| `--loop 1` | 0–39 | none | 40 | 30 / 10 |
| `--loop 2` | 0–27, 12–27, 28–39 | loop2 plane 0 | 56 | 42 / 14 |
| `--loop 3` or supplied add-on default | 0–27, 12–27, 12–27, 28–39 | loop3 planes 0 then 1 | 72 | 54 / 18 |
| `--loop 4`…`8` | rejected with this file | missing family | — | — |

**[H+C] Exact per-token computation**, P lines 364–558. The same equations apply to all tokens of a prefill. Each residual is [2048,4] per token. Flattening concatenates the four streams. Every RMS operation below acts separately on each stream with epsilon 1e-6. Norm tensors already include the converter's 1+w adjustment. Low-rank maps apply A then B, without activation.

1. Repeat the embedding. Run prelude blocks 0…11 once and save anchor A. Run ordinary blocks 12…27 once, saving **both** S0 and Sprev as this first core output. PLE is in the prelude. No entry transform or cross-pass mixer runs on the first pass.
2. For extra pass p=1…N−1 use only `loopN`, even when p=1 and N=3. Gate plane r=p−1 indexes the last dimension. Compute the following entry transform with the six `loopN.entry_*` tensors.

```text
na    = N(A,     entry_norm_a)
ns    = N(Sprev, entry_norm_s)
shat  = M(ns, A)
cat   = concat(flat(ns), flat(na))
delta = M(reshape(entry_b(entry_a(cat))), A)
X     = A + entry_gs[r] * (shat - A) + entry_gm[r] * delta
```

3. Visit physical i=12…27. Immediately **before** blocks 15, 19, 23, 27 use `blk.i.loopN_mix_{norm,a,b,gamma,opd}.weight` as follows. Sprev stays fixed for this entire pass. The residual X changes at each block. Gamma and OPD are used as stored.

```text
u = flat(N(Sprev, mix_norm))
D = M(reshape(mix_b(mix_a(u))), X)
X = mix_opd[r] * X + mix_gamma[r] * D
```

4. For **every** i call the ordinary block with physical weights i and cache slot `40 + 16*(p-1) + (i-12)`. Each slot sees the same token positions. After i=27 replace Sprev with X. For example on loop 2, block 15 uses `blk.15.loop2_mix_*` plane zero and cache slot 43. On loop 3 that block uses `blk.15.loop3_mix_*`, slots 43 and 59.
5. After all passes, optional LoopCD computes `M(Sprev + omega*(Sprev-S0), Sprev)` when omega is nonzero. This compares the last core result with the **first** even for N=3, despite the CLI help's “last two” wording. At zero pass Sprev through unchanged.
6. Run coda 28…39 once on original slots. At the last physical layer the crop-before path gathers attention output, injection and residual together before combining. The crop-after path gathers the finished residual before the head. Use the usual HC head and separate logits projection.

## (b) Qwen3.6 27B, identified as qwen35

**[H+C]** B lines 4–35, 137–227. `block_count=65` and `nextn_predict_layers=1` yield 64 target blocks and one draft block. There is no explicit recurrent flag array. `full_attention_interval=4` yields 48 recurrent blocks and 16 full blocks at 3,7,…,63. Block 64 also has full attention. No sliding window, QSA, PLE, HC or expert tensors occur.

**[H+C]** Start with an unscaled 5120-wide `token_embd` row. Like F, maintain one stream. For each block apply `attn_norm` before either the recurrent or full attention defined above. Add the projected result to the original residual. Here `post_attention_norm` acts on that sum as the **input** to the FFN. Apply dense SwiGLU through `ffn_gate`, `ffn_up` and `ffn_down` with `feed_forward_length=17408`, then add its output to the sum. Apply `output_norm` and expose that normalized vector for drafting. Use separate `output.weight`, 248320 logits without a cap. The projection dimensions and recurrent gate differences from A are in the shared Qwen sections.

**[H+C]** B lines 490–644. The optional NextN graph uses the base embedding for the next token, `blk.64.nextn.enorm` for it and `blk.64.nextn.hnorm` for the previous normalized 5120-vector. Concatenate [embedding, hidden] and project 10240→5120 via `nextn.eh_proj`. Run one full gated GQA block with the same two residuals and dense FFN. Apply `nextn.shared_head_norm`, pass that state forward and use base `output` since there is no `nextn.shared_head_head`. No extra target block is required for greedy decoding.

## (c) Gemma 4 Ortenzya 31B

**[H+C]** C4 lines 3–115 and 179–430, local `src/llama-hparams.h` on standard SWA. There are 60 dense blocks, `attention.head_count=32`, `feed_forward_length=21504`, `attention.shared_kv_layers=0`, `embedding_length_per_layer_input=0`. This file has neither the optional Gemma MoE nor per-layer embeddings nor an embedded NextN. The graph exposes normalized hidden states to an external drafter. Multiply a token row by `sqrt(5376)`. Already supplied continuous embeddings bypass this scaling.

| [H+C] Setting | Sliding (50 layers) | Global (10 layers) |
|---|---|---|
| `attention.sliding_window_pattern` | first five in each six | 5,11,…,59 |
| `attention.head_count_kv` array | 16 | 4 |
| `attention.key_length` and `attention.value_length` | `_swa` versions 256 | 512 |
| `rope.dimension_count` | `_swa` 256 | 512 |
| `rope.freq_base` | `_swa` 10000 | 1000000 |
| KV source | separate `attn_k` and `attn_v` | same raw `attn_k` projection |
| Coverage | `attention.sliding_window=1024` including self | causal prefix |

**[H+C]** C4 lines 205–290. Apply `attn_norm`, project Q,K,V and split heads. For global layers branch V off **before** K normalization or rotation. Apply learned `attn_q_norm` and `attn_k_norm` per head and plain RMSNorm without a learned multiplier to V. Use full-width NeoX half-split RoPE on Q,K. Global proportional RoPE supplies the shared `rope_freqs.weight` [256] as per-frequency divisors. Local layers omit those factors. The numeric factors cannot be determined from descriptors. Use score scale **1.0**. Mask a local key when query position minus key position is at least 1024. Apply `attn_output` and `post_attention_norm` to the branch output **before** adding the residual.

**[H+C]** C4 lines 345–430. Apply `ffn_norm` to the sum, compute `ffn_down(GELU(ffn_gate(x))*ffn_up(x))`, then `post_ffw_norm` before the second residual addition. Multiply that whole sum by the one-element `layer_output_scale.weight`. After the last layer apply `output_norm`, multiply by the tied `token_embd.weight` and apply `30*tanh(logit/30)` from `final_logit_softcapping=30`. The descriptor list omits `output.weight`. Layer scale values remain uninspected.

## Ranked CPU build list for (a)

**[G]** Estimates are single-developer working days for a correct CPU implementation with focused tests, assuming the existing mapping and matrix interfaces. They exclude performance tuning and access to any large-model payload. First establish single-sequence text decoding. Numeric validation of this target would require separate permission. Use small fabricated or public fixtures until then.

| Rank | Days | Deliverable and check |
|---:|---:|---|
| 1 | 1–2 | Bind the two shard maps and sidecar to named views. Check required ranks, shapes and byte spans against the inventory. Separate target and draft graphs. |
| 2 | 3–5 | Implement IQ4_NL row gather for both embeddings, IQ3_S and IQ4_XS expert matvec, BF16 matvec, and contiguous rank-three expert slices. Compare each against ggml block fixtures. Keep the large PLE table mapped. |
| 3 | 1–2 | Verify Qwen4 pretokenization, special IDs, chat framing and position history against a public tokenizer fixture. Support explicit token IDs first. |
| 4 | 2–3 | Implement four-stream mixer, injection, output head and reusable scratch. Check per-stream norm and the two factors of 1/4 separately. |
| 5 | 3–5 | Implement fused QKVZ and beta/alpha splits, convolution, delta update, state reset and per-slot persistence. Compare one-token and chunked execution. |
| 6 | 2–3 | Add the 256-way router, normalized top eight, expert dispatch and sigmoid-weighted shared branch. Test changing routes, ties and expert offsets. This completes the main compute paths of block 0. |
| 7 | 2–3 | Implement block 1 PLE with wrapping hashes, sparse row reads, signed-root gate and dilated convolution. Test EOS and chunk boundaries. |
| 8 | 2–3 | Implement block 3 gated GQA, IMRoPE and KV cache. Verify short contexts against an all-visible reference before introducing sparse selection. |
| 9 | 3–5 | Implement QSA pooling, indexer cache and causal selection. Exercise 2047…2052 tokens, incomplete pools and cache reset. Check the first dropped complete pool. |
| 10 | 1–2 | Integrate all 40 main blocks and output. Compare per-layer intermediate values on a reduced fixture and verify prefill versus decode. |
| 11 | 2–4 | Add loop entry, pre-block mixers, independent slots, optional LoopCD and CLI selection. Verify plain equivalence for one pass, planes and state isolation for two and three. |
| 12 | 2–4 | Optional plain-mode NextN graph and draft state. Reject concurrent loop and MTP. This is outside the target-only path. |

**[H+C] Capacity arithmetic**. Each Qwen4 recurrent slot needs 128×128×32 state values and 3×8192 convolution history values, 2.09375 MiB together at f32. The PLE history adds 9×8192 values once. With 54 recurrent slots this is about 113.34 MiB per sequence at f32. An indexed slot needs 2×2×256 main KV values per token plus the indexer's raw and pooled 128-wide rows. With 18 indexed slots and all these rows at 16 bits the total is 46080 bytes per token, 45 GiB at 1048576 tokens before bookkeeping. Selecting 512 pools reduces attention work but still requires old keys and values.

**[G]** Allocate caches by the requested context and grow in pages. A small active context is important even when the weight files are mapped.

## Blood API and checks

**[C]** The package is `arch`. Open models via `weights.open(path)?` and defer each `close()`. `arch.describe(model.metadata()?, model.tensors())?` consumes an owned `weights.Metadata` and borrows the tensor slice. `arch.split(first, second)?` accepts two mapped models in index order. Both return an owned `arch.Arch` with `family` (tagged `Qwen4Exp`, `Qwen35` or `Gemma4`), `metadata`, `main_layers`, `layers`, `vocab`, `tied_head` and `names`. `a.names.lookup(name)` returns an optional `Location` with source, absolute offset, byte length, GGML type ID, rank and four dimensions. `a.layers[i]` records `attention`, `nextn`, `ple`, `kv_heads`, `key_dim`, `value_dim`, `rope_dim`, `rope_base` and `separate_v`. Use the family's `delta` settings for recurrent geometry.

**[C]** `arch.loop_plan(a, addon)?` or `arch.loop_plan(a, addon, .Some(2))?` returns the core range, passes, slots, mixer indices and separate add-on name map. This header-only planner uses the supplied sidecar metadata, verified here against the ten-value info tensor. It does not execute the graph, interpret arbitrary payload overrides or choose a runtime omega. Settings and locations outlive the mappings. Bytes do not. The APIs describe these variants and check schedule and key tensors. They do not validate every branch matrix or provide IQ decoders.

**[C]** `eng-weights/metadata.blood` adds `Model.split()?`, `Model.loop_settings()?` and the optional scalar and array fields below. Strip the architecture prefix and leading `attention.`, then replace dots by underscores. The KV array uses `head_count_kv_by_layer` and its first element populates the legacy scalar. All other listed arrays retain their order. Absent arrays are empty. The fields use U32 for nonnegative INT32 arrays, bool for masks and U64 for PLE hash parameters. `split.no/count` remain U16.

**[C]** Run `blood check .`, `blood lint .` and `BLOOD_NO_VERDICT_CACHE=1 blood test . --show-output` from `eng-arch`. Set `ARCH_FIRST`, `ARCH_SECOND`, `ARCH_LOOP` to the two Qwen4 shards and add-on, `ARCH_QWEN` to (b) and `ARCH_GEMMA` to (c). Without the corresponding environment variables real-header tests return early. Look for all three “Verified” lines. The tests compare SHA-256 digests of all 2664 descriptors with gguf-py and check derived schedules. In file order each digest covers the UTF-8 byte count (U64), name bytes, type ID and rank (U32 each), absolute offset and byte length (U64 each), then each declared dimension (U64), all integers little-endian. The models remain outside the package.

## Exact key and tensor inventory [H]

The following tables are read-from-header throughout. They include decoder, split and file identity keys. Tokenizer data, provenance and quantizer annotations are omitted. Indices are inclusive. “All” includes any draft block. A dash denotes a global name.

### (a) first shard [H]

```text
GGUF.version UINT32 3
GGUF.tensor_count UINT64 911
GGUF.kv_count UINT64 70
general.architecture STRING qwen4exp
general.type STRING model
general.name STRING Qwen4-35B-A3B
qwen4exp.block_count UINT32 41
qwen4exp.context_length UINT32 1048576
qwen4exp.embedding_length UINT32 2048
qwen4exp.attention.head_count UINT32 16
qwen4exp.attention.head_count_kv UINT32 2
qwen4exp.rope.dimension_sections INT32 [11, 11, 10, 0]
qwen4exp.rope.freq_base FLOAT32 10000000.0
qwen4exp.attention.layer_norm_rms_epsilon FLOAT32 9.999999974752427e-07
qwen4exp.expert_count UINT32 256
qwen4exp.expert_used_count UINT32 8
qwen4exp.attention.key_length UINT32 256
qwen4exp.attention.value_length UINT32 256
qwen4exp.expert_feed_forward_length UINT32 512
qwen4exp.expert_shared_feed_forward_length UINT32 512
qwen4exp.nextn_predict_layers UINT32 1
qwen4exp.ssm.conv_kernel UINT32 4
qwen4exp.ssm.state_size UINT32 128
qwen4exp.ssm.group_count UINT32 16
qwen4exp.ssm.time_step_rank UINT32 32
qwen4exp.ssm.inner_size UINT32 4096
qwen4exp.attention.recurrent_layers BOOL [True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, False]
qwen4exp.full_attention_interval UINT32 4
qwen4exp.rope.dimension_count UINT32 64
qwen4exp.hyper_connection.count UINT32 4
qwen4exp.hyper_connection.low_rank UINT32 256
qwen4exp.attention.indexer.head_count UINT32 4
qwen4exp.attention.indexer.key_length UINT32 128
qwen4exp.attention.indexer.top_k UINT32 2048
qwen4exp.attention.compress_ratios INT32 [0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 4]
qwen4exp.ple.layers INT32 [1]
qwen4exp.ple.ngram_size UINT32 3
qwen4exp.ple.heads_per_ngram UINT32 8
qwen4exp.ple.conv_kernel UINT32 4
qwen4exp.ple.eos_token_id UINT32 248044
qwen4exp.ple.image_token_id UINT32 248056
qwen4exp.embedding_length_per_layer_input UINT32 128
qwen4exp.ple.layer_multipliers UINT64 [23703573157769, 20109073645365, 8052911324071]
qwen4exp.ple.head_offsets UINT64 [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
qwen4exp.ple.head_vocab_sizes UINT64 [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
general.file_type UINT32 12
split.no UINT16 0
split.tensors.count INT32 912
split.count UINT16 2
```

| Name | Shape | Type | Count | i |
|---|---|---|---:|---|
| `blk.i.attn_k.weight` | 2048×512 | Q8_0 | 10 | Main GQA |
| `blk.i.attn_k.weight` | 2048×512 | Q4_K | 1 | 40 |
| `blk.i.attn_k_norm.weight` | 256 | F32 | 11 | GQA + NextN |
| `blk.i.attn_output.weight` | 4096×2048 | Q8_0 | 10 | Main GQA |
| `blk.i.attn_output.weight` | 4096×2048 | Q4_K | 1 | 40 |
| `blk.i.attn_q.weight` | 2048×8192 | Q8_0 | 10 | Main GQA |
| `blk.i.attn_q.weight` | 2048×8192 | Q4_K | 1 | 40 |
| `blk.i.attn_q_norm.weight` | 256 | F32 | 11 | GQA + NextN |
| `blk.i.attn_qkv_gate.weight` | 2048×12288 | Q8_0 | 30 | Recurrent |
| `blk.i.attn_v.weight` | 2048×512 | Q8_0 | 10 | Main GQA |
| `blk.i.attn_v.weight` | 2048×512 | Q4_K | 1 | 40 |
| `blk.i.ffn_down_exps.weight` | 512×2048×256 | Q4_K | 41 | All |
| `blk.i.ffn_down_shexp.weight` | 512×2048 | Q8_0 | 40 | Main |
| `blk.i.ffn_down_shexp.weight` | 512×2048 | Q4_K | 1 | 40 |
| `blk.i.ffn_gate_exps.weight` | 2048×512×256 | Q4_K | 1 | 40 |
| `blk.i.ffn_gate_exps.weight` | 2048×512×256 | IQ3_S | 24 | 0–23 |
| `blk.i.ffn_gate_exps.weight` | 2048×512×256 | IQ4_XS | 16 | 24–39 |
| `blk.i.ffn_gate_inp.weight` | 2048×256 | F32 | 41 | All |
| `blk.i.ffn_gate_inp_shexp.weight` | 2048 | F32 | 41 | All |
| `blk.i.ffn_gate_shexp.weight` | 2048×512 | Q8_0 | 40 | Main |
| `blk.i.ffn_gate_shexp.weight` | 2048×512 | Q4_K | 1 | 40 |
| `blk.i.ffn_up_exps.weight` | 2048×512×256 | Q4_K | 1 | 40 |
| `blk.i.ffn_up_exps.weight` | 2048×512×256 | IQ3_S | 24 | 0–23 |
| `blk.i.ffn_up_exps.weight` | 2048×512×256 | IQ4_XS | 16 | 24–39 |
| `blk.i.ffn_up_shexp.weight` | 2048×512 | Q8_0 | 40 | Main |
| `blk.i.ffn_up_shexp.weight` | 2048×512 | Q4_K | 1 | 40 |
| `blk.i.hc_attn_down_inject.weight` | 8192×260 | Q8_0 | 40 | Main |
| `blk.i.hc_attn_down_inject.weight` | 8192×260 | Q4_K | 1 | 40 |
| `blk.i.hc_attn_norm.weight` | 8192 | F32 | 41 | All |
| `blk.i.hc_attn_up.weight` | 256×8192 | Q8_0 | 40 | Main |
| `blk.i.hc_attn_up.weight` | 256×8192 | Q4_K | 1 | 40 |
| `blk.i.hc_ffn_down_inject.weight` | 8192×260 | Q8_0 | 40 | Main |
| `blk.i.hc_ffn_down_inject.weight` | 8192×260 | Q4_K | 1 | 40 |
| `blk.i.hc_ffn_norm.weight` | 8192 | F32 | 41 | All |
| `blk.i.hc_ffn_up.weight` | 256×8192 | Q8_0 | 40 | Main |
| `blk.i.hc_ffn_up.weight` | 256×8192 | Q4_K | 1 | 40 |
| `blk.i.indexer.k_norm.weight` | 128 | F32 | 11 | GQA + NextN |
| `blk.i.indexer.k_proj.weight` | 2048×128 | BF16 | 11 | GQA + NextN |
| `blk.i.indexer.q_norm.weight` | 128 | F32 | 11 | GQA + NextN |
| `blk.i.indexer.q_proj.weight` | 2048×512 | BF16 | 11 | GQA + NextN |
| `blk.i.nextn.eh_proj.weight` | 4096×2048 | Q4_K | 1 | 40 |
| `blk.i.nextn.enorm.weight` | 2048 | F32 | 1 | 40 |
| `blk.i.nextn.hc_head_down.weight` | 8192×256 | Q4_K | 1 | 40 |
| `blk.i.nextn.hc_head_norm.weight` | 8192 | F32 | 1 | 40 |
| `blk.i.nextn.hc_head_up.weight` | 256×8192 | Q4_K | 1 | 40 |
| `blk.i.nextn.hnorm.weight` | 8192 | F32 | 1 | 40 |
| `output.weight` | 2048×248320 | Q6_K | 1 | — |
| `output_hc_down.weight` | 8192×256 | Q8_0 | 1 | — |
| `output_hc_norm.weight` | 8192 | F32 | 1 | — |
| `output_hc_up.weight` | 256×8192 | Q8_0 | 1 | — |
| `blk.i.ple_conv1d.weight` | 4×8192 | F16 | 1 | 1 |
| `blk.i.ple_key.weight` | 2048×8192 | BF16 | 1 | 1 |
| `blk.i.ple_norm_conv.weight` | 8192 | F32 | 1 | 1 |
| `blk.i.ple_norm_key.weight` | 8192 | F32 | 1 | 1 |
| `blk.i.ple_norm_query.weight` | 8192 | F32 | 1 | 1 |
| `blk.i.ple_value.weight` | 2048×2048 | BF16 | 1 | 1 |
| `blk.i.ssm_a` | 32 | F32 | 30 | Recurrent |
| `blk.i.ssm_beta_alpha.weight` | 2048×64 | Q8_0 | 30 | Recurrent |
| `blk.i.ssm_conv1d.weight` | 4×8192 | F32 | 30 | Recurrent |
| `blk.i.ssm_dt.bias` | 32 | F32 | 30 | Recurrent |
| `blk.i.ssm_norm.weight` | 128 | F32 | 30 | Recurrent |
| `blk.i.ssm_out.weight` | 4096×2048 | Q8_0 | 30 | Recurrent |
| `token_embd.weight` | 2048×248320 | IQ4_NL | 1 | — |

### (a) second shard [H]

```text
GGUF.version UINT32 3
GGUF.tensor_count UINT64 1
GGUF.kv_count UINT64 3
split.no UINT16 1
split.count UINT16 2
split.tensors.count INT32 912
```

| Name | Shape | Type | Count | i |
|---|---|---|---:|---|
| `per_layer_token_embd.weight` | 128×160003584 | IQ4_NL | 1 | — |

### (a) loop add-on [H]

```text
GGUF.version UINT32 3
GGUF.tensor_count UINT64 53
GGUF.kv_count UINT64 6
general.architecture STRING qwen4exp
general.type STRING looped-qwen4-loop
general.name STRING Looped Qwen4-35B-A3B loop files (v2.2, Jason Titus, MIT)
qwen4exp.loop.count UINT32 3
qwen4exp.loop.start UINT32 12
qwen4exp.loop.end UINT32 28
```

| Name | Shape | Type | Count | i |
|---|---|---|---:|---|
| `loop.info.weight` | 10 | F32 | 1 | — |
| `loop2.entry_a.weight` | 16384×128 | F32 | 1 | — |
| `loop2.entry_b.weight` | 128×8192 | F32 | 1 | — |
| `loop2.entry_gm.weight` | 2048×4×1 | F32 | 1 | — |
| `loop2.entry_gs.weight` | 2048×4×1 | F32 | 1 | — |
| `loop2.entry_norm_a.weight` | 2048×4 | F32 | 1 | — |
| `loop2.entry_norm_s.weight` | 2048×4 | F32 | 1 | — |
| `blk.i.loop2_mix_a.weight` | 8192×128 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop2_mix_b.weight` | 128×8192 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop2_mix_gamma.weight` | 2048×4×1 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop2_mix_norm.weight` | 2048×4 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop2_mix_opd.weight` | 2048×4×1 | F32 | 4 | 15,19,23,27 |
| `loop3.entry_a.weight` | 16384×128 | F32 | 1 | — |
| `loop3.entry_b.weight` | 128×8192 | F32 | 1 | — |
| `loop3.entry_gm.weight` | 2048×4×2 | F32 | 1 | — |
| `loop3.entry_gs.weight` | 2048×4×2 | F32 | 1 | — |
| `loop3.entry_norm_a.weight` | 2048×4 | F32 | 1 | — |
| `loop3.entry_norm_s.weight` | 2048×4 | F32 | 1 | — |
| `blk.i.loop3_mix_a.weight` | 8192×128 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop3_mix_b.weight` | 128×8192 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop3_mix_gamma.weight` | 2048×4×2 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop3_mix_norm.weight` | 2048×4 | F32 | 4 | 15,19,23,27 |
| `blk.i.loop3_mix_opd.weight` | 2048×4×2 | F32 | 4 | 15,19,23,27 |

### (b) Qwen3.6 [H]

```text
GGUF.version UINT32 3
GGUF.tensor_count UINT64 866
GGUF.kv_count UINT64 58
general.architecture STRING qwen35
general.type STRING model
general.name STRING Qwen3.6 27B Uncensored Heretic v2 Native MTP Preserved
qwen35.block_count UINT32 65
qwen35.context_length UINT32 262144
qwen35.embedding_length UINT32 5120
qwen35.feed_forward_length UINT32 17408
qwen35.attention.head_count UINT32 24
qwen35.attention.head_count_kv UINT32 4
qwen35.rope.dimension_sections INT32 [11, 11, 10, 0]
qwen35.rope.freq_base FLOAT32 10000000.0
qwen35.attention.layer_norm_rms_epsilon FLOAT32 9.999999974752427e-07
qwen35.attention.key_length UINT32 256
qwen35.attention.value_length UINT32 256
qwen35.ssm.conv_kernel UINT32 4
qwen35.ssm.state_size UINT32 128
qwen35.ssm.group_count UINT32 16
qwen35.ssm.time_step_rank UINT32 48
qwen35.ssm.inner_size UINT32 6144
qwen35.full_attention_interval UINT32 4
qwen35.rope.dimension_count UINT32 64
qwen35.nextn_predict_layers UINT32 1
general.file_type UINT32 15
```

| Name | Shape | Type | Count | i |
|---|---|---|---:|---|
| `blk.i.attn_gate.weight` | 5120×6144 | Q4_K | 48 | Recurrent |
| `blk.i.attn_k.weight` | 5120×1024 | Q4_K | 17 | GQA + NextN |
| `blk.i.attn_k_norm.weight` | 256 | F32 | 17 | GQA + NextN |
| `blk.i.attn_norm.weight` | 5120 | F32 | 65 | All |
| `blk.i.attn_output.weight` | 6144×5120 | Q4_K | 17 | GQA + NextN |
| `blk.i.attn_q.weight` | 5120×12288 | Q4_K | 17 | GQA + NextN |
| `blk.i.attn_q_norm.weight` | 256 | F32 | 17 | GQA + NextN |
| `blk.i.attn_qkv.weight` | 5120×10240 | Q4_K | 24 | 8–9,12,14,17–18,20–21,24,26,29–30,32–33,36,38,41–42,44–45,48,50,53–54 |
| `blk.i.attn_qkv.weight` | 5120×10240 | Q6_K | 24 | 0–2,4–6,10,13,16,22,25,28,34,37,40,46,49,52,56–58,60–62 |
| `blk.i.attn_v.weight` | 5120×1024 | Q4_K | 8 | 11,15,23,27,35,39,47,51 |
| `blk.i.attn_v.weight` | 5120×1024 | Q6_K | 9 | 3,7,19,31,43,55,59,63–64 |
| `blk.i.ffn_down.weight` | 17408×5120 | Q4_K | 32 | 8–9,11–12,14–15,17–18,20–21,23–24,26–27,29–30,32–33,35–36,38–39,41–42,44–45,47–48,50–51,53–54 |
| `blk.i.ffn_down.weight` | 17408×5120 | Q6_K | 33 | 0–7,10,13,16,19,22,25,28,31,34,37,40,43,46,49,52,55–64 |
| `blk.i.ffn_gate.weight` | 5120×17408 | Q4_K | 65 | All |
| `blk.i.ffn_up.weight` | 5120×17408 | Q4_K | 65 | All |
| `blk.i.nextn.eh_proj.weight` | 10240×5120 | Q4_K | 1 | 64 |
| `blk.i.nextn.enorm.weight` | 5120 | F32 | 1 | 64 |
| `blk.i.nextn.hnorm.weight` | 5120 | F32 | 1 | 64 |
| `blk.i.nextn.shared_head_norm.weight` | 5120 | F32 | 1 | 64 |
| `output.weight` | 5120×248320 | Q6_K | 1 | — |
| `output_norm.weight` | 5120 | F32 | 1 | — |
| `blk.i.post_attention_norm.weight` | 5120 | F32 | 65 | All |
| `blk.i.ssm_a` | 48 | F32 | 48 | Recurrent |
| `blk.i.ssm_alpha.weight` | 5120×48 | Q4_K | 48 | Recurrent |
| `blk.i.ssm_beta.weight` | 5120×48 | Q4_K | 48 | Recurrent |
| `blk.i.ssm_conv1d.weight` | 4×10240 | F32 | 48 | Recurrent |
| `blk.i.ssm_dt.bias` | 48 | F32 | 48 | Recurrent |
| `blk.i.ssm_norm.weight` | 128 | F32 | 48 | Recurrent |
| `blk.i.ssm_out.weight` | 6144×5120 | Q4_K | 48 | Recurrent |
| `token_embd.weight` | 5120×248320 | Q4_K | 1 | — |

### (c) Gemma 4 [H]

```text
GGUF.version UINT32 3
GGUF.tensor_count UINT64 833
GGUF.kv_count UINT64 56
general.architecture STRING gemma4
general.type STRING model
general.name STRING Gemma 4 Ortenzya The Creative Wordsmith 31B It Uncensored Heretic
gemma4.block_count UINT32 60
gemma4.context_length UINT32 262144
gemma4.embedding_length UINT32 5376
gemma4.feed_forward_length UINT32 21504
gemma4.attention.head_count UINT32 32
gemma4.attention.head_count_kv INT32 [16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 4]
gemma4.rope.freq_base FLOAT32 1000000.0
gemma4.rope.freq_base_swa FLOAT32 10000.0
gemma4.attention.layer_norm_rms_epsilon FLOAT32 9.999999974752427e-07
gemma4.attention.key_length UINT32 512
gemma4.attention.value_length UINT32 512
gemma4.final_logit_softcapping FLOAT32 30.0
gemma4.attention.sliding_window UINT32 1024
gemma4.attention.shared_kv_layers UINT32 0
gemma4.embedding_length_per_layer_input UINT32 0
gemma4.attention.sliding_window_pattern BOOL [True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False, True, True, True, True, True, False]
gemma4.attention.key_length_swa UINT32 256
gemma4.attention.value_length_swa UINT32 256
gemma4.rope.dimension_count UINT32 512
gemma4.rope.dimension_count_swa UINT32 256
general.file_type UINT32 15
```

| Name | Shape | Type | Count | i |
|---|---|---|---:|---|
| `blk.i.attn_k.weight` | 5376×2048 | Q4_K | 10 | Global |
| `blk.i.attn_k.weight` | 5376×4096 | Q4_K | 50 | Sliding |
| `blk.i.attn_k_norm.weight` | 256 | F32 | 50 | Sliding |
| `blk.i.attn_k_norm.weight` | 512 | F32 | 10 | Global |
| `blk.i.attn_norm.weight` | 5376 | F32 | 60 | All |
| `blk.i.attn_output.weight` | 8192×5376 | Q4_K | 50 | Sliding |
| `blk.i.attn_output.weight` | 16384×5376 | Q4_K | 10 | Global |
| `blk.i.attn_q.weight` | 5376×8192 | Q4_K | 50 | Sliding |
| `blk.i.attn_q.weight` | 5376×16384 | Q4_K | 10 | Global |
| `blk.i.attn_q_norm.weight` | 256 | F32 | 50 | Sliding |
| `blk.i.attn_q_norm.weight` | 512 | F32 | 10 | Global |
| `blk.i.attn_v.weight` | 5376×4096 | Q4_K | 25 | 7–8,10,12,14–15,18–19,21–22,25–26,28,30,32–33,36–37,39–40,43–44,46,48,50 |
| `blk.i.attn_v.weight` | 5376×4096 | Q6_K | 25 | 0–4,6,9,13,16,20,24,27,31,34,38,42,45,49,51–52,54–58 |
| `blk.i.ffn_down.weight` | 21504×5376 | Q4_K | 30 | 7–8,10–11,13–14,16–17,19–20,22–23,25–26,28–29,31–32,34–35,37–38,40–41,43–44,46–47,49–50 |
| `blk.i.ffn_down.weight` | 21504×5376 | Q6_K | 30 | 0–6,9,12,15,18,21,24,27,30,33,36,39,42,45,48,51–59 |
| `blk.i.ffn_gate.weight` | 5376×21504 | Q4_K | 60 | All |
| `blk.i.ffn_norm.weight` | 5376 | F32 | 60 | All |
| `blk.i.ffn_up.weight` | 5376×21504 | Q4_K | 60 | All |
| `blk.i.layer_output_scale.weight` | 1 | F32 | 60 | All |
| `output_norm.weight` | 5376 | F32 | 1 | — |
| `blk.i.post_attention_norm.weight` | 5376 | F32 | 60 | All |
| `blk.i.post_ffw_norm.weight` | 5376 | F32 | 60 | All |
| `rope_freqs.weight` | 256 | F32 | 1 | — |
| `token_embd.weight` | 5376×262144 | Q6_K | 1 | — |
