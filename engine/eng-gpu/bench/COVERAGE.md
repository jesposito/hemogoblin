# Choosing models for a 24 GB GPU comparison

**Start with larger Llama files and the existing Qwen3.6 decoder.**
Include dense Qwen2.5 and Qwen3 for general chat, coding and reasoning.
Count a checkpoint once across quantizations.

This is a compatibility shortlist based on local GGUF headers and the
engine source. Those sources cannot establish a download ranking. Confirm
demand and the exact release before acquiring any additional file. A
derivative counts as the checkpoint actually tested. Its result cannot
stand in for its base model.

## What can run today

The [generic probe](../main.blood) accepts one dense `llama`, `qwen2`,
`qwen3`, `gemma3` or `phi3` file. Its
[packed loader](../driver/packed.blood) binds separate matrices or splits
Phi-3’s fused QKV and gate/up projections, allows a tied output head and reads `rope_freqs.weight` as
per-pair divisors. The [server adapter](../../eng-model/device.blood)
also has three dedicated GPU decoders. A tensor directory that parses
or a model that passes on the CPU need not have a GPU decoder.

### Single-file probe

The figures below use local file sizes and tensor descriptors. Both
arena columns include a 512-token cache and workspace, calculated from
[scratch_bytes](../driver/device.blood) and [group_bytes](../driver/fast.blood).
They exclude the CUDA context, modules and graph allocations.

| Model | File MB | Matrix types in the header | Exact MiB | Fast MiB | Next check |
| --- | ---: | --- | ---: | ---: | --- |
| Llama 3.2 1B Instruct IQ3_M | 657 | IQ3_S, Q4_K, Q6_K | 732 | 691 | Keep the frequency divisor test and time a switch to a larger file. |
| SmolLM2 1.7B Instruct Q4_K_M | 1,056 | Q4_K, Q6_K | 1,277 | 1,162 | Compare longer contexts and record cold load. |
| TinyLlama 1.1B Chat Q4_K_M | 669 | Q4_K, Q6_K | 728 | 690 | Include a second chat prompt and warm reload. |
| SmolLM2 135M Instruct | 92–540 | Q4_0, Q5_K_M, Q4_K_M, Q8_0, F16 and F32 files | 128–555 | 110–537 | Check the first differing logit on Q4_K_M and Q8_0. |
| TinyMistral 248M Q4_K_M | 157 | Q4_K, Q6_K | 216 | 218 | Report fast mode without replay. Its heads are 32 channels wide. |
| Qwen2.5 0.5B Instruct Q2_K | 339 | Q5_0, Q8_0, Q3_K, IQ4_NL | 370 | 353 | Check three separate attention biases. The Q2_K label does not describe the stored matrices. |
| Qwen2.5 0.5B Instruct F16 | 994 | F16 | 995 | 979 | Compare the same prompts with the quantized file. |
| Qwen3 0.6B Q4_K_M | 397 | Q4_K, Q6_K | 525 | 459 | Check per-head gains and the 2,048-channel query projection. |
| Qwen3 0.6B F16 | 1,198 | F16 | 1,290 | 1,224 | Compare both modes with the F16 reference. |

Inspect every tensor. For example, the 135M Q4_K_M file contains 166
Q5_0 tensors and only 16 Q4_K tensors. Its filename alone would give
the wrong starting point for a performance investigation.

### Dedicated decoders and header-only support

| Local model and GGUF architecture | Card budget on the tested layout | What remains |
| --- | --- | --- |
| Qwen3.6 27B Q4_K_M, `qwen35` | The 16.81 GB file mixes Q4_K, Q6_K and F32. The [target-only run](../../eng-q35/README.md#real-gpu-comparison) peaked at 16,642 MiB for 64 target layers on a short prompt. | Reuse the hybrid decoder for a paired CUDA comparison. Recalculate the bound for 512 and 4,096 tokens. Omit the NextN draft on both sides. Check new files for the separate head, F32 parameters and supported projections. |
| Qwen4 35B A3B Q3_K_XL, `qwen4exp` | The [two-shard layout](SWITCH.md#what-fits) keeps an 11.52 GB table on the host. The target and loop weights alone use 18.67 GB on the card when embeddings stay on the host. | Compare the same loop add-on and pass count. Report both the production CPU offload and the best fit at short context. Include the prompt length and actual cache format. |
| NemoChonk Nano 95B A7B Preview IQ3_XXS, `nemochonk` | The 37.01 and 37.21 GB variants have 2.64 and 2.84 GB cores. Each slot across all 28 pools adds 63.95 MB. At 16 slots that is about 3.66 or 3.86 GB before state and scratch. The 32.74 GB expert banks and 1.61 GB embedding stay mapped. | Pair the same target and reference with the same draft policy. Separate cold misses from warm decode. Record pool slots, actual fetches and pinned host budget. Check reference support before counting this row. |
| Gemma 4 31B Q4_K_M, `gemma4` | The 18.69 GB file mixes Q4_K, Q6_K and F32. No runnable cache or workspace estimate exists here. | [Architecture checks](../../eng-arch/arch_tests.blood) cover 60 layers and 833 descriptors. A decoder still needs changing KV and rotary widths, local windows, global layers sharing K with V, and logit capping. Defer this until the simpler families run. |

The [model loader](../../eng-model/model.blood) selects the dedicated
decoders by architecture and file layout. The Qwen3.6 result does not
extend to a dense `qwen3` model, an MoE layout or another NextN scheme
without its own binding check. A standalone Nano draft cannot generate
as a target.

The GPU probe also runs Phi-3.5
Mini Q2_K (1,416 MB, `phi3`) and Gemma 3 270M Q4_K_M (253 MB,
`gemma3`). On the saved CPU prefix both GPU modes agreed with all 32
next-token choices on both files and on Gemma 3 F16. In a separate
free-running comparison with llama.cpp CUDA, Gemma 3 Q4_K_M diverged
at token three (108 versus 107). The [CPU comparison](../../ZOO.md#gemma-3-and-phi-3-on-the-gpu)
shows a near tie. The 0.282341 margin is below the 0.382742 RMS spread. Gemma 3 F16 and Phi-3.5 Q2_K agreed
on all 32 tokens in both modes.

The Qwen3 header gives 128 channels per head despite
1,024 residual channels and 16 heads. Gemma has 256 channels per head
and a 512-token window. Test the window boundary explicitly.

The smaller controls are useful for catching precision and launch
regressions. Keep SmolLM2-135M at several precisions and TinyMistral-248M
out of the public model count. A successful token-ID test also leaves
tokenization and chat templates to check separately. See the
[CPU and tokenizer results](../../ZOO.md).

## Best coverage per change

These are proposed files to inspect, conditional on a matching header.
Use single-file Q4_K_M text weights for the first pass. Sizes below are
**weight estimates** in decimal GB at 0.62 bytes per nominal parameter,
rounded to one decimal. Q4_K itself stores 144 bytes per 256 weights.
The mix of Q6_K, embeddings and other tensors varies by file. Recompute
from its descriptors before promising a fit.

| Order | Candidates | Estimated weights | Remaining work |
| --- | --- | ---: | --- |
| 1 | Llama 3.2 3B Instruct, Llama 3.1 8B Instruct, DeepSeek-R1-Distill-Llama-8B | 1.9, 5.0, 5.0 | Check for the supported `llama` layout, RoPE divisors, tokenizer and template. Run the 512-token memory plan on each file before timing it. |
| 2 | Qwen2.5-Coder and DeepSeek-R1-Distill-Qwen, each at 7B and 14B | 4.3, 8.7 | Verify the three projection biases and supported rotary scaling on each `qwen2` file. |
| 3 | Qwen3 dense 4B, 8B, 14B and 32B | 2.5, 5.0, 8.7, 19.8 | Verify projection widths and Q/K gains on each `qwen3` file. Exclude MoE variants. |
| 4 | Phi-3.5 Mini Instruct | 2.4 | Check both sides of the context boundary on larger files. The driver binds fused projections as row views and selects the RoPE factors by context. |
| 5 | Gemma 3 4B, 12B and 27B text decoder | 2.5, 7.4, 16.7 | Check layer-specific attention masks and RoPE bases, query scaling and any logit cap. Verify the larger header independently of the 270M control. |

The first eight candidates to screen for a public comparison are Llama
3.2 1B and 3B, Llama 3.1 8B, the 8B Llama distill, Qwen2.5-Coder 7B
and 14B, the 7B Qwen distill and Qwen3 8B. Run the existing Qwen3.6
27B as a separate large-model trial in parallel with this work. Use
the public release for a public claim about that release.

For further variants of these families, start from
[engine.config](../../engine/engine.blood) and the existing CPU fixtures.
Keep the [GPU checks](../driver/device.blood), packed binder, probe and
server in step. Test the new operation against intermediate CPU values
and a deliberately wrong control before comparing 32 greedy IDs. Guard
against extra features even on files labelled `llama`, especially sliding
attention, fused projections and unsupported RoPE scaling.

## Card and harness limits

* For an 8 GB card, start with 1–4B and preflight a single 7–8B Q4 file.
  At 12 GB try 14B with a short cache. At 16 GB prefer 14B with more
  context. The measured 27B process already exceeds 16 GiB. At 24 GB
  test 27B, then try 32B Q4 only after checking the actual arena.
  These smaller-card groups are planning targets.
* One [24 GB card measurement](SWITCH.md) left 22.73 GB for the session
  after CUDA setup and a 512 MiB reserve. Always measure free bytes again.
  Use `plan_gguf` per mode or `Model.device_bytes` for the requested
  context, cache format, batch and expert slots. Include any allocations
  outside the arena and check available host RAM for offloaded weights.
* [window.sh](window.sh) checks free memory against the 512-token plan
  for each mode and requires full GPU offload for the reference.
  The exact score buffer has a separate
  limit of 134,217,728 elements. Exact prompts split into
  chunks to stay within it. At 32,768 tokens with 32 heads each chunk has
  at most 128 rows. On Qwen3 4B the 2,177-token check matched the split
  input bit for bit, including a follow-up and a rewind. The whole card
  peaked at 13,718 MiB, including 1,314 MiB already in use.
  Fast fused attention requires 64- or 128-wide heads on Ampere or newer.

## What counts as a result

Use [the rotated comparison](README.md#interleaved-comparisons) for each
eligible file. Record the build and GGUF identifiers, identical input
IDs, cache types, actual offload, prompt length, peak GPU and host memory,
prefill and decode rates, and every differing greedy ID. Discard the
first trial per process and publish all remaining trials and medians,
including losses. Run each comparison in one exclusive session.

Add separate measurements for cold load, warm reload and a switch in
each direction, ending at the first correct token. Include the outgoing
model, cache state, context, retained expert slots and any eviction.
[switch.sh](switch.sh) isolates transfer and region activation costs.
Its byte checks alone cannot establish readiness to answer a prompt.
