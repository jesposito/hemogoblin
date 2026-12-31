# Qwen3.6 27B target decoder

The source is [llama.cpp 050ee92](https://github.com/ggml-org/llama.cpp/blob/050ee92d04c2e1f639025786dea701c70e7d4204/src/models/qwen35.cpp). This revision supports the file's qwen35 metadata and single NextN block. It is revision B in [the architecture spec](../eng-arch/SPEC.md). The header does not identify a unique llama.cpp revision. In particular, the later Qwen4 reference 4066b9d adds epsilon inside the Q/K length square root for both families. Here qwen35.cpp uses ggml_l2_norm and the CPU implementation floors the length at epsilon.

## Real header

Reading only the descriptors of Qwen3.6-27B-uncensored-heretic-v2-Native-MTP-Preserved.i1-Q4_K_M.gguf gave 58 keys, 866 tensors and a descriptor end at byte 10,999,228. There are 439 Q4_K, 67 Q6_K and 360 F32 tensors. They occupy 16,536,406,016 bytes for the target and 263,313,408 for the draft before alignment. All three formats have CPU and GPU matrix decoders. Width is 5120, vocabulary 248320 and context 262144. No explicit recurrent mask is stored. The interval is 4. Of 65 blocks, 0 through 63 form the target. Blocks 3, 7, …, 63 are full attention, the other 48 recurrent. Block 64 is a separate full-attention draft.

## Target pass

Use the unscaled token_embd row as a single residual stream. There are no hyper-connections, PLE, experts, sparse indexer, loop add-on or sliding window. Each RMS normalization multiplies by the weight as stored after division by sqrt(mean(x²) + 1e-6). The projections have no bias except for the specified time bias.

1. Normalize the current residual x with attn_norm. Feed that vector to the scheduled attention branch below.
2. Form y = x + attention. Normalize y with post_attention_norm. For that normalized input u compute ffn_down(SiLU(ffn_gate(u)) × ffn_up(u)) with width 17408. Add the result to y to obtain the next x.
3. After block 63 apply output_norm. This normalized vector also feeds the draft graph. Project it with the separate Q6_K output.weight. There is no logit cap or output scale.

### Recurrent branch

Project attn_qkv (2048 Q, 2048 K, 6144 V) and separate attn_gate Z, ssm_beta and ssm_alpha. Only raw QKV enters the per-channel four-tap convolution, oldest first. Apply SiLU, then divide Q and K independently per 128-wide head by max(length, 1e-6). Value head h uses Q/K head h modulo 16. For each of 48 value heads apply the following recurrence with independent state per sequence and block.

- Multiply the 128 × 128 matrix S by exp(ssm_a × softplus(alpha + ssm_dt.bias)).
- Form d = sigmoid(beta) × (v − S k), then S = S + d kᵀ.
- Compute S q / sqrt(128), RMS-normalize with the shared ssm_norm, multiply by SiLU(Z) and concatenate heads for ssm_out.

Only the three prior raw rows and matrices persist. Qwen4Exp instead stores combined QKVZ and beta/alpha projections, uses 32 value heads and gates the result with sigmoid.

### Full branch

Project attn_q as 24 consecutive pairs of 256 query values and 256 gate values. Project four independent K and V heads. Apply attn_q_norm and attn_k_norm per head. Apply IMRoPE to the first 64 channels of Q and K, pairing j with j + 32 and leaving the rest untouched. The sections are [11,11,10,0] with base 10000000. Text uses equal temporal, height and width positions. Use the complete causal prefix of rotated keys and raw values. Six contiguous queries share each KV head. Multiply the query-key dot by 1/16 before softmax. Multiply the concatenated result by sigmoid(gate) and apply attn_output. Retain separate K and V histories per full block.

## NextN

The optional draft takes the next token's base embedding normalized with nextn.enorm followed by the target's normalized hidden vector normalized with nextn.hnorm. Concatenate in that order and apply nextn.eh_proj from 10240 to 5120. Run block 64 with the full branch, its own KV cache and the same two residual additions. Apply nextn.shared_head_norm and the base output matrix. The file lacks optional draft-specific embedding and output matrices. Target inference validates these block descriptors and stops before the draft graph.
