"""Writes one small random F32 model and llama.cpp's logits for it: NAME.gguf and NAME.f32.

rope_fixture.py NAME PROBE, NAME one of phi3_short, phi3_long, llama_freqs,
llama_linear, llama_linear_old. PROBE is the CPU
binary built from models/zoo/ref/probe.cpp (context 256). The Phi-style files hold query, key
and value in one tensor, gate and up in one tensor, short and long RoPE factors and an attention
factor; "short" and "long" put the original context length on either side of 256. The LLaMA-style
file has rope_freqs.weight, as Llama 3 files do. The linear ones have a factor and no scaling type:
llama_linear under today's key and no rope_freqs.weight, llama_linear_old under the older key and with it.
"""
from pathlib import Path
import subprocess
import sys
import numpy as np
import gguf

name, probe = sys.argv[1], sys.argv[2]
phi = name.startswith("phi3")
arch = "phi3" if phi else "llama"
rng = np.random.default_rng({"phi3_short": 311, "phi3_long": 312, "llama_freqs": 313, "llama_linear": 314, "llama_linear_old": 315}[name])
d, h, ff, vocab, layers = 32, 4, 48, 32, 2
hd = d // h
path = Path(name + ".gguf")
w = gguf.GGUFWriter(path, arch)
w.add_name(name)
w.add_tokenizer_model("none")
w.add_vocab_size(vocab)
w.add_context_length(256)
w.add_embedding_length(d)
w.add_block_count(layers)
w.add_feed_forward_length(ff)
w.add_head_count(h)
w.add_head_count_kv(h)
w.add_layer_norm_rms_eps(1e-5)
w.add_rope_freq_base(10000.0)
w.add_rope_dimension_count(hd)
if phi:
    w.add_uint32("phi3.rope.scaling.original_context_length", 512 if name == "phi3_short" else 128)
    w.add_float32("phi3.rope.scaling.attn_factor", 1.19)
if name == "llama_linear":
    w.add_float32("llama.rope.scaling.factor", 4.0)
if name == "llama_linear_old":
    w.add_float32("llama.rope.scale_linear", 2.5)


def tensor(tensor_name, *shape):
    if len(shape) == 1:
        t = rng.uniform(0.5, 1.25, shape)
    else:
        t = rng.normal(0, 0.42 / np.sqrt(shape[-1]), shape)
    w.add_tensor(tensor_name + ".weight", t.astype("<f4"))


tensor("token_embd", vocab, d)
tensor("output_norm", d)
tensor("output", vocab, d)
if phi:
    w.add_tensor("rope_factors_short.weight", np.linspace(1.0, 2.8, hd // 2).astype("<f4"))
    w.add_tensor("rope_factors_long.weight", np.linspace(1.1, 60.0, hd // 2).astype("<f4"))
elif name != "llama_linear":
    w.add_tensor("rope_freqs.weight", np.linspace(1.0, 32.0, hd // 2).astype("<f4"))
for i in range(layers):
    p = f"blk.{i}."
    tensor(p + "attn_norm", d)
    if phi:
        tensor(p + "attn_qkv", 3 * d, d)
    else:
        tensor(p + "attn_q", d, d)
        tensor(p + "attn_k", d, d)
        tensor(p + "attn_v", d, d)
    tensor(p + "attn_output", d, d)
    tensor(p + "ffn_norm", d)
    if phi:
        tensor(p + "ffn_up", 2 * ff, d)
    else:
        tensor(p + "ffn_gate", ff, d)
        tensor(p + "ffn_up", ff, d)
    tensor(p + "ffn_down", d, ff)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
tokens = [1, 7, 19, 4, 8, 13, 3, 27, 13, 25, 1, 29]
out = Path(name + ".f32")
subprocess.run([probe, path, out, *map(str, tokens)], check=True)
rows = np.fromfile(out, "<f4").reshape(len(tokens), vocab)
assert np.isfinite(rows).all()
print(name, rows.argmax(axis=1))
