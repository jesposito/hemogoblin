"""Generate one synthetic model and its llama.cpp logits."""
from pathlib import Path
import argparse
import subprocess
import numpy as np
import gguf

parser = argparse.ArgumentParser()
parser.add_argument('family', choices=['qwen3','gemma3'])
parser.add_argument('probe', type=Path, help='CPU binary built from models/zoo/ref/probe.cpp')
args = parser.parse_args()
arch = args.family
gemma = arch == "gemma3"
rng = np.random.default_rng(205 if gemma else 203)
d, h, k, hd, ff, vocab = 16, 4, 2, 8, 32, 32
layers = 6 if gemma else 2
path = Path(arch + ".gguf")
w = gguf.GGUFWriter(path,arch)
w.add_name("Two query heads per KV head")
w.add_tokenizer_model("none")
w.add_vocab_size(vocab)
w.add_context_length(256)
w.add_embedding_length(d)
w.add_block_count(layers)
w.add_feed_forward_length(ff)
w.add_head_count(h)
w.add_head_count_kv(k)
w.add_key_length(hd)
w.add_value_length(hd)
w.add_layer_norm_rms_eps(1e-6)
w.add_rope_freq_base(1000000.)
if gemma:
    w.add_uint32(arch+".attention.sliding_window",3)
    w.add_float32(arch+".rope.freq_base_swa",500.)
    w.add_float32(arch+".final_logit_softcapping",1.5)

def tensor(name, *shape):
    if len(shape)==1:
        t = rng.uniform(.5,1.25,shape)
    else:
        t = rng.normal(0,.42/np.sqrt(shape[-1]),shape)
    w.add_tensor(name+".weight",t.astype("<f4"))

tensor("token_embd",vocab,d)
tensor("output_norm",d)
for i in range(layers):
    p = f"blk.{i}."
    tensor(p+"attn_norm",d)
    tensor(p+"attn_q",h*hd,d)
    tensor(p+"attn_k",k*hd,d)
    tensor(p+"attn_v",k*hd,d)
    tensor(p+"attn_q_norm",hd)
    tensor(p+"attn_k_norm",hd)
    tensor(p+"attn_output",d,h*hd)
    tensor(p+"ffn_norm",d)
    tensor(p+"ffn_gate",ff,d)
    tensor(p+"ffn_up",ff,d)
    tensor(p+"ffn_down",d,ff)
    if gemma:
        tensor(p+"post_attention_norm",d)
        tensor(p+"post_ffw_norm",d)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
tokens = [1,7,19,4,8,13,3,27,13,25,1,29]
out = Path(arch+".f32")
subprocess.run([args.probe,path,out,*map(str,tokens)],check=True)
rows = np.fromfile(out,"<f4").reshape(len(tokens),vocab)
assert np.isfinite(rows).all()
print(arch,rows.argmax(axis=1))
