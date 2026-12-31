# safetensors

Single-file, CPU-only reader for Blood 0.0.28. It uses the standard library
to memory-map the file and parse its [safetensors header](https://github.com/safetensors/safetensors#format).
No runtime packages or Python installation are required.

```blood
let model = safetensors.open(path)?
defer { model.close() ?? () }
let config = model.metadata()?
let table = model.tensors()
let embedding = model.tensor("model.embed_tokens.weight")?
let row = model.rows(embedding.name, token_id, 1)?
let norm = model.values("model.norm.weight")?
```

- `open(path)` and `model.metadata()` need `std.sys.Fs` and can fail with
  `std.sys.IoError` or `safetensors.Error`. Keep the file unchanged until
  `model.close()` consumes the mapping. The example ignores unmap errors
  (`std.os.Errno`).
- `model.tensors()` borrows the table in payload order. `model.tensor(name)?`
  borrows a descriptor with `name`, `dtype`, `n_dims`, `dims`, absolute
  `offset` and `byte_len`. The axis order matches `weights`. A stored
  shape of `[49152,576]` has `n_dims == 2` and `dims == [576,49152,1,1]`.
  Higher ranks retain every axis.
- `model.values(name)?` returns an owned flat `Vec<f32>`. The file must use
  F32, F16, BF16, I8, U8, I32 or I64. `model.rows(name, first, count)?`
  decodes only that zero-based range of rows. The innermost axis is contiguous.
  Higher axes flatten in file order. A scalar or vector has one row.
- `values_i8`, `values_u8`, `values_i32` and `values_i64` take a tensor name,
  check the stored type and return the corresponding owned integer vector.
  Use these to avoid rounding large integers through f32.
- The header limit is 100,000,000 bytes. Duplicate names, invalid byte counts,
  arithmetic overflow, gaps, overlaps and trailing payload bytes fail at open.

## Config

`model.metadata()?` reads the sibling `config.json` on demand, with a 16 MiB
limit. Tensor reads work without that file. The returned `safetensors.Metadata`
uses the field names and types of `weights.Metadata` and adds `vocab_size`.

| Hugging Face key | Metadata field | Type |
| --- | --- | --- |
| model_type | architecture | str |
| num_hidden_layers | block_count | u32 |
| hidden_size | embedding_length | u32 |
| num_attention_heads | head_count | u32 |
| num_key_value_heads | head_count_kv | u32, defaults to head_count |
| max_position_embeddings | context_length | u32 |
| intermediate_size | feed_forward_length | Option&lt;u32&gt; |
| vocab_size | vocab_size | Option&lt;u32&gt; |
| head_dim | key_length, value_length | Option&lt;u32&gt; |
| rotary_dim | rope_dimension_count | Option&lt;u32&gt; |
| rms_norm_eps | layer_norm_rms_epsilon | Option&lt;f32&gt; |
| layer_norm_eps | layer_norm_epsilon | Option&lt;f32&gt; |
| rope_theta | rope_freq_base | Option&lt;f32&gt; |
| rope_scaling.rope_type or rope_scaling.type | rope_scaling_type | Option&lt;str&gt; |
| rope_scaling.factor | rope_scaling_factor | Option&lt;f32&gt; |
| rope_scaling.original_max_position_embeddings | rope_original_context_length | Option&lt;u32&gt; |

## Reproducing the comparisons

Run `blood check`, `blood lint` and `blood test` here. In-memory tests are
self-contained. With the public [SmolLM2-135M-Instruct model and config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)
in `../models/SmolLM2-135M-Instruct/`, the reference test also checks the
config and SHA-256 digests of five complete tensors and one embedding row
against NumPy. It uses the original Hugging Face names and layout.

For element-by-element checks, run the following from this directory with
NumPy and llama.cpp's gguf-py (tested with commit `050ee92d0`). It uses
`../models/SmolLM2-135M-Instruct-{F32,Q8_0}.gguf`. The selected matrices
need no query/key permutation. NumPy comparisons are bitwise. F32 and Q8_0
comparisons allow the measured conversion and quantization differences.
Setting `SAFETENSORS_DUMPS` makes missing reference files a test failure.

```sh
mkdir -p build
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HOME/llm/llama.cpp/gguf-py" python3 - <<'PY'
import json, hashlib
from pathlib import Path
import numpy as np
import gguf

base = Path("../models")
model = base / "SmolLM2-135M-Instruct/model.safetensors"
with model.open("rb") as f:
    n = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(n))
cases = {
    "model.layers.0.input_layernorm.weight": "blk.0.attn_norm.weight",
    "model.layers.0.mlp.down_proj.weight": "blk.0.ffn_down.weight",
    "model.layers.7.self_attn.v_proj.weight": "blk.7.attn_v.weight",
    "model.layers.29.mlp.gate_proj.weight": "blk.29.ffn_gate.weight",
    "model.norm.weight": "output_norm.weight",
}
def bf16(name):
    h = header[name]
    assert h["dtype"] == "BF16"
    return np.memmap(model, "<u2", "r", 8+n+h["data_offsets"][0], tuple(h["shape"]))
def floats(a):
    return (a.astype("<u4") << 16).view("<f4")
emb = floats(bf16("model.embed_tokens.weight")[123])
print("embedding", hashlib.sha256(emb.tobytes()).hexdigest())
for name, target in cases.items():
    a = floats(bf16(name))
    print(name, a.shape, hashlib.sha256(a.tobytes()).hexdigest())
    a.tofile(f"build/{target}.numpy")
for variant in ("F32", "Q8_0"):
    tensors = {t.name: t for t in gguf.GGUFReader(base / f"SmolLM2-135M-Instruct-{variant}.gguf").tensors}
    for name, target in cases.items():
        a = floats(bf16(name))
        t = tensors[target]
        b = gguf.dequantize(t.data, t.tensor_type).astype("<f4")
        assert a.shape == b.shape
        print(variant, target, t.tensor_type.name, np.max(np.abs(a-b)), np.mean(np.abs(a-b)))
        b.tofile(f"build/{target}.{variant}")
PY
BLOOD_JOBS=4 BLOOD_NO_VERDICT_CACHE=1 SAFETENSORS_DUMPS="$PWD/build" blood test --release --show-output
```
