# weights

Blood 0.0.28 library for reading little-endian GGUF v2 and v3 files on CPU.
It uses Blood’s `gguf` package for strict header, metadata and tensor layout
validation. The only capability needed by the library is `std.sys.Fs`.

```blood
let model = weights.open(path)?
defer { model.close() ?? () }
let config = model.metadata()?
let table = model.tensors()
let descriptor = model.tensor("token_embd.weight")?
let embedding = model.rows("token_embd.weight", token_id, 1)?
let norm = model.values("blk.0.attn_norm.weight")?
```

`open` can fail with `std.sys.IoError` or `weights.Error`. It maps the file
read-only and builds a descriptor table. Keep the file unchanged until
`close` consumes the model. The example discards any `std.os.Errno` from
unmapping. The table, individual descriptors and `model.bytes()` borrow the
mapping or its owner. Decoded vectors and metadata outlive it.

- `tensors()` returns `[weights.Tensor]` in file order. `tensor(name)?` borrows
  one descriptor. Each includes the name, numeric GGML `elem_type`, `n_dims`,
  `dims: [u64; 4]`, absolute byte `offset` and unpadded `byte_len`.
- `values(name)?` allocates one flat `Vec<f32>`. `rows(name, first, count)?`
  allocates only the requested rows. Row indices and counts are `u64`.
  Dimension zero is contiguous. Higher dimensions flatten with dimension one
  varying fastest. An empty range at the end is valid.
- F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K decode
  directly from the mapping. Other layouts known to `gguf` can be listed.
  Reading their values fails with `UnsupportedType`.
- `metadata()?` returns `weights.Metadata` for transformer settings.
  It requires `general.architecture` and the architecture’s block count, head
  count, embedding length and context length. KV heads default to query heads.
  Key, value and feed-forward lengths, RoPE parameters and both norm epsilons
  are optional. RoPE scaling accepts the older `rope.scale_linear` key.
  A missing required key or invalid type reports `MetadataKey`. Per-layer
  KV heads are in `head_count_kv_by_layer`, with layer zero in `head_count_kv`.
  The reader also exposes recurrent and sliding schedules, SSM, expert,
  indexer, hyper-connection, PLE and NextN settings. See `eng-arch/SPEC.md`
  for the decoder keys. The tensor API works independently.
- `split()?` returns an optional `weights.Split` with zero-based `no`, shard
  `count` and total `tensor_count`, even on shards without architecture keys.
- `loop_settings()?` reads Qwen4 add-on metadata into `weights.Loop` with
  `start`, exclusive `end`, `count` and optional `cd_omega` without reading data.

## Reference tests

Run `blood check`, `blood lint` and `blood test` from this directory.
The small tests use in-memory files and deterministic blocks. The integration
test checks complete tensor digests for each available SmolLM2 file under
`../models`. Set `WEIGHTS_MODELS` to require all five files.

For a direct element-by-element comparison, use the public
[bartowski SmolLM2-135M-Instruct GGUFs](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)
named `SmolLM2-135M-Instruct-{Q4_K_M,Q4_0,Q5_K_M,Q8_0,f16}.gguf`.
The following command uses llama.cpp’s Python gguf package only to produce
test data. The reference version was `050ee92d0`. Blood checks absolute error
at most `1e-6` and the SHA-256 digest of every resulting little-endian f32
vector against the original reference.

```sh
export WEIGHTS_MODELS="$PWD/../models" WEIGHTS_DUMPS="$PWD/build"
mkdir -p "$WEIGHTS_DUMPS"
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HOME/llm/llama.cpp/gguf-py" python3 - <<'PY'
import os
from pathlib import Path
import gguf

down = "blk.0.ffn_down.weight"
gate = "blk.0.ffn_gate.weight"
later = "blk.11.ffn_down.weight"
cases = {
    "Q4_K_M": ["blk.0.attn_norm.weight", down, gate, "blk.0.attn_v.weight", later],
    "Q4_0": [gate], "Q5_K_M": [later], "Q8_0": [down], "f16": [down],
}
for variant, names in cases.items():
    path = Path(os.environ["WEIGHTS_MODELS"]) / f"SmolLM2-135M-Instruct-{variant}.gguf"
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    for name in names:
        t = tensors[name]
        values = gguf.dequantize(t.data, t.tensor_type).astype("<f4")
        values.tofile(Path(os.environ["WEIGHTS_DUMPS"]) / f"{variant}-{name}.f32")
PY
BLOOD_JOBS=4 BLOOD_NO_VERDICT_CACHE=1 blood test --release --show-output
```
