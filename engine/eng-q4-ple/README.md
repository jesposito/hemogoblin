# Qwen4Exp block 1 PLE

Call `q4_ple.apply(layer, table, mut state, ids, mut residual)?` before the
block 1 attention mixer. Provide `std.tasks.Tasks`. The optional last arguments
are a boolean embedding mask and a worker count (default one, capped at four).
For text, omit the mask or pass `[]`. An embedding position still needs a
placeholder ID. Its mask bit selects the configured image ID.

Use one `q4_ple.State.new()` per contiguous sequence. Keep it across calls,
including EOS. It holds two token IDs and a nine-row ring separate from
recurrent attention. Start a new state when starting a different sequence.
Each call modifies the contiguous residual in token, stream, channel order.
A failed gather leaves the input and state unchanged.

`q4_ple.Layer<M>` takes key and value projections through `forward.Mat`.
Use a mapped matrix for each projection or `forward.Dense` with D inputs.
The three norms and convolution borrow flat f32 slices in GGUF order.
Pass the block's
`ple_key`, `ple_value`, `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` and
`ple_conv1d` as the fields with that prefix removed. Set its `config` from
the PLE EOS and image IDs, layer multipliers, head offsets, head vocab sizes
and RMS epsilon. This path assumes four streams, four taps and an unscaled
table. The offset count H is even. The first H/2 heads use bigrams and the
rest use trigrams. Each row has D/H elements for stream width D. The real
model uses H=16 and the packed fixture uses H=8. For row IDs alone, use
`q4_ple.Context.new()` then `context.rows(config, id, mut rows, embedding)?`
with H output slots.

Keep the mapped table open. An adapter around `quant.Matrix` needs one method.

```blood
@derive(Copy)
pub struct Table { matrix: quant.Matrix }

impl q4_ple.RowReader for Table {
    fn read_row(table: Table, index: u64, mut out: [f32]) fails { q4_ple.Error } {
        table.matrix.row(index, mut out) catch { _ => fail .Row { index } }
    }
}
```

## Source details

At llama.cpp 4066b9d, `src/models/qwen4exp.cpp` lines 110–120 and
`llm_graph_input_qwen4exp_ple::set_input` use EOS for an absent or zero
image ID. `src/llama-kv-cache.cpp` lines 1197–1205 store that same ID
for later lookups. The header in the SPEC has a nonzero image ID.
The loader also requires each head's offset plus size to fit signed
32 bits, despite the unsigned 64-bit metadata. EOS cuts only the
predecessor window. The convolution keeps the previous normalized rows.

## Checks

Run these in eng-q4-ple with Blood 0.0.28 and the fabricated fixture
described in `../models/ref-qwen4/README.md`. NumPy and the fixture's
gguf-py are only used by the independent float64 test.

```sh
export QWEN4_REF="$(cd ../models/ref-qwen4 && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOOD_JOBS=3
export PLE_NUMPY="$(mktemp)"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$QWEN4_REF/llama.cpp/gguf-py" \
    python3 oracle.py "$QWEN4_REF" --out "$PLE_NUMPY"
blood check .
blood lint .
BLOOD_NO_VERDICT_CACHE=1 blood test . --show-output
rm "$PLE_NUMPY"
unset PLE_NUMPY
```

The reference test runs automatically if the local tiny model is present.
An explicit `QWEN4_REF` makes missing fixture files an error. It checks
every row index and gathered float exactly, and every output against
llama.cpp within 1e-4 in plain, loop2 and loop3 prefill and decode.
PLE precedes the repeated blocks, so all modes use the same prefill
reference from NumPy when `PLE_NUMPY` is set.

Set `PLE_WEIGHTS` to `models/ref-qwen4/quant/tiny.gguf` and `QWEN4_REF`
to `models/ref-qwen4/exact` (absolute paths) for the packed weights with
float activations. The quantized llama.cpp graph rounds BF16 inputs too.
