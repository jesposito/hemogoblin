# Nano target inference on CPU

Bind a single mapped NemoChonk GGUF. Keep the weights file, architecture and byte view alive while using the model. Each State carries one sequence. The call site needs filesystem and task providers.

```blood
let file = weights.open(path)?
defer { file.close() ?? () }
let a = arch.describe(file.metadata()?, file.tensors())?
let f = nano.File { bytes: file.bytes() }
let m = nano.bind(a, f)?
let st = nano.State.new(m)?
let last = m.eval(mut st, ids, 2)?
let next = m.step(mut st, next_id, 2)?
```

* `eval` appends the supplied IDs and computes only the last row of logits. `prefill` computes every row, flattened in token order. `step` takes one ID. All return raw vocabulary logits. The optional worker count defaults to one.
* `st.len()` counts consumed tokens. Clone the state for an independent continuation. Use `st.reset()?` to clear all GDP history, recurrence and sparse attention caches. Use each state with the model that created it.
* Invalid IDs, empty runs and context overflow fail before consuming any tokens. The model rejects a standalone draft and requires the Nano three-stream schedule, four convolution taps and equal attention key and value widths.
* `nano.File.kernel` selects a quant.Matrix kernel. The default is .Fused. The tests use the ordinary floating activation path. Matrix and bank data stay mapped. The binder decodes small coefficients, norms, convolution weights and biases.

## Computation

The embedding seeds three streams. A branch reads their weighted sum, applies RMSNorm and writes its result using the branch write coefficients and the retention diagonal. Shortcut experts read a separate normalized sum from before the mixer write. The shared expert reads after it. The output head uses its own read and RMSNorm. Dense FFNs use squared positive 16 tanh(x / 16).

Projection products go through forward.apply and the forward.Mat implementation on quant.Matrix. GDP shares forward.silu and forward.dot with Qwen4. The Qwen recurrent cache assumes a square state with one update. Nano has a rectangular state, one decay and three ordered corrections per head, then SiLU gating before per-head RMSNorm. GDP keeps the GGUF update-major K/V/beta and convolution order. Tests convert to Strata's head-major tap order. nanoattn owns the BF16 KV and FP8 indexer cache. nanomoe owns routing, latent experts and the shared expert.

To record expert choices, set `st.routes.on = true` after `nano.State.new(m)?`.
Recording defaults to off. Each expert layer adds a block number and its chosen IDs per token.
Use `st.routes.trace()` for the ordered choices or `st.routes.histogram()` for counts.
Cloning the state copies its trace. Resetting the inference caches leaves the trace intact.

## Forgetting a CPU sequence

Call `st.bytes()` before `st.wipe()` to count the live recurrent matrices,
convolution histories, BF16 keys and values and FP8 index keys. The count
excludes allocation slack, scratch and optional route traces. An empty state
still owns its fixed-size recurrent buffers. Drop the state after wiping
to release those allocations, or reuse it from position zero.

`wipe()` overwrites the live data and clears the sequence's recorded routes.
It also overwrites the current activations and expert choices. Recording
keeps its on/off setting. Call it before dropping or resetting a chat.
Independent forks, earlier exports, caller-owned logits and memory already
released during growth or reset are outside its reach. Learned loading
statistics belong to the service and outlive any single sequence.

## Parity

From the workspace root, after regenerating both synthetic references as described in models/ref-nano and models/ref-nano-quant, run

```sh
export BLOOD_JOBS=2 BLOOD_THREADS=4
export NANO_REF="$PWD/models/ref-nano" NANO_QUANT_REF="$PWD/models/ref-nano-quant"
cd eng-nano
blood check .
blood lint .
blood test . --show-output
blood test . --release --show-output
```

The two environment variables require the corresponding fixtures. Without them the tests try the local models directories and print a skip message for missing references. Tests compare 12 positions to the pinned Strata host oracle at absolute tolerance 1e-5. They cover stream reads and writes, GDP projections, convolution history, state, gating, dense FFN, sparse key selection, shortcut inputs, expert selection and gains, hidden rows and logits. The leaf packages test their own internal taps.

Set NANO_GEOM_REF to models/ref-nano/geom for the optional two-block, full-width test. This runs 12 IDs with .Ordered products and checks all 120 routed IDs and every logit against Strata. The smaller fixtures use .Fused. These package tests cover CPU target inference by token ID. Real-weight smoke tests, chat rendering and GPU execution are separate.

## Using the bound weights

The GPU adapter can consume the same bound `nano.Model`. Keep its GGUF mapping live and check `!m.header_only` before execution. Each `m.blocks[i]` contains the attention connection, a `Mixer` (.Gdp or .Sparse with a dense slot number per kind), and an `Ffn` (.None, .Dense or .Experts). Read the shortcut from the pre-mixer streams before calling `write_streams`. `m.route.eps` is the RMSNorm epsilon. The indexer uses `m.layout.ln_eps`.

* Matrix views expose `bytes()` and `kind()`. An expert branch's `w.up` and `w.down` are folded banks in file order. Look up a named placement in `m.header.placements` and call `p.expert_span(id)` to get an absolute byte offset and length. Out-of-range IDs and non-bank placements return None. This also works on the MXFP4 draft descriptors.
* Use `nano.expert_weights(w)` and `nano.sparse_weights(w)` for the host leaves. The stream and pointwise helpers are `nano.read_streams`, `nano.write_streams`, `nano.rms` and `nano.activate`.
* For GDP let `c = m.layout.shape`, allocate `nano.memory(c)` per sequence and GDP slot, and reuse `nano.scratch(c)` serially. Call `nano.recurrent(w,c,m.route.eps,mut mem,mut scratch,x,mut out,workers)` with one normalized input row and one output row of length `m.embed`. The state is [heads,dv,dk]. History is [c.channels(),3], oldest first.
* For a device keeping embedding and experts on the host, packed core bytes equal `m.header.resident_bytes - m.header.embedding_bytes`. Size workspaces, expanded coefficients, alignment and cache separately. The 40-block target needs 31,653,888 bytes per sequence for F32 GDP state and history plus 9,216 bytes per position for eight packed BF16 KV and FP8 index caches.

## Header inspection

For the two targets and the standalone draft, set `let f = nano.File { bytes: file.bytes(), header_only: true }` before `nano.bind(a,f)?`. The header describes each named absolute span, tier and expert stride. It checks the expected schedule count, storage format, row geometry and bounds without decoding any values. The standalone draft has zero executable main layers. A header-only model rejects State.new and evaluation. Set ARCH_NANO, ARCH_NANO_STOCK and ARCH_NANO_MTP to the corresponding file paths to run the real-header test. See ../eng-arch/NANO.md for budgets.

## DMTP5 companion

`nano.inspect_dmtp5(path)?` uses positional reads and returns owned descriptors. For an existing byte view use `nano.dmtp5(bytes)?`. This reader accepts the six-section Nano profile `strata_v3.1_c1.2`. It bounds compressed and expanded manifest sizes at 64 KiB each and the zstd window at 1 MiB, checks section coverage, validates 31 trunk records and all 512 expert pairs, and indexes the three section-5 codec references. All spans are absolute. Trunk shapes have the outermost dimension first. `adapter_bytes` sums the stored entries. `declared_adapter_bytes` preserves the inconsistent manifest total. Neither reader decodes or authenticates payloads or runs a draft.

The optional NANO_DMTP_METADATA test uses a directory of five small metadata slices, without weight data. For the installed profile the files are `header` (first 16,384 bytes), `manifest` (section 0), `priors` (first 2,048 bytes of section 2), `index` (section 3) and `fixture` (four-byte length plus 593 JSON bytes at section 5). Total 51,797 bytes. See ../eng-arch/NANO.md for the section table. Malformed-input and bounded-read tests also run without these files.
