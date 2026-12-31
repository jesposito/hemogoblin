# Qwen4Exp PLE on a GPU session

Allocate `q4_ple_gpu.Work.new(mut s, d, max_tokens, heads)?` once. Pass
16 heads for the real model, 8 for the packed fixture. Allocate
`State.new(mut s, d)?` per sequence. Reuse it across calls and EOS. Call
`state.reset()` before starting a different sequence. Device pointers alias
the session arena, so cloning the struct does not snapshot its contents.

To keep a conversation across device eviction, call `state.save(mut s)?`
outside a verification batch. The returned `Saved` owns the token window
and the raw bits of all nine history rows in host memory. A fresh state
exports nine zero-filled rows. Use `state.saved_bytes()` to budget the payload.
Before restoring several layers, check each with `state.validate(saved)?`.
Then call `state.restore(mut s, saved)?` on a new state of the same width.
`saved.same(other)` compares the history in logical order, including signed
zero and NaN payloads. Call `saved.wipe()` when finished. A wiped snapshot
cannot be restored.

Build `Layer` from the CPU hash config, `eng_gpu.Matrix` projections and
resident f32 buffers for the three norms and the four taps per channel.
Call `q4_ple_gpu.apply(mut s, work, layer, mut state, ids, x, mask)?` before
block 1 attention. The optional image mask defaults to empty. The first
`ids.len() * 4 * d` floats of x are modified in place. Keep x disjoint from
all weights. One session owns all device allocations and must be closed
after use. Normal builds use embedded PTX. Run `make ptx` after kernel edits.

## Table placement

- `Table.Host { matrix }` borrows a mapped `quant.Matrix`. Keep the mapping
  open. For the 128-wide IQ4_NL table the 16 gathers decode 16 × 72 = 1,152
  bytes of payload per token. Scattered cold reads can fault whole pages.
  Only the 2,048 floats are uploaded, 8,192 bytes per token in one transfer
  per chunk. For tables of at least 16 MiB, the host requests the rows
  before decoding the first. When the next text token is known, call
  `state.prefetch(config, matrix, token)` before block 0 to overlap disk
  reads with compute. The hint leaves the token window unchanged. A
  missing or incorrect hint falls back to read-ahead during `apply`.
  The state remembers each 4 KiB page requested for this conversation.
  One bit per page costs about 344 KiB on the host for the full table.
  On eight consecutive 512-token batches the median time to look up rows
  and request pages was 1.72 ms with the bitmap and 2.36 ms when clearing
  it before each batch. Repeating the same batch took 0.10 ms.
  A packed row may touch two pages. If either leaves the file cache,
  reading the row can still fault. Reset, restore and wipe clear the bits.
  With more than 16 IDs, duplicate IDs reuse the first decoded row.
  In a 512-token synthetic run this cut
  the cold branch from 762 to 51 ms. Warm runs took 13 to 14 ms.
  Host staging uses 8 KiB per token plus IDs and the row lookup table.
- `Table.Resident { matrix }` takes an `eng_gpu.Matrix` in GGUF encoding.
  The host uploads 16 u32 IDs, 64 bytes per token, then lookup_rows decodes
  the selected rows on device. The full real bank would cost 11,520,258,048
  bytes. Use Host on the shared card.

Both paths reuse the CPU token window and hashes. Projections, stream gates,
normalization and convolution run on device. The nine-row ring uses 294,912
bytes per sequence at D=2,048. These sizes describe payloads, not timings.

## Fast projections

Pass `q4_ple_gpu.apply(mut s, work, layer, mut state, ids, x, [], true)?`
to enable BF16 tensor cores on devices with compute capability 8.0 or higher.
This applies to 512-token calls with 2,048 input channels and either 8,192
or 2,048 output rows. The weights and input must be 16-byte aligned.
The tile rounds activations to BF16 and accumulates in F32. Other shapes
and the default mode keep the original projection. On synthetic weights,
the two products together took 0.87 ms instead of 3.91 ms, with about
0.15% relative L2 error. The tile needs no additional arena storage.

## Tests

Hardware checks need a free card. Check free memory first, then set `QWEN4_REF` to the absolute models/ref-qwen4 path and run
`HEMO_GPU_TEST=1 BLOOD_JOBS=1 BLOOD_NO_VERDICT_CACHE=1 blood test . --release --engine native --show-output`.
Both table modes compare every gathered value and added residual for
plain, loop2 and loop3, prefill and decode. Tests use the small F32 fixture
and the synthetic IQ4_NL/BF16 fixture with the exact float-activation dumps.

## Draft rollback and timings

Call `state.begin_verify(mut s, n)?` before a single n-position apply, then
`state.keep(mut s, kept)?` even when accepting the full batch. The first call
allocates space for one overwritten ring row per candidate on device. Later
calls reuse the journal, growing it if needed. Each retained hash context
stays on the host. `state.snapshot_bytes()` gives the active payload.

For timing, obtain an exclusive slot and set `PLE_TIMING=1` as well as
`HEMO_GPU_TEST=1`. Select the test with `-k "synthetic warm"`. It uses
a 64 MiB session and 4,096 synthetic IQ4_NL rows, D=2,048, BF16 projections
and 16 heads. It measures 31 warm iterations after 5 warm-ups. The phase
medians have synchronization boundaries. The separate full measurement
includes hashing and a single final sync. Phase medians need not sum to it.

## Clearing a conversation

`state.reset()` discards the logical history. To erase its storage too,
stop readers, call `state.wipe(mut s)?` for each sequence and
`work.wipe(mut s)?` for each workspace, then wait once at the model
boundary. This discards any pending verification, clears the host token
window and row list, and queues zero fills for the whole device history,
journal, row ids, embeddings, projections and normalized rows. When the
journal grows, the old allocation is cleared before its handle is dropped.

Weights and the host table stay resident. The session owner clears shared
transfer storage with `s.wipe_transfers()?`. Saved snapshots have a separate
`wipe()`. The layer cannot clear old copies already freed by the host, server
text, logs, swap or file-cache residency. On any wipe or wait error, discard
the session and report failure.
