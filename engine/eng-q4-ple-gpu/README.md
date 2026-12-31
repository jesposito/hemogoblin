# Qwen4Exp PLE on a GPU session

Allocate `q4_ple_gpu.Work.new(mut s, d, max_tokens, heads)?` once. Pass
16 heads for the real model, 8 for the packed fixture. Allocate
`State.new(mut s, d)?` per sequence. Reuse it across calls and EOS. Call
`state.reset()` before starting a different sequence. Device pointers alias
the session arena, so cloning the struct does not snapshot its contents.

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
  per chunk. Host staging grows by 8 KiB per token plus the IDs.
- `Table.Resident { matrix }` takes an `eng_gpu.Matrix` in GGUF encoding.
  The host uploads 16 u32 IDs, 64 bytes per token, then lookup_rows decodes
  the selected rows on device. The full real bank would cost 11,520,258,048
  bytes. Use Host on the shared card.

Both paths reuse the CPU token window and hashes. Projections, stream gates,
normalization and convolution run on device. The nine-row ring uses 294,912
bytes per sequence at D=2,048. These sizes describe payloads, not timings.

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
