# Session API

A [Session](driver/session.blood) owns a context, the core kernels, any
external modules and one byte arena. Its operations run in submission
order. Ordinary uploads and downloads are synchronous. The staging API also supports asynchronous submission. Use `s.sync()?` when a launch
must finish without a download. Use a single owner, including in a forked
task. The driver pushes and pops the context on the calling host thread.

Add `Dep { name: "eng_gpu", allow_ffi: true }` and an empty local `ffi: Ffi {}`
to the caller package. Calls that touch the driver need `std.Unsafe` and
`eng_gpu.Driver` and can fail with `eng_gpu.Error`. Suballocation and slicing
can fail with the same error and need no driver access. Close the linear
session exactly once on every path.

## Adapter and capacity

`eng_gpu.new_session(bytes)?` loads the core module. The optional second
argument is `.Index { index: 1 }` or `.Uuid { uuid: "GPU-..." }` with the full
UUID from nvidia-smi. The default is visible index 0. The same optional
selector follows the existing arguments of `upload_gguf`, `upload`, `load`
and `compute`. CUDA visibility settings apply to both forms.

By default the arena must fit the requested byte size. After loading the
context and core module the driver checks `cuMemGetInfo` and leaves 512 MiB
free as headroom. Pass `true` after the adapter in `new_session` or
`session` to shrink the request to that budget. Check `s.capacity()` for
actual bytes. The optional fourth argument overrides the reserve in bytes. A concurrent allocation by another user can still cause the
driver to reject a request. Budget separately for the context, extra
modules and any test-specific GPU limits.

## Resident operations

- `s.alloc_bytes(n)?`, `s.alloc_f32(n)?` and `s.alloc_u32(n)?` return a
  `DevicePtr<T>` aligned to 16 bytes. Lengths are in elements, offsets in
  bytes. `p.slice(first, n)?` returns a checked subslice. `s.used()` counts
  bytes including alignment gaps. All suballocations last until `s.close()?`.
- `s.upload(p.offset(), floats)?` and `s.download(p.offset(), n)?` transfer
  F32. Use the suffixes `_bytes` or `_u32` for the other types. These
  byte-offset interfaces check the whole arena. Use `s.owns(p)` and
  `p.len()` before passing offsets from another component.
- `eng_gpu.matrix(mut s, bytes, kind, rows, k)?` uploads one packed
  [Matrix](driver/matrix.blood). Use the numeric GGML type and one row per
  output, with expert banks folded into rows. `eng_gpu.row_bytes(kind, k)?`
  validates block alignment. Supply the payload without file padding.
- `s.project_matrix(m, x, y, batch)?` computes X times the transpose of W.
  `s.project_rows(kind, w, x, y, first, count, k, batch)?` selects a contiguous
  range of a weight buffer. Inputs and outputs are F32.
- `s.gather_matrix(m, x, y, ids, banks, per_group)?` selects expert banks on
  the device. Each ID generates `m.rows / banks` outputs. Set `per_group`
  for one input per ID or leave it false to reuse the same input.
  `s.lookup_rows(kind, w, ids, y, rows, k)?` returns a decoded row per ID.
  Both return zeros for invalid IDs and use 64-bit bank byte offsets.
- `s.decode_rows(kind, w, y, first, count, k)?` expands a contiguous
  interval to F32 without transferring it to the host.

See [the projection tests](driver/session_tests.blood) and [the routed
tests](driver/iq_tests.blood) for complete examples.

## Native kernels

Compile trusted CUDA code offline with the [Makefile](Makefile) pattern.
Pass a NUL-terminated `std.ffi.CStr` to `s.load_module(ptx)?`. The returned
module belongs to this session. `s.launch(module, name, args, threads)?`
rounds up to blocks of 128 threads. Guard excess threads in the kernel.
Use `p.arg()` for a checked pointer and `eng_gpu.Arg.Value { bits: value }`
for a scalar. Supply up to 64 parameters, each at most eight bytes.
`s.lookup(module, name)?` and `s.dispatch(kernel, args, threads)?` reuse the
lookup and parameter widths. `s.core(name, args, threads)?` calls an entry
point from [block.cu](kernels/block.cu). `eng_gpu.session(ptx, bytes)?` is a
shortcut to load an initial module, accessible as `s.initial()?` or through
`s.enqueue(name, args, threads)?`.

The driver validates argument count, slot widths, session identity and
pointer starts. Caller-provided kernels are native code. Callers remain
responsible for pointer types, alignment, complete ranges, arithmetic
bounds and correct launch geometry. A failure can surface at the next
synchronisation.

## Portability

The core uses PTX 8.5 targeting sm_50, the oldest virtual architecture
in the local CUDA 12.6 toolchain. The small arithmetic module uses PTX 7.1
with the same target. [NVIDIA's PTX compatibility rules](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#ptx-compatibility)
allow JIT for compatible newer targets. The installed driver must support
the card, the PTX version and the requested driver symbols, including
`cuCtxGetId` and `cuFuncGetParamInfo` for Session. Offline assembly does
not establish hardware correctness. Only an RTX 3090 has been exercised
here.

The public matrix shapes, GGML layouts, typed arena offsets, copy and
projection operations can be common to other backends. The current
implementation binds Linux libcuda, the CUDA context stack, stream ordering,
raw PTX, CUDA parameter metadata, warp intrinsics and CUDA launch geometry.
A Vulkan backend would need an adapter, queue, allocation and staging
buffers, SPIR-V pipelines, descriptor bindings, barriers and completion
fences. Metal needs an MTLDevice and command queue, buffers, MSL compute
pipelines, argument binding and command buffer completion. Both would
need equivalent projection, routing, activation and attention kernels
tested against the same CPU rows. Keep native module creation and argument
packing behind the backend boundary. A portable extension would identify
an operation and its buffer and scalar bindings, with a separately compiled
shader per backend. The current native PTX extension cannot run on either.

## Resident sets and replacement

Use one linear Session on a single owner task. A caller can have several
requests in flight and schedule one step at a time. Keep activation and
evaluation together. CUDA calls may occur on different threads over time
because each operation makes its context current and restores the previous
context. Concurrent use of the same Session would race on the active model.

```blood
let bytes = eng_gpu.plan_gguf(file.bytes(), config, capacity)?
let removed = s.reserve(key, bytes, true)?
let model = eng_gpu.resident_gguf(mut s, file.bytes(), config, capacity)?
s.activate(key)?
let ids = model.greedy(mut s, prompt, 32)?
s.drop_model(key)?
```

Reserve before any anonymous allocations. Keys are caller-assigned u64
values. The default third argument is false and a shortage leaves existing
regions intact. With eviction enabled, remove the returned keys from the
caller's registry, even if the subsequent upload fails. Victims come out
in least-recently-activated order until one contiguous gap fits. The driver
does not compact buffers, so fragmentation can cost an extra eviction.
On a failed upload drop the partial region. Dropping a region waits for
earlier GPU work, invalidates its handles and retains the context, modules
and allocation for reuse. Erasure of previous contents is outside this API.

Use `s.capacity()`, `s.reserved()`, `s.contains(key)`, `s.model_bytes(key)`
and `s.used()` for the arena, sum of reservations, membership, size per
key and cursor of the active region. Offsets restart at zero in each region.
Typed pointers carry context and generation. Check `s.owns(p)` before
using a saved offset. A ResidentModel also checks its generation on every
call. Like Device it supports reset, truncate, len, capacity and mode.
`model.eval(mut s, tokens)?` returns the final logits.

## Uploading resident weights

`resident_gguf` copies the packed GGUF payload through two 16 MiB pinned
buffers on blocking CUDA streams. For a model-specific binder such as
Qwen4, reserve a region, call `s.begin_upload(file.bytes())?`, call the
binder with the same immutable mapping and finish with
`s.finish_upload(file.bytes())?`. Keep the mapping alive throughout. The
binder can allocate scratch and look up kernels while the batch is open.
Calls to `upload_bytes` with slices inside the mapping record file ranges.
Uploads from other mappings and converted vectors proceed immediately.
Use disjoint destinations. The driver sorts pending spans in file order,
joins adjacent source and destination ranges, requests readahead and
waits once per buffer reuse. Allocation failure falls back to pageable
copies. Compute and readback remain disabled until completion.

For direct I/O use `s.upload_plan(file.bytes())?` in place of finish.
It consumes the batch and returns sorted UploadSpan values with
`file_offset`, `dst_offset` and `len` in bytes. The caller must upload
every span before launching and discard the region on failure.
[The switch benchmark](bench/switch/send.blood.in) shows how the
[host loader](../eng-load) feeds an independent pinned ring.

1. Call `s.prepare_staging(slots, slot_bytes)?` once, with whole 4096-byte
   pages. The session owns these pages until close.
2. Get each page-aligned host address with `s.staging_address(i)?`.
   Readers on other threads may write only within that slot. This raw
   address requires the caller to uphold its lifetime and size.
3. After a read finishes, call
   `s.upload_staged(i, src_offset, dst_offset, len)?` for each piece.
   The source offset is relative to the slot, the destination relative to
   the active region. Use disjoint destinations across streams.
4. Recycle only when `s.staging_idle(i)?` returns true or after a new
   `s.staging_address(i)?` waits for the slot. On failure discard the
   affected chunk without recycling. Join all readers before closing.
   Call `s.sync()?` before handing over the fully populated region.

## Expert cache

`eng_gpu.expert_pool(mut s, experts, slots, ff, latent, up_kind, down_kind)?`
allocates one block's packed up and down banks. An optional final gate kind
adds a third bank. Budget each bank as
`slots * rows_per_expert * row_bytes(kind, k)?`, plus the table of
`4 * experts` bytes and alignment padding. Reserve enough slots for all
distinct experts in one round. The caller splits longer routes into rounds.

Call `p.touch(ids)` once per round. For each missing `p.slot(id)`, select
`i = p.coldest()`, note the previous occupant with `p.held(i)`, then
call `p.load(mut s, i, id, up, down)?` with the exact packed byte slices
and optional gate. Empty slots come first. The replacement policy protects
the current round's hits and newly loaded experts with a common timestamp.
On a failed transfer the old mapping stays invalid. Use the resolved slot
numbers as device bank IDs, or refresh `p.device_table(mut s)?` after
loads for a device-side lookup. Missing entries equal `eng_gpu.MISS`.
The caller counts routed IDs. The pool tracks fetches and evictions.

## Shrinking a reservation

After uploading the model and allocating all persistent state, call
`let bytes = s.trim()?`. This synchronises the active region and reduces
its size to the suballocation cursor. Addresses and generations stay
valid. The released tail becomes available for other reservations. Use
this only when every retained buffer was allocated through the session.
A raw offset upload does not advance the cursor. Trimming an empty or
anonymous region fails.

## Decoding several models together

For exact-mode ResidentModel values, prefill each sequence separately
and keep the last predicted token. Reserve a separate, small region for
the group. The region contains the device pointer table, token positions
and output IDs. The group region must be active when calling greedy.

```blood
let bytes = eng_gpu.decode_group_bytes(models, 31)?
let removed = s.reserve(group_key, bytes)?
let group = eng_gpu.decode_group(mut s, models, 31)?
let ids = group.greedy(mut s, mut models, seeds, 31)?
```

Provide one seed ID per model. The result is step-major, so index
`step * models.len() + i` is model i's prediction at that step. Each
cache advances by the prediction count. For streaming, request one
step. The driver checks session, model order, live generations,
positions, vocabulary and capacity before dispatch. Dropping any member
invalidates the group. Rebuild it when membership changes.

The second grid dimension selects each model. Each layer issues one
launch per operation for the whole group. Models with fewer layers
skip the extra launches and row guards mask unequal widths. Models
have independent weights, vocabularies, prompts and positions. The
same F32 device functions serve both grouped and solo decode. Results
and [the timing method](bench/SWITCH.md) cover the nine-model run.

## Prewarming expert slots

Call `p.prewarm(mut s, ids, up, down, gate)?` once per block with complete
mapped banks. Omit the last argument for a block with no gate bank.
Duplicate and resident IDs take no new slots. Each bank goes through
the mapped upload ring in file order. If any selected expert cannot
fit or any bank fails to upload, the existing residents stay valid
and no new mapping is published.

For an external direct reader, call `p.admit(mut s, expert)?` to reserve
one empty slot. Its destination offsets are `p.destination(slot, role)?`.
Roles 0, 1 and 2 mean up, down and gate. Each offset is local to the
active model. Enqueue all the ranges and wait for the final transfer
before calling `p.commit(mut s, slot)?`. Commit trusts the caller to
have written exactly one full expert for every bank. On failure, drain
all outstanding transfers, then `p.cancel(slot)?` for each reservation.
Retire the session if the drain fails. Report the same outcome to
the staging tracker with `landed` or `failed`.

Pending experts return no slot from a lookup. Ordinary loads cannot
overwrite pending slots. If every slot is pending, `coldest()` returns
the out-of-range index `p.slots`. Complete or cancel a reservation
before loading more experts.

## Measuring a cold miss

Use `s.profile(true)` and subtract two snapshots from `s.stats()`.
The counters are cumulative. The instrumented fetch copies the source
bytes into pinned host memory, then synchronously copies them to the
card. `host_ns` includes first-touch page faults and the host copy.
`device_ns` includes the blocking CUDA copy. Profiling serialises the two
steps. Use `s.profile(false)` for throughput measurements. `fetches`
counts completed expert loads, and `bytes` sums the actual bank sizes
for those loads. Count prewarming separately.
