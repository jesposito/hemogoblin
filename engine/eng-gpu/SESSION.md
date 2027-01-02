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

Call `eng_gpu.usable_memory(adapter, headroom)?` before choosing a context
length. It uses the same defaults as `new_session`, loads the core module
in a temporary context and returns the fitted budget in bytes, rounded down
to a multiple of four. It fails if fewer than four bytes remain. It closes
the context without allocating an arena. Treat the result as a snapshot
and check `s.capacity()` again when the session opens.

## Resident operations

- `s.alloc_bytes(n)?`, `s.alloc_f32(n)?` and `s.alloc_u32(n)?` return a
  `DevicePtr<T>` aligned to 16 bytes. Lengths are in elements, offsets in
  bytes. `p.slice(first, n)?` returns a checked subslice. `s.used()` counts
  bytes including alignment gaps. All suballocations last until `s.close()?`.
- `s.upload(p.offset(), floats)?` and `s.download(p.offset(), n)?` transfer
  F32. Use the suffixes `_bytes` or `_u32` for the other types. These
  byte-offset interfaces check the whole arena. Use `s.owns(p)` and
  `p.len()` before passing offsets from another component.
  Use `s.download_bytes_into(offset, mut bytes)?` to fill a caller-owned
  byte slice directly. Clear or discard that slice on a driver error.
- `eng_gpu.matrix(mut s, bytes, kind, rows, k)?` uploads one packed
  [Matrix](driver/matrix.blood). Use the numeric GGML type and one row per
  output, with expert banks folded into rows. `eng_gpu.row_bytes(kind, k)?`
  validates block alignment. Supply the payload without file padding.
- `s.project_matrix(m, x, y, batch)?` computes X times the transpose of W.
  `s.project_rows(kind, w, x, y, first, count, k, batch)?` selects a contiguous
  range of a weight buffer. Inputs and outputs are F32.
  For one input, supported packed formats with a multiple of 256 columns
  use two groups of 16 lanes per warp. Q4_K, for example, applies scales
  and minima after each group sum. Reordering changes the last bits.
  The batched path can use another reduction to improve throughput.
  Use `s.batched_rows` with `.Warp` or `s.project_many` for the original
  reduction order. To compare complete models, rebuild the reference
  module with `make ptx REFERENCE_DOT=1` and restore it with `make ptx`.
- `s.vector_rows(m, x, y, batch)?` uses the single-vector reduction for
  every input, including a batch. Use this when a step must match its
  batch row bit for bit. Two or more inputs share the decoded weights in groups
  of two, three or four for the k-quant, i-quant, Q8_0 and BF16 types at widths that are
  multiples of 256, with the same bits. From five inputs on, BF16 goes in groups of up to eight. The input must start at a 16-byte boundary.
  Session allocations meet this requirement. Slice at multiples of four floats.
- `s.vector_many(matrices, x, y)?` takes the same aligned input through
  one to five matrices of equal width. It writes contiguous rows in
  matrix order. Each result uses the reduction from `s.vector_rows`.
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
and allocation for reuse. Use `s.drop_model_wiped(key)?` to erase the
region before releasing it. Clear shared transfer buffers separately.

Use `s.capacity()`, `s.reserved()`, `s.contains(key)`, `s.model_bytes(key)`
and `s.used()` for the arena, sum of reservations, membership, size per
key and cursor of the active region. Offsets restart at zero in each region.
Typed pointers carry context and generation. Check `s.owns(p)` before
using a saved offset. A ResidentModel also checks its generation on every
call. Like Device it supports reset, truncate, len, capacity and mode.
`model.eval(mut s, tokens)?` returns the final logits.

### Lending part of an idle region

Only lend bytes the owner can restore. The caller chooses a reloadable
range of weights and saves any gaps. Exclude live state and scratch
buffers whose contents cannot be reconstructed.

1. Finish any staged upload or gather. Call `s.mark_lent(owner, offset, len)?`
   with a 16-byte aligned offset relative to the owner and a nonempty
   range within its used bytes. This waits for earlier work and immediately
   blocks computation on the owner, even when it was already selected.
   Trying to activate the owner leaves the current selection unchanged.
2. Call `s.reserve_lent(owner, borrower, bytes)?` to select a new region
   starting at that offset. The borrower has its own generation. Its size
   cannot exceed the loan. The pool counts the shared bytes once and
   protects both models from automatic eviction.
3. Drop the borrower on every exit, including upload failure. Then call
   `s.activate_return(owner)?` to select the owner for transfers. Restore
   all spans and gaps, wait for the uploads and check `Lease.require()`
   before calling `s.finish_return(owner)?`. The driver can check transfer
   completion. Only the caller knows whether all the original bytes are
   back. The owner keeps its generation and becomes runnable again.

If restoration fails, leave the owner blocked. Retry the restore or call
`mark_lent` again with the same range to lend it again. Explicitly dropping
the owner leaves a live borrower as an independent region. A wiped drop
preserves the borrower's bytes.

For a packed resident model, `model.payload()` returns the file offset,
region-relative destination and byte length of the GGUF tensor data.
It excludes rotation tables, the attention cache and temporary buffers.

To forget a chat while the owner is blocked, call
`s.activate_wipe(owner)?` and then `model.forget(mut s)?`. This selection
allows wipes outside the entire lent range and waits for completion.
Allocations, launches, uploads and downloads stay blocked. Select the
borrower again before using it. To restore the owner after the borrower
leaves, start with `activate_return` even if a previous restore had begun.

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

### Batch missing experts

For a pool with up and down banks, call `p.touch(ids)` once for the
whole round. Split the missing IDs into groups of at most 1024 pairs
and at most `eng_gpu.MISS_BYTES` bytes. Both strides must be multiples
of four bytes. Keep each round within the number of available slots.

1. Call `let batch = p.begin_misses(mut s, ids)?`. The returned
   `batch.experts()` omits duplicate and resident IDs. It preserves
   the order of first occurrence.
2. Fill the pinned buffer at `batch.address()` in that order. For each
   expert write its up bytes followed immediately by its down bytes.
   The address is valid only during this gather. Join all writers before
   finishing, cancelling or closing the session. Keep the pool and session
   idle until the writers return.
3. Call `p.finish_misses(mut s, batch)?` for one synchronous transfer
   and an ordered scatter. On a host failure use
   `p.cancel_misses(mut s, batch)?` instead. Cancellation preserves
   existing residents. A failed submission invalidates affected slots.

The first gather can allocate a 32 MiB pinned host ring and a separate
32 MiB device buffer outside the arena. The session reuses them across
blocks. Counters include the payload bytes and one fetch per installed
expert. Measure the caller's host gather separately.

## Replaying a decode step

Exact mode tries CUDA graph replay at upload. Fast mode does the same
for attention with 64 or 128 channels per head. If capture is unavailable,
decode uses individual launches. Check `d.replay_enabled()` or `m.replay_enabled(s)`. Call
`d.replay(false)?` or `m.replay(mut s, false)?` to release a graph.
Passing true requests capture explicitly and reports failures. Both
calls need `eng_gpu.Driver` and `std.Unsafe` and can return `eng_gpu.Error`.

The graph includes the embedding through the output logits. Each step
supplies its token and position on the ordered stream. The graph combines
rotation with the cache write. Exact mode keeps both rows in F32 and
uses the same softmax reduction as eager execution on either side of
the 64-token threshold. Sampling remains outside it.
For a 2048-channel exact step, each lane keeps 16 inputs and gains
in registers across RMS normalization. The kernel retains the original
128-lane sum of rounded squares in double precision. For at least 128
channels and 8192 vocabulary entries, both modes select the greedy token
in two passes. The second pass chooses the first maximum among the
128 winning IDs. Both passes reuse scratch storage after the output
projection.

Multi-token prompts still use the regular batched path. A session holds
one graph, keyed by the region generation. Other models run normally.
Capturing for another resident replaces the prior graph. Closing the
owner releases the graph and its cursor before unloading the modules.

In the 1.7B Q4_K_M fast-mode test, capture took 0.894 ms. Median decode
over four 64-token trials rose from 308 to 344 tokens/s on an RTX 3090.
The test compares logits and greedy IDs to the same mode without replay,
then checks truncation and replacement of a model in the same region.

## Page-locked host storage for experts

Call `let r = s.open_tier(bytes, limit)?` for each independent tier. The optional
limit caps all bytes requested by that tier including alignment loss. A limit
of zero leaves budgeting to the caller. An initial allocation of
zero disables the tier. The allocation must leave at least 6 GB of
available host memory. The driver checks Linux MemAvailable before
and after allocation. Use `r.address()` and `r.len()` for the usable
range, rounded inward to 4096-byte pages. Opening needs `std.sys.Fs`,
`eng_gpu.Driver` and `std.Unsafe`.

After the reader fills a pair of disjoint ranges, call
`p.load_host(mut s, slot, expert, r, up, down)?` with their absolute
addresses. The pool checks both ranges against its row strides and the
current session allocation before evicting a slot. On return the reader
can reuse the storage. Stop all readers and close the backing file before
`s.close_tier(r)?` or `s.close()?`. Closing invalidates every copy of the
handle, even if a later allocation returns the same address.


To extend a live tier between requests, call `let piece = s.grow_tier(bytes, r)?`.
Charge the full allocation size to the caller's budget. Each request
checks the 6 GB reserve. Pass `piece.address()` and `piece.len()` to the
reader's grow operation. The original handle remains valid if growth is
refused. Pass the original handle to `load_host` and `close_tier`. An up/down
pair must fit within one piece. Closing releases only this tier and its pieces.
Omit the root on growth only when a single tier is open.

Use `eng_gpu.ahead(bytes)` to request Linux read-ahead for mapped bytes
before transfer. It accepts unaligned slices and needs only `eng_gpu.Driver`.
The kernel can ignore the hint.

### Exchanging experts between a tier and a device pool

Reserve one spare slot on each side. Before the first exchange, fill at
most `pool.slots - 1` device slots. Use `s.write_host(root, address, bytes)?`
for an initial CPU copy into a live piece. The caller owns the host slot
map and must exclude other readers or writers during a transfer.

After `pool.touch(ids)`, `pool.victim()` returns the oldest occupied slot
outside the current round, or `.None` if no such slot exists. Call
`pool.exchange(mut s, spare, leaving, entering, root, out, from)?`.
Both `spare` and `leaving` are device slot indices. `entering` is the new
expert ID. Each address list contains three disjoint ranges in up, down,
gate order. Use zero for an absent gate. Each range must fit in a live
piece of the indicated tier. The driver checks both lists for overlap.

One CUDA stream downloads the leaving expert into the free host ranges
in `out`. A second stream uploads the expert in `from` into the device
spare. The call waits for both streams. After success, update the host
map and use `leaving` and `from` as the next spares. On failure retain
both old mappings and retry with the original spares. A successful
exchange increments the session byte count by the uploaded bytes. The
download transfers the same number of bytes.

### Queueing a pair on the inference stream

Use `p.load_host_async(mut s, slot, expert, root, up, down)?` for an
ungated pair. The driver queues both copies on the stream that runs the
kernels. A kernel already queued can finish reading the old slot. A later
kernel sees the new contents. The host mapping changes only after both
copies have been queued. An enqueue failure leaves the slot unpublished.

Treat **all storage of that tier as read-only until `s.sync()?` succeeds**.
This includes later blocks and any other reader using the same root.
`s.write_host` refuses a premature write to that tier. It still accepts
writes to an independent tier. The driver cannot intercept a direct
write through a raw address. Synchronize before a reader can refill
or evict any slot in the tier. Stop external readers before closing.
Both `s.close_tier(root)?` and `s.close()?` drain pending copies before
releasing storage. Queued transfers count toward uploads and bytes.
Their host enqueue time does not count as device copy time.

### Launching beside the inference stream

`s.fork_aside()?`, then `s.launch_aside() { s => try { ... } }?`, then `s.join_aside()?` run the
launches in the body on a second stream. They wait for everything queued before the fork, and
what is queued after the join waits for them. Between fork and join the two streams must not
write a buffer the other one uses: the driver does not check that. `fast_rows`, `fast_vectors` and
`fast_norm_products` share the session's own scratch buffer even when their arguments do not, so
they may not run on both. The body may only launch kernels. Copies, waits and allocations are
refused there, as while a step is recorded.
`s.settle()?` waits for the inference stream alone, `s.sync()?` for both.
`s.stats().beside` counts the launches that went to the second stream.

## Erasing live sequence data

Stop new work and join any readers using the session's host buffers.
For a resident generic model, call `m.forget(mut s)?` before eviction.
It resets the sequence position, clears the full state and scratch ranges
reported by `m.state_bytes()`, and waits for transfer buffers to be cleared.
The rotation table, weights and host expert tiers stay loaded.

For a custom model, invalidate the sequence first. Queue `s.wipe(ptr)?`
for every token-dependent allocation, including unused history slots.
`s.wipe_bytes(offset, len)?` clears a checked byte range in the active
region. Both enqueue on the session stream. Finish with
`s.wipe_transfers()?` to wait for pending work, clear staging rings,
readback storage, activation groups, scatter scratch and replay state,
and wait for the clears. On failure discard the session and report the error.

Use `s.download_bytes_into(offset, mut bytes)?` and
`s.upload_bytes_direct(offset, bytes)?` to transfer a snapshot without
retaining a copy in the staging rings. The caller owns and clears the
snapshot and any host token arrays. Reset and eviction alone provide no
erasure guarantee. These calls cannot clear freed heap memory, logs,
swap, saved files or information about which experts are warm.


### Recording an application decoder

`s.capture_step(|mut dst: eng_gpu.Session| { try encode(mut dst) })?`
records warm kernel launches only. Keep changing inputs on the device.
No transfers, synchronization, lifecycle changes or region switches are
allowed inside the callback. An unsupported capture returns `.None`.
Caller errors, failed cleanup and failed launches propagate. Use
`s.launch_step(key)?` only when `s.has_step(key)` is true.

One custom executable can coexist with the built-in decoder graph. A new
custom capture replaces the previous one. Each key identifies the session,
region epoch and capture. Dropping or evicting the region releases the
executable. `s.release_step(key)?` drops it early. The model arena excludes
driver allocations. `s.step_bytes()` gives the observed change in free
device memory after graph upload, which can include cached allocations or
be zero on reuse. Keep headroom when sizing the session.

See NVIDIA's [stream capture](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html)
and [graph management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html) references.
