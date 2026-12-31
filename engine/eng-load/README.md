# eng-load

The host side of the ring loader: reader tasks pull byte ranges of a file straight from disk
into buffers the caller owns, and hand each filled buffer over as a linear `Chunk`. Package
name `load`. Pure Blood plus three libc calls (`open`, `pread`, `close`). It never touches the
GPU and allocates no buffers of its own.

## How it fits together

1. The caller lists what it wants as `Span { file_offset, len, dst_offset }`: these bytes of
   the file belong at this offset in the destination (for eng-gpu, the device arena).
2. `load.plan(spans, slot_bytes)` turns the spans into `Read`s. Each read starts and ends on a
   4096-byte boundary, fits one slot, and lists the `Piece { src_offset, dst_offset, len }`s of
   it that are wanted. Neighbouring spans share a read; a long span is split across reads.
3. `load.with_loader(path, reads, slots, slot_bytes, config) { l => ... }` starts the readers.
   `slots` are the addresses of the caller's buffers (eng-gpu's `staging_address(i)`), each
   `slot_bytes` long and 4096-aligned.
4. Inside the body, `l.next()?` returns the next filled `Chunk`, or `.None` when every read has
   been delivered. The caller copies the pieces out, then calls `l.recycle(move chunk)`.

```blood
let reads = load.plan(spans, slot_bytes)?
load.with_loader(path, move reads, slots, slot_bytes, load.Config { readers: 8 }) { l =>
    while true {
        let .Some(c) = l.next()? else { break }
        for p in c.pieces { /* copy p.len bytes from c.address + p.src_offset to p.dst_offset */ }
        l.recycle(move c)
    }
}?
```

## Rules the caller relies on

- **Back-pressure.** A reader needs a free slot before it claims a read. A slot is free at the
  start and again after `recycle`. Hold every chunk and the readers wait.
- **Ownership.** `Chunk` is linear: the compiler refuses code that drops one. `recycle` says
  "nothing reads this slot any more". `Chunk.discard` consumes a chunk without freeing its
  slot, for an error path where a copy out of the slot may still be running.
- **Order.** Reads are claimed in plan order and delivered in completion order. `chunk.index`
  is the read's position in the plan.
- **No page cache.** `Mode.Direct` (the default) opens with `O_DIRECT`. `Mode.Buffered` reads
  through the page cache, which is faster for a file that is already cached.
- **Errors.** A failed `open`, a read error and a read that ends before its wanted bytes all
  surface as `load.Error` from `with_loader` or `next`. A read may run past the end of the file
  as long as its pieces are covered; `chunk.len` is the number of valid bytes.
- **Shutdown.** `with_loader` returns only after every reader has stopped, whether the body
  finished, failed or left reads unclaimed. The slots must stay valid until then.
- **Checksum.** With `Config { checksum: true }` each chunk carries `load.checksum(address,
  len)` computed by its reader, so a consumer can check its own copy of the bytes.

`with_loader` is `@inline` so the body can use non-shareable services such as `std.Unsafe` and
a GPU driver, and can fail with its own error type.

Use at least one more slot than readers; twice the readers keeps them busy while the consumer
copies.

## Tests

`ENG_LOAD_TEST_DIR=<dir on the disk to test> blood test .` (the default directory is `/tmp`).
They write small synthetic files, load them and compare every destination byte.

| Behaviour | Test |
|---|---|
| Alignment, merging, splitting, ordering, bad input in the planner | six `plan ...` tests |
| A whole file with an unaligned tail, 2 direct readers, 3 slots | `direct readers deliver a whole file with an unaligned tail` |
| Scattered and backward spans, buffered and direct, checksums | `buffered single reader delivers scattered spans with checksums` |
| A span past the end of the file | `a span past the end of the file is a short read error` |
| Missing file, misaligned slot, read larger than a slot | `missing file and unusable slots are refused` |
| A kernel read error (EIO, from `/proc/self/mem` page 0) reaches the caller by name | `a read error from the kernel names the errno and stops the load` |
| Readers wait while all slots are held; a failing body stops them | `readers wait while every slot is held, and a failing body stops them` |

Throughput: `ENG_LOAD_BENCH_FILE=<file> ENG_LOAD_BENCH_READERS=8 blood test . -k throughput
--release --show-output`. Also `ENG_LOAD_BENCH_SLOT_MIB` (default 4) and
`ENG_LOAD_BENCH_MODE=buffered`. Without the file variable the test does nothing.

## Measured so far

All on 31 Dec 2026, one run each, direct mode, 4 MiB slots, twice as many slots as readers,
release build, a consumer that recycles at once, files of random bytes written just before.

| File | Load average | Readers | MiB/s |
|---|---|---|---|
| 1 GiB | about 20 | 1 | 2,446 |
| 1 GiB | about 20 | 2 | 2,401 |
| 8 GiB | about 41 | 1 | 2,385 |
| 8 GiB | about 41 | 2 | 3,125 |
| 8 GiB | about 41 | 4 | 2,663 |
| 8 GiB | about 41 | 8 | 2,406 |

The best run, 3,125 MiB/s (3.05 GiB/s), meets the 3 GiB/s target. More readers did not help
in these runs. The machine was busy with other work and each count ran once, so the ordering
between reader counts is not established.

## Not done

- No repeated runs and none on a quiet machine, so the best reader count is not known.
- No run against a file that was not recently written, and no run feeding real GPU copies.
- The `O_DIRECT` constant is the Linux x86-64 value.
- No delivery in strict plan order and no first-use ordering; the caller orders the spans.

## Gathering scattered ranges into one buffer

`load.gather(banks, moves, workers)` copies ranges out of byte slices already in memory (the
mapped expert banks) to raw addresses, shared over `workers` tasks, and returns when all are
done. A `Move { bank, from, to, len }` takes `len` bytes at offset `from` of `banks[bank]` to
address `to`. It is the host half of sending all of a layer's missing experts to the card as
one copy: the caller lays the experts out one after another in a pinned staging buffer.

```blood
for k in 0..missing.len() {
    moves.push(load.Move { bank: 0, from: missing[k] * up_stride, to: staging + k * pair, len: up_stride })
    moves.push(load.Move { bank: 1, from: missing[k] * down_stride, to: staging + k * pair + up_stride, len: down_stride })
}
load.gather([up, down], moves, 2)
```

Before copying, `gather` asks the kernel to read every source range from its file in one
request each (`madvise` with `WILLNEED`), so a range that is not in memory arrives as a whole
read and not one page fault at a time. `load.ahead(bytes)` does the same for a single slice,
for callers that still copy experts one by one. How much it helps depends on the size of the
pieces. For 2 MB experts it raised a cold pass from 0.40 to 0.63 GB/s, far below the 3 GB/s of
direct reads (`eng-tier`). For 8,192 scattered 1 KiB rows of a 2 GiB test file, asking for all
of them before touching the first took 32 to 51 ms against 1.0 to 1.1 s touching them one by one
(the same system call from a script, two runs).

A source range outside its bank traps. The destination is a raw address, so the caller must
own `len` writable bytes there. Tested on the CPU for 1, 2, 3 and 64 workers; not timed.

## Lending a range

`lease(spans, len, align, most_gaps, slot_bytes)` picks a range of a loaded model that something
else may use for a while. It does the bookkeeping only; the caller copies.

- `gaps`: bytes in the range that did not come from the file, such as converted norms. Save them
  when `lend()` returns `true`. After `false`, keep the copy you have: the card holds a borrower's
  bytes.
- `lend()` before the first foreign byte. From then on `usable()` is false.
- `next(count)` gives reads for `with_loader`. When their copies are complete, not merely queued,
  report `landed(first, count, turn)`. Restore the gaps and report `gaps_landed(turn)`.
- `usable()` is true again only when every read and the gaps have landed since the last `lend()`.
  A report for an earlier turn is refused. A failed or stopped return goes on where it left off.

Call `require()` before every run of the model: it fails and names what is missing. Check too that
the file has not changed.
The bytes on the card are not hashed.

## Is it in the page cache?

`cached(fd, spans)` returns (cached pages, all pages) of the spans without reading them, or
`.None` when the kernel can not say (Linux before 6.5, or a sandbox that refuses `cachestat`).
Use it to choose between the page cache and direct reads. Direct reads leave the cache as it was.
