# Switching models in one CUDA context

The December 31 RTX 3090 run kept a single process, context, core module
and arena across both models. The harness measures packed weight transfers
and region changes. It does not create inference state, restore a transcript
or time the first generated token. All sizes marked GB are decimal.

| Payload | Packed bytes | Direct I/O | First buffered pass | Buffered repeat |
| --- | ---: | ---: | ---: | ---: |
| Qwen4Exp and loop | 18,670,531,112 | 6.537 s | 21.615 s | 2.913 s |
| Nano core | 2,841,025,084 | 0.814 s | 1.109 s | 0.468 s |

The direct pass bypassed the page cache without flushing unrelated files.
The buffered runs used the same reader and copies with ordinary file opens.
The repeat is a warm-cache proxy. Page residency was not measured.

The run touched the first, middle and last 64 bytes of every coalesced
weight span after each upload, then checked both sets again after 1,000
alternating activations. The driver released regions in 1–13 µs. The
activation loop took 16 µs total. It only selects existing regions and
updates recency. The complete run took 33.72 s. Process RSS peaked at
281,196 KiB, excluding the kernel page cache. Two reader tasks filled
eight 16 MiB pinned slots, with one stream per slot. The driver copies
each piece directly to its destination, then waits for the slot before
recycling it. Reads of other slots can overlap a transfer.

## What fits

The Qwen4 first shard contributed 18,576,880,128 bytes and the loop
add-on 93,650,984. The draft block, token embeddings and the 11.52 GB
second-shard PLE table stayed off the card. Nano's embedding table
(1,610,612,736 bytes) and its 56 routed expert banks (32,740,737,024
bytes) stayed on the host. Both packed sets including alignment occupied
21,511,557,760 bytes of a 22,831,557,760-byte allocation. The remaining
1,320,000,000 bytes must cover state, scratch and any additional expert
slots. The benchmark leaves it unused. The server's actual layout has
different costs and must check its own bound.

In an earlier empty-card measurement, after loading the context and core
module and allocating a four-byte probe, CUDA reported 23,266,197,504
bytes free of 25,077,743,616. The previous 90% policy would allow only
20.94 GB, short even for weights. With 512 MiB of headroom, that reading
allows 22,729,326,592 bytes. Free memory varies. Each session checks
again at allocation. `fit=true` allows a smaller arena. Verify the
capacity before binding and use `s.trim()?` after final state allocation
to release excess reservations inside the arena.

Host RAM was 65,747,140 KiB, about 67.3 GB. Whole coder and voice files
total about 68 GB before the OS or other processes. Both cannot stay in
page cache together. Keep token rows mapped and read only the rows used.
One Nano input row is 6,144 bytes. Staging pins 128 MiB in the direct
harness, or 32 MiB for ordinary batched mapped uploads. The two rings
have separate lifetimes within a session and their costs add if both
are used. Pinning the expert banks is unnecessary.

For tight budgets, first remove embedding rows, unused draft weights and
surplus reservations. Removing the output head would move a full projection
off device on every token. A smaller expert cache costs work only on misses.
On this file, six fewer slots in every Nano block save 383,680,512 bytes.
With no reuse, 639,467,520 bytes of Nano experts per token would consume
about 55 ms at 11.62 GB/s even before staging, launch and compute costs.
The actual cost depends on the routes. A 1 GB reduction across the roughly
16 GB Qwen4 expert banks cuts about 6% of capacity. Hit rate must be
measured on the user's prompts before predicting throughput.

## Where the transfer time goes

The gated `gpu transfer study` uses an unaligned 128 MiB synthetic payload
and two SmolLM2 Q4_K_M mappings. The highest observed upload rate was
11.62 GB/s from pre-pinned synthetic data. The PCIe 3.0 ×16 line rate is
15.75 GB/s before protocol overhead. The pinned-only measurements reuse
a 16 MiB slot, so they exclude the cost of populating it. For the
1,055,609,824-byte model the empty-card run gave the following values.

| Method | GB/s |
| --- | ---: |
| Pageable, first pass | 0.70 |
| Pageable, later whole copies | 6.91–8.10 |
| Pageable, 64 KiB calls | 2.98–3.28 |
| Pageable, 218 tensor calls after warmup | 5.14 |
| Pinned upload, copy only | 10.20–10.72 |
| Pinned download, copy only | 10.22–10.61 |
| Staging and synchronous upload | 5.49–5.68 |
| Staging and two 16 MiB asynchronous slots | 7.72–8.29 |

The 105,454,432-byte model reached 0.71 GB/s on the first pageable pass
and 6.54–7.61 on repeats. For the larger mapping the process accrued
17,996 minor faults and 495 major faults across the transfer trials.
These are process totals, so attributing each fault to a specific
transfer would overstate the evidence. Packed weights go to the device
without CPU dequantisation. The first-touch and small-copy penalties
explain why a single 1 GB/s result does not establish the PCIe ceiling.
The direct loader uses `cuMemAllocHost`. This run did not measure
`cuMemHostRegister`.

## Nine models in one context

The test loaded two instances of each 135M variant plus one 1.7B model,
with 40 positions per cache. It evaluated the same five-token prompt and
compared 32 greedy IDs per instance against independently loaded devices.
All 288 round-robin IDs matched. Rewinding to the prompt length and using
the first ID as a seed for grouped decoding produced the same remaining
279 IDs. This covers unlike weights and shapes in one grid. A separate
synthetic test covers different KV positions and the softmax boundary.

| Model | Arena bytes each | Solo tokens/s |
| --- | ---: | ---: |
| 135M Q4_0 | 93,075,104 | 302.86, 326.01 |
| 135M Q4_K_M | 106,636,448 | 436.52, 414.46 |
| 135M Q5_K_M | 113,285,792 | 336.33, 332.51 |
| 135M Q8_0 | 145,993,376 | 385.72, 410.27 |
| 1.7B Q4_K_M | 1,073,899,680 | 165.94 |

Round-robin delivered 321.19 tokens/s total, 35.69 each. Grouped decode
delivered 641.24 total, 71.25 each. The grouped call requested all 31
steps at once, so the gain includes both shared launches and fewer host
round trips. This does not predict interactive single-step throughput.
The common arena used 1,991,881,120 bytes plus 64 KiB reserved for group
metadata. The process sampled at 2,158 MiB versus 4,232 MiB summed across
solo samples. Each number is a point sample and may miss a transient peak.

## Reproduce

Run from the workspace root. Building also runs a CPU dry check that
compares every direct and buffered piece against the tiny fixture mappings.

```sh
bash eng-gpu/bench/build-switch.sh
```

With the card free and `HEMO_WINDOW=open` set, use `bash eng-gpu/bench/switch.sh tiny`.
The real run requires an empty card. Its command is
`HEMO_SWITCH_WINDOW=open bash eng-gpu/bench/switch.sh real`.
The script checks available host and device memory and sets a hard
180-second timeout with three seconds of grace. The CLI refuses to upload
if the measured arena cannot fit the two plans. Its hardcoded production
paths belong to this host. The driver itself takes byte ranges.

The gated release tests are `gpu transfer study`, `gpu swarm switch`,
`gpu grouped decode`, `gpu ring staging` and `gpu expert slots`. Set
`HEMO_GPU_ROOT` to the workspace root. The first two require the SmolLM2
files and a free card. Run the selectors separately.
The measured logs are not in the repository.

## Arbitrary GGUF sets

The following examples assume the workspace root and an already built
switch executable. `plan-files` calculates arena sizes from the headers.
`dry-files` also compares all direct and buffered reads on the CPU. Use
small fixtures while the card is shared. The GPU run requires a free card. The benchmark accepts two or more paths.

```sh
files=(models/ref-qwen4/quant/tiny.gguf models/ref-qwen4/quant/loop.gguf models/ref-nano-quant/tiny.gguf)
bash eng-gpu/bench/switch.sh dry-files "${files[@]}"
env HEMO_GPU_TEST=1 bash eng-gpu/bench/switch.sh files "${files[@]}"
```

Each file contributes every packed tensor in disk order. This includes
embeddings and expert banks. The generic harness caps combined weight
regions at 2 GiB. The first two rounds replace the previous region and
time its release. The third keeps every region, times 1,000 alternating
activations and rechecks each file's samples.

## Measured cold expert misses

The fourth December 31 window ran 18 calls twice with 224 slots per
expert block. Both passes matched all 18 CPU greedy IDs. On the first
pass the driver measured 1,863 completed fetches totalling 4,178,165,760
bytes. The instrumented host copy took 8.042 s, including page faults.
The transfer to the card took 0.554 s, or 7.54 GB/s. The combined
fetch timer recorded 8.612 s. Host reads therefore consumed 93% of
fetch time in this run. The old summary multiplied the number of
fetches by one fixed expert size. That overestimated actual bytes
because blocks use different GGML encodings.

The repeat fetched no experts. Decode took 69.93 ms per single-token
step, including 43.23 ms in the expert blocks. Warming the pool
addresses the first pass. Steady-state decode still needs faster
kernels and fewer host synchronizations. The source log is
`models/ref-build-gpu/window-2026-12-31-w4/1b-profile.log`.
