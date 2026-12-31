# Fast load: getting weights and state on and off the card in seconds

Written 2026-12-31. Every measured number here comes from one machine: an RTX 3090 (24 GB) on
PCIe 3.0 x16, an i9-10850K, 62 GiB of RAM and one NVMe drive, busy with other work during
most runs. CPU-side work only. No GPU process was started for
this document; the GPU numbers quoted here were measured in the GPU package's runs and are marked
[M-gpu].

## How to read the labels

Every claim carries one of these tags.

| Tag | Meaning |
| --- | --- |
| **[M]** | I measured it on this machine for this document. Command and raw output are in section 3. Single runs on a busy, swapping desktop unless stated. |
| **[M-gpu]** | Measured on the test machine's RTX 3090 in the GPU package's own runs. Not rerun for this document. |
| **[H]** | Read from model file headers by the architecture package. The weight files themselves were not opened for this document. |
| **[S]** | I read the source: code in a clone under `models/prior-art/`, or the linked documentation page or paper text. |
| **[S-abs]** | I only saw an abstract or a search summary of the source, not the full text. Treat numbers as unverified. |
| **[C]** | Arithmetic on numbers with the tags shown beside it. |
| **[G]** | My guess or engineering estimate. |

Units: GB = 10⁹ bytes, GiB = 2³⁰ bytes, MiB = 2²⁰ bytes. 1 GiB = 1.074 GB. Model sizes here are in GB; `nvidia-smi` and the disk tests report MiB and GiB. Section 6 converts explicitly.

## 1. The short version

1. **For the two models that matter, the best switch is no switch.** The coder model needs
   18.9 GB on the card and the voice model's card-resident part shrinks to 2.84 GB once its token
   rows stay on the host [H]. Together that is 21.74 GB of weights. The emptied card showed 22,355 MiB free, which is
   23.44 GB (`nvidia-smi` reading); from inside the process, 23.27 GB after the
   context and kernels [M-gpu]. With state for 16,000 tokens each the total is 22.30 GB, which
   fits with 0.43 GB to spare under a 512 MiB reserve, before evicting anything [C]. Section 6
   has the budget, what else can come off the card and what each choice costs. The swap unit becomes one
   expert (1.5 MB, a fraction of a millisecond) instead of one model (19 GB, a minute).
   Measured since: both models resident together with 1.32 GB spare, and activating a resident
   model costs microseconds [M-gpu, section 6, design B].
2. **Today's load is 10× under the hardware.** The card link is PCIe 3.0 ×16 [M, sysfs] and eng-gpu
   measured 11.26 GB/s into the card from memory that is already pinned [M-gpu]. Our first upload
   ran at about 1 GB/s. The NVMe drive delivers 3.17 GiB/s with eight direct-I/O readers, but only
   0.41–0.60 GiB/s through the page cache or a cold mapping, because kernel readahead on this box
   is 128 KiB [M].
3. **A cold 19 GB load takes 6.5 s and a cached one 2.9 s** [M-gpu, one full-size run; the
   estimate was about 6 s and 2–3 s], with a ring of pinned buffers fed by direct reads and
   drained by asynchronous copies. That is the design every fast loader in section 2 converges
   on. The same file read cold through the page cache took 21.6 s.
4. **A mixture-of-experts model can answer before it is loaded.** One token of the coder model
   touches 504 MB of expert weights out of 16.6 GB [C from H]. Load the 2 GB non-expert core first,
   then fetch experts in the order the router asks for them. First token about 0.8 s after a cold
   start instead of 6 s [C, G].
5. **Conversation state is small next to weights and should never be recomputed.** The coder
   model's state at 16,000 tokens is about 0.86 GB [C from H]: under 0.1 s to pinned host memory
   at the measured link rate [C]. Mirror it to the host as it grows and a suspend costs about
   10 ms.
6. **Compression is not worth building.** The block formats our models use are within 0–4.5 %
   of incompressible on public files of the same formats [M, section 3.3].
7. **GPUDirect Storage, cuda-checkpoint and CRIU do not help on this machine.** Reasons in
   section 2.

## 2. Every method, with source, licence and whether it applies here

"Applies" means: usable on one consumer RTX 3090 on PCIe 3.0, 62 GB RAM, one NVMe drive on
PCIe 3.0 ×4, Linux 7.3, from Blood through the CUDA driver API.

### 2.1 Host to device

| Method | Source | Licence | What it does / what was measured | Applies? |
| --- | --- | --- | --- | --- |
| Pageable `cuMemcpyHtoD` | [CUDA driver API, memory](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) [S] | NVIDIA EULA (we only call it) | The driver copies through its own staging. Our first run: 18.94 GB in 18.7 s, about 1 GB/s (project fact). eng-gpu: first touch of a mapped 1.7B file 0.28 GB/s, repeats 2.72–5.49 GB/s [M-gpu]. | In use today. Replace. |
| `cuMemAllocHost` (page-locked buffer) | same page [S]: "best used sparingly to allocate staging areas" | same | 11.26 GB/s from pre-pinned memory on this card [M-gpu]. Line rate of PCIe 3.0 ×16 is 15.75 GB/s [C: 8 GT/s × 16 lanes × 128/130 ÷ 8], so the measured figure is 71 % of line rate. | Yes. The staging ring in design B. |
| `cuMemHostRegister` (pin memory we allocated) | same page [S]. Flag `CU_MEMHOSTREGISTER_READ_ONLY` is required to register read-only mappings on most platforms. | same | Lets us pin a 4 KiB-aligned buffer that direct I/O reads into, so disk data lands in pinned memory with no copy. ServerlessLLM does exactly this: `aligned_alloc(4096, …)` then `cudaHostRegister` [S: `sllm_store/csrc/sllm_store/pinned_memory_pool.cpp:33-39`]. | Yes. Whether a file mapping can be registered is experiment E7 [G]. |
| Write-combined pinned memory (`CU_MEMHOSTALLOC_WRITECOMBINED`) | same page [S]: faster "on some system configurations, but cannot be read efficiently by most CPUs" | same | No number in the docs. | Try once in E1. Never for buffers the CPU reads back (suspend). |
| `cuMemcpyHtoDAsync` on streams | same API group [S]; llama.cpp uses `cudaMemcpyAsync` (PRIOR-ART.md 3.8) | same | Overlaps disk reads with uploads. eng-gpu's two-slot 16 MiB staged pipeline including a host memcpy: 6.31 GB/s [M-gpu]. | Yes. |
| Several streams at once | exllamav3 runs one stream per worker thread over a pinned ring [S: `exllamav3_ext/stloader.cpp:179-265`] | MIT | One link, so streams do not add bandwidth; they stop one slow read from stalling the queue. | Yes, 2–4 streams. Measure in E1. |
| Chunk size | ServerlessLLM default 32 MB chunks, 4 I/O threads [S: `sllm_store/cli.py:173-175`]; exllamav3 1 MiB direct runs [S: `stloader.cpp:22`] | Apache-2.0, MIT | My disk sweep: 4–16 MiB is the sweet spot for direct reads [M]. | Use 16 MiB slots; revisit after E1. |

How to measure the link ceiling (done once by eng-gpu, keep as a regression test): allocate 1 GiB
with `cuMemAllocHost`, fill it, time `cuMemcpyHtoD` plus `cuCtxSynchronize` for sizes from 1 MiB
to 1 GiB, and the reverse with `cuMemcpyDtoH`. Report GB/s. Read the negotiated link from
`/sys/bus/pci/devices/0000:01:00.0/current_link_speed` and `current_link_width`. On this box they
say 8.0 GT/s and 16; the card's own maximum is 16.0 GT/s, so the motherboard is the limit [M].

### 2.2 Storage to host

| Method | Source | Licence | Measured here [M] | Applies? |
| --- | --- | --- | --- | --- |
| Buffered `read()`, cold | Linux | n/a | 0.41 GiB/s; 0.59–0.60 with `POSIX_FADV_SEQUENTIAL` | Avoid for cold loads. |
| `mmap` and touch, cold | Linux; llama.cpp and safetensors default | n/a | 0.54 GiB/s. `MADV_SEQUENTIAL` 0.52, `MADV_WILLNEED` 0.54, `MAP_POPULATE` 0.43. None of the hints helped. | Avoid for cold loads. |
| `O_DIRECT` `pread`, one thread | ServerlessLLM [S: `model.cpp:96`], llama.cpp `--direct-io` [S: `llama-mmap.cpp:199`] | Apache-2.0, MIT | 0.40 (128 KiB blocks), 0.90 (1 MiB), 1.24 (4 MiB), 1.78 (16 MiB), 1.43 (64 MiB) GiB/s | Yes. |
| `O_DIRECT` `pread`, several threads | ServerlessLLM (4 threads), Run:ai Model Streamer, exllamav3 | Apache-2.0, MIT | 2 threads 2.43; 4 threads 2.86; 8 threads × 4 MiB **3.17 GiB/s** | Yes. This is the cold-load path. |
| `io_uring` direct or buffered | Model Streamer strategies `io_uring_direct`, `io_uring_buffered`, `libaio_direct`, `sync_buffered` [S: `docs/src/env-vars.md`] | Apache-2.0 | Not measured (no `fio`, and threads already reach the drive's link limit). | Not needed at 3 GiB/s. Eight blocking threads are simpler. |
| Warm page cache | Linux | n/a | `read()` 8.4 GiB/s; mapped touch 9.1; mapped copy into a prefaulted buffer 3.7, or 6.0 with `MAP_POPULATE` | Yes, as a bonus when the file happens to be cached. |
| Plain `memcpy` | this box | n/a | 9.7 GiB/s one thread (8.5 with 2 MiB pages) | An extra host copy costs about as much as the link itself. Avoid it. |
| Fresh staging memory | this box | n/a | First touch of new anonymous memory: 1.2 GiB/s (4 KiB pages), 1.35 (`MADV_HUGEPAGE`). The box had 4 GB free and 25 GB in swap at the time. | Allocate and pin the ring once at start. Never per load. |
| Transparent huge pages | `/sys/kernel/mm/transparent_hugepage/enabled` = `madvise` [M] | n/a | No copy-speed gain seen [M]. `FileHugePages` is non-zero, so the kernel does use large folios for files here [M]. | Not for loading. Possibly for CPU expert math (E9) [G]. |
| `hugetlbfs` / `memfd` with huge pages | Linux | n/a | Not measured: `HugePages_Total` is 0 and reserving them needs root [M]. | Later, only if E9 shows a TLB problem. |
| `mlock` | Linux | n/a | Not measured. `ulimit -l` is 7.8 GiB here [M], so locking the 32.7 GB voice banks needs a raised limit in the service unit. | Yes for the voice banks. |
| `tmpfs` staging | Linux | n/a | Not measured. It is page cache that can swap; no advantage over a pinned buffer we own. | No. |
| Keeping a file warm | `mincore`, `readahead`, `posix_fadvise(WILLNEED)` | n/a | Not measured. | Design B uses a background reader at idle priority instead of relying on the cache. |

The drive is a 2 TB Phison E16 on a PCIe 3.0 ×4 link [M, sysfs], which caps it near 3.5 GB/s. The
measured 3.17 GiB/s is 3.40 GB/s, so eight readers already reach the link.

### 2.3 Storage straight to the card

| Method | Source | Licence | What it claims | Applies? |
| --- | --- | --- | --- | --- |
| GPUDirect Storage, `cuFile` | [GDS support matrix](https://docs.nvidia.com/gpudirect-storage/release-notes/support-matrix.html) [S]: "Data Center and Quadro (desktop) cards … are supported in GDS mode. All other cards are supported only in compatibility mode." | NVIDIA EULA | Direct DMA from NVMe to card memory. | **No.** A 3090 gets compatibility mode, which is a read into host memory and a copy inside the library. Our own ring does the same without the dependency. `libcufile` is installed here, the `nvidia-fs` module is not loaded [M], and this box runs a custom kernel driver. Even with the direct path the drive (3.4 GB/s) is slower than the card link (11.3 GB/s), so there is nothing to win. |
| fastsafetensors | clone `fastsafetensors` b23c6a6 [S: README] | Apache-2.0 | 4.8–7.5× over default safetensors; 26.4 GB/s for Llama-70B on four GPUs with GDS; without GDS 6.02 GB/s vs 1.28 GB/s for `mmap` on GPT-2 Medium (AMD). | Ideas only: aggregate many tensors into few large reads, fix up dtype on the card. |

### 2.4 Loader designs from fast-loading systems

| System | Source | Licence | Design | What it measures | Take for us |
| --- | --- | --- | --- | --- | --- |
| ServerlessLLM | [paper](https://arxiv.org/html/2401.14351v2) [S, sections 2–5 and 7.4]; clone `ServerlessLLM` 9f50241 [S] | Apache-2.0 | Checkpoint rewritten as raw tensor partitions plus an index of (name → device, offset, size). `O_DIRECT` reads into a pool of fixed-size registered chunks, several I/O threads, then to the card. The loader lives in a separate manager process and hands device memory to the inference process. Live migration sends tokens, not the cache, and recomputes on the target. | Paper: OPT-6.7B starts in 0.8 s vs 12.1 s for Ray Serve; OPT-30B 7.5 s vs 213 s (multi-GPU servers). Loading 3.6–8.2× faster than safetensors and PyTorch [S-abs for that range]. | The ring, the index, fixed chunks. We do not need the second process. We disagree on state: on one box, saving state beats recomputing it (section 5.7). |
| Run:ai Model Streamer | clone `runai-model-streamer` c998913 [S: `docs/src/benchmarks.md`, `env-vars.md`] | Apache-2.0 | Many concurrent readers into a CPU buffer, tensors handed over as they complete; probes `io_uring`/`libaio`/sync. | Cold cache, B200 GPUs, NVMe with a 91 GiB/s ceiling: 61 GiB in 1.53 s on one GPU (39.9 GiB/s). The doc itself notes one-GPU tests are also limited by the host-to-card rate and do not report it. | Concurrency over one file; start using tensors before the file is complete. |
| CoreWeave Tensorizer | clone `tensorizer` 27ecd6d [S: README] | MIT | One flat file, header then raw tensors, streamed from disk or HTTP; "plaid mode" pipelines reads straight to the card; optional lazy load, hashing, encryption. | README plot: local file median about 2.25 GiB/s, plaid mode about 4.6 GiB/s, `torch.load` about 1.9 GiB/s. | Flat layout and per-tensor hashes (useful for sharing, 5.6). |
| exllamav3 `stloader` | clone `exllamav3` a7c9ade [S: `stloader.cpp`] | MIT | Persistent worker pool, each with a ring of `cudaMallocHost` slots; `pread` then `cudaMemcpyAsync` on the worker's own stream; adjacent small tensors merged into one read (gap ≤ 512 KiB). | No published number in the code. | Closest to what we should build. May be ported with the MIT notice. |
| llama.cpp | commit `050ee92d0` [S, via PRIOR-ART.md 3.8 and my read of `llama.h:872-901`] | MIT | `mmap` with optional prefetch, or `--direct-io`; pinned host buffers; async uploads. State: `llama_state_seq_get_data`, file save/load, and a flag that keeps saved state on device buffers ("faster save/load"). | None published for load. | The on-device state flag is design C's fast path. |
| Ollama | clone `ollama` 41fe6e0 [S: `envconfig/config.go:224-330`; rest via PRIOR-ART.md] | MIT | Turns `mmap` off when the whole model goes to the card; keeps several models loaded (`OLLAMA_MAX_LOADED_MODELS`); a disk tier for conversation caches (`OLLAMA_KV_CACHE_DIR`, MLX runner). | None. | Disk tier for state. |
| vLLM sleep mode | clone `vllm` 2419ebe [S: `docs/features/sleep_mode.md`, `device_allocator/cumem.py:305`] | Apache-2.0 | Level 1: weights copied to host RAM, cache discarded, card freed; wake copies back. Level 2: weights discarded too. Tagged allocations decide what is kept. | Doc example: frees 80 GiB per GPU, keeps 2.35 GiB per rank on the host. No timing in the doc. | Tag every device allocation as weights or state. For immutable weights we never copy back to the host: the host already has them. |
| vLLM WeightVault | [S: `docs/features/fast_start.md`] | Apache-2.0 | A tiny process with no CUDA context holds file descriptors for exported device memory (CUDA virtual memory management) and pinned `memfd`s, so a restarted engine maps its weights again with zero copy. | No timing in the doc. | Not needed while one process owns everything. It is the fallback if the engine ever has to restart without losing the card (5.8). |
| vLLM engine snapshots | [S: `docs/features/initialized_snapshots.md`] | Apache-2.0 | CRIU plus the CUDA plugin snapshots a started engine. Needs root, CRIU, no `io_uring`. | Not read. | No (see next table). |
| BlitzScale | [arXiv 2412.17246](https://arxiv.org/abs/2412.17246) [S-abs] | paper | Serve layer by layer while parameters are still arriving; a loaded neighbour computes the layers the new instance lacks. | Up to 94 % lower tail latency than ServerlessLLM. | The idea behind design D, minus the neighbour. |
| λScale | [arXiv 2502.09922](https://arxiv.org/abs/2502.09922) [S-abs] | paper | "Execute while load": inference runs across nodes while the model is still being multicast. | Up to 5× tail latency improvement; Llama-13B scaled over 8 nodes in under 1 s. | Same idea. Cluster-only parts do not apply. |
| TensorRT weight streaming | [TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/weight-streaming.html) [S-abs] | NVIDIA EULA | A device-memory budget for weights; the rest stays on the host and is moved in when needed. Lower budget, lower speed. | No number seen. | Confirms the budget interface in design A. Code not usable. |
| Triton model control | not re-read for this document [G, from memory] | BSD-3 | Explicit load and unload calls per model. | n/a | Nothing beyond what hemogoblin already does. |

### 2.5 Not reloading at all

| Method | Source | Licence | What it does | Applies? |
| --- | --- | --- | --- | --- |
| Several models resident | llama-swap groups, Ollama (PRIOR-ART.md section 4) | MIT | Keep both when they fit. | **Yes. Design A.** |
| Budgeted partial residency | TensorRT weight streaming; upstream voice engine's expert cache [H] | - | Keep the hot part on the card, the rest on the host. Upstream reports 75.3 tokens/s with a 90.9 % hit cache vs 69.1 with all misses on 16 CPU threads on a 3090 (their model build, their run). | Yes. Design A. |
| `cuda-checkpoint` | clone `cuda-checkpoint` ffac063 [S: README] | NVIDIA EULA, binary only | Suspends all CUDA state of one process: locks the API, copies device memory to host allocations owned by the driver, releases the card; resume copies back to the same addresses. Driver 550+. No UVM memory. | **No.** It is whole-process: it cannot park one model while another runs in the same process. It needs the stock kernel driver's support; this box runs a different kernel module. Our own copy of the state arena does the same job with full control. |
| CUDA checkpoint driver API (`cuCheckpointProcess*`) | [driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CHECKPOINT.html) [S] | NVIDIA EULA | The same feature as calls, with a custom-storage variant. Driver 570+. | No, same reasons. Keep in mind as a way to lend the whole card to another program. |
| CRIU with the CUDA plugin, CRIUgpu | [arXiv 2502.16631](https://arxiv.org/abs/2502.16631) [S-abs] | GPL-2.0 (CRIU) | Whole-process snapshot to disk and restore. | No. Root, whole process, and slower than loading weights from their own file since it writes 19 GB out first. |
| CUDA virtual memory management (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemUnmap`) | CUDA driver API, virtual memory group [G: from memory, not re-read; vLLM's `cumem` allocator is built on it, S] | NVIDIA EULA | Reserve a large address range once and map or unmap physical 2 MiB chunks under it. | Probably yes; experiment E6. It would let a model's arena shrink and grow without moving anything else. |

### 2.6 Smaller transfers

| Method | Source | Licence | Finding | Applies? |
| --- | --- | --- | --- | --- |
| nvCOMP (LZ4, Snappy, zstd, GDeflate, ANS, Bitcomp, Cascaded on the card) | [nvCOMP](https://developer.nvidia.com/nvcomp) [S-abs] | proprietary binary | Throughput figures I found are for Blackwell hardware; none for Ampere. | No: closed library, and section 3.3 shows there is almost nothing to squeeze. |
| A pure-kernel decoder of our own | section 3.3 [M] | ours | Q4_K 4 %, Q6_K 3 %, IQ3_S under 1 % at best; zstd and xz get 0–2 %. | No for quantised blocks. |
| Tensor-level sharing between related models | section 3.4 [M] | ours | Two quantisations of one public model shared 22–38 % of their bytes. | Cheap to add (one hash per tensor in the index). No gain for the two production models, which are different families. |

## 3. My measurements

Everything here ran under `nice -n 15`, CPU only, on a synthetic file I created in a
scratch folder and on public GGUF files. The private model files were not opened. The scripts
are `tools/fastload/diskbench.py` and `entropy.py`; their raw outputs are not in the repository.

Machine facts read from `/proc` and `/sys` [M]:

| Fact | Value |
| --- | --- |
| Card link | `0000:01:00.0` current 8.0 GT/s × 16 (PCIe 3.0); card maximum 16.0 GT/s × 16 |
| NVMe link | `0000:03:00.0` Phison E16, 8.0 GT/s × 4 (PCIe 3.0) |
| Filesystem | ext4, `noatime`, same physical drive as the model store |
| Readahead | `/sys/block/nvme1n1/queue/read_ahead_kb` = 128 |
| Memory at test time | 62 GiB total, 4 GiB free, 37 GiB page cache, 25 GiB of 43 GiB swap in use, swappiness 60 |
| Huge pages | THP `madvise`; no reserved `hugetlbfs` pages |
| `ulimit -l` | 8,218,392 KiB |
| GDS | `libcufile.so.1.11.1` present in the CUDA install; no `nvidia_fs` module |

### 3.1 Commands

```sh
# from an untracked scratch folder inside the checkout that also holds the public GGUF files
# 8 GiB of incompressible data, written with direct I/O so the page cache is untouched
nice -n 15 sh -c 'openssl enc -aes-256-ctr -pass pass:x -nosalt -pbkdf2 </dev/zero 2>/dev/null |
  dd of=synth8g.bin bs=16M count=512 iflag=fullblock oflag=direct'
nice -n 15 python3 -I ../tools/fastload/diskbench.py synth8g.bin > diskbench.out
rm synth8g.bin   # deleted after the run; recreate it with the command above
nice -n 15 ionice -c3 python3 -I ../tools/fastload/entropy.py entropy SmolLM2-135M-Instruct-Q4_0.gguf \
  SmolLM2-135M-Instruct-Q8_0.gguf SmolLM2-135M-Instruct-f16.gguf \
  SmolLM2-1.7B-Instruct-Q4_K_M.gguf Llama-3.2-1B-Instruct-IQ3_M.gguf > entropy.out
nice -n 15 ionice -c3 python3 -I ../tools/fastload/entropy.py dedup SmolLM2-135M-Instruct-Q4_K_M.gguf \
  SmolLM2-135M-Instruct-Q5_K_M.gguf SmolLM2-135M-Instruct-Q4_0.gguf SmolLM2-135M-Instruct-Q8_0.gguf \
  SmolLM2-135M-Instruct-f16.gguf > dedup.out
```

`diskbench.py` never drops the system page cache. Between cold tests it asks the kernel to forget
only its own file (`posix_fadvise(POSIX_FADV_DONTNEED)`), and buffered tests use only the first
3 GiB to limit pressure on the shared machine. `dd` and `fio` were not used for reads: `fio` is
not installed, and the Python script uses the same `pread` calls a loader would.

### 3.2 Disk and host memory results [M]

One run each. The machine was busy and swapping, so treat differences under 15 % as noise.

```text
file synth8g.bin 8.0 GiB; buffered tests use the first 3 GiB
direct  1 thread  bs=128K                    4.0 GiB   10.02 s   0.40 GiB/s  cpu  0.69 s
direct  1 thread  bs=1024K                   4.0 GiB    4.46 s   0.90 GiB/s  cpu  0.49 s
direct  1 thread  bs=4096K                   4.0 GiB    3.23 s   1.24 GiB/s  cpu  0.51 s
direct  1 thread  bs=16384K                  4.0 GiB    2.25 s   1.78 GiB/s  cpu  0.57 s
direct  1 thread  bs=65536K                  4.0 GiB    2.80 s   1.43 GiB/s  cpu  0.59 s
direct  2 threads bs=1024K                   8.0 GiB    5.21 s   1.54 GiB/s  cpu  0.99 s
direct  2 threads bs=4096K                   8.0 GiB    3.71 s   2.15 GiB/s  cpu  1.00 s
direct  2 threads bs=16384K                  8.0 GiB    3.29 s   2.43 GiB/s  cpu  1.12 s
direct  4 threads bs=1024K                   8.0 GiB    3.37 s   2.37 GiB/s  cpu  1.00 s
direct  4 threads bs=4096K                   8.0 GiB    2.80 s   2.86 GiB/s  cpu  1.03 s
direct  4 threads bs=16384K                  8.0 GiB    2.83 s   2.83 GiB/s  cpu  0.83 s
direct  8 threads bs=1024K                   8.0 GiB    3.41 s   2.34 GiB/s  cpu  1.05 s
direct  8 threads bs=4096K                   8.0 GiB    2.53 s   3.17 GiB/s  cpu  1.15 s
direct  8 threads bs=16384K                  8.0 GiB    2.59 s   3.09 GiB/s  cpu  0.57 s
buffered cold read() bs=1M default readahead 3.0 GiB    7.32 s   0.41 GiB/s  cpu  0.74 s
buffered warm read() bs=1M                   3.0 GiB    0.36 s   8.42 GiB/s  cpu  0.32 s
buffered cold read() bs=1M FADV_SEQUENTIAL   3.0 GiB    5.08 s   0.59 GiB/s  cpu  0.68 s
buffered cold read() bs=16M FADV_SEQUENTIAL  3.0 GiB    4.98 s   0.60 GiB/s  cpu  0.67 s
mmap cold touch default                      3.0 GiB    5.54 s   0.54 GiB/s  cpu  0.43 s
mmap cold touch MADV_SEQUENTIAL              3.0 GiB    5.80 s   0.52 GiB/s  cpu  0.41 s
mmap cold touch MADV_WILLNEED                3.0 GiB    5.52 s   0.54 GiB/s  cpu  0.42 s
mmap cold MAP_POPULATE (no touch)            3.0 GiB    7.05 s   0.43 GiB/s  cpu  0.51 s
mmap warm touch default (minor faults)       3.0 GiB    0.33 s   9.13 GiB/s  cpu  0.08 s
mmap warm MAP_POPULATE + touch               3.0 GiB    0.83 s   3.62 GiB/s  cpu  0.14 s
mmap warm copy -> prefaulted anon 4K         3.0 GiB    0.82 s   3.67 GiB/s  cpu  0.32 s
mmap warm MAP_POPULATE copy -> anon 4K       3.0 GiB    0.50 s   5.98 GiB/s  cpu  0.40 s
memcpy anon -> anon 4K (1 thread)            8.0 GiB    0.83 s   9.69 GiB/s  cpu  0.75 s
mmap warm copy -> prefaulted anon 2M THP     3.0 GiB    0.95 s   3.17 GiB/s  cpu  0.38 s
mmap warm MAP_POPULATE copy -> anon 2M THP   3.0 GiB    0.55 s   5.45 GiB/s  cpu  0.48 s
memcpy anon -> anon 2M THP (1 thread)        8.0 GiB    0.94 s   8.54 GiB/s  cpu  0.91 s
first touch 2 GiB anon 4K pages              2.0 GiB    1.64 s   1.22 GiB/s  cpu  1.22 s
first touch 2 GiB anon MADV_HUGEPAGE         2.0 GiB    1.48 s   1.35 GiB/s  cpu  1.23 s
```

What this says:

- **The cold page-cache path is the slowest thing in the whole chain**, slower than the 1 GB/s
  upload we started with. Every hint I tried left it at 0.4–0.6 GiB/s. Direct reads with eight
  threads are 5–8× faster.
- **A loader that maps the file and copies tensors is paying twice when cold** (slow readahead,
  then a host copy) **and once when warm** (3.7 GiB/s for the copy alone, a third of the link).
- **Making a new staging buffer is expensive on a machine under memory pressure** (1.2 GiB/s
  just to touch it). Keep one ring for the life of the process.
- Not measured: write speed (needed for saving state to disk), `io_uring`, `hugetlbfs`, `mlock`.
  The 172 MB/s reported while creating the synthetic file was limited by the cipher generating
  the data, not by the drive.

### 3.3 How compressible are quantised weights? [M]

Public files only. For each block format I split the block into its fields (scale words,
packed scales, the quantised values) and computed the order-0 entropy of each field as a
fraction of the bits it occupies. "Per-field ideal" is the size a perfect order-0 coder would
reach with a separate table per field, as a fraction of the original. The three compressor
columns are real output sizes on a sample (zstd -3 on up to 32 MiB, zstd -19 and xz -6 on up to
8 MiB, one thread). At most 256 MiB per format per file was analysed. Raw output is in
`entropy.out` from the command above.

| File | Format (share of tensor bytes) | Per-field ideal | zstd -3 | zstd -19 | xz -6 |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M Q4_0 | Q4_0 (65 %) | 0.926 | 0.945 | 0.947 | 0.954 |
| SmolLM2-135M Q4_0 | Q8_0 (33 %) | 0.922 | 0.938 | 0.946 | 0.954 |
| SmolLM2-135M Q8_0 | Q8_0 (100 %) | 0.940 | 0.940 | 0.946 | 0.954 |
| SmolLM2-135M F16 | F16 (100 %) | 0.662 | 0.769 | 0.767 | 0.718 |
| SmolLM2-1.7B Q4_K_M | Q4_K (73 %) | 0.956 | 0.979 | 0.979 | 0.981 |
| SmolLM2-1.7B Q4_K_M | Q6_K (27 %) | 0.971 | 1.000 | 0.999 | 0.999 |
| Llama-3.2-1B IQ3_M | IQ3_S (57 %) | 0.994 (whole bytes) | 1.000 | 1.000 | 1.000 |
| Llama-3.2-1B IQ3_M | Q6_K (33 %) | 0.969 | 1.000 | 0.995 | 0.998 |
| Llama-3.2-1B IQ3_M | Q4_K (10 %) | 0.957 | 0.977 | 0.978 | 0.981 |

Inside a Q4_K block the 4-bit values carry 0.966 of their stored bits, the packed scales 0.89–0.91
and the two half-float scale words 0.81–0.83. In Q6_K the low nibbles carry 0.996.

What this says:

- **K-quant and IQ blocks are within 0–4.5 % of incompressible.** General compressors get 0–2 %.
  A purpose-built per-field entropy coder could get about 4 % on Q4_K and 3 % on Q6_K. IQ3_S,
  the format of most of the coder model's expert bytes, gave 0.6 % by whole-byte entropy; I did
  not split its fields.
- The older Q4_0 and Q8_0 formats give 5–8 %. Neither production model uses them for anything
  large [H].
- A cold load is disk-bound at 3.4 GB/s. A 4 % smaller file saves about 0.2 s of a 5.6 s load
  [C], and costs a decoder kernel plus card memory for the compressed copy while decoding. Not
  worth building.
- The F16 file compresses to 0.66–0.77, but this particular file has zero low mantissa bits (its
  low byte carries only 0.625 of 8 bits, which is what a model stored at lower precision and
  widened to F16 looks like), so it overstates what ordinary F16 or BF16 weights give. The one
  large float tensor we have, the voice model's 1.61 GB BF16 token table, stays on the host in
  design A and is never uploaded whole.

### 3.4 How much do related files share? [M]

SHA-1 of every tensor's bytes, compared across five quantisations of SmolLM2-135M. Raw output is
in `dedup.out` from the command above.

| File | Shares with Q4_K_M | Which tensors |
| --- | ---: | --- |
| Q5_K_M (105 MiB) | 40.1 MiB, 38.1 % | Q8_0 30.3 MiB, Q6_K 9.7 MiB, F32 0.1 MiB |
| Q4_0 (86 MiB) | 28.8 MiB, 33.5 % | Q8_0 28.7 MiB, F32 0.1 MiB |
| Q8_0 (136 MiB) | 30.4 MiB, 22.3 % | Q8_0 30.3 MiB, F32 0.1 MiB |
| F16 (257 MiB) | 0.1 MiB, 0.1 % | F32 norm vectors only |

Two quantisations of the same model share every tensor that the quantiser happened to store in
the same format (here the Q8_0 token table and some Q6_K matrices). This sample is a best case:
the same weights at different mixes. It says nothing about fine-tunes, where the values differ.
For the voice model, eng-arch's header comparison of the stock and edited builds found the same
names and shapes with 45 tensors changed in type; whether the other tensors hold identical bytes
is not established [H: the header notes say "type equality alone cannot establish unchanged values"].
A hash per tensor in the load index would answer that for any pair at load time and let the
engine keep one device copy of each identical tensor. Our two production models are different
families and share nothing.

## 4. What the two real models look like to a loader

From file headers read by eng-arch and eng-weights [H], with my arithmetic [C]. Bits per weight
used: IQ3_S 3.4375, IQ4_XS 4.25, Q4_K and IQ4_NL 4.5, Q6_K 6.5625.

### Coder model (41 blocks, 256 experts per block, 8 used per token)

| Part | Bytes | Share of 18.9 GB | Read per token |
| --- | ---: | ---: | --- |
| Expert banks, blocks 0–23 (gate and up IQ3_S, down Q4_K) | 9.16 GB | 48 % | 8 of 256 experts per block |
| Expert banks, blocks 24–39 (gate and up IQ4_XS, down Q4_K) | 6.98 GB | 37 % | 8 of 256 |
| Expert banks, block 40 (the multi-token-prediction draft block, Q4_K) | 0.45 GB | 2.4 % | only when drafting |
| Output head, 248,320 rows × 2048, Q6_K | 0.42 GB | 2.2 % | all of it |
| Token rows, 248,320 × 2048, IQ4_NL | 0.29 GB | 1.5 % | one 1,152-byte row |
| Everything else (attention, shared experts, mixers, norms) | about 1.6 GB | 8.5 % | all of it |
| Lookup table, 160 M rows × 128, on the host | 11.5 GB | - | 16 rows |

One expert is three slices: 1.49 MB in blocks 0–23 and 1.70 MB in blocks 24–39. One token
selects 8 × 40 = 320 experts, 504 MB in total, which is 3.1 % of the main expert bytes.

State per conversation [H: eng-arch/SPEC.md, capacity arithmetic]: 113 MiB of recurrent state
(fixed size), plus 46,080 bytes per token for the 18 indexed-attention blocks at 16 bits.

| Coder context kept | State on the card |
| ---: | ---: |
| 8,000 tokens | 0.49 GB |
| 16,000 | 0.86 GB |
| 32,000 | 1.59 GB |
| 64,000 | 3.07 GB |
| 128,000 | 6.02 GB |

### Voice model (40 blocks, 28 of them with 512 experts, 10 used per token)

| Part | Bytes | Where |
| --- | ---: | --- |
| 56 expert banks | 32.74 GB | host RAM |
| Token rows, BF16, 6,144 bytes each | 1.61 GB | host (upload one row per token) |
| Everything else | 2.84 GB | card |

One token selects 639 MB of expert bytes with no reuse between layers [H]. State: 1,280 bytes
per attention block per token over 8 blocks, so 10,240 bytes per token [H: header notes, upstream
planner], which is 0.16 GB at 16,000 tokens and 0.67 GB at 65,536, plus recurrent state for 32
blocks that I have no size for.

## 5. Findings by topic

### 5.1 Host to device

The link gives 11.26 GB/s from pinned memory [M-gpu]. Anything slower is our own overhead:
unpinned source memory, small per-tensor copies, or a host copy in between. The target design is
a fixed ring of pinned slots allocated once. Readers fill slots straight from disk; each filled
slot is queued with `cuMemcpyHtoDAsync` to its final offset in the arena; a slot returns to the
ring when its copy completes (`cuStreamQuery` or an event). No tensor is ever copied host to
host. To make that possible the arena should be laid out in file order for the bytes that go to
the card, so one slot maps to one contiguous device range.

### 5.2 Storage to host

Use `O_DIRECT` with 4 KiB-aligned offsets, lengths and buffers, 4–16 MiB per read, eight reader
threads. Do not use the page cache for a cold load. Do use it when `mincore` says the range is
already cached, since a warm read is 8 GiB/s [M]. The loader can decide per 16 MiB range.

Both model files together exceed RAM, so the page cache cannot keep both warm, and it does not
need to: the voice model's banks must be in RAM anyway (lock them), and whatever is resident on
the card does not need a second copy in host RAM. Ollama reaches the same conclusion and turns
`mmap` off for fully offloaded models (PRIOR-ART.md 3.8).

### 5.3 Storage straight to the card

Not available on a 3090 and not useful here (section 2.3).

### 5.4 Loader designs

Every fast loader has the same four parts: a flat file with an index, direct reads in large
blocks from several threads, a pool of pinned buffers, asynchronous copies. GGUF already is a
flat file with an index and 32-byte-aligned tensors, so we need no new checkpoint format. We need
a small load plan computed from the header: a list of (file range, device offset, priority).

### 5.5 Not reloading

Section 6, design A. The second idea is that immutable weights never need to be copied back from
the card. "Suspending" weights is freeing them. Only state needs saving.

### 5.6 Smaller transfers

Quantised blocks are close to incompressible (3.3). Sharing identical tensors between related
models is real but only helps between variants of one model (3.4).

### 5.7 State

ServerlessLLM moves tokens and recomputes because its copies cross a network. On one machine the
numbers go the other way: 0.86 GB of coder state at 16,000 tokens takes under 0.1 s at the
measured card-to-host rate of 10.22–10.61 GB/s [C from M-gpu: 1,055,609,824 bytes into pinned
memory in 16 MiB chunks], while re-reading 16,000 tokens takes many seconds at any plausible prefill speed. Two
details matter:

- The attention cache only grows. Copy new rows to the host in the background as they are
  written (write-behind). A suspend then only has to flush the tail.
- Recurrent state is overwritten at every token and cannot be rolled back. Keep a snapshot at
  each turn boundary (113 MiB for the coder model, about 10 ms on the link [C]). That also gives
  prefix reuse for recurrent models, which a plain cache truncate cannot.

### 5.8 What Blood gives us

- **Linear handles** [S: `blood guide ownership`]. A `linear` value must be consumed exactly once
  or the program does not compile. Make pinned buffers, device chunks, mapped files and saved
  state linear. A model then cannot be dropped while a copy into it is in flight, a pinned slot
  cannot be reused before its copy has completed, and a suspended conversation cannot be resumed
  twice or forgotten. The residency states become types: `load` consumes a `Cold` and returns a
  `Resident`; `suspend` consumes a `Slot` and returns a `Suspended`.
- **Effects** [S: `blood guide effects`]. Functions name the services they need. The decode path
  can be written to need only the GPU driver service, so it cannot reach the filesystem or the
  network by accident; the loader needs the filesystem and the driver; the planner needs nothing
  and is testable without a card.
- **Allocation budgets** [S: `blood guide perf`]. `@budget(max_heap_allocs: 0,
  max_buffer_copies: 0)` on the per-token path and on the ring's fill-and-submit step traps if
  either ever allocates or copies a buffer. This is a run-time trap, not a compile-time proof.
- **One process owns everything.** One CUDA context (each extra process costs about 258 MiB of
  card memory for the context alone [M-gpu: eng-gpu/README.md, measured on a tiny test]), one
  pinned ring, one arbiter for card bytes and host bytes, and kernels compiled once. Switching
  models never pays process start, context creation or kernel compilation, which are part of
  today's 55–90 s.

## 6. Designs

### Design A: both models resident, with an elastic share for experts

Goal: no swap at all between the coder and the voice model.

**The budget.** All in GB (10⁹ bytes). Weights from section 4.

| Item | On the card | Note |
| --- | ---: | --- |
| Coder weights as they are today | 18.90 | [H] |
| − coder token rows to the host | −0.29 | one 1,152-byte upload per token; cost negligible [C] |
| − coder draft block 40 | −0.47 | only if drafting stays off; otherwise keep it |
| Voice weights without token rows or expert cache | 2.84 | [H] |
| Coder state at 16,000 tokens | 0.86 | [C from H] |
| Voice state at 16,000 tokens | 0.16 + recurrent | [C from H]; recurrent size unknown |
| Workspace, kernels, scratch | 0.3 | [G] |
| **Total** | **22.30** | 23.06 if the token rows and draft block stay on the card |

**Does it fit?** `nvidia-smi` read 22,355 MiB free on the emptied card with `nvidia-smi`,
and between 21,833 and 22,392 MiB across attempts; the desktop holds the rest. In decimal units
that is 23.44 GB (range 22.89–23.48 GB) [C].

| Free on the card | Spare after the 22.30 GB budget | Extra coder context that buys, no eviction |
| ---: | ---: | ---: |
| 22,355 MiB = 23.44 GB | 1.14 GB | about 24,000 tokens, so about 40,000 in total |
| 21,833 MiB = 22.89 GB (worst seen) | 0.59 GB | about 12,000 tokens, so about 28,000 in total |

**From inside the process** [M-gpu, measured in the second window]: after creating the context,
loading the core kernels and a 4-byte arena, `cuMemGetInfo` reported 23,266,197,504 bytes free
of 25,077,743,616 total. That is 23.27 GB, 0.17 GB less than the outside reading because the
context and kernels are already paid for. With a fixed 512 MiB reserve the engine can use
22.73 GB, which leaves 0.43 GB over the 22.30 GB budget, or about 9,000 more coder tokens (about
25,000 in total) before anything is evicted [C].

So both models fit at 16,000 tokens of context each with nothing evicted [C from H and M-gpu],
with a thinner margin than the outside reading suggested. Three cautions:

1. The margin is 2.5–5 % of the card. The workspace figure (0.3 GB) is my guess and the voice
   model's recurrent state is not counted because I have no size for it.
2. eng-gpu's session currently refuses an arena larger than 90 % of free memory
   [S: eng-gpu/SESSION.md]. 90 % of 23.44 GB is 21.1 GB, less than this budget. Design A needs
   that rule changed to a fixed reserve (a few hundred MiB) [G].
3. The desktop's share moves (the free reading varied by 559 MiB), so the engine must read free
   bytes at start and size the coder's expert share from it, not from a constant.

Beyond about 40,000 coder tokens, or with drafting on, something has to give. Every extra 16,000
coder tokens costs 0.74 GB.

**The pressure valve: evict cold experts.** The coder's main expert banks are 16.14 GB, 85 % of
its footprint, and each token uses 3.1 % of them. Freeing 1 GB means taking 6.2 % of experts off
the card (16 of 256 per block); 2 GB is 12.4 % (32 per block); 3 GB is 18.6 % (48 per block) [C].

What a miss costs. When the router picks an expert that is not on the card, fetch it from pinned
host memory: 1.5–1.7 MB at 11.26 GB/s is 0.13–0.15 ms on the wire [C from M-gpu], call it
0.2–0.3 ms with overheads [G]. With 320 selections per token:

| Miss rate | Added time per token [C, G] | Slowdown at 40 tokens/s | at 80 tokens/s |
| ---: | ---: | ---: | ---: |
| 0.5 % | 0.3–0.5 ms | 1–2 % | 3–4 % |
| 1 % | 0.6–1.0 ms | 3–4 % | 5–8 % |
| 5 % | 3.2–4.8 ms | 13–19 % | 26–38 % |
| 10 % | 6.4–9.6 ms | 26–38 % | 51–77 % |

The coder's real speed in our engine is not known yet; substitute it when it is.

What miss rate goes with what eviction. Unknown, and it is the second number to get. If the
router used experts uniformly, evicting 12 % would give 12 % misses and the design would be poor.
Real routers are skewed. The only data point is for the voice model's upstream engine: 10,023 of
14,336 expert slots resident (70 %) gave a 90.9 % hit rate [H], so 30 % evicted cost
9.1 % misses, a third of the uniform figure. If the coder behaves the same, 12 % evicted would
mean about 4 % misses [G]. An adaptive cache (evict least recently used) should beat a static
choice because code and chat use different experts [G].

Other things that could come off the card, and why I rank them lower:

| Candidate | Frees | Cost |
| --- | ---: | --- |
| Coder token rows to the host | 0.29 GB | none measurable; do it |
| Draft block 40 | 0.47 GB | loses drafting speed-up, whose size is unknown; free if drafting is off |
| State sized to the real context | 0.74 GB per 16,000 tokens not reserved | none; grow in pages |
| Cold experts | 1 GB per 16 experts per block | table above; needs the router histogram |
| Output head (0.42 GB) | - | Every token reads all of it. On the CPU it is a 248,320 × 2048 product per token, tens of milliseconds [G]. Leave it. |
| 8-bit attention cache | half the per-token state | quality risk, needs its own test [G] |
| Desktop off the 3090 | whatever the compositor holds | the CPU has an integrated GPU; a system change outside this project |

**Host RAM in this design** [C]: voice banks 32.74 GB and voice token rows 1.61 GB locked;
coder token rows 0.29 GB; host copies of evicted coder experts, at most 3 GB; the 11.5 GB lookup
table mapped and left to the page cache (16 rows per token, so its hot set is small). About
38 GB locked out of 62. The machine had 25 GB in use by other programs when I looked [M], so this
is tight, and the lock limit must be raised from 7.8 GiB.

**eng-gpu needs**

```blood
// A pool of equal-size device slots for experts, plus a device table expert -> slot (or "absent").
pub fn Session.expert_pool(mut s: Session, slot_bytes: u64, slots: u64) -> ExpertPool
pub fn ExpertPool.place(mut p: ExpertPool, mut s: Session, block: u32, expert: u32, src: Pinned.Slice) -> Slot
pub fn ExpertPool.evict(mut p: ExpertPool, block: u32, expert: u32)
// Routing returns the chosen ids to the host only when at least one is absent.
pub fn Session.route(mut s: Session, block: u32, x: DevicePtr<f32>) -> Routed   // { ids, weights, missing }
// The existing gather kernel, reading bank offsets through the table instead of id * bank_bytes.
pub fn Session.gather_slots(mut s: Session, pool: ExpertPool, routed: Routed, x: DevicePtr<f32>, y: DevicePtr<f32>)
```

`gather_matrix` already takes 64-bit bank byte offsets and returns zeros for invalid ids
[S: eng-gpu/SESSION.md], so the table is a small change to the kernel's addressing.

**Server needs**

```blood
pub fn Engine.set_budget(mut e: Engine, model: ModelId, device_bytes: u64)   // shrink or grow, no unload
pub fn Engine.residency(e: Engine, model: ModelId) -> Residency              // bytes on card, hit rate, misses/token
```

and a router that allows two holders at once. The arbiter gives the model that is generating the
larger share and moves experts in the background while the other model is idle.

**Numbers needed to decide**

1. Free bytes as the process sees them after creating its context (`cuMemGetInfo`); the
   `nvidia-smi` reading of 22,355 MiB is taken from outside.
2. Coder router histogram: for a few thousand tokens of real coding and chat prompts, which
   experts each block picks. From it, the miss rate for every cache size. This can be produced on
   the CPU by the eng-q4-moe reference path, slowly, with no GPU.
3. Coder tokens/s fully resident, and the measured cost of one miss (E5).
4. Voice tokens/s with all experts on the CPU in our engine, since upstream's 69 is for their
   build.
5. Real context lengths in use for both models.

### Design B: warm switch in seconds (any model in or out)

For a third model, or when design A cannot hold a long context. Expected times for the 18.9 GB
coder model [C]:

| Source of the bytes | Rate | Time |
| --- | --- | ---: |
| Today, process swap | - | 55–90 s |
| Today, in-process upload | 1.0 GB/s (project fact) | 18.7 s |
| NVMe, cold, 8 direct readers into the ring | 3.40 GB/s [M] | 5.6 s |
| Page cache, warm, staged with one host copy | 6.31 GB/s [M-gpu] | 3.0 s |
| Pinned host copy already in RAM | 11.26 GB/s [M-gpu] | 1.7 s |

The voice model's card part is 2.84 GB: 0.8 s cold, 0.25 s from RAM [C].

#### Measured: the full-size switch [M-gpu]

A window run put the real weights of both models through `eng-load` and eng-gpu's staging
in one process on 31 Dec 2026 (one run, 2 direct readers, a ring of 8 slots of 16 MiB, log kept
outside the repository). The first, middle and last bytes of
every span were checked on the card after each load.

| Load | Bytes | Time | Rate | My estimate above |
| --- | ---: | ---: | ---: | ---: |
| Coder + loop, direct reads (page cache bypassed) | 18.67 GB | 6.54 s | 2.86 GB/s | 5.6 s |
| Voice core, direct reads | 2.84 GB | 0.81 s | 3.49 GB/s | 0.8 s |
| Coder + loop, buffered, file not yet cached | 18.67 GB | 21.61 s | 0.86 GB/s | - |
| Voice core, buffered, first fill | 2.84 GB | 1.11 s | 2.56 GB/s | - |
| Coder + loop, buffered, file cached | 18.67 GB | 2.91 s | 6.41 GB/s | 3.0 s |
| Voice core, buffered, file cached | 2.84 GB | 0.47 s | 6.07 GB/s | 0.25 s |

- Both models were resident together: 21,511,557,760 bytes of weights in an arena of
  22,831,557,760, leaving 1.32 GB for state and workspace. The weights are 0.23 GB less than
  the 21.74 GB estimated in design A.
- Switching between two resident models is bookkeeping: 1,000 activations took 16 µs in total,
  and an unload took 1 to 13 µs.
- A cold load through the page cache is 3.3 times slower than direct reads (21.6 s against
  6.5 s), so direct reads are the right default for a file that is not cached, and buffered
  reads for one that is (2.9 s).
- The cold coder load came in 0.9 s over the estimate: 2.86 GB/s against the 3.40 GB/s that
  eight readers reached on a synthetic file. The run used two readers on a busy machine, and
  the disk-only bench of `eng-load` gave 2.5 to 3.3 GB/s for one to eight readers under similar
  load, so the disk, not the card, is still the limit.
- The process held 281 MiB of host memory at its peak: the loader stages through its ring and
  never keeps a copy of the model in RAM.
- Against today's 55–90 s process swap: 6.5 s when the file is cold, 2.9 s when it is cached,
  and effectively zero when both models stay resident.

Not measured in this run: the pinned-host-copy row (1.7 s), any generation during or after the
load, and repeat runs.

Unloading is instant for weights: free the device chunks. State follows design C.

**eng-gpu needs**

```blood
pub linear struct Ring          // N pinned slots of slot_bytes, allocated once per process
pub fn ring(slots: u64, slot_bytes: u64) -> Ring needs { Driver, std.Unsafe } fails { Error }
pub fn Ring.take(mut r: Ring) -> Slot                      // blocks until a slot's last copy has completed
pub fn Session.upload_async(mut s: Session, offset: u64, move slot: Slot, len: u64, stream: Stream)
pub fn Session.stream(mut s: Session) -> Stream
pub fn Stream.idle(st: Stream) -> bool                     // cuStreamQuery
pub fn plan_gguf_load(bytes: [u8], c: forward.Config, order: Order) -> Vec<Range>   // file range -> device offset
```

The reader side is plain Blood: eight tasks, each `pread`s with `O_DIRECT` into the slot it took.
`O_DIRECT` and `pread` on an aligned pinned pointer need two libc symbols through FFI if the
standard library does not expose the flag; I did not check that.

**Server needs**: `load` returns a stream of progress events (bytes done, bytes total, ready to
generate) so a waiting client sees "loading 40 %" instead of a stalled connection; llama-swap
does this (PRIOR-ART.md matrix, "Loading progress").

### Design C: suspend and resume a model with its conversation

Goal: a model that was pushed off the card comes back and continues mid-conversation without
reading the prompt again.

1. While generating, mirror new attention-cache rows to a pinned host buffer every N tokens
   (write-behind on a second stream). Cost per token: 46 KB for the coder model, nothing
   noticeable [C].
2. At each turn boundary, snapshot the recurrent state to the host (113 MiB, about 10 ms [C]).
3. Suspend: flush the tail of the cache, snapshot the recurrent state, free the state arena.
   Under 20 ms if the mirror is current; under 0.1 s for 0.86 GB if it is not [C].
4. Resume: upload the state (0.86 GB in under 0.1 s [C]), then continue. If the weights also
   left the card, design B or D brings them back first.
5. Disk tier: write suspended state to a file with direct I/O when host RAM is needed or on
   shutdown. Write speed is not measured; assume the drive's sequential rate [G]. One file per
   slot: a header (model hash, token ids, positions, block layout) and the raw arena bytes.

A state file is only valid for the exact weights and arena layout that made it, so the header
carries a hash of the model's tensor index and the engine's layout version.

**eng-gpu needs**

```blood
pub fn Session.download_pinned(mut s: Session, offset: u64, mut dst: Pinned.Slice, stream: Stream)
pub fn Device.state_ranges(d: Device) -> Vec<Range>        // which arena bytes are state, and how much is live
pub fn Device.suspend(move d: Device, mut ring: Ring) -> Suspended    // linear; weights may stay or go
pub fn Suspended.resume(move s: Suspended, mut ring: Ring) -> Device
```

This requires the arena to keep weights and state in separate ranges, which is also what vLLM's
tagged allocator does [S].

**Server needs**: `Slot.suspend() -> Token`, `resume(Token)`, `save(Token, path)`,
`load_state(path)`; llama.cpp's slot save and restore endpoints are the reference shape
(PRIOR-ART.md 3.2).

### Design D: start generating before the upload finishes

Order the load plan by first use, and let generation chase the upload.

For a dense model: token rows (or keep them on the host), block 0, block 1, …, head. The forward
pass for the first prompt chunk can start on block 0 as soon as it has landed and waits at the
first block that has not. At 3.4 GB/s cold this only helps when the prompt is long enough that
prefill time is comparable to load time.

For the coder model it is much better, because of the experts:

1. Load the non-expert core: about 2.0 GB once token rows stay on the host. 0.6 s cold from
   disk, 0.2 s from RAM [C].
2. Start generating. Each block's router names 8 experts; any that are absent are fetched right
   then (design A's miss path), from RAM if a host copy exists or from disk with a direct read
   of three ranges. The first token needs 504 MB: 0.15 s from disk, 0.05 s from RAM [C].
3. Meanwhile the background loader streams the remaining experts in, most-used first if a usage
   histogram from earlier sessions exists, otherwise in file order. The whole model is in after
   the usual 5.6 s.

First token about 0.8 s after a cold start [C, G], and it combines with design C: a resumed
conversation has no prompt to re-read, so the only experts it needs are the ones its next tokens
pick. A long fresh prompt is different: its tokens together select most experts, so prefill
turns into a full load and the gain shrinks to the overlap [G].

The file already stores each bank as 256 consecutive experts, so one expert is a contiguous range
in each of three tensors [H: shapes `[2048,512,256]` and `[512,2048,256]`]. Direct reads need the
covering 4 KiB-aligned range.

**eng-gpu needs**: design A's pool and design B's ring, plus `Order.FirstUse` in the planner and
a per-block "ready" flag the forward pass can wait on.

**Server needs**: report "ready to generate" before "fully loaded", and keep accepting the
request while the load completes.

#### Design D in code: the staged load order (package `eng-stage`, on top of `load.plan`)

This page is the design as agreed with the owners of the expert pool and the GPU expert layer
[G]. The package now exists in scratch with CPU tests on fabricated layouts; nothing here has
run against a GPU or been timed.

**Input: a layout.** Each architecture binds its file once and hands over plain numbers, so the
ordering layer never parses a model file and never reads weight bytes:

- `core`: a list of `load.Span`s for every tensor needed to run any token except the expert
  banks (norms, attention, routers, head, and whatever the architecture keeps on the card).
- `banks`: one `Bank { block, file_offset, stride, experts, dst_offset }` per expert tensor. A
  block has two or three of them (up, down, and sometimes gate). Expert `id` of that tensor is
  the `stride` bytes at `file_offset + id * stride`, and its default home is
  `dst_offset + id * stride`.

Qwen4's layout comes from its bound layout and Nano's from `Placement.expert_span`; both reduce
to this shape because every bank stores its experts as equal consecutive ranges [H].

**Unit.** One expert of one block, `(block, id)`, is the unit of loading: all its bank ranges
travel together, because an expert with only its up matrix on the card is useless.

**Stages.** Stage 0 is `core`. After it lands the model can run any token, taking the miss path
for every expert. Stages 1..n are the units in hotness order, cut into batches of a chosen byte
size (default 256 MiB, about 0.1 s of disk time), each batch a list of spans ready for
`load.plan`. Hotness is a count per unit; ties and units with no count keep file order, so with
no histogram the order is plain file order and the reads stay sequential.

**Tracker.** A small state machine with three states per unit: waiting, in flight, resident.

| Call | Meaning |
|---|---|
| `core()` | the stage 0 spans |
| `next_stage()` | the hottest waiting units, up to the byte limit, now in flight; none when nothing waits |
| `demand(block, id)` | the router wants this expert now. Answers `Resident`, `InFlight`, or `Load(parts)`, which moves the unit to in flight ahead of its turn |
| `landed(units)` | the copies for these in-flight units completed; they are resident |
| `failed(units)` | their load failed or was cancelled; they wait again and can be retried |
| `taken(units)` | someone else loaded these waiting units (the pool filling a miss from host bytes); they are resident and leave the queue |
| `evicted(block, id)` | the pool dropped it; it waits again |
| `is_resident(block, id)` | a plain lookup |

Each `Part` of a stage or a demand names its unit, the index of its bank (so the caller knows
whether the bytes are the up, down or gate matrix) and its span. Stage parts are sorted by file
offset so `load.plan` merges neighbouring experts into slot-sized reads.

**Who owns what.** Where a pool smaller than the bank exists (the voice model), the pool stays
the record of what is on the card and does its own eviction; the tracker owns what is waiting
and what to stage next. The composer reports the pool's fetches with `taken` and its evictions
with `evicted`, and feeds background stages into empty pool slots only, between forward calls,
stopping when no slot is empty. Where every expert is resident and there is no pool (the coder
model today), the tracker's `is_resident` is the only record.

A unit's spans are handed out exactly once per trip to the card: `demand` removes it from the
waiting queue, so `next_stage` cannot issue it again, and a unit that is in flight answers
`InFlight` instead of a second set of spans. That is the whole queue-jump rule. The tracker
holds no GPU state and takes no locks; the engine calls it from the thread that owns the load.

**Destinations.** With every expert resident (design A at full share) a unit lands at its bank's
`dst_offset + id * stride`. With a smaller pool the pool picks the slot, so the engine rewrites
`dst_offset` on the parts it gets; the tracker only decides what to load and when.
`stage.layout(tensors)` builds a layout from header facts alone (name, file offset, length,
expert count), packing destinations in the order given.

**Routing histogram.** A text file the CPU engines can write today, one line per unit:

```
hemo-routing 1
<block> <expert id> <count>
```

Lines may repeat and are summed, so a recorder can append a session's counts without reading
the file first. Unknown blocks or ids are ignored on read, so a histogram from another
quantisation of the same model still works. One file per model and user.

**Tests** [M, CPU, fabricated layouts, 7 of 7 passing]: stages plus queue jumps hand out every
layout byte exactly once over 8 seeded interleavings (and the test fails when the queue-jump
rule is removed); stage 0 equals the core list and a core that overlaps a bank is refused; the
order follows the counts; every state change; the histogram survives a write and read; a layout
built from the voice model's test-file sizes gives 5 stages of 256 MiB. An eighth test binds the
real header of the voice model's small test file (no weight values read) and checks the plan
against the binding: core bytes, the ranges of a demanded expert, and the bank total. Not
tested against the full-size files of either model.

**Not in this layer**: choosing what to evict (the pool's job), prefetching by predicted route,
and any timing. First-token time stays the estimate above until the full-size switch test.

### Measured: how the voice model's router behaves [M, from one recorded run]

The recorder (`eng-routing`) captured every expert pick of the real voice model on the card for
12 varied prompts (`tools/routing/prompts.txt`) through its chat template, with 32
tokens generated after each: 830 tokens, 28 expert blocks, 10 picks a block, 232,400 picks.
The trace is not in the repository (it comes from private weights). Analysis is CPU only:
`eng-routing`'s table tool and `tools/routing/predict.py`.

**The sample is small and narrow.** Twelve prompts; 55 % of the tokens are prompt text; the
generated part of every prompt is the opening of the model's thinking, which mostly restates
the prompt; the chat template's own tokens repeat in every prompt, which makes reuse look
better than it is; generation did not stop at end of turn (none was reached in 32 tokens).
Read every figure as a first look.

**Routing is broad.** In 830 tokens the router used 9,990 of the 14,336 experts (70 %). There
is no small hot set: the most-used 16 experts of a block cover 30 % of its picks, the most-used
64 cover 61 %.

**Pool size against misses** (one least-recently-used pool per block, replayed with the GPU
pool's rule; "prewarmed" starts with this same trace's most-used experts, the best case):

| Slots a block | Card memory | Misses, empty start | Misses, prewarmed | Fetched per token |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.8 GB | 68.2 % | 68.2 % | 436 MB |
| 16 | 1.2 GB | 59.5 % | 59.4 % | 380 MB |
| 32 | 2.4 GB | 46.0 % | 45.9 % | 294 MB |
| 64 | 4.8 GB | 35.0 % | 34.8 % | 224 MB |
| 128 | 9.7 GB | 22.1 % | 21.4 % | 141 MB |
| 224 | 17.0 GB | 9.9 % | 8.1 % | 63 MB |
| 256 | 19.4 GB | 8.0 % | 5.7 % | 51 MB |
| 320 | 24.2 GB | 5.4 % | 2.1 % | 34 MB |
| 384 | 29.1 GB | 4.6 % | 0.7 % | 30 MB |
| 512 | 38.8 GB | 4.3 % | 0 | 27 MB |

Card memory is slots × 28 blocks × 2,703,360 bytes, the measured size of one pool slot [M-gpu].
It is larger than an expert's own bytes because every slot is sized for the widest block.
Fetched per token is the empty-start miss rate × 280 picks × 2.284 MB [C].

- 10 % misses needs about 224 slots (17.0 GB) and 8 % about 256 (19.4 GB). 5 % needs more than
  320 and, with prewarming, 1 % about 384; neither fits on the card even alone.
- Beside the coder model there is room for roughly 10 to 16 slots. At that size six or seven
  of every ten picks miss, and prewarming changes nothing (59.5 % against 59.4 %): the pool
  turns over within a token or two.
- So with both models resident the voice model fetches about 380 to 440 MB of experts per
  token whatever is prewarmed. The fetch path itself has to be fast: at the measured
  11.26 GB/s from pinned memory that is 34 to 39 ms a token, at 6.3 GB/s through a staging copy
  60 to 70 ms [C from M-gpu]. Transfer alone then caps the both-resident voice model at about
  26 to 29 tokens/s from pinned memory, or 14 to 17 through a staging copy, before any kernel
  time, unless the math for missed experts stays on the host.
- Prewarming a hot set does help the first token only when the pool is large (224 slots or
  more), which is the voice-only case.

**Prediction** (each table trained on half the prompts and scored on the other half, both
ways; the baseline guesses the block's most-used experts):

| What is guessed | Guesses | Co-use table | Hottest only | Gain |
| --- | ---: | ---: | ---: | ---: |
| Block L+1 from block L, same token | 10 | 38.6 % | 21.4 % | +17.2 |
| | 20 | 52.9 % | 31.9 % | +21.1 |
| | 40 | 64.9 % | 44.9 % | +20.0 |
| Block L+2 from block L, same token | 10 | 38.4 % | 21.9 % | +16.5 |
| | 20 | 53.1 % | 32.5 % | +20.6 |
| | 40 | 65.2 % | 45.8 % | +19.4 |
| Same block, next token | 10 | 35.3 % | 21.2 % | +14.1 |
| | 20 | 48.7 % | 31.5 % | +17.2 |
| | 40 | 59.9 % | 44.4 % | +15.5 |

- A block repeats 3.22 of its 10 experts from the previous token (32 %), and none at all in
  11 % of cases.
- A co-use table beats the baseline by 14 to 21 points everywhere, so routing is predictable
  to a degree, and two blocks ahead is as predictable as one.
- It does not justify prefetch code yet. Ten guesses recover 39 % of the next block's picks
  and waste 61 % of the bytes moved; forty guesses recover 65 % and move four times the bytes
  of the block itself. With bytes per token already the limit, guessing adds load. Prefetch
  would pay only if transfers can overlap otherwise idle link time, which nobody has measured.

**Reordering the file by co-use** (reads needed for one block's 10 experts in one bank tensor,
all missing; order learned on half the prompts, scored on the other half):

| Neighbours merged when | File order | Co-use order |
| --- | ---: | ---: |
| adjacent only | 9.84 | 7.39 |
| up to 1 unwanted expert between | 9.66 | 6.77 |
| up to 3 unwanted experts between | 9.32 | 6.13 |

Today almost every expert is its own read. Reordering saves a quarter to a third of the reads.
That matters only for experts fetched from a cold disk; with the banks in host memory it
changes nothing, so it is not worth a file format change on this evidence.

### Proposed: one copy per layer from a capped pinned tier [G, replay figures M]

Decided after the routing result: no prefetch, no file reorder, no hot set for the
both-resident case. The work goes into the per-token fetch.

**The path.** After a block's router has picked, the missing experts are known as a list.
Reader threads gather all of them into one pinned staging buffer, laid out in pool slot order,
and the card receives ONE copy for the layer in place of today's one copy per expert. With 16
slots that is about 6 missing experts a block, 14 MB, 28 copies a token in place of 169.

**Where the bytes come from.** Pinning all 32.7 GB of banks is out on a 62 GB machine that is
already in swap. So three host tiers: (1) a pinned tier with a size cap, 8 GB by default,
holding whole expert pairs, least recently used out first; (2) the page cache, through the
mapped file; (3) the disk. A fetch looks in the pinned tier first. An expert found there is
gathered with a memory copy at host speed; one not found is read from the mapped file into the
staging buffer and also admitted to the tier. The tier is allocated once (`eng-load`'s
aligned slots, pinned by the GPU layer) and never grows.

**Hit rate of the pinned tier**, replayed on the recorded trace with pools of 16 slots (169
fetches a token), scored on the half of the prompts the starting contents were not taken from:

| Cap | Experts held | Hits, empty start | Hits, started with the other half's most used |
| ---: | ---: | ---: | ---: |
| 4 GB | 1,751 | 39.7 % | 40.5 % |
| 8 GB | 3,502 | 64.8 % | 67.3 % |
| 12 GB | 5,253 | 82.6 % | 87.3 % |
| 16 GB | 7,005 | 87.0 % | 93.6 % |
| 24 GB | 10,507 | 87.9 % | 97.8 % |

At 8 GB about two fetches in three come from pinned memory; the rest, about 59 a token
(135 MB), come from the page cache. The empty-start column is held down by the trace being
short: 9,990 different experts (22.8 GB) appear in 830 tokens, and each one's first use is a
miss whatever the cap. A longer trace should raise it.

**Borrowing card space for a voice turn.** The voice model keeps 16 slots a block; on a voice
turn it takes more by dropping some of the coder model's experts, which are refilled from the
host afterwards (7.5 GB/s measured). Pools start empty:

| Slots | Borrowed | Refill after | Misses, first 20 tokens | first 50 | first 100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 0 | 3,589 (64.1 %), 8.2 GB | 8,467 (60.5 %), 19.3 GB | 16,998 (60.7 %), 38.8 GB |
| 64 | 3.63 GB | 0.48 s | 2,645 (47.2 %), 6.0 GB | 5,388 (38.5 %), 12.3 GB | 10,435 (37.3 %), 23.8 GB |
| 128 | 8.48 GB | 1.13 s | 2,567 (45.8 %), 5.9 GB | 4,570 (32.6 %), 10.4 GB | 7,680 (27.4 %), 17.5 GB |
| 224 | 15.74 GB | 2.10 s | 2,566 (45.8 %), 5.9 GB | 4,268 (30.5 %), 9.7 GB | 5,825 (20.8 %), 13.3 GB |

No turn in the trace is 100 tokens long, so that column runs on into the next prompt.

- Going from 16 to 64 slots is the large step: over 50 tokens it saves 7.0 GB of fetches
  (about 0.6 s at 11.26 GB/s) for 0.48 s of refill.
- Beyond 64 the gain is small for a short turn, because a turn that starts empty misses about
  46 % in its first 20 tokens whatever the size. 224 slots saves a further 2.6 GB over 50
  tokens and costs 1.62 s more refill. It pays only on long turns, or if the borrowed pools
  survive between voice turns.
- The refill also stalls the coder model's next request unless its dropped experts are served
  from the host meanwhile. Not measured.

Scripts: `tools/routing/tiers.py`. Same small sample as above.

**Uneven slots per block: tried, not worth it** [M, replay]. Misses differ a lot by block: at
16 slots block 4 misses 9.2 of its 10 picks a call and block 15 misses 4.7, and blocks 3 to 9
used 407 to 481 of their 512 experts in 830 tokens against about 280 to 340 for later blocks.
Handing out the same total greedily by miss reduction (floor 10 a block, split chosen on half
the prompts, scored on the other half, both ways) changes little:

| Slots a block on average | Equal: misses a token | Uneven: misses a token | Change |
| ---: | ---: | ---: | ---: |
| 16 | 169.0 (386 MB) | 165.3 (378 MB) | -2.2 % |
| 32 | 129.4 (296 MB) | 129.0 (295 MB) | -0.3 % |
| 64 | 98.6 (225 MB) | 98.4 (225 MB) | -0.1 % |
| 128 | 63.6 (145 MB) | 59.5 (136 MB) | -6.5 % |
| 224 | 32.2 (74 MB) | 30.3 (69 MB) | -5.9 % |

At small pools the early blocks miss nearly everything at any affordable size, so taking their
slots frees little and the splits chosen on the two halves disagree block by block. Only at
128 and above does a pattern appear (the early blocks held whole, 512 slots each), for about
6 %. No per-block slot count is proposed. Script: `tools/routing/splits.py`.

## 7. Experiments, ranked

Gain column: where the expectation comes from.

| # | Experiment | Owner | Expected gain | Basis |
| --- | --- | --- | --- | --- |
| E0 | Done: `cuMemGetInfo` reports 23,266,197,504 bytes free after context and kernels. Still to do: replace the 90 % headroom rule with a fixed reserve | eng-gpu | Design A fits at 16,000 tokens each with 0.43 GB spare under a 512 MiB reserve | [M-gpu], [C] |
| E1 | Link matrix: `cuMemAllocHost` vs `cuMemHostRegister` vs pageable; sizes 1 MiB–1 GiB; sync vs async; 1, 2, 4 streams; one write-combined run | eng-gpu | Host-to-card 11.26 GB/s and card-to-host 10.22–10.61 GB/s from pinned memory are measured. Registered memory and stream counts are still open. | [M-gpu] |
| E2 | Done: ring loader (`eng-load` + eng-gpu staging), full-size run | eng-gpu | 18.7 s → 6.54 s cold with direct reads, 2.91 s with the file cached | [M-gpu] |
| E3 | Coder router histogram on real prompts; miss rate vs cache size | eng-q4-moe (CPU) | Decides design A's eviction budget | needed fact |
| E4 | Token rows on the host for both models | eng-gpu, eng-server | Frees 0.29 GB (coder) and 1.61 GB (voice) | [C from H] |
| E5 | Expert slot pool with a device table; time one miss end to end | eng-gpu | Enables designs A and D; miss cost 0.2–0.3 ms | [G] |
| E6 | State mirror and suspend/resume round trip for a 16,000-token conversation | eng-gpu, eng-server | Resume in under 0.2 s instead of a re-read | [C] |
| E7 | First-use load order with on-demand experts | eng-gpu | First token about 0.8 s after a cold start | [C, G] |
| E8 | CUDA virtual memory management for a resizable arena | eng-gpu | Removes fragmentation worries in design A; no speed gain | [G] |
| E9 | Register a read-only file mapping with `cuMemHostRegister` | eng-gpu | Would let warm page-cache pages go to the card with no copy | [G]; may simply fail |
| E10 | 2 MiB pages for the voice banks on the CPU path | eng-nano-moe (CPU) | A few percent on voice tokens/s | [G] |
| E11 | Hash every tensor in the load index; share identical ones between loaded models | eng-weights | Only for variants of one model | [M] in 3.4 |
| - | On-card decompression | nobody | none worth the work | [M] in 3.3 |
| - | GPUDirect Storage, cuda-checkpoint, CRIU | nobody | none on this machine | [S] |

## 8. What I did not do

- No GPU run of any kind. Every GPU number is eng-gpu's or a calculation.
- No measurement on the real model files, by instruction. Disk numbers come from a synthetic
  file on the same physical drive; entropy numbers come from small public models and may differ
  for the real files' formats (IQ3_S, IQ4_XS, IQ4_NL are not in my sample except where 3.3 says).
- Not measured: disk write speed, `io_uring`, `mlock`, `hugetlbfs`, the cost of one expert miss,
  any router statistics.
- Sources seen only as abstracts or search summaries are tagged [S-abs]: BlitzScale, λScale,
  CRIUgpu, nvCOMP, TensorRT weight streaming. Triton and the CUDA virtual-memory calls are from
  memory. I did not look for further papers in this family beyond those named in the task.
- All disk and memory timings are single runs on a machine that was swapping.

## Coder switch: what is left to win

Measured in the server, one run each: 5.54 s (W15), 6.77 s (W6), 7.25 s (W41, no breakdown
logged, cause unknown). W15 in detail [M-gpu]: 18.57 GB in 5.44 s, 3.41 GB/s; binding 80 ms, loop
plan 12 ms, state 3 ms. Reads and card copies already overlap, so the drive sets the time. Its
link runs at PCIe 3.0 x4 (the drive itself could do 4.0), about 3.5 GB/s in practice.

- **Faster reading:** at most about 0.2 s more. Not worth work.
- **Page cache:** corrected by W52 below. When the file is cached, loading from the cache takes
  2.1 to 3.4 s instead of 5.3 to 5.9 s.
- **Reloading less:** the real win. A model's card region is all or nothing today. By the sizes
  below, a voice turn evicts the whole coder, conversation state included, over a small gap.

Card capacity 23.06 GB. Sizes with F16 cache from a header-only plan run by the server's own
sizing (W23), 16 voice slots, voice context 512 [C]:

| Coder context | Coder region | Missing beside the voice model |
| ---: | ---: | ---: |
| 512 | 19.00 GB | 0, both stay |
| 8,192 | 19.36 GB | 0.26 GB; both stay with 11 voice slots |
| 32,768 | 20.65 GB | 1.55 GB |
| 65,536 | 22.19 GB | 3.09 GB |

**Plan: lend a range.** Put the voice region on top of a contiguous range of coder weights, never
its state. Before the coder's next turn, read back only what lay under it. The conversation state
never leaves the card. The bookkeeping is `load.lease`, tested on the CPU. The coder's 40 blocks
are placed back to back, about 17 GB, but some converted norms between them are not in the file as
such; they are saved to host memory first. Whether one range of 3.95 GB exists with few such bytes
has not been checked on the real model.

### Lend a range, or keep 200 of 256 experts?

Coder at 65,536 tokens, F16.

| | Today: unload | Lend a range | 200 of 256 experts on the card |
| --- | --- | --- | --- |
| Both on the card | no | in turns | yes, but only with 10 voice slots |
| Coder back after a voice turn | 5.5 to 7.3 s, conversation read again | about 1.2 s, conversation kept [C] | at once |
| Voice load for each voice turn | 0.3 s cached, 3.1 s cold; about 0.9 s cold with direct reads [C] | the same | none |
| Coder writing speed | full | full | about 15 % slower, always; 37.2 tokens/s measured in W41 |
| Voice experts a block | 16 | 16, more if a longer range is lent | 10, so more misses |
| Locked host memory | none | the saved gaps | 2.22 GB |
| Risk | none new | running on foreign bytes, guarded by `usable()` | none new |

With 16 voice slots the coder could keep only about 178 of 256. At 15 %, 200 experts cost about
4 ms a token, so lending, at about 1.7 s for a round trip, is ahead once the coder writes more
than about 410 tokens between voice turns [C]. For long coding with a voice question in between,
lending fits better. The two can be combined later.

### Measured: coder, voice, coder at 65,536 [M-gpu, W46]

One run through the server, F16, 16 voice slots, voice context 8,192, prompts of a few tokens.
The voice request was 2.90 GB short and evicted the whole coder region, 22.10 GB.

| Request | Load | Prompt | First event |
| --- | ---: | ---: | ---: |
| Coder | 5.32 s | 0.23 s | 5.67 s |
| Voice | 3.06 s | 2.04 s | 5.21 s |
| Coder again | 5.27 s | 0.23 s | 5.54 s |

The voice load matches the runs of W41 that recorded an uncached file (3.10 to 4.04 s, prompt 2.23
to 2.38 s with the 64-slot buffer), not the cached ones (0.29 s and 0.85 s). The cache state was not
logged in this run, so "cold" is inferred. Only about 2.84 GB of the 4.03 GB region is read from
the file. The voice path still uploads from mapped pages, at about 0.9 GB/s cold, while the loader
alone read the same part directly in 0.81 s. The 0.5 to 0.8 s quoted earlier was that loader
figure and a W15 run with an unknown cache state, not a cold server load.

First event, expected [C] except where marked:

| | Voice | Coder again | Both |
| --- | ---: | ---: | ---: |
| Today, voice cold [M] | 5.2 s | 5.5 s | 10.8 s |
| Lending only | 5.2 s | 1.4 s | 6.6 s |
| Lending, voice weights read directly | 3.0 s | 1.4 s | 4.4 s |
| Lending, voice weights cached, experts cold | 2.4 s | 1.4 s | 3.8 s |
| Lending, weights and experts cached | 1.25 s [M, W41, without the coder] | 1.4 s | 2.7 s |

Direct reads do not fill the page cache, so the last two rows need something that reads the file
into it on purpose. For the 2.84 GB of weights that is cheap; the experts are over 30 GB.

### Measured: cached pieces from the cache, the rest from the drive [M-gpu, W52]

Each 16 MiB piece of the weights goes its own way: from the mapping if wholly cached, else straight
from the drive. Coder, voice, coder four times in one window, so two coder loads per row, 18.57 GB.
The script's last check failed because it wanted exactly 0 cached bytes after the drop and found
0.28 MB, read back in when the model was opened. The limit is now 8 MB, changed after seeing
this result. All other checks passed, and the replies (16 tokens a turn) were the same in all four runs.

**Quiet repeat [M-gpu, W57], same binary, all checks passed, the same replies in all four runs:**

| Coder file | From the cache | From the drive | Transfer, two loads |
| --- | ---: | ---: | ---: |
| all cached | 18.57 GB | 0 | 1.97 s, 1.83 s |
| half dropped | 9.65 GB | 8.92 GB | 3.68 s, 3.39 s |
| all dropped | 0 | 18.57 GB | 5.22 s, 5.21 s |
| read in again, all kept | 18.57 GB | 0 | 1.91 s, 1.81 s |

That is about 9.4 to 10.3 GB/s from the cache and 3.6 GB/s from the drive. The slow first load of W52
did not come back. The voice's 2.83 GB took 0.80 to 0.84 s, nearly all from the drive.

**The W52 run below was taken on a busy machine.** Another processor benchmark ran on the same cores
(22:46:51 to 22:55:05). Its bytes, cache figures and replies stand; for times use the table above.

| Coder file | From the cache | From the drive | Transfer |
| --- | ---: | ---: | ---: |
| all cached | 18.57 GB | 0 | 3.39 s, 2.09 s |
| half dropped | 9.65 GB | 8.92 GB | 3.94 s, 3.54 s |
| all dropped | 0 | 18.57 GB | 5.89 s, 5.65 s |
| read in again, 91 % kept | 16.98 GB | 1.60 GB | 2.36 s, 2.31 s |

- The coder's own rates: 8.8 to 9.4 GB/s from the cache, except the first load at 5.5 (cause
  unknown), and 3.1 to 3.5 GB/s from the drive.
- Loading brings almost nothing into the cache: at most 48 MB of the coder's file over a whole run.
  The voice file's cached bytes did not fall during any run. They were 55 MB or less, so this does
  not show what happens to a well cached voice file.
- An ordinary read of the whole coder file, done by the script and not by the server, did push the
  voice file's pages out (55 to 10 MB) and kept only 92 % of its own, with 45 GB reported available.
- **The slow first load is probably not page tables, nor the CPU's clock [M, A].** Every run is a new
  process, so its first load always maps the file afresh. In the half run that first load copied its
  9.65 GB at 8.9 GB/s, as fast as the second (9.4), and at 91 % it was 9.0 against 9.1. The clock
  governor is set to performance. Only the first run of the window was slow, and its voice prompt was
  too (2.49 s against 1.77 to 1.86 s), so the other benchmark is the likeliest cause.
  It ran during the later loads too, so this is not proven.
- **More copy threads could win at most about 0.5 s, huge pages alone nothing certain [C].** One
  thread copies from the mapping into pinned memory, at about 9 GB/s. The card's link gave 11.5 GB/s
  at best here, so 18.57 GB can not take less than about 1.6 s, against 2.09 s now. Several readers
  got 20 GB/s out of the page cache (COLD-WARM.md), so threads would move the limit to the link. With
  lending only about 3 GB come back, where the same change is worth less than 0.1 s.
