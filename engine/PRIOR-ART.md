# Prior art: what the open-source inference servers do, and what we should take

Written 2026-12-31. Sources are shallow clones under `models/prior-art/<name>/` (git-ignored),
plus llama.cpp (commit `050ee92d0`, 2026-06-26). Line numbers refer to those
checkouts and will drift.

Every claim carries one of three labels:

- **[S]** read from source, with a path. I opened the file and saw it.
- **[D]** read from the project's README or docs, or known from its documentation. Not checked in code.
- **[G]** guess or inference. Treat as a hypothesis to measure.

What I did not do: I built and ran nothing. No benchmark in this file is mine. Expected gains in
section 3 are guesses unless a number is quoted from our own `eng-gpu/bench/profile.txt`.
TensorRT-LLM was read as docs and licence only. LocalAI, sglang and vLLM are very large and I read
their route tables and the specific files cited, not the whole tree.

Clones and commits read:

| Project | Path under `models/prior-art/` | Commit, date |
|---|---|---|
| llama.cpp | a separate checkout | 050ee92d0, 2026-06-26 |
| llama-swap | `llama-swap` | 3a2f487, 2026-12-30 |
| Ollama | `ollama` | 41fe6e0, 2026-12-30 |
| vLLM | `vllm` | 2419ebe, 2026-12-31 |
| Hugging Face TGI | `text-generation-inference` | b4adbf2, 2026-03-21 |
| exllamav2 | `exllamav2` | 7dc12af, 2026-03-04 |
| exllamav3 | `exllamav3` | a7c9ade, 2026-12-25 |
| TabbyAPI | `tabbyAPI` | 263a740, 2026-12-27 |
| mistral.rs | `mistral.rs` | 3de766d, 2026-12-03 |
| candle | `candle` | e3e84bd, 2026-12-12 |
| MLC-LLM | `mlc-llm` | f84d991, 2026-12-12 |
| LocalAI | `LocalAI` | 89e4b68, 2026-12-31 |
| Aphrodite (now named Sonar) | `aphrodite-engine` | 6bb743b, 2026-12-26 |
| KoboldCpp | `koboldcpp` | e44117d, 2026-12-23 |
| sglang | `sglang` | b57aaa8a, 2026-12-31 |
| TensorRT-LLM | `TensorRT-LLM` | dbebb385, 2026-12-31 |

Note: the Aphrodite repository's README now calls the project "Sonar" and says it is based on vLLM
[S: `aphrodite-engine/README.md:1-12`].

---

## 1. Licences

This is a reading of the licence files, not legal advice. Two rules apply to every row. Ideas,
algorithms and file formats are not protected by copyright, so learning how something works and
writing our own version is allowed under all of these. Porting code (translating a kernel line by
line into Blood or PTX) makes a derivative work, and the licence of the original then applies to
our port.

hemogoblin is MIT [S: its `LICENSE`]. MIT and Apache-2.0 code can be ported into it
with attribution. AGPL code cannot be ported without turning the whole engine AGPL, so for the
three AGPL projects we take ideas only and do not copy or translate their code.

| Project | Licence [S: licence file in each clone] | Port code with attribution? | What attribution is required |
|---|---|---|---|
| llama.cpp / ggml | MIT, "Copyright (c) 2023-2026 The ggml authors" | Yes | Keep the copyright line and the MIT permission notice with every substantial ported portion. We already do this in `eng-gpu/kernels/LICENSE-ggml`; keep doing it per kernel file. |
| llama-swap | MIT, Copyright (c) 2024 Benson Wong | Yes | Same MIT notice. hemogoblin's README already credits the idea. |
| Ollama | MIT, Copyright (c) Ollama | Yes | Same MIT notice. |
| exllamav2 | MIT (no named holder in the file) | Yes | MIT notice. |
| exllamav3 | MIT, Copyright (c) 2025 Turboderp | Yes | MIT notice. |
| mistral.rs | MIT, Copyright (c) 2024 Eric Buehler | Yes | MIT notice. |
| LocalAI | MIT, Copyright (c) 2023-2025 Ettore Di Giacinto | Yes | MIT notice. |
| candle | MIT or Apache-2.0, at our choice (`LICENSE-MIT`, `LICENSE-APACHE`) | Yes | Pick MIT and keep its notice. Its quantised CUDA kernels are themselves ports of ggml, so the ggml notice applies too [G: based on kernel names in `candle-kernels/src/quantized.cu`]. |
| vLLM | Apache-2.0 | Yes | Keep copyright, licence text and any NOTICE content; mark files we changed as changed. Apache-2.0 also carries a patent grant. Apache code may go into an MIT project, but those files stay under Apache-2.0. |
| TGI | Apache-2.0 | Yes | As vLLM. |
| MLC-LLM | Apache-2.0 | Yes | As vLLM. |
| sglang | Apache-2.0 | Yes | As vLLM. |
| TensorRT-LLM | Apache-2.0 for most of the tree. Seven kernel directories (prebuilt `cubin` attention and GEMM kernels, `internal_cutlass_kernels`) are under the NVIDIA Software License Agreement [S: `TensorRT-LLM/LICENSE:1-16`] | Apache parts: yes. NVIDIA-licensed directories: no. | Apache rules for the open parts. Do not copy, disassemble or port anything from the listed directories. |
| TabbyAPI | AGPL-3.0 | No (ideas only) | Not applicable. If we ever copy code, the whole engine must be offered under AGPL including to network users. |
| KoboldCpp | AGPL-3.0 (bundles MIT llama.cpp) | No (ideas only) | Same. The llama.cpp parts inside it are still MIT, but take those from llama.cpp directly. |
| Aphrodite / Sonar | AGPL-3.0 (a fork of Apache-2.0 vLLM) | No (ideas only) | Same. Anything it inherits from vLLM can be taken from vLLM instead. |

Practical rule for contributors: when a kernel or algorithm is ported from a file, put the source
project, file path and commit in the header comment of our file, and add the upstream licence
text next to it as `eng-gpu/kernels/LICENSE-ggml` does. For AGPL projects, read docs and
behaviour, write from our own design, and do not keep their source open while writing.

---

## 2. Feature matrix

Columns: **LC** llama.cpp `llama-server`, **SW** llama-swap, **OL** Ollama, **VL** vLLM,
**TGI**, **TB** exllamav2/v3 served by TabbyAPI, **MR** mistral.rs, **MLC** MLC-LLM, **LA** LocalAI,
**KC** KoboldCpp, **SN** Aphrodite/Sonar, **SG** sglang, **TRT** TensorRT-LLM.

candle is a library with example programs and no server of its own; mistral.rs is the server
built on a fork of it, so candle has no column.

Cell marks: `S` = present, seen in source. `D` = present according to docs or prior knowledge, not
checked in code. `-` = not offered as far as I could find. `?` = I do not know. `p` = passes
through to the backend it fronts (llama-swap and LocalAI mostly proxy).

The route evidence for `S` marks is the route tables: LC `tools/server/README.md` headings;
SW `README.md:17-80`; OL `server/routes.go`; VL `vllm/entrypoints/**`; TGI `router/src/server.rs`;
TB `endpoints/**`; MR `mistralrs-server-core/src`; MLC `python/**`; LA `core/http/routes`;
KC `koboldcpp.py`; SG `python/sglang/srt/entrypoints`. SN marks are `D` throughout because I only
read its README and it inherits from vLLM. TRT marks are `D` or `?` throughout.

### API dialects and endpoints

| Feature | LC | SW | OL | VL | TGI | TB | MR | MLC | LA | KC | SN | SG | TRT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenAI `/v1/chat/completions` | S | S | S | S | S | D | S | S | D | S | D | S | D |
| OpenAI `/v1/completions` | S | S | S | S | S | D | S | S | D | S | D | S | D |
| OpenAI `/v1/responses` | S | S | S | S | - | ? | S | - | ? | S | D | S | ? |
| Anthropic `/v1/messages` | S | S | S | S | - | ? | S | - | S | S | D | S | - |
| Token counting endpoint | S | S | S | S | S (`/tokenize`) | ? | S | - | ? | S | D | S | ? |
| `/v1/models` | S | S | S | S | S | S | S | S | D | S | D | S | D |
| Native API of its own | S (`/completion`, `/infill`, `/props`, `/slots`) | S (`/running`, `/api/models/*`) | S (`/api/generate`, `/api/chat`, ...) | S (`/tokenize`, `/pooling`, `/score`) | S (`/generate`, `/generate_stream`) | S (`/v1/model/*`) | S (`/v1/models/tune`, `/re_isq`) | S (`/microserving/*`) | S (`/api/*`) | S (`/api/v1/generate`, `/api/extra/*`) | D | S (`/generate`, sessions) | D (Triton backend) |
| Emulates another server's API | - | S (llama-server, SDAPI) | - | S (SageMaker `/invocations`, KServe `/v2`) | S (SageMaker, Vertex, KServe) | S (llama-server `/props`, `/lora-adapters`) | - | - | S (Ollama `/api/chat`, Anthropic) | S (Ollama `/api/chat`, `/api/tags`; llama-server `/completion`) | D | S (SageMaker) | - |
| Tokenize / detokenize | S | - | - | S | S | ? | - | - | ? | S | D | ? | ? |
| Apply chat template endpoint | S | - | - | S (`/render`) | S (`/chat_tokenize`) | S | - | - | ? | - | D | - | ? |
| Realtime websocket | - | S | - | S | - | - | - | - | ? | - | D | S | - |
| Code infill (FIM) | S | S (p) | D (`suffix`) | - | - | - | - | - | p | - | - | - | - |
| Batch endpoint | - | - | - | S (`/v1/chat/completions/batch`) | - | - | - | - | ? | - | D | D | - |
| Control a running completion | S (`/v1/chat/completions/control`) | - | - | S (`/abort_requests`) | - | S (`/v1/status/jobs/{id}/cancel`) | S (responses cancel) | - | ? | S (`/api/extra/abort`) | D | S (`/abort_request`, pause/continue) | ? |

### Generation features

| Feature | LC | SW | OL | VL | TGI | TB | MR | MLC | LA | KC | SN | SG | TRT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SSE streaming | S | S (p) | S | S | S | D | D | D | D | S | D | D | D |
| Tool calling, OpenAI format | S | p | D | D | D | D | D | D | D | S (`--jinja`) | D | S (`/parse_function_call`) | ? |
| Tool-call parser per model family | S (generated PEG parsers, `common/chat-auto-parser*.cpp`, `chat-peg-parser.cpp`) | p | D | D (named parser plugins) | ? | D | D | ? | p | ? | D | D | ? |
| Built-in tools run by the server | S (README "Built-in tools support", `server-tools.cpp`) | S (MCP server, `internal/mcpserver`) | S (`/api/experimental/web_search`) | D (tool server for Responses) | - | - | S (agent approvals, skills, files) | - | S (agents, MCP) | S (`--websearch`, `--mcpfile`) | ? | ? | - |
| Grammar (GBNF or similar) | S | p | - | D | D | D | D | D | p | S | D | D | ? |
| JSON schema constrained output | S (`common/json-schema-to-grammar.cpp`) | p | D (`format`) | S (`v1/structured_output/backend_xgrammar.py`, `backend_guidance.py`, `backend_outlines.py`) | D | D | D | D | p | S (`/api/extra/json_to_grammar`) | D | S (`srt/constrained/xgrammar_backend.py`, `llguidance_backend.py`, `outlines_backend.py`) | ? |
| Regex / choice constraints | - | - | - | D | D (regex) | D | D | ? | - | - | D | D | ? |
| Lazy grammar (activates on a trigger, used for tools) | S (`common/sampling.cpp:253-254`) | - | ? | ? | - | ? | ? | ? | - | ? | ? | ? | - |
| Reasoning output split from content | S (`reasoning_format`) | p | D (`thinking` package) | D | - | D | S (`reasoning_parsers/`) | ? | p | ? | D | S (`/separate_reasoning`) | ? |
| Reasoning token budget enforced by the sampler | S (`common/reasoning-budget.cpp`, `common/sampling.cpp:298-308`) | p | ? | ? | - | ? | ? | - | p | ? | ? | ? | - |
| Logprobs | S | p | D | D | D | D | D | D | p | S (`/api/extra/last_logprobs`) | D | D | ? |
| Sampler set beyond top-k/top-p/temp | S (min-p, typical, XTC, DRY, mirostat, top-n-sigma, adaptive-p, penalties, logit bias; `src/llama-sampler.cpp`) | p | D (subset) | D (subset) | D (subset) | D (wide, plus `/v1/sampling/overrides`) | D | D (subset) | p | D (wide) | D (wide, its main addition over vLLM) | D (subset) | D (subset) |

### Caching and context

| Feature | LC | SW | OL | VL | TGI | TB | MR | MLC | LA | KC | SN | SG | TRT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reuse KV for a shared prompt prefix | S (`server-context.cpp:1584-1620` picks the slot with the longest common prefix) | p | S (`OLLAMA_KV_CACHE_*` settings in `envconfig/config.go`) | S (hashed blocks, `v1/core/kv_cache_utils.py:854`, `block_pool.py:290`) | D | D | S (`prefix_cacher.rs`, `paged_attention/block_hash.rs`) | D | p | S (fast forward; `--nofastforward` turns it off) | D | S (radix tree, `srt/mem_cache/radix_cache.py:374-724`) | D |
| Reuse non-prefix chunks by shifting KV (`n_cache_reuse`) | S (`server-context.cpp:1276`) | p | ? | - | - | - | - | - | p | S (context shift) | - | - | - |
| Prompt cache kept in host RAM across slots | S (`cache_ram`, `server-context.cpp:1398-1406`) | p | S (disk tier: `OLLAMA_KV_CACHE_DIR`, `_DISK_SIZE`, `_DISK_TTL`) | D (KV offload connectors) | - | ? | ? | - | p | ? | D | S (`hicache_storage.py`, host and storage tiers) | ? |
| Context checkpoints (roll back without full re-eval) | S (`server-context.cpp:1412`, `2332-2356`) | p | ? | - | - | ? | ? | - | p | ? | - | S (`/checkpoint/*`) | - |
| Slot save / restore to file | S (`/slots/{id}?action=save`, `server-context.cpp:2552`) | p | - | - | - | - | - | - | p | S (`/api/admin/save_state`, `load_state`) | - | S (`/checkpoint/prepare`, `/restore`) | - |
| Context shift when the window fills | S (`server-context.cpp:2864-2878`) | p | S (`server/sched.go:172-195`) | - | - | ? | ? | ? | p | S | - | - | - |
| Parallel slots | S (`n_parallel`, `server-context.cpp:1329`) | p | S (`OLLAMA_NUM_PARALLEL`) | S | S | D | S | S | p | D (`--multiuser`, deprecated flag still parsed) | D | S | D |
| Continuous batching (requests join a running batch) | S (`update_slots`, `server-context.cpp:2748`, decode at `3600`) | p | p (via its llama-server runner) | S (`v1/core/sched/scheduler.py:805`) | S (`backends/v3/src/queue.rs`) | D (dynamic generator) | S (`scheduler/default_scheduler.rs`, `paged_attention/scheduler.rs`) | D | p | - | D | S | D |
| Chunked prefill so long prompts do not stall decoders | partly (prompt is cut into `n_batch` chunks, `server-context.cpp:3033`) | p | p | S (`scheduler.py:870-916`) | S (`max_batch_prefill_tokens`, `backends/v3/src/backend.rs:32`) | ? | ? | ? | p | - | D | D | D |
| Paged KV (fixed-size blocks, block table) | - (contiguous cells per stream, `src/llama-kv-cache.cpp:245-256`) | p | - | S (`block_pool.py:181`, `flash_attn.py:703`) | ? | D (exllamav2 paged cache) | S (`paged_attention/block_pool.rs`) | D | p | - | D | S (`mem_cache/allocator`, `memory_pool.py`) | D |
| Quantised KV cache | S (`type_k`/`type_v`, `llama-context.cpp:326-327`) | p | S (`OLLAMA_KV_CACHE_TYPE`) | D (fp8) | - | D (Q4/Q6/Q8) | ? | - | p | S (`--quantkv`) | D | S (`kv_cache_dtype.py`) | D |
| Speculative decoding with a draft model | S (`common/speculative.cpp`, `server-context.cpp:1012-1108`) | p | - | D | - | D (`/v1/model/draft/list`) | S (`speculative/`) | D | p | S (`--draftmodel`) | D | D | D |
| MTP / self-speculation head | S (`COMMON_SPECULATIVE_TYPE_DRAFT_MTP`, `server-context.cpp:1013-1015`, `1237-1240`) | p | ? | D | - | ? | ? | ? | p | ? | D | D | ? |
| N-gram / lookup speculation | S (`common/ngram-cache.cpp`, `ngram-map.cpp`, `ngram-mod.cpp`) | p | - | D | - | D | ? | - | p | ? | D | ? | - |

### Models, adapters and modalities

| Feature | LC | SW | OL | VL | TGI | TB | MR | MLC | LA | KC | SN | SG | TRT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GGUF | S | p | S | D (limited) | S (`backends/llamacpp`) | - | S (`gguf/`) | - | p | S | D | - | - |
| safetensors | - (convert first) | p | S (import, `create/`) | D | D | D (EXL2/EXL3 are safetensors containers; `exllamav3_ext/stloader.cpp`) | D | - (compiled to its own format) | p | S (image models) | D | D | - (compiled to engine) |
| LoRA load at start | S | p | S (Modelfile `ADAPTER`) | D | D | D | D | ? | p | S (`--lora`) | D | D | D |
| LoRA hot-swap / per-request | S (`GET/POST /lora-adapters`, scales per request) | p | - | S (`/v1/load_lora_adapter`, `/v1/unload_lora_adapter`) | D | S (`/v1/lora/*`) | S (`/v1/load_lora_adapter`, `/v1/lora_adapters`) | ? | p | - | D | S (`/load_lora_adapter`, `/unload_lora_adapter`) | D |
| Embeddings | S | S (p) | S | S | - (separate TEI project) | S (`/v1/model/embedding/*`) | S | S | D | S | D | S (`/encode`) | ? |
| Rerank | S (`/reranking`) | S (p) | ? | S (`/rerank`, `/v1/rerank`, `/score`) | - | ? | ? | - | D | - | D | S (`/v1/score`) | ? |
| Vision input | S (README "Multimodal support") | p | S | D | D | D | S (`vision_models/`) | D | p | S (`--mmproj`) | D | D | D |
| Audio in (transcription) | D | S (p) | S | S | - | - | S | - | D | S | D | S | - |
| Speech out (TTS) | - | S (p) | S | - | - | - | S | - | D | S (`--ttsmodel`) | ? | - | - |
| Image generation | - | S (p, sd.cpp and SDAPI) | ? | - | - | - | S (`/v1/images/generations`) | - | D | S (`--sdmodel`, SDAPI) | ? | - | - |

### Model management

| Feature | LC | SW | OL | VL | TGI | TB | MR | MLC | LA | KC | SN | SG | TRT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Load / unload by API | S (router mode: `POST /models/load`, `/models/unload`, `server-models.cpp`) | S | S (`keep_alive: 0`) | - (one model per server; `/sleep`, `/wake_up`) | - | S (`/v1/model/load`, unload) | S (`/v1/models/reload`, `/unload`) | - | D | S (`--admin`) | D | - (`/release_memory_occupation`) | D (Triton) |
| Swap on demand when a request names another model | S (router mode "Routing requests") | S | S (`server/sched.go:287`) | - | - | D (inline model loading) | D | - | D | S (`--routermode`, `--autoswapmode`) | ? | - | - |
| Idle unload (ttl) | D (router) | S (`ttl`, `globalTTL`) | S (`keep_alive`, `OLLAMA_KEEP_ALIVE`) | - | - | ? | ? | - | D (watchdog) | ? | ? | - | - |
| Aliases | D (presets) | S | - (copy/tag) | D (`--served-model-name`) | - | ? | ? | - | S (`/api/aliases`) | - | D | D | - |
| Groups: several models resident together | - | S (`groups`: swap / exclusive / persistent, `docs/config.example.yaml:889-975`) | S (`OLLAMA_MAX_LOADED_MODELS`) | - | - | - | S (multi-model) | - | D | S (`--autoswapthreshold`) | ? | - | D (Triton) |
| Allowed-combination solver with eviction cost | - | S (`matrix` DSL, `internal/matrix/doc.go`, `internal/router/matrix.go:84`) | - | - | - | - | - | - | - | - | - | - | - |
| Capacity pools (declared units per GPU or RAM) | - | S (`internal/router/capacity.go:60-258`, `internal/config/capacity.go`) | - | - | - | - | S (`memory_budget.rs`, `memory_plan.rs`) | - | S (`/api/models/estimate/:id`) | - | - | - | - |
| VRAM-aware co-loading (measures or predicts fit) | S (fit logic sizes context and layers to free memory; D for details) | S (`internal/hw/nvidia.go` detects GPUs; pools are declared, not measured) | S (`sched.go:565` load with predicted VRAM, `987-1160` placement, `1528` wait for VRAM to return) | - | - | D (auto split) | S | - | D | D (auto layers) | - | - | - |
| Multi-GPU split of one model | S (`tensor_split`, split buffers `ggml-cuda.cu:2562-2578`) | p | S (`OLLAMA_SCHED_SPREAD`, `sched.go:1145`) | D (tensor parallel) | D | D | S (`device_map/`) | D | p | S (`--tensor_split`) | D | D | D |
| CPU offload of layers | S (`-ngl`) | p | S (`num_gpu`) | - | - | - | S | - | p | S (`--gpulayers`) | - | - | - |
| CPU offload of chosen tensors or MoE experts | D (`--override-tensor`, `--cpu-moe`) | p | ? | - | - | - | ? | - | p | ? | - | - | - |
| Request queue with priorities | - (FIFO task queue, `server-queue.cpp`) | S (`scheduler.fifo.priority`, `config.example.yaml:1054-1075`) | S (`OLLAMA_MAX_QUEUE`, FIFO) | D (priority scheduling) | S (queue) | ? | ? | - | ? | ? | D | D | D |
| Concurrency limit per model | S (slots) | S (`concurrencyLimit`, `globalConcurrencyLimit`) | S | S (`max_num_seqs`, `scheduler.py:151`) | S | ? | ? | ? | ? | ? | D | D | D |
| Preload at start | D | S (`hooks.preload`) | - | n/a | n/a | D | D | n/a | D | n/a | n/a | n/a | n/a |
| "Loading" progress sent to the waiting client | - | S (`sendLoadingState`, `internal/router/loading.go:60-290`) | - | - | - | S (load is itself a streaming call) | - | - | S (`/api/models/:id/load-status`) | - | - | - | - |
| Peers (route to another machine) | - | S (`peers`, `internal/router/peer.go`) | S (cloud models, `OLLAMA_REMOTES`) | - | - | - | S (`distributed.rs`) | S (microserving) | S (federation, `/api/federation`) | - | D | D | - |
| Model download / registry | S (`POST /models`, HF pull) | - | S (`/api/pull`, `/api/push`) | D (HF) | D (HF) | S (`/v1/download`) | D (HF) | D | S (gallery) | D | D | D | - |
| Request rewriting (strip or set params) | - | S (`filters`: `stripParams`, `setParams`) | - | - | - | S (sampling overrides) | - | - | ? | - | - | - | - |

### Operations

| Feature | LC | SW | OL | VL | TGI | TB | MR | MLC | LA | KC | SN | SG | TRT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Prometheus `/metrics` | S | S (system and GPU) | S | S | S | S | S | S | D | - (`/api/extra/perf` JSON) | D | D | D |
| Health endpoint | S | S | S (`/`) | S | S | S | S | - | D | D | D | S (`/health`, `/health_generate`) | D |
| API keys | S (`--api-key`) | S (`apiKeys`, grant hooks in `internal/auth`) | S (`OLLAMA_AUTH`, key routes) | D (`--api-key`) | D | S (`/v1/auth/permission`, admin and user keys) | ? | D | S (users, OIDC, quotas) | S (`--password`) | D | D (`--api-key`) | - |
| TLS in the server itself | D (`--ssl-*`) | D | - | D | - | D | ? | ? | ? | D | D | D | - |
| Web UI | S (README "Custom default Web UI preferences") | S (`/ui`, playground, captures) | S (desktop app, `app/`) | - | - | - | S (`/ui`) | - | S | S (Kobold Lite) | - | - | - |
| Live log streaming | - | S (`/logs/stream/*`) | - | - | - | - | - | - | S (`/api/backend-logs`) | - | - | - | - |
| Per-slot state inspection | S (`GET /slots`) | S (`/running`) | S (`/api/ps`) | S (`/server_info`) | S (`/info`) | S (`/v1/status`) | S (`/v1/models/status`) | S (`/debug/dump_engine_metrics`) | D | S (`/api/extra/perf`) | D | S (`/server_info`) | ? |
| Profiling hooks | - | S (`performance` monitors) | - | S (`/start_profile`) | - | - | S (`/v1/system/doctor`) | S (`/debug/cuda_profiler_*`) | S (`/api/backend-traces`) | - | D | S (`/start_profile`) | ? |

Two routes appear in several servers that I did not investigate and cannot explain:
`/v1/systemone` (Ollama, vLLM, TabbyAPI, mistral.rs, sglang) and `/v1/decisions` (vLLM, TabbyAPI,
sglang) [S: route tables above]. Someone should read one of the handlers before we decide whether
they belong on our target list.

### What the matrix says about our target

The union of every row is larger than one home GPU needs. The rows that matter for the stated
goal (one GPU, a voice model and a coding model, OpenAI-style clients) and that we do not have:

1. Prefix KV reuse per slot, context checkpoints and slot save/restore (LC).
2. Tool calling with per-template parsers, JSON schema and grammar, reasoning split and budget (LC).
3. Parallel slots with continuous batching (LC model is enough; paged KV is for many users).
4. `/v1/messages`, `/v1/responses`, `/v1/embeddings`, token counting, `/metrics`, API keys.
5. In the manager: groups or capacity pools, queue priority, loading state, per-model concurrency.

---

## 3. What makes them fast, ranked by expected gain for us

Our numbers at the time of writing: SmolLM2-1.7B Q4_K_M on the RTX 3090, prefill about 480 tokens/s
against llama.cpp's 9300 (19x slower), decode 140 against 190 (1.36x slower).

How our GPU path works today [S: `eng-gpu/driver/forward.blood:18-66`]: each projection is one
launch of a `project` or `tile` kernel that reads quantised weights and float activations and
accumulates in F32; the tiled form groups batch columns in eights. Attention is five launches
(`rotate`, `scores`, `softmax`, `attend`, `combine`) with a materialised `scores` buffer of
`batch x heads x seen`. In the final decode profile, FFN projections (`gate_up` 1.89 ms and
`down residual` 1.23 ms) and QKV (0.86 ms) are most of the 5.75 ms active time per token
[S: `eng-gpu/bench/profile.txt`].

### 3.1 Quantised matmul on integer tensor cores (llama.cpp MMQ). Expected: the bulk of the 19x. [G]

This is the direct answer to "how does ggml-cuda do batched quantised matmul and what does it
dequantise when".

**Dispatch** [S: `ggml/src/ggml-cuda/ggml-cuda.cu:2541-2631`]. For a quantised weight matrix
`src0` and F32 activations `src1` with `ne[1]` columns (tokens):

- up to 8 columns (`MMVQ_MAX_BATCH_SIZE`, `mmvq.cuh:3`): `ggml_cuda_mul_mat_vec_q`, the
  matrix-vector kernel. This is the decode path.
- more than 8 columns: `ggml_cuda_mul_mat_q`, the MMQ kernel. This is the prefill path.
- cuBLAS only for float weights, or as the fallback when the weight is a view with padding that
  cannot be cleared (`bad_padding_clear`, lines 2546-2548).

On an RTX 3090 (compute capability 8.6) `turing_mma_available(cc)` is true, so
`ggml_cuda_should_use_mmq` returns true for every batch size and every K-quant and IQ type
[S: `mmq.cu:267-309`]. The older rule "use cuBLAS above 64 columns" (`MMQ_DP4A_MAX_BATCH_SIZE`,
`mmq.cuh:12`, `mmq.cu:319-321`) applies only to NVIDIA cards without integer tensor cores.

**What is dequantised, and when: nothing, ever, for the matmul.** The weights stay in their GGUF
block format in VRAM. Instead the *activations* are quantised to 8 bits once per matmul:

- `quantize_mmq_q8_1_cuda` [S: `quantize.cu:392-409`, kernel at `277`] turns the F32 activations
  into `block_q8_1_mmq` blocks [S: `mmq.cuh:28-45`]: 128 int8 values plus four scales, one scale
  per 32 values, and for some weight formats a partial sum per 32 values (layout `DS4`), which is
  what lets formats with an offset (Q4_K's `min`, Q4_1, Q5_1) be computed without touching the
  floats again. The layout is chosen from the weight type [S: `mmq.cuh:61-97`]. The blocks are
  stored already transposed and padded so a tile can be copied to shared memory as one contiguous
  run with no bank conflicts (comment at `mmq.cuh:29-40`).
- Quantising costs one cheap kernel over `tokens x n_embd` values. The scratch comes from a pool
  (`ggml_cuda_pool_alloc`, `mmq.cu:123-125`), so there is no allocation per call.

**The kernel** [S: `mmq.cuh:3447-3540` `mul_mat_q_process_tile`, `3542` `mul_mat_q`]:

- One CUDA block computes one output tile of `mmq_y = 128` weight rows by `mmq_x` token columns,
  with 8 warps of 32 threads (`MMQ_NWARPS`, `mmq.cuh:15`; `get_mmq_y_host`, `mmq.cuh:142-145`).
- `mmq_x` is a template parameter from 8 to 128 in steps of 8. The host picks the smallest
  number of column tiles that fits shared memory [S: `mul_mat_q_case`, `mmq.cuh:4056-4082`]. For
  a 512-token prompt that is four tiles of 128 columns. Ours handles 8 columns per group.
- The K dimension (n_embd) is walked in chunks of 256 values (`MMQ_ITER_K`, `mmq.cuh:13`). For
  each chunk: `load_tiles` unpacks the weight blocks for 128 rows into shared memory as plain
  int8 plus per-block scale and min, then the activation tile is copied to shared memory, then
  `vec_dot` runs [S: `mmq.cuh:3500-3521`].
- For Q4_K with tensor cores, `load_tiles_q4_K` splits each 32-bit word of nibbles into two words
  of bytes (`(qs0 >> 0) & 0x0F0F0F0F`, `(qs0 >> 4) & 0x0F0F0F0F`) [S: `mmq.cuh:2093-2127`]. So
  the 4-bit weights become unsigned 8-bit integers in shared memory, once per tile, and are then
  reused across all 128 token columns. This is the key saving over our kernel, which decodes
  weights per 8-column group.
- The product is `vec_dot_q8_1_q8_1_mma` [S: `mmq.cuh:1330-1420`; Q4_K is mapped to it in the
  traits at `mmq.cuh:3358-3364`]: `load_ldmatrix` pulls 16x8 int8 tiles from shared memory into
  registers and `mma(C, A, B)` runs the int8 x int8 -> int32 tensor-core instruction (PTX
  `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, `mma.cuh:946`; Turing uses four m8n8k16 instead, `mma.cuh:950`). The int32 sums are converted to
  float only at the scale boundary: `sum += dmA.x * dsB.x * C` and the offset term
  `dmA.y * dsB.y` (lines 1371-1374). One float multiply-add per 32 products.
- Without integer tensor cores the same structure uses `__dp4a` (4 x int8 dot product in one
  instruction): `vec_dot_q4_K_q8_1_dp4a` [S: `mmq.cuh:2203`].

**Work partitioning.** On Volta and newer the kernel uses "stream-k" [S: `mmq.cuh:3525` cites
arXiv 2301.03598; `mmq.cu:117-118`; launch at `mmq.cuh:3943-4050`]: if plain tiling would fill
the GPU's SMs to at least 90 % it launches one block per tile, otherwise it launches exactly
`nsm` blocks that each take an equal share of all (tile, k-chunk) work, and a small fix-up kernel
adds partial sums for tiles that were split between blocks (`mul_mat_q_stream_k_fixup`,
`mmq.cuh:3787`). This removes the tail where a few blocks run while most SMs idle.

**Accuracy.** Quantising activations to 8 bits changes results slightly compared with float
activations. llama.cpp accepts that everywhere on GPU. Our current kernels keep F32 accumulation
order and match the CPU reference to about 1e-5 [S: `eng-gpu/README.md`]. Adopting MMQ means the
GPU path will no longer match CPU logits that closely, and token-for-token greedy parity with
llama.cpp's *GPU* output becomes the meaningful test. [G on how large the drift is; measure it.]

**Why I expect this to be most of the gap** [G]: per 32 weights our path does 32 float
multiply-adds after decoding nibbles; MMQ does one tensor-core instruction on already unpacked
bytes shared by 128 columns, and one float multiply-add. FFN and attention projections dominate
our profile, and prefill multiplies that by the batch.

A cleaner reference than the C++ templates: candle has a Rust port of exactly this path,
`candle-core/src/quantized/fast_mmq.rs` (header: "CUDA fast path for GGUF tiled matmul
(prompt/prefill phase). Handles batch > 8"), dispatched from `cuda.rs:857`, with `fast_mmvq.rs`
for batches 1 to 8 [S]. It is MIT/Apache and shows the host-side bookkeeping (padding to
`MATRIX_ROW_PADDING`, block sizes) in about one file.

### 3.2 Do not prefill at all: prefix KV reuse. Expected: 10x or more on time-to-first-token for chat and agent traffic. [G]

A voice assistant and a coding agent resend almost the same prompt each turn. Every server on the
list avoids recomputing it.

- llama.cpp keeps the token list per slot and, for a new request, picks the slot whose cached
  tokens share the longest prefix (`slot_prompt_similarity`), then only evaluates the suffix
  [S: `tools/server/server-context.cpp:1584-1620`]. KV edits are `seq_rm`, `seq_cp`, `seq_add`
  on the cache [S: `src/llama-kv-cache.cpp:392`, `460`, `579`].
- Context checkpoints: it snapshots KV state at intervals so a prompt that diverges mid-way can
  roll back to the last checkpoint instead of to zero. This matters for models whose state cannot
  be truncated at an arbitrary position (recurrent or sliding-window layers)
  [S: `server-context.cpp:1412-1414`, `2332-2356`]. We have recurrent variants in the tree
  (`eng-q4-recurrent`), so this applies to us.
- A host-RAM prompt cache holds evicted slot states up to a size limit (`cache_ram_mib`)
  [S: `server-context.cpp:1398-1406`], and slots can be saved to and restored from files
  [S: `server-context.cpp:2552`, README lines 1069-1109].
- vLLM hashes each full KV block by its tokens chained with the parent block's hash and looks
  blocks up in a map, so any request sharing a prefix shares physical blocks
  [S: `vllm/v1/core/kv_cache_utils.py:854` `hash_block_tokens`; `block_pool.py:290`
  `cache_full_blocks`, `690` `_maybe_evict_cached_block`, `713` `touch`].
- sglang keeps a radix tree keyed by token ids with LRU eviction and reference counts
  [S: `sglang/python/sglang/srt/mem_cache/radix_cache.py:343` `TreeNode`, `463` `match_prefix`,
  `527` `insert`, `655` `evict`].
- mistral.rs has both a prefix cacher and block hashing [S: `mistralrs-core/src/prefix_cacher.rs`,
  `paged_attention/block_hash.rs`].

For one or a few slots the llama.cpp design (token list per slot, longest common prefix, truncate
and continue) is the right size. It is also what makes model swapping bearable: save the voice
model's slot before eviction and restore it after reload.

### 3.3 Fused attention with F16 KV (llama.cpp flash attention). Expected: 1.5x to 3x on prefill after 3.1, growing with context length. [G]

- The graph emits one `ggml_flash_attn_ext` node per layer instead of matmul, mask, softmax,
  matmul [S: `src/llama-graph.cpp:2066-2111`].
- The CUDA backend picks a kernel by head size, KV type and batch
  [S: `ggml/src/ggml-cuda/fattn.cu:340-537`]: `fattn-vec.cuh` for one or two query columns
  (decode), `fattn-tile.cu` without tensor cores, and `fattn-mma-f16.cuh` with F16 tensor cores
  (prefill on our card).
- The MMA kernel never materialises the score matrix. It walks KV in batches of `nbatch_fa` rows
  (up to 256), computes QK on tensor cores, keeps a running max and sum per query for the
  softmax, rescales the accumulated VKQ, and moves on [S: `fattn-mma-f16.cuh:13-35` config
  fields, `281-286`]. Our path writes `batch x heads x seen` scores, then reads them twice more.
- KV is stored F16 by default [S: `src/llama-context.cpp:3472-3473`], one tensor per layer shaped
  `[n_embd_k_gqa, kv_size, n_stream]` [S: `src/llama-kv-cache.cpp:245-246`], with per-stream 2-D
  views (`255-256`). With flash attention V is stored untransposed; the `v_trans` layout exists
  only for the non-fused path (`222`).
- The visible KV length is padded up to a multiple of at least 256 cells
  [S: `llama-kv-cache.cpp:1228`]. [G] The purpose is to keep graph shapes stable across steps so
  buffers and captured CUDA graphs can be reused.

### 3.4 Fewer, fused launches and CUDA graph replay for decode. Expected: most of the 140 -> 190 decode gap. [G]

Decode at batch 1 is limited by launch count and memory bandwidth, and our profile shows 267
launches and about 0.9 ms of `cuLaunchKernel` per token [S: `eng-gpu/bench/profile.txt`].

- llama.cpp pattern-matches adjacent graph nodes and runs them as one kernel
  [S: `ggml-cuda.cu:3633` `ggml_cuda_can_fuse`, `3854` `ggml_cuda_try_fuse`]:
  - gate and up projections plus the GLU activation in one matrix-vector kernel
    (`4029-4137`, calling `ggml_cuda_mul_mat_vec_q` with `fusion_data`),
  - matmul plus bias add (`4194-4202`),
  - RMSNorm x weight, and RMSNorm x weight + add (`4213-4219`),
  - RoPE written straight into the KV rows (`ROPE, VIEW, SET_ROWS`, `3934`),
  - chains of adds (`4014`), SiLU/sigmoid x mul (`4233-4235`), MoE top-k routing (`3911-3926`).
- The matrix-vector kernel picks warps per block and rows per block from tables keyed by quant
  type and column count [S: `mmvq.cu:349` `calc_nwarps`, `455` `calc_rows_per_block`], and the
  batch-of-1-to-8 case is a compile-time template parameter (`476-494`).
- The whole decode step is captured once as a CUDA graph and replayed with updated parameters
  [S: `ggml-cuda.cu:3271` compatibility check, `3317` update check, `3359-3368`
  `cudaGraphExecUpdate`, `4435-4459` capture and `cudaGraphLaunch`]. It is disabled for split
  buffers (`3284`). exllamav2 does the same and patches kernel node parameters directly
  [S: `exllamav2_ext/cuda/graph.cu:28-68`].
- The driver API has the same facility (`cuGraphCreate`, `cuGraphAddKernelNode`,
  `cuGraphInstantiate`, `cuGraphLaunch`, `cuGraphExecKernelNodeSetParams`) [D], so this is open to
  us without the CUDA toolkit. Our README already lists "measure CUDA graph replay with a variable
  position" as a next step.

### 3.5 The other strategy for big batches: dequantise to F16 and use a float GEMM (exllamav2). Expected: a simpler route to maybe half of 3.1's gain. [G]

exllamav2 takes the opposite approach to llama.cpp for prompt-sized batches
[S: `exllamav2/exllamav2_ext/cuda/q_gemm.cu:201-260`, `config.h:4-6`]:

- up to 32 rows (`MAX_Q_GEMM_ROWS`): a custom kernel that multiplies half-precision activations
  by the still-quantised weight, in blocks of up to 4 rows (`MAX_Q_GEMM_ROWS_KERNEL`), with the
  kernel variant auto-tuned per shape at run time by timing 200 calls
  [S: `q_gemm_autotune.cuh:8-13`];
- above 32 rows: `QMatrix::reconstruct` dequantises the weight matrix into a preallocated F16
  scratch buffer (`temp_dq`) and `cublasHgemm` does a normal half-precision GEMM
  [S: `q_gemm.cu:235-257`, `q_matrix.cu:328` `reconstruct_kernel`, `499`].

We cannot call cuBLAS (no toolkit at run time), but the idea stands alone: one F16 tensor-core
GEMM kernel (PTX `mma.sync` m16n8k16 on f16) plus one dequantise kernel per format covers every
quant type, including the ones we have not written a tiled integer kernel for. It reads 4x the
bytes per weight compared with MMQ, so it should lose to 3.1 on Q4, but it is far less code than
porting every `load_tiles_*`. llama.cpp's own float path for comparison: `mmf.cu` and
`ggml_cuda_mul_mat_f` [S: `ggml-cuda.cu:2552-2553`, `2612-2613`]. Sensible plan: MMQ for Q4_K,
Q5_K, Q6_K and Q8_0 (the formats in the files we serve), F16 GEMM as the catch-all.

### 3.6 Only compute what is read back. Expected: small for us if already done; large if not. [S for the technique]

- During prefill only the rows that need logits survive to the last layer's tail: `inp_out_ids`
  gathers the output rows before the final norm and the vocabulary projection
  [S: `src/models/llama.cpp:124`, `174-176`]. For a 512-token prompt that is 1 row through a
  49k-wide matmul instead of 512. Our prefill benchmark reports "including the final logits", so
  we appear to do this; confirm it is the last row only.
- Greedy sampling can stay on the device (`argmax.cu`), and llama.cpp has "backend sampling"
  that keeps the sampler chain on the GPU [S: `common/sampling.cpp:398`]. Our profile shows a
  196,608-byte logit download per token; a device argmax or device top-k removes it.

### 3.7 Batching many requests: continuous batching and paged KV (vLLM). Expected: nothing for one user; large for several concurrent users. [G]

- llama.cpp's version is simple and enough for a home box: every loop, `update_slots` adds the
  next sampled token of each generating slot and as much pending prompt as fits into one
  `llama_batch`, then decodes it in `n_batch` chunks; on KV exhaustion it halves the batch and
  retries [S: `server-context.cpp:2748`, `2797`, `3033`, `3600`, `3649`]. Logical batch `n_batch`
  and physical micro-batch `n_ubatch` are separate [S: `src/llama-context.cpp:205-207`]. The KV
  is contiguous cells, one stream per sequence or one unified stream
  [S: `src/llama-kv-cache.cpp:98`, `149-166`].
- vLLM's scheduler gives each step a token budget and walks running requests first, then waiting
  ones, capping any one prompt at `long_prefill_token_threshold` so a long prefill cannot starve
  decoders (chunked prefill) [S: `vllm/v1/core/sched/scheduler.py:805-918`]. When blocks run out
  it preempts the lowest-priority or newest request and frees its blocks (`1016-1048`).
- Paged KV: memory is a pool of fixed-size blocks with a free queue that doubles as the LRU
  eviction order for cached blocks [S: `block_pool.py:181`, `601` `get_new_blocks`,
  `kv_cache_utils.py:251` `FreeKVCacheBlockQueue`]. Each request has a block table; the attention
  kernel takes `block_table`, `cu_seqlens_q` and `seqused_k` so sequences of different lengths
  share a batch without padding [S: `vllm/v1/attention/backends/flash_attn.py:370-382`, `703`].
- TGI's queue forms batches under `max_batch_prefill_tokens` and `max_batch_total_tokens` and
  admits waiting requests into a running batch by `waiting_served_ratio`
  [S: `backends/v3/src/queue.rs:53-206`, `backend.rs:31-32`].

For us: build llama.cpp-style slots first. Paged KV earns its complexity when many sequences of
very different lengths compete for memory, which is not the stated workload.

### 3.8 Loading fast: mmap, pinned staging, async upload. Expected: shorter swaps, no change to tokens/s. [G]

Swap latency is load latency, and the manager's whole job is swapping.

- llama.cpp maps the GGUF and optionally prefetches (`MAP_POPULATE`, `POSIX_MADV_WILLNEED`), or
  uses `O_DIRECT` reads to bypass the page cache
  [S: `src/llama-mmap.cpp:199`, `455`, `463`; `src/llama-model-loader.cpp:559-565`].
- Host buffers that feed the GPU are page-locked with `cudaMallocHost` unless
  `GGML_CUDA_NO_PINNED` is set [S: `ggml-cuda.cu:1498-1503`], and tensor uploads are
  `cudaMemcpyAsync` on the backend's stream [S: `ggml-cuda.cu:3157`]. Driver API equivalents:
  `cuMemAllocHost` or `cuMemHostRegister`, and `cuMemcpyHtoDAsync` [D].
- Device scratch comes from a pool, and there is a virtual-memory pool that grows in place
  [S: `ggml-cuda.cu:361` `ggml_cuda_pool_leg`, `478` `ggml_cuda_pool_vmm`].
- Ollama turns mmap off when host memory is tight or when the whole model goes to a discrete GPU
  [S: `ollama/server/sched.go:1197-1300`], because a mapped file that is also fully in VRAM just
  occupies page cache.
- exllamav3 has its own safetensors loader with a CUDA side [S: files
  `exllamav3_ext/stloader.cpp`, `stloader_cu.cu`; I did not read them].
- [G] Best case for us: read the GGUF tensor data with large `O_DIRECT` reads straight into a
  pinned staging buffer and upload asynchronously in a two-buffer pipeline, so disk read and
  upload overlap. Keep the page cache warm for the *other* model instead of this one.

### 3.9 Sampler pipeline. Expected: small, but needed for correctness of features. [S]

- llama.cpp's sampler is a chain of small objects with `apply` and `accept`
  [S: constructors in `src/llama-sampler.cpp`; assembled in `common/sampling.cpp:187-407`].
  Order in the common chain: logit bias, penalties, DRY, top-n-sigma, top-k, typical, top-p,
  min-p, XTC, temperature, then the final distribution or mirostat [D for the default order].
- Top-k avoids sorting the vocabulary: a 128-bucket histogram finds the cut-off bucket and only
  that tail is partially sorted [S: `src/llama-sampler.cpp:140-199`].
- Grammar is applied lazily: sample first, check the one chosen token against the grammar, and
  only on rejection mask the whole candidate list and resample [S: `grammar_first` branches at
  `common/sampling.cpp:540`, `580-588`]. That keeps the per-token grammar cost near zero in the common case.
- Lazy grammars switch on at a trigger pattern, which is how tool-call syntax is enforced only
  after the model starts a call [S: `common/sampling.cpp:253-254`].
- The reasoning budget is itself a sampler that counts tokens between the start and end markers
  and forces the end sequence when the budget is spent [S: `common/sampling.cpp:298-308`,
  `common/reasoning-budget.cpp`; forced at `server-context.cpp:2465`].
- vLLM and sglang compile JSON schemas to token masks with xgrammar or llguidance, computed on
  CPU threads in parallel with the GPU step [S: backend file names in section 2; D for the
  threading].

### 3.10 Speculative decoding and MTP. Expected: 1.3x to 2x decode on some models, none on others. [D/G]

llama.cpp supports a draft model, n-gram lookup and MTP heads behind one interface, batching
draft tokens into the target's next decode [S: `common/speculative.cpp`,
`server-context.cpp:448-452`, `1012-1108`, `1237-1240`]. Worth doing only after 3.1 to 3.4, since
it multiplies whatever the base decode speed is and needs batch>1 decode to be efficient.

### 3.11 Quantised KV cache. Expected: memory, not speed. [S]

`type_k` / `type_v` can be Q8_0 and similar [S: `src/llama-context.cpp:326-327`, `402`]. Useful
later to fit two models on 24 GB. KoboldCpp, Ollama and exllamav2 expose the same choice.

### Ranking summary

| Rank | Technique | Helps | Expected gain for us |
|---|---|---|---|
| 1 | int8 tensor-core MMQ with 128-column tiles (3.1) | prefill | most of the 19x [G] |
| 2 | prefix KV reuse, checkpoints, slot save (3.2) | time to first token | 10x+ on repeated prompts [G] |
| 3 | fused flash attention on F16 KV (3.3) | prefill, long context | 1.5x to 3x after rank 1 [G] |
| 4 | launch fusion and CUDA graph replay (3.4) | decode | closes most of 140 vs 190 [G] |
| 5 | F16 GEMM fallback for other formats (3.5) | prefill, all formats | broad coverage, about half of rank 1 [G] |
| 6 | device-side argmax / top-k, last-row logits (3.6) | decode | a few percent to 10 % [G] |
| 7 | pinned, async, direct-read loading (3.8) | swap time | seconds per swap [G] |
| 8 | slots and continuous batching (3.7) | concurrency | none single-user; N-fold with N users [G] |
| 9 | speculative / MTP (3.10) | decode | model-dependent |
| 10 | quantised KV (3.11), stream-k (3.1) | memory, tail efficiency | small |

---

## 4. Model management designs worth copying

### What hemogoblin does today [S: its `README.md`, `core.blood`]

One model at a time. `decide()` returns Serve, Wait or Swap from the holder's in-flight count,
its idle time against `linger_s`, and the requester's waited time against `drain_s`
(`core.blood:95-100`). After stopping a model it polls `nvidia-smi` until `needs_free_mib` is free
or `vram_wait_s` passes. `idle_step()` handles `ttl_s` and the home model (`core.blood:112-118`).
The README lists what is missing: authentication, co-loading, retry of a killed stream, request
rewriting, metrics, web UI, per-request keep-alive.

Its three own ideas (the measured handoff, patience and grip, the home model) are not in
llama-swap. Ollama has a version of the first, described below.

### llama-swap [S unless marked]

1. **Three routers behind one interface.** `EvictionFor(target, running, inFlight) -> []string`
   is the whole contract [S: `internal/router/group.go:70`, `matrix.go:84`, `capacity.go:60`].
   Each router answers "which running models must go so `target` can start". hemogoblin's
   `decide()` is the one-model special case of this. Generalising `Holder` to a list and
   `decide()` to return the eviction set would let all three policies plug in.
2. **Groups** [S: `docs/config.example.yaml:913-975`]. Per group: `swap` (one member at a time or
   all together), `exclusive` (loading it evicts other groups or not), `persistent` (other groups
   cannot evict it). Three booleans cover "embedding model always on", "TTS plus STT together",
   and the default one-at-a-time.
3. **Matrix** [S: `config.example.yaml:977-1052`, `internal/matrix/doc.go`]. The operator lists
   allowed combinations with a small expression language (`(g | q) & v & e`), plus an
   `evict_cost` per model. On a request: collect the sets containing the target, cost each by the
   summed `evict_cost` of running models outside it, prefer sets that keep every busy model, pick
   the cheapest. The solver never expands the Cartesian product; it projects the expression onto
   a bitset of only the running models and the target.
4. **Capacity pools** [S: `internal/config/capacity.go:9-111`, `internal/router/capacity.go:76`].
   Declare pools (`gpu0: 24000`, `ram: 128000`) and per-model usage in the same units. The planner
   keeps all busy models if it can, then minimises summed evict cost, then eviction count.
   Nothing is measured; the numbers are the operator's.
5. **Process control** [S: `internal/process/process_command.go`, `runtime_unix.go`]. Each
   upstream starts in its own process group (`Setpgid`, `runtime_unix.go:16`); stop sends SIGTERM
   to the group or runs a configured `cmdStop` (for containers), then SIGKILL after a grace period
   (`process_command.go:541-542`, `685-750`). The health deadline is extended while the upstream
   reports loading progress, so a slow but advancing load is not killed
   (`process_command.go:613-654`). hemogoblin already does the process-group part.
6. **Leases** [S: `internal/router/lease.go:31-178`]. A request holds a lease on its process;
   eviction waits for leases or cancels them, and "late" requests that arrive during a swap are
   parked and drained in order.
7. **Loading state to the client** [S: `internal/router/loading.go:60-290`]. While a model loads,
   the waiting streaming request receives progress text as normal stream deltas, so a chat UI
   shows "loading model..." instead of hanging. This is cheap and clients like it.
8. **Queue priority** [S: `config.example.yaml:1054-1075`]. FIFO with a per-model integer
   priority. Simpler than hemogoblin's `drain_s`/`linger_s` and complementary: priority orders the
   queue, patience and grip decide when to evict.
9. **Filters** [S: `config.example.yaml:626-672`]: `stripParams`, `setParams`, `setParamsByID`
   rewrite request JSON per model. Useful for pinning sampler settings for a voice model.
10. Also: `ttl` and `globalTTL`, `aliases`, `hooks.preload`, API keys with grant hooks,
    `/logs/stream`, `/metrics`, `/upstream/:model`, profiles, peers [S: README.md:59-88].

### Ollama scheduler [S: `ollama/server/sched.go`]

1. **One goroutine owns all load decisions** (`processPending`, line 287). A request either gets
   an already-loaded runner (ref-counted, line 544), or the scheduler tries to load.
2. **Fit before evict.** If something is already loaded it asks `load(..., requireFull=true)`:
   does the new model fit in what is free right now, given predicted VRAM? If yes, co-load. If no,
   pick a victim (lines 366-390). This is the VRAM-aware co-loading that hemogoblin lacks.
3. **Victim choice** (`findRunnerToUnload`, 1757-1787): sort by remaining keep-alive, take the
   first idle runner, otherwise the one with the shortest duration and wait for it to finish.
   The comment admits it does not check whether evicting that one makes enough room.
4. **Wait for VRAM to actually come back** (`waitForVRAMRecovery`, 1528-1589): record free memory
   before the unload, poll every 250 ms, and proceed when at least 75 % of the unloaded runner's
   estimated VRAM has reappeared or a timeout passes. Its comment says typical convergence is
   0.5 to 1.5 s. hemogoblin's check is stricter (an absolute `needs_free_mib` for the next model,
   and a 503 if it never arrives), which is the safer rule. Ollama's baseline-delta idea is a
   good addition for when `needs_free_mib` is 0 or unknown.
5. **OOM retry** (lines 378-388, 1683, 1725): if a load crashes after spawn while other models
   are resident, evict everything, wait, and retry once. Then fail fast.
6. **Automatic context and batch sizing** (834-980): on a load that would not fit, step the
   automatic context length down and choose a generation batch that fits predicted VRAM with
   headroom.
7. **Placement** (1031-1160): prefer the single GPU that fits the whole model, otherwise the
   group with the most free memory; `OLLAMA_SCHED_SPREAD` forces spreading.
8. **`keep_alive` per request** (the `sessionDuration` argument at line 235), with
   `OLLAMA_KEEP_ALIVE` as default. hemogoblin's README lists per-request keep-alive as missing.
9. `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_QUEUE`, `OLLAMA_GPU_OVERHEAD`
   [S: `envconfig/config.go`]. Default max models is 3 per GPU (`defaultModelsPerGPU`, lines 120, 348).
10. The current tree drives a `llama-server` child per model [S: `llm/llama_server.go`,
    `LLAMA_CPP_VERSION` at the repo root] alongside its own Go runners. So it is the same shape
    as hemogoblin: a manager in front of engine processes.

### llama.cpp's own router mode [S: `tools/server/README.md:1578-1955`, `server-models.cpp`]

`llama-server` can now front child instances of itself: model presets, `POST /models/load` and
`/models/unload`, routing by the `model` field, an SSE event stream of load state
(`GET /models/sse`), and download and delete. I read the README headings and not the code.

### What to copy into hemogoblin, in order

| # | Take | From | Why |
|---|---|---|---|
| 1 | Generalise `decide()` to "which running models must go", holder list instead of `Option<Holder>` | llama-swap `EvictionFor` | Unlocks everything below without changing the tested one-model behaviour (a single group with `swap: true` is today's rule). |
| 2 | Co-load when it fits: per-model `needs_free_mib` checked against measured free memory before choosing a victim | Ollama `load(requireFull)`, hemogoblin's own check | README's first listed gap. We already measure; we only need to ask the question before evicting. |
| 3 | `evict_cost` and "prefer plans that keep busy models" | llama-swap matrix and capacity | Makes victim choice explicit; pairs with `linger_s`. |
| 4 | Baseline-delta VRAM recovery as a second signal | Ollama `waitForVRAMRecovery` | Covers `needs_free_mib: 0` and shared desktops where absolute free memory moves. |
| 5 | Loading state streamed to the waiting client | llama-swap `loading.go` | A 75 s load currently looks like a hang. |
| 6 | Per-request keep-alive and unload by name | Ollama `keep_alive`, llama-swap `/api/models/unload/:id` | Small, asked for by clients that speak Ollama conventions. |
| 7 | One OOM retry after evicting everything | Ollama | Turns a class of 503s into a slower success. |
| 8 | Queue priority integer | llama-swap scheduler | Orders waiters; `drain_s` still decides eviction. |
| 9 | Request filters (`setParams`, `stripParams`) | llama-swap | Pin settings per model without touching clients. |
| 10 | API keys, `/metrics` | all of them | README's stated gaps. |

Once the engine is in-process instead of a child server, three things change. A swap can keep the
process and the CUDA context and only free and upload weights, which removes context creation
from every swap [G]. Slot KV can be saved to host RAM across an eviction (section 3.2). And
`needs_free_mib` can be computed from the file (tensor bytes plus KV plus scratch) instead of
observed, as Ollama and LocalAI do (`/api/models/estimate/:id` [S: LocalAI route table]).

---

## 5. Recommendations: the next ten things to build

Ordered by value for the stated goal: match llama.cpp speed on one RTX 3090 and serve a voice
model and a coding model through hemogoblin.

1. **Port MMQ for Q4_K first: activation quantiser plus int8 tensor-core tile kernel.**
   Sources: `quantize.cu:277-409`, `mmq.cuh:28-45` (block layout), `2093-2127` (Q4_K tile load),
   `1330-1420` (mma dot), `3447-3540` (tile loop), `4056-4082` (column width choice); candle's
   `fast_mmq.rs` for the host side. Start with plain tiling and a fixed 128-column tile; add
   stream-k later. This is the single change aimed at the 19x prefill gap. Accept and document the
   small logit drift from 8-bit activations, and change the GPU parity test to compare against
   llama.cpp GPU output.

2. **Add the other formats our files contain: Q5_K, Q6_K, Q8_0, Q5_0.** Same kernel, different
   `load_tiles` and scale layout [S: `mmq.cuh:61-97` for which layout each type needs]. Our
   Q4_K_M files are mixed (the 135M one has 166 Q5_0, 16 Q4_K, 14 Q6_K, 15 Q8_0 tensors
   [S: `eng-gpu/README.md`]), so rank 1 alone will not move a whole model.

3. **Fused attention kernel on F16 KV.** One kernel for QK, online softmax and V accumulation,
   F16 tensor cores for prefill and a vector variant for decode
   [S: `fattn.cu:340-537`, `fattn-mma-f16.cuh`, `fattn-vec.cuh`]. Store KV as F16 in the layout
   of `llama-kv-cache.cpp:245-246`. Removes the `scores` buffer and three launches per layer.

4. **Slots with prefix reuse.** Keep the token list per slot, find the longest common prefix,
   truncate KV and evaluate only the suffix [S: `server-context.cpp:1584-1620`;
   `llama-kv-cache.cpp:392`]. For the recurrent variants add checkpoints
   [S: `server-context.cpp:2332-2356`]. This is the biggest user-visible speedup for chat and
   agent traffic and it is mostly bookkeeping.

5. **Decode: fuse gate/up/activation and norm/scale, then replay the step as a driver-API CUDA
   graph.** [S: `ggml-cuda.cu:4029-4137`, `4213-4219`, `4253-4459`]. Add device argmax so greedy
   callers skip the logit download. Target: the 140 vs 190 gap.

6. **F16 tensor-core GEMM plus per-format dequantise as the fallback path** (exllamav2's design,
   `q_gemm.cu:235-257`). Gives every remaining quant type and F16/F32 weights a fast prefill
   without a tile loader each. Also the natural kernel for safetensors F16 models.

7. **Server surface for real clients: tool calling, JSON schema and GBNF grammar, reasoning split
   and budget, on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`.** Copy llama.cpp's
   structure: schema to grammar [S: `common/json-schema-to-grammar.cpp`], lazy grammar on a
   trigger [S: `common/sampling.cpp:253-254`], budget as a sampler
   [S: `common/reasoning-budget.cpp`], sampler chain objects [S: `src/llama-sampler.cpp`].
   Coding agents do not work without tools, so this gates replacing llama-server for that job
   regardless of speed.

8. **hemogoblin: eviction-set `decide()`, co-loading when measured memory allows, evict cost,
   loading state to clients** (section 4 table, rows 1, 2, 3, 5). This is independent of the
   engine and can proceed in parallel.

9. **Fast load and in-process swap.** Direct or mapped read into pinned staging with async upload
   [S: `ggml-cuda.cu:1498-1503`, `3157`; `llama-mmap.cpp:199`, `455`]; keep the CUDA context
   across swaps; save and restore slot KV around an eviction [S: `server-context.cpp:2552`].
   Measure swap time before and after, since this is what the voice model's users feel.

10. **Parallel slots with llama.cpp-style continuous batching, then speculative decoding.**
    [S: `server-context.cpp:2748-3649`; `common/speculative.cpp`]. Lowest of the ten because a
    two-user home box rarely has concurrent requests on the same model. Paged KV (vLLM) and a
    radix prefix cache (sglang) stay on the shelf until there is a many-user workload.

### What should be measured before trusting this ranking

- A per-kernel profile of our 512-token prefill on the 1.7B model, in the same form as
  `eng-gpu/bench/profile.txt`. I ranked from the decode profile and from reading the code; the
  prefill split between projections and attention is a guess.
- llama.cpp with `GGML_CUDA_DISABLE_FUSION=1` [S: `ggml-cuda.cu:3856`] and with
  `GGML_CUDA_DISABLE_GRAPHS=1` [S: `ggml-cuda/common.cuh:1234`], on the same model, to see how much of its decode speed comes from
  each. That is two runs and gives the real size of recommendation 5.
- llama.cpp built with `GGML_CUDA_FORCE_CUBLAS` [S: `mmq.cu:268-270`] to see what the
  dequantise-plus-GEMM route (recommendation 6) achieves on this card against MMQ.

## 6. Gap-closing study: where we are behind and how the faster engine does it

Written 31 Dec 2026. Reading only: nothing here was run or measured for this section.
Gaps are the numbers from the exclusive card run of that day (SmolLM2-1.7B Q4_K_M unless said). [S] is source I read at
the lines given: llama.cpp `050ee92d0`, directory `ggml/src/ggml-cuda/` (MIT) and
exllamav3 `a7c9ade` under `models/prior-art/exllamav3/exllamav3/exllamav3_ext/` (MIT, Copyright
(c) 2025 Turboderp). Both may be ported with their notice kept. vLLM and sglang (Apache-2.0) do
this work inside PyTorch and cuBLAS, so they offer ideas here and no kernel to take. Every
"expected gain" is a guess. MMQ and MMVQ are being ported by the draft driver owner and are left
out. Nothing from Strata; nothing taken from KoboldCpp.

Ranked by gain over effort.

**1. F16 and F32 prefill, 4x behind (10958 against 45302, 11947 against 49832 on the 135M).**
- What they do [S]: three paths by batch width, `ggml-cuda.cu:2550-2630`. Up to 3 columns on
  Ampere a vector kernel (`mmvf.cu:786-812`); up to 16 columns their own tensor-core kernel
  `mul_mat_f` on 32-row blocks (`mmf.cuh:47`, limits `mmf.cu:133-191`); above 16, which is all
  of a 512-token ubatch, cuBLAS `cublasGemmEx` with the activations converted to F16 once
  (`ggml-cuda.cu:1628-1700`).
- What we do: `half_gemm` (`eng-gpu/kernels/fast.cu:290-320`) converts the two operand fragments
  and accumulates straight into the F32 destination.
- The likely cause [S, exllamav3 `hgemm_f16acc.cu:1-11`]: on GeForce cards a tensor-core product
  with F32 accumulators runs at half the rate of one with F16 accumulators. Their kernel keeps
  F16 accumulators and flushes into F32 registers every 32 terms, so the sum across the row
  stays F32. It needs width % 64 == 0 and outputs % 128 == 0 and falls back otherwise.
- Take: the code. We cannot link cuBLAS (no toolkit at runtime), and `hgemm_f16acc.cu` is a
  self-contained 679-line kernel. Not exact: partial sums are F16, so it belongs to the fast
  path, and F32 files would run with F16 weights.
- Expected gain: 2x to 4x on F16 prefill (guess). Owner: GPU driver.

**2. Decode, fast path 223 against 277.**
- What they do [S]: the whole step is one CUDA graph, captured once and replayed with updated
  parameters (`ggml-cuda.cu:4430-4540`; update `3359-3370`; two identical steps before capture,
  reset when shapes change, `4500-4520`). Before capture the node list is fused
  (`3854-4250`): norm with its scale and with the following add (`4213-4219`), gate, up and the
  activation in one matrix-vector launch (`4022-4146`), a product with its bias (`4150-4210`),
  chains of adds (`4007-4016`), SiLU with the multiply (`4233`), RoPE writing straight into the
  cache (`3934-3938`). The host also keeps the built graph between tokens
  (`llama-context.cpp:1318`).
- What we do: 267 launches a token, about 0.9 ms in `cuLaunchKernel` and 0.76 ms of gaps
  between kernels out of about 7.1 ms (`eng-gpu/bench/README.md`, decode profile). We already
  fuse Q/K/V, gate/up and the residual adds.
- Take: the idea for graph replay through the driver API (exllamav3 does the same and keeps it
  switchable, `graph.cu:15-20`); the code for the norm and RoPE fusions.
- Expected gain: 10 to 25 percent of decode (guess: most of the launch time and gaps). Owner:
  GPU driver.

**3. Exact IQ3_M decode, 98 against 423 (Llama 3.2 1B).**
- What they do [S]: IQ types go through the same matrix-vector kernel as K-quants: activations
  quantised once to 8 bits, grid codes looked up, integer dot (`vecdotq.cuh:1109-1200`,
  dispatch `mmvq.cu:28-33`).
- What we do: the exact path decodes every weight to F32 and adds in order.
- Take: the code, as more cases in the MMVQ port (our `grids.cuh` already holds the tables).
  It is not exact, so it is a fast-path row; the exact path stays as the reference.
- Expected gain: 3x to 4x on IQ files (guess: same algorithm, so about their figure). Owner:
  draft driver owner, with the MMVQ port.

**4. Attention.** We already have a fused kernel on F16 keys and values (`fast.cu:327-459`).
What differs [S]: they pick by batch (`fattn.cu:452-475`): on a 3090 the tensor-core kernel
`fattn-mma-f16.cuh` for everything, with the cache padded to a stride of 256 keys and several
query heads sharing one key head handled as extra columns of one tile (`fattn.cu:352-361`).
Ours keeps 16 query rows a warp in registers and walks 16-key tiles. Take: the idea first
(padding and the shared-head trick), the tile code only if a profile shows attention matters;
at 512 tokens it is a small part of prefill next to the products. Expected gain: under 10
percent of prefill at short context, more at long context (guess). Owner: GPU driver.

**5. Nano experts at batch 1.** Our warm pass spends 42.5 of 69.8 ms a token in experts, and the
chosen ids are read back to the host in each of 28 blocks (`eng-nano-gpu/README.md`). What
they do [S]: for up to 6 or 7 tokens the expert product is the matrix-vector kernel with the
ids read on the card, no host round trip (`ggml-cuda.cu:2643-2651`, limits `mmvq.cu:139-150`);
larger batches sort tokens by expert and run one tiled product (`2655-2720`). exllamav3
selects the top experts in one warp on the card (`routing.cu:83-90`). Take: the code for the
id-indexed matrix-vector case with the MMVQ port; the idea for selection. The read-back exists
to fetch experts that are not on the card, so it goes away only for blocks whose experts are
all resident. Expected gain: up to the 28 synchronisations a token, perhaps 20 to 40 percent
of the expert time (guess). Owner: Nano GPU owner.

**6. Qwen4 prefill, 55 to 63 against 283.** I did not read our Qwen4 GPU code, so this is a
pointer, not a finding. llama.cpp runs a gated delta layer as one kernel
(`gated_delta_net.cu`, 312 lines, called at `ggml-cuda.cu:3100`); exllamav3 has a fused one
with in-place and speculative scan modes (`gdn.cu:252`, `440-442`). If our recurrent blocks
launch per token or per step of the scan, that is the gap. First step: profile launches per
prompt token in `eng-q4-recurrent-gpu` and compare with one launch per layer. Owner: Qwen4 GPU
owner.

**Not worth porting.** exllamav3's bit-identical products across GPU generations
(`det_gemm.cuh`) cost three integer passes; we run on one card.

