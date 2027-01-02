# Third-party code and material

The engine is written from scratch in Blood. A few files port or closely follow code from other
projects, and a few are copied unchanged. Each is listed here with its source, commit and licence.
Every licence text named below is in the tree, next to the files it covers.

## Code copied or ported

### llama.cpp and ggml

Source: <https://github.com/ggml-org/llama.cpp>. MIT licence, Copyright (c) 2023-2026 The ggml
authors. The three source commits are `4066b9d406ec1dd4f82809cd735f515adca607ce`,
`050ee92d04c2e1f639025786dea701c70e7d4204` and `6db905fd7330a1684474c418282effaf8f418a6a` (b13707).

| Our files | Upstream | Commit | Kind | Licence text |
| --- | --- | --- | --- | --- |
| `eng-quant/iq.blood`, `eng-quant/grids.blood` (made by `eng-quant/grids.py`) | `ggml/src/ggml-common.h`: the IQ2, IQ3 and IQ4 codebooks | 4066b9d | tables copied | `eng-quant/LICENSE-ggml` |
| `eng-quant/ggml.blood` | `ggml/src/ggml-cpu/llamafile/sgemm.cpp`, Mozilla Foundation (MIT) | 050ee92, 4066b9d | follows the IQ4_NL, F32 and BF16 batch accumulation orders | `eng-quant/LICENSE-llamafile` |
| `eng-quant/ggml.blood` | `ggml/src/ggml-cpu`: the order of sums and the activation rounding of the CPU products | 4066b9d | follows the algorithm | `eng-quant/LICENSE-ggml` |
| `eng-forward/ggml.blood` | `ggml/src/ggml-cpu/vec.h`, `ops.cpp`: `exp`, SiLU, softmax and dot order | 4066b9d | follows the algorithm | `eng-forward/LICENSE-ggml` |
| `eng-dory/load.blood`, `eng-dory/pass.blood`, `eng-dory/gpu.blood`, `eng-dory/kernels/dory.cu` | `src/models/dory2.cpp` and the delta product of the Dory 2 draft, <https://github.com/shan18/llama.cpp> | c7a2009584dc | follows the graph and the order of sums | `eng-dory/LICENSE-ggml` |
| `eng-gemma4/kernels/attend.cu` and its generated PTX | `ggml/src/ggml-cuda/fattn-common.cuh`: the uniform stream-k reduction | 4066b9d | follows the algorithm | `eng-gpu/kernels/LICENSE-ggml` |
| `eng-gemma4/kernels/attend.cu` and its generated PTX | `ggml/src/ggml-cuda/fattn.cu` and `fattn-mma-f16.cuh` | 6db905f | adapts the query head grouping schedule | MIT, `eng-gpu/kernels/LICENSE-ggml` |
| `eng-q4-recurrent-gpu/kernels/chunk.cu` and its generated PTX | `ggml/src/ggml-cuda/gated-delta-net-mma.cu` and `mma.cuh` | 4066b9d | adapts the 16-token state update, eight-warp projection split and Q/K prefetch | `eng-q4-recurrent-gpu/kernels/LICENSE-ggml` |
| `eng-nano-delta-gpu/kernels/rule.cu` and its generated PTX | `gdp3_v3_prepare` and `gdp3_v3_state` in `patches/chonk-v2.4.patch`, <https://github.com/V3sr/chonk.cpp>, MIT, Copyright (c) 2026 V3sr | 7310c976acd0 | adapts the two passes: a rule for every 16 words, then the state through the rules | `eng-nano-delta-gpu/kernels/LICENSE-chonk` |
| `eng-q4-recurrent-gpu/kernels/pairs.cuh`, also in the PTX of `eng-nano-delta-gpu/kernels/rule.cu` | `ggml/src/ggml-cuda/mma.cuh` | 4066b9d | adapts the tiles and products of BF16 pairs | `eng-q4-recurrent-gpu/kernels/LICENSE-ggml`, `eng-nano-delta-gpu/kernels/LICENSE-ggml` |
| `eng-q4-recurrent/recurrent.blood` (`ggml_silu` and the dot beside it) | `ggml/src/ggml-cpu/vec.h` lines 1280-1326 | 4066b9d | follows the algorithm | `eng-q4-recurrent/LICENSE-ggml` |
| `eng-gpu/kernels/grids.cuh` (made by `eng-gpu/kernels/grids.py`), `eng-gpu/kernels/weight.cuh` | the same codebooks, through `eng-quant` | 4066b9d | tables copied | `eng-gpu/kernels/LICENSE-ggml` |
| `eng-nano-moe-gpu/kernels/codebooks.cuh` (made by `codebooks.py`) | `ggml/src/ggml-common.h`: the IQ2 and IQ3 codebooks | 4066b9d | tables repacked to two or three bits a weight | `eng-gpu/kernels/LICENSE-ggml` |
| `eng-gpu/kernels/block.cu` and `eng-gpu/driver/block_ptx.blood` | `ggml/src/ggml-cuda/norm.cu` and `common.cuh` | 050ee92 | follows the fast RMS normalization and block reduction | `eng-gpu/kernels/LICENSE-ggml`, `eng-gpu/NOTICE` |
| `eng-gpu/kernels/fast.cu` and the PTX built from it in `eng-gpu/driver/fast_ptx.blood` | `ggml/src/ggml-cuda/quantize.cu`, `mmq.cuh`, `mma.cuh`, `vecdotq.cuh` | 050ee92 | follows the algorithm | `eng-gpu/kernels/LICENSE-ggml`, `eng-gpu/NOTICE` |
| `eng-gpu/kernels/upstream.cu`, `upstream.py`, `eng-gpu/driver/upstream.blood`, `eng-gpu/driver/fast_rows.blood` and `eng-gpu/driver/upstream_ptx.blood` | `ggml/src/ggml-cuda/mmq.cuh`, `mmvq.cu`, `quantize.cu` and included headers | 050ee92 | imports the matrix, paired SwiGLU, activation and stream-k fixup kernels, adapts the launch policy | `eng-gpu/kernels/LICENSE-ggml`, `eng-gpu/NOTICE` |
| `eng-gpu/kernels/single.cu`, `upstream.py` and `eng-gpu/driver/single_ptx.blood` | `ggml/src/ggml-cuda/mmvq.cu`, `vecdotq.cuh` and included headers | 6db905f | imports the single-vector row kernels for Q8_0, Q3_K, Q4_K and IQ4_NL | `eng-gpu/kernels/LICENSE-ggml`, `eng-gpu/NOTICE` |
| `eng-gpu/kernels/few.cu`, `upstream.py`, `eng-gpu/driver/few.blood` and `eng-gpu/driver/few_ptx.blood` | `ggml/src/ggml-cuda/mmq-few.cu`, `quantize.cu`, `mma.cuh`, `cp-async.cuh` and included headers | 6db905f | imports the kernel for 4 to 24 vectors and its packer for Q4_K, Q5_K and Q6_K, adapts the launch policy | `eng-gpu/kernels/LICENSE-ggml`, `eng-gpu/NOTICE` |
| `eng-grammar/gbnf.blood`, `session.blood`, `schema.blood` | `src/llama-grammar.cpp`, `common/json-schema-to-grammar.cpp` | 050ee92 | ported | `eng-grammar/LICENSE-ggml`, `eng-grammar/NOTICE` |
| `eng-grammar/gbnf_tests.blood`, `match_golden_tests.blood`, `schema_match_tests.blood`, `schema_golden_tests.blood` | `tests/test-grammar-parser.cpp`, `tests/test-grammar-integration.cpp`, `tests/test-json-schema-to-grammar.cpp` | 050ee92 | test cases ported | `eng-grammar/LICENSE-ggml`, `eng-grammar/NOTICE` |
| `server/tools.blood` | `common/chat-peg-parser.cpp` lines 163-182 | 4066b9d | adapts Python-literal conversion for XML tool values | `eng-grammar/LICENSE-ggml` |
| `eng-vulkan/shaders/*.comp`, `*.glsl`, and the SPIR-V built from them | `ggml/src/ggml-vulkan/vulkan-shaders` | 050ee92 | copied unchanged | `eng-vulkan/shaders/LICENSE` |

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### exllamav3

Source: <https://github.com/turboderp-org/exllamav3>, commit `a7c9ade`. MIT licence, Copyright (c)
2025 Turboderp.

| Our files | Upstream | Kind | Licence text |
| --- | --- | --- | --- |
| `eng-q4-ple-gpu/kernels/bf16.cu` and `eng-q4-ple-gpu/bf16_ptx.blood` | `exllamav3/exllamav3_ext/hgemm_f16acc.cu` | adapted the 64 by 64 tile for BF16 through `hgemm.cuh` | `eng-q4-ple-gpu/kernels/LICENSE-exllamav3`, `eng-gpu/NOTICE` |
| `eng-nano-attn-gpu/tiles_ptx.blood` | `exllamav3/exllamav3_ext/hgemm_f16acc.cu` | built from `eng-q4-ple-gpu/kernels/bf16.cu` | `eng-q4-ple-gpu/kernels/LICENSE-exllamav3`, `eng-gpu/NOTICE` |
| `eng-gpu/kernels/hgemm.cuh` and the PTX built from it in `eng-gpu/driver/fast_ptx.blood` | `exllamav3/exllamav3_ext/hgemm_f16acc.cu` | adapted | `eng-gpu/kernels/LICENSE-exllamav3`, `eng-gpu/NOTICE` |

### Arm Optimized Routines

Source: <https://github.com/ARM-software/optimized-routines>, commit
`bf55a9a4002b30ff1b74ecfd13133704c72cda58`. Copyright (c) 1999-2022, Arm Limited (the file
headers say 2017-2026). Dual licensed, MIT OR Apache-2.0 WITH LLVM-exception; used here under MIT.

| Our files | Upstream | Kind | Licence text |
| --- | --- | --- | --- |
| `eng-forward/sincosf.blood` | `math/scalar/sincosf.h`, `sincosf_data.c`, `ha/sinf.c`, `ha/cosf.c` | ported | `eng-forward/LICENSE.arm-optimized-routines` |
| `eng-forward/expf.blood` | `math/scalar/ha/expf.c`, `math/scalar/ha/exp2f_data.c` | ported | `eng-forward/LICENSE.arm-optimized-routines` |
| `eng-forward/logf.blood` | `math/scalar/ha/logf.c`, `math/scalar/ha/logf_data.c` | ported | `eng-forward/LICENSE.arm-optimized-routines` |

### FreeBSD msun

Source: <https://github.com/freebsd/freebsd-src>, commit
`0dd5a5603e7a33d976f8e6015620bbc79839c609`, except where a row says otherwise. Copyright (C) 1993 by Sun Microsystems, Inc. Free to
use, copy, modify and distribute as long as the notice is kept; the file carries it.

| Our files | Upstream | Kind | Licence text |
| --- | --- | --- | --- |
| `eng-forward/log1pf.blood` | `lib/msun/src/s_log1pf.c` | ported, changed for tiny inputs | in the file |
| `eng-forward/tanhf.blood` | `lib/msun/src/s_tanhf.c` and `s_expm1f.c` at `59b19ff14a36bb975819fff8c7bd8648a9b29537` | ported without the overflow cases | in the file |

ggml's `exp` in `vec.h`, which `eng-forward/ggml.blood` and `eng-q4-recurrent/recurrent.blood`
follow, is itself adapted from Arm Optimized Routines.

### OrtariaCore

Source: <https://github.com/OrtariaCore/OrtariaCore>, commit
`7aad5d66782f84865c125df28826d8a69cb5ecf1`. MIT licence, Copyright (c) 2026 The ds4.c authors,
Copyright (c) 2023-2026 The ggml authors, Copyright (c) 2023 DeepSeek.

`eng-nano-moe-gpu/kernels/experts.cu` and its generated PTX follow the idea of its grouped expert
kernels: packed inputs laid out as the integer products read them, and one launch that multiplies,
activates and rounds for the next product. That project credits the joined activation and rounding
to Strata 0.2.42, MIT, Copyright (c) 2026 Niko1221 and the Strata contributors. No lines are copied.
Licence text: `eng-nano-moe-gpu/kernels/LICENSE-ortaria`. The integer tile itself follows
`ggml/src/ggml-cuda/quantize.cu`, `mmq.cuh` and `mma.cuh` of llama.cpp at 050ee92, see
`eng-gpu/kernels/LICENSE-ggml`.

## Behaviour followed, no code taken

[llama.blood](https://github.com/Heman10x-NGU/llama.blood/tree/7accbc030a445b399b7f8cfc548fdd378aa971d1)
(MIT, Copyright (c) 2026 Hemant) informed the server swarm design. One chat reads the common
opening and each chat adds its own ending. This engine copies the matching attention state to
a separate place for each chat. All implementation code here is original.

These projects were read to make the engine load the same files and give the same numbers. The
code here is our own.

- **llama.cpp**, both commits above: the decoder graphs in `eng-arch/SPEC.md`, `eng-q35`,
  `eng-q4*` and `eng-forward` follow `src/models/*.cpp`; the samplers follow its order; the
  tokenizers and chat rendering in `eng-tokens` are tested against its output.
- **Strata**, <https://github.com/Niko1221/Strata>, commit
  `03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3`, MIT, Copyright (c) 2026 Niko1221 and the Strata
  contributors: the `eng-nano*` packages read its model format and match its rounding.

## Tools the tests and benchmarks link against

`engine/testdata/*.cpp`, `eng-gpu/bench/reference.cpp`, `eng-q4-moe/ref/topk.cpp`,
`eng-q4-nextn/ref/greedy.cpp`, `eng-q4-draft/ref` and `eng-q4-text/ref/compare.cpp` are our own
programs that call llama.cpp's public API to produce reference numbers. They contain no llama.cpp
code and are not part of the engine.

## Test material

- `eng-tokens/*.txt`: prompts as llama.cpp renders the chat
  templates stored in public model files (SmolLM2, Qwen2.5, Llama 3.2), kept as expected output.
- `engine/testdata/*.gguf` and `*.f32`: small synthetic models with seeded random weights, made
  by the Python scripts beside them, and llama.cpp's logits for them.
- `eng-grammar/e2e/github_tools.json`, `opencode_tools.json`: the tool lists of the GitHub MCP server
  (Copyright (c) 2025 GitHub) and of OpenCode (Copyright (c) 2025 opencode), MIT licence, without
  their descriptions, see `eng-grammar/NOTICE`.
- `eng-forward/testdata/*.f32`: numbers printed by ggml's CPU functions for fixed inputs.
