# Third-party code and material

The engine is written from scratch in Blood. A few files port or closely follow code from other
projects, and a few are copied unchanged. Each is listed here with its source, commit and licence.
Every licence text named below is in the tree, next to the files it covers.

## Code copied or ported

### llama.cpp and ggml

Source: <https://github.com/ggml-org/llama.cpp>. MIT licence, Copyright (c) 2023-2026 The ggml
authors. Two commits were used: `4066b9d406ec1dd4f82809cd735f515adca607ce` and
`050ee92d04c2e1f639025786dea701c70e7d4204`.

| Our files | Upstream | Commit | Kind | Licence text |
| --- | --- | --- | --- | --- |
| `eng-quant/iq.blood`, `eng-quant/grids.blood` (made by `eng-quant/grids.py`) | `ggml/src/ggml-common.h`: the IQ2, IQ3 and IQ4 codebooks | 4066b9d | tables copied | `eng-quant/LICENSE-ggml` |
| `eng-quant/ggml.blood` | `ggml/src/ggml-cpu`: the order of sums and the activation rounding of the CPU products | 4066b9d | follows the algorithm | `eng-quant/LICENSE-ggml` |
| `eng-forward/ggml.blood` | `ggml/src/ggml-cpu/vec.h`, `ops.cpp`: `exp`, SiLU, softmax and dot order | 4066b9d | follows the algorithm | `eng-forward/LICENSE-ggml` |
| `eng-q4-recurrent/recurrent.blood` (`ggml_silu` and the dot beside it) | `ggml/src/ggml-cpu/vec.h` lines 1280-1326 | 4066b9d | follows the algorithm | `eng-q4-recurrent/LICENSE-ggml` |
| `eng-gpu/kernels/grids.cuh` (made by `eng-gpu/kernels/grids.py`), `eng-gpu/kernels/weight.cuh` | the same codebooks, through `eng-quant` | 4066b9d | tables copied | `eng-gpu/kernels/LICENSE-ggml` |
| `eng-gpu/kernels/fast.cu` and the PTX built from it in `eng-gpu/driver/fast_ptx.blood` | `ggml/src/ggml-cuda/quantize.cu`, `mmq.cuh`, `mma.cuh`, `vecdotq.cuh` | 050ee92 | follows the algorithm | `eng-gpu/kernels/LICENSE-ggml`, `eng-gpu/NOTICE` |
| `eng-grammar/gbnf.blood`, `session.blood`, `schema.blood` | `src/llama-grammar.cpp`, `common/json-schema-to-grammar.cpp` | 050ee92 | ported | `eng-grammar/LICENSE-ggml`, `eng-grammar/NOTICE` |
| `eng-grammar/gbnf_tests.blood`, `match_golden_tests.blood`, `schema_match_tests.blood`, `schema_golden_tests.blood` | `tests/test-grammar-parser.cpp`, `tests/test-grammar-integration.cpp`, `tests/test-json-schema-to-grammar.cpp` | 050ee92 | test cases ported | `eng-grammar/LICENSE-ggml`, `eng-grammar/NOTICE` |

### exllamav3

Source: <https://github.com/turboderp-org/exllamav3>, commit `a7c9ade`. MIT licence, Copyright (c)
2025 Turboderp.

| Our files | Upstream | Kind | Licence text |
| --- | --- | --- | --- |
| `eng-gpu/kernels/hgemm.cuh` and the PTX built from it in `eng-gpu/driver/fast_ptx.blood` | `exllamav3/exllamav3_ext/hgemm_f16acc.cu` | adapted | `eng-gpu/kernels/LICENSE-exllamav3`, `eng-gpu/NOTICE` |

### Arm Optimized Routines

Source: <https://github.com/ARM-software/optimized-routines>, commit
`bf55a9a4002b30ff1b74ecfd13133704c72cda58`. Copyright (c) 1999-2022, Arm Limited (the file
headers say 2018-2026). Dual licensed, MIT OR Apache-2.0 WITH LLVM-exception; used here under MIT.

| Our files | Upstream | Kind | Licence text |
| --- | --- | --- | --- |
| `eng-forward/sincosf.blood` | `math/scalar/sincosf.h`, `sincosf_data.c`, `ha/sinf.c`, `ha/cosf.c` | ported | `eng-forward/LICENSE.arm-optimized-routines` |

ggml's `exp` in `vec.h`, which `eng-forward/ggml.blood` and `eng-q4-recurrent/recurrent.blood`
follow, is itself adapted from Arm Optimized Routines.

## Behaviour followed, no code taken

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
- `eng-forward/testdata/*.f32`: numbers printed by ggml's CPU functions for fixed inputs.
