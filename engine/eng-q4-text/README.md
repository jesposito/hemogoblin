# Qwen4 text parity

The tests compare eng_tokens with llama.cpp 4066b9d plus qwen4exp-loop.patch.
They only open a local, zero-tensor GGUF and the three JSON files beside it.
Q4_TEXT_REF selects that directory and makes missing files an error. The
default is models/ref-build-eng-q4-ple. With no local vocabulary and no
override, tests print a skip message.

```sh
export Q4_TEXT_REF="$(cd ../models/ref-build-eng-q4-ple && pwd)"
BLOOD_NO_VERDICT_CACHE=1 blood test . --show-output
```

## Reproduce the reference

Use an isolated, ignored scratch directory with the pinned llama.cpp checkout
under source, patched with qwen4exp-loop.patch. Run from eng-q4-text. Supply
Q4_HEADER explicitly only when authorized to read the first shard's metadata.
The extractor reads the 70 key-value records and stops before the tensor
descriptors. It keeps only the architecture and tokenizer keys. It checks
the known header bound of this specific Q3_K_XL shard.

```sh
set -eu
umask 077
ref="$PWD/ref"
cd ../models/ref-build-eng-q4-ple
test "$(git -C source rev-parse HEAD)" = 4066b9d406ec1dd4f82809cd735f515adca607ce
python3 "$ref/vocab.py" "$Q4_HEADER"
cp "$ref/cases.json" .
cmake -S source -B text-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_CXX_FLAGS_RELEASE="-O0 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O0 -DNDEBUG" \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF
cmake --build text-build --target llama-common -j 3
c++ -std=c++17 -Isource/common -Isource/include -Isource/ggml/include -Isource/vendor \
    "$ref/compare.cpp" -Ltext-build/bin -Wl,-rpath,"$PWD/text-build/bin" \
    -llama-common -llama -lggml -lggml-base -o compare
./compare
```

The reference loads vocabulary only. Each text runs through llama_tokenize
with add_special enabled, with parse_special both off and on. Automatic BOS
and EOS insertion are disabled in this header. llama_detokenize must recover
the original bytes. The chat cases run the actual Jinja template through
common_chat_templates_apply with all combinations of thinking, two function
tools and an assistant generation prompt. Chat verification covers rendered
bytes. It does not assert that retokenizing a flat prompt preserves the
boundary between user text and template-provided control tokens.
