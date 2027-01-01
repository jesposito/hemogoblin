#!/bin/bash
# Makes the small files, builds the stage dumper and runs it on them. Processor only.
# usage: dump.sh DRAFT_SOURCE DRAFT_BUILD STAGES_CPP
# STAGES_CPP decodes prompt.u32 in one call and its last token in another, and saves each tensor it
# is asked for by name, and the last logits, as raw floats.
here=$(dirname "$(readlink -f "$0")")
low="nice -n 15"
cd "$here" || exit 2
$low python3 generate.py "$1/gguf-py" "$here" || exit 1
sed -e 's/"l_out"};/"l_out", "result_norm"};/' -e 's/n_threads_batch = 8/n_threads_batch = 2/' "$3" > stages.cpp
$low g++ -O2 -std=c++17 -I"$1/include" -I"$1/ggml/include" stages.cpp -o stages \
    -L"$2/bin" -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$2/bin" || exit 1
for name in loops1 loops2 loops3 loops4 per_loop plain; do
    mkdir -p "$name"
    python3 -I -c "import array,sys; array.array('I',[257,49,87,31,125,12,66,87,256,49,87,31,23,11,15,209]).tofile(open(sys.argv[1],'wb'))" "$name/prompt.u32"
    $low timeout 40 ./stages "$name.gguf" "$name" > "$name.log" 2>&1
    echo "$name exit $?: $(ls "$name/prefill" 2>/dev/null | wc -l) prefill stages, $(ls "$name/step" 2>/dev/null | wc -l) step stages"
    grep -iE "error|invalid|missing|failed|assert" "$name.log" | head -5
done
