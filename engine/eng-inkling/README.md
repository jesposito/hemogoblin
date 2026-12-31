# Inkling 2 text decoder

Runs Inkling 2 GGUF files (`inkling2` and `inkling2_loop`) on the processor or an NVIDIA card. It takes token ids; `eng-model` adds the tokenizer and chat template.

```blood
let m = inkling.load(file)?
let st = inkling.State.new(m)
let logits = m.eval(mut st, ids, 4)?
```

On a card, where `m.gpu_bytes(context, batch)?` says how many bytes of the session it needs:

```blood
let g = m.upload(mut session, context, batch)?
let logits = g.eval(mut session, ids)?
```

The card has no fast mode: products are not rounded to int8. In a looped file every pass keeps its own keys and values there too.

Keep the file open while the model is used, because the matrices are read in place. `inkling.load(file, .Ggml)?` sums matrix products in llama.cpp's order. Everything else always follows it.

What sets the model apart:

- Every layer reads a learned mix of the inputs of all earlier blocks, not only the layer before it.
- Attention has no rotation. A learned bias for the distance between two tokens takes its place, and each head can decline to look at anything.
- Short convolutions run over the last few keys, values and layer outputs, so a sequence keeps those inputs as well.
- All feed-forward layers are mixtures of experts.
- In an `inkling2_loop` file the middle layers run several times. Each pass keeps its own keys and values, and later passes get messages from the one before.

A windowed layer keeps the keys and values of every token, which costs memory in long chats. A sequence cannot drop its last tokens, because the convolutions have moved on: start a new `State`.

## Checks

`models/ref-inkling/generate.py` writes three small files with random weights: without the loop, with it, and with it plus the real file's log floor. With `.Ggml`, every compared stage and every logit has the same bits as llama.cpp 4066b9d for a 16-token prompt, in one call of 15 tokens and then one more, with one and two workers.

```sh
export INKLING_REF="$PWD/models/ref-inkling"
blood test eng-inkling --release
```

The test is skipped when the files are absent. With `HEMO_GPU_TEST=1` another one compares every stage the card keeps, and the logits, with the processor pass. Its limits are twice what rounding alone does to the processor's own stages, measured for each file. `make ptx` rebuilds the embedded kernels from `kernels/inkling.cu`.
