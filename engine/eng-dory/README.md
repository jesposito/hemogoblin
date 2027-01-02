# Dory 2 text decoder

Runs Dory 2 GGUF files (`dory2`) on the processor or a CUDA card. It takes token ids; `eng-model` adds the tokenizer and chat template.

```blood
let m = dory.load(file)?
let st = dory.State.new(m, 2)?
let logits = m.eval(mut st, ids, 4)?
```

The middle layers of the model run several times for each token. The second argument of `State.new` is the number of times, and 0 takes the number in the file. It is fixed for a sequence, because every state depends on it. More loops take more time and memory: each keeps its own delta-product states and, if the file says so, its own keys and values.

Keep the file open while the model is used, because the matrices are read in place. `dory.load(file, .Ggml)?` sums matrix products in llama.cpp's order. Everything else always follows it.

A sequence cannot drop its last tokens, because the delta products and convolutions have moved on: start a new `State`.

## Several chats at once

```blood
let s = dory.Swarm.new(m, 8, 4096, 256)?
s.open(m, 0, 4)?
s.open(m, 1, 1)?
let answers = s.step(m, [forward.Turn { chat: 0, ids: first, want: .Row }, forward.Turn { chat: 1, ids: second, want: .Best(1) }], 4)?
```

A step takes at most one part a chat and answers in the order of the parts. Each chat has its own position and number of loops, and gets the bits it would get alone. A refused step changes no chat. `swarm_bytes` says how much memory a swarm can take beside the weights.

On the processor the chats of a step run one after the other, so a swarm saves memory there and no time.

## On the card

```blood
let g = m.upload(mut s, 16, 8192, 512)?
g.open(mut s, 0, 4)?
let answers = g.step(mut s, parts)?
```

`Model.gpu_bytes` says how much of the session 16 chats of 8192 tokens take, in steps of up to 512 tokens. The chats of a step share every matrix product. Products are exact, so answers follow the processor's without `.Ggml`, which rounds the inputs of NVFP4 products to eight bits. They are not the same bits: the card adds in another order, and a chat in a larger step may differ in the last bits from the same chat alone.

`upload` takes a `Mode` last. With `half`, attention keeps its keys and values in 16 bits, in half the room; `gpu_bytes` needs to know. With `fast`, packed products round their inputs to eight bits, as llama.cpp does. BF16 products stay exact, and two or more rows share the weights they read; from 64 rows on only with `fast`, because the last bits differ there.

Every place has room for the most loops, whatever its chat asks for. If a step fails on the card, its chats take nothing until they are opened again. From 16 rows a step on, three heads that share keys and values also share the reading of them, with the same bits; for that the room for scores grows to as much as 64 MiB where it was smaller, and `gpu_bytes` counts it. `make ptx` rebuilds the kernels.

## Checks

`testdata/generate.py` writes small files with random weights: one that runs at 1 to 4 loops, one with a cache for each loop, and one without the optional tensors. `testdata/dump.sh` saves the stages of the llama.cpp draft for Dory 2 (https://github.com/shan18/llama.cpp at c7a2009584dc). With `.Ggml`, every layer output, the final norm and every logit have the same bits, for a call of 15 tokens and then one more, with one and two workers.

```sh
blood test eng-dory --release
```

More tests compare a real file and are skipped without it. `DORY_REAL` names the file, `DORY_REAL_REF` a folder with stages of the draft and `DORY_LONG` one with its logits for a longer text. With `DORY_DRIFT=1` one of them saves the exact layers of that file to `DORY_REAL_REF/loopsN/exact` and how far another order of sums moves them.

With `HEMO_GPU_TEST=1` the card is held to the processor: the small files at 1 to 4 loops and with eight chats at once, and the real file with 16. Its limit is twice what another order of sums does on the processor. The longer text is only held to the larger change that eight-bit inputs make, and to the same next token.
