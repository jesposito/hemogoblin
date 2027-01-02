# Run your first GGUF model on Linux

### Build from source

Use Linux with Git, curl, Clang 16 or newer and [Blood](https://blood-lang.org) 0.0.29.
If you need Blood, download and read its [installer](https://github.com/anomalyco/blood/blob/v0.0.29/tools/install/install.sh)
before running it. The version argument selects the compiler.

```sh
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/v0.0.29/tools/install/install.sh -o install-blood.sh
sh install-blood.sh --version 0.0.29
export PATH="$HOME/.blood/bin:$PATH"
```

Check the versions, then build all three programs. The first build downloads packages listed
in the two lockfiles.

```sh
blood --version
clang --version
git clone https://github.com/jesposito/hemogoblin
cd hemogoblin
blood test
blood build -o hemogoblin
(
  cd engine &&
  blood build engine_cli.main -o ./hemogoblin-cli &&
  blood build server.main -o ./hemogoblin-server
)
```

### Ask one question

Stay in the top folder. Download [SmolLM2 135M Instruct, Q8_0](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF),
about 145 MB, and check the file.

```sh
mkdir -p engine/models
MODEL=engine/models/SmolLM2-135M-Instruct-Q8_0.gguf
curl -fL -o "$MODEL" "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf"
printf '%s  %s\n' 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 "$MODEL" | sha256sum -c -
```

If the checksum says `OK`, ask a question.

```sh
./engine/hemogoblin-cli "$MODEL" --chat "What is the capital of France?" --threads 2 --max-tokens 12
```

In our CPU test the answer began “The capital of France is Paris.” We stopped after 12 tokens,
partway through the next sentence.

### Serve the same model

In the same terminal, give the model the name `small`. Leave this command running.

```sh
./engine/hemogoblin-server --port 49385 --threads 2 --context 512 "small=$MODEL"
```

When the server prints `127.0.0.1:49385`, open a second terminal and ask the same question.

```sh
ask_small() {
  curl -sS -N -i "http://127.0.0.1:$1/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"small","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":12,"stream":true}'
}
curl -fsS http://127.0.0.1:49385/v1/models
ask_small 49385
```

Look for `small` in the list, then HTTP 200, `X-Engine-Device: cpu`, the answer in pieces
and `[DONE]`. You can now point a client at `http://127.0.0.1:49385/v1` and choose `small`.
Keep both terminals open for the next examples. If port 49385 is taken, choose a free one
and change it in the requests and in both places in the manager config.

### Try an NVIDIA card

Skip this step if you only want the CPU. You need an NVIDIA driver for the GPU. The compiled
kernels ship in the repo. See the
[driver notes](../engine/eng-gpu/README.md) for the card, driver and models tested.

Stop the CPU server with Ctrl-C in the first terminal. Then run it again with `--gpu`.

```sh
./engine/hemogoblin-server --gpu --port 49385 --threads 2 --context 512 "small=$MODEL"
```

Run `ask_small 49385` again in the second terminal. Check for `X-Engine-Device: gpu`.
Fast mode, the one in the benchmarks, is on. Add `--exact` for full precision. `--context` covers the
prompt and the answer together. Leave it out and the server picks a length that fits your card.
To see what fits before you start, put `fit` in front: `./engine/hemogoblin-server fit "small=$MODEL"`.
If you get HTTP 503, check the reply and the first terminal for the reason. To go back to the
CPU, stop the server and leave out `--gpu`.


## Replay the terminal demo

The demo used SmolLM2 135M Instruct in Q8_0 for `small` and Q4_K_M for `other`. In the recording directory, `server` is the compiled server and `a.gguf` and `b.gguf` are those two files. Start it in one terminal.

```sh
./server --port 49386 --threads 2 small=a.gguf other=b.gguf
```

In another terminal, use curl and jq to print just the reply text.

```sh
ask() {
  curl -fsS http://127.0.0.1:49386/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}],\"temperature\":0,\"max_tokens\":12}" |
    jq -r '.choices[0].message.content'
}
ask small 'What is the capital of France?'
ask other 'What is the capital of Italy?'
```
