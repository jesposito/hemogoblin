# eng-model

Keep a file or an ordered pair of shards mapped with `eng_model.open(paths)?`. For a Qwen4 loop, put the add-on last and pass the number of passes as the second argument. Use one entry in the list per model.

```blood
let files = Vec.new_linear<eng_model.Files>()
defer { files.drain_with { move f => f.close() } }
files.push_linear(eng_model.open(["nano.gguf"])?)
files.push_linear(eng_model.open(["qwen4.gguf", "qwen4-loop.gguf"], 2)?)
let answer = eng_model.with_models(files.view_linear(), 1) { models =>
    // Both mappings and all bound matrices stay valid throughout this call.
    try {
        let ids = models[0].text.chat([eng_tokens.Message { role: "user", content: "hello" }])?
        let state = models[0].new_state()?
        let first = forward.greedy(models[0].eval(mut state, ids)?)
        models[0].text.words.decode([first])
    } catch { eng_model.Error { message } => message }
}?
```

The optional third argument to `with_models` selects GGML activation rounding for Qwen4 and the generic CPU decoder. The fourth argument limits the context at binding time. Pass the limit the server will actually use. Zero uses the length in the file. Phi-3 chooses its short or long RoPE factors at this point. The callback receives models in input order. The separate mapping and binding stages keep the owners alive for the borrowed matrices. `model.family()` reports the bound decoder family. The decoder, CPU history and device state are tagged unions.

- Models accepted by `engine.config` use `engine.mapped_at` and report `.Llama`. This covers the generic forward path, including Qwen2, Qwen3 and Phi-3. Split RoPE and biased attention require CPU. The hybrid layouts go through `arch.describe` or `arch.split`. Only Qwen4 supports two shards or a loop add-on. Nano draft files are rejected.
- `text.words` is the tokenizer. `text.chat` renders the embedded template with the tool definitions and generation prompt. When a Qwen fixture lacks a template, it uses ChatML. When the template and tokenizer both prepend BOS, the first token is kept only once. A missing tokenizer is an error. `text.stop` contains the GGUF EOS ID.
- `eval` accepts a nonempty token slice, advances the supplied state, and returns the final row of logits. Use `forward.greedy`, `forward.sample` or `engine.drive` on those logits. Drop the state after an evaluation failure.
- `State` implements `slots.State`. A snapshot owns a full copy. LLaMA can shorten its attention history in place. Recurrent models can keep their current position or restore a checkpoint.
- `device_bytes` estimates a reservation. After reserving a region with `eng_gpu.Session`, call `model.upload(mut session, context)?`. Activate that region before `device.prepare(prompt)?` and each `device.eval(model, mut session, ids)?`. Discard device handles when the region goes away. The mappings and CPU bindings stay open across switches.

Run `blood check eng-model`, `blood lint eng-model` and `blood test eng-model` from the workspace root with the fixtures listed in the server README. These tests exercise CPU decoders. The Phi-3 test checks factor selection against the tiny tokenizer-free fixture in `engine/testdata`. They do not measure GPU parity or switching speed.
