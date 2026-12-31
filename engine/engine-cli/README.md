# engine-cli

Ask a question on the CPU with the model from the [quick start](../../README.md#quick-start).
Run these commands in `engine/`, the folder containing `workspace.blood`.

```sh
blood build engine_cli.main -o ./hemogoblin-cli
MODEL=models/SmolLM2-135M-Instruct-Q8_0.gguf
./hemogoblin-cli "$MODEL" --chat "What is the capital of France?" --threads 2 --max-tokens 12
```

`--chat` uses the model's chat template. For a model without a template, use `--prompt`
to complete plain text. With `--ids` the input and output are token numbers. The numbers
below are for this model.

```sh
./hemogoblin-cli "$MODEL" --prompt "The capital of France is" --threads 2 --max-tokens 12
./hemogoblin-cli "$MODEL" --ids 504,3575,282,4649,314 --threads 2 --max-tokens 12
```

Use the [server](../server/README.md) for GPU inference and for models such as Qwen4
and Nano that need a different decoder.

The default temperature is zero, which picks the most likely token. Use `--temperature`,
`--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, `--seed` and `--stop IDS`
to control generation. `--threads` takes 1 to 8 and defaults to 8. `--decode` expands every
weight to `f32` in memory first.
The model's end token always stops a run. Timing goes to stderr.

The CLI is a separate package because the server depends on the engine library. Blood builds
program entries in packages that no other package depends on.


Run `blood check .`, `blood lint .` and `blood test .` from `engine/` to check the workspace.
