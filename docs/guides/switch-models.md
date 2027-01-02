# Switch local models on one GPU

Start the engine once with two named GGUF files. A request's `model` field selects which one answers. Both clients can use the same OpenAI-compatible base URL.

1. Follow the [quick start](../../README.md#quick-start). Add `--gpu` and supply both files as separate arguments, for example `small=models/one.gguf` and `coder=models/another.gguf`.
2. Send the quick-start request with `"model":"small"`. Send it again with `"model":"coder"`.
3. Use the server's [fit check](../../engine/server/README.md#what-fits) to see whether both can stay on the card. If only part of an idle model has to leave, the engine can reuse the weights that stayed.

The [switching benchmarks](../benchmarks.md#switching-between-models) distinguish files cached in RAM from reads off disk. To hand the GPU between separate programs, use the [manager](../manager.md).
