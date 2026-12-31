# engine-cli

The `engine` package from the command line. It is its own package because Blood does not build
a program entry from a package that another package depends on, and `server` depends on `engine`.

```sh
blood build engine_cli.main -o engine
./engine MODEL.gguf --ids 504,3575,282,4649,314 --max-tokens 32     # ids in, ids out
./engine MODEL.gguf --prompt "The capital of France is"             # text in, text out
./engine MODEL.gguf --chat "What is the capital of France?"         # the model's chat template
```

Other flags: `--temperature` (0, the default, is greedy), `--top-k`, `--top-p`, `--min-p`,
`--repeat-penalty`, `--repeat-last-n`, `--seed`, `--stop IDS`, `--threads` (1 to 8, default 8),
`--decode` (expand every weight to `f32` in memory first, instead of multiplying from the file).
The model's end token always stops a run. Timing goes to stderr.


`blood check . && blood lint . && blood test .`
