# Run many coding agents on one Qwen model

Give every agent the same instructions first and put its own task at the end. Start the GPU server with `--swarm shared --chats 16` so it can read that common beginning once. Sharing is off by default and supports plain attention models only.

```sh
./hemogoblin-server --gpu --port 49385 --context 4096 --swarm shared --chats 16 agents=/path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

On 2 January, each agent sent Qwen3 4B Q4_K_M the same 2,000 tokens followed by 50 of its own. These are seconds until the **last agent's first word** on one RTX 3090. Both columns are hemogoblin.

| Agents | Mode | Sharing off | Shared prefix |
|---:|---|---:|---:|
| 4 | Fast | 1.25 s | 0.36 s |
| 16 | Fast | 5.04 s | 0.55 s |
| 16 | Exact | 31.0 s | 5.67 s |

Keep the shared instructions identical, including their order. Put agent-specific context after them. [Start the engine](../../README.md#quick-start).
