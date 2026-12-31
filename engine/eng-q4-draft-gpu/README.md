# Qwen4Exp speculative decoding on one session

Upload a complete plain target with `q4_gpu.upload`. Pass the layer supplied
by `q4_draft.with_layer` to `q4_gpu.upload_draft` in the same session. The
caller owns the session and all model mappings.

```blood
let state = q4_draft_gpu.State.new(mut session, gpu, model, history)?
let out = q4_draft_gpu.generate(mut session, gpu, model, draft, mut state,
    prompt, q4_draft.Options { limit: 64, lookahead: 3 })?
```

Use a fresh state per request. Reserve at least prompt length plus output
limit in both histories. Batch capacity must cover the prompt and a pending
target ID followed by all proposals. The target, draft and saved seed are
session-specific. Discard the state on failure.

The pure `q4_draft.drive` loop compares greedy IDs on the host. Target
residuals, draft feedback and shifted catch-up rows stay on device.
After each verification the target keeps the accepted prefix, and draft
attention truncates back to the start of the round. Catch-up pairs each
confirmed token with its preceding target residual. A separate device row
holds the last accepted residual until the next round.

Run only under a coordinated small GPU slot. Set QWEN4_REF to the absolute
path of the fabricated fixture. The parity test uses a 64 MiB session.
It compares both stock llama.cpp continuations from the CPU driver tests
and verifies independent target-only greedy results on the same GPU.

The test also replays confirmed IDs into a fresh draft cache one token
at a time. Its next logits must match to 1e-4 after full acceptance,
partial acceptance and repeated rollback. On the tiny F32 fixture the
two-token prompt accepts 1 of 1 at depth 1 and 1 of 2 at depth 2. The
16-token prompt accepts 0 of 186 at depth 3 over 64 output positions.

Generation reserves recurrent checkpoints once for the smaller of the
output limit and one plus lookahead. It skips this allocation for a
target-only run or at most one output position.
