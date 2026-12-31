# eng-routing

Records which experts a model's router picks and answers "how big does the pool have to be?".
Package name `routing`. No dependencies, no FFI, no capabilities outside tests.

## Recording

An engine keeps a `routing.Recorder` in its state, made with `Recorder.off()`, and calls
`st.routes.note(block, ids)` after each expert-layer call for one token, with the ids the router
chose. A caller turns it on with `st.routes.on = true`. Off, `note` is one test of a flag.
(An `Option<Recorder>` does not work here: Blood's `is .Some(r)` binds a copy, so notes made
through it would be lost.)

At the end of a run:

- `r.trace()` gives the full record in order, a `hemo-trace 1` header and then one line per
  call, `<block> <id> <id> ...`. This is what a pool replay needs.
- `r.histogram()` gives picks per (block, expert), most picked first, in the `hemo-routing 1`
  format that `eng-stage` reads to load the hot set first.

## Sizing the pool

`routing.replay(calls, slots, prewarm)` runs a trace through one least-recently-used pool of
`slots` per block and counts the uses that would have missed. It follows the GPU pool's rule:
a call first refreshes the experts it finds, then loads the missing ones over the coldest
slots. `routing.table(calls, sizes)` does that for a list of sizes, once from an empty pool and
once prewarmed.

The prewarmed figure starts each pool with that same trace's most picked experts, so it is the
best case. A real hot set comes from earlier runs and will do worse on new text.

To print the table for a trace file:

```
ROUTING_TRACE=<file> blood test . -k ROUTING_TRACE --show-output
```

`ROUTING_SIZES=10,16,32` picks the sizes; `ROUTING_HISTOGRAM=<file>` also writes the histogram.

## Tests

`blood test .`: trace round trip and malformed input; histogram order; replay miss counts
worked out by hand for pools of 0, 1, 2 and 3 slots, empty and prewarmed; the table text.

## Not done

- No trace from a real model yet, so no pool size is recommended here.
- The replay keeps no notion of time or bytes: it counts misses, it does not price them.
