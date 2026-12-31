# eng-stage

Decides the order in which a model's weights go to the card, so generation can start before
the load completes. Package name `stage`. It works on file offsets only: it never opens a model
file, never touches the GPU, and depends only on `load` for the `Span` type.

## The idea

- **Stage 0, the core**: everything needed to run a token except the expert banks. Once it has
  landed the model can generate, fetching each expert it misses.
- **Stages 1..n**: experts, hottest first, in batches of a chosen byte size. Hotness comes from
  a routing histogram; with none, the order is file order.
- **Queue jump**: when the router picks an expert that has not been loaded, `demand` hands out
  its ranges at once and removes it from the queue, so no later stage loads it again.

One expert of one block (a `Unit`) always travels whole: its up, down and optional gate ranges.

## Use

```blood
let layout = stage.layout(tensors)?              // or build stage.Layout by hand
let t = stage.Tracker.new(move layout, stage.read_counts(text)?, 268435456)?
upload(load.plan(t.core(), slot_bytes)?)         // stage 0, then start generating

// between forward calls, while the pool has empty slots:
if t.next_stage() is .Some(s) {
    upload(load.plan(stage.spans(s.parts), slot_bytes)?)
    t.landed(s.units)
}

// on a miss:
match t.demand(block, expert)? {
    .Resident => {},
    .InFlight => {},                             // wait for the stage that carries it
    .Load { parts } => { /* load now, then t.landed([Unit { block, expert }]) */ },
}
```

| Call | Effect on the unit |
|---|---|
| `next_stage()` | waiting to in flight, for a batch |
| `hot_set(per_block)` | waiting to in flight, for the hottest units of each block up to its free pool slots (prewarm) |
| `demand(block, expert)` | waiting to in flight, returns its parts; otherwise reports the state |
| `landed(units)` | in flight to resident |
| `failed(units)` | in flight to waiting (retry later) |
| `taken(units)` | waiting to resident (someone else loaded it, such as a pool filling a miss) |
| `evicted(block, expert)` | resident to waiting |
| `is_resident(block, expert)`, `waiting()` | lookups |

Each `Part` carries its unit, its `role` (`stage.UP` 0, `stage.DOWN` 1, `stage.GATE` 2), the
index of its bank in `Layout.banks` and a `load.Span`. The role comes from the bank, never from
file order: some files store the down bank first. The span's `dst_offset` is the bank's own
home for that expert; a caller with a smaller pool calls `retarget` to point each part at the
slot its unit was given. Stage parts are sorted by file offset so `load.plan` merges
neighbouring experts into large reads. Demand parts are in bank order.

`Tracker.new` refuses a layout where the core and a bank share a byte, or where the banks of
one block disagree on the expert count. The tracker is plain single-threaded state.

## Prewarming a pool

The hottest experts of each block go into that block's empty pool slots before the first token.
With eng-gpu's pool calls (`admit`, `destination`, `commit`, `cancel`) the caller's glue is:

```blood
if t.hot_set(slots_per_block) is .Some(s) {
    let slot: Map<stage.Unit, u64> = Map.new()
    for u in s.units { let _ = slot.insert(u, pools[u.block].admit(mut session, u.expert)?) }
    let parts = s.parts.clone()
    stage.retarget(mut parts) { p => pools[p.unit.block].destination(slot[p.unit], p.role)? }
    upload(load.plan(stage.spans(parts), slot_bytes)?)      // load.with_loader + upload_staged, then sync
    for u in s.units { pools[u.block].commit(mut session, slot[u])? }
    t.landed(s.units)
}
```

If the upload fails, `cancel` each slot and call `t.failed(s.units)`; the units wait again and
the next `hot_set` offers them. The pool calls match the signatures in
`eng-gpu/driver/experts.blood`; the example itself has not been compiled or run against a card.

When the whole bank is already mapped on the host, the pool can copy the hot experts itself,
and the tracker only chooses them:

```blood
if t.hot_set(slots_per_block) is .Some(s) {
    for block in blocks { pools[block].prewarm(mut session, stage.ids(s.units, block), up[block], down[block])? }
    t.landed(s.units)
}
```

## Routing histogram

```
hemo-routing 1
<block> <expert> <count>
```

`write_counts` and `read_counts` convert it. Lines may repeat and are summed, so a recorder can
append. Units the layout does not have are ignored.

## Tests

`blood test .` Nine tests on fabricated layouts (among them the per-block hot set and
`retarget` with a block stored down first): every byte handed out exactly once across
stages and queue jumps (8 seeded interleavings), core checks, ordering by count, stage size and
part order, every state change, histogram round trip and errors, and a layout built from the
voice model's test-file sizes.

A tenth test, in `header_tests.blood`, binds the header of `models/ref-nano/geom/tiny.gguf`
(no weight values read) and checks that the core equals the binding's resident bytes minus the
token rows, that a demand returns exactly the ranges `Placement.expert_span` names, that the
counted unit is staged first, and that stages plus the demand add up to the bank bytes. It
skips itself when the file is absent.

## Not done

- No test against the coder model's header or the full-size voice model's: only the voice
  model's small test file. The composer has to supply the coder model's bank tensor list.
- Nothing has run on a GPU, and no first-token time has been measured.
- No recorder in the engines yet: they have to count the routed ids and write the file.
- A unit evicted by the pool waits again, so a caller that keeps calling `next_stage` on a full
  pool would reload it. Stop staging when the pool has no empty slot.
