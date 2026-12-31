# eng-nano-moe-gpu

Package `nanomoe_gpu`: Nano's latent mixture-of-experts feed-forward on an `eng_gpu.Session`.
The CPU reference, with the maths written out, is `eng-nano-moe` (`nanomoe`).

Real Nano has 28 such blocks of 512 experts, 32.7 GB of expert banks in all, and a token uses 10
experts a block. They cannot all be on a 24 GB card, so the two expert banks of a block live in a
**pool of slots**. An expert that a token is routed to and that is not in a slot is copied from
the host's bank bytes over the slot used longest ago, before the launch that reads it. The same
kernels then read the same bytes, so an output float does not depend on what was resident.

## API

```blood
pub struct Shape { d, experts, used, latent, ff, shared_ff, tokens: u64 }
pub struct Config { scale: f32, eps: f32 }
pub struct Moe { router, latent_down, latent_up, shared_up, shared_down: eng_gpu.Matrix,
                 bias, routed_norm: eng_gpu.DevicePtr<f32> }
pub fn Work.new(mut s, shape) -> Work            // kernels and scratch, once per session and shape
pub fn pool(mut s, shape, slots, up_kind, down_kind) -> eng_gpu.ExpertPool   // slots >= shape.used
pool.routed, pool.fetched(), pool.evicted()      // counters; see eng-gpu/driver/experts.blood
pub fn moe_timed(..same as moe.., mut p: Profile) -> Vec<u32>   // moe, adding where the time went
pub fn work_bytes(shape) -> u64                  // arena bytes of Work.new, no session needed
pub fn pool_bytes(shape, slots, up_kind, down_kind) -> u64   // arena bytes of pool
pub fn moe(mut s, w, m, mut pool, c, up: [u8], down: [u8], x_sc, x_sh, out, tokens) -> Vec<u32>
```

`moe` is `nanomoe.moe_all`: `out = routed + shared`, `d` floats a token. `up` and `down` are the
host's whole banks exactly as the GGUF stores them (expert after expert, so a mapped tensor's
payload). It returns the chosen expert ids, `used` a token, best first; `w.weights` holds their
routing weights on the device.

Every failure is an `eng_gpu.Error`. One call takes 1 to `Shape.tokens` tokens; the tokens are
independent of each other. The pool knows the banks' kinds and one expert's bytes, so `up` and
`down` need nothing beside them: their lengths must be `experts` times `pool.strides()`.

One call is five launches when the batch's experts fit the pool at once:

1. `nmoe_first`: router probabilities, the latent projection and the shared hidden layer.
2. `nmoe_pick`: top `used` by probability plus bias, ties to the lower id, and the weights.
   The ids are downloaded (`4 * used` bytes a token).
3. `nmoe_hidden`: `act(up . z)` for each chosen expert, read from its slot.
4. `nmoe_latent`: the weighted sum of `down . hidden`.
5. `nmoe_out`: RMS norm with the routed gain, `latent_up`, plus `shared_down . shared`.

When a batch names more distinct experts than the pool has slots, steps 3 to 5 run in rounds:
the longest run of tokens whose experts fit, fetch what is absent, launch, repeat. A round never
pushes out an expert it needs itself.

## Sizing the pool: what to measure

The pool's size is the one free number, and nothing here has measured it. In order:

1. **Routing histogram per block.** For a few thousand tokens of real voice-assistant prompts,
   which experts each of the 28 blocks picks. The CPU engine can produce this today with no GPU
   (`nanomoe.Scratch.order` after each token). From it, by replaying the trace through an LRU of
   every size: hit rate against slots, per block. Upstream's one data point is 70 % of slots
   resident for a 90.9 % hit rate. Blocks will differ, so slots should be given per
   block from this curve, not evenly.
2. **Cost of one fetch, end to end.** One expert is about 2.3 MB on average (32.74 GB over
   14,336 experts). Time `ExpertPool.load` from pinned and from pageable host memory, and from a bank
   that is mapped but not in the page cache. FAST-LOAD.md estimates 0.2 to 0.3 ms from pinned
   memory; that is a guess until timed.
3. **Tokens per second fully resident** on a short context, and the same with the pool at the
   candidate size on the recorded trace. With 280 selections a token, each percent of misses is
   about 2.8 fetches a token.
4. **The ids download.** Every call currently waits for the chosen ids. Time it; if it shows,
   resolve slots on the device and download only when an expert is absent.
5. **Prefill rounds.** How many rounds a 64 to 512 token prefill needs at the candidate size
   (distinct experts per batch per block), since each round is three more launches.
6. **Host memory.** The banks have to stay readable on the host: 32.7 GB mapped, and locked if
   fetch latency from the page cache is not acceptable.

## Tests

`nanomoe_gpu_tests.blood`:

- No device: how tokens are grouped into rounds, and the arena sizes. The slot bookkeeping
  (empty slot first, then least recently used) is `eng_gpu.ExpertBook`'s and is tested there.
- With `HEMO_GPU_TEST=1`, blocks 2 and 3 of `models/ref-nano` (F32) and `models/ref-nano-quant`
  (Q4_K, Q8_0, BF16 matrices; IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S banks; IQ3_S and IQ4_XS shared
  expert): output against the CPU package on the same mapped weights and against the oracle's
  `u_routed + u_shared`, tolerance 1e-4; expert ids equal to the oracle's; a second run with
  everything resident fetches nothing and gives the same floats; one token at a time equals the
  batch bit for bit; pools of 3 and of 2 slots (8 experts, 2 used) force fetches and evictions
  inside one call and must give the full pool's floats bit for bit; a pool smaller than `used`
  is refused; the wrong scale misses the oracle (negative control). Every scratch and output
  buffer sits between NaN guards that are checked afterwards.

Observed on an RTX 3090, 31 December 2026, on `eng_gpu.ExpertPool`: both small fixtures pass;
largest difference 4.7e-10 from the CPU package and 1.9e-9 from the oracle; expert ids
identical; with the pools of 3 and 2 slots 262 of 384 routed experts were fetched and 242 pushed
out, floats identical to the full pool; guards intact; `work_bytes` and `pool_bytes` bound the
real allocations.

- With `HEMO_GPU_GEOM=1` as well, block 1 of `models/ref-nano/geom`: Nano's real widths on
  synthetic weights (512 experts, 10 used, latent 768, hidden 4096), through pools of 48, 16
  and 10 slots, which must agree bit for bit with each other. Set `NANO_GEOM_REF` to the
  fixture when the working directory is not the engine root. Observed, same day, one run:
  7.7e-7 from the CPU package, 3.7e-6 from the oracle, expert ids identical, 474 of 480 routed
  experts fetched and 448 pushed out with the pools of 16 and 10, floats identical to the
  48-slot pool; 770 MiB peak for the process.

Regenerate the embedded PTX with `make ptx` (needs `nvcc`; compile only).

## Not tested

- Real Nano weights, speed of any kind, and every number in the sizing section.
- More than 12 tokens a call, and blocks whose `d`, `latent` or `ff` are not multiples of 128.
- `nmoe_out` decodes `latent_up` and `shared_down` one weight at a time; correct for any kind
  the session decodes, likely slow for the packed ones.

## Decode modes

`Shape.units` (default true) decodes IQ3_XXS and IQ2_S expert rows 32 weights at a time, a warp
a row. Off, the rows go through the driver's `dot()`. Both are exact paths; they differ only in
summation order (7.2e-7 at the real widths, measured 31 December 2026 on an RTX 3090, where one
block's call took 1,297 microseconds a token before and 1,100 with unit decode).

`Shape.fast` (default false) sends every product except the router's through `eng_gpu`'s int8
rows (`Session.fast_rows`) where they take the matrix's kind. Inputs are rounded to 8 bits a
group of 32, so the output is close to the exact one, not equal to it. The router stays exact,
so the experts chosen for a given input are the same. Not yet run on a card.
