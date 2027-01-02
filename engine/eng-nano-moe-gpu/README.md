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
pub fn Work.wipe(w, mut s)                       // queue zeroes over the scratch; the pools keep their experts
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

One call runs these steps, once each when the batch's experts fit the pool at once:

1. Router probabilities, the latent projection and the shared hidden layer: three matrix
   products through the driver's `Session.vector_rows`, then `nmoe_sigmoid` and `nmoe_act`. For
   up to four tokens the router goes through `Session.fast_router`, one launch each, with the same bits.
2. `nmoe_pick`: top `used` by probability plus bias, ties to the lower id, and the weights.
   At most 1,024 experts and 128 choices.
   The ids are downloaded (`4 * used` bytes a token).
3. `nmoe_hidden`: `act(up . z)` for each chosen expert, read from its slot.
4. `nmoe_latent`: the weighted sum of `down . hidden`.
5. RMS norm with the routed gain, then `latent_up` and `shared_down` through `vector_rows`, and
   their sum. With `Shape.units` off, steps 1 and 5 are one launch each, `nmoe_first` and
   `nmoe_out`.

With `Shape.fast`, calls of 64 tokens and more take the driver's 8-bit tiles for the latent and shared
products. The router stays exact, and so do the experts outside a pass.

A `Pass` holds what a block keeps of up to 8,192 tokens between routing, experts and sum, so that every
expert is copied to the card at most once for all of them. `Pass.experts_checked` also asks for cancellation between expert rounds. Experts already on the card run first, then
those that will not stay, then those the last 256 tokens used most, which are left on the card for the
tokens that follow. Long calls multiply the experts in integer tiles of 64 rows by up to 64 tokens
(`kernels/experts.cu`): the weights are unpacked once for each tile, and `up` writes its result already
rounded and packed for `down`. Tiles begin at every eighth place, the gaps hold `NO_ROUTE`. The layout
follows an idea of OrtariaCore, see `THIRD_PARTY.md`.

The inputs must be 16-byte aligned, as whole session allocations are. A token then gets the same
floats, bit for bit, alone or in any batch.

When a batch names more distinct experts than the pool has slots, the call runs in rounds and
visits each expert once (`Shape.by_expert`, default true): first the routes of the experts
already in the pool, then the absent ones, a pool's worth at a time. Step 3 and the products of
step 4 run each round for the experts that are there; the weighted sum and step 5 run once at the
end, in route order, so the floats are those of a single round. The reads for the second round
overlap the launches of the first. With `by_expert` off, or for a down bank whose latent sum has
no launch of its own, a round is the longest run of tokens whose experts fit, and an expert may
be copied again for a later run.

Measured on a 3090, 31 December 2026: the whole model reading 512 tokens in one call, exact, 224
slots a block, a host tier of 64 slots, every read from the drive, one process, the same pools
before each case. By runs of tokens 10.13 s and 9,361 experts copied (20.4 GB); by expert 5.39 s
and 3,641 (8.2 GB); by runs of tokens again 9.73 s and 9,204. The next token was the same.
With the copies queued as the experts arrive (`moe_tiered` as it is now) 4.94 s and 3,642. That
last step is about as large as the difference between the two equal runs, so one run does not
settle how much it gains.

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

- Every number in the sizing section.
- More than 12 tokens a call, and blocks whose `d`, `latent` or `ff` are not multiples of 128.

## Decode modes

`Shape.units` (default true) runs IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S and IQ2_S expert rows
(`reuses(shape, pool)` says whether a block's two banks qualify) through a kernel in which a
thread reads one 32-value unit of the input once, four floats a load, and reuses it over eight rows. Off, each row
goes through the driver's `dot()` and reads its input again for every weight. Both are exact
paths that differ only in summation order (6.3e-7 at the real widths). Measured on an RTX 3090
on 31 December 2026 at the real widths with made-up weights, one block, one token, experts
resident: 645 microseconds a call with `dot()`, 256 with this path (route 118 to 107, hidden
layer 216 to 50, latent sum 207 to 59, output 138 to 42).
A card test runs every pair of bank formats the real file has against the row sum on made-up
experts; the largest difference seen was 6.2e-7 of the largest value.

## Reading missing experts from the file

`moe_tiered` is `moe_timed` for a caller that keeps experts in an `eng-tier` host tier instead
of a mapping. It takes the tier and a `Source`: the file offsets of the block's two banks, the
tier key of the block's expert 0, the session's registered memory (`Session.open_tier`) and the
number of reading tasks. A round's missing experts are read together, in as many calls as the
tier's slots require, then queued for the card with `ExpertPool.load_host_async`, in order behind the launches already
made. Call `Session.sync` before anything else reads into or closes the tier. Give each block its
own key range in a shared tier. Ids and outputs are the same as `moe`'s: a
card test compares them bit for bit at the real widths, with a tier smaller than one token's
experts and a larger one, with a wrong file offset as the control, and with one read that fails among good ones. Times are
in the section on rounds above.
