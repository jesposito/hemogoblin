# nanomoe

Nano's latent shortcut mixture-of-experts feed-forward (eng-arch/NANO.md, "Shortcut MoE" and
"Graph rules for parity"). One token per call, `f32` slices in and out, nothing kept between
tokens, no file I/O. CPU only.

It takes two inputs, both already read from the streams and RMSNormed by the caller:
`x_sc` from the streams before the attention write (`hc_moe_read`, `ffn_pre_exp_norm`) and
`x_sh` from the streams after it (`hc_ffn_read`, `ffn_norm`).

1. Router: `p = sigmoid(ffn_gate_inp . x_sc)`. The `used` experts with the highest
   `p + exp_probs_b.bias` are chosen, equal ranks going to the lower id. Each weight is the
   expert's own `p` times `scale` over the sum of the chosen `p`. The bias ranks and never
   weights.
2. Routed branch: `z = ffn_latent_down . x_sc`. Each chosen expert gives
   `down_e . act(up_e . z)`; these are summed by weight, RMSNormed with `ffn_routed_norm`
   and projected back with `ffn_latent_up`.
3. Shared branch: `ffn_down_shexp . act(ffn_up_shexp . x_sh)`.
4. `out` is the sum of the two branches. `act(x)` is `max(16 * tanh(x / 16), 0)` squared.

## API

```blood
let s = nanomoe.Scratch.new()                        // buffers, sized on first use
let c = nanomoe.Config { used: 10, scale: 3.16, eps: 1.0e-5 }
nanomoe.moe(m, c, x_sc, x_sh, mut s, mut out, workers)       // s.order, s.weights: the route taken
nanomoe.moe_all(m, c, x_sc, x_sh, mut s, mut out, workers)   // several tokens, same floats
s.wipe()                                             // zero the buffers and forget the last route
```

- `Moe<M> { router, bias, latent_down, latent_up, routed_norm, up, down, shared_up,
  shared_down }`: every matrix is an `M: forward.Mat`. `up` and `down` are the `*_exps` banks
  as one matrix each with the expert dimension folded into the rows, which is GGUF's byte
  order: expert `e` is rows `[e * ff, (e + 1) * ff)` of `up` and rows
  `[e * latent, (e + 1) * latent)` of `down`. From a file that is
  `quant.experts(model, name)?.folded()`. Every row range stays inside one expert.
- `s.order` holds the chosen expert ids, best ranked first, and `s.weights` their weights.
  `moe_all` does not keep routes.
- `route(mut probs, bias, scale, mut order, mut weights)` is the router on its own: logits in,
  probabilities left in place.
- `activation(x)` is the activation on its own.
- `workers` splits a product by row, and `moe_all` splits tokens, over at most `MAX_WORKERS`
  (4) threads. Results are the same floats on any count.
- Shapes are `requires` contracts, as in `q4moe`: a wrong shape traps.

## Checks

```sh
export BLOOD_JOBS=4 BLOOD_THREADS=4 BLOOD_NO_VERDICT_CACHE=1
export NANO_REF=$PWD/../models/ref-nano
export NANO_QUANT_REF=$PWD/../models/ref-nano-quant
nice -n 15 blood check . && nice -n 15 blood lint . && nice -n 15 blood test . --show-output
```

Without the variables a missing fixture folder skips its test.

- `nanomoe_tests.blood`: the activation, a router case where the bias changes the ranking
  but not the weights, and one token through a two-expert block with non-unit routed norm
  weights, each with the arithmetic in comments.
- `reference_tests.blood`, against the Strata CPU oracle (commit 03bfd7fa) taps in
  `models/ref-nano`, blocks 2 and 3, twelve tokens, eight experts, two used: `x_sc` and `x_sh`
  in; `r_prob`, `expert_ids` (identical, in order), `expert_weights`, `z_in`, `z_routed`,
  `h_sh`, `u_shared`, `u_routed` and the sum within 1e-5; `route` alone from `r_logits`; one
  expert's `o_e`; a twelve-row `moe_all` on four threads equal to the twelve steps; folded
  `quant.Experts` banks equal to decoded rows.
- Negative controls: a zero router bias changes the chosen experts on some token of each
  block; swapped inputs, scale 1 and one used expert each miss the tolerance; a plain squared
  ReLU and unit norm weights miss the hand-worked values.

- `quant_tests.blood`, against the same oracle on `models/ref-nano-quant` (256 wide, latent
  256, expert banks IQ2_XXS and IQ2_XS in block 2, IQ3_XXS and IQ2_S in block 3, the other
  matrices BF16, Q4_K, Q8_0, IQ3_S and IQ4_XS, `ffn_routed_norm` alternating 0.5 and 2):
  expert ids identical, `expert_weights`, `z_in`, `z_routed`, `z_norm` (norm weights
  included), `u_shared` and the sum within 1e-5 through mapped views; `moe_all` equal to the
  steps. Controls: unit routed-norm weights, and the two banks swapped.
- `timing_tests.blood`: off unless `NANO_TIMING=1`. Real shapes (3072 wide, latent 768,
  expert width 4096, 512 experts, 10 used) with made-up weights as mapped `quant.Matrix`
  views: F32 everywhere, then the expert banks in each kind Nano uses for them (IQ2_XXS,
  IQ2_XS, IQ3_XXS, IQ2_S, IQ3_S, IQ4_XS). The banks hold four distinct experts repeated, so
  the cost of reading ten cold experts out of 30 GiB is not in the numbers. Checks finite
  output and that steps, row-split and token-split runs give the same floats, and prints ms
  per token. Run it with `--release`. One run on a machine at load 34 under `nice -n 15`,
  one block: 34 to 71 ms a token on one thread depending on the bank kind, 15 to 27 ms with
  rows on four threads, 11 to 25 ms a token for four tokens across four threads.

## Not tested

- Any real Nano weight, and parity at 512 experts or ten used: the fixture has eight experts,
  two used. The timing test uses the real counts with made-up weights.
- Strata's oracle has no routed-norm weights of its own. The quantised fixture folds them
  into the oracle's up projection, as NANO.md says Strata's packer does, and this package
  applies them in the norm; the two agree within 1e-5 there.
- Bank kinds IQ3_S and IQ4_XS as banks (they are covered as shared matrices), the MXFP4
  draft banks, and the FWHT128 transform some DMTP5 experts carry.
- Strata's GPU path, including the BF16 rounding of intermediates NANO.md mentions. The oracle
  is Strata's CPU reference, which rounds nothing here.
- The `h_e` tap is not compared on its own; `o_e` right after it is.
- `expert_weights_norm = false` and other gating functions: only the normalised sigmoid
  router Nano uses exists.
- Speed beyond the one noisy run above.

## Reuse

`forward.Mat`, `forward.apply` and `forward.rms_norm` do the arithmetic and `quant.Experts`
supplies the banks. The shape of the API (`Moe<M>`, `Scratch` with `order` and `weights`,
`moe`, `moe_all`, `route`, `MAX_WORKERS`) follows `q4moe` in eng-q4-moe. Nothing is imported
from it: its router is a softmax and its helpers are private, so `fit` and the capped `apply`
are repeated here, three lines each.

## Preferring experts already loaded (not exact)

Off by default. With `Scratch.lean` above zero and `Scratch.resident` holding one flag an
expert, `moe` re-picks after `route` with `prefer`: a flagged expert counts for `lean` more
than its score (a probability plus bias), the best `keep` picks (default 3) are never replaced,
and `Scratch.moved` adds up the picks exact routing would not have made. `Residents` is a
least-recently-used stand-in for a device pool, for measuring this without a card. Not yet run
on real weights.
