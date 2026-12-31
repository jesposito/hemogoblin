# Contributing to hemogoblin

Thank you for helping. The repo holds two things: the manager in the top folder, and the model server
we are writing from scratch in [`engine/`](engine). The manager has one job that must never go wrong:
two model servers must not hold the GPU at once. The core principles below are about keeping that true.

## Core principles

1. **One owner, one lock.** Every start and stop of a model server happens with the `gpu` lock held.
   A change that starts, stops or signals a model anywhere else will not be merged.
2. **Check, do not assume.** After stopping a model, the next one starts only when the GPU reports
   enough free memory. Do not replace a measurement with a sleep or a guess.
3. **Rules stay pure.** Decisions about who waits and who is evicted live in `core.blood` as plain
   functions with no I/O, so they can be unit tested. `main.blood` carries the decisions out.
4. **Pass requests through.** hemogoblin forwards bodies byte for byte. A feature that rewrites
   requests must be opt-in per model and off by default.
5. **Say what you tested.** Keep these apart in commits, pull requests and comments: unit tests,
   runs against fake model servers, and runs on a real GPU. Name the card and the model servers.
   Never claim a hardware run that did not happen.
6. **Small and plain.** Prefer the standard library and the packages already in `package.blood`.
   A new dependency needs a reason in the pull request.

## Local checks

Run these before opening a pull request. None of them touch a GPU.

```sh
blood check
blood lint
blood test
blood build -o hemogoblin
```

`blood lint` must report 0 findings.

For a change under `engine/`, run `blood check .`, `blood lint .` and `blood test` on the packages you
touched, from inside `engine/`. Tests that need a model file or a GPU skip and say so. If you port
code from another project, add it to `engine/THIRD_PARTY.md` with its commit and licence.

## Testing a behaviour change

- A change to the rules needs a test in `core_tests.blood` that fails without it.
- A change to swapping, process handling or proxying needs a run against at least two fake model
  servers, with evidence that their lifetimes never overlapped. Describe the run in the pull request.
- If you have a GPU to spare, a real swap in each direction is welcome. Report the card, the model
  servers, the load times you saw and the relevant lines of hemogoblin's log.

## Hardware safety

- Do not point a test config at a machine that is serving people. An eviction ends in-flight requests.
- Watch system memory as well as GPU memory during a first run with real models. The failure this
  project exists to prevent shows up as swap use climbing.

## Pull requests

- One logical change per pull request, with one clean commit per change.
- Commit subjects: `<area>: <lower-case imperative>`, 72 characters or fewer. Areas so far: `core`,
  `proxy`, `process`, `config`, `docs`, `ci`.
- Update the README in the same change when behaviour, config fields or endpoints change.
- Credit other people's work: keep their authorship and add `Co-authored-by` where their work is included.

## Security

hemogoblin has no authentication yet. Please report a security problem privately, as described in
[SECURITY.md](SECURITY.md), instead of opening a public issue.
