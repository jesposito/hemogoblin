# grammar

`grammar` keeps a model's output inside a grammar while it is being sampled. It reads
llama.cpp's GBNF, turns a JSON Schema into GBNF the way llama.cpp does, and tells the sampler
which tokens may come next. It is pure Blood with no dependency on the engine: the caller hands
over the tokenizer's piece bytes and the logits.

The parser, matcher and schema converter are ports of llama.cpp (MIT, see `NOTICE`), so a
`grammar` request field or a `response_format` schema behaves as it does there.

```blood
let g = grammar.Grammar.parse(grammar.schema_to_gbnf(schema_json)?)?   // once per schema
let v = grammar.Vocab.new(pieces, eog_ids)                              // once per model
let s = grammar.Session.new(g)                                          // once per request

// each step, with the logits for the next token:
let t = forward.sample(logits, history, sampling, mut rng)
if !s.allows(v, t) {
    s.constrain(v, mut logits)
    t = forward.sample(logits, history, sampling, mut rng)
}
s.accept(v, t)?
if s.ended() { /* stop */ }
```

Sampling first and constraining only on a miss is what llama.cpp does by default. `allows`
checks one token in about 10 microseconds; `constrain` scans the whole vocabulary the first time
the grammar is in a state. Calling `constrain` on every step also works and is simpler.

## API

- `Grammar.parse(gbnf: str) -> Grammar fails { Bad }`: a GBNF grammar starting at `root`.
  `Grammar.parse_rooted(gbnf, root)` starts at another rule. `Bad.why` says what was wrong.
  Left recursion is refused, as in llama.cpp. `Grammar.dump()` prints the parsed rules.
  `Grammar.parse_with(gbnf, root, tokens: Map<str, u32>)` also resolves tokens named by text
  (`<think>`): `tokens` maps the text to its id, which the tokenizer supplies.
- `schema_to_gbnf(schema_json: str) -> str fails { Bad }`: the GBNF for JSON that satisfies a
  schema: objects with `properties`, `required` and `additionalProperties`; `enum` and `const`;
  arrays with `items`, `prefixItems`, `minItems`, `maxItems`; integer ranges; strings with
  `minLength`, `maxLength`, `pattern` and the `date`, `time`, `date-time` and `uuid` formats;
  `anyOf`, `oneOf`, `allOf`; a list of types; local `$ref` (`#/...`).
  A `pattern` without `^` or `$` allows any text on that side. A valid pattern that a grammar cannot
  express (`\d`, a repetition above 1,999) leaves its field any text, and a length above 1,999 is
  not held. `schema_rules` and `tools_rules` also say which fields that were.
  A schema comes from a request, so a bad one costs little and gives `Bad` with the first problem
  found. Refused are more than 128 schemas inside one another with refs followed, refs that lead
  in a circle inside `allOf`, integer bounds no number fits, more than 100 groups inside one
  another in a `pattern`, a property name of more than 256 bytes beside `additionalProperties`,
  and a finished grammar of more than 4 MiB. `Grammar.parse` takes up to 500 parentheses inside
  one another, 2,000 repetitions of one item and about a million repeated elements in all.
- `tools_gbnf(tools: [std.json.Value], format: ToolFormat) -> str fails { Bad }`: the GBNF for
  one or more tool calls where the name is one of the tools and the arguments satisfy that
  tool's `parameters` (any object when it has none). `tools` is the OpenAI request's list.
  `ToolFormat` picks the form, each one a form `eng_api.StreamParser` reads back:
  `.Hermes` (Qwen) `<tool_call>{"name": N, "arguments": A}</tool_call>`, a newline between calls;
  `.Llama` `<|python_tag|>{"name": N, "parameters": A}`, one call;
  `.Mistral` `[TOOL_CALLS][{"name": N, "arguments": A}, ...]`;
  `.Nano` `[TOOL_CALLS]N[ARGS]A`, repeated for more calls.
  `name` always comes first. `hermes_tools_gbnf(tools)` is the Hermes form.
- `Vocab.new(pieces: [Vec<u8>], eog: [u32]) -> Vocab`: `pieces[t]` is the raw bytes token `t`
  adds to the text (it may cut a UTF-8 character in half); `eog` lists the tokens that end
  generation. Read-only afterwards, so one `Vocab` serves every request for a model.
- `Session.new(g: Grammar) -> Session`: one generation. It copies the grammar, which is small.
  Use a session with one `Vocab` only: its cached masks belong to that vocabulary.
- `Session.lazy(g: Grammar, move triggers: Triggers) -> Session`: leaves the output free until a
  trigger appears and holds it to `g` from the trigger on, so a model may answer in prose or
  call a tool. `Triggers { tokens: Vec<u32>, words: Vec<str> }`: a trigger token switches the
  grammar on and is its first token; a trigger word is plain text, found even when split across
  tokens, and the grammar starts at the word's first byte. `Session.waiting(s) -> bool` is true
  until then; while waiting, `constrain` changes nothing, `allows` is true and `complete` is true.
- `Session.constrain(mut s, v: Vocab, mut logits: [f32])`: sets every logit the grammar does not
  allow next to negative infinity, logits past the vocabulary included. If no token fits at all
  (a dead end for this vocabulary), the end-of-generation logits are left alone so the sampler
  still has something to pick; `accept` then refuses that token and the caller stops.
- `Session.allows(s, v: Vocab, token: u32) -> bool`: the same answer for one token, without
  building the mask.
- `Session.accept(mut s, v: Vocab, token: u32) fails { Rejected }`: advances past the sampled
  token. On `Rejected` the session has not moved. An end-of-generation token is accepted only
  when the text is complete, and ends the session.
- `Session.accept_piece(mut s, token: u32, piece: [u8]) fails { Rejected }`: the same with the
  bytes given directly.
- `Session.complete(s) -> bool`: the text so far is a whole sentence of the grammar.
- `Session.ended(s) -> bool`: an end-of-generation token has been accepted.
- `Session.rollback(mut s, tokens: u64) -> bool`: undoes the last `tokens` accepted tokens, for
  speculative decoding. It remembers `HISTORY` (256) tokens and returns false, changing nothing,
  when asked for more.

## What is tested

`blood test` runs 165 tests:

- llama.cpp's `test-grammar-parser.cpp`: all 15 parse cases compared element by element, and its
  3 refusals.
- llama.cpp's `test-grammar-integration.cpp`: all 14 grammar cases and all 33 schema cases, each
  with its strings that must and must not match, plus its build failures (missing root, missing
  rule, four left-recursion shapes, custom root).
- llama.cpp's `test-json-schema-to-grammar.cpp`: all 75 cases, the generated grammar compared
  as text.
- The token interface: masks, single-token checks, rejection, dead ends, rollback and its limit,
  mask reuse, end of generation, token elements, and characters of two, three and four bytes
  split across tokens.
- The trie mask against the per-token scan in every state of a schema walk.
- Lazy sessions: trigger words, trigger tokens, ending as plain text, a refused trigger; tokens
  named by text; the four tool-call grammars on strings that must and must not match.

`e2e/` is a second package (`eng_grammar_e2e`, depends on `eng_tokens` and `eng_api`) with 8
tests on real vocabularies: Qwen4 (248k tokens, `models/ref-build-eng-q4-ple/vocab.gguf`) and
Nano (`models/ref-build-eng-tokens-nano/vocab.gguf`). A walk takes a pseudo-random allowed token
at every step until the grammar ends; its text must parse through `eng_api.StreamParser` into
calls that fit the tools' schemas.

- Hermes on Qwen4: six walks.
- Llama, Mistral and Nano forms on Qwen4, and Nano and Mistral forms on Nano: two walks each.
- A lazy session passes prose, switches on at the `<tool_call>` token, and its walk parses back.
- The mask equals `allows` from a session that never built a mask, for every Qwen4 token, at
  ten points of a tool call, inside a string and inside a split character included.

Random walks are a sample, not a proof over every sequence. The test's schemas bound string
lengths so walks end; an unbounded string was not walked. No Llama or Mistral vocabulary was
used: those two forms were walked as plain text on the Qwen4 and Nano vocabularies. Bare Llama
JSON without `<|python_tag|>` has no grammar, because the parser does not read it as a call.

The goldens are generated from the llama.cpp test sources at commit `050ee92d0` by three small
scripts that are not part of the package. Nothing here was run against a real model's logits.

## Differences from llama.cpp

- A token named by its text (`<think>`) needs `Grammar.parse_with` and its id; plain `parse`
  refuses it.
- Lazy trigger words are literal text. llama.cpp's trigger patterns (regular expressions) are
  not here.
- A piece whose bytes are not UTF-8 is never allowed. llama.cpp accepts a wrong continuation
  byte in the middle of a piece.
- A remote `$ref` (`https://...`) is refused. llama.cpp's server also resolves none.
- `additionalProperties` beside a property whose name is not ASCII is refused. Reading
  llama.cpp's source, it would split the name's bytes across character classes; that was not run.
- A pattern with a quantifier that has nothing before it, or a stray `]` or `}`, is refused with
  an error. Reading llama.cpp's source, these read past a list or never finish; that was not run.
- Numbers in `const` and `enum` keep the text they had in the schema.

## Speed

Measured on one CPU thread from the wall time of test builds on the real Qwen4 vocabulary (248k
tokens), on a busy machine (load average about 30), so treat the numbers as rough:

- `Vocab.new` with its trie: under 1.8 s together with reading and decoding the vocabulary.
  Build it once per model.
- `allows`: about 5 microseconds when the session has no mask for the state.
- First mask for a state inside a JSON string: about 30 ms. Without the whole-subtree shortcut
  it was about 400 ms.
- First mask for a state inside literal text (a key, a tag): too small to measure this way.

The mask walks a trie of the vocabulary's code points, so a shared prefix is tested once. Where
a character class repeats (the inside of a string), a subtree whose every edge fits the class is
accepted in one go. A state that follows half a UTF-8 character, or a grammar with token
elements, takes the slower per-token scan. A mask is kept for the life of the session and reused
when the grammar returns to the same state. Masks are not shared between sessions. With the
sample, `allows`, `constrain`-on-miss loop most steps never build a mask.

## Upstream request

Draft only, not filed. Blood ships a first-party `grammar` package (JSON Schema, regex, EBNF,
token masks, rollback) that we would rather use than keep a second matcher. From Blood 0.0.28 it
cannot be called from another Blood package:

- Its whole public surface is 40 `@export` functions (`bg_vocab_new`, `bg_compile_json_schema`,
  `bg_matcher_fill_bitmask`, `bg_matcher_accept_token`, `bg_matcher_rollback`, ...). Every Blood
  type and function behind them is `priv`.
- A package that depends on it (`Dep { name: "grammar", source: .Blood, allow_ffi: true,
  allow_callbacks: [...] }`) locks and checks, but a call such as `grammar.bg_abi_version()` is
  refused:

  ```
  [check] rejected service_wiring: a `@c_fn` or `@export` function can be called from Blood
  only in its own package, and can't be a `fn(...)` value.
  ```

What we would need is a small `pub` Blood API beside the C one, with no handles and no FFI
grant:

```blood
pub fn Vocab.new(offsets: [u32], data: [u8], stop_ids: [u32]) -> Vocab
pub fn Compiled.json_schema(v: Vocab, schema_json: [u8]) -> Compiled fails { Bad }
pub fn Compiled.regex(v: Vocab, pattern: [u8]) -> Compiled fails { Bad }
pub fn Matcher.new(c: Compiled) -> Matcher
pub fn Matcher.fill_bitmask(m: Matcher, mut out: [u32])
pub fn Matcher.accept_token(mut m: Matcher, token: u32) -> bool
pub fn Matcher.rollback(mut m: Matcher, tokens: u32) -> bool
pub fn Matcher.is_complete(m: Matcher) -> bool
```

With that, `schema_to_gbnf` plus the GBNF matcher could be swapped for it behind `Session`
without touching the sampler. The GBNF parser stays either way, because the `grammar` request
field has to read llama.cpp's syntax.
