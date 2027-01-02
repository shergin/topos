# Running the Llama family on topos

This example generates text with released Llama-family weights — the
whole architecture recorded on the tape from the existing op surface:
no new opcodes, no ML dependency, no Python anywhere. Where the GPT-2
example proved the op surface is done for transformers, this one
proves it covers the modern Llama recipe — RMS normalization, rotary
position embeddings, grouped-query attention, and a SwiGLU MLP — and
that the architecture scales as data: one module tree records both
TinyLlama 1.1B and Llama 2 7B, the model picked by a `Family`
descriptor of dimensions and download URLs.

## Quick start

```sh
# TinyLlama 1.1B (default): a 4.1 GB download, quick to a first token.
cargo run --release --features accelerate --example llama -- "Once upon a time"

# Llama 2 7B: a 13.5 GB download, bf16 recommended (see below).
cargo run --release --features accelerate --example llama -- "Once upon a time" 40 bf16 llama2
```

The first run of each model downloads and caches its artifacts from
Hugging Face into `~/.cache/topos/<model>` — shared by every checkout
and worktree, never seen by git. Llama 2 7B comes through an ungated
mirror of the converted layout (`NousResearch/Llama-2-7b-hf`); the
original `meta-llama` repository is gated.

The `accelerate` feature is the right build on a Mac; `simd` is the
portable rung elsewhere. The default build works too, just slower —
the products fall to the safe slice path.

## Arguments

```sh
cargo run --release --features accelerate --example llama -- [PROMPT] [COUNT] [ENGINE] [MODEL]
```

| position | meaning | default |
|---|---|---|
| 1 | the prompt | `The library of this place holds one book` |
| 2 | how many tokens to generate | `40` |
| 3 | the engine: `tape`, `full`, or `bf16` | `tape` |
| 4 | the model: `tinyllama` or `llama2` | `tinyllama` |

The recorded graph attends over a fixed 256-token context, so the
prompt plus the generation count must fit inside it; the example
asserts this up front. Sampling is temperature 0.9 with top-k 40
under a fixed seed, so a given prompt, count, engine, and model
reproduce their text exactly.

## The three engines

**`tape`** generates one token at a time with a KV cache, in f32.
Attention lets each token look at every token before it, through a
*key* row and a *value* row that each earlier token computed once and
that never change afterwards. The cache keeps those rows, so a new
token costs one row through the model instead of a whole window. The
prompt is read through the same plan, one token after another.

**`full`** is the baseline without a cache: the whole 256-token window
goes through the model again for every token. The two engines are two
recorded formulas for one function, so each checks the other: the same
prompt and seed should give the same text. An in-example test
([`tests/decode_tests.rs`](tests/decode_tests.rs)) pins them bit for
bit at toy scale, after every token of a full context.

**`bf16`** decodes like `tape` with the identical module tree over
`Tensor<Bf16>`: the model code is generic over the element type, so
the half-precision variant is one type argument, with the checkpoint
converted at the precision boundary and every matmul accumulating in
`f32` by the payload's contract. Half the memory, its own (coherent)
text — bf16 rounding is a different model, not a noisy copy of the f32
one. At 7B the memory half is the point: bf16 keeps the resident
parameters near 13 GB where f32 wants 27, which is why `bf16` is the
recommended engine for `llama2` on a 32 GB machine.

Measured on an M1 Pro (32 GB) with `accelerate`:

| model | engine | ms/token |
|---|---|---|
| `tinyllama` | `tape` | 140 |
| `tinyllama` | `full` | 1450 |
| `tinyllama` | `bf16` | 250 |

These times come from random weights in TinyLlama's exact shapes, not
from the released checkpoint. The decode engines have not been run on
the released weights yet. A step does the same arithmetic whatever the
weights hold, so the times should carry over: `full` took 1490 ms/token
on the released weights. Whether `tape` and `full` write the same text
on the real model is still to be checked; on the random weights they
chose the same 50 tokens. Llama 2 7B has not been measured with the
cache.

`tape` is about 10 times faster than `full`. Reading the prompt costs
about as much per token as generating does.

## How it works

The model lives in [`model.rs`](model.rs) as a module tree: pre-norm
blocks — each a struct of bias-free projections and `RmsNorm`s
around a grouped-query attention module — stacked in a plain `Vec`,
the whole tree generic over the element type and built from a
[`family.rs`](family.rs) descriptor's dimensions. Each Llama
ingredient is a few lines over the public op surface:

- **Rotary position embeddings** are precomputed cosine and sine
  leaves — they depend only on position and column, and the context
  is fixed at record time, so they embed as constants the way GPT-2's
  causal mask does. The rotation itself is `narrow`, `neg`, `concat`,
  and elementwise arithmetic.
- **Grouped-query attention** slices per-head rank-2 views by
  `narrow` out of the separate query/key/value projections; each
  key/value head rotates and transposes once and serves its whole
  group of query heads. TinyLlama shares 4 key/value heads among 32
  query heads; Llama 2 7B is the one-head-per-group special case —
  plain multi-head attention.
- **The SwiGLU MLP** spells SiLU as `x / (1 + exp(-x))` with a shared
  scalar-one leaf, the same way the GPT-2 example hand-rolls its GELU.
- **RMS normalization** is the crate's own `RmsNorm` facade with the
  checkpoints' epsilon.

Beside `express`, each struct records a one-token decode step
(`express_decode`), and the caches need no engine support: they are
ordinary per-run inputs. Each layer has one cache of keys and one of
values, `[256, key/value heads x head width]`, so the query heads that
share a key/value head share its cache too. A key is rotated by its own
position before it is stored, and no later step changes that position,
so a step rotates only the new row, with the one row of the cosine and
sine tables its position picks. The step reads the caches and returns
the key and value rows it adds; the `Carry` in [`main.rs`](main.rs)
stores them. That makes the step a pure function, and the `Carry` a
plain value the caller owns: to continue one prompt in two ways, copy
it.

The tree's `visit` paths mirror the checkpoints' own tensor names
(`model.layers.{i}.self_attn.q_proj`, `lm_head`, ...), so loading the
pretrained weights is one `named_restore` — but the iteration is the
checkpoint's, not the tree's: the safetensors reader beside this file
streams tensors shard by shard, so only one shard's bytes are ever
resident, and each tensor converts to the tree's element type as it
arrives. At 7B that streaming is the difference between a ~20 GB load
peak and one over 50. Tensors the tree never asked for (older
conversions ship per-layer `rotary_emb.inv_freq` tables) are skipped;
missing or misshapen ones fail loudly through the restore's own
validation. The checkpoints store every `nn.Linear` weight as
`[outputs, inputs]` while topos's projections multiply as
`[inputs, outputs]`, so projection weights transpose once at the load
boundary. The reader widens f32, bf16, and f16 elements — TinyLlama
ships f32, Llama 2 f16.

The prompt goes through the family's SentencePiece-style BPE (the
metaspace convention, ranked merges, byte fallback), hand-rolled in
[`tokenizer.rs`](tokenizer.rs) and verified id-for-id against the
reference implementation; only the JSON syntax of `tokenizer.json` is
read by `serde_json`. The tokenizer round-trips the prompt on every
run as a self-check.

## Troubleshooting

- **The download fails.** The example shells out to `curl`; place the
  model's files under `~/.cache/topos/<model>` by hand and it will
  use them as-is.
- **Memory.** TinyLlama settles around 4.5 GB resident (f32). Llama 2
  7B peaks near 20 GB during the bf16 load and settles near 14 GB
  while generating; the f32 engine wants roughly twice that and is
  not recommended under 48 GB.

What a *faster* Llama would still need is not in this example by
design: reading the prompt in one pass instead of token by token, and
quantized weights, since every step reads all of them. The backend
ladder this example rides — and the emission road the GPT-2 example
takes further — is told in
[docs/acceleration.md](../../docs/acceleration.md).
