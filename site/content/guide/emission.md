# Emission

## The plan as text

A compiled plan is already a closed, statically shaped tensor function: parameters and inputs in, the declared results out. `Plan::emit_stablehlo` writes it as text — a StableHLO module an industrial runtime such as XLA compiles and runs. Nothing XLA-shaped links into the crate; the text is the boundary, and emission is a sibling of `describe`, not a second compiler.

{{figure emit_chain}}

The function's arguments are the sources in recording order, parameters first. Its body is the schedule: one StableHLO op per scheduled node, named `%vN` after the node's index, so a line of the dump and a line of the module are the same node. Constants become `stablehlo.constant`; a `Sum` becomes a `reduce` with an explicit zero; a `Broadcast` becomes `broadcast_in_dim`.

## A training step as one function

Because the gradient is recorded as spec, a training step emits as one function: `(parameters, batch) -> (loss, gradients...)`. The host keeps the update loop as plain payload arithmetic and sends the parameters with every batch. [`makemore_mlp_emitted.rs`](../../examples/#makemore_mlp_emitted) trains that way through a resident XLA process and grades the losses against the in-crate plan on the page.

{{figure walk_hlo nocode}}

## Result order is declared

The plan's results are the entry's roots then its observes, in the order they were declared, deduplicated to the first occurrence. Emission does not invent an output convention; it returns exactly that list, and `Plan::results` is the same list as symbols.

{{figure emit_results}}

## Raises

The catalog's matches have a second job. At home an elected pattern calls a fused kernel; abroad it becomes the other compiler's named op. The im2col-and-multiply chain a convolution records becomes `stablehlo.convolution`; a max-pool window becomes `reduce_window`; the batch-norm formulas become `batch_norm_training` and `batch_norm_inference`. That is how a small instruction set still hands an industrial backend the op it is good at, without a `Convolution` instruction and its own backward rule.

{{figure emit_conv}}

## Compositions, written out

What did not earn an instruction is emitted as the composition it is. One attention head is a product, a scale, an additive mask, the softmax spelled from the stable log-softmax, and a product with the values; the module says so, and the receiving compiler is free to fuse it back.

{{figure emit_attention}}

## The plan as Rust

The same plan can be written for a different compiler: the one already building your own crate. `Plan::emit_rust` writes it as one ordinary Rust function over fixed-size arrays. It is meant for a small model that has to answer quickly inside your own program, where interpreting a plan costs more than the arithmetic does: the interpreter walks the schedule and allocates a tensor for every value on every call, and the emitted function does neither.

{{figure emit_rust}}

Each comment is the plan's own line for that node, and the code under it is what that node needed. Layout operations such as a broadcast or a transpose write no code at all, a chain of elementwise operations becomes one loop, and a matrix product is one call of the crate's own reference kernel. The function is generic over the number type, so one text serves `f32` and `f64`.

The weights do not appear in the text. `Plan::sources` packs them into one block that the function reads, so retraining means packing again, not emitting again. The block carries the plan's fingerprint, a hash of the plan's structure, and the function states the fingerprint it was written from: a generated file left behind by a model change refuses the new weights at its first call instead of misreading them.

The function follows the plan's numerics posture, the fidelity the plan demands of its kernels. From a plan lowered with `Numerics::Exact` it computes exactly the interpreter's bits. From a `Numerics::Portable` plan, every `exp` and `tanh` uses the crate's fast vector kernels inside the function's own loops: within 2 units in the last place of the exact result, and equal bit for bit to a run of that plan, in every build. A `Fast` plan writes the same function as a `Portable` one, because emitted code never calls a hardware backend. A model with neither `exp` nor `tanh`, like the one above, gets the interpreter's bits every time.

You name the function, and its arguments if you like: `plan.emit_rust("signal", [(features, "features")])` calls the argument of the input `features` by that name in the signature. The list also sets the order of the arguments: the named ones come first, as listed. An input left out of the list is called `input_N`, after its node number, and follows them in the plan's order; `[]` names none. A call is positional, and two arguments of one shape that trade places still compile, so name every input when there are several. The list never changes the arithmetic in the body.

There are two roads from the text to a served function. The first is a checked-in file: a small generator writes the text to a `.rs` file you commit, and the serving code includes it. A model change shows up as a diff to review, and regenerating is an explicit step. [`emit_rust.rs`](../../examples/#emit_rust) is that loop end to end, with the call timed against `Plan::forward`.

The second is a build script, a `build.rs` that Cargo runs before it compiles your crate. `Plan::emit_rust_to_out_dir` writes the function into the directory Cargo gives the script, and `include_emitted!` brings it into the program:

```rust
// In `build.rs`:
let model = model::record();
model
    .serving_plan()
    .emit_rust_to_out_dir("score", [(model.features, "features")])
    .expect("the model lowers to Rust");

// In `src/main.rs`:
topos::include_emitted!("score");
```

Cargo runs the script again when a file of the package changes, so the function is never older than the model. The price is that the generated code lives under `target/` and not in git, with no diff to review. The model sits in one file that is compiled into both the script and the program. [`examples/scorer/`](https://github.com/shergin/topos/tree/master/examples/scorer) is a whole crate built this way: it trains a small network, serves 1000 requests through the function under `Portable`, replays them through the plan, and checks a digest of the answers against a number pinned in its source. CI runs it on x86 Linux and on Apple Silicon against that one number.

Every operation lowers, so dense, convolutional, attention, and embedding models emit, and so do their losses with the recorded gradients. An embedding lookup, which picks rows of a table by number (one row per token id, say), takes those row numbers as a plain `&[usize; count]` argument rather than as a matrix, and the function checks each one against the table when it runs; row numbers recorded as a constant in the model were checked when they were built. Two unusual plans are refused with errors of their own: a lookup whose row numbers the model computes (`EmitError::SelectionSource`), and an input used both as row numbers and as an ordinary matrix (`EmitError::SelectionElements`).

Every value the function stores lives in an array on the stack. Values that are never needed at the same time share a *slot*, one array that holds one value after another, so a call needs room for the values it holds at once and not for every value it computes. A 4-layer attention model (128 tokens, 32 wide, `f32`) runs on a 192 KiB thread stack on an Apple M1 Pro. The function's own documentation states how many elements a call keeps.

A model with very large values or large results can still overflow the stack. Results count twice, because the caller receives them by value and so holds them once more. Bind the returned tuple whole and borrow its fields; destructuring it into names copies every result again. Emit a very large model as several functions instead, each a slice of the same recording declared with `Entry::given`: [Say what you are given](../plans/#say-what-you-are-given) explains the slices, and [`examples/gpt2-emitted/`](https://github.com/shergin/topos/tree/master/examples/gpt2-emitted) runs GPT-2 that way.

## Conformance

Rust emission is checked bitwise. It calls the interpreter's own kernels in the recorded order, so from an `Exact` plan its results are the bits of `Network::forward`, and from a `Portable` plan the bits of a `Portable` plan run; the emitted files under [`tests/emitted/`](https://github.com/shergin/topos/tree/master/tests/emitted) are checked in from both, and the test suite compiles them and compares every result in `f32` and `f64`.

For StableHLO, the slow run checks the other side of the boundary. When `TOPOS_STABLEHLO_VALIDATOR` and `TOPOS_STABLEHLO_EVALUATOR` point at a toolchain — [`tools/validate-stablehlo.py`](https://github.com/shergin/topos/blob/master/tools/validate-stablehlo.py) and [`tools/eval-stablehlo.py`](https://github.com/shergin/topos/blob/master/tools/eval-stablehlo.py), which use the MLIR bindings a `jax` install bundles — every emitted module in the test suite is parsed by an external parser and executed by the StableHLO reference interpreter, and its results are checked against the plan's own within an envelope. Where float physics forbids bit-identity the check is a tolerance, and a miss is reported, not skipped. CI runs this job.

On a language model, the in-crate run, the in-crate plan, and XLA on CPU produce the same text. The same module through a vendor GPU plugin ran faster and was wrong — and the disagreement was provable because three independent implementations agreed with each other and it did not. [GPT-2 on topos](../../examples/gpt2/) tells it in full.

## Where next

- [Fusion raises](../../openings/fusion-raises/) and [the oracle ships](../../openings/the-oracle-ships/) — the two decisions behind this page.
- [Acceleration](../acceleration/) — the measured serving numbers, in-crate against XLA.
