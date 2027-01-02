# Acceleration

Hardware backends are opt-in cargo features; the crate's own
vector kernels for `exp` and `tanh` are in every build. Turn a
feature on and a `Fast` plan dispatches inside the payload: nothing
to call, nothing to configure. Whatever a backend declines, the
crate's own kernels still run. Features change speed, not which
programs you can write.

The interpreter's bits stay the spec. A faster kernel that
approximates a function or reorders float math is a labeled
`Portable` or `Fast` run, never a silent effect of a feature flag.
A plan has no default posture (the fidelity its runs demand of
their kernels): you name one when you lower the entry. Tensor
arithmetic outside a run computes the interpreter's bits unless you
put it in a `Portable` or a `Fast` scope. A plan under either one
can differ from the interpreter wherever a model takes an `exp` or
a `tanh`, and a `Fast` plan also wherever a hardware backend
serves; see [Fast and exact](#fast-and-exact).

The tables are a snapshot from one Apple M1 Pro. They show
order-of-magnitude and which rung wins, not a promise for your
chip. Rerun on yours: `cargo bench`, the `throughput` and
`emit_rust` examples, and the scripts in [`tools/`](../tools/).

## Turn it on

```sh
cargo run --release --example throughput
cargo run --release --features simd --example throughput
cargo run --release --features accelerate --example throughput
cargo run --release --features accelerate,metal --example throughput
```

There is nothing to detect. Optional loud mode, if you would
rather fail than fall back:

```rust
topos::Backend::Metal.status().expect("metal backend unavailable");
```

For `metal`, `status` also warms the kernels so the first large
product does not pay compilation.

## Which feature

| feature | speeds | where |
|---|---|---|
| default | auto-vectorized slices; vector `exp`/`tanh` under `Portable` and `Fast` | everywhere |
| `simd` | dense `f32`/`f64` products | everywhere (the Linux story) |
| `accelerate` | products, maps, batch-norm | macOS; a stub elsewhere |
| `metal` | large `f32` products and maps | macOS; a stub elsewhere |
| `cuda` | large `f32`/`f64` products | Linux; experimental |

**Default.** Pure Rust. Dense products on a slice path shaped for
the auto-vectorizer; bit-identical to the naive loop. Under
`Portable` and `Fast`, `exp` and `tanh` maps (including the `exp`
inside softmax and cross-entropy) run on the crate's own
branch-free kernels (`Backend::Vector`), several times faster than
the scalar `libm` reference and within 2 ulp of it (a ulp, unit in
the last place, is the gap between adjacent floats). Under `Fast`
they close every map chain, so a hardware backend that declines a
map hands it to them; under `Portable` they are the whole chain.

**`simd`.** Portable CPU microkernels (`matrixmultiply`),
single-threaded, AVX-512 / AVX2 / NEON at run time. Transposed
and narrowed views run at full speed; broadcast operands decline.

**`accelerate`.** Apple's AMX/SME via BLAS, plus vForce maps and
vDSP batch-norm. Zero extra crates. On Apple Silicon it is the
usual winner for products.

**`metal`.** The crate's own GPU kernels, `f32` only. Products
often still lose to AMX, so Metal serves what BLAS declines and
leads maps once buffers are large.

**`cuda`.** cuBLAS, libraries loaded at run time so a missing
toolkit does not fail the build. Copy-bound; not yet measured on
NVIDIA hardware.

For a `Fast` plan, enabling a feature is the whole activation.
Selection is per build and per task (size, precision, layout),
never per call site. `f64` never reaches Metal.

## Measured

Matrix products, 512- to 2048-square; maps are `f32 tanh` at
2M–8M elements.

| build | products | maps |
|---|---|---|
| default | 25–33 GFLOP/s `f32`, 13–18 `f64` | 0.78 Gelem/s |
| `simd` | 96 GFLOP/s `f32`, 47 `f64` | 0.78 Gelem/s |
| `accelerate` | 1.6 TFLOP/s `f32`, 550 GFLOP/s `f64` | 1.2 Gelem/s |
| `metal` | 1.4 TFLOP/s `f32` at large sizes; no `f64` | 2.2–2.7 Gelem/s above 128k |

The default build's range is the register-tiled reference
product: 33 GFLOP/s `f32` and 18 `f64` at 512-square, falling to
the previous kernel's 25 and 13 once a right operand's rows are
more than 4 KiB apart (2048-square `f32`, 1024-square `f64`), where
it streams rows as before. `cargo bench --bench gemm -- square`
reproduces it.

The default and `simd` maps are the crate's vector `tanh` under
`Fast` (in these two builds `Portable` runs the same kernel),
measured by `cargo bench --bench elementwise -- tanh` (2M
elements); the scalar `libm` path, which `Exact` runs, measures
0.14 Gelem/s on the same bench, as its `tanh-exact` case. The table
used to quote 0.4 for it, from an 8M-element sweep that is not in
the repository and that this bench does not reproduce.

The `simd` row is NEON on that M1; on x86 it is AVX-512 or AVX2
and should be the same order. The naive strided loop is 0.4
GFLOP/s there: the correctness anchor and the fallback for exotic
layouts.

Whole training steps, same snapshot (batch 64, `f32`):

| build | `mnist` ms/step | `cifar10` ms/step |
|---|---|---|
| default | 81.8 | 355.5 |
| `accelerate` | 68.7 (−16%) | 246.1 (−31%) |
| `metal` | 83.8 (+2%) | 295.4 (−17%) |

One sample per cell, except the default `mnist` cell, which is the
first of two runs (81.8 and 81.6). The wins track how much of the
step is a product, not the ladder ratios: these convolutions are
skinny, and window fills still run the built-in paths. Metal's
MNIST row is the threshold working — every product sits below the
bar, so the run prints the default build's loss and accuracy to
every digit and saves nothing. Its +2% is one sample; repeated
runs of one binary differed by up to 2% here when other work
shared the machine. Accuracies differ across the other `Fast`
builds because each backend sums in its own order; each
trajectory is valid.

Broadcasts are views, not copies: a stride-0 window over the
source. The default build already runs them at slice speed
(bias-add 7.6 Gelem/s against 0.17 for a naive walk). The graph
records broadcasts explicitly; nothing broadcasts by accident.

## Fast and exact

The posture you name decides what a result may depend on, besides
the model and its numbers. There are three, and each one allows
everything the one above it allows:

| posture | the bits depend on | which kernels may serve |
|---|---|---|
| `Numerics::Exact` | the spec and the payloads | the reference paths |
| `Numerics::Portable` | and the crate version | and the crate's own vector `exp` and `tanh` |
| `Numerics::Fast` | and the features and the machine | and the hardware backends |

Two identical runs of one binary never disagree, under any of
them. Across builds and releases:

- `Exact` bits never change, short of a breaking change to the
  spec itself.
- `Portable` bits change only in a release whose changelog names
  the kernel that changed. Every build of one release computes the
  same ones, on every machine.
- `Fast` bits may change with any build.

One exception holds under all three: a not-a-number (the result of
`0.0 / 0.0`, say) stays one everywhere, but its sign and payload
bits are the target's.

`Network::forward` — whole-spec evaluation, the proving road — is
exact by construction: its bits are the same in every build, on
every platform. `BoundEntry::interpret`, the same walk over one
entry's results, is exact too, and takes no posture. A plan has no
default: `lower` takes the posture as its argument. A direct tensor
call outside a run (`a.matmul(&b)`, `x.tanh()`, an optimizer step)
cannot take one, so it computes those same reference bits and
engages no backend, whatever features are on.
`Numerics::Fast.scope(|| ...)` marks an extent where the backends
may serve direct calls, and `Numerics::Portable.scope(|| ...)` one
where only the crate's own vector kernels may.

`Portable` gives up bit-identity with that oracle in one place:
`exp` and `tanh` (so also `softmax`, `log_softmax`, `logsumexp`,
and `cross_entropy`) run on the vector kernels, each result within
2 ulp of `libm`'s. The kernels are plain arithmetic that every
target rounds the same way, with no size threshold and no feature
to switch them, so the answer is the same everywhere. Every other
operation still answers the interpreter's bits.

`Fast` gives up one thing more: it lets the hardware backends
serve, and they reassociate sums. In a build with no backend
feature there is none to serve, so `Fast` and `Portable` agree bit
for bit.

`Exact` restores the interpreter's bits in the same process — a
labeled choice, not a feature flag — and
`Numerics::Exact.scope(|| ...)` does the same for direct calls
inside a wider scope.

Measured on the same M1 Pro, against `libm` (all `f32` inputs
checked exhaustively, `f64` sampled):

| kernel | time per element | speedup | largest error vs `libm` |
|---|---|---|---|
| `exp` `f32` | 0.85 ns | 3.7–5.6x | 1 ulp |
| `tanh` `f32` | 1.3 ns | 6.1–6.7x | 2 ulp (1 from the correctly rounded value) |
| `exp` `f64` | 1.8 ns | 2.9–3.4x | 2 ulp |
| `tanh` `f64` | 2.8 ns | 3.9–4.1x | 2 ulp |

Every result is inside the envelope the crate already allows an
accelerated map (the tolerance such a kernel is tested against):
`4 * EPSILON * (1 + |expected|)`. NaN, infinities, signed zero,
subnormals, and the overflow thresholds answer as `libm` does. One
known flaw: `exp` in `f64` is not monotonic for small arguments;
two adjacent inputs can answer up to 2 ulp out of order. On x86-64
the loops were checked in the assembly, not timed: they vectorize
at baseline SSE2 and at AVX2, except the standalone `f64` `exp`
loop at SSE2.

```rust
let exact = network.entry([loss]).lower(Numerics::Exact);
let portable = network.entry([loss]).lower(Numerics::Portable);
let fast = network.entry([loss]).lower(Numerics::Fast);

// An optimizer step is host-side arithmetic: the reference bits.
let next = optimizer.step(&parameters, &gradients, &rate);
// The same step, written to let the backends serve it.
let next = Numerics::Fast.scope(|| optimizer.step(&parameters, &gradients, &rate));
```

A run installs its own posture and gives the caller's back, so a
scope around a run changes nothing in it. A scope holds for the
current thread only: a thread spawned inside one starts at the
reference, so forgetting a scope costs speed and never the bits.

A dependency that enables `topos/accelerate` enables it for the
whole binary. An `Exact` plan, and a direct call outside a scope,
still compute interpreter bits.
An out-of-tree element type opts into a fast reading of its own
by overriding `Elementary::fast`; the default is exact.

Which backend actually served is run-time data: wrap any region in
`Backend::tallied` and read the per-formula tally — coverage
declares *may*, the tally reports what *did*. The `throughput`
example prints one for a full training step.

## Serving

A compiled plan is already a closed, statically shaped tensor
function. `Plan::emit_stablehlo` writes it as text; an industrial
runtime takes it from there. Nothing XLA-shaped links in-crate.
See [Vision](vision.md). For a small model served inside your own
process, see the next section.

Compile cost amortized, same snapshot:

| per run | topos (`accelerate`) | XLA-CPU | XLA GPU | interpreter |
|---|---|---|---|---|
| batch-8 CNN forward | 2.6 ms | 0.24 ms | 5.4 ms | 3.0 s |
| 256-token attention | 0.46 ms | 0.37 ms | 0.65 ms | 6.3 s |

The CNN is the argument: the same tape, eleven times faster, by
handing the plan to XLA. Attention is already within a quarter of
XLA because both ride BLAS. The interpreter is a spec, not a
runner. Modules are parsed and checked against the plan whenever
a JAX toolchain is present (`TOPOS_STABLEHLO_VALIDATOR`,
`TOPOS_STABLEHLO_EVALUATOR`).

## Serving a small model in-process

For a small dense model under a latency budget, the interpreter is
the wrong machine: each call walks the schedule and allocates a
tensor per value, and for a model this size that overhead is most
of the time. `Plan::emit_rust` writes the plan as one Rust
function over fixed-size arrays, which the compiler already
building your crate compiles with the shapes as constants.

The call names the function and its arguments:

```rust
let text = plan.emit_rust("signal", [(features, "features")])?;
```

Each pair is an input of the plan and the name its argument takes in
the signature, in lower snake case. The arguments come in the order
of the list, after `sources`. An input you do not name is called
`input_N`, after its node number, and follows the named ones in the
plan's order; `[]` names none. Name every input when there are
several: a call is positional, and two arguments of one shape that
trade places still compile. The list changes the signature and adds
one line per name that binds it (`let input_0 = features;`); the rest
of the body is the same text.

There are two roads from there to a served function.

**A checked-in file.** A small generator writes the text to a `.rs`
file you commit, and the serving code `include!`s it. A model change
shows up as a diff that can be reviewed, and regenerating is an
explicit step. [`examples/emit_rust.rs`](../examples/emit_rust.rs)
is the whole loop, and its stdout explains each step.

**A build script.** `build.rs` records the model and writes the
function into `OUT_DIR`, the directory Cargo gives a build script:

```rust
// In `build.rs`:
#[allow(dead_code)]
#[path = "src/model.rs"]
mod model;

fn main() {
    let model = model::record();
    model
        .serving_plan()
        .emit_rust_to_out_dir("score", [(model.features, "features")])
        .expect("the model lowers to Rust");
}
```

```rust
// In `src/main.rs`:
mod emitted {
    topos::include_emitted!("score");
}
```

Cargo runs the script again when a file of the package changes
(unless the script narrows that with `rerun-if-changed`), so the
function is never older than the model. The price is that the
generated code lives under `target/` and not in git, so there is no
diff to review. `src/model.rs` is compiled into both the script and
the program: it can use `std`, `topos`, and crates also listed under
`[build-dependencies]`, and nothing else of the crate. Lower the
plan in that file too, as `serving_plan` does here, so that the
posture is written in one place.

[`examples/scorer/`](../examples/scorer/) is this road end to end
(`cargo run --release -p topos-example-scorer`). It trains a
`[16, 32, 16, 1]` tanh network, serves 1000 requests through the
function under `Portable`, computes them again with `Plan::forward`,
and asserts identical bits. It then asserts that a digest of all the
scores equals a number pinned in its source. CI runs it on x86 Linux
in the default build, and on Apple Silicon with the Apple backends
compiled in, against that one number.

On either road, the serving code packs the weights once with
`plan.sources(&parameters)`, and again only when they change. Each
request is then one call: `signal(&sources, &features)`.

A checked-in file left stale by a change to the model's structure is
caught rather than misread: the function states the plan's
`Fingerprint`, and `Sources::of` panics at the first call if the
block came from a plan of another structure. The fingerprint does
not cover the posture or the names and order of the arguments. A test
that writes the text again and compares covers those too:

```rust
use std::env;
use std::fs;

#[path = "../src/model.rs"]
mod model;

#[test]
fn the_emitted_function_is_current() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/signal.rs");
    let model = model::record();
    let text = model
        .serving_plan()
        .emit_rust("signal", [(model.features, "features")])
        .expect("the model lowers to Rust");
    if env::var_os("REGENERATE").is_some() {
        fs::write(path, &text).expect("the file is writable");
    }
    let checked_in = fs::read_to_string(path).unwrap_or_default();
    assert!(
        checked_in == text,
        "{path} is stale; rewrite it with `REGENERATE=1 cargo test`"
    );
}
```

A change that alters the signature, such as another input width, can
stop the serving code from compiling before a test beside it runs.
Keep the model and this test in a crate that does not include the
generated file, and the test can always rewrite it.

Same snapshot, `f32`, one sample per call, ReLU networks:

| network | `Plan::forward` | emitted function |
|---|---|---|
| `[32, 64, 32, 1]` | 2.3 µs, 32 allocations | 205 ns, 0 allocations |
| `[128, 256, 128, 1]` | 6.4–6.6 µs | 3.9–4.0 µs |

The `Plan::forward` figure includes wrapping the input array in a
tensor. The gap is the interpreter's overhead, so it narrows as the
arithmetic grows.

The function reorders no sum, and it follows the plan's posture.
Emitted from an `Exact` plan, it returns the bits of
`Network::forward`, not an approximation. Emitted from a
`Portable` plan, it writes every `exp` and `tanh` with the vector
kernels, inside its own loops; it then equals that plan's run bit
for bit, in every build, and a model with no `exp` or `tanh` (the
ReLU networks above) still gets the interpreter's bits. There is
no third kind: emitted code never calls a hardware backend, so a
`Fast` plan writes the same function as a `Portable` one.

If a model with `tanh` or `exp` must replay exactly what it
served, lower it under `Portable`. That is the posture that gives
both the fast kernels and the equality: re-running a logged request
through the plan, on another machine or with a backend feature on,
returns the bits the emitted function returned. A `Fast` plan
promises that only where no backend feature is compiled.

The emitted files under [`tests/emitted/`](../tests/emitted/) are
checked in, in both readings, and the test suite compiles them and
compares their results bitwise, in `f32` and `f64`: with the
interpreter for `Exact` plans, and with a run of the same plan for
`Portable` ones.

The same machine, a `[32, 64, 32, 1]` tanh network, `f32`, one
sample per call, in the default build:

| posture | `Plan::forward` | emitted function |
|---|---|---|
| `Exact` | 2.9 µs | 980 ns |
| `Portable`, which `Fast` equals in this build | 2.3 µs | 350 ns |

When some of the features change rarely, the part of the model that
reads only those need not run on every request. `Entry::given` cuts one
recording at an interior value, and each part is emitted as a function
of its own. [`examples/slow-fast/`](../examples/slow-fast/) does this to
a tanh model whose 96 slow features feed a 64-number context: on the
same M1 Pro, `f32`, the function that runs on every event takes about
165 ns, against 1.3 µs for the uncut model, and the two parts together
return the uncut model's bits.

A large model runs too, if it is emitted in pieces: slices of one
recording, each declared with `Entry::given` and cut at the row of
numbers that flows from block to block.
[`examples/gpt2-emitted/`](../examples/gpt2-emitted/) compiles
GPT-2 (124M) into the program: its twelve blocks have one structure,
hence one fingerprint, so one emitted `block` function serves all
twelve, each with its own `Sources`. The crate builds in seconds; the
whole step written as a single function was still compiling after four
minutes. Generating 50 tokens on the same M1 Pro, `f32`, decode step
only:

| engine | tokens/s |
|---|---|
| `Plan::forward`, `Portable` | 26 |
| emitted functions, the same bits | 36 |
| `Plan::forward`, `Fast` with `accelerate` | 59 |

At this size the matrix products decide, so a backend wins. Emitted
code still does not call one. A prototype that did was no faster than
`Plan::forward` with the same backend, and it gave up what an emitted
function is for: bits that do not depend on the build. A model that
wants a backend runs its plan.

Keep large state out of a function's results. A block reads its key
and value caches and returns only the one row it adds to each, which
the caller stores. Returning the updated caches whole costs a copy of
each per call, and made the same model a tenth slower.

Limits today:

- Every operation lowers: dense, convolutional, attention, and
  embedding models, and their recorded gradients. An embedding
  lookup (picking rows of a table by number, such as one row per
  token id) takes its row numbers as an `&[usize; count]` argument,
  checked against the table when the function runs. Two unusual
  plans are refused: a lookup whose row numbers the model computes
  (`EmitError::SelectionSource`), and an input used both as row
  numbers and as an ordinary matrix (`EmitError::SelectionElements`).
- Every value a function stores lives in an array on the stack.
  Values that are never needed at the same time share a *slot*: an
  array declared on the function's first lines that holds one value
  after another. So a call needs room for the values it holds at
  once, not for every value it computes. Results keep arrays of
  their own, and so do values of at most 128 elements, which the
  compiler holds in registers. A 4-layer attention model (128
  tokens, 32 wide, `f32`) runs on a 192 KiB thread stack on the same
  M1 Pro. The function's documentation states how many elements a
  call keeps.
- Large results are the limit that remains, because the caller
  receives them by value and so holds them once more. A training
  step that returns 837 KiB of gradients needs a 2448 KiB stack.
  Bind the returned tuple whole (`let results = step(...)`) and
  borrow its fields: destructuring it into names copies every result
  again. A very large model is better emitted in pieces, as above.
- A matrix product whose right operand has rows wider than 4 KiB
  (more than 1024 `f32` columns) streams through one heap-allocated
  row, so such a call is not allocation-free.

## For a new element

Override `Elementary::gemm` and `Elementary::map` to route a
number type onto kernels, and `Elementary::fast` to give it a
fast per-element reading of a map (a function of its argument
alone, because `Portable` promises that); the defaults compute on
the built-in paths, exactly. The hooks, `Elementary::batch_norm`
among them, are handed the posture as a second argument,
`numerics: Numerics`, and answer only what meets it: a kernel that
reorders float math or approximates answers `None` under
`Numerics::Exact`, and under `Numerics::Portable` too unless its
bits are the same in every build and on every machine. The built-in
path computes instead. The engine
never sees this. See [The element is the
seam](principles/element.md).
