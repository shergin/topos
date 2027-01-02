# topos

**An embeddable autodiff compiler for static models in Rust.**

It shows its work. You write a model once, with its shapes fixed.
Topos runs it, differentiates it, and trains it, and prints every
stage on the way. When you are done, it writes the model out as an
ordinary Rust function you can build into your own program.

- **Read it.** The model, its gradient, and the schedule each print as
  a numbered list you can follow line by line.
- **Check it.** A plain, slow interpreter defines the right answer. Ask
  for `Exact` and every faster path must return the same bits.
  `Portable` and `Fast` say how far they may drift.
- **Ship it.** `plan.emit_rust(...)` writes a small model as one
  function over fixed-size arrays: 205 ns a call and no allocations
  for a 32-64-32-1 network on an M1 Pro.

Pure Rust by default, with no `unsafe` of its own. Nothing to install
but the crate.

[Site](https://shergin.github.io/topos/) |
[Playground](https://shergin.github.io/topos/playground/) |
[API docs](https://docs.rs/topos) |
[Walkthrough](examples/walkthrough.rs)

## Read it

Writing a model records it on a *tape*: a list of operations, one line
each, in the order you wrote them.

```rust
use topos::{Tape, Tensor};

let tape: Tape<f32> = Tape::new();
let weights = tape.parameter(Tensor::new([2, 2], [0.5, -0.25, 0.25, 0.4]));
let input = tape.input(Tensor::new([1, 2], [1.0, 2.0]));
let hidden = input.matmul(weights).tanh();
let loss = (hidden * hidden).sum();

print!("{}", tape.describe());
```

```text
   0  Parameter                         [2, 2]
   1  Input                             [1, 2]
   2  MatMul         1, 0               [1, 2]
   3  Tanh           2                  [1, 2]
   4  Mul            3, 3               [1, 2]
   5  Sum            4                  []
tape: 6 nodes, 1 parameter, 1 input
```

Each line is a number, an operation, the lines it reads, and a shape.
Shapes are checked as each line is written, so a mismatch panics at
the expression that caused it.

The *gradient* says how much the loss moves when each weight moves;
training follows it downhill. Here it is not a hidden mechanism.
`tape.differentiate(loss, [weights])` appends 23 more lines to the
same list, and changes none of the first six. A *plan* is the
schedule for running the list: what to compute, what to keep, and
when each value is freed. It prints the same way.

`cargo run --example walkthrough` prints all of it for this graph. The
[playground](https://shergin.github.io/topos/playground/) does the
same in your browser, for a graph you type.

## Check it

The interpreter is the referee. `Network::forward` walks the list one
operation at a time, is always exact, and gives the same bits in every
build. Speed comes from plans, and a plan runs under one of three
rules. There is no default: you name the rule when you make the plan.

- `Exact` gives the interpreter's bits back, in every build.
- `Portable` may differ from the interpreter, but only where a model
  takes an `exp` or a `tanh` (a softmax contains one), by at most
  2 ulp per operation. A ulp is the gap between neighboring floats.
  Its answers are the same in every build and on every machine.
- `Fast` also lets a hardware backend serve, which adds its sums in
  its own order, so the last bits may depend on your build and your
  machine. With no backend turned on, it computes what `Portable`
  computes.

```rust
use topos::{Detach, Numerics, Tape};

let (network, [output]) = Tape::record(|tape| {
    let weight = tape.parameter(0.5_f32);
    let input = tape.input(3.0);
    [(input * weight).tanh()].detach()
});
let parameters = network.parameters();
let plan = network.entry([output]).lower(Numerics::Exact);

let referee = network.forward(&parameters, []);
let run = plan.forward(&parameters, []);
assert_eq!(
    run.of(output).scalar().to_bits(),
    referee.of(output).scalar().to_bits(),
);
```

The test suite, over a thousand tests, makes the same comparison for
plans and for emitted functions.

Checking has already caught something. Apple's experimental
`jax-metal` plugin ran the GPT-2 module topos emits at 26 ms per
token, and generated confident nonsense. That was provable, not a
matter of taste: topos, XLA on the CPU, and the StableHLO reference
interpreter agreed with each other, and the plugin did not. The
[full story](examples/gpt2/README.md#the-metal-cautionary-tale) comes
with the command to rerun it.

## Ship it

A small model does not need a runtime. It can be a function.

There are two ways to get that function into your program.

**Check it in.** Write the text of `plan.emit_rust(...)` to a `.rs`
file, commit it, and `include!` it. A model change then shows up in
`git diff`, where someone can review it. The cost is a step to
remember: when the model changes, you regenerate the file.
[`examples/emit_rust.rs`](examples/emit_rust.rs) works this way.

**Let the build write it.** A build script writes the function again
whenever your package changes, so it is never older than the model.
The cost is that the generated code lives under `target/`, not in git,
and there is no diff to review.
[`examples/scorer/`](examples/scorer/) works this way:

```rust,ignore
// In `build.rs`:
let model = model::record();
model
    .serving_plan()
    .emit_rust_to_out_dir("score", [(model.features, "features")])
    .expect("the model lowers to Rust");

// In `src/main.rs`:
topos::include_emitted!("score");
```

Here `model` is a file of your own, compiled into both the build
script and the program, so the model is defined once.

Either way, pack the weights once with `plan.sources(&parameters)`,
and again when they change. Then make one call per request, with plain
arrays in and out. This is the checked-in signature, from
[`examples/emit_rust/signal.rs`](examples/emit_rust/signal.rs), where
the caller chose the name `features`, and the code that calls it:

```rust,ignore
pub fn signal<E: topos::Element + Copy>(
    sources: &topos::Sources<E>,
    features: &[E; 32],
) -> [E; 1] {
```

```rust,ignore
let sources = plan.sources(&parameters);
let [score] = emitted::signal(&sources, &features);
```

On an Apple M1 Pro, in `f32`, one sample per call:

| 32-64-32-1 ReLU network | time per call | heap allocations |
|---|---|---|
| `Plan::forward` | 2.35 µs | 32 |
| emitted `signal` | 205 ns | 0 |

`cargo run --release --example emit_rust` measures it on yours. The
gap is the cost of walking the plan, not faster arithmetic, so it
narrows as the model grows: a 128-256-128-1 network takes 6.4-6.6 µs
against 3.9-4.0 µs.

If the model's structure changes and the file does not, the first call
panics instead of misreading the weights: the function carries a
fingerprint of the plan it came from. Every operation can be emitted,
including a recorded gradient, so the loss and gradients of a whole
training step can be one function too (two unusual kinds of table
lookup are refused with an error). Only small dense networks have been
timed.

When a model outgrows the process, `plan.emit_stablehlo()` writes the
same plan as StableHLO, the text format that XLA compiles. Sometimes
that is simply the better machine. XLA on the CPU runs a batch-8 CNN
forward in 0.24 ms where topos with `accelerate` takes 2.6 ms, about
eleven times faster. So topos hands the plan over instead of racing.

## Train something

```rust
use topos::{Detach, Tape, Tensor};

let (network, [w, x, y, loss]) = Tape::record(|tape| {
    let w = tape.parameter(0.0_f64);
    let x = tape.input(0.0);
    let y = tape.input(0.0);
    let error = w * x - y;
    [w, x, y, error * error].detach()
});
let mut parameters = network.parameters();

let samples = [(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)];
for step in 0..100 {
    let (sample_x, sample_y) = samples[step % samples.len()];
    let run = network.forward(
        &parameters,
        [(x, sample_x.into()), (y, sample_y.into())],
    );
    let gradients = run.backward(loss).parameters(&parameters);
    parameters = parameters.step(&gradients, |w, g| {
        w.clone() - g.clone() * Tensor::from(0.02)
    });
}

assert!((parameters.of(w).scalar() - 2.0).abs() < 1e-6);
```

The graph is recorded once. Every step feeds a sample and steps
the parameters. Training never touches the network.

## Use cases

**A small model on a tight latency budget.** Some models are tiny and
have to answer right now: a score for every market-data tick, a
decision inside a control loop, a ranking in the hot path of a
request. Offloading to a GPU does not help here. Submitting work to
a GPU and waiting for the answer has a fixed cost, about 100 µs on
the M1 Pro these numbers come from, and the emitted function above
answers some 500 times in that span. Topos's own
[GPU backend](src/derived/backend/metal/kernels/mod.rs) acts on it:
it declines any matrix product below a size threshold, and in the
MNIST example that is every one of them.

What such a task needs is small, optimized CPU code, and that is what
`emit_rust` writes: one function with the shapes as constants and
every value on the stack. Nothing in the call can wait on an
allocator, a driver, or a queue (very wide matrices are the one
exception, [below](#what-it-is-not)).

A replay or a backtest reproduces the live decision exactly. Emitted
from an `Exact` plan, the function returns the interpreter's bits.
Emitted from a `Portable` plan, it runs `exp` and `tanh` on the fast
kernels, and still returns the same bits in every build of one topos
release and on every machine. For a 32-64-32-1 tanh network in `f32`
on the M1 Pro, that is 980 ns a call under `Exact` and 350 ns under
`Portable`. The [scorer example](examples/scorer/) checks this end to
end: it trains a model, serves 1000 requests, replays them through the
plan, and compares the answers with a checksum written in its source.
CI runs it on x86 Linux and on Apple Silicon against that one
checksum.

**Learning how autodiff and an ML compiler work.** Every stage prints,
so you can read what the chain rule did instead of taking it on faith.
[`examples/makemore/`](examples/makemore/) follows Karpathy's course
from a bigram table to a transformer. The playground needs only a
browser tab.

**A model inside a Rust program.** The default build is pure Rust with
a small dependency tree, and it compiles to WebAssembly: the
playground is topos itself. One binary can train a model and serve it,
with no export step and no Python. GPT-2 (124M) generates in-process
at about 18 ms per token on an M1 Pro with the `accelerate` feature.

**Experiments you can reproduce.** Seeded runs replay exactly, so
checking a rerun is comparing a checksum. A new number type
([`dual`](examples/dual.rs), [`element_seam`](examples/element_seam.rs)),
a new way to differentiate ([`forward_mode`](examples/forward_mode.rs)),
or your own optimizer plugs in through the public API and is graded
against the interpreter. Adam and Muon are built in, with no special
standing.

**A front door to a bigger runtime.** Record and debug in Rust, where
you can print everything, then hand the plan to XLA.
[`mlp_emitted`](examples/makemore/mlp_emitted.rs) runs its training
steps that way and grades the losses against topos's own;
[`gpt2`](examples/gpt2/) can generate its text that way.

## Numbers

All of these come from one Apple M1 Pro. They are a snapshot, not a
promise; run them on your machine.

| what | result | reproduce |
|---|---|---|
| emitted 32-64-32-1 network, `f32` | 205 ns per call, 0 allocations | `cargo run --release --example emit_rust` |
| `exp`, `f32`, against `libm` | 0.85 ns per element, 3.7-5.6x faster, within 2 ulp | measured in [Fast and exact](docs/acceleration.md#fast-and-exact) |
| `tanh`, `f32`, against `libm` | 1.3 ns per element, 6.1-6.7x faster, within 2 ulp | the same table; `cargo bench --bench elementwise -- tanh` for the time |
| matrix product, `f32`, default build | 25-33 GFLOP/s | `cargo bench --bench gemm -- square` |
| the same with `accelerate` | 1.6 TFLOP/s | `cargo bench --features accelerate --bench gemm -- square` |
| GPT-2 (124M) with `accelerate` | 18 ms per token | `cargo run --release --features accelerate --example gpt2` (downloads 548 MB once) |

The matrix products are 512- to 2048-square. More tables, including
the ones topos loses, are in
[`docs/acceleration.md`](docs/acceleration.md).

## What it is not

- **Not a PyTorch replacement.** The set of operations is closed.
  There is no plugin system and no race for coverage.
- **Not dynamic.** Shapes are fixed when the graph is recorded. A
  different shape is a different recording.
- **Not a big-model runner.** The [Llama 2 7B example](examples/llama/)
  loads and runs, but every token reads all 13 GB of its weights, and
  nothing quantizes them. It is there to check the graph.
- **Not for emitting large models as Rust.** An emitted function keeps
  every value on the stack. Values that are never needed at the same
  time share space there, but a model with large values or results can
  still overflow it: a training step that returns 837 KiB of gradients
  needs a 2448 KiB stack. A matrix product whose right operand has
  rows wider than 4 KiB (1024 `f32` columns) also allocates one row on
  the heap.
- **Not measured everywhere.** The timings are from one M1 Pro. On x86
  the `exp` and `tanh` loops were read in assembly, not timed. The
  `cuda` backend is experimental and unmeasured on NVIDIA hardware.
- **Not 1.0.** The API still moves.

## Install

```sh
cargo add topos
```

Rust 1.88 or newer. The default build is pure Rust, and the crate
forbids `unsafe` in it. The opt-in features `accelerate`, `simd`,
`metal`, and `cuda` make `Fast` plans faster and never change which
programs you can write; [`docs/acceleration.md`](docs/acceleration.md)
says which one to pick.

## Examples

[`examples/`](examples/) runs from a scalar chain to a transformer:

- [`walkthrough`](examples/walkthrough.rs) — one graph, every stage
- [`emit_rust`](examples/emit_rust.rs) — a network as a Rust function
- [`gpt2-emitted/`](examples/gpt2-emitted/) — GPT-2 compiled into the
  program as plain Rust, timed against the interpreted plan:
  `cargo run --release -p topos-example-gpt2-emitted`
- [`scorer/`](examples/scorer/) — train, serve from a build script, and
  replay: `cargo run --release -p topos-example-scorer`
- [`slow-fast/`](examples/slow-fast/) — one model cut into a part that
  runs rarely and a part that runs on every event, with the bits of the
  whole: `cargo run --release -p topos-example-slow-fast`
- [`gradient_descent`](examples/gradient_descent.rs) — one spec, many states
- [`makemore/`](examples/makemore/) — Karpathy's course, bigram to transformer
- [`mnist/`](examples/mnist/) and [`cifar10/`](examples/cifar10/) — images
- [`gpt2/`](examples/gpt2/) — 124M, resident in the process
- [`llama/`](examples/llama/) — TinyLlama 1.1B and Llama 2 7B

## Design

The tape is written once and never rewritten. Running,
differentiating, scheduling, and emitting are each a named way of
reading the same list. Layers and optimizers are built on the public
API alone, so one you write yourself has the same standing as a
built-in. The core is closed on purpose: that is what keeps it small
enough to read.

The reasoning is in [`docs/vision.md`](docs/vision.md), the
constraints in [`docs/principles/`](docs/principles/), and the
decisions and what they opened in [`docs/openings/`](docs/openings/).
There is also a [vocabulary](docs/terminology.md) and a guide to
[notebooks](docs/notebooks.md).

## The name

A topos is a place — here, one where the whole compiler stack
stays in view.

## License

Licensed under either of [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option.
