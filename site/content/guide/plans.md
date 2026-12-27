# Entries and plans

## Say what you want to read

A sealed spec is a compilation unit, and it may export several functions that share weights: train and sample, full context and decode. An `Entry` is one such export, declared: the **roots** a run must compute, the extra interior values it will also **observe**, the values it is **given** instead of computing, and the **memory posture**.

```rust
let entry = network.entry([loss]).observe([hidden]);
let run = entry.interpret(&parameters, []);   // the oracle over just those ancestors
let plan = entry.lower(Numerics::Exact);      // the compiled schedule
```

Say it once. Every executor honors that keep-set: the interpreter evaluates exactly the ancestors of the declared results; a plan is a derived schedule of the same closure. A read outside the declaration panics — an interior that liveness happened to retain is still unreadable, because the contract does not depend on the optimizer's choices. `Network::forward`, the whole-spec oracle, is the debug road for when you really do want every node.

## Lowering

`lower` derives a `Plan`: what to run, what to keep, what to free, which patterns to elect. It freezes a prefix of the spec and takes `Parameters` per call, so it holds no state, survives every training step, and outlives a reopen. `describe` prints one line per scheduled node with its liveness, then the summary.

{{figure plan_forward}}

## Observability is a license

The declaration is what every optimization runs on. The observed must survive any derived artifact; the unobserved is fair game to skip, free, or fuse away. Add one name to the declaration and one line changes.

{{figure plan_observe}}

Nodes an entry does not reach are not scheduled at all. When the gradient of the walkthrough is recorded with respect to the weights, the rules also produce the gradient with respect to the input — four nodes nobody declared, so a run never computes them and the emitted text never mentions them.

{{figure walk_skipped nocode}}

## Say what you are given

Roots and observes say where a function ends. A **given** says where it starts: `network.entry([loss]).given([hidden])` is the function from `hidden` to `loss`. Each run is handed `hidden` through the same `feeds` an input takes, and only the nodes between it and the results are scheduled. A given has no default, so a run that does not feed it is refused.

{{figure plan_given}}

Feed the value the whole run computed there, and the results are the same bits under `Exact` and `Portable`, two of the postures described [below](#exact-and-fast). Any other value of the recorded shape is allowed too, and the run answers what the rest of the graph computes from it.

That covers three ordinary jobs:

- A model has a slow part and a fast part. Compute an interior value once a second, and run only what follows it on every request.
- A function is too large to [emit](../emission/) in one piece. Emit it as several, each given what the one before it answers.
- You want to know what an interior value does. Replace it, and see what changes downstream.

Two limits are worth knowing. A given replaces one value, not everything behind it: if the input also reaches the loss by a path around `hidden`, that path is still computed from the input. And an entry given a computed value does not answer `Run::backward`, nor combine with `Entry::backward()` ([below](#the-backward-posture)), because that scan would stop at the given. Gradients recorded with `Tape::differentiate` are still ordinary roots. [Observability is a license](../../principles/observability/) states the rule in full, including which recorded gradients are the slice's own.

## Live volume

Every `freed after N` in a plan is a buffer release, and the summary's peak is the most elements alive at once. `Plan::live_series` is that accounting as a curve. A training plan's curve climbs while the forward values are still needed by the chain rule and falls as the backward half consumes them; an inference plan over the same graph stays flat and low.

{{figure plan_live}}

The numbers are the plan's own accounting in elements — constants and placeholders count as zero — not allocator truth. They are what the analysis licenses, which is exactly the number a design decision needs. The [notebook card](../notebooks/) for a plan draws this curve under the schedule.

## The backward posture

`Entry::backward()` declares runs that answer `Run::backward`: buffers retain what the engine reverse scan reads. It is a memory posture — the retain-all one, which the graded consumers preferred over freeing or rematerializing mid-run — not a second compiler. The column then says what the analysis *could* release, and the summary reports the retain-all total a run actually holds beside the release floor.

{{figure plan_backward}}

For compiled training, prefer recording the derivative and compiling a forward-only plan over `adjoints.roots()`: fusion and liveness then apply to the chain rule itself. `backward`'s place is the oracle, and quick procedural use.

## Patterns are offers

The catalog matches structures over the frozen columns — a windowed product, a window reduction, the two batch-norm formulas — and a plan elects the matches it can use. A match never rewrites the tape: at home it calls a fused kernel, and a region nobody elects just runs the original operations. A value you declared readable inside a match blocks it, unless the match names that value as a result and writes it back — which is how observing batch-norm's statistics survives the fusion.

{{figure plan_patterns}}

`Plan::patterns` is the elections as data. The same match has a second job abroad: when the plan is emitted, it becomes the other compiler's named op. [Fusion raises](../../openings/fusion-raises/) tells that story; [emission](../emission/) shows the text.

## Exact and Fast

The numerics posture you name at `lower` decides what a result may depend on, besides the model and its numbers. Each row allows everything the row above it allows:

| posture | the bits depend on | which kernels may serve |
|---|---|---|
| `Numerics::Exact` | the spec and the payloads | the reference paths |
| `Numerics::Portable` | and the crate version | and the crate's own vector `exp` and `tanh` |
| `Numerics::Fast` | and the features and the machine | and the hardware backends |

`Network::forward` and `interpret` are exact by construction: their bits are the same in every build, on every platform, and neither takes a posture. A plan under `Numerics::Exact` computes those same bits in the same process, whatever backend features are compiled in. Under `Portable`, `exp` and `tanh` run on the crate's own vector kernels, within 2 units in the last place of the reference, and the answer is the same in every build and on every machine. Under `Fast` a hardware backend may also serve, adding large sums in its own order; in a build with no backend feature it computes exactly what `Portable` does. Each is a labeled choice you make at `lower`, which has no default, never a silent effect of a feature flag. Tensor arithmetic outside a run, such as an optimizer step, computes the reference bits too; `Numerics::Fast.scope(|| ...)` lets the faster kernels serve it.

{{figure plan_exact_fast}}

Which backend actually served is run-time data: wrap any region in `Backend::tallied` and read the per-formula tally. [Acceleration](../acceleration/) has the ladder and the numbers.

## Where next

- [Emission](../emission/) — the plan as text.
- [Observability is a license](../../principles/observability/) — the rule, and [several exports, one spec](../../openings/several-exports/), the twins it makes real.
