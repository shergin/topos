# A cut as an input

A model scores every event as it arrives. Some of the numbers
it reads change with each event. Others change about once a
second. Recomputing the slow part on every event spends most
of the time on an answer that has not changed.

The usual fix is two models, one feeding the other, kept in
step by hand. We wanted one model and a function that starts
in the middle of it. It looked like a new feature. Most of it
was already there.

## The decision

Three decisions, each taken for another reason.

A plan freezes its own copy of the graph's columns, so it
holds no state and survives every training step. That is
[spec and state](../principles/spec-and-state.md). Data that
changes per run walks in through feeds, never through the
graph. And what a run answers is declared, not inferred:
[observability is a license](../principles/observability.md).

## What it opened

A function already said where it ends. Now it can say where it
starts. Name a computed value as given, and each run is handed
that value instead of computing it.

In the plan's own copy, the given value is respelled as an
input with no operands. The tape keeps what was recorded, and
so does every other plan. Nothing that derives the schedule
has to know. The walk back from the results stops there,
because there is nothing behind it. Memory planning sees a
source. A fusion cannot match through it. Printed as code, it
is an argument. The slow, obvious run reads the same cut, so
it checks slices too.

One law ties a slice to the whole. Feed it the value the whole
run computed at the cut, and the results are the same bits,
unless you chose the fast kernels that are allowed to differ.
The two halves are not an approximation of the model. They are
the model, run in two parts.

So the slow part runs when its inputs change, and the fast
part runs on every event. The caller holds the value between
them, the way it holds a cache or a batch, and decides when it
is stale.

The same cut makes a large model printable. A transformer is a
stack of blocks with one structure and different weights. Cut
between the blocks, and the slices are the same function. It
is written once and called once per block, each time with that
block's weights.

A third use has no example yet: replace a value in the middle
and see what changes downstream. The law says nothing about a
value the graph would not have computed. The run answers what
the rest of the graph makes of it.

A cut has limits:

- It replaces one value, not everything behind it. If something
  earlier also reaches the result by another path, that path is
  still computed.
- The engine's reverse scan refuses a function given a computed
  value. Recorded gradients are still ordinary results, but not
  every one is the slice's own derivative. [The
  principle](../principles/observability.md) says which are.
- Nothing ties two printed halves to one set of weights. The
  check between a function and its weights covers structure
  only. When the weights change, repack both halves and compute
  the value between them again.

## Spelled today

`network.entry([score]).given([context])` is the function from
`context` to `score`, plus any input that reaches `score` by
another path. `context` goes through the same `feeds` as an
input, and a run that leaves it out is refused. The law is
bitwise under `Exact` and `Portable`, and an envelope under
`Fast`. `Plan::givens` lists what a run must be handed.

[`examples/slow-fast/`](../../examples/slow-fast/) is the model
with two clocks. On an Apple M1 Pro, `f32`, the function that
runs on every event takes about 165 ns, against about 1.3 µs
for the uncut model. The example checks 1000 events, and every
score matches the uncut model bit for bit.

[`examples/gpt2-emitted/`](../../examples/gpt2-emitted/) records
GPT-2's decode step once and emits it as three functions: the
way in, one block, and the way out. The twelve blocks share
one `Fingerprint`, so one emitted `block` serves them all, each
with its own `Sources`.

This section may rot; the rest must not.

## Not this

- A new opcode for a cut, or a function recorded on the tape.
  The names the tape already has are enough.
- Feeding a value in the middle without declaring it. The
  schedule was derived from the declaration.
- An emitter that decides where to split. Where to cut is the
  caller's knowledge.
- The fast half as a second model, kept in step by hand. One
  recording, two readings.

See [Observability is a license](../principles/observability.md)
for the rule, [Recurrence as feeds](recurrence-as-feeds.md) for
the same handover between two recorded ends, and [Several
exports, one spec](several-exports.md) for the other end of the
declaration.
