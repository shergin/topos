# Observability is a license

What you may read is declared, and so is what you hand in.
Everything derived runs on that declaration, not on the whole
tape.

## Why

A bag of nodes with a late request reconstructs the function
after the fact. The interpreter then evaluates unused twins and
hopes you only look at what you meant. A plan that infers
readability from liveness lets an interior leak because a buffer
happened to survive. A fusion that ignores a declared interior
erases a value the caller named.

Without a declaration, optimization has no license: it cannot
know what must survive, and it cannot know what is fair to drop.

The other end has the same problem. A function that can only start
at the recorded inputs cannot start in the middle of a model. To
run or emit just the last part, you would record that part again
over inputs of its own, and then only a test at run time says the
two recordings agree.

## The idea

A sealed spec is a compilation unit. It may export several
functions that share weights — train and sample, full context and
decode. Each export is a declared reading: the results that must
be computed, the extra interiors the caller will also read, the
values the caller supplies in place of computing them, and the
memory posture its plan runs under.

Say it once. Every executor honors that keep-set. The interpreter
is the oracle over the ancestor closure; a plan is a derived
schedule of the same closure. A read outside the declaration
fails loudly. An interior that liveness happened to retain is
still unreadable — the contract does not depend on the
optimizer's choices.

The observed must survive any derived artifact. The unobserved is
fair game: skip it, free it, fuse it away. A declared interior
inside a would-be fused chain is a barrier. Fusion is an offer
over the unobserved; it is not a rewrite of something the caller
named.

"Say what you want to read" has a dual: say what you are given.
Roots and observes bound a run from above; givens bound it from
below. A given is a value the run is handed instead of computing
it, and the closure stops there. Both ends are declared, never
inferred.

One law ties a slice to the whole. Run the function without its
givens, observing them, and feed those values to the function that
is given them: the results are the same bits wherever a node's
bits depend on its operands' values alone, and within the stated
envelope where faster kernels are allowed to differ. The law
covers the values the graph would have computed. Any other value
may be fed too, and the run answers what the rest of the graph
computes from it.

That is enough for three ordinary jobs:

- A model has a slow part and a fast part. Compute an interior
  value once a second, and run only what follows it on every
  request.
- A function is too large to emit in one piece. Emit it as several,
  each given what the one before it answers.
- You want to know what an interior value does. Replace it and see
  what changes downstream.

Construction declares something too, and it is a different
thing. The names you detach from recording are the ones later
phases can mention. They are not "the only entry." Twins
record together; later declarations pick which export to run.
Rule 2 at record time means "names you will mention later," not
"compute everything you named on every run."

## Consequences

- Observability is never inferred from what a pass still holds.
- Adding a name to the declaration can refuse a fusion; that is
  the license working, not a regression.
- Result order is declared. Emission returns exactly those
  values in exactly that order.
- A given has no default. A run that is not fed one is refused; a
  silent zero would be a wrong answer.
- A given that no declared result depends on is a mistake in the
  declaration, and is refused.
- A given replaces one value, not everything behind it. If
  something upstream also reaches a result by another path, that
  path is still computed from the recorded inputs.
- A function given a computed value does not answer the engine's
  reverse scan. The scan would stop at the given and hold it fixed,
  while a recorded gradient carries the paths through it, and the
  two are promised to agree. Recorded gradients stay ordinary
  roots. One is the slice's own derivative exactly when the value
  it is taken with respect to is not upstream of a given.
- Whole-spec evaluation is a debug path for when you really do
  want every node. It is not the training API.
- The two declarations stay distinct: construction detaches the
  vocabulary of later mentions; an entry names what this run may
  read. Only the second is a keep-set.

## Not this

- Inferring the keep-set from live buffers.
- A fusion that claims a node the caller asked to observe.
- One implied function per spec. Twins are several exports, one
  architecture.
- Making the detached names the execution keep-set. You may
  name a sampling head you do not compute on the training entry.
- Feeding an interior value at run time without declaring it. The
  schedule was derived from the declaration; an undeclared feed is
  refused.
- A function or region recorded on the tape. A slice needs only
  names the tape already has, not a second structure beside the
  nodes.
- An emitter that decides where to split a plan. Where to cut is
  the caller's knowledge; one plan is written as one function.

See [Vision](../vision.md) rule 2, [Names](names.md) for how names
leave construction, and [Spec and state](spec-and-state.md) for
why several entries can share one frozen architecture.

## Spelled today

`Entry` is the declared reading: roots, observes, givens, memory
posture. `network.entry([logits]).given([hidden])` is the function
from `hidden` to `logits`, and `hidden` is fed through the same
`feeds` as an input. A computed value or a recorded input may be
given; a parameter or a leaf may not. The law is bitwise under
`Exact` and `Portable`, and an envelope under `Fast`.
`Plan::results` and `Plan::givens` list the two ends.
`BoundEntry::interpret` and `BoundEntry::lower` are the two
executors; `lower` takes the numerics posture as its argument, and
`interpret` takes none. `Run::of` panics outside the mask.
`Tape::record`'s return is `Detach`. `Network::forward` still
evaluates the whole spec. An unnamed keep-set node inside a
pattern is a fusion barrier; a named result (batch-norm's
statistics) is written back instead. This section may rot; the
rest must not.

See [Several exports, one spec](../openings/several-exports.md)
for the twins and the emission ABI, and [A cut as an
input](../openings/a-cut-as-an-input.md) for what declaring the
givens opened.
