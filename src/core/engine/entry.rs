use crate::graph::{Network, Parameters, Symbol};
use crate::{Element, Numerics, Plan, Run, Tensor};

/// A function exported from a network: the declared reading — roots,
/// observes, givens, memory posture — that every executor takes.
///
/// The entry names its roots (what must be computed — a loss, a
/// logits head, recorded gradient symbols; no root is special), the
/// extra interior values to observe (readable after a run, alongside
/// the roots), the values a run is handed in place of computing them
/// ([`Entry::given()`]), and whether run buffers support the engine
/// reverse scan ([`Entry::backward()`]). Roots and observes say where
/// the function ends; givens say where it starts, and without any it
/// starts at the recorded inputs. One network exports any number of
/// entries sharing its parameters — the twin pattern, said in the
/// type system. An entry never touches the graph: recorded gradients
/// enter as ordinary roots, produced by a visible
/// [`Tape::differentiate`](crate::Tape::differentiate) beforehand, so
/// an entry is cheap and re-runnable.
///
/// The common road binds an entry to its network as it is built:
/// [`Network::entry`](crate::Network::entry) answers a
/// [`BoundEntry`](crate::BoundEntry) whose
/// [`interpret`](crate::BoundEntry::interpret) is the oracle over the
/// declared closure and whose [`lower`](crate::BoundEntry::lower)
/// derives the compiled [`Plan`](crate::Plan). Detached entries are
/// for storage: roots and observes are [`Symbol`]s, valid across
/// reopens, and [`Network::compile`](crate::Network::compile) binds
/// one late.
///
/// An entry says what to read, never how faithfully to run it. The
/// numerics posture is an argument of
/// [`lower`](crate::BoundEntry::lower) and
/// [`Network::compile`](crate::Network::compile), stated where a
/// plan is made, and the interpreter takes none. So one entry lowers
/// under any posture, and a stored entry carries no execution
/// choice.
///
/// The fields are the declaration itself, public to read: a display
/// or an external tool walks them directly. The builder methods are
/// the construction road — [`Entry::roots()`] to open, then chained
/// `observe`, `given`, and `backward` — converting through
/// `Into<Symbol>` as they go.
///
/// # Examples
/// ```
/// # use topos::{Numerics, Tape};
/// # let tape = Tape::new();
/// # let weight = tape.parameter(1.0_f64);
/// # let loss = (weight * weight).sum().symbol();
/// # let network = tape.into_network();
/// // Pure inference: a forward-only plan over one root.
/// let inference = network.entry([loss]).lower(Numerics::Fast);
///
/// // Engine training: run buffers retain what `backward` reads.
/// let training = network.entry([loss]).backward().lower(Numerics::Fast);
/// assert!(!inference.can_backward());
/// assert!(training.can_backward());
/// ```
#[derive(Debug, Clone)]
pub struct Entry {
    /// The closure sources a run must compute; every root is
    /// readable after a run.
    pub roots: Vec<Symbol>,
    /// The interior values the caller also declared readable,
    /// alongside the roots.
    pub observe: Vec<Symbol>,
    /// The values every run is fed in place of computing them: where
    /// the closure stops.
    pub given: Vec<Symbol>,
    /// Whether run buffers retain what the engine reverse scan
    /// reads.
    pub backward: bool,
}

impl Entry {
    /// Declares a reading over `roots`, the closure sources a run must
    /// compute; every root is readable after a run.
    pub fn roots(roots: impl IntoIterator<Item = impl Into<Symbol>>) -> Self {
        Self {
            roots: roots.into_iter().map(Into::into).collect(),
            observe: Vec::new(),
            given: Vec::new(),
            backward: false,
        }
    }

    /// Adds interior values the caller also wants readable after a
    /// run; like roots, they seed the plan's reachability closure.
    /// Repeated calls accumulate.
    pub fn observe(mut self, extra: impl IntoIterator<Item = impl Into<Symbol>>) -> Self {
        self.observe.extend(extra.into_iter().map(Into::into));
        self
    }

    /// Declares values a run is handed in place of computing them:
    /// the closure stops at each one, and every run feeds its payload
    /// through the same `feeds` a recorded input takes. Repeated
    /// calls accumulate, and a value named twice counts once.
    ///
    /// Roots and observes bound a run from above; a given bounds it
    /// from below. So `entry([logits]).given([hidden])` is the
    /// function from `hidden` to `logits`: one recording answers for
    /// its own interior functions, where a second recording over
    /// fresh inputs would otherwise have to name them.
    ///
    /// # The law
    /// Run the entry without its givens, observing them, and feed the
    /// values it answers to the entry with them: the results are the
    /// same bits. That holds under
    /// [`Numerics::Exact`](crate::Numerics::Exact) and
    /// [`Numerics::Portable`](crate::Numerics::Portable), where a
    /// node's bits depend on its operands' values alone; under
    /// [`Numerics::Fast`](crate::Numerics::Fast) it holds within the
    /// envelope, as every claim there does.
    ///
    /// The law speaks of the payloads the graph would have computed.
    /// Feeding any other payload is allowed — a value computed on a
    /// slower clock, an intervention on an activation — and the run
    /// then answers what the rest of the graph computes from it.
    ///
    /// # What a given does not cut
    /// A given replaces one value, not everything behind it. When a
    /// value upstream of a given also reaches a result by another
    /// path, that path is still computed from the recorded inputs.
    /// [`Plan::nodes`](crate::Plan::nodes) lists what a plan
    /// schedules, and a function written by
    /// [`Plan::emit_rust`](crate::Plan::emit_rust) shows every input
    /// it reads in its signature.
    ///
    /// # What may be given
    /// A computed value or a recorded input. A given input changes in
    /// one way: it loses its default, so a run that does not feed it
    /// is refused. A parameter cannot be given, because its payload
    /// already walks in with the caller's
    /// [`Parameters`](crate::Parameters), and a leaf cannot, because
    /// it is a recorded constant. A fed payload is held to the
    /// recorded shape of its node.
    ///
    /// # Gradients
    /// An entry that is given a computed value does not answer the
    /// engine reverse scan: its runs refuse
    /// [`Run::backward`](crate::Run::backward), and it cannot be
    /// combined with [`Entry::backward()`]. That scan would stop at
    /// the given and answer the derivative with the given held fixed,
    /// while a gradient recorded by
    /// [`Tape::differentiate`](crate::Tape::differentiate) carries
    /// the paths through it, and the two are promised to agree bit
    /// for bit.
    ///
    /// Recorded gradients stay ordinary roots. One is the derivative
    /// of the function this entry computes exactly when its `wrt` is
    /// not upstream of a given: the gradient with respect to the
    /// given itself always qualifies. For a `wrt` upstream of a
    /// given, the recorded gradient still includes the paths through
    /// the given, so it is the whole graph's gradient when the given
    /// is fed the payload the graph would have computed, and the
    /// derivative of nothing in particular otherwise.
    ///
    /// # Panics
    /// The declaration itself never panics. Interpreting or lowering
    /// the entry panics if a given does not resolve in the network,
    /// names a parameter or a leaf, or reaches no root and no observe
    /// — a symbol of another expression, or a value another given
    /// hides.
    ///
    /// # Examples
    /// ```
    /// # use topos::{Numerics, Tape};
    /// let tape = Tape::new();
    /// let weight = tape.parameter(2.0_f64);
    /// let input = tape.input(3.0_f64);
    /// let hidden = weight * input;
    /// let output = hidden * hidden;
    /// let (hidden, output) = (hidden.symbol(), output.symbol());
    /// let network = tape.into_network();
    /// let parameters = network.parameters();
    ///
    /// let whole = network
    ///     .entry([output])
    ///     .observe([hidden])
    ///     .lower(Numerics::Exact)
    ///     .forward(&parameters, []);
    /// let tail = network
    ///     .entry([output])
    ///     .given([hidden])
    ///     .lower(Numerics::Exact);
    /// let run = tail.forward(&parameters, [(hidden, whole.of(hidden).clone())]);
    /// assert_eq!(run.of(output).to_vec(), whole.of(output).to_vec());
    /// ```
    pub fn given(mut self, values: impl IntoIterator<Item = impl Into<Symbol>>) -> Self {
        self.given.extend(values.into_iter().map(Into::into));
        self
    }

    /// Declares runs that answer [`Run::backward`](crate::Run::backward):
    /// buffers retain what the engine's reverse scan reads — the
    /// retain-all posture, which the graded consumers preferred on
    /// both axes over freeing or rematerializing mid-run. An entry
    /// that never calls this compiles a forward-only plan, whose runs
    /// refuse `backward`; [`Plan::can_backward`](crate::Plan::can_backward)
    /// answers which kind a plan is.
    ///
    /// This is a memory posture, not a second compiler. For compiled
    /// training, prefer recording the derivative with
    /// [`Tape::differentiate`](crate::Tape::differentiate) and
    /// compiling a forward-only plan over the adjoints' roots: fusion
    /// and liveness then apply to the chain rule itself. `backward`'s
    /// place is the oracle — an engine reverse scan over a plan that
    /// did not record its derivative, for verification and quick
    /// procedural use.
    pub fn backward(mut self) -> Self {
        self.backward = true;
        self
    }
}

/// An [`Entry`] bound to the network that will execute it: the
/// builder the common road goes through, and the type that carries
/// the two executor verbs.
///
/// `interpret` is the oracle over the entry's closure — the
/// interpreter, evaluating exactly the ancestors of the declared
/// results. `lower` derives the compiled [`Plan`]: same closure,
/// plus keep-set, liveness, and pattern election. The bound entry
/// borrows its network, so an entry of a consumed network is
/// unrepresentable; [`into_entry`](BoundEntry::into_entry) detaches
/// the signature for storage across reopens.
#[derive(Debug)]
pub struct BoundEntry<'network, E> {
    network: &'network Network<E>,
    pub(crate) entry: Entry,
}

impl<'network, E: Element> BoundEntry<'network, E> {
    /// Adds interior values the caller also wants readable, exactly
    /// as [`Entry::observe()`].
    pub fn observe(mut self, extra: impl IntoIterator<Item = impl Into<Symbol>>) -> Self {
        self.entry = self.entry.observe(extra);
        self
    }

    /// Declares values a run is handed in place of computing them,
    /// exactly as [`Entry::given()`].
    pub fn given(mut self, values: impl IntoIterator<Item = impl Into<Symbol>>) -> Self {
        self.entry = self.entry.given(values);
        self
    }

    /// Declares runs that answer engine `backward`, exactly as
    /// [`Entry::backward()`].
    pub fn backward(mut self) -> Self {
        self.entry = self.entry.backward();
        self
    }

    /// Interprets the entry: evaluates the declared results' ancestor
    /// closure, down to the givens, with `feeds` bound to declared
    /// inputs and givens for this run only. Values outside the
    /// closure hold placeholders, and reads of them panic —
    /// observability is declared, never inferred.
    ///
    /// This is the oracle over the declared closure, as
    /// [`Network::forward`](crate::Network::forward) is the oracle
    /// over the whole spec. It takes no posture: it computes the
    /// reference bits in every build. Speed is a plan affair:
    /// [`lower`](BoundEntry::lower) the entry.
    ///
    /// # Panics
    /// Panics as [`Network::forward`](crate::Network::forward) panics,
    /// if a declared symbol does not resolve in the network, as
    /// [`Entry::given()`] documents for its givens, or if a given is
    /// not fed.
    pub fn interpret(
        &self,
        parameters: &Parameters<E>,
        feeds: impl IntoIterator<Item = (Symbol, Tensor<E>)>,
    ) -> Run<E> {
        self.network.interpret_entry(&self.entry, parameters, feeds)
    }

    /// Lowers the entry into a compiled [`Plan`]: the same declared
    /// reading, derived into a schedule with keep-set, liveness, and
    /// pattern election, whose runs execute under `numerics`.
    ///
    /// The posture is the claim the plan makes about the
    /// interpreter's bits, so it is stated here, where the plan is
    /// made, and it has no default. [`Numerics::Exact`] holds every
    /// run to the reference bits: the backend chain declines every
    /// task. [`Numerics::Portable`] also lets the crate's own vector
    /// kernels serve `exp` and `tanh` maps: faster, within the
    /// envelope, and the same bits in every build and on every
    /// machine. [`Numerics::Fast`] engages the whole compiled backend
    /// chain, hardware kernels above their cost thresholds included,
    /// so its bits depend on the features and the machine. Departing
    /// from the reference is always this labeled choice, never a
    /// silent effect of a feature flag. One entry lowers every way,
    /// which makes the results comparable in one process.
    ///
    /// # Parameters
    /// - `numerics`: The posture every run of the plan executes
    ///   under.
    ///
    /// # Panics
    /// Panics if a declared symbol does not resolve in the network,
    /// as [`Entry::given()`] documents for its givens, or if the
    /// entry combines a given computed value with
    /// [`backward`](BoundEntry::backward).
    pub fn lower(&self, numerics: Numerics) -> Plan<E> {
        self.network.compile(self.entry.clone(), numerics)
    }

    /// Returns the declared reading this bound entry carries: the
    /// borrowing twin of [`into_entry`](BoundEntry::into_entry).
    pub fn entry(&self) -> &Entry {
        &self.entry
    }

    /// Detaches the entry for storage: symbols stay valid across
    /// reopens, and [`Network::compile`](crate::Network::compile)
    /// binds it again later.
    pub fn into_entry(self) -> Entry {
        self.entry
    }
}

impl<E: Element> Network<E> {
    /// Opens an entry over `roots` bound to this network: the common
    /// road to [`interpret`](BoundEntry::interpret) and
    /// [`lower`](BoundEntry::lower).
    pub fn entry(&self, roots: impl IntoIterator<Item = impl Into<Symbol>>) -> BoundEntry<'_, E> {
        BoundEntry {
            network: self,
            entry: Entry::roots(roots),
        }
    }
}

#[cfg(test)]
#[path = "tests/entry_tests.rs"]
mod tests;
