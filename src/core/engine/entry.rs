use crate::graph::{Network, Parameters, Symbol};
use crate::{Element, Numerics, Plan, Run, Tensor};

/// A function exported from a network: the declared reading — roots,
/// observes, memory posture — that every executor takes.
///
/// The entry names its roots (what must be computed — a loss, a
/// logits head, recorded gradient symbols; no root is special), the
/// extra interior values to observe (readable after a run, alongside
/// the roots), and whether run buffers support the engine reverse
/// scan ([`Entry::backward()`]). One network exports any number of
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
/// The three fields are the declaration itself, public to read: a
/// display or an external tool walks them directly. The builder
/// methods remain the construction road — [`Entry::roots()`] to
/// open, then chained `observe` and `backward` — converting through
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

    /// Declares runs that answer engine `backward`, exactly as
    /// [`Entry::backward()`].
    pub fn backward(mut self) -> Self {
        self.entry = self.entry.backward();
        self
    }

    /// Interprets the entry: evaluates the declared results' ancestor
    /// closure with `feeds` bound to declared inputs for this run
    /// only. Values outside the closure hold placeholders, and reads
    /// of them panic — observability is declared, never inferred.
    ///
    /// This is the oracle over the declared closure, as
    /// [`Network::forward`](crate::Network::forward) is the oracle
    /// over the whole spec. It takes no posture: it computes the
    /// reference bits in every build. Speed is a plan affair:
    /// [`lower`](BoundEntry::lower) the entry.
    ///
    /// # Panics
    /// Panics as [`Network::forward`](crate::Network::forward) panics,
    /// or if a declared symbol does not resolve in the network.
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
    /// Panics if a declared symbol does not resolve in the network.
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
