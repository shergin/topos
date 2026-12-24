use std::cell::Cell;

/// The numerics posture of an execution scope: the fidelity
/// it demands of every kernel.
///
/// `Exact` demands the bit-identity fidelity — the reference *bits*, in
/// every build. Today no offer-dispatched kernel meets it, so chain
/// work computes on the built-in reference paths, while the fused
/// cells serve under both postures: the reduce-window walk answers
/// the reference bits outright, and the composed cells honor the
/// demand by composing on the reference paths. `Fast` demands only
/// the envelope fidelity: the chain as compiled, backends engaging
/// above their per-task thresholds, which are cost heuristics inside
/// this posture, never correctness boundaries.
///
/// One chain member is in every build: the crate's own vector
/// kernels serve `exp` and `tanh` maps under `Fast`, several times
/// faster than the scalar reference and within two units in the last
/// place of it. So `Fast` and `Exact` differ in the default build
/// too, wherever a run takes an exponential or a hyperbolic tangent
/// of a buffer — an activation, a softmax, a cross-entropy — and
/// agree bit for bit everywhere else.
///
/// The posture is a value, not a build flag: it is the argument of
/// [`BoundEntry::lower`](crate::BoundEntry::lower) and
/// [`Network::compile`](crate::Network::compile), stored in the plan
/// and installed for each of its runs, so an exact result and a fast
/// result of one entry are comparable in one process. A plan has no
/// default posture: the two would silently answer different numbers,
/// so the caller states which one where the plan is made. A
/// host-side payload call outside any run cannot take an argument;
/// it runs under `Fast` unless [`Numerics::exactly`] scopes it. The
/// interpreter takes no posture at all:
/// [`Network::forward`](crate::Network::forward) and
/// [`BoundEntry::interpret`](crate::BoundEntry::interpret) are the
/// oracle and always run `Exact`, so their bits are the same in
/// every build.
///
/// The type has no `Default` on purpose. A default is acceptable
/// when a wrong guess fails loudly, and a wrong posture does not: it
/// silently answers different numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Numerics {
    /// Only bit-certified kernels serve: the reference bits, the
    /// same in every build.
    Exact,
    /// The compiled backend chain: hardware kernels above their cost
    /// thresholds, and the crate's own vector kernels for `exp` and
    /// `tanh` maps in every build.
    Fast,
}

impl Numerics {
    /// Returns the posture installed for the current thread.
    ///
    /// It is the transport from an executor to the tensor operations
    /// it calls, which are written as operators and cannot take a
    /// parameter. A tensor operation reads it once, where it makes
    /// an offer, and hands it on as an argument; nothing below that
    /// point consults the thread.
    pub(crate) fn current() -> Self {
        CURRENT.with(Cell::get)
    }

    /// Runs `body` with the `Exact` posture installed for the current
    /// thread, restoring the previous posture on return or panic.
    ///
    /// It is the direct-call road to the reference bits: a payload
    /// operation outside any run consults the ambient posture, so
    /// `Numerics::exactly(|| a.matmul(&b))` compares a direct call
    /// against the reference without compiling a plan. Runs keep
    /// their own posture regardless: a plan's numerics, and the
    /// interpreter's `Exact`, override the ambient one for the whole
    /// run.
    pub fn exactly<Output>(body: impl FnOnce() -> Output) -> Output {
        let _scope = NumericsScope::enter(Numerics::Exact);
        body()
    }
}

thread_local! {
    /// The posture a tensor operation reads where it makes an offer;
    /// written only through [`NumericsScope`], so it always restores.
    static CURRENT: Cell<Numerics> = const { Cell::new(Numerics::Fast) };
}

/// Installs a posture for the enclosing scope; dropping restores the
/// previous one, so run-scoped postures nest and never leak.
pub(crate) struct NumericsScope {
    previous: Numerics,
}

impl NumericsScope {
    pub(crate) fn enter(numerics: Numerics) -> Self {
        let previous = CURRENT.with(|cell| cell.replace(numerics));
        Self { previous }
    }
}

impl Drop for NumericsScope {
    fn drop(&mut self) {
        CURRENT.with(|cell| cell.set(self.previous));
    }
}

#[cfg(test)]
#[path = "tests/numerics_tests.rs"]
mod tests;
