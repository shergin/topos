use std::cell::Cell;

/// The numerics posture of an execution scope: the fidelity it
/// demands of every kernel, and so what its results may depend on.
///
/// The three postures form a chain. Each admits every kernel the
/// one before it admits, and lets a result depend on one more
/// thing.
///
/// `Exact` demands the reference *bits*. A result is a function of
/// the spec and the payloads, the same in every build. Today no
/// offer-dispatched kernel meets it, so chain work computes on the
/// built-in reference paths, while the fused cells serve under every
/// posture: the reduce-window walk answers the reference bits
/// outright, and the composed cells honor the demand by composing on
/// the reference paths.
///
/// `Portable` also admits the crate's own vector kernels, which
/// serve `exp` and `tanh` maps several times faster than the scalar
/// reference and within two units in the last place of it. They are
/// plain arithmetic that every target rounds the same way, so a
/// result also depends on the crate version and on nothing else: the
/// same bits in every build and on every machine. It differs from
/// `Exact` wherever a run takes an exponential or a hyperbolic
/// tangent of a buffer (an activation, a softmax, a cross-entropy)
/// and agrees bit for bit everywhere else.
///
/// `Fast` also admits the hardware backends of the build, engaging
/// above their per-task thresholds, which are cost heuristics inside
/// this posture, never correctness boundaries. A result also depends
/// on the compiled features and the machine. In a build with no
/// backend feature `Fast` has nothing more to pick than `Portable`,
/// so the two agree bit for bit there: a cargo feature is the one
/// thing that can make a result depend on the machine, and only for
/// a plan or a scope that said `Fast`.
///
/// One exception holds under every posture. A not-a-number stays a
/// not-a-number, but IEEE 754 leaves its sign and payload to the
/// target, so "the same bits" is a promise about every other value.
///
/// The posture is a value, not a build flag: it is the argument of
/// [`BoundEntry::lower`](crate::BoundEntry::lower) and
/// [`Network::compile`](crate::Network::compile), stored in the plan
/// and installed for each of its runs, so an exact result and a fast
/// result of one entry are comparable in one process. A plan has no
/// default posture: the postures would silently answer different
/// numbers, so the caller states which one where the plan is made. A
/// host-side payload call outside any run cannot take an argument,
/// so it computes the element's own arithmetic, the reference bits,
/// unless a [`scope`](Numerics::scope) licenses the extent. The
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
    /// The crate's own vector kernels also serve, for `exp` and
    /// `tanh` maps: within the envelope of the reference, and the
    /// same bits in every build and on every machine.
    Portable,
    /// The whole compiled backend chain: the vector kernels, and
    /// hardware kernels above their cost thresholds, whose bits
    /// depend on the features and the machine.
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

    /// Runs `body` with this posture installed for the current
    /// thread, restoring the previous posture on return or panic.
    ///
    /// A tensor operation outside any run cannot take a posture, so
    /// it computes the reference bits: that is what the expression
    /// means, not a default. A scope licenses a marked extent to
    /// depart from them. `Numerics::Fast.scope(|| optimizer.step(..))`
    /// lets the backend chain serve the host-side arithmetic of a
    /// training step, and `Numerics::Exact.scope(..)` pins the
    /// reference inside such an extent. Runs keep their own posture
    /// regardless: a plan's numerics, and the interpreter's `Exact`,
    /// hold for the whole run and restore the caller's afterwards.
    ///
    /// The scope holds for the current thread only. A thread spawned
    /// inside it starts at `Exact`, so a scope that fails to reach
    /// some code costs speed and never correctness; a worker that
    /// wants the license enters its own scope.
    ///
    /// # Parameters
    /// - `body`: The extent the posture holds for.
    ///
    /// # Returns
    /// The value `body` returns.
    ///
    /// # Examples
    /// ```
    /// use topos::{Numerics, Tensor};
    ///
    /// let values = Tensor::new([4], [0.0_f32, 0.5, 1.0, 1.5]);
    /// // Outside a scope, a direct call computes the reference bits.
    /// let reference = values.tanh();
    /// // Inside one, the crate's vector kernel may serve the map,
    /// // within two units in the last place of the reference.
    /// let fast = Numerics::Fast.scope(|| values.tanh());
    /// for (exact, served) in reference.iter().zip(fast.iter()) {
    ///     assert!((exact - served).abs() <= 2.0 * f32::EPSILON);
    /// }
    /// ```
    pub fn scope<Output>(self, body: impl FnOnce() -> Output) -> Output {
        let _scope = NumericsScope::enter(self);
        body()
    }
}

thread_local! {
    /// The posture a tensor operation reads where it makes an offer;
    /// written only through [`NumericsScope`], so it always restores.
    /// It starts at `Exact`: unmarked arithmetic is the reference,
    /// and every thread a scope does not reach computes it.
    static CURRENT: Cell<Numerics> = const { Cell::new(Numerics::Exact) };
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
