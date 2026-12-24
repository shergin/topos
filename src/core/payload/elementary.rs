use crate::backend::{MapTask, Numerics, offered};

use super::Differentiable;
use super::fast;
use super::gemm::GemmTask;
use super::normalized::{BatchNormTask, Normalized};

/// One unary elementwise transcendental: the shared vocabulary of the
/// IR's `Map` node and the backend chain's whole-buffer map task,
/// mirroring [`GemmTask`] for the operations whose scalar form is a
/// libm call the compiler cannot vectorize.
///
/// The enum is deliberately exhaustive: adding an operation is a
/// visible, breaking exhaustiveness change at every rule, backend, and
/// emission match — the closed-core tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapOperation {
    /// `e` raised to each element.
    Exp,
    /// The natural logarithm of each element.
    Ln,
    /// The square root of each element.
    Sqrt,
    /// The hyperbolic tangent of each element.
    Tanh,
    /// The sine of each element.
    Sin,
    /// The cosine of each element.
    Cos,
    /// The natural logarithm of one plus each element, accurate near
    /// zero.
    Log1p,
    /// `e` raised to each element, minus one, accurate near zero.
    Expm1,
    /// The error function of each element.
    Erf,
    /// The derivative of the error function of each element: the
    /// scaled Gaussian `(2/sqrt(pi)) * e^(-x^2)`.
    ErfDerivative,
}

/// Elementary numeric functions of an element, plus its backend
/// hooks.
///
/// This trait extends [`Differentiable`] without making transcendental
/// functions or order comparisons part of the base arithmetic
/// contract. `f32` and `f64` compute their transcendentals through
/// the pure-Rust `libm` crate rather than the standard library, so
/// the reference bits are the same on every platform — the system's
/// own math library varies in last bits between targets, which would
/// scope bit-identity to one machine. The exception is `sqrt`, which
/// IEEE 754 requires to be correctly rounded and the hardware already
/// answers identically everywhere. [`Tensor`](super::Tensor) applies
/// an element's maps elementwise through its inherent methods.
pub trait Elementary: Differentiable {
    /// Returns `e` raised to the power of `self`.
    fn exp(&self) -> Self;

    /// Returns the natural logarithm of `self`.
    fn ln(&self) -> Self;

    /// Returns the square root of `self`.
    ///
    /// It is a distinct operation rather than `powf(0.5)` because IEEE 754
    /// requires `sqrt` to be correctly rounded and makes no such promise
    /// for `pow`.
    fn sqrt(&self) -> Self;

    /// Returns the hyperbolic tangent of `self`.
    fn tanh(&self) -> Self;

    /// Returns the sine of `self`.
    ///
    /// It pairs with [`cos`](Elementary::cos): the two are each
    /// other's derivative (up to sign), so the recordable set carries
    /// both or neither.
    fn sin(&self) -> Self;

    /// Returns the cosine of `self`.
    fn cos(&self) -> Self;

    /// Returns the natural logarithm of one plus `self`.
    ///
    /// It is a distinct operation rather than `ln` of an addition
    /// because the composed form rounds `1 + self` first, destroying
    /// every significant digit of a `self` near zero; the fused form
    /// stays accurate there.
    fn log1p(&self) -> Self;

    /// Returns `e` raised to the power of `self`, minus one.
    ///
    /// It is a distinct operation for the same reason as
    /// [`log1p`](Elementary::log1p): the composed subtraction cancels
    /// catastrophically near zero, and the fused form does not.
    fn expm1(&self) -> Self;

    /// Returns the error function of `self`.
    ///
    /// The computation delegates to `libm` like the rest of the
    /// transcendentals (the standard library has no `erf`, and the C
    /// library would need `unsafe` and vary by platform). It pairs
    /// with
    /// [`erf_derivative`](Elementary::erf_derivative), which its
    /// derivative rule speaks — the closure that keeps the
    /// transcendental constant `2/sqrt(pi)` out of the generic rules
    /// and inside these per-element kernels.
    fn erf(&self) -> Self;

    /// Returns the derivative of the error function of `self`: the
    /// scaled Gaussian `(2/sqrt(pi)) * e^(-x^2)`, whose own
    /// derivative is `-2x` times itself — the pair is closed under
    /// differentiation.
    fn erf_derivative(&self) -> Self;

    /// Returns `self` raised to the power of `exponent`.
    fn powf(&self, exponent: Self) -> Self;

    /// Returns the elementwise maximum of `self` and `other`.
    ///
    /// It is the payload-returning form of comparison: a `bool` answer
    /// could not express an elementwise result, so order enters the
    /// contract as an operation rather than as `PartialOrd`.
    fn maximum(&self, other: &Self) -> Self;

    /// Returns the elementwise 0/1 indicator of `self >= threshold`: the
    /// Heaviside step, one where `self` reaches the threshold and zero
    /// elsewhere.
    ///
    /// It carries the derivative of the `maximum` family, marking the
    /// positions where the left side won; ties answer one.
    fn step(&self, threshold: &Self) -> Self;

    /// Returns `operation` applied to `self` as the `Portable`
    /// posture reads it: within the documented envelope of the exact
    /// method, by a kernel shaped to vectorize where the element has
    /// one.
    ///
    /// It is the per-element twin of [`map`](Elementary::map). `map`
    /// offers a whole buffer to the backend chain; this is what the
    /// chain's in-process member computes for each element, and what
    /// a function written by
    /// [`Plan::emit_rust`](crate::Plan::emit_rust) from a `Portable`
    /// plan calls inside its loops, where no buffer exists to offer.
    ///
    /// The reading must be a function of its argument alone: the
    /// same bits in every build and on every machine. That is the
    /// whole promise of the `Portable` posture, so an override may
    /// approximate, and it may not consult a feature, a device, or a
    /// size.
    ///
    /// The default answers the exact method for every operation,
    /// which is inside any envelope, so an element opts in by
    /// overriding. `f32` and `f64` answer `Exp` and `Tanh` with
    /// branch-free kernels several times faster than the reference
    /// and within two units in the last place of it; every other
    /// operation stays exact.
    #[inline]
    fn fast(&self, operation: MapOperation) -> Self {
        exact(self, operation)
    }

    /// Offers a matrix-multiplication task to the compiled backend
    /// chain under `numerics`: the acceleration seam.
    ///
    /// It answers `None` — compute on the built-in paths — unless the
    /// element type has a backend entry point; `f32` and `f64`
    /// forward to the chain in `backend`. Leave the default unless
    /// you are routing to a kernel; answering `Some` asserts the
    /// row-major product of exactly the described task, at a fidelity
    /// that meets `numerics`.
    ///
    /// The task says what to compute and the posture says how
    /// faithfully. Under [`Numerics::Exact`] only the bits of
    /// [`reference::multiply`](crate::reference::multiply) may be
    /// answered, so a kernel that reorders float math answers `None`
    /// there. Under [`Numerics::Portable`] a kernel may answer only
    /// if its bits are the same in every build and on every machine,
    /// which a hardware kernel cannot promise. Only
    /// [`Numerics::Fast`] admits those.
    fn gemm(task: &GemmTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>>
    where
        Self: Sized,
    {
        let _ = (task, numerics);
        None
    }

    /// Offers a whole-buffer elementwise transcendental to the
    /// compiled backend chain under `numerics`: the seam's
    /// elementwise sibling.
    ///
    /// It answers `None` — compute element by element — unless the
    /// element type has a backend entry point; `f32` and `f64`
    /// forward to the chain in `backend`. Answering `Some` asserts
    /// the task's operation applied to every element in order, at a
    /// fidelity that meets `numerics`: under [`Numerics::Exact`]
    /// only the bits of the element's exact method, and under
    /// [`Numerics::Portable`] only the bits of its
    /// [`fast`](Elementary::fast) reading, the same in every build
    /// and on every machine.
    fn map(task: &MapTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>>
    where
        Self: Sized,
    {
        let _ = (task, numerics);
        None
    }

    /// Offers a whole training-mode batch normalization to the
    /// compiled backend chain under `numerics`: the seam's first
    /// composed-formula hook.
    ///
    /// It answers `None` — compute the recorded formula — unless the
    /// element type has a backend entry point; `f32` and `f64`
    /// forward to the chain in `backend`. Answering `Some` asserts
    /// the task's whole [`Normalized`] product at a fidelity that
    /// meets `numerics`: within the envelope under
    /// [`Numerics::Fast`], and under [`Numerics::Exact`] only the
    /// bits of the recorded formula. Under [`Numerics::Portable`] a
    /// kernel may answer only if its bits are the same in every
    /// build and on every machine.
    fn batch_norm(task: &BatchNormTask<'_, Self>, numerics: Numerics) -> Option<Normalized<Self>>
    where
        Self: Sized,
    {
        let _ = (task, numerics);
        None
    }
}

/// Applies `operation` to `element` by its exact method: the
/// reference reading of the map vocabulary, one element at a time.
fn exact<E: Elementary>(element: &E, operation: MapOperation) -> E {
    match operation {
        MapOperation::Exp => element.exp(),
        MapOperation::Ln => element.ln(),
        MapOperation::Sqrt => element.sqrt(),
        MapOperation::Tanh => element.tanh(),
        MapOperation::Sin => element.sin(),
        MapOperation::Cos => element.cos(),
        MapOperation::Log1p => element.log1p(),
        MapOperation::Expm1 => element.expm1(),
        MapOperation::Erf => element.erf(),
        MapOperation::ErfDerivative => element.erf_derivative(),
    }
}

impl Elementary for f32 {
    fn exp(&self) -> Self {
        libm::expf(*self)
    }

    fn ln(&self) -> Self {
        libm::logf(*self)
    }

    /// The one transcendental left on the standard library: IEEE 754
    /// requires `sqrt` to be correctly rounded, and the hardware
    /// instruction behind `f32::sqrt` already answers the same bits
    /// on every platform.
    fn sqrt(&self) -> Self {
        f32::sqrt(*self)
    }

    fn tanh(&self) -> Self {
        libm::tanhf(*self)
    }

    fn sin(&self) -> Self {
        libm::sinf(*self)
    }

    fn cos(&self) -> Self {
        libm::cosf(*self)
    }

    fn log1p(&self) -> Self {
        libm::log1pf(*self)
    }

    fn expm1(&self) -> Self {
        libm::expm1f(*self)
    }

    /// Routed through the `f64` core and rounded once at the end,
    /// like `Bf16` routes through `f32`.
    fn erf(&self) -> Self {
        super::erf::erf(f64::from(*self)) as f32
    }

    fn erf_derivative(&self) -> Self {
        super::erf::erf_derivative(f64::from(*self)) as f32
    }

    fn powf(&self, exponent: Self) -> Self {
        libm::powf(*self, exponent)
    }

    fn maximum(&self, other: &Self) -> Self {
        f32::max(*self, *other)
    }

    fn step(&self, threshold: &Self) -> Self {
        if *self >= *threshold { 1.0 } else { 0.0 }
    }

    #[inline]
    fn fast(&self, operation: MapOperation) -> Self {
        match operation {
            MapOperation::Exp => fast::exp_f32(*self),
            MapOperation::Tanh => fast::tanh_f32(*self),
            MapOperation::Ln
            | MapOperation::Sqrt
            | MapOperation::Sin
            | MapOperation::Cos
            | MapOperation::Log1p
            | MapOperation::Expm1
            | MapOperation::Erf
            | MapOperation::ErfDerivative => exact(self, operation),
        }
    }

    fn gemm(task: &GemmTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>> {
        offered(task, numerics)
    }

    fn map(task: &MapTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>> {
        offered(task, numerics)
    }

    fn batch_norm(task: &BatchNormTask<'_, Self>, numerics: Numerics) -> Option<Normalized<Self>> {
        offered(task, numerics)
    }
}

impl Elementary for f64 {
    fn exp(&self) -> Self {
        libm::exp(*self)
    }

    fn ln(&self) -> Self {
        libm::log(*self)
    }

    /// See the `f32` note: the hardware square root is correctly
    /// rounded everywhere already.
    fn sqrt(&self) -> Self {
        f64::sqrt(*self)
    }

    fn tanh(&self) -> Self {
        libm::tanh(*self)
    }

    fn sin(&self) -> Self {
        libm::sin(*self)
    }

    fn cos(&self) -> Self {
        libm::cos(*self)
    }

    fn log1p(&self) -> Self {
        libm::log1p(*self)
    }

    fn expm1(&self) -> Self {
        libm::expm1(*self)
    }

    fn erf(&self) -> Self {
        super::erf::erf(*self)
    }

    fn erf_derivative(&self) -> Self {
        super::erf::erf_derivative(*self)
    }

    fn powf(&self, exponent: Self) -> Self {
        libm::pow(*self, exponent)
    }

    fn maximum(&self, other: &Self) -> Self {
        f64::max(*self, *other)
    }

    fn step(&self, threshold: &Self) -> Self {
        if *self >= *threshold { 1.0 } else { 0.0 }
    }

    #[inline]
    fn fast(&self, operation: MapOperation) -> Self {
        match operation {
            MapOperation::Exp => fast::exp_f64(*self),
            MapOperation::Tanh => fast::tanh_f64(*self),
            MapOperation::Ln
            | MapOperation::Sqrt
            | MapOperation::Sin
            | MapOperation::Cos
            | MapOperation::Log1p
            | MapOperation::Expm1
            | MapOperation::Erf
            | MapOperation::ErfDerivative => exact(self, operation),
        }
    }

    fn gemm(task: &GemmTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>> {
        offered(task, numerics)
    }

    fn map(task: &MapTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>> {
        offered(task, numerics)
    }

    fn batch_norm(task: &BatchNormTask<'_, Self>, numerics: Numerics) -> Option<Normalized<Self>> {
        offered(task, numerics)
    }
}

#[cfg(test)]
#[path = "tests/elementary_tests.rs"]
mod tests;
