//! The acceleration stack's one relation: an implementer may serve
//! a named formula, at a fidelity, against the oracle.
//!
//! Coverage declares *may* — the [`Backend::coverage`] matrix over
//! [`Formula`] and [`Precision`], with a certified [`Fidelity`] per
//! cell. The offer decides *will* — [`offered`] walks a task's
//! declared chain, admitting each member by fidelity-meets-posture, and
//! every member may still decline (thresholds, stride mappings,
//! device presence). The oracle defines *is* — the reference paths
//! are the substrate every decline falls to, in every build; on a
//! build without backend features the one member is the crate's own
//! vector kernels, which serve `exp` and `tanh` maps, and every
//! other offer answers `None`, the seam's fixed point. Each task type carries its
//! formula and precision through the crate-internal `Task` contract,
//! so a task can only walk its own chain. Everything here exists in
//! every build: interrogating the stack never needs a `cfg`.

// Every backend module is compiled in every build: it holds the
// always-answering manifest, and keeps its kernels (with their
// scoped `unsafe` allow) behind the feature `cfg` internally.
mod accelerate;
#[allow(clippy::module_inception)]
mod backend;
mod coverage;
mod cuda;
mod formula;
mod fused;
mod manifest;
mod metal;
mod numerics;
mod service;
mod task;
// Safe stride classification shared by the BLAS-shaped backends;
// compiled exactly where one of them is.
#[cfg(any(
    all(feature = "accelerate", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
mod operand;
mod simd;
mod stablehlo;
mod vector;

pub use backend::{Backend, BackendUnavailable};
pub use coverage::{Coverage, Dispatch, Fidelity};
pub use formula::{Formula, Precision};
pub use numerics::Numerics;
pub use service::Service;
pub use task::MapTask;

pub(crate) use numerics::NumericsScope;

use task::Task;

/// It offers a task down its formula's chain under `numerics`,
/// answering `None` when every member declines: the chain's one
/// entry point, monomorphized per task type.
///
/// The task says what to compute and the posture says how
/// faithfully, so the answer is a function of the two arguments: no
/// member consults the thread. Admission is the fidelity rule, not a
/// posture special case: a chain member serves only if its declared
/// fidelity meets `numerics`, so `Exact` excludes every envelope
/// kernel and would admit a bit-certified one.
pub(crate) fn offered<T: Task>(task: &T, numerics: Numerics) -> Option<T::Product> {
    for &backend in T::FORMULA.chain(T::PRECISION) {
        if !admitted(backend, T::FORMULA, numerics) {
            continue;
        }
        if let Some(product) = task.offer(backend) {
            service::note(T::FORMULA, T::PRECISION, Some(backend));
            return Some(product);
        }
    }
    service::note(T::FORMULA, T::PRECISION, None);
    None
}

/// Returns whether `numerics` admits `backend` for `formula`: its
/// declared fidelity meets the posture. It is the one admission
/// rule, shared by the chain walk and by the payload paths that have
/// no buffer to offer.
pub(crate) fn admitted(backend: Backend, formula: Formula, numerics: Numerics) -> bool {
    backend.coverage(formula).meets(numerics)
}

#[cfg(test)]
#[path = "tests/chain_tests.rs"]
mod tests;
