use super::formula::Precision;
use super::numerics::Numerics;

/// The certified fidelity a kernel meets against the oracle.
///
/// Every implementer is a shortcut over the reference
/// implementation, and its fidelity states how faithful the shortcut is
/// proven to be — and by what argument. Admission is one comparison —
/// a kernel serves a run when its fidelity [`meets`](Fidelity::meets)
/// the run's [`Numerics`](crate::Numerics) posture — so `Exact`
/// excluding reordering kernels is a consequence, not a special
/// case. The relation has one type on each side: a fidelity is what
/// a kernel is certified at, and a posture is what a run demands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fidelity {
    /// Certified to answer the reference implementation's exact
    /// bits in every build, under every posture, proven by
    /// differential test.
    BitIdentical,
    /// Certified to answer the bits the formula's composed form
    /// answers under the run's posture: every interior shortcut
    /// consults the same chain the composition would, so `Exact` is
    /// honored by composing on the reference paths, and under a
    /// wider posture the implementation is exactly as faithful as the
    /// composition.
    /// The cell inherits the chain's fidelity rather than certifying
    /// an absolute one.
    Composed,
    /// Certified to answer the same bits in every build and on every
    /// machine, within the documented error envelope of the
    /// reference. The kernel is a function of its arguments alone,
    /// built from arithmetic every target rounds the same way: it
    /// may approximate a function, and it may not depend on a
    /// feature, a device, or a size threshold. A not-a-number is
    /// the one exception: it stays one, and its sign and payload are
    /// the target's.
    Portable,
    /// Certified to answer within the documented error envelope;
    /// the kernel may reorder floating-point math, and its bits may
    /// depend on the machine.
    Envelope,
}

impl Fidelity {
    /// Whether a kernel certified at `self` may serve a run under
    /// `numerics`: bit identity and composition serve under every
    /// posture — a composed implementation honors `Exact` because its
    /// interior chain declines along with everything else — a
    /// portable kernel serves under `Portable` and `Fast`, and an
    /// envelope serves only under `Fast`.
    pub fn meets(self, numerics: Numerics) -> bool {
        match (self, numerics) {
            (Fidelity::BitIdentical | Fidelity::Composed, _) => true,
            (Fidelity::Portable, Numerics::Portable | Numerics::Fast) => true,
            (Fidelity::Portable, Numerics::Exact) => false,
            (Fidelity::Envelope, Numerics::Fast) => true,
            (Fidelity::Envelope, Numerics::Exact | Numerics::Portable) => false,
        }
    }
}

/// One backend's coverage of one formula: whether it has a kernel,
/// and under what terms.
///
/// Coverage declares *may*; whether a kernel *will* take a concrete
/// task stays a run-time decline inside the offer (thresholds,
/// stride mappings, device presence). The reference implementation
/// has no coverage — it is the substrate every `Absent` answer
/// falls to. Each backend declares its own coverage in its module
/// through the `Manifest` contract; the whole matrix answers
/// through [`Backend::coverage`](crate::Backend::coverage).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    /// A kernel or translation exists, certified at a fidelity, for the
    /// precisions `precisions` admits.
    Serves {
        /// The certified fidelity the kernel meets.
        fidelity: Fidelity,
        /// The forwarding precisions the kernel accepts. Coverage
        /// speaks only for the forwarding set, so a payload-generic
        /// kernel (the in-crate fused kernels, the translation
        /// library) declares `Precision::ALL` — the matrix's whole
        /// domain; its openness to non-forwarding payloads is a
        /// property of its dispatch, not a coverage claim.
        precisions: &'static [Precision],
    },
    /// No kernel; the formula computes in its composed form.
    Absent,
}

impl Coverage {
    /// Whether a kernel exists at all.
    pub fn serves(self) -> bool {
        matches!(self, Coverage::Serves { .. })
    }

    /// Whether a kernel exists and its fidelity meets the posture.
    pub fn meets(self, numerics: Numerics) -> bool {
        match self {
            Coverage::Serves { fidelity, .. } => fidelity.meets(numerics),
            Coverage::Absent => false,
        }
    }

    /// Whether a kernel exists and accepts tasks at this precision.
    pub fn admits(self, precision: Precision) -> bool {
        match self {
            Coverage::Serves { precisions, .. } => precisions.contains(&precision),
            Coverage::Absent => false,
        }
    }
}

/// How a backend's kernels are reached: the execution-context
/// attribute that replaced the home/abroad dichotomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dispatch {
    /// Offered buffer tasks down a formula's chain at run time.
    Offered,
    /// Elected onto the plan at compile time, executing in-process.
    Elected,
    /// Elected at emission time, translating the group into a
    /// foreign module another runtime executes.
    Translated,
}

#[cfg(test)]
#[path = "tests/coverage_tests.rs"]
mod tests;
