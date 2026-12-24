use std::fmt;

use static_assertions::assert_impl_all;

use crate::op::Op;
use crate::{Element, Plan};

// Entry-time thread-safety contract; the anchor rationale is documented
// in `network.rs`.
assert_impl_all!(Fingerprint: Send, Sync);

/// The first line of the canonical text. Changing what the text says
/// about a plan is a change of this line, so fingerprints minted
/// before and after can never agree by accident.
const HEADER: &str = "topos plan 1";

/// A structural fingerprint of a [`Plan`]: one number that two plans
/// share exactly when their schedules agree, so that a forward run
/// of each computes the same function of its sources under one
/// numerics posture.
///
/// It is the hash of the plan's *canonical text*: one line per
/// scheduled node, in schedule order, naming the operation with its
/// parameters, its operands, and its shape, then one line naming the
/// declared results in declared order. Three choices make the text
/// structural rather than incidental:
///
/// - Operands are numbered by their rank among the scheduled nodes,
///   not by their tape index, so recording an unrelated expression on
///   the same tape leaves the fingerprint alone.
/// - Nothing identity-based enters: no origin, no symbol, no address.
///   Two tapes recorded by the same builder agree.
/// - No payload enters. A leaf contributes only whether it is stored
///   as a constant or as a buffer, which is the one fact about a
///   payload that changes how code derived from the plan reads it.
/// - The element type does not enter. A spec recorded over `f32` and
///   the same spec recorded over `f64` have one structure.
///
/// The memory posture and the numerics posture are left out on
/// purpose, because neither changes the structure. The memory posture
/// changes what a run retains. The numerics posture changes which
/// kernel may serve a node, and so the bits of an `exp` or a `tanh`,
/// but not what [`Sources`](crate::Sources) or any other reading of
/// the structure depends on. A fingerprint and a posture together
/// say what a function computes, which is why an emitted function
/// states both.
///
/// The text is hashed with 64-bit FNV-1a, written out here so the
/// number depends on nothing but this file: it is the same on every
/// platform and under every compiler. The hash guards against drift
/// between a plan and something derived from it earlier; it is not a
/// defense against a party choosing collisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fingerprint(u64);

impl Fingerprint {
    /// Creates a fingerprint from its bits: the constructor emitted
    /// code states its own fingerprint through.
    pub const fn new(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns the fingerprint's bits.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Returns the fingerprint of `text`: its bytes folded by FNV-1a.
    fn of(text: &str) -> Self {
        const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let bits = text.bytes().fold(OFFSET_BASIS, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(PRIME)
        });
        Self(bits)
    }
}

/// A fingerprint displays as sixteen hexadecimal digits.
impl fmt::Display for Fingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:016x}", self.0)
    }
}

impl<E: Element> Plan<E> {
    /// Returns the plan's structural [`Fingerprint`].
    ///
    /// Plans agree exactly when their schedules do: the same
    /// operations over the same shapes, wired the same way, answering
    /// the same results in the same order. Parameter payloads, leaf
    /// payloads, and whatever else the tape holds outside the
    /// schedule do not enter.
    pub fn fingerprint(&self) -> Fingerprint {
        Fingerprint::of(&self.canonical_text())
    }

    /// Renders the canonical text a fingerprint hashes.
    fn canonical_text(&self) -> String {
        let wanted = self.wanted();
        // The rank of every scheduled node among the scheduled nodes:
        // the only numbering the text speaks.
        let mut ranks = vec![0usize; self.len()];
        let mut scheduled = 0;
        for (index, &wanted_node) in wanted.iter().enumerate() {
            if wanted_node {
                ranks[index] = scheduled;
                scheduled += 1;
            }
        }

        let mut text = String::from(HEADER);
        for (index, &wanted_node) in wanted.iter().enumerate() {
            if !wanted_node {
                continue;
            }
            let op = self.ops().get(index).expect("plan columns are fixed");
            let opcode = op.opcode();
            text.push('\n');
            text.push_str(opcode.name());
            let links = self.operands().get(index).expect("plan columns are fixed");
            for link in links.as_slice() {
                text.push_str(&format!(" {}", ranks[link.index()]));
            }
            let parameters = opcode.parameter_text();
            if !parameters.is_empty() {
                text.push(' ');
                text.push_str(&parameters);
            }
            if let Op::Leaf(leaf) = op {
                let storage = if leaf.0.as_constant().is_some() {
                    "constant"
                } else {
                    "buffer"
                };
                text.push(' ');
                text.push_str(storage);
            }
            text.push_str(&format!(" {}", self.shapes()[index]));
        }
        text.push_str("\nresults");
        for symbol in self.results() {
            text.push_str(&format!(" {}", ranks[symbol.id.index()]));
        }
        text
    }
}

#[cfg(test)]
#[path = "tests/fingerprint_tests.rs"]
mod tests;
