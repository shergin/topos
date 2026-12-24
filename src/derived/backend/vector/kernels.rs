//! The vector backend: whole-buffer maps through the element's own
//! `fast` reading.
//!
//! One loop per operation over a plain slice, each calling
//! [`Elementary::fast`] with the operation fixed, so the element's
//! kernel inlines into a loop the compiler vectorizes. There is no
//! threshold: the call costs what the reference path's own loop
//! costs, so serving a buffer of any length is never a loss. The
//! operations the elements have no kernel for decline, and compute
//! exactly.

use crate::{Elementary, MapOperation};

/// Maps `elements` through the element's `fast` reading of
/// `operation`, or declines with `None` for an operation no element
/// kernel accelerates.
pub(crate) fn map<Element: Elementary>(
    operation: MapOperation,
    elements: &[Element],
) -> Option<Vec<Element>> {
    match operation {
        MapOperation::Exp => Some(
            elements
                .iter()
                .map(|element| element.fast(MapOperation::Exp))
                .collect(),
        ),
        MapOperation::Tanh => Some(
            elements
                .iter()
                .map(|element| element.fast(MapOperation::Tanh))
                .collect(),
        ),
        MapOperation::Ln
        | MapOperation::Sqrt
        | MapOperation::Sin
        | MapOperation::Cos
        | MapOperation::Log1p
        | MapOperation::Expm1
        | MapOperation::Erf
        | MapOperation::ErfDerivative => None,
    }
}

#[cfg(test)]
#[path = "tests/vector_tests.rs"]
mod tests;
