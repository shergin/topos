//! The vector implementer: the crate's own portable kernels for
//! whole-buffer maps, compiled in every build.

use super::backend::BackendUnavailable;
use super::coverage::{Coverage, Dispatch, Fidelity};
use super::formula::{Formula, Precision};
use super::manifest::Manifest;

mod kernels;

pub(super) use kernels::map;

/// The in-process map rung, with nothing to configure and nothing to
/// lose at run time.
pub(super) struct Vector;

impl Manifest for Vector {
    const DISPATCH: Dispatch = Dispatch::Offered;

    fn coverage(formula: Formula) -> Coverage {
        match formula {
            // Branch-free kernels the compiler vectorizes, generic
            // over the payload through the element's own `fast`
            // reading. They approximate, so they are not the
            // reference bits, and they are plain arithmetic with no
            // threshold and no device, so their bits are the same in
            // every build: the portable fidelity.
            Formula::Map => Coverage::Serves {
                fidelity: Fidelity::Portable,
                precisions: Precision::ALL,
            },
            // The reference product is already the in-process
            // kernel, and the composed formulas have no task face
            // here.
            Formula::Gemm
            | Formula::WindowProduct
            | Formula::ReduceWindow
            | Formula::BatchNormTraining
            | Formula::BatchNormInference => Coverage::Absent,
        }
    }

    fn compiled() -> bool {
        true
    }

    fn status() -> Result<(), BackendUnavailable> {
        // Safe Rust with no feature, no device, and no setup.
        Ok(())
    }
}
