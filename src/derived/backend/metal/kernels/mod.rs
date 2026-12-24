//! The metal backend: very large dense `f32` GEMM on the GPU.
//!
//! Hand-written simdgroup-matrix kernels (no MPS, no vendor library),
//! compiled from source once at first use and held as pipeline
//! states; shared-mode buffers come from a size-classed pool, and
//! every call is synchronous — encode, commit, wait, read back. The
//! threshold is high on purpose: unified memory makes the copies
//! cheap, but a command buffer costs ~100 us to submit and wait, so
//! the GPU only wins products around 800-square `f32` and above,
//! where Accelerate's curve flattens. Everything smaller declines to
//! the rest of the chain. Metal has no `f64` at all.
//!
//! Any failure degrades to slow, never to wrong: a failed setup or a
//! runtime command-buffer error poisons the module into declining
//! forever, with the reason held for [`status`].

mod context;
mod gemm;
mod map;
mod pool;

use std::sync::OnceLock;

use crate::backend::BackendUnavailable;
use crate::{GemmTask, MapOperation};

use self::context::{Context, SetupError};

/// Below this many floating-point operations (`2 * m * n * k`) the
/// dispatch latency outweighs the GPU's edge over the slice path —
/// the comparison that matters, since Accelerate leads the chain
/// wherever it is compiled in. The crossover sits near 256-square.
const FLOP_THRESHOLD: usize = 1 << 25;

/// Below this many elements the ~100 us dispatch outweighs the GPU's
/// edge over the next map rung, so the gate adapts to which rung
/// stands behind it. Measured on the M1 Pro (tanh): the GPU passes
/// Accelerate's vForce near 512k elements and reaches 2.7 Gelem/s
/// above the gate, where vForce holds 1.2. Without Accelerate the
/// next rung is the crate's vector kernel for `exp` and `tanh`
/// (0.78 Gelem/s) and the scalar `libm` path for every other map
/// (0.14 for tanh). The 128k gate was placed against the scalar
/// path, before the vector kernels existed, and has not been
/// measured against them.
#[cfg(all(feature = "accelerate", target_os = "macos"))]
const MAP_THRESHOLD: usize = 1 << 19;
#[cfg(not(all(feature = "accelerate", target_os = "macos")))]
const MAP_THRESHOLD: usize = 1 << 17;

static CONTEXT: OnceLock<Result<Context, SetupError>> = OnceLock::new();
static POISON: OnceLock<String> = OnceLock::new();

/// Returns the one-time setup outcome, building it on the first call.
///
/// The typed error stays inside the module so the tests can skip on a
/// missing device yet fail hard on every other setup defect.
fn initialized() -> &'static Result<Context, SetupError> {
    CONTEXT.get_or_init(Context::new)
}

/// Returns the lazily built context, or why the backend declines.
fn context() -> Result<&'static Context, BackendUnavailable> {
    if let Some(reason) = POISON.get() {
        return Err(BackendUnavailable::Poisoned(reason.clone()));
    }
    match initialized() {
        Ok(context) => Ok(context),
        Err(error) => Err(BackendUnavailable::Initialization(error.to_string())),
    }
}

/// It reports readiness, forcing the lazy setup: device, kernel
/// compilation, and pipeline states.
pub(super) fn status() -> Result<(), BackendUnavailable> {
    context().map(|_| ())
}

/// It runs an `f32` task on the GPU, or declines with `None`: below
/// the threshold, GEMV-shaped, beyond `u32` extents, or with the
/// module poisoned or unavailable.
pub(crate) fn gemm_f32(task: &GemmTask<'_, f32>) -> Option<Vec<f32>> {
    let flops = 2usize
        .saturating_mul(task.m())
        .saturating_mul(task.n())
        .saturating_mul(task.k());
    if flops < FLOP_THRESHOLD {
        return None;
    }
    // Matrix tiles have nothing to feed on a vector.
    if task.m() == 1 || task.n() == 1 {
        return None;
    }
    if !fits_u32(task) {
        return None;
    }
    let context = context().ok()?;
    match gemm::executed(context, task, gemm::Kernel::Specialized) {
        Ok(product) => Some(product),
        Err(reason) => {
            // A numerics library degrades to slow, never to wrong:
            // one runtime failure disables the backend for good.
            let _ = POISON.set(reason);
            None
        }
    }
}

/// It runs an `f32` elementwise map on the GPU, or declines with
/// `None`: below the threshold, beyond `u32` extents, or with the
/// module poisoned or unavailable.
pub(crate) fn map_f32(operation: MapOperation, elements: &[f32]) -> Option<Vec<f32>> {
    // MSL has no erf built-in; a shader for the pair would have to
    // earn its place with a measurement first.
    if matches!(operation, MapOperation::Erf | MapOperation::ErfDerivative) {
        return None;
    }
    if elements.len() < MAP_THRESHOLD || elements.len() > u32::MAX as usize {
        return None;
    }
    let context = context().ok()?;
    match map::executed(context, operation, elements) {
        Ok(mapped) => Some(mapped),
        Err(reason) => {
            // A numerics library degrades to slow, never to wrong:
            // one runtime failure disables the backend for good.
            let _ = POISON.set(reason);
            None
        }
    }
}

/// Returns whether every extent and stride fits the kernels' `u32`
/// parameters.
fn fits_u32(task: &GemmTask<'_, f32>) -> bool {
    let limit = u32::MAX as usize;
    task.m() <= limit
        && task.n() <= limit
        && task.k() <= limit
        && task.a_strides().iter().all(|&stride| stride <= limit)
        && task.b_strides().iter().all(|&stride| stride <= limit)
}

#[cfg(test)]
#[path = "../tests/metal_tests.rs"]
mod tests;
