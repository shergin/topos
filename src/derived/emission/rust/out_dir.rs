use std::env;
use std::fs;
use std::io;
use std::path::PathBuf;

use thiserror::Error;

use crate::{Element, EmitError, Plan, Symbol};

/// Why a build script could not write an emitted function into
/// `OUT_DIR`.
#[derive(Debug, Error)]
pub enum OutDirError {
    /// The plan has an operation that does not lower to Rust.
    #[error(transparent)]
    Emit(#[from] EmitError),
    /// `OUT_DIR` is not set. Cargo sets it for build scripts only.
    #[error("`OUT_DIR` is not set; Cargo sets it while it runs a build script")]
    Unset,
    /// The file could not be written.
    #[error("the emitted function could not be written")]
    Write(#[from] io::Error),
}

impl<E: Element> Plan<E> {
    /// Writes [`Plan::emit_rust`]'s text to `<name>.rs` in the
    /// directory Cargo gives a build script, for
    /// [`include_emitted!`](crate::include_emitted) to include.
    ///
    /// It is the build-script road to an emitted function: the model
    /// is recorded and lowered in `build.rs`, the function is written
    /// on every build, and the crate includes it, so the function can
    /// never be older than the model. The other road writes the same
    /// text to a file that is checked in and reviewed.
    ///
    /// The build script and the crate have to record the same model,
    /// and the simplest way is to compile one file into both: the
    /// script declares `#[path = "src/model.rs"] mod model;`, with
    /// `#[allow(dead_code)]` for whatever only the crate reads. That
    /// file can then use `std`, `topos`, and the crates listed under
    /// `[build-dependencies]` too, and nothing else of the crate.
    /// Lower the plan in that file as well, so both sides name one
    /// posture: the fingerprint is structural and does not tell an
    /// `Exact` function from a `Portable` one.
    ///
    /// Cargo runs a build script again when a file of the package
    /// changes, unless the script narrows that with `rerun-if-changed`
    /// lines of its own. This method prints none.
    ///
    /// # Parameters
    /// - `name`: The name of the function, and of its file.
    /// - `arguments`: The function's arguments after `sources`, by
    ///   name and in order, as [`Plan::emit_rust`] takes them.
    ///
    /// # Returns
    /// The path of the file written.
    ///
    /// # Errors
    /// - [`OutDirError::Emit`] when the plan does not lower.
    /// - [`OutDirError::Unset`] when `OUT_DIR` is not set, which
    ///   means the caller is not a build script.
    /// - [`OutDirError::Write`] when the file cannot be written.
    ///
    /// # Panics
    /// Panics as [`Plan::emit_rust`] panics.
    ///
    /// # Examples
    /// ```no_run
    /// // In `build.rs`:
    /// use topos::{Numerics, Tape, Tensor};
    ///
    /// let tape: Tape<f32> = Tape::new();
    /// let features = tape.input(Tensor::new([1, 2], [0.0, 0.0]));
    /// let weights = tape.parameter(Tensor::new([2, 1], [0.5, -0.25]));
    /// let score = features.matmul(weights).tanh().symbol();
    /// let features = features.symbol();
    /// let network = tape.into_network();
    ///
    /// let plan = network.entry([score]).lower(Numerics::Portable);
    /// plan.emit_rust_to_out_dir("score", [(features, "features")])
    ///     .expect("the plan lowers and `OUT_DIR` is writable");
    /// ```
    pub fn emit_rust_to_out_dir<'argument>(
        &self,
        name: &str,
        arguments: impl IntoIterator<Item = (Symbol, &'argument str)>,
    ) -> Result<PathBuf, OutDirError> {
        let text = self.emit_rust(name, arguments)?;
        let directory = env::var_os("OUT_DIR").ok_or(OutDirError::Unset)?;
        let path = PathBuf::from(directory).join(format!("{name}.rs"));
        fs::write(&path, text)?;
        Ok(path)
    }
}

/// Includes the function a build script wrote with
/// [`Plan::emit_rust_to_out_dir`](crate::Plan::emit_rust_to_out_dir).
///
/// It expands to an `include!` of `<name>.rs` in the including
/// crate's `OUT_DIR`, so the function is an item of the module that
/// invokes the macro. Invoke it inside a module of its own where the
/// function's name would meet another item's.
///
/// # Examples
/// ```ignore
/// // The build script wrote a function named `score`.
/// topos::include_emitted!("score");
///
/// let sources = plan.sources(&parameters);
/// let [answer] = score(&sources, &features);
/// ```
#[macro_export]
macro_rules! include_emitted {
    ($name:literal) => {
        include!(concat!(env!("OUT_DIR"), "/", $name, ".rs"));
    };
}
