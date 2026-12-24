//! Emission: writing a compiled plan down as text for another
//! compiler.
//!
//! A [`Plan`](crate::Plan) is already a closed, pure, statically shaped
//! tensor function, so topos does not grow a code generator of its
//! own. It writes the plan in a language something else compiles, and
//! there are two:
//!
//! - [`Plan::emit_stablehlo`](crate::Plan::emit_stablehlo) serializes
//!   the plan into the StableHLO dialect's textual form, for the
//!   industrial compilers of the XLA world. Conformance across that
//!   boundary is an envelope, because the target may reassociate.
//! - [`Plan::emit_rust`](crate::Plan::emit_rust) writes the plan as a
//!   Rust function over the crate's own reference kernels, for the
//!   compiler already building the caller's crate. Conformance there
//!   is bitwise for an `Exact` plan, and within the envelope of the
//!   element's `fast` maps for a `Portable` or a `Fast` one.
//!
//! In both the tape stays the observable spec and the interpreter
//! stays the semantic oracle the emitted text is checked against;
//! emission is a plan consumer, a sibling of `describe`.

mod builder;
mod lower;
mod rust;

pub use builder::Emittable;
pub use lower::EmitError;
pub use rust::{OutDirError, Sources};
