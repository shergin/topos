//! Rust emission: writing a compiled plan down as a Rust function for
//! the compiler that is already building the caller's crate.
//!
//! A [`Plan`](crate::Plan) is a closed, pure, statically shaped
//! function with all of its state outside it, and
//! [`Plan::emit_rust`](crate::Plan::emit_rust) writes exactly that
//! function: the schedule as straight-line code over fixed-size
//! arrays. The run it replaces interprets the same schedule node by
//! node, allocating a tensor per value; the emitted function has no
//! schedule left to interpret and, at the sizes it is meant for,
//! nothing to allocate.
//!
//! Emission adds no kernels of its own. A matrix product is a call of
//! the reference kernel the interpreter runs, elementwise arithmetic
//! goes through the element contract, a reduction folds its terms in
//! the interpreter's order, and the layout operations are carried out
//! while writing, by the interpreter's own layout algebra, so they
//! cost the function nothing. The interpreter stays the semantic
//! oracle. From an `Exact` plan conformance is bitwise. From a
//! `Portable` plan the maps take the element's `fast` reading, as a
//! `Portable` run does, and everything else is still the
//! interpreter's bits. The function offers nothing to the backend
//! chain, so a `Fast` plan writes that same portable function.
//!
//! State crosses into the function as [`Sources`]: the plan's
//! parameters and leaves packed into one block, stamped with the
//! plan's [`Fingerprint`](crate::Fingerprint) so that a function and
//! a block from different plans refuse each other.
//!
//! The text reaches the crate that serves it by one of two roads. It
//! is written to a file that is checked in and included, where a
//! change of the model shows up as a diff. Or a build script writes
//! it on every build with
//! [`Plan::emit_rust_to_out_dir`](crate::Plan::emit_rust_to_out_dir)
//! and the crate includes it with
//! [`include_emitted!`](crate::include_emitted), so the function
//! cannot be older than the model.

mod expression;
mod function;
mod out_dir;
mod readings;
mod slots;
mod sources;
mod view;

pub use out_dir::OutDirError;
pub use sources::Sources;
