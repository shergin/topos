//! The network behind the `Fast` emission tests, shared by the target
//! that pins its text and the one that runs it.

use topos::{Network, Symbol, Tape, Tensor};

/// Returns `len` deterministic values between -1 and 1.
pub fn ramp(len: usize) -> Vec<f32> {
    (0..len)
        .map(|at| (at * 7 % 31) as f32 / 15.0 - 1.0)
        .collect()
}

/// Records a product above every CPU backend's size threshold, with a
/// transposed right operand, and one far below it.
pub fn record() -> (Network<f32>, Symbol, Symbol) {
    let tape = Tape::new();
    let input = tape.input(Tensor::new([4, 64], ramp(256)));
    let wide = tape.parameter(Tensor::new([96, 64], ramp(96 * 64)));
    let narrow = tape.parameter(Tensor::new([96, 1], ramp(96)));
    let scale = tape.leaf(Tensor::filled([], 0.125));
    let hidden = input.matmul(wide.transpose());
    let root = (hidden * scale.broadcast_like(hidden))
        .tanh()
        .matmul(narrow);
    let (input, root) = (input.symbol(), root.symbol());
    (tape.into_network(), input, root)
}
