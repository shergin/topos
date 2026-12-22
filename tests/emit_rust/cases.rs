//! The networks the Rust emission suite proves, shared by the text
//! target and the run target so both lower identical plans.
//!
//! Every builder records a fresh tape and returns the sealed network
//! with the symbols a run needs: the inputs in recording order (the
//! order the emitted function takes them), then the roots and the
//! observes of the entry (the order it returns them). Builders are
//! generic over the element and build every literal from `f32` values
//! that are exact in both `f32` and `f64`, so one emitted text serves
//! both element types.

use topos::{
    Activation, Element, Mlp, Module, Network, Numerics, Plan, Shape, Symbol, Tape, Tensor, conv2d,
    max_pool, scaled_dot_product,
};

/// One recorded network and the symbols that frame its entry.
pub struct Case<E> {
    pub network: Network<E>,
    /// The inputs, in recording order.
    pub inputs: Vec<Symbol>,
    /// The entry's roots.
    pub roots: Vec<Symbol>,
    /// The entry's observes, returned after the roots.
    pub observes: Vec<Symbol>,
    /// The scalar loss whose gradients the case records, if any.
    pub loss: Option<Symbol>,
    /// Each differentiated parameter with its recorded gradient, in
    /// `Adjoints::pairs` order; the gradients are among the results.
    pub gradients: Vec<(Symbol, Symbol)>,
}

impl<E: Element> Case<E> {
    /// Lowers the case's entry: its roots, then its observes.
    pub fn plan(&self) -> Plan<E> {
        self.network
            .entry(self.roots.iter().copied())
            .observe(self.observes.iter().copied())
            .lower()
    }

    /// Lowers the case's entry under `Numerics::Exact`, where the
    /// plan's fused kernels compute the reference bits.
    pub fn exact_plan(&self) -> Plan<E> {
        self.network
            .entry(self.roots.iter().copied())
            .observe(self.observes.iter().copied())
            .numerics(Numerics::Exact)
            .lower()
    }

    /// Returns the declared results in the order the emitted function
    /// returns them.
    pub fn results(&self) -> Vec<Symbol> {
        self.roots.iter().chain(&self.observes).copied().collect()
    }
}

/// An element the cases can be built over: every literal enters as
/// an `f32`.
pub trait Literal: Element + From<f32> {}

impl<E: Element + From<f32>> Literal for E {}

/// Returns a deterministic, sign-varied, non-symmetric tensor of
/// `shape`.
///
/// The residues of `37 * index` modulo 29 walk every class in an order
/// that no transposition or shift reproduces, and dividing by a power
/// of two keeps every value exact in `f32`.
pub fn ramp<E: Literal>(shape: &[usize], seed: usize, denominator: f32) -> Tensor<E> {
    let volume: usize = shape.iter().product();
    let elements: Vec<E> = (0..volume)
        .map(|index| {
            let residue = (index * 37 + seed * 101) % 29;
            E::from((residue as f32 - 14.0) / denominator)
        })
        .collect();
    Tensor::new(shape.to_vec(), elements)
}

/// The headline case: a `[1, 32]` input through a `32 -> 64 -> 32 -> 1`
/// ReLU perceptron with nonzero biases.
pub fn mlp_relu<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[1, 32], 1, 8.0));
    let mut seed = 10;
    let perceptron = Mlp::new(
        &tape,
        &[32, 64, 32, 1],
        Activation::Relu,
        |shape: &Shape| {
            seed += 1;
            ramp(shape.axes(), seed, 64.0)
        },
    );
    let output = perceptron.express(input);
    let (input, output) = (input.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// A batch of four rows through a hand-written `8 -> 16 -> 3` tanh
/// perceptron, with the hidden activation observed.
pub fn mlp_tanh_batch<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[4, 8], 1, 8.0));
    let hidden_weights = tape.parameter(ramp::<E>(&[8, 16], 2, 16.0));
    let hidden_bias = tape.parameter(ramp::<E>(&[16], 3, 16.0));
    let output_weights = tape.parameter(ramp::<E>(&[16, 3], 4, 16.0));
    let output_bias = tape.parameter(ramp::<E>(&[3], 5, 16.0));
    let hidden = input.matmul(hidden_weights);
    let hidden = (hidden + hidden_bias.broadcast_along_like(0, hidden)).tanh();
    let output = hidden.matmul(output_weights);
    let output = output + output_bias.broadcast_along_like(0, output);
    let (input, output, hidden) = (input.symbol(), output.symbol(), hidden.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        roots: vec![output],
        observes: vec![hidden],
        loss: None,
        gradients: Vec::new(),
    }
}

/// Every elementwise operation and every map at least once.
///
/// Squares keep `ln`, `sqrt`, and `powf` mostly in their domains, so
/// most results stay finite and every bit of them is compared; the
/// zeros of the inputs, and the special values the run target feeds,
/// still drive them, and the quotient, into infinities and NaNs.
pub fn elementwise<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let left = tape.input(ramp::<E>(&[3, 4], 1, 4.0));
    let right = tape.input(ramp::<E>(&[3, 4], 2, 4.0));
    let scale = tape.parameter(ramp::<E>(&[], 3, 8.0));
    let dense = tape.leaf(ramp::<E>(&[3, 4], 4, 8.0));
    let half = tape.leaf(Tensor::filled([3, 4], E::from(0.5)));

    // `shifted` and `square` have two readers each, so they are
    // materialized; the chains over them are read once and fuse into
    // their consumers.
    let shifted = left * scale.broadcast_like(left) - dense;
    let ratio = shifted.exp() / (shifted.tanh() + half);
    let square = left * left;
    let logarithmic = ((right * right).ln() + square.sqrt()).sin();
    let periodic = (-(right * half)).log1p().cos() * right.expm1();
    let error = left.erf().maximum(right.erf_derivative());
    let power = square.powf(right);
    let quotient = left / right;
    let combined = (ratio + logarithmic) * (periodic - error) + power.step(dense) + right.relu();
    let inputs = vec![left.symbol(), right.symbol()];
    let roots = vec![combined.symbol()];
    let observes = vec![logarithmic.symbol(), power.symbol(), quotient.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// The layout operations feeding kernels and elementwise code, and
/// views, inputs, and parameters returned as results.
pub fn views<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[3, 4], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[4, 5], 2, 8.0));
    let gate = tape.parameter(ramp::<E>(&[2, 6], 3, 8.0));
    let values = tape.parameter(ramp::<E>(&[3, 6], 4, 8.0));

    let product = input.matmul(weights);
    // A permuted product as the strided left operand.
    let transposed = product.permute([1, 0]);
    let mixed = transposed.matmul(input);
    // A permuted parameter as the strided right operand.
    let gated = gate.matmul(values.permute([1, 0]));
    // Windows with a nonzero start along each axis.
    let rows = mixed.narrow(0, 1, 3);
    let blended = rows * input - rows;
    let columns = mixed.narrow(1, 1, 2);
    let sliced = columns.matmul(weights.narrow(0, 1, 2));
    // A reshape of a contiguous value, and of a strided window.
    let flat = mixed.reshape([2, 10]);
    let flat_squared = flat * flat;
    let folded = columns.reshape([2, 5]);
    let folded_squared = folded * folded;
    let prefix = product.narrow(0, 0, 2);

    let roots = vec![
        folded_squared.symbol(),
        blended.symbol(),
        sliced.symbol(),
        flat_squared.symbol(),
        gated.symbol(),
    ];
    let observes = vec![
        transposed.symbol(),
        prefix.symbol(),
        input.symbol(),
        weights.symbol(),
    ];
    let inputs = vec![input.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// Two inputs and nothing else: the function takes sources and reads
/// none.
pub fn inputs_only<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let left = tape.input(ramp::<E>(&[2, 3], 1, 4.0));
    let right = tape.input(ramp::<E>(&[3, 2], 2, 4.0));
    let product = left.matmul(right);
    let difference = left - left.exp();
    let inputs = vec![left.symbol(), right.symbol()];
    let roots = vec![product.symbol(), difference.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Rank-0 values throughout: every statement has volume one.
pub fn scalars<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let weight = tape.parameter(ramp::<E>(&[], 1, 4.0));
    let input = tape.input(ramp::<E>(&[], 2, 4.0));
    let target = tape.input(ramp::<E>(&[], 3, 4.0));
    let divisor = tape.leaf(ramp::<E>(&[], 4, 4.0));
    let residual = weight * input - target;
    let squashed = (residual / divisor).tanh();
    let inputs = vec![input.symbol(), target.symbol()];
    let roots = vec![squashed.symbol()];
    let observes = vec![residual.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// A product wide enough for three 32-column tiles, the last one
/// ragged, over three output rows, then a bias and tanh.
pub fn wide<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[3, 20], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[20, 70], 2, 32.0));
    let bias = tape.parameter(ramp::<E>(&[70], 3, 16.0));
    let product = input.matmul(weights);
    let output = (product + bias.broadcast_along_like(0, product)).tanh();
    let inputs = vec![input.symbol()];
    let roots = vec![output.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// One training step's arithmetic: a two-layer ReLU network, its
/// squared error against a fed target, and the recorded gradient of
/// that loss for every parameter.
pub fn training<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[4, 8], 1, 8.0));
    let target = tape.input(ramp::<E>(&[4, 3], 6, 8.0));
    let hidden_weights = tape.parameter(ramp::<E>(&[8, 16], 2, 16.0));
    let hidden_bias = tape.parameter(ramp::<E>(&[16], 3, 16.0));
    let output_weights = tape.parameter(ramp::<E>(&[16, 3], 4, 16.0));
    let output_bias = tape.parameter(ramp::<E>(&[3], 5, 16.0));
    let hidden = input.matmul(hidden_weights);
    let hidden = (hidden + hidden_bias.broadcast_along_like(0, hidden)).relu();
    let output = hidden.matmul(output_weights);
    let output = output + output_bias.broadcast_along_like(0, output);
    let error = output - target;
    let loss = (error * error).sum();
    let adjoints = tape.differentiate(
        loss,
        [hidden_weights, hidden_bias, output_weights, output_bias],
    );
    let gradients = adjoints.pairs().to_vec();
    let mut roots = vec![loss.symbol()];
    roots.extend(gradients.iter().map(|&(_, gradient)| gradient));
    let inputs = vec![input.symbol(), target.symbol()];
    let loss = loss.symbol();
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes: Vec::new(),
        loss: Some(loss),
        gradients,
    }
}

/// Sums and means over every axis of a rank-3 value, over deferred
/// expressions, plain inputs, strided views, and narrowed windows.
pub fn reductions<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[2, 3, 4], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[2, 3, 4], 2, 8.0));

    let first = (input * weights - input).sum_along(0);
    let middle = (input + weights).tanh().sum_along(1);
    let last = input.sum_along(2);
    let flat = weights.sum();
    let deferred = (last * last).sum();
    // The permuted view is reduced, returned, and read again.
    let permuted = input.permute([2, 0, 1]);
    let strided = permuted.sum();
    let reread = (permuted * permuted).sum_along(0);
    let window = input.narrow(1, 1, 2).sum_along(1);
    let mean = (input * input).mean_along(2);
    let unit = input.narrow(0, 1, 1).sum_along(0);
    let single = input.narrow(0, 1, 1).narrow(1, 2, 1).narrow(2, 3, 1).sum();

    let inputs = vec![input.symbol()];
    let roots = [
        first, middle, last, flat, deferred, strided, reread, window, mean, unit, single,
    ]
    .map(|value| value.symbol())
    .to_vec();
    let observes = vec![permuted.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// A padded convolution, ReLU, and a two-by-two max pool over a batch
/// of two three-channel images.
pub fn convolution<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let image = tape.input(ramp::<E>(&[2, 3, 8, 8], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[4, 3, 3, 3], 2, 16.0));
    let bias = tape.parameter(ramp::<E>(&[4], 3, 16.0));
    let features = conv2d(image, weights, bias, 1, 1).relu();
    let pooled = max_pool(features, 2, 2);
    let inputs = vec![image.symbol()];
    let roots = vec![pooled.symbol()];
    let observes = vec![features.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// A convolution with stride two and no padding.
pub fn convolution_strided<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let image = tape.input(ramp::<E>(&[1, 2, 7, 7], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[3, 2, 3, 3], 2, 16.0));
    let bias = tape.parameter(ramp::<E>(&[3], 3, 16.0));
    let features = conv2d(image, weights, bias, 2, 0);
    let inputs = vec![image.symbol()];
    let roots = vec![features.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Rank-4 batched products, one with a transposed right operand, one
/// over a batch axis of extent one, one feeding another, and a
/// deferred expression padded along two axes.
pub fn batched<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let query = tape.input(ramp::<E>(&[2, 3, 4, 5], 1, 8.0));
    let lone = tape.input(ramp::<E>(&[1, 2, 3, 4], 2, 8.0));
    let key = tape.parameter(ramp::<E>(&[2, 3, 6, 5], 3, 8.0));
    let projection = tape.parameter(ramp::<E>(&[1, 2, 4, 2], 4, 8.0));
    let scores = query.matmul(key.permute([0, 1, 3, 2]));
    let mixed = scores.matmul(key);
    let projected = lone.matmul(projection);
    let padded = (scores * scores).pad(2, 1, 7).pad(3, 2, 9);
    let inputs = vec![query.symbol(), lone.symbol()];
    let roots = vec![mixed.symbol(), projected.symbol(), padded.symbol()];
    let observes = vec![scores.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// The fused log-domain heads along every axis, a softmax, masked
/// attention, and the recorded gradient of a loss on a log-softmax.
pub fn heads<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[3, 4], 1, 8.0));
    let weights = tape.parameter(ramp::<E>(&[4, 5], 2, 8.0));
    let cube = tape.leaf(ramp::<E>(&[2, 3, 4], 3, 8.0));
    let mask = tape.leaf(ramp::<E>(&[3, 3], 4, 8.0));
    let scale = tape.parameter(ramp::<E>(&[], 5, 16.0));

    let logits = input.matmul(weights);
    let rows = logits.log_softmax(1);
    let columns = logits.log_softmax(0);
    let middle = cube.log_softmax(1);
    let reduced_rows = logits.logsumexp(1);
    let reduced_columns = (logits * logits).logsumexp(0);
    let probabilities = logits.softmax(1);
    let unit = logits.narrow(1, 2, 1).log_softmax(1);
    let attended = scaled_dot_product(logits, logits, logits, mask, scale);
    let loss = (rows * rows).sum();
    let adjoints = tape.differentiate(loss, [weights]);
    let gradients = adjoints.pairs().to_vec();

    let inputs = vec![input.symbol()];
    let mut roots = [
        rows,
        columns,
        middle,
        reduced_rows,
        reduced_columns,
        probabilities,
        unit,
        attended,
        loss,
    ]
    .map(|value| value.symbol())
    .to_vec();
    roots.extend(gradients.iter().map(|&(_, gradient)| gradient));
    let loss = loss.symbol();
    Case {
        network: tape.into_network(),
        inputs,
        roots,
        observes: Vec::new(),
        loss: Some(loss),
        gradients,
    }
}
