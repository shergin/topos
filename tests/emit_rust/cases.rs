//! The networks the Rust emission suite proves, shared by the text
//! target and the run target so both lower identical plans.
//!
//! Every builder records a fresh tape and returns the sealed network
//! with the symbols a run needs: the inputs in recording order (the
//! order the emitted function takes them), the givens, then the roots
//! and the observes of the entry (the order it returns them). Builders are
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
    /// The inputs fed as selections, which the emitted function takes
    /// as row indices.
    pub selections: Vec<Symbol>,
    /// The computed values the entry is given, which the emitted
    /// function takes as arguments beside the inputs it still reads.
    pub givens: Vec<Symbol>,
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
    /// Lowers the case's entry, its roots then its observes, starting
    /// at its givens, under `numerics`.
    pub fn plan(&self, numerics: Numerics) -> Plan<E> {
        self.network
            .entry(self.roots.iter().copied())
            .observe(self.observes.iter().copied())
            .given(self.givens.iter().copied())
            .lower(numerics)
    }

    /// Lowers the case's entry under `Numerics::Exact`: every map is
    /// the element's exact method, and the plan's fused kernels
    /// compute the reference bits.
    pub fn exact_plan(&self) -> Plan<E> {
        self.plan(Numerics::Exact)
    }

    /// Lowers the case's entry under `Numerics::Portable`: every map
    /// is the element's `fast` reading, in every build.
    pub fn portable_plan(&self) -> Plan<E> {
        self.plan(Numerics::Portable)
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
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
        selections: Vec::new(),
        givens: Vec::new(),
        roots,
        observes: Vec::new(),
        loss: Some(loss),
        gradients,
    }
}

/// Returns a one-hot selection of `rows` over `vocabulary`.
pub fn selection<E: Literal>(rows: &[usize], vocabulary: usize) -> Tensor<E> {
    Tensor::selection(rows.to_vec(), vocabulary, E::from(1.0))
}

/// Token embeddings gathered by a fed selection plus position
/// embeddings gathered by a selection leaf, a tanh, a head, a loss,
/// and the recorded gradient for every parameter, where the gathers'
/// adjoints scatter.
pub fn embedding<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let tokens = tape.input(selection::<E>(&[0, 0, 0, 0], 7));
    let positions = tape.leaf(selection::<E>(&[0, 1, 2, 1], 6));
    let table = tape.parameter(ramp::<E>(&[7, 5], 1, 8.0));
    let position_table = tape.parameter(ramp::<E>(&[6, 5], 2, 8.0));
    let head = tape.parameter(ramp::<E>(&[5, 3], 3, 8.0));
    let embedded = table.gather(tokens) + position_table.gather(positions);
    let output = embedded.tanh().matmul(head);
    let loss = (output * output).sum();
    let adjoints = tape.differentiate(loss, [table, position_table, head]);
    let gradients = adjoints.pairs().to_vec();
    let mut roots = vec![output.symbol(), loss.symbol()];
    roots.extend(gradients.iter().map(|&(_, gradient)| gradient));
    let inputs = vec![tokens.symbol()];
    let selections = vec![tokens.symbol()];
    let loss = loss.symbol();
    Case {
        network: tape.into_network(),
        inputs,
        selections,
        givens: Vec::new(),
        roots,
        observes: Vec::new(),
        loss: Some(loss),
        gradients,
    }
}

/// Lookups in their other shapes: a fed single-row selection that
/// scatters before it gathers, gathers from a narrowed and from a
/// rank-3 table, a selection leaf also read as a matrix, and a
/// scatter of a deferred expression by a selection that repeats a
/// row.
pub fn lookups<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let one = tape.input(selection::<E>(&[0], 4));
    let several = tape.leaf(selection::<E>(&[3, 0, 3], 4));
    let table = tape.parameter(ramp::<E>(&[4, 6], 1, 8.0));
    let cube = tape.parameter(ramp::<E>(&[4, 2, 3], 2, 8.0));
    // Recorded first, so a fed index outside the vocabulary is caught
    // by the scatter before any gather reads it.
    let routed = (table.narrow(0, 1, 1) * table.narrow(0, 2, 1)).scatter(one);
    let single = table.gather(one);
    let strided = table.narrow(1, 1, 4).gather(several);
    let ranked = cube.gather(several);
    let dense = several.matmul(table);
    let scattered = (ranked * ranked).scatter(several);
    let inputs = vec![one.symbol()];
    let selections = vec![one.symbol()];
    let roots = [routed, single, strided, ranked, dense, scattered]
        .map(|value| value.symbol())
        .to_vec();
    Case {
        network: tape.into_network(),
        inputs,
        selections,
        givens: Vec::new(),
        roots,
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Two stacked convolutions with a loss and the recorded gradient for
/// both kernels and both biases, where the windows' adjoints fold,
/// plus direct folds of overlapping, strided, dilated, and whole-axis
/// windows along an outer and the last axis.
pub fn folds<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let image = tape.input(ramp::<E>(&[1, 2, 7, 7], 1, 8.0));
    let first = tape.parameter(ramp::<E>(&[3, 2, 3, 3], 2, 16.0));
    let first_bias = tape.parameter(ramp::<E>(&[3], 3, 16.0));
    let second = tape.parameter(ramp::<E>(&[2, 3, 3, 3], 4, 16.0));
    let second_bias = tape.parameter(ramp::<E>(&[2], 5, 16.0));
    let hidden = conv2d(image, first, first_bias, 1, 1).tanh();
    let output = conv2d(hidden, second, second_bias, 2, 1);
    let loss = (output * output).sum();
    let adjoints = tape.differentiate(loss, [first, first_bias, second, second_bias]);
    let gradients = adjoints.pairs().to_vec();

    // Overlapping windows of step two along the last axis, folded
    // from a deferred elementwise operand.
    let windows = image.unfold(3, 3, 2, 1);
    let overlapping = (windows * windows).fold(3, 3, 2, 1, 7);
    // Dilated windows along an outer axis.
    let dilated = image.unfold(2, 2, 1, 3).fold(2, 2, 1, 3, 7);
    // One window covering the whole last axis.
    let whole = image.unfold(3, 7, 1, 1).fold(3, 7, 1, 1, 7);

    let inputs = vec![image.symbol()];
    let mut roots = vec![
        loss.symbol(),
        overlapping.symbol(),
        dilated.symbol(),
        whole.symbol(),
    ];
    roots.extend(gradients.iter().map(|&(_, gradient)| gradient));
    let loss = loss.symbol();
    Case {
        network: tape.into_network(),
        inputs,
        selections: Vec::new(),
        givens: Vec::new(),
        roots,
        observes: Vec::new(),
        loss: Some(loss),
        gradients,
    }
}

/// The shapes where emitted code has the least to do, which is where
/// an unused name would appear: windows and reductions over extents
/// of one, a batched product with unit batch axes, and layout
/// operations that change nothing. The lookups of this kind are in
/// [`degenerate_lookups`].
pub fn degenerate<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[2, 3], 1, 4.0));
    let line = tape.parameter(ramp::<E>(&[3], 2, 8.0));
    let one_row = tape.parameter(ramp::<E>(&[1, 4], 3, 8.0));
    let column = tape.parameter(ramp::<E>(&[3, 1], 5, 8.0));
    let left = tape.parameter(ramp::<E>(&[1, 1, 2, 3], 6, 8.0));
    let right = tape.parameter(ramp::<E>(&[1, 1, 3, 2], 7, 8.0));

    let unit_fold = input.narrow(1, 0, 1).unfold(1, 1, 1, 1).fold(1, 1, 1, 1, 1);
    let unit_windows = input.unfold(1, 1, 1, 1).fold(1, 1, 1, 1, 3);
    let unit_sum = one_row.sum_along(0);
    let one_element = line.narrow(0, 1, 1).sum();
    let unit_softmax = column.log_softmax(1);
    let unit_batch = left.matmul(right);
    let unpadded = (input * input).pad(1, 0, 3);
    let unchanged = input.reshape([2, 3]).permute([0, 1]).narrow(1, 0, 3);

    let inputs = vec![input.symbol()];
    let roots = [
        unit_fold,
        unit_windows,
        unit_sum,
        one_element,
        unit_softmax,
        unit_batch,
        unpadded,
        unchanged,
    ]
    .map(|value| value.symbol())
    .to_vec();
    Case {
        network: tape.into_network(),
        inputs,
        selections: Vec::new(),
        givens: Vec::new(),
        roots,
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Lookups whose selected row cannot matter, and leaves shared
/// between such lookups and ordinary ones.
///
/// The degenerate lookups are a scatter into a vocabulary of one row
/// of an operand whose rows are all the same, and gathers from a
/// one-row table and from a table that is one row broadcast along
/// axis 0, through constant selections of several rows and of a
/// single row. Then two leaves are each read by a degenerate and an
/// ordinary gather, in both orders, and a third is read first by a
/// degenerate gather, then by a scatter into several rows, then by an
/// ordinary gather, so a leaf's rows are first needed inside a
/// scatter's block and again after it.
pub fn degenerate_lookups<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let line = tape.parameter(ramp::<E>(&[3], 2, 8.0));
    let one_row = tape.parameter(ramp::<E>(&[1, 4], 3, 8.0));
    let row = tape.parameter(ramp::<E>(&[4], 4, 8.0));
    let table = tape.parameter(ramp::<E>(&[5, 4], 5, 8.0));
    let rows = tape.parameter(ramp::<E>(&[3, 2], 6, 8.0));
    let same_twice = tape.leaf(selection::<E>(&[0, 0], 1));
    let same_thrice = tape.leaf(selection::<E>(&[0, 0, 0], 1));
    let spread = tape.leaf(selection::<E>(&[4, 0, 2], 5));
    let lone = tape.leaf(selection::<E>(&[2], 5));
    let degenerate_first = tape.leaf(selection::<E>(&[1, 3, 1], 5));
    let ordinary_first = tape.leaf(selection::<E>(&[0, 4], 5));
    let scattering = tape.leaf(selection::<E>(&[3, 1, 3], 5));

    let collapsed = line.broadcast_along(0, 2).scatter(same_twice);
    let repeated = one_row.gather(same_thrice);
    let broadcast_table = row.broadcast_along(0, 5);
    let from_broadcast = broadcast_table.gather(spread);
    let single = broadcast_table.gather(lone);

    let broadcast_then_table = broadcast_table.gather(degenerate_first);
    let table_after_broadcast = table.gather(degenerate_first);
    let table_then_broadcast = table.gather(ordinary_first);
    let broadcast_after_table = broadcast_table.gather(ordinary_first);
    let before_scatter = broadcast_table.gather(scattering);
    let scattered = rows.scatter(scattering);
    let after_scatter = table.gather(scattering);

    let roots = [
        collapsed,
        repeated,
        from_broadcast,
        single,
        broadcast_then_table,
        table_after_broadcast,
        table_then_broadcast,
        broadcast_after_table,
        before_scatter,
        scattered,
        after_scatter,
    ]
    .map(|value| value.symbol())
    .to_vec();
    Case {
        network: tape.into_network(),
        inputs: Vec::new(),
        selections: Vec::new(),
        givens: Vec::new(),
        roots,
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// A selection and a dense input whose emitted arguments the text
/// target names `indices` and `total`, which are also locals the
/// emitter writes: the packed index block the position lookup reads,
/// and the accumulator of the reduction.
pub fn named<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let tokens = tape.input(selection::<E>(&[0, 0, 0], 5));
    let positions = tape.leaf(selection::<E>(&[2, 0, 1], 3));
    let table = tape.parameter(ramp::<E>(&[5, 4], 1, 8.0));
    let position_table = tape.parameter(ramp::<E>(&[3, 4], 2, 8.0));
    let offsets = tape.input(ramp::<E>(&[3, 4], 3, 8.0));
    let embedded = table.gather(tokens) + position_table.gather(positions);
    let shifted = (embedded * offsets + offsets).tanh();
    let summed = shifted.sum_along(1);
    let (tokens, offsets) = (tokens.symbol(), offsets.symbol());
    let roots = vec![summed.symbol()];
    let observes = vec![shifted.symbol()];
    Case {
        network: tape.into_network(),
        inputs: vec![tokens, offsets],
        selections: vec![tokens],
        givens: Vec::new(),
        roots,
        observes,
        loss: None,
        gradients: Vec::new(),
    }
}

/// A weighted difference of two inputs of one shape, whose arguments
/// the text target lists in the reverse of schedule order. A
/// difference tells its operands apart, so a call that swapped them
/// would compile and return other bits.
pub fn reordered<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let minuend = tape.input(ramp::<E>(&[2, 3], 1, 8.0));
    let subtrahend = tape.input(ramp::<E>(&[2, 3], 2, 8.0));
    let weights = tape.parameter(ramp::<E>(&[2, 3], 3, 8.0));
    let output = ((minuend - subtrahend) * weights).symbol();
    let inputs = vec![minuend.symbol(), subtrahend.symbol()];
    Case {
        network: tape.into_network(),
        inputs,
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// The second layer of a two-layer perceptron with a gated skip from
/// the input, sliced out of the whole recording at the hidden
/// activation: the function takes the activation and, because the
/// skip still reads it, the input, and packs only the parameters
/// below the cut.
pub fn sliced<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[3, 4], 1, 8.0));
    let encoder = tape.parameter(ramp::<E>(&[4, 6], 2, 16.0));
    let decoder = tape.parameter(ramp::<E>(&[6, 4], 3, 16.0));
    let gate = tape.parameter(ramp::<E>(&[3, 4], 4, 16.0));
    let hidden = input.matmul(encoder).tanh();
    let mixed = hidden.matmul(decoder) + input * gate;
    let output = mixed.tanh();
    let (input, hidden) = (input.symbol(), hidden.symbol());
    let (output, mixed) = (output.symbol(), mixed.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: vec![hidden],
        roots: vec![output],
        observes: vec![mixed],
        loss: None,
        gradients: Vec::new(),
    }
}

/// A padded value that takes a slot another value has filled.
///
/// The pad is as large as the first product and is written after that
/// product's last read, so it inherits elements that are not zero in
/// the columns it leaves as zeros.
pub fn slot_pad<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[12, 8], 1, 8.0));
    let widening = tape.parameter(ramp::<E>(&[8, 24], 2, 16.0));
    let narrowing = tape.parameter(ramp::<E>(&[24, 12], 3, 16.0));
    let offsets = tape.parameter(ramp::<E>(&[12, 24], 4, 8.0));
    let wide = input.matmul(widening);
    let narrow = wide.matmul(narrowing);
    let padded = narrow.pad(1, 5, 24);
    let output = padded - offsets;
    let (input, output) = (input.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Rows gathered from a computed table into a slot another value has
/// filled.
pub fn slot_gather<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let rows = tape.input(selection::<E>(&[0; 16], 9));
    let table = tape.parameter(ramp::<E>(&[9, 8], 1, 8.0));
    let widening = tape.parameter(ramp::<E>(&[8, 32], 2, 16.0));
    let narrowing = tape.parameter(ramp::<E>(&[32, 12], 3, 16.0));
    let offsets = tape.parameter(ramp::<E>(&[16, 12], 4, 8.0));
    let wide = table.matmul(widening);
    let narrow = wide.matmul(narrowing);
    let gathered = narrow.gather(rows);
    let output = gathered - offsets;
    let (rows, output) = (rows.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![rows],
        selections: vec![rows],
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Windows folded into a slot another value has filled.
///
/// The windows are two wide and start three apart, so every third
/// position of the folded axis, and the last, belongs to no window
/// and is a zero the fold itself has to store.
pub fn slot_fold<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[12, 8], 1, 8.0));
    let widening = tape.parameter(ramp::<E>(&[8, 32], 2, 16.0));
    let narrowing = tape.parameter(ramp::<E>(&[32, 16], 3, 16.0));
    let offsets = tape.parameter(ramp::<E>(&[12, 16], 4, 8.0));
    let wide = input.matmul(widening);
    let narrow = wide.matmul(narrowing);
    let windows = narrow.unfold(1, 2, 3, 1);
    let folded = (windows * windows).fold(1, 2, 3, 1, 16);
    let output = folded - offsets;
    let (input, output) = (input.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// An embedding table moved against the recorded gradient of a loss,
/// where the gradient scatters into a slot another value has filled.
///
/// The gradient is not a result: only the moved table is. The rows no
/// token names are zeros the scatter itself has to store.
pub fn slot_scatter<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let tokens = tape.input(selection::<E>(&[0; 6], 12));
    let table = tape.parameter(ramp::<E>(&[12, 16], 1, 8.0));
    let head = tape.parameter(ramp::<E>(&[16, 40], 2, 16.0));
    let output = table.gather(tokens).matmul(head);
    let loss = (output * output).sum();
    let adjoints = tape.differentiate(loss, [table]);
    let gradient = tape.resolve(adjoints.of(table.symbol()));
    let moved = table - gradient;
    let (tokens, moved) = (tokens.symbol(), moved.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![tokens],
        selections: vec![tokens],
        givens: Vec::new(),
        roots: vec![moved],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// A skip connection: the first product is read again after three
/// more of its size have been computed, and keeps its slot while they
/// take turns in the others.
pub fn slot_skip<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[12, 8], 1, 8.0));
    let encoder = tape.parameter(ramp::<E>(&[8, 16], 2, 16.0));
    let weights = tape.parameter(ramp::<E>(&[16, 16], 3, 32.0));
    let head = tape.parameter(ramp::<E>(&[16, 3], 4, 16.0));
    let skipped = input.matmul(encoder);
    let first = skipped.matmul(weights);
    let second = first.matmul(weights);
    let third = second.matmul(weights);
    let output = (third + skipped).matmul(head);
    let (input, output) = (input.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// A product read only by an elementwise chain that is recorded right
/// after it and computed three products later, inside the statement
/// that consumes the chain.
pub fn slot_deferred<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[12, 8], 1, 8.0));
    let encoder = tape.parameter(ramp::<E>(&[8, 16], 2, 16.0));
    let gate = tape.parameter(ramp::<E>(&[12, 16], 3, 8.0));
    let other_encoder = tape.parameter(ramp::<E>(&[8, 16], 4, 16.0));
    let weights = tape.parameter(ramp::<E>(&[16, 16], 5, 32.0));
    let gated = input.matmul(encoder) * gate - gate;
    let first = input.matmul(other_encoder);
    let second = first.matmul(weights);
    let third = second.matmul(weights);
    let output = gated + third;
    let (input, output) = (input.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// A result that is a transpose of a product no result returns whole:
/// its elements are copied out after every other statement, so the
/// product keeps its slot to the end of the function.
pub fn slot_view<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[12, 8], 1, 8.0));
    let encoder = tape.parameter(ramp::<E>(&[8, 16], 2, 16.0));
    let weights = tape.parameter(ramp::<E>(&[16, 16], 3, 32.0));
    let head = tape.parameter(ramp::<E>(&[16, 3], 4, 16.0));
    let viewed = input.matmul(encoder);
    let transposed = viewed.permute([1, 0]);
    let first = viewed.matmul(weights);
    let second = first.matmul(weights);
    let third = second.matmul(weights);
    let output = third.matmul(head);
    let (input, transposed) = (input.symbol(), transposed.symbol());
    let output = output.symbol();
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![transposed, output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// A sum over a transposed product, which the function first lays out
/// in the order it sums.
///
/// The copy is written at the sum, long after the transpose it is
/// named for, and the last product reads it again after two more
/// products have been computed.
pub fn slot_sum<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[12, 8], 1, 8.0));
    let encoder = tape.parameter(ramp::<E>(&[8, 16], 2, 16.0));
    let weights = tape.parameter(ramp::<E>(&[16, 16], 3, 32.0));
    let transposed = input.matmul(encoder).permute([1, 0]);
    let first = weights.matmul(transposed);
    let second = weights.matmul(first);
    let total = transposed.sum();
    let third = weights.matmul(second);
    let fourth = weights.matmul(third);
    let output = transposed - fourth;
    let (input, total, output) = (input.symbol(), total.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![total, output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}

/// Sixteen ReLU layers over a batch of 768 rows, each computing two
/// values of 12288 elements: a function whose values together are many
/// times what it holds at once.
///
/// The values are that large for the builds without an optimizer. A
/// product there costs the frame 12 to 16 KiB whatever its size,
/// because the kernel is inlined at every call, and the values have
/// to outweigh that for the run target to tell shared arrays from
/// unshared ones by the stack a call needs.
pub fn deep<E: Literal>() -> Case<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(ramp::<E>(&[768, 16], 1, 8.0));
    let hidden = (0..16).fold(input, |hidden, layer| {
        let weights = tape.parameter(ramp::<E>(&[16, 16], 10 + layer, 32.0));
        hidden.matmul(weights).relu()
    });
    let head = tape.parameter(ramp::<E>(&[16, 1], 5, 16.0));
    let output = hidden.matmul(head);
    let (input, output) = (input.symbol(), output.symbol());
    Case {
        network: tape.into_network(),
        inputs: vec![input],
        selections: Vec::new(),
        givens: Vec::new(),
        roots: vec![output],
        observes: Vec::new(),
        loss: None,
        gradients: Vec::new(),
    }
}
