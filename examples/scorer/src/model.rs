//! The scoring model and the plan that serves it, defined once.
//!
//! This file is compiled twice: into the build script, which writes
//! the model out as a Rust function, and into the program, which
//! trains it and calls that function. It may therefore use only
//! `std`, `topos`, and crates also listed under
//! `[build-dependencies]`, and no `crate::` path.

use topos::{Activation, Mlp, Module, Network, Numerics, Plan, Symbol, Tape, Tensor, init};

/// The layer widths: 16 features in, two hidden layers, one score out.
pub const SIZES: [usize; 4] = [16, 32, 16, 1];

/// How many features one request carries.
pub const FEATURE_LEN: usize = SIZES[0];

/// How many samples one training step reads.
pub const BATCH_LEN: usize = 512;

/// The recorded model and the names of its inputs and outputs.
///
/// Shapes are fixed when a model is recorded, so the network holds the
/// same perceptron twice, over one set of weights: once reading a
/// whole batch, for training, and once reading a single request, for
/// serving.
pub struct Model {
    pub network: Network<f32>,
    /// The training input, shaped `[BATCH_LEN, FEATURE_LEN]`.
    pub batch: Symbol,
    /// The answers wanted for the batch, shaped `[BATCH_LEN, 1]`.
    pub targets: Symbol,
    /// The mean squared error over the batch.
    pub loss: Symbol,
    /// The serving input, shaped `[1, FEATURE_LEN]`.
    pub features: Symbol,
    /// The score of the one request in `features`.
    pub score: Symbol,
}

impl Model {
    /// Returns the plan that serves one request: the schedule that
    /// computes `score` from `features`.
    ///
    /// It lives here because the build script and the program must
    /// lower the same entry under the same posture. A difference would
    /// go unnoticed: the plan's fingerprint is structural, so it cannot
    /// tell a function written from an `Exact` plan from one written
    /// from a `Portable` plan.
    pub fn serving_plan(&self) -> Plan<f32> {
        self.network.entry([self.score]).lower(Numerics::Portable)
    }
}

/// Records the model on a fresh tape.
///
/// The initial weights come from a fixed seed, so every call records
/// the same model.
pub fn record() -> Model {
    let tape: Tape<f32> = Tape::new();
    let perceptron = Mlp::new(&tape, &SIZES, Activation::Tanh, init::xavier(7));

    let batch = tape.input(Tensor::filled([BATCH_LEN, FEATURE_LEN], 0.0));
    let targets = tape.input(Tensor::filled([BATCH_LEN, 1], 0.0));
    let error = perceptron.express(batch) - targets;
    let loss = (error * error).sum() * tape.leaf(1.0 / BATCH_LEN as f32);

    let features = tape.input(Tensor::filled([1, FEATURE_LEN], 0.0));
    let score = perceptron.express(features);

    let (batch, targets, loss) = (batch.symbol(), targets.symbol(), loss.symbol());
    let (features, score) = (features.symbol(), score.symbol());
    Model {
        network: tape.into_network(),
        batch,
        targets,
        loss,
        features,
        score,
    }
}
