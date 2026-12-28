//! The model with two clocks and the three plans cut from it, defined
//! once.
//!
//! This file is compiled twice: into the build script, which writes
//! the plans out as Rust functions, and into the program, which packs
//! the weights those functions read. It may therefore use only `std`,
//! `topos`, and crates also listed under `[build-dependencies]`, and
//! no `crate::` path.

use topos::{Activation, Mlp, Module, Network, Numerics, Plan, Symbol, Tape, Tensor, concat, init};

/// How many features change on the slow clock.
///
/// It differs from [`CONTEXT_LEN`] on purpose: a call that passed the
/// slow features where the context belongs does not compile.
pub const SLOW_LEN: usize = 96;

/// How many features arrive with every event.
pub const EVENT_LEN: usize = 8;

/// How many numbers the slow part hands to the fast part.
pub const CONTEXT_LEN: usize = 64;

/// The layer widths of the slow part, from its features to the context.
pub const SLOW_SIZES: [usize; 3] = [SLOW_LEN, 128, CONTEXT_LEN];

/// The layer widths of the fast part, from the event features and the
/// context, side by side, to the score.
pub const FAST_SIZES: [usize; 3] = [EVENT_LEN + CONTEXT_LEN, 32, 1];

/// The recorded model and the names of the values it is cut at.
pub struct Model {
    pub network: Network<f32>,
    /// The input that changes rarely, shaped `[1, SLOW_LEN]`.
    pub slow_features: Symbol,
    /// The input that changes on every event, shaped `[1, EVENT_LEN]`.
    pub event_features: Symbol,
    /// Everything the score needs to know about the slow features,
    /// shaped `[1, CONTEXT_LEN]`: a computed value, not an input.
    pub context: Symbol,
    /// The score of one event.
    pub score: Symbol,
}

// The plans live here because the build script and the program must
// lower the same entries under the same posture. A plan's fingerprint
// is structural, so it would not notice a difference in posture.
impl Model {
    /// Returns the plan of the slow part: from the slow features to
    /// the context.
    pub fn slow_plan(&self) -> Plan<f32> {
        self.network.entry([self.context]).lower(Numerics::Portable)
    }

    /// Returns the plan of the fast part: from a context it is given
    /// and the event features to the score.
    pub fn fast_plan(&self) -> Plan<f32> {
        self.network
            .entry([self.score])
            .given([self.context])
            .lower(Numerics::Portable)
    }

    /// Returns the plan of the uncut model: from both sets of features
    /// to the score.
    pub fn whole_plan(&self) -> Plan<f32> {
        self.network.entry([self.score]).lower(Numerics::Portable)
    }
}

/// Records the model on a fresh tape.
///
/// The weights come from a fixed seed, so every call records the same
/// model.
pub fn record() -> Model {
    let tape: Tape<f32> = Tape::new();
    let mut initializer = init::xavier(7);
    let slow_part = Mlp::new(&tape, &SLOW_SIZES, Activation::Tanh, &mut initializer);
    let fast_part = Mlp::new(&tape, &FAST_SIZES, Activation::Tanh, &mut initializer);

    let slow_features = tape.input(Tensor::filled([1, SLOW_LEN], 0.0));
    let event_features = tape.input(Tensor::filled([1, EVENT_LEN], 0.0));
    let context = slow_part.express(slow_features).tanh();
    let score = fast_part.express(concat(&[event_features, context], 1));

    let (slow_features, event_features) = (slow_features.symbol(), event_features.symbol());
    let (context, score) = (context.symbol(), score.symbol());
    Model {
        network: tape.into_network(),
        slow_features,
        event_features,
        context,
        score,
    }
}
