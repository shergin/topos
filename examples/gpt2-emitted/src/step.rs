//! GPT-2's decode step in the pieces that are written as Rust: the way
//! in, one block, and the way out. The build script records them to
//! emit functions, and the program records them to pack the weights
//! those functions read.

use topos::{Network, Numerics, Plan, Symbol, Tape, Tensor};

use crate::decode::{Decoder, record_decode};
use crate::model::{CONTEXT_LEN, EMBED_DIM, Gpt2};

/// The inputs of the emitted functions, under the names their
/// arguments take.
pub struct Inputs {
    pub token_row: Symbol,
    pub position: Symbol,
    pub mask: Symbol,
    pub stream: Symbol,
    pub keys: Symbol,
    pub values: Symbol,
}

/// The recorded step, whole and in pieces, over one set of weights.
pub struct Step {
    pub gpt2: Gpt2<f32>,
    /// The whole step in one expression, for the interpreter.
    pub decoder: Decoder,
    pub network: Network<f32>,
    pub inputs: Inputs,
    entry: Symbol,
    /// Per layer, the next stream row and the updated caches.
    layers: Vec<[Symbol; 3]>,
    logits: Symbol,
}

impl Step {
    /// Records the step with placeholder weights.
    pub fn record() -> Self {
        let tape = Tape::new();
        let gpt2 = Gpt2::new(&tape);
        let decoder = record_decode(&tape, &gpt2);

        let input = |rows: usize, columns: usize| tape.input(Tensor::filled([rows, columns], 0.0));
        let token_row = input(1, EMBED_DIM);
        let position = tape.input(Tensor::selection(vec![0], CONTEXT_LEN, 1.0));
        let mask = input(1, CONTEXT_LEN);
        let stream = input(1, EMBED_DIM);
        let keys = input(CONTEXT_LEN, EMBED_DIM);
        let values = input(CONTEXT_LEN, EMBED_DIM);

        let entry = gpt2.express_position(&tape, token_row, position);
        let layers = (0..gpt2.layers())
            .map(|layer| {
                let (output, (keys, values)) =
                    gpt2.express_layer(&tape, layer, stream, (keys, values), position, mask);
                [output, keys, values].map(|value| value.symbol())
            })
            .collect();
        let logits = gpt2.express_logits(&tape, stream).symbol();
        let entry = entry.symbol();
        let inputs = Inputs {
            token_row: token_row.symbol(),
            position: position.symbol(),
            mask: mask.symbol(),
            stream: stream.symbol(),
            keys: keys.symbol(),
            values: values.symbol(),
        };
        Self {
            gpt2,
            decoder,
            network: tape.into_network(),
            inputs,
            entry,
            layers,
            logits,
        }
    }

    /// Returns the plan of the whole step under `numerics`: the
    /// logits, then each layer's updated caches.
    pub fn whole_plan(&self, numerics: Numerics) -> Plan<f32> {
        let caches: Vec<Symbol> = self
            .decoder
            .caches
            .iter()
            .flat_map(|cache| [cache.keys_out, cache.values_out])
            .collect();
        self.network
            .entry([self.decoder.logits])
            .observe(caches)
            .lower(numerics)
    }

    /// Returns the plan of the way in: the token's row plus its
    /// position's.
    pub fn entry_plan(&self) -> Plan<f32> {
        self.network.entry([self.entry]).lower(Numerics::Portable)
    }

    /// Returns the plan of block `layer` under `numerics`.
    ///
    /// Every layer's plan has the same structure and so the same
    /// fingerprint: one emitted function serves them all, each with
    /// its own packed weights. The posture is no part of a
    /// fingerprint either, so the same weights serve the functions
    /// written under every posture.
    pub fn layer_plan(&self, layer: usize, numerics: Numerics) -> Plan<f32> {
        self.network.entry(self.layers[layer]).lower(numerics)
    }

    /// Returns the plan of the way out: the final norm and the head,
    /// under `numerics`.
    pub fn logits_plan(&self, numerics: Numerics) -> Plan<f32> {
        self.network.entry([self.logits]).lower(numerics)
    }
}
