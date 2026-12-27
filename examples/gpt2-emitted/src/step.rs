//! GPT-2's decode step, recorded once, and the slices of it that are
//! written as Rust: the way in, one block, and the way out. The build
//! script records it to emit functions, and the program records it to
//! pack the weights those functions read.
//!
//! A slice is an entry that says where it ends and, with `given`,
//! where it starts. The slices meet at the stream: the one row of
//! numbers each block takes in, adds to, and hands to the next.

use topos::{Network, Numerics, Plan, Symbol, Tape};

use crate::decode::{Decoder, record_decode};
use crate::model::Gpt2;

/// The recorded step over one set of weights.
pub struct Step {
    pub gpt2: Gpt2<f32>,
    pub decoder: Decoder,
    pub network: Network<f32>,
}

impl Step {
    /// Records the step with placeholder weights.
    pub fn record() -> Self {
        let tape = Tape::new();
        let gpt2 = Gpt2::new(&tape);
        let decoder = record_decode(&tape, &gpt2);
        Self {
            gpt2,
            decoder,
            network: tape.into_network(),
        }
    }

    /// Returns the stream row the last block hands to the way out.
    pub fn last_stream(&self) -> Symbol {
        self.decoder.streams[self.gpt2.layers()]
    }

    /// Returns the plan of the whole step under `numerics`: the
    /// logits, then the rows each layer adds to its caches.
    pub fn whole_plan(&self, numerics: Numerics) -> Plan<f32> {
        let rows: Vec<Symbol> = self
            .decoder
            .caches
            .iter()
            .flat_map(|cache| [cache.key, cache.value])
            .collect();
        self.network
            .entry([self.decoder.logits])
            .observe(rows)
            .lower(numerics)
    }

    /// Returns the plan of the way in: the token's row plus its
    /// position's.
    pub fn entry_plan(&self) -> Plan<f32> {
        self.network
            .entry([self.decoder.streams[0]])
            .lower(Numerics::Portable)
    }

    /// Returns the plan of block `layer`: from the stream row it is
    /// given to the next one, and the rows to add to its caches.
    ///
    /// Every layer's plan has the same structure and so the same
    /// fingerprint: one emitted function serves them all, each with
    /// its own packed weights.
    pub fn layer_plan(&self, layer: usize) -> Plan<f32> {
        let Decoder {
            streams, caches, ..
        } = &self.decoder;
        let cache = &caches[layer];
        self.network
            .entry([streams[layer + 1], cache.key, cache.value])
            .given([streams[layer]])
            .lower(Numerics::Portable)
    }

    /// Returns the plan of the way out: the final norm and the head.
    pub fn logits_plan(&self) -> Plan<f32> {
        self.network
            .entry([self.decoder.logits])
            .given([self.last_stream()])
            .lower(Numerics::Portable)
    }
}
