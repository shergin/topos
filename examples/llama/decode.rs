//! The one-token decode step of a Llama-family model: the symbols a
//! caller feeds and reads, and the attention mask it feeds.

use topos::{Element, Symbol, Tape, Tensor};

use crate::family::Family;
use crate::model::Llama;

/// Returns the `[1, context + 1]` attention mask of the token at
/// position `at`. The columns are the rows of a cache and then the
/// token's own row: the cached rows before the token and its own row
/// are visible, and the cache rows not written yet are hidden.
pub fn mask_row<E: Element + From<f32>>(family: Family, at: usize) -> Tensor<E> {
    let columns = family.context_len + 1;
    let elements: Vec<E> = (0..columns)
        .map(|column| {
            let visible = column < at || column == family.context_len;
            E::from(if visible { 0.0 } else { f32::NEG_INFINITY })
        })
        .collect();
    Tensor::new([1, columns], elements)
}

/// One layer's cache symbols: the cache inputs, and the rows a run
/// adds to them.
pub struct LayerCache {
    pub keys: Symbol,
    pub key: Symbol,
    pub values: Symbol,
    pub value: Symbol,
}

/// The recorded decode step's feed and read symbols.
pub struct Decoder {
    pub family: Family,
    /// The input holding the token's row of the embedding table.
    pub token_row: Symbol,
    /// The input holding the token's position, as a one-hot row.
    pub position: Symbol,
    /// The input holding the token's [`mask_row`].
    pub mask: Symbol,
    pub logits: Symbol,
    pub caches: Vec<LayerCache>,
}

impl Decoder {
    /// Returns the feeds that describe the token at position `at`:
    /// everything a step reads beside the caches.
    pub fn token_feeds<E: Element + From<f32>>(
        &self,
        token_row: Tensor<E>,
        at: usize,
    ) -> [(Symbol, Tensor<E>); 3] {
        let position = Tensor::selection(vec![at], self.family.context_len, E::from(1.0));
        [
            (self.token_row, token_row),
            (self.position, position),
            (self.mask, mask_row(self.family, at)),
        ]
    }

    /// Returns the symbols of the rows a step adds to the caches: the
    /// values a plan of the step must keep readable beside the logits.
    pub fn rows(&self) -> impl Iterator<Item = Symbol> + '_ {
        self.caches
            .iter()
            .flat_map(|cache| [cache.key, cache.value])
    }
}

/// Records the one-token decode step over `model`: the embedded row,
/// the position one-hot, the mask row, and the per-layer caches are
/// per-run inputs.
pub fn record_decode<E: Element + From<f32>>(
    tape: &Tape<E>,
    family: Family,
    model: &Llama<E>,
) -> Decoder {
    let zeros = |shape: [usize; 2]| Tensor::filled(shape, E::from(0.0));
    let token_row = tape.input(zeros([1, family.embed_dim]));
    let position = tape.input(Tensor::selection(vec![0], family.context_len, E::from(1.0)));
    let mask = tape.input(mask_row(family, 0));
    let cache = || tape.input(zeros([family.context_len, family.key_value_dim()]));
    let pairs: Vec<_> = (0..family.layer_count)
        .map(|_| (cache(), cache()))
        .collect();
    let (logits, rows) = model.express_decode(token_row, &pairs, position, mask);
    let caches = pairs
        .iter()
        .zip(&rows)
        .map(|((keys, values), (key, value))| LayerCache {
            keys: keys.symbol(),
            key: key.symbol(),
            values: values.symbol(),
            value: value.symbol(),
        })
        .collect();
    Decoder {
        family,
        token_row: token_row.symbol(),
        position: position.symbol(),
        mask: mask.symbol(),
        logits: logits.symbol(),
        caches,
    }
}

#[cfg(test)]
#[path = "tests/decode_tests.rs"]
mod tests;
