//! The one-token decode step of GPT-2, the symbols a caller feeds and
//! reads, and the attention mask it feeds: shared by the `gpt2`
//! example, which interprets its plan, and by `examples/gpt2-emitted`,
//! which compiles it as Rust.

use topos::{Element, Symbol, Tape, Tensor};

use crate::model::{CONTEXT_LEN, EMBED_DIM, Gpt2};

/// How many rows the decode step attends over: the capacity of the
/// caches, then the step's own row.
pub const MASK_LEN: usize = CONTEXT_LEN + 1;

/// Returns the attention mask of the token at position `at`: the
/// cached rows before it and its own row are visible, and the cache
/// rows not written yet are hidden.
pub fn mask_row<E: From<f32>>(at: usize) -> [E; MASK_LEN] {
    std::array::from_fn(|row| {
        let visible = row < at || row == CONTEXT_LEN;
        E::from(if visible { 0.0 } else { f32::NEG_INFINITY })
    })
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
    /// The input holding the token's row of the embedding table.
    pub token_row: Symbol,
    pub position: Symbol,
    pub mask: Symbol,
    /// The computed row that flows through the blocks, at every
    /// boundary between them: `streams[layer]` enters block `layer` and
    /// `streams[layer + 1]` leaves it.
    pub streams: Vec<Symbol>,
    pub logits: Symbol,
    pub caches: Vec<LayerCache>,
}

/// Records the one-token decode step over `model`: the embedded row,
/// the position one-hot, the mask row, and the per-layer caches are per-run
/// inputs.
pub fn record_decode<E: Element + From<f32> + 'static>(tape: &Tape<E>, model: &Gpt2<E>) -> Decoder {
    let zeros = |shape: [usize; 2]| Tensor::filled(shape, E::from(0.0));
    let token_row = tape.input(zeros([1, EMBED_DIM]));
    let position = tape.input(Tensor::selection(vec![0], CONTEXT_LEN, E::from(1.0)));
    let mask = tape.input(zeros([1, MASK_LEN]));
    let pairs: Vec<_> = (0..model.layers())
        .map(|_| {
            (
                tape.input(zeros([CONTEXT_LEN, EMBED_DIM])),
                tape.input(zeros([CONTEXT_LEN, EMBED_DIM])),
            )
        })
        .collect();
    let (logits, streams, rows) = model.express_decode(tape, token_row, &pairs, position, mask);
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
        token_row: token_row.symbol(),
        position: position.symbol(),
        mask: mask.symbol(),
        streams: streams.iter().map(|stream| stream.symbol()).collect(),
        logits: logits.symbol(),
        caches,
    }
}
