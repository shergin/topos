//! The one-token decode step of GPT-2 and the symbols a caller feeds
//! and reads: shared by the `gpt2` example, which interprets its plan,
//! and by `examples/gpt2-emitted`, which compiles it as Rust.

use topos::{Element, Symbol, Tape, Tensor};

use crate::model::{CONTEXT_LEN, EMBED_DIM, Gpt2};

/// One layer's cache symbols: the carried inputs and the updated
/// outputs the run pairs them with.
pub struct LayerCache {
    pub keys_in: Symbol,
    pub keys_out: Symbol,
    pub values_in: Symbol,
    pub values_out: Symbol,
}

/// The recorded decode step's feed and read symbols.
pub struct Decoder {
    pub stream: Symbol,
    pub position: Symbol,
    pub mask: Symbol,
    pub logits: Symbol,
    pub caches: Vec<LayerCache>,
}

/// Records the one-token decode step over `model`: the embedded row,
/// the position one-hot (placing the cache appends and gathering the
/// position row), the mask row, and the per-layer caches are per-run
/// inputs.
pub fn record_decode<E: Element + From<f32> + 'static>(tape: &Tape<E>, model: &Gpt2<E>) -> Decoder {
    let zeros = |shape: [usize; 2]| Tensor::filled(shape, E::from(0.0));
    let stream = tape.input(zeros([1, EMBED_DIM]));
    let position = tape.input(Tensor::selection(vec![0], CONTEXT_LEN, E::from(1.0)));
    let mask = tape.input(zeros([1, CONTEXT_LEN]));
    let pairs: Vec<_> = (0..model.layers())
        .map(|_| {
            (
                tape.input(zeros([CONTEXT_LEN, EMBED_DIM])),
                tape.input(zeros([CONTEXT_LEN, EMBED_DIM])),
            )
        })
        .collect();
    let (logits, updated) = model.express_decode(tape, stream, &pairs, position, mask);
    let caches = pairs
        .iter()
        .zip(&updated)
        .map(
            |((keys_in, values_in), (keys_out, values_out))| LayerCache {
                keys_in: keys_in.symbol(),
                keys_out: keys_out.symbol(),
                values_in: values_in.symbol(),
                values_out: values_out.symbol(),
            },
        )
        .collect();
    Decoder {
        stream: stream.symbol(),
        position: position.symbol(),
        mask: mask.symbol(),
        logits: logits.symbol(),
        caches,
    }
}
