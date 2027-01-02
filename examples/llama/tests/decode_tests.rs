use topos::checkpoint::named_restore;
use topos::{Numerics, Parameters, Tape, Tensor, named_parameters};

use super::record_decode;
use crate::family::Family;
use crate::model::Llama;
use crate::{Carry, record};

/// A family small enough to run in a test and shaped like TinyLlama:
/// several layers, and query heads that share key/value heads.
const TOY: Family = Family {
    name: "toy",
    source: "",
    shards: &[],
    context_len: 8,
    embed_dim: 16,
    head_count: 4,
    key_value_head_count: 2,
    hidden_dim: 24,
    layer_count: 2,
};

/// Returns a tensor of `shape` with small dyadic elements of mixed
/// sign, different for every `seed`.
fn seeded(shape: &[usize], seed: usize) -> Tensor<f32> {
    let count = shape.iter().product();
    let elements: Vec<f32> = (0..count)
        .map(|at| (((at * 31 + seed * 17) % 23) as f32 - 11.0) / 32.0)
        .collect();
    Tensor::new(shape.to_vec(), elements)
}

/// Returns `parameters` with every payload of `model` replaced by a
/// seeded one.
fn seeded_parameters(parameters: &Parameters<f32>, model: &Llama<f32>) -> Parameters<f32> {
    let entries: Vec<_> = named_parameters(model)
        .into_iter()
        .enumerate()
        .map(|(seed, (path, symbol))| {
            let shape = parameters.of(symbol).shape();
            (path, seeded(shape.axes(), seed))
        })
        .collect();
    named_restore(parameters, model, entries)
}

fn bits(logits: &Tensor<f32>) -> Vec<u32> {
    logits
        .to_vec()
        .iter()
        .map(|logit| logit.to_bits())
        .collect()
}

/// Asserts that decoding a full context of tokens one at a time gives,
/// after every token, the logits the full window gives for it.
///
/// The window's rows past the token hold garbage, so the comparison
/// also proves that neither expression reads ahead.
fn assert_decode_matches_the_full_window(family: Family) {
    let tape = Tape::new();
    let llama = Llama::<f32>::new(&tape, family);
    let sampler = record(&tape, family, &llama);
    let decoder = record_decode(&tape, family, &llama);
    let network = tape.into_network();
    let parameters = seeded_parameters(&network.parameters(), &llama);
    let full = network.entry([sampler.logits]).lower(Numerics::Exact);
    let decode = network
        .entry([decoder.logits])
        .observe(decoder.rows().collect::<Vec<_>>())
        .lower(Numerics::Exact);

    let token_rows = seeded(&[family.context_len, family.embed_dim], 90).to_vec();
    let mut window = vec![7.5; family.context_len * family.embed_dim];
    let mut carry = Carry::new(&decoder);
    for (at, token_row) in token_rows.chunks_exact(family.embed_dim).enumerate() {
        window[at * family.embed_dim..][..family.embed_dim].copy_from_slice(token_row);
        let full_run = full.forward(
            &parameters,
            [
                (
                    sampler.stream,
                    Tensor::new([family.context_len, family.embed_dim], window.clone()),
                ),
                (
                    sampler.extraction,
                    Tensor::selection(vec![at], family.context_len, 1.0),
                ),
            ],
        );

        assert_eq!(carry.len(), at);
        let token_row = Tensor::new([1, family.embed_dim], token_row.to_vec());
        let token_feeds = decoder.token_feeds(token_row, at);
        let decode_run = decode.forward(&parameters, carry.feeds().chain(token_feeds));
        carry.store(&decode_run, &decoder);

        let full_logits = full_run.of(sampler.logits);
        assert!(full_logits.to_vec().iter().all(|logit| logit.is_finite()));
        assert_eq!(
            bits(decode_run.of(decoder.logits)),
            bits(full_logits),
            "the logits disagree after the token at position {at}"
        );
    }
}

#[test]
fn decode_matches_the_full_window_bitwise_with_grouped_heads() {
    assert_decode_matches_the_full_window(TOY);
}

#[test]
fn decode_matches_the_full_window_bitwise_with_one_head_per_group() {
    assert_decode_matches_the_full_window(Family {
        key_value_head_count: TOY.head_count,
        ..TOY
    });
}
