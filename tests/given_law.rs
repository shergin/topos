//! The law of `Entry::given`, swept over the networks of the Rust
//! emission suite.
//!
//! Run an entry without a given, observing it, and feed the value it
//! answers to the entry with the given: the results are the same
//! bits. Every network but `deep` is cut at every computed node its
//! results depend on, one at a time, in `f64` and in `f32`. The bits
//! are compared under the interpreter, `Numerics::Exact`, and
//! `Numerics::Portable`, the postures where the law is bitwise.
//!
//! The refusals, several givens at once, and the bookkeeping are
//! tested next to the cut itself, in `src/core/engine/tests`.

// The sweep reads a case's network and results alone; the rest of the
// shared module serves the emission targets.
#[allow(dead_code)]
#[path = "emit_rust/cases.rs"]
mod cases;
#[path = "emit_rust/catalog.rs"]
mod catalog;

use topos::{Numerics, Run, Symbol, Tensor};

use cases::{Case, Literal};
use catalog::catalog;

/// An element whose results are compared by their bits, after an exact
/// widening to `f64`.
trait Bits: Literal + Into<f64> {}

impl<E: Literal + Into<f64>> Bits for E {}

/// Returns the bits of every element of `tensor`, in logical order.
fn bits<E: Bits>(tensor: &Tensor<E>) -> Vec<u64> {
    tensor
        .iter()
        .map(|element| {
            let wide: f64 = element.into();
            wide.to_bits()
        })
        .collect()
}

/// Returns every computed node the results of `case` depend on, the
/// computed results included.
fn computed<E: Bits>(case: &Case<E>) -> Vec<Symbol> {
    case.network
        .entry(case.results())
        .lower(Numerics::Exact)
        .nodes()
        .filter(|node| !node.is_source())
        .map(|node| node.symbol())
        .collect()
}

/// Asserts that `actual` answers the bits of `expected` for every
/// result.
fn assert_same<E: Bits>(subject: &str, results: &[Symbol], expected: &Run<E>, actual: &Run<E>) {
    for &result in results {
        assert_eq!(
            bits(actual.of(result)),
            bits(expected.of(result)),
            "{subject}, result node {}",
            result.index()
        );
    }
}

/// Asserts the law for the results of `case` cut at `given`.
///
/// The payload is fed twice, as the run's own tensor and as a dense
/// copy: a clone keeps its storage, and the law is about values.
fn assert_law<E: Bits>(name: &str, case: &Case<E>, given: Symbol) {
    let results = case.results();
    let parameters = case.network.parameters();
    let whole = case.network.entry(case.results()).observe([given]);
    let slice = case.network.entry(case.results()).given([given]);

    let oracle = whole.interpret(&parameters, []);
    let portable = whole.lower(Numerics::Portable).forward(&parameters, []);
    let exact_plan = slice.lower(Numerics::Exact);
    let portable_plan = slice.lower(Numerics::Portable);

    let copied = |run: &Run<E>| {
        let payload = run.of(given);
        Tensor::new(payload.shape(), payload.to_vec())
    };
    let payloads = [
        (
            "cloned",
            oracle.of(given).clone(),
            portable.of(given).clone(),
        ),
        ("dense", copied(&oracle), copied(&portable)),
    ];
    for (form, reference, vectorized) in payloads {
        let subject = format!("{name}: given node {}, {form}", given.index());
        let run = slice.interpret(&parameters, [(given, reference.clone())]);
        assert_same(&format!("{subject}, interpreted"), &results, &oracle, &run);
        let run = exact_plan.forward(&parameters, [(given, reference)]);
        assert_same(&format!("{subject}, exact"), &results, &oracle, &run);
        let run = portable_plan.forward(&parameters, [(given, vectorized)]);
        assert_same(&format!("{subject}, portable"), &results, &portable, &run);
    }
}

/// Sweeps the law over every case but `deep`, cutting at every
/// computed node.
fn sweep<E: Bits>() {
    for (name, case) in catalog::<E>() {
        // `deep` exists for the stack its emitted function needs. It
        // has no operation the other cases lack, and cutting its large
        // values at every node costs ten seconds.
        if name == "deep" {
            continue;
        }
        let cuts = computed(&case);
        assert!(!cuts.is_empty(), "{name} has nothing to cut");
        for given in cuts {
            assert_law(name, &case, given);
        }
    }
}

#[test]
fn the_law_holds_at_every_computed_node_of_every_case_in_f64() {
    sweep::<f64>();
}

#[test]
fn the_law_holds_at_every_computed_node_of_every_case_in_f32() {
    sweep::<f32>();
}
