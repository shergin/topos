use crate::{Fingerprint, Network, Numerics, Plan, Symbol, Tape, Tensor};

use super::Span;

/// A recorded plan over every kind of source, with its network.
struct Recorded {
    network: Network<f64>,
    plan: Plan<f64>,
}

/// Records a plan reading a dense parameter (node 0), a parameter
/// recorded from a fill (node 1), a constant leaf (node 2), a dense
/// leaf (node 3), a leaf recorded from a transposed tensor (node 4),
/// and an input (node 5), beside a parameter (node 6) and a leaf
/// (node 7) that the root does not reach.
fn recorded() -> Recorded {
    let tape: Tape<f64> = Tape::new();
    let dense = tape.parameter(Tensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]));
    let filled = tape.parameter(Tensor::filled([2, 2], 7.0));
    let constant = tape.leaf(Tensor::filled([2, 2], 0.5));
    let buffer = tape.leaf(Tensor::new([2, 2], [10.0, 20.0, 30.0, 40.0]));
    let transposed = tape.leaf(Tensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).transpose());
    let input = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let _unreached_parameter = tape.parameter(Tensor::new([2], [9.0, 9.0]));
    let _unreached_leaf = tape.leaf(Tensor::new([2], [8.0, 8.0]));
    let root = (dense + filled + constant + buffer + transposed + input).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    Recorded { network, plan }
}

/// The block `recorded` packs from its recorded initials.
const PACKED: [f64; 17] = [
    1.0, 2.0, 3.0, 4.0, 7.0, 7.0, 7.0, 7.0, 0.5, 10.0, 20.0, 30.0, 40.0, 1.0, 3.0, 2.0, 4.0,
];

/// Records a small affine plan; two calls give two tapes of one
/// structure.
fn affine() -> (Network<f64>, Plan<f64>) {
    let tape: Tape<f64> = Tape::new();
    let weights = tape.parameter(Tensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]));
    let bias = tape.leaf(Tensor::new([2, 2], [0.5, 0.5, 0.5, 0.5]));
    let input = tape.input(Tensor::new([2, 2], [0.0; 4]));
    let root = (input.matmul(weights) + bias).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    (network, plan)
}

#[test]
fn the_block_holds_every_scheduled_source_in_schedule_order() {
    let Recorded { network, plan } = recorded();
    let sources = plan.sources(&network.parameters());
    assert_eq!(sources.of(plan.fingerprint()), &PACKED);
}

#[test]
fn spans_are_contiguous_and_name_the_scheduled_sources() {
    let Recorded { plan, .. } = recorded();
    let spans: Vec<(usize, usize, usize)> = plan
        .source_spans()
        .iter()
        .map(|span| (span.node, span.start, span.len))
        .collect();
    assert_eq!(
        spans,
        [(0, 0, 4), (1, 4, 4), (2, 8, 1), (3, 9, 4), (4, 13, 4)]
    );
    for pair in plan.source_spans().windows(2) {
        assert_eq!(pair[1].start, pair[0].start + pair[0].len);
    }
}

#[test]
fn a_plan_with_only_inputs_packs_an_empty_block() {
    let tape: Tape<f64> = Tape::new();
    let input = tape.input(Tensor::new([2], [1.0, 2.0]));
    let root = (input * input).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    assert!(plan.source_spans().is_empty());
    let sources = plan.sources(&network.parameters());
    assert!(sources.of(plan.fingerprint()).is_empty());
}

#[test]
fn packing_reads_the_callers_parameters() {
    let Recorded { network, plan } = recorded();
    let initial = network.parameters();
    let doubled = initial.map(|tensor| {
        let elements: Vec<f64> = tensor.iter().map(|element| element * 2.0).collect();
        Tensor::new(tensor.shape(), elements)
    });
    let packed = plan.sources(&doubled);
    let mut expected = PACKED;
    for element in &mut expected[0..8] {
        *element *= 2.0;
    }
    assert_eq!(packed.of(plan.fingerprint()), &expected);

    // The first block is a snapshot, unaffected by the second packing.
    let first = plan.sources(&initial);
    assert_eq!(first.of(plan.fingerprint()), &PACKED);
}

#[test]
fn sources_carry_the_plan_fingerprint() {
    let Recorded { network, plan } = recorded();
    let sources = plan.sources(&network.parameters());
    assert_eq!(sources.fingerprint(), plan.fingerprint());
}

#[test]
#[should_panic(expected = "emit it again from the current plan")]
fn sources_refuse_another_fingerprint() {
    let Recorded { network, plan } = recorded();
    let sources = plan.sources(&network.parameters());
    let other = Fingerprint::new(plan.fingerprint().bits() ^ 1);
    sources.of(other);
}

#[test]
#[should_panic(expected = "parameters belong to a different network")]
fn packing_refuses_parameters_of_another_network() {
    let Recorded { plan, .. } = recorded();
    let Recorded { network, .. } = recorded();
    plan.sources(&network.parameters());
}

#[test]
#[should_panic(expected = "parameters belong to a different network")]
fn forward_refuses_parameters_of_another_network_with_the_same_message() {
    let Recorded { plan, .. } = recorded();
    let Recorded { network, .. } = recorded();
    plan.forward(
        &network.parameters(),
        std::iter::empty::<(Symbol, Tensor<f64>)>(),
    );
}

#[test]
fn plans_of_one_structure_accept_each_others_sources() {
    let (first_network, first_plan) = affine();
    let (_, second_plan) = affine();
    assert_eq!(first_plan.fingerprint(), second_plan.fingerprint());
    let sources = first_plan.sources(&first_network.parameters());
    assert_eq!(
        sources.of(second_plan.fingerprint()),
        &[1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5]
    );
}

/// Returns the `(node, start, len)` triples of `spans`.
fn triples(spans: &[Span]) -> Vec<(usize, usize, usize)> {
    spans
        .iter()
        .map(|span| (span.node, span.start, span.len))
        .collect()
}

#[test]
fn selection_leaves_pack_their_rows_in_schedule_order() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new(
        [4, 2],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ));
    let three = tape.leaf(Tensor::selection([2, 0, 1], 4, 1.0));
    let one = tape.leaf(Tensor::selection([3], 4, 1.0));
    let first = table.gather(three).symbol();
    let second = table.gather(one).symbol();
    let network = tape.into_network();
    let plan = network.entry([first, second]).lower(Numerics::Fast);
    assert_eq!(triples(&plan.selection_spans()), [(1, 0, 3), (2, 3, 1)]);
    assert_eq!(triples(&plan.source_spans()), [(0, 0, 8)]);
    let sources = plan.sources(&network.parameters());
    assert_eq!(sources.indices(plan.fingerprint()), &[2, 0, 1, 3]);
    assert_eq!(
        sources.of(plan.fingerprint()),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
}

#[test]
fn a_leaf_read_for_its_elements_as_well_packs_into_both_blocks() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new(
        [4, 2],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ));
    let looked_up = tape.leaf(Tensor::selection([1, 2], 4, 1.0));
    let both = tape.leaf(Tensor::selection([3, 0], 4, 1.0));
    let dense = tape.leaf(Tensor::new([2, 4], [9.0; 8]));
    let first = table.gather(looked_up).symbol();
    let second = table.gather(both).symbol();
    let sum = (both + dense).symbol();
    let network = tape.into_network();
    let plan = network.entry([first, second, sum]).lower(Numerics::Fast);
    assert_eq!(
        triples(&plan.source_spans()),
        [(0, 0, 8), (2, 8, 8), (3, 16, 8)]
    );
    assert_eq!(triples(&plan.selection_spans()), [(1, 0, 2), (2, 2, 2)]);
    let sources = plan.sources(&network.parameters());
    assert_eq!(sources.indices(plan.fingerprint()), &[1, 2, 3, 0]);
    let mut expected = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    // The one-hot rows of the selection `[3, 0]` over four entries.
    expected.extend([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    expected.extend([9.0; 8]);
    assert_eq!(sources.of(plan.fingerprint()), expected.as_slice());
}

#[test]
fn an_input_selection_packs_nothing() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 2], [0.0; 8]));
    let selection = tape.input(Tensor::selection([1, 3], 4, 1.0));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    assert!(plan.selection_spans().is_empty());
    let sources = plan.sources(&network.parameters());
    assert!(sources.indices(plan.fingerprint()).is_empty());
}

#[test]
fn a_plan_without_selections_packs_an_empty_index_block() {
    let Recorded { network, plan } = recorded();
    assert!(plan.selection_spans().is_empty());
    let sources = plan.sources(&network.parameters());
    assert!(sources.indices(plan.fingerprint()).is_empty());
}

#[test]
#[should_panic(expected = "emit it again from the current plan")]
fn the_index_block_refuses_another_fingerprint() {
    let Recorded { network, plan } = recorded();
    let sources = plan.sources(&network.parameters());
    sources.indices(Fingerprint::new(plan.fingerprint().bits() ^ 1));
}

#[test]
#[should_panic(expected = "gather requires a selection tensor built with `Tensor::selection`")]
fn packing_refuses_a_dense_leaf_read_as_a_selection() {
    let tape: Tape<f64> = Tape::new();
    let table = tape.parameter(Tensor::new([4, 2], [0.0; 8]));
    let selection = tape.leaf(Tensor::new(
        [2, 4],
        [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ));
    let root = table.gather(selection).symbol();
    let network = tape.into_network();
    let plan = network.entry([root]).lower(Numerics::Fast);
    plan.sources(&network.parameters());
}
