use super::Fingerprint;
use crate::{Element, Entry, Numerics, Plan, Symbol, Tape, Tensor};

/// Lowers the forward plan of the single root `build` records on a
/// fresh `f64` tape.
fn plan_of(build: impl FnOnce(&Tape<f64>) -> Symbol) -> Plan<f64> {
    let tape: Tape<f64> = Tape::new();
    let root = build(&tape);
    let network = tape.into_network();
    network.compile(Entry::roots([root]), Numerics::Fast)
}

/// Returns the fingerprint of the forward plan of the single root
/// `build` records on a fresh `f64` tape.
fn fingerprint_of(build: impl FnOnce(&Tape<f64>) -> Symbol) -> Fingerprint {
    plan_of(build).fingerprint()
}

/// Records the golden network: an input, a parameter, a constant leaf,
/// a dense leaf, parameterized ops, and a matmul, with two unrelated
/// expressions interleaved so tape indices and schedule ranks differ.
fn golden(tape: &Tape<f64>) -> Symbol {
    let input = tape.input(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let _unrelated = (input * input).sin();
    let weight = tape.parameter(Tensor::new([3, 2], [0.5, -0.5, 1.5, -1.5, 2.5, -2.5]));
    let _also_unrelated = weight.sum();
    let bias = tape.leaf(Tensor::filled([2], 0.5));
    let scale = tape.leaf(Tensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]));
    let summed = input.matmul(weight).sum_along(0) + bias;
    let spread = summed.broadcast_along_like(0, scale);
    (spread * scale).narrow(1, 0, 1).tanh().symbol()
}

/// Records the structural baseline the one-change-at-a-time tests
/// perturb: `tanh(sum_along(a - b, 0))` over two `[2, 3]` leaves.
fn baseline(tape: &Tape<f64>) -> Symbol {
    let left = tape.leaf(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let right = tape.parameter(Tensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
    (left - right).sum_along(0).tanh().symbol()
}

/// Lowers the same small network over any element type.
fn generic_plan<E: Element>() -> Plan<E> {
    let tape: Tape<E> = Tape::new();
    let input = tape.input(Tensor::new(
        [2, 2],
        [E::one(), E::zero(), E::zero(), E::one()],
    ));
    let weight = tape.parameter(Tensor::new([2, 2], vec![E::from_count(2); 4]));
    let bias = tape.leaf(Tensor::filled([2], E::one()));
    let root = (input.matmul(weight).sum_along(1) + bias).tanh().symbol();
    let network = tape.into_network();
    network.compile(Entry::roots([root]), Numerics::Fast)
}

#[test]
fn fnv1a_matches_the_published_test_vectors() {
    assert_eq!(Fingerprint::of("").bits(), 0xcbf2_9ce4_8422_2325);
    assert_eq!(Fingerprint::of("a").bits(), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(Fingerprint::of("foobar").bits(), 0x8594_4171_f739_67e8);
}

#[test]
fn the_canonical_text_of_a_small_plan_is_pinned() {
    let plan = plan_of(golden);
    // Operands are schedule ranks: the matmul reads the parameter as
    // rank 1, although its tape index is 3.
    let expected = "\
topos plan 1
Input [2, 3]
Parameter [3, 2]
Leaf constant [2]
Leaf buffer [2, 2]
MatMul 0 1 [2, 2]
SumAlong 4 axis=0 [2]
Add 5 2 [2]
BroadcastAlong 6 axis=0 extent=2 [2, 2]
Mul 7 3 [2, 2]
Narrow 8 axis=1 start=0 len=1 [2, 1]
Tanh 9 [2, 1]
results 10";
    assert_eq!(plan.canonical_text(), expected);

    // A change here invalidates every previously emitted artifact: a
    // format change must come with a new header line.
    assert_eq!(plan.fingerprint(), Fingerprint::new(0x8e43_58be_d48d_b8ec));
}

#[test]
fn the_same_builder_on_two_tapes_agrees() {
    assert_eq!(fingerprint_of(golden), fingerprint_of(golden));
}

#[test]
fn unrelated_recording_on_the_same_tape_leaves_the_fingerprint_alone() {
    let reference = fingerprint_of(baseline);

    let before = fingerprint_of(|tape| {
        let stray = tape.leaf(Tensor::new([4], [1.0, 2.0, 3.0, 4.0]));
        let _ignored = stray.exp().sum();
        baseline(tape)
    });
    let between = fingerprint_of(|tape| {
        let left = tape.leaf(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let _ignored = (left * left).sum();
        let right = tape.parameter(Tensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
        let difference = left - right;
        let _also_ignored = difference.sin();
        difference.sum_along(0).tanh().symbol()
    });
    let after = fingerprint_of(|tape| {
        let root = baseline(tape);
        let stray = tape.parameter(Tensor::new([2], [1.0, 2.0]));
        let _ignored = stray.cos();
        root
    });

    assert_eq!(before, reference);
    assert_eq!(between, reference);
    assert_eq!(after, reference);
}

#[test]
fn payloads_do_not_enter_the_fingerprint() {
    let record = |parameter: [f64; 2], input: [f64; 2], constant: f64, dense: [f64; 2]| {
        fingerprint_of(move |tape| {
            let weight = tape.parameter(Tensor::new([2], parameter));
            let feature = tape.input(Tensor::new([2], input));
            let offset = tape.leaf(Tensor::filled([2], constant));
            let scale = tape.leaf(Tensor::new([2], dense));
            ((weight * feature + offset) * scale).sum().symbol()
        })
    };
    let reference = record([1.0, 2.0], [3.0, 4.0], 0.5, [5.0, 6.0]);

    assert_eq!(record([-1.0, 7.0], [3.0, 4.0], 0.5, [5.0, 6.0]), reference);
    assert_eq!(record([1.0, 2.0], [0.0, -9.0], 0.5, [5.0, 6.0]), reference);
    assert_eq!(record([1.0, 2.0], [3.0, 4.0], -2.0, [5.0, 6.0]), reference);
    assert_eq!(record([1.0, 2.0], [3.0, 4.0], 0.5, [0.25, 8.0]), reference);
}

#[test]
fn leaf_storage_enters_the_fingerprint() {
    let constant = fingerprint_of(|tape| tape.leaf(Tensor::filled([2, 2], 1.0)).tanh().symbol());
    let dense = fingerprint_of(|tape| {
        tape.leaf(Tensor::new([2, 2], [1.0, 1.0, 1.0, 1.0]))
            .tanh()
            .symbol()
    });
    assert_ne!(constant, dense);
}

#[test]
fn the_element_type_does_not_enter_the_fingerprint() {
    assert_eq!(
        generic_plan::<f32>().fingerprint(),
        generic_plan::<f64>().fingerprint()
    );
}

#[test]
fn a_different_opcode_changes_the_fingerprint() {
    let added = fingerprint_of(|tape| {
        let left = tape.leaf(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let right = tape.parameter(Tensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
        (left + right).sum_along(0).tanh().symbol()
    });
    assert_ne!(added, fingerprint_of(baseline));
}

#[test]
fn swapped_operands_change_the_fingerprint() {
    let swapped = fingerprint_of(|tape| {
        let left = tape.leaf(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let right = tape.parameter(Tensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
        (right - left).sum_along(0).tanh().symbol()
    });
    assert_ne!(swapped, fingerprint_of(baseline));
}

#[test]
fn a_different_shape_changes_the_fingerprint() {
    let reshaped = fingerprint_of(|tape| {
        let left = tape.leaf(Tensor::new([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let right = tape.parameter(Tensor::new([3, 2], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
        (left - right).sum_along(0).tanh().symbol()
    });
    assert_ne!(reshaped, fingerprint_of(baseline));
}

#[test]
fn a_different_op_parameter_changes_the_fingerprint() {
    let other_axis = fingerprint_of(|tape| {
        let left = tape.leaf(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let right = tape.parameter(Tensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
        (left - right).sum_along(1).tanh().symbol()
    });
    assert_ne!(other_axis, fingerprint_of(baseline));

    let narrow_at = |start: usize| {
        fingerprint_of(move |tape| {
            let source = tape.leaf(Tensor::new([4], [1.0, 2.0, 3.0, 4.0]));
            source.narrow(0, start, 2).symbol()
        })
    };
    assert_ne!(narrow_at(0), narrow_at(1));
}

#[test]
fn a_different_map_operation_changes_the_fingerprint() {
    let sine = fingerprint_of(|tape| {
        let left = tape.leaf(Tensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let right = tape.parameter(Tensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]));
        (left - right).sum_along(0).sin().symbol()
    });
    assert_ne!(sine, fingerprint_of(baseline));
}

#[test]
fn results_enter_in_declared_order_with_first_occurrences_kept() {
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(Tensor::new([2], [1.0, 2.0]));
    let interior = weight * weight;
    let first = interior.sum().symbol();
    let second = interior.tanh().symbol();
    let interior = interior.symbol();
    let network = tape.into_network();

    let forward = network
        .entry([first, second])
        .lower(Numerics::Fast)
        .fingerprint();
    let reversed = network
        .entry([second, first])
        .lower(Numerics::Fast)
        .fingerprint();
    let observed = network
        .entry([first, second])
        .observe([interior])
        .lower(Numerics::Fast)
        .fingerprint();
    let repeated = network
        .entry([first, second, first])
        .lower(Numerics::Fast)
        .fingerprint();

    assert_ne!(forward, reversed);
    assert_ne!(forward, observed);
    assert_eq!(forward, repeated);
}

#[test]
fn postures_do_not_enter_the_fingerprint() {
    let tape: Tape<f64> = Tape::new();
    let weight = tape.parameter(Tensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]));
    let input = tape.input(Tensor::new([2, 2], [0.5, -0.5, 1.5, -1.5]));
    let loss = input.matmul(weight).tanh().sum().symbol();
    let network = tape.into_network();

    let reference = network.entry([loss]).lower(Numerics::Fast).fingerprint();
    let backward = network
        .entry([loss])
        .backward()
        .lower(Numerics::Fast)
        .fingerprint();
    let exact = network.entry([loss]).lower(Numerics::Exact).fingerprint();
    let portable = network
        .entry([loss])
        .lower(Numerics::Portable)
        .fingerprint();
    let fast = network.entry([loss]).lower(Numerics::Fast).fingerprint();

    assert_eq!(backward, reference);
    assert_eq!(exact, reference);
    assert_eq!(portable, reference);
    assert_eq!(fast, reference);
}

#[test]
fn bits_round_trip_and_display_as_sixteen_hex_digits() {
    const STATED: Fingerprint = Fingerprint::new(0xabc);
    assert_eq!(STATED.bits(), 0xabc);
    assert_eq!(
        Fingerprint::new(0x8e43_58be_d48d_b8ec).bits(),
        0x8e43_58be_d48d_b8ec
    );
    assert_eq!(STATED.to_string(), "0000000000000abc");
    assert_eq!(Fingerprint::new(u64::MAX).to_string(), "ffffffffffffffff");
}
