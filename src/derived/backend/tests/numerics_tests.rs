//! Pins the exact posture's bits across builds and platforms.
//!
//! One graph whose product and map exceed the host backends' cost
//! thresholds runs on the two exact roads — `Network::forward`,
//! exact by construction, and an `Exact`-postured plan — and the
//! result bits, folded to one digest per result, are asserted
//! against pinned constants. Every feature build and every platform
//! checks the same numbers, so this is the cross-build spelling of
//! "the interpreter's bits are the truth": a backend serving under
//! `Exact`, or a reference kernel drifting between targets, fails
//! here first. The same graph under a `Portable` plan is pinned the
//! same way, because that posture makes the same promise for its own
//! bits.
//!
//! It also pins the rule for direct tensor calls: outside any scope
//! they compute the reference bits, and `Numerics::scope` licenses an
//! extent of one thread to depart from them. The scope nests, it
//! restores, and it does not reach a spawned thread.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread;

use crate::{
    Backend, Element, Elementary, Formula, MapOperation, Network, Numerics, Symbol, Tape, Tensor,
};

use super::NumericsScope;

/// FNV-1a over every element's bit pattern, in iteration order.
fn digest<E: Element>(tensor: &Tensor<E>, bits: impl Fn(E) -> u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for element in tensor.iter() {
        hash ^= bits(element);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// A deterministic dense payload no backend can shortcut: every
/// element distinct, derived from an integer formula.
fn dense(index: usize, seed: u64) -> f64 {
    let mixed = (index as u64)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed)
        % 2000;
    (mixed as f64 - 1000.0) / 500.0
}

/// Records the graph the pinned digests read, and returns it with the
/// symbols of its product, its `tanh`, its log-softmax, and its loss.
fn pinned_network<E: Element>(make: impl Fn(f64) -> E + Copy) -> (Network<E>, [Symbol; 4]) {
    let tape: Tape<E> = Tape::new();
    let inputs = tape.leaf(Tensor::new(
        [64, 128],
        (0..64 * 128)
            .map(|index| make(dense(index, 1)))
            .collect::<Vec<_>>(),
    ));
    let weights = tape.parameter(Tensor::new(
        [128, 96],
        (0..128 * 96)
            .map(|index| make(dense(index, 2)))
            .collect::<Vec<_>>(),
    ));
    // 2 * 64 * 128 * 96 = 1.57M FLOPs and 6144 map elements: above
    // the host backends' gemm and map thresholds, so under `Fast`
    // these would be served and the digests would depend on the
    // build. Under `Exact` and `Portable` they must not be.
    let product = inputs.matmul(weights);
    let activated = product.tanh();
    let scores = activated.log_softmax(1);
    let loss = (scores * scores).sum();
    let symbols = [
        product.symbol(),
        activated.symbol(),
        scores.symbol(),
        loss.symbol(),
    ];
    (tape.into_network(), symbols)
}

/// The digests of `product`, `activated`, and `loss`, in that order,
/// through `Network::forward` and through an `Exact` plan — both
/// must answer the pinned reference bits.
fn exact_digests<E: Element>(
    make: impl Fn(f64) -> E + Copy,
    bits: impl Fn(E) -> u64 + Copy,
) -> [u64; 3] {
    let (network, [product, activated, _, loss]) = pinned_network(make);
    let parameters = network.parameters();

    let plan = network
        .entry([loss])
        .observe([product, activated])
        .lower(Numerics::Exact);
    // The `Fast` scope around both roads would let a backend serve if
    // either one failed to install its own posture.
    let ((forward, planned), services) = Backend::tallied(|| {
        Numerics::Fast.scope(|| {
            (
                network.forward(&parameters, []),
                plan.forward(&parameters, std::iter::empty()),
            )
        })
    });
    // The tasks reach the chain and nothing serves: the exact roads
    // tally only reference rows, in every build.
    assert!(!services.is_empty());
    for service in &services {
        assert!(
            service.backend.is_none(),
            "an exact road must not be served: {service:?}"
        );
    }

    let symbols = [product, activated, loss];
    let from_forward = symbols.map(|symbol| digest(forward.of(symbol), bits));
    let from_plan = symbols.map(|symbol| digest(planned.of(symbol), bits));
    assert_eq!(
        from_forward, from_plan,
        "the exact plan must answer the whole-spec oracle's bits"
    );
    from_forward
}

#[test]
fn exact_f64_bits_are_identical_in_every_build() {
    // Recorded from the default build on 2026-08-29; every feature
    // build and platform must reproduce them.
    const PINNED: [u64; 3] = [
        0xC993_A366_A773_52C3,
        0xD38A_AD8A_68A7_7E68,
        0x2A18_1A78_1782_88B9,
    ];
    assert_eq!(
        exact_digests::<f64>(|value| value, f64::to_bits),
        PINNED,
        "exact f64 bits drifted from the pinned reference"
    );
}

#[test]
fn exact_f32_bits_are_identical_in_every_build() {
    // Recorded from the default build on 2026-08-29; every feature
    // build and platform must reproduce them.
    const PINNED: [u64; 3] = [
        0xF347_AE30_D86A_C54D,
        0x56F7_2C65_4764_59B5,
        0xC8BD_BCC7_0915_A42C,
    ];
    assert_eq!(
        exact_digests::<f32>(|value| value as f32, |element| u64::from(element.to_bits())),
        PINNED,
        "exact f32 bits drifted from the pinned reference"
    );
}

/// The digests of `product`, `activated`, and `scores`, in that order,
/// through a `Portable` plan, whose product comes from the reference
/// path and whose maps come from the crate's own vector kernels in
/// every build. The loss is left out: its sum rounds the kernels'
/// last-place differences away.
///
/// The callers scale the payload down, so that the products stay where
/// `tanh` is not saturated. The maps must then depart from the
/// reference somewhere, or a digest would pin nothing of the kernels.
fn portable_digests<E: Element>(
    make: impl Fn(f64) -> E + Copy,
    bits: impl Fn(E) -> u64 + Copy,
) -> [u64; 3] {
    let (network, [product, activated, scores, _]) = pinned_network(make);
    let parameters = network.parameters();
    let plan = network
        .entry([scores])
        .observe([product, activated])
        .lower(Numerics::Portable);
    let run = plan.forward(&parameters, []);
    let reference = network.forward(&parameters, []);
    let symbols = [product, activated, scores];
    let digests = symbols.map(|symbol| digest(run.of(symbol), bits));
    let exact = symbols.map(|symbol| digest(reference.of(symbol), bits));
    assert_eq!(digests[0], exact[0], "a product is the reference product");
    assert_ne!(digests[1], exact[1], "`tanh` answered the reference bits");
    assert_ne!(
        digests[2], exact[2],
        "`log_softmax` answered the reference bits"
    );
    digests
}

#[test]
fn portable_f64_bits_are_identical_in_every_build() {
    // Recorded from the default build on 2026-12-23; every feature
    // build and platform must reproduce them.
    const PINNED: [u64; 3] = [
        0x4E53_A366_A773_52C3,
        0x5805_6CD7_A264_AB85,
        0x4DD8_5E7D_1B50_E822,
    ];
    assert_eq!(
        portable_digests::<f64>(|value| value / 8.0, f64::to_bits),
        PINNED,
        "portable f64 bits drifted from the pinned run"
    );
}

#[test]
fn portable_f32_bits_are_identical_in_every_build() {
    // Recorded from the default build on 2026-12-23; every feature
    // build and platform must reproduce them.
    const PINNED: [u64; 3] = [
        0x33E3_6FA0_7A6A_C54D,
        0x61FE_0588_047C_CB5B,
        0xEC82_322C_7652_465E,
    ];
    assert_eq!(
        portable_digests::<f32>(
            |value| (value / 8.0) as f32,
            |element| u64::from(element.to_bits())
        ),
        PINNED,
        "portable f32 bits drifted from the pinned run"
    );
}

/// Asserts that a `Portable` and a `Fast` plan of a model with `tanh`
/// and `exp` compute the same bits, forward and backward, and that an
/// `Exact` plan does not, so the kernels are really in play.
#[cfg(not(any(
    feature = "accelerate",
    feature = "metal",
    feature = "simd",
    feature = "cuda"
)))]
fn assert_portable_is_fast<E: Element>(
    make: impl Fn(f64) -> E + Copy,
    bits: impl Fn(E) -> u64 + Copy,
) {
    let tape: Tape<E> = Tape::new();
    let values = |rows: usize, columns: usize, seed| {
        let elements: Vec<E> = (0..rows * columns)
            .map(|index| make(dense(index, seed)))
            .collect();
        Tensor::new([rows, columns], elements)
    };
    let inputs = tape.leaf(values(64, 32, 1));
    let weights = tape.parameter(values(32, 48, 2));
    let hidden = inputs.matmul(weights).tanh();
    let grown = hidden.exp();
    let loss = grown.log_softmax(1).sum();
    let weights = weights.symbol();
    let [hidden, grown, loss] = [hidden.symbol(), grown.symbol(), loss.symbol()];
    let network = tape.into_network();
    let parameters = network.parameters();

    let answers = |numerics| {
        let plan = network
            .entry([loss])
            .observe([hidden, grown])
            .backward()
            .lower(numerics);
        let run = plan.forward(&parameters, []);
        let gradients = run.backward(loss).parameters(&parameters);
        [
            run.of(hidden),
            run.of(grown),
            run.of(loss),
            gradients.of(weights),
        ]
        .map(|tensor| tensor.iter().map(bits).collect::<Vec<u64>>())
    };
    let portable = answers(Numerics::Portable);
    assert_eq!(portable, answers(Numerics::Fast));
    assert_ne!(portable, answers(Numerics::Exact));
}

#[cfg(not(any(
    feature = "accelerate",
    feature = "metal",
    feature = "simd",
    feature = "cuda"
)))]
#[test]
fn portable_and_fast_agree_where_no_hardware_backend_is_compiled() {
    assert_portable_is_fast::<f64>(|value| value, f64::to_bits);
    assert_portable_is_fast::<f32>(|value| value as f32, |element| u64::from(element.to_bits()));
}

#[test]
fn the_scope_nests_and_restores() {
    assert_eq!(Numerics::current(), Numerics::Exact);
    {
        let _scope = NumericsScope::enter(Numerics::Fast);
        assert_eq!(Numerics::current(), Numerics::Fast);
        // A nested `Exact` scope takes over, and dropping it restores
        // the enclosing `Fast`.
        {
            let _inner = NumericsScope::enter(Numerics::Exact);
            assert_eq!(Numerics::current(), Numerics::Exact);
        }
        assert_eq!(Numerics::current(), Numerics::Fast);
    }
    assert_eq!(Numerics::current(), Numerics::Exact);
}

/// The length of [`operand`]: enough for the vector kernels, which
/// serve any length, and above the `accelerate` map threshold.
const OPERAND_LENGTH: usize = 4096;

/// A dense `f32` map operand over `[-2, 2)`.
fn operand() -> Tensor<f32> {
    Tensor::new(
        [OPERAND_LENGTH],
        (0..OPERAND_LENGTH)
            .map(|index| dense(index, 5) as f32)
            .collect::<Vec<_>>(),
    )
}

/// The bit patterns of a tensor's elements.
fn bits(tensor: &Tensor<f32>) -> Vec<u32> {
    tensor.iter().map(|element| element.to_bits()).collect()
}

/// The bit patterns of `method` applied to each element of `operand`,
/// one element at a time: the reference a map is compared to.
fn elementwise(operand: &Tensor<f32>, method: impl Fn(&f32) -> f32) -> Vec<u32> {
    operand
        .iter()
        .map(|element| method(&element).to_bits())
        .collect()
}

#[test]
fn a_direct_map_outside_any_scope_computes_the_reference() {
    let operand = operand();
    let ((tanh, exp), services) = Backend::tallied(|| (operand.tanh(), operand.exp()));

    // The trait is named outright: a method call on a concrete float
    // resolves to the platform's inherent method, not the reference.
    assert_eq!(bits(&tanh), elementwise(&operand, Elementary::tanh));
    assert_eq!(bits(&exp), elementwise(&operand, Elementary::exp));
    assert!(!services.is_empty());
    for service in &services {
        assert_eq!(service.backend, None, "{service:?}");
    }
}

#[test]
fn a_direct_map_inside_a_portable_scope_takes_the_vector_kernel() {
    let operand = operand();
    let (mapped, services) = Backend::tallied(|| Numerics::Portable.scope(|| operand.tanh()));
    assert_eq!(
        bits(&mapped),
        elementwise(&operand, |element| element.fast(MapOperation::Tanh))
    );
    assert!(!services.is_empty());
    for service in &services {
        assert_eq!(service.backend, Some(Backend::Vector), "{service:?}");
    }
}

#[test]
fn a_direct_map_inside_a_fast_scope_is_served() {
    let operand = operand();
    for map in [Tensor::<f32>::tanh, Tensor::<f32>::exp] {
        let (_, services) = Backend::tallied(|| Numerics::Fast.scope(|| map(&operand)));
        assert!(
            services
                .iter()
                .any(|service| service.formula == Formula::Map && service.backend.is_some()),
            "{services:?}"
        );
    }
}

#[test]
fn an_exact_scope_pins_the_reference_inside_a_fast_scope() {
    let operand = operand();
    let reference = elementwise(&operand, Elementary::tanh);
    Numerics::Fast.scope(|| {
        let (pinned, services) = Backend::tallied(|| Numerics::Exact.scope(|| operand.tanh()));
        assert_eq!(bits(&pinned), reference);
        assert!(!services.is_empty());
        assert!(services.iter().all(|service| service.backend.is_none()));

        // The outer posture is back: the same call is served again.
        assert_eq!(Numerics::current(), Numerics::Fast);
        let (_, services) = Backend::tallied(|| operand.tanh());
        assert!(services.iter().any(|service| service.backend.is_some()));
    });
    assert_eq!(Numerics::current(), Numerics::Exact);
}

#[test]
fn a_thread_spawned_inside_a_fast_scope_starts_exact() {
    // A scope that fails to reach some code must cost speed and never
    // correctness, so a spawned thread does not inherit the license.
    let operand = operand();
    let reference = elementwise(&operand, Elementary::tanh);
    let (posture, answered) = Numerics::Fast.scope(|| {
        thread::scope(|threads| {
            threads
                .spawn(|| (Numerics::current(), bits(&operand.tanh())))
                .join()
                .expect("the worker finishes")
        })
    });
    assert_eq!(posture, Numerics::Exact);
    assert_eq!(answered, reference);
}

#[test]
fn the_scope_restores_the_posture_when_its_body_panics() {
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        Numerics::Fast.scope(|| panic!("the body fails"))
    }));
    assert!(unwound.is_err());
    assert_eq!(Numerics::current(), Numerics::Exact);

    // Inside an outer scope, the outer posture comes back.
    Numerics::Fast.scope(|| {
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            Numerics::Exact.scope(|| panic!("the body fails"))
        }));
        assert!(unwound.is_err());
        assert_eq!(Numerics::current(), Numerics::Fast);
    });
}
