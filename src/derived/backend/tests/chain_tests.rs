use crate::{BatchNormTask, Element, GemmTask, MapOperation, Tape, Tensor};

use super::{Backend, Formula, MapTask, Numerics, Precision, Service, admitted, offered};

/// A square extent whose product's `2 * m * n * k` flops reach every
/// backend's gemm threshold (the highest is metal's `1 << 25`,
/// exactly this job's count), so any available chain member accepts.
const GEMM_EXTENT: usize = 256;

/// Enough elements to clear every backend's map gate (the highest is
/// metal's `1 << 19` behind accelerate).
const MAP_LENGTH: usize = 1 << 19;

/// Returns whether any member of the formula's chain is available in
/// this build on this machine.
fn a_member_is_available(formula: Formula, precision: Precision) -> bool {
    formula
        .chain(precision)
        .iter()
        .any(|backend| backend.status().is_ok())
}

#[test]
fn the_chain_accepts_exactly_when_a_member_is_available() {
    // The acceptance gate: the canonical jobs clear every member's
    // cost threshold, so an available member that failed to accept
    // would mean a chain entry with no kernel arm behind it — the
    // one drift the declared data cannot exclude by construction.
    // With no member available (the default build among others), the
    // chain must answer `None`: the seam's fixed point.
    let a32 = vec![0.5_f32; GEMM_EXTENT * GEMM_EXTENT];
    let b32 = a32.clone();
    let task32 = GemmTask::new(
        &a32,
        [GEMM_EXTENT, 1],
        &b32,
        [GEMM_EXTENT, 1],
        GEMM_EXTENT,
        GEMM_EXTENT,
        GEMM_EXTENT,
    );
    assert_eq!(
        offered(&task32, Numerics::Fast).is_some(),
        a_member_is_available(Formula::Gemm, Precision::F32)
    );

    let a64 = vec![0.5_f64; GEMM_EXTENT * GEMM_EXTENT];
    let b64 = a64.clone();
    let task64 = GemmTask::new(
        &a64,
        [GEMM_EXTENT, 1],
        &b64,
        [GEMM_EXTENT, 1],
        GEMM_EXTENT,
        GEMM_EXTENT,
        GEMM_EXTENT,
    );
    assert_eq!(
        offered(&task64, Numerics::Fast).is_some(),
        a_member_is_available(Formula::Gemm, Precision::F64)
    );

    let elements32 = vec![0.5_f32; MAP_LENGTH];
    assert_eq!(
        offered(
            &MapTask::new(MapOperation::Tanh, &elements32),
            Numerics::Fast
        )
        .is_some(),
        a_member_is_available(Formula::Map, Precision::F32)
    );

    let elements64 = vec![0.5_f64; MAP_LENGTH];
    assert_eq!(
        offered(
            &MapTask::new(MapOperation::Tanh, &elements64),
            Numerics::Fast
        )
        .is_some(),
        a_member_is_available(Formula::Map, Precision::F64)
    );

    // The batch-norm canonical: 64 x 64 sits exactly at the vDSP
    // threshold, so any available member accepts.
    let normalize32: Vec<f32> = (0..64 * 64)
        .map(|index| ((index * 7 % 23) as f32 - 11.0) / 4.0)
        .collect();
    let ones32 = vec![1.0_f32; 64];
    assert_eq!(
        offered(
            &BatchNormTask::new(&normalize32, &ones32, &ones32, 1.0e-5_f32, 64, 64),
            Numerics::Fast
        )
        .is_some(),
        a_member_is_available(Formula::BatchNormTraining, Precision::F32)
    );
    let normalize64: Vec<f64> = normalize32.iter().map(|&value| value as f64).collect();
    let ones64 = vec![1.0_f64; 64];
    assert_eq!(
        offered(
            &BatchNormTask::new(&normalize64, &ones64, &ones64, 1.0e-5_f64, 64, 64),
            Numerics::Fast
        )
        .is_some(),
        a_member_is_available(Formula::BatchNormTraining, Precision::F64)
    );
}

#[test]
fn the_exact_posture_admits_no_envelope_kernel() {
    // Every chain member's cell is envelope-fidelity today, so under
    // `Exact` the fidelity rule empties the chain and the reference paths
    // compute — the old decline-by-fiat, now a consequence.
    let a = vec![0.5_f32; GEMM_EXTENT * GEMM_EXTENT];
    let b = a.clone();
    let task = GemmTask::new(
        &a,
        [GEMM_EXTENT, 1],
        &b,
        [GEMM_EXTENT, 1],
        GEMM_EXTENT,
        GEMM_EXTENT,
        GEMM_EXTENT,
    );
    assert_eq!(offered(&task, Numerics::Exact), None);
    let elements = vec![0.5_f32; MAP_LENGTH];
    assert_eq!(
        offered(
            &MapTask::new(MapOperation::Tanh, &elements),
            Numerics::Exact
        ),
        None
    );
}

/// A dense `f32` map operand short enough that no hardware backend's
/// threshold is reached in any build, so only the vector rung can
/// serve it.
fn small_dense() -> Tensor<f32> {
    Tensor::new(
        [6, 8],
        (0..48)
            .map(|index| (index as f32 - 24.0) / 8.0)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn the_fast_posture_serves_a_small_map_on_the_vector_rung() {
    let operand = small_dense();
    let (_, services) = Backend::tallied(|| Numerics::Fast.scope(|| operand.tanh()));
    assert_eq!(
        services,
        vec![Service {
            formula: Formula::Map,
            precision: Precision::F32,
            backend: Some(Backend::Vector),
            count: 1,
        }]
    );
}

#[test]
fn the_exact_posture_computes_a_small_map_on_the_reference_path() {
    let operand = small_dense();
    let (_, services) = Backend::tallied(|| operand.tanh());
    assert_eq!(
        services,
        vec![Service {
            formula: Formula::Map,
            precision: Precision::F32,
            backend: None,
            count: 1,
        }]
    );
}

#[test]
fn admission_is_decided_by_the_posture_argument() {
    assert!(admitted(Backend::Vector, Formula::Map, Numerics::Fast));
    assert!(!admitted(Backend::Vector, Formula::Map, Numerics::Exact));
    assert!(admitted(Backend::Vector, Formula::Map, Numerics::Portable));
    // A formula the vector rung does not cover is never admitted.
    assert!(!admitted(Backend::Vector, Formula::Gemm, Numerics::Fast));
    assert!(!admitted(
        Backend::Vector,
        Formula::Gemm,
        Numerics::Portable
    ));
    assert!(!admitted(Backend::Vector, Formula::Gemm, Numerics::Exact));
}

#[test]
fn the_offer_follows_its_argument_and_not_the_thread() {
    // Each offer runs under the opposite ambient posture, so a chain
    // that consulted the thread would answer the other way.
    let elements = [0.5_f32; 48];
    let task = MapTask::new(MapOperation::Tanh, &elements);
    assert_eq!(Numerics::current(), Numerics::Exact);
    let mapped = offered(&task, Numerics::Fast).expect("the vector rung serves `tanh`");
    assert_eq!(mapped.len(), elements.len());
    assert!(admitted(Backend::Vector, Formula::Map, Numerics::Fast));
    Numerics::Fast.scope(|| {
        assert_eq!(Numerics::current(), Numerics::Fast);
        assert_eq!(offered(&task, Numerics::Exact), None);
        assert!(!admitted(Backend::Vector, Formula::Map, Numerics::Exact));
    });
}

#[test]
fn the_portable_posture_admits_no_hardware_backend() {
    for backend in [
        Backend::Accelerate,
        Backend::Metal,
        Backend::Cuda,
        Backend::Simd,
    ] {
        for &formula in Formula::ALL {
            assert!(
                !admitted(backend, formula, Numerics::Portable),
                "{backend:?} is admitted for {formula:?}"
            );
        }
    }
}

/// Asserts that a `Portable` plan run and direct calls in a `Portable`
/// scope take the vector rung for `exp` and `tanh` and the reference
/// path for a product, at sizes every hardware backend would take.
///
/// The product is `GEMM_EXTENT` square and the maps are `MAP_LENGTH`
/// long, which reach the highest threshold of any backend. Two guards
/// keep the claim from passing for want of size: where hardware is
/// available, the same calls in a `Fast` scope must land on it.
fn assert_portable_takes_no_hardware<E: Element>(precision: Precision, make: impl Fn(f64) -> E) {
    let spread = |length: usize| -> Vec<E> {
        (0..length)
            .map(|index| make((index * 7919 % 1201) as f64 / 400.0 - 1.5))
            .collect()
    };
    let square = Tensor::new(
        [GEMM_EXTENT, GEMM_EXTENT],
        spread(GEMM_EXTENT * GEMM_EXTENT),
    );
    let buffer = Tensor::new([MAP_LENGTH], spread(MAP_LENGTH));
    let row = |formula, backend, count| Service {
        formula,
        precision,
        backend,
        count,
    };
    let expected = [
        row(Formula::Gemm, None, 1),
        row(Formula::Map, Some(Backend::Vector), 2),
    ];

    let operate = || (square.matmul(&square), buffer.exp(), buffer.tanh());
    let (_, services) = Backend::tallied(|| Numerics::Portable.scope(operate));
    assert_eq!(services, expected, "direct calls");

    let tape: Tape<E> = Tape::new();
    let matrix = tape.leaf(square.clone());
    let values = tape.leaf(buffer.clone());
    let roots = [
        matrix.matmul(matrix).symbol(),
        values.exp().symbol(),
        values.tanh().symbol(),
    ];
    let network = tape.into_network();
    let parameters = network.parameters();
    let plan = network.entry(roots).lower(Numerics::Portable);
    // The `Fast` scope around the run would let a backend serve if the
    // run failed to install its own posture.
    let (_, services) = Backend::tallied(|| Numerics::Fast.scope(|| plan.forward(&parameters, [])));
    assert_eq!(services, expected, "a plan run");

    let (_, services) = Backend::tallied(|| Numerics::Fast.scope(operate));
    for formula in [Formula::Gemm, Formula::Map] {
        let hardware = formula
            .chain(precision)
            .iter()
            .any(|&backend| backend != Backend::Vector && backend.status().is_ok());
        let took = services.iter().any(|service| {
            service.formula == formula && !matches!(service.backend, None | Some(Backend::Vector))
        });
        assert_eq!(took, hardware, "{formula:?} under `Fast`: {services:?}");
    }
}

#[test]
fn the_portable_posture_takes_the_vector_kernels_and_no_hardware_in_f32() {
    assert_portable_takes_no_hardware(Precision::F32, |value| value as f32);
}

#[test]
fn the_portable_posture_takes_the_vector_kernels_and_no_hardware_in_f64() {
    assert_portable_takes_no_hardware(Precision::F64, |value| value);
}
