use crate::{
    Backend, Coverage, Dispatch, Elementary, Fidelity, Formula, MapOperation, Numerics, Precision,
};

use super::map;

/// The buffer lengths every served map is checked at: one element, an
/// odd few, a vector multiple, and a length with a remainder.
const LENGTHS: [usize; 4] = [1, 3, 64, 1000];

/// Returns `length` deterministic `f64` values spread over `[-6, 6]`,
/// with the signed zeros among them.
fn spread(length: usize) -> Vec<f64> {
    (0..length)
        .map(|index| match index % 11 {
            3 => 0.0,
            7 => -0.0,
            _ => ((index * 7919 % 1201) as f64 - 600.0) / 100.0,
        })
        .collect()
}

/// Returns whether the vector backend serves `operation`, by an
/// exhaustive match, so a new operation must be classified here.
fn served(operation: MapOperation) -> bool {
    match operation {
        MapOperation::Exp | MapOperation::Tanh => true,
        MapOperation::Ln
        | MapOperation::Sqrt
        | MapOperation::Sin
        | MapOperation::Cos
        | MapOperation::Log1p
        | MapOperation::Expm1
        | MapOperation::Erf
        | MapOperation::ErfDerivative => false,
    }
}

/// Every map operation, each of which [`served`] classifies.
const OPERATIONS: [MapOperation; 10] = [
    MapOperation::Exp,
    MapOperation::Ln,
    MapOperation::Sqrt,
    MapOperation::Tanh,
    MapOperation::Sin,
    MapOperation::Cos,
    MapOperation::Log1p,
    MapOperation::Expm1,
    MapOperation::Erf,
    MapOperation::ErfDerivative,
];

#[test]
fn exp_and_tanh_map_through_the_elements_fast_reading() {
    for operation in [MapOperation::Exp, MapOperation::Tanh] {
        for length in LENGTHS {
            let elements = spread(length);
            let mapped = map(operation, &elements).expect("the vector backend serves");
            assert_eq!(mapped.len(), length);
            for (output, input) in mapped.iter().zip(&elements) {
                assert_eq!(
                    output.to_bits(),
                    input.fast(operation).to_bits(),
                    "{operation:?}({input:e})"
                );
            }

            let elements: Vec<f32> = elements.iter().map(|&value| value as f32).collect();
            let mapped = map(operation, &elements).expect("the vector backend serves");
            assert_eq!(mapped.len(), length);
            for (output, input) in mapped.iter().zip(&elements) {
                assert_eq!(
                    output.to_bits(),
                    input.fast(operation).to_bits(),
                    "{operation:?}({input:e})"
                );
            }
        }
    }
}

#[test]
fn every_other_operation_declines() {
    for operation in OPERATIONS {
        if served(operation) {
            continue;
        }
        for length in LENGTHS {
            let elements = spread(length);
            assert_eq!(map(operation, &elements), None, "{operation:?}");
            let elements: Vec<f32> = elements.iter().map(|&value| value as f32).collect();
            assert_eq!(map(operation, &elements), None, "{operation:?}");
        }
    }
}

#[test]
fn the_operation_list_is_complete() {
    // `served` is exhaustive; this pins that `OPERATIONS` lists each
    // variant once, so the two together cover every operation.
    for (index, operation) in OPERATIONS.iter().enumerate() {
        assert!(!OPERATIONS[..index].contains(operation), "{operation:?}");
    }
    assert_eq!(
        OPERATIONS
            .iter()
            .filter(|&&operation| served(operation))
            .count(),
        2
    );
}

#[test]
fn the_manifest_serves_portable_maps_and_nothing_else() {
    for formula in Formula::ALL {
        let coverage = Backend::Vector.coverage(*formula);
        match formula {
            Formula::Map => assert_eq!(
                coverage,
                Coverage::Serves {
                    fidelity: Fidelity::Portable,
                    precisions: Precision::ALL,
                }
            ),
            Formula::Gemm
            | Formula::WindowProduct
            | Formula::ReduceWindow
            | Formula::BatchNormTraining
            | Formula::BatchNormInference => assert_eq!(coverage, Coverage::Absent, "{formula:?}"),
        }
    }
    for precision in Precision::ALL {
        assert!(Backend::Vector.serves(Formula::Map, *precision));
    }
    let maps = Backend::Vector.coverage(Formula::Map);
    assert!(!maps.meets(Numerics::Exact));
    assert!(maps.meets(Numerics::Portable));
    assert!(maps.meets(Numerics::Fast));
}

#[test]
fn the_backend_is_always_compiled_offered_and_ready() {
    assert!(Backend::Vector.compiled());
    assert_eq!(Backend::Vector.status(), Ok(()));
    assert_eq!(Backend::Vector.dispatch(), Dispatch::Offered);
}
