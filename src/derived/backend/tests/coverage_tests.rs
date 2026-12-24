use crate::{Backend, Coverage, Dispatch, Fidelity, Formula, Numerics, Precision};

#[test]
fn the_matrix_pins_every_hardware_row() {
    // Accelerate is the one hardware implementer with kernels for
    // both leaf formulas and the batch-norm task, at both
    // precisions.
    for precision in Precision::ALL {
        assert!(Backend::Accelerate.serves(Formula::Gemm, *precision));
        assert!(Backend::Accelerate.serves(Formula::Map, *precision));
        assert!(Backend::Accelerate.serves(Formula::BatchNormTraining, *precision));
        assert!(
            !Backend::Accelerate
                .coverage(Formula::BatchNormTraining)
                .meets(Numerics::Exact)
        );
    }
    // Metal has no `f64` at all.
    assert!(Backend::Metal.serves(Formula::Gemm, Precision::F32));
    assert!(Backend::Metal.serves(Formula::Map, Precision::F32));
    assert!(!Backend::Metal.serves(Formula::Gemm, Precision::F64));
    assert!(!Backend::Metal.serves(Formula::Map, Precision::F64));
    // The gemm-only rungs.
    for backend in [Backend::Cuda, Backend::Simd] {
        for precision in Precision::ALL {
            assert!(backend.serves(Formula::Gemm, *precision));
            assert!(!backend.serves(Formula::Map, *precision));
        }
    }
    // No other hardware implementer serves a composed formula, and
    // nobody but the translation column serves the raise-only ones.
    for backend in [
        Backend::Accelerate,
        Backend::Metal,
        Backend::Cuda,
        Backend::Simd,
    ] {
        for formula in [
            Formula::WindowProduct,
            Formula::ReduceWindow,
            Formula::BatchNormInference,
        ] {
            assert_eq!(backend.coverage(formula), Coverage::Absent);
        }
    }
    for backend in [Backend::Metal, Backend::Cuda, Backend::Simd] {
        assert_eq!(
            backend.coverage(Formula::BatchNormTraining),
            Coverage::Absent
        );
    }
}

#[test]
fn the_vector_row_is_the_map_cell_alone() {
    // The crate's own kernels approximate, so the map cell is the
    // envelope at both precisions; every other cell is absent.
    for formula in Formula::ALL {
        let cell = Backend::Vector.coverage(*formula);
        if *formula == Formula::Map {
            assert_eq!(
                cell,
                Coverage::Serves {
                    fidelity: Fidelity::Envelope,
                    precisions: Precision::ALL,
                }
            );
            assert!(cell.meets(Numerics::Fast));
            assert!(!cell.meets(Numerics::Exact));
        } else {
            assert_eq!(cell, Coverage::Absent, "{formula:?}");
        }
    }
}

#[test]
fn fused_cells_name_how_they_honor_a_bit_identity_demand() {
    // The reduce-window walk answers the reference bits outright in
    // every build — the one absolute cell. The window product and
    // the batch-norm group route their interiors through the chain,
    // so their cells are composed: honored under `Exact` because the
    // interior chain declines along with everything else. All three
    // meet a bit-identity demand.
    assert_eq!(
        Backend::Fused.coverage(Formula::ReduceWindow),
        Coverage::Serves {
            fidelity: Fidelity::BitIdentical,
            precisions: Precision::ALL
        }
    );
    for formula in [Formula::WindowProduct, Formula::BatchNormTraining] {
        assert_eq!(
            Backend::Fused.coverage(formula),
            Coverage::Serves {
                fidelity: Fidelity::Composed,
                precisions: Precision::ALL
            }
        );
    }
    for formula in [
        Formula::WindowProduct,
        Formula::ReduceWindow,
        Formula::BatchNormTraining,
    ] {
        assert!(Backend::Fused.coverage(formula).meets(Numerics::Exact));
    }
    for formula in [Formula::Gemm, Formula::Map, Formula::BatchNormInference] {
        assert_eq!(Backend::Fused.coverage(formula), Coverage::Absent);
    }
}

#[test]
fn the_stablehlo_column_is_total() {
    // Emission's repertoire reads this column; totality here is what
    // keeps every pattern raising on every posture.
    for formula in Formula::ALL {
        let cell = Backend::StableHlo.coverage(*formula);
        assert!(cell.serves(), "{formula:?} does not lower");
        assert!(!cell.meets(Numerics::Exact));
    }
}

#[test]
fn the_fidelity_rule_is_one_comparison() {
    assert!(Fidelity::BitIdentical.meets(Numerics::Exact));
    assert!(Fidelity::BitIdentical.meets(Numerics::Fast));
    // A composed implementation honors `Exact` by composing on the
    // reference paths.
    assert!(Fidelity::Composed.meets(Numerics::Exact));
    assert!(Fidelity::Composed.meets(Numerics::Fast));
    assert!(Fidelity::Envelope.meets(Numerics::Fast));
    assert!(!Fidelity::Envelope.meets(Numerics::Exact));
    // A formula with no kernel meets no posture.
    assert!(!Coverage::Absent.meets(Numerics::Exact));
    assert!(!Coverage::Absent.meets(Numerics::Fast));
}

#[test]
fn dispatch_names_each_execution_context() {
    for backend in [
        Backend::Accelerate,
        Backend::Metal,
        Backend::Cuda,
        Backend::Simd,
        Backend::Vector,
    ] {
        assert_eq!(backend.dispatch(), Dispatch::Offered);
    }
    assert_eq!(Backend::Fused.dispatch(), Dispatch::Elected);
    assert_eq!(Backend::StableHlo.dispatch(), Dispatch::Translated);
}
