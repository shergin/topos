use super::super::coverage::Dispatch;
use super::{Backend, Formula, Precision};

#[test]
fn all_lists_every_formula() {
    assert_eq!(
        Formula::ALL,
        &[
            Formula::Gemm,
            Formula::Map,
            Formula::WindowProduct,
            Formula::ReduceWindow,
            Formula::BatchNormTraining,
            Formula::BatchNormInference
        ]
    );
    assert_eq!(Precision::ALL, &[Precision::F32, Precision::F64]);
}

#[test]
fn chains_declare_the_measured_orders() {
    // The order pins: each chain is a measured decision, so a change
    // here must arrive with a new measurement, not as a side effect.
    assert_eq!(
        Formula::Gemm.chain(Precision::F32),
        &[
            Backend::Accelerate,
            Backend::Metal,
            Backend::Cuda,
            Backend::Simd
        ]
    );
    assert_eq!(
        Formula::Gemm.chain(Precision::F64),
        &[Backend::Accelerate, Backend::Cuda, Backend::Simd]
    );
    // The vector rung ends both map chains: it serves any length, so
    // it stands behind every thresholded hardware rung.
    assert_eq!(
        Formula::Map.chain(Precision::F32),
        &[Backend::Metal, Backend::Accelerate, Backend::Vector]
    );
    assert_eq!(
        Formula::Map.chain(Precision::F64),
        &[Backend::Accelerate, Backend::Vector]
    );
    // The first composed formula with a task face: vDSP takes the
    // whole normalization at either precision.
    for precision in Precision::ALL {
        assert_eq!(
            Formula::BatchNormTraining.chain(*precision),
            &[Backend::Accelerate]
        );
    }
}

#[test]
fn the_vector_rung_ends_both_map_chains() {
    // It has no threshold, so anything behind it would never be
    // offered a buffer: it must be last, at both precisions.
    assert!(Backend::ALL.contains(&Backend::Vector));
    for precision in Precision::ALL {
        let chain = Formula::Map.chain(*precision);
        assert_eq!(chain.last(), Some(&Backend::Vector), "{precision:?}");
        assert_eq!(
            chain
                .iter()
                .filter(|&&backend| backend == Backend::Vector)
                .count(),
            1
        );
    }
    for formula in Formula::ALL {
        if *formula == Formula::Map {
            continue;
        }
        for precision in Precision::ALL {
            assert!(!formula.chain(*precision).contains(&Backend::Vector));
        }
    }
}

#[test]
fn faceless_formulas_have_no_offer_chain() {
    // Their kernels are elected, never offered buffers — until one
    // earns a task face.
    for formula in [
        Formula::WindowProduct,
        Formula::ReduceWindow,
        Formula::BatchNormInference,
    ] {
        for precision in Precision::ALL {
            assert!(formula.chain(*precision).is_empty());
        }
    }
}

#[test]
fn chains_agree_with_the_coverage_matrix() {
    // Membership is not free-standing data: a backend appears in a
    // formula's chain exactly when it is offer-dispatched and its
    // coverage cell admits the precision. Order is the chains' only
    // own contribution.
    for formula in Formula::ALL {
        for precision in Precision::ALL {
            let chain = formula.chain(*precision);
            for backend in Backend::ALL {
                let in_chain = chain.contains(backend);
                let offered_server =
                    backend.dispatch() == Dispatch::Offered && backend.serves(*formula, *precision);
                assert_eq!(
                    in_chain, offered_server,
                    "{backend:?} vs the {formula:?}/{precision:?} chain"
                );
            }
            for (index, backend) in chain.iter().enumerate() {
                assert!(
                    !chain[..index].contains(backend),
                    "{backend:?} appears twice in the {formula:?}/{precision:?} chain"
                );
            }
        }
    }
}
