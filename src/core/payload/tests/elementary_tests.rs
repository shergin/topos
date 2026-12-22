use super::{Elementary, MapOperation, fast};
use crate::Bf16;

/// Returns the variant after `operation` in declaration order, or `None`
/// after the last one.
///
/// The match is exhaustive on purpose: a new `MapOperation` variant
/// does not compile until it is given a place in this walk, so the
/// tests that iterate [`operations`] cannot silently miss it.
fn next(operation: MapOperation) -> Option<MapOperation> {
    match operation {
        MapOperation::Exp => Some(MapOperation::Ln),
        MapOperation::Ln => Some(MapOperation::Sqrt),
        MapOperation::Sqrt => Some(MapOperation::Tanh),
        MapOperation::Tanh => Some(MapOperation::Sin),
        MapOperation::Sin => Some(MapOperation::Cos),
        MapOperation::Cos => Some(MapOperation::Log1p),
        MapOperation::Log1p => Some(MapOperation::Expm1),
        MapOperation::Expm1 => Some(MapOperation::Erf),
        MapOperation::Erf => Some(MapOperation::ErfDerivative),
        MapOperation::ErfDerivative => None,
    }
}

/// Returns every map operation, walking [`next`] from the first.
fn operations() -> Vec<MapOperation> {
    std::iter::successors(Some(MapOperation::Exp), |&operation| next(operation)).collect()
}

/// Returns `operation` applied to `element` by the element's named exact
/// method, spelled out here independently of the crate's own helper.
fn exact<E: Elementary>(element: &E, operation: MapOperation) -> E {
    match operation {
        MapOperation::Exp => element.exp(),
        MapOperation::Ln => element.ln(),
        MapOperation::Sqrt => element.sqrt(),
        MapOperation::Tanh => element.tanh(),
        MapOperation::Sin => element.sin(),
        MapOperation::Cos => element.cos(),
        MapOperation::Log1p => element.log1p(),
        MapOperation::Expm1 => element.expm1(),
        MapOperation::Erf => element.erf(),
        MapOperation::ErfDerivative => element.erf_derivative(),
    }
}

/// Inputs across every operation's domain and beyond it, with the
/// special values: values outside a domain answer not-a-number on both
/// sides, which the bitwise comparison still checks.
const PROBES: [f64; 17] = [
    0.0,
    -0.0,
    1.0e-300,
    0.125,
    0.3,
    0.625,
    1.0,
    -1.0,
    2.5,
    -3.75,
    20.0,
    -40.0,
    700.0,
    -745.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

#[test]
fn the_walk_lists_every_operation_once() {
    let listed = operations();
    assert_eq!(listed.len(), 10);
    for (index, operation) in listed.iter().enumerate() {
        assert!(!listed[..index].contains(operation), "{operation:?}");
    }
}

#[test]
fn fast_f32_takes_the_kernels_for_exp_and_tanh_and_is_exact_elsewhere() {
    for operation in operations() {
        for probe in PROBES {
            let element = probe as f32;
            let actual = element.fast(operation);
            let expected = match operation {
                MapOperation::Exp => fast::exp_f32(element),
                MapOperation::Tanh => fast::tanh_f32(element),
                MapOperation::Ln
                | MapOperation::Sqrt
                | MapOperation::Sin
                | MapOperation::Cos
                | MapOperation::Log1p
                | MapOperation::Expm1
                | MapOperation::Erf
                | MapOperation::ErfDerivative => exact(&element, operation),
            };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{operation:?}({element:e})"
            );
        }
    }
}

#[test]
fn fast_f64_takes_the_kernels_for_exp_and_tanh_and_is_exact_elsewhere() {
    for operation in operations() {
        for element in PROBES {
            let actual = element.fast(operation);
            let expected = match operation {
                MapOperation::Exp => fast::exp_f64(element),
                MapOperation::Tanh => fast::tanh_f64(element),
                MapOperation::Ln
                | MapOperation::Sqrt
                | MapOperation::Sin
                | MapOperation::Cos
                | MapOperation::Log1p
                | MapOperation::Expm1
                | MapOperation::Erf
                | MapOperation::ErfDerivative => exact(&element, operation),
            };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{operation:?}({element:e})"
            );
        }
    }
}

#[test]
fn the_kernels_are_not_the_exact_methods() {
    // The overrides would be invisible if the kernels happened to
    // agree with the reference on the probes; these inputs are where
    // they measurably do not. The trait is named outright: a method
    // call on a concrete float resolves to the standard library's
    // inherent `exp`, which is the platform's, not the reference.
    let cases_f32 = [
        (MapOperation::Exp, 0x3587_fffc_u32),
        (MapOperation::Tanh, 0x3d80_011a),
    ];
    for (operation, bits) in cases_f32 {
        let element = f32::from_bits(bits);
        assert_ne!(
            element.fast(operation).to_bits(),
            exact(&element, operation).to_bits(),
            "{operation:?}({element:e})"
        );
    }
    let cases_f64 = [
        (MapOperation::Exp, 0x3ff0_001f_7510_4d55_u64),
        (MapOperation::Tanh, 0x3fd3_3333_3333_3333),
    ];
    for (operation, bits) in cases_f64 {
        let element = f64::from_bits(bits);
        assert_ne!(
            element.fast(operation).to_bits(),
            exact(&element, operation).to_bits(),
            "{operation:?}({element:e})"
        );
    }
}

#[test]
fn the_default_fast_is_the_exact_method_for_every_operation() {
    // `Bf16` keeps the provided method, so it reads every operation
    // exactly, the kernels' two included.
    for operation in operations() {
        for probe in PROBES {
            let element = Bf16::from(probe);
            assert_eq!(
                element.fast(operation).to_bits(),
                exact(&element, operation).to_bits(),
                "{operation:?}({probe:e})"
            );
        }
    }
}
