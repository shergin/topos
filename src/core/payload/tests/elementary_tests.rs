use std::cell::RefCell;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::{
    BatchNorm, BatchNormTask, Bf16, Differentiable, Element, Formula, GemmTask, MapTask, Network,
    Normalized, Numerics, Precision, Symbol, Tape, Tensor,
};

use super::{Elementary, MapOperation, fast};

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

thread_local! {
    /// The offers a [`Recorder`] hook received on this thread: which
    /// formula, and under which posture.
    static OFFERS: RefCell<Vec<(Formula, Numerics)>> = const { RefCell::new(Vec::new()) };
}

/// An `f64` whose three hooks record the posture they are handed and
/// decline, so every result comes from the built-in paths. It stands
/// for an element written outside the crate, which has no other way
/// to learn the posture.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Recorder(f64);

impl Add for Recorder {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Recorder(self.0 + rhs.0)
    }
}

impl Sub for Recorder {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Recorder(self.0 - rhs.0)
    }
}

impl Mul for Recorder {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Recorder(self.0 * rhs.0)
    }
}

impl Div for Recorder {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Recorder(self.0 / rhs.0)
    }
}

impl Neg for Recorder {
    type Output = Self;
    fn neg(self) -> Self {
        Recorder(-self.0)
    }
}

impl Differentiable for Recorder {
    type Accumulator = Self;

    fn promote(&self) -> Self {
        *self
    }

    fn demote(accumulated: Self) -> Self {
        accumulated
    }

    fn zero() -> Self {
        Recorder(0.0)
    }

    fn one() -> Self {
        Recorder(1.0)
    }

    fn from_count(count: usize) -> Self {
        Recorder(count as f64)
    }

    fn is_count(&self, count: usize) -> bool {
        self.0 == count as f64
    }
}

impl Elementary for Recorder {
    fn exp(&self) -> Self {
        Recorder(Elementary::exp(&self.0))
    }

    fn ln(&self) -> Self {
        Recorder(Elementary::ln(&self.0))
    }

    fn sqrt(&self) -> Self {
        Recorder(Elementary::sqrt(&self.0))
    }

    fn tanh(&self) -> Self {
        Recorder(Elementary::tanh(&self.0))
    }

    fn sin(&self) -> Self {
        Recorder(Elementary::sin(&self.0))
    }

    fn cos(&self) -> Self {
        Recorder(Elementary::cos(&self.0))
    }

    fn log1p(&self) -> Self {
        Recorder(Elementary::log1p(&self.0))
    }

    fn expm1(&self) -> Self {
        Recorder(Elementary::expm1(&self.0))
    }

    fn erf(&self) -> Self {
        Recorder(Elementary::erf(&self.0))
    }

    fn erf_derivative(&self) -> Self {
        Recorder(Elementary::erf_derivative(&self.0))
    }

    fn powf(&self, exponent: Self) -> Self {
        Recorder(Elementary::powf(&self.0, exponent.0))
    }

    fn maximum(&self, other: &Self) -> Self {
        Recorder(Elementary::maximum(&self.0, &other.0))
    }

    fn step(&self, threshold: &Self) -> Self {
        Recorder(Elementary::step(&self.0, &threshold.0))
    }

    fn gemm(_task: &GemmTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>> {
        record(Formula::Gemm, numerics);
        None
    }

    fn map(_task: &MapTask<'_, Self>, numerics: Numerics) -> Option<Vec<Self>> {
        record(Formula::Map, numerics);
        None
    }

    fn batch_norm(_task: &BatchNormTask<'_, Self>, numerics: Numerics) -> Option<Normalized<Self>> {
        record(Formula::BatchNormTraining, numerics);
        None
    }
}

impl Element for Recorder {}

/// Notes one offer on the current thread.
fn record(formula: Formula, numerics: Numerics) {
    OFFERS.with_borrow_mut(|offers| offers.push((formula, numerics)));
}

/// Runs `body` and returns its result with the offers it made.
fn recorded<Output>(body: impl FnOnce() -> Output) -> (Output, Vec<(Formula, Numerics)>) {
    OFFERS.with_borrow_mut(Vec::clear);
    let output = body();
    (output, OFFERS.take())
}

/// Asserts that `offers` reached the hook of every formula in
/// `formulas`, and that every offer carried `numerics`.
fn assert_told(offers: &[(Formula, Numerics)], formulas: &[Formula], numerics: Numerics) {
    for formula in formulas {
        assert!(
            offers.iter().any(|(offered, _)| offered == formula),
            "the {formula:?} hook was not consulted: {offers:?}"
        );
    }
    assert!(
        offers.iter().all(|(_, told)| *told == numerics),
        "every hook must be told {numerics:?}: {offers:?}"
    );
}

/// A dense payload of small distinct values.
fn dense(shape: [usize; 2]) -> Tensor<Recorder> {
    Tensor::new(
        shape,
        (0..shape[0] * shape[1])
            .map(|index| Recorder(index as f64 / 8.0 - 0.25))
            .collect::<Vec<_>>(),
    )
}

/// Records `sum(sin(weights * inputs))`: a product and a map whose
/// derivatives are again a product and a map (`cos`), so the forward
/// and the reverse scan each consult both hooks.
fn recorder_network() -> (Network<Recorder>, Symbol) {
    let tape = Tape::new();
    let weights = tape.parameter(dense([2, 3]));
    let inputs = tape.leaf(dense([3, 2]));
    let loss = weights.matmul(inputs).sin().sum().symbol();
    (tape.into_network(), loss)
}

/// The two hooks the network of [`recorder_network`] consults.
const PRODUCT_AND_MAP: [Formula; 2] = [Formula::Gemm, Formula::Map];

#[test]
fn a_direct_call_tells_the_hooks_the_posture_of_the_thread() {
    let formulas = [Formula::Gemm, Formula::Map, Formula::BatchNormTraining];
    let operate = || {
        dense([2, 3]).matmul(&dense([3, 2])).sin();
        dense([4, 2]).batch_normalized(
            &Tensor::filled([2], Recorder(1.5)),
            &Tensor::filled([2], Recorder(0.5)),
            &Tensor::filled([1], Recorder(1.0e-5)),
        );
    };
    // Outside any scope the thread is at `Exact`.
    let (_, offers) = recorded(operate);
    assert_told(&offers, &formulas, Numerics::Exact);
    for numerics in [Numerics::Portable, Numerics::Fast] {
        let (_, offers) = recorded(|| numerics.scope(operate));
        assert_told(&offers, &formulas, numerics);
    }
}

#[test]
fn the_interpreter_tells_the_hooks_exact_in_both_directions() {
    // Every run sits inside a `Fast` scope, so `Exact` can only come
    // from the runs.
    let (network, loss) = recorder_network();
    let parameters = network.parameters();

    let (run, offers) = recorded(|| Numerics::Fast.scope(|| network.forward(&parameters, [])));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Exact);
    let (_, offers) = recorded(|| Numerics::Fast.scope(|| run.backward(loss)));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Exact);

    let entry = network.entry([loss]);
    let (run, offers) = recorded(|| Numerics::Fast.scope(|| entry.interpret(&parameters, [])));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Exact);
    let (_, offers) = recorded(|| Numerics::Fast.scope(|| run.backward(loss)));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Exact);
}

#[test]
fn a_plan_tells_the_hooks_its_own_posture_in_both_directions() {
    let (network, loss) = recorder_network();
    let parameters = network.parameters();
    let entry = network.entry([loss]).backward();

    // A `Fast` scope around the `Exact` plan, so that `Exact` can only
    // come from the plan.
    let exact = entry.lower(Numerics::Exact);
    let (run, offers) = recorded(|| Numerics::Fast.scope(|| exact.forward(&parameters, [])));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Exact);
    let (_, offers) = recorded(|| Numerics::Fast.scope(|| run.backward(loss)));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Exact);

    // The `Portable` plan runs inside a `Fast` scope too, and must not
    // be widened by it.
    let portable = entry.lower(Numerics::Portable);
    let (run, offers) = recorded(|| Numerics::Fast.scope(|| portable.forward(&parameters, [])));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Portable);
    let (_, offers) = recorded(|| Numerics::Fast.scope(|| run.backward(loss)));
    assert_told(&offers, &PRODUCT_AND_MAP, Numerics::Portable);

    // The thread around these plans is at `Exact`, so that the posture
    // can only come from the plan.
    for numerics in [Numerics::Portable, Numerics::Fast] {
        let plan = entry.lower(numerics);
        let (run, offers) = recorded(|| plan.forward(&parameters, []));
        assert_told(&offers, &PRODUCT_AND_MAP, numerics);
        let (_, offers) = recorded(|| run.backward(loss));
        assert_told(&offers, &PRODUCT_AND_MAP, numerics);
    }
}

#[test]
fn a_fused_batch_norm_tells_the_hook_the_posture_of_the_plan() {
    let tape = Tape::new();
    let input = tape.leaf(dense([4, 2]));
    let layer = BatchNorm::new(
        &tape,
        Tensor::filled([2], Recorder(1.5)),
        Tensor::filled([2], Recorder(0.5)),
        Tensor::filled([1], Recorder(1.0e-5)),
    );
    let output = layer.express(input).output.symbol();
    let network = tape.into_network();
    let parameters = network.parameters();

    // The group fuses only in a build that compiled a batch-norm
    // backend; elsewhere the recorded formula runs, operation by
    // operation, and its square root reaches the `map` hook instead.
    let fuses = Precision::ALL.iter().any(|&precision| {
        Formula::BatchNormTraining
            .chain(precision)
            .iter()
            .any(|backend| backend.compiled())
    });
    // Each plan runs inside a scope of another posture, so what the
    // hook is told can only come from the plan.
    for (numerics, other) in [
        (Numerics::Exact, Numerics::Fast),
        (Numerics::Portable, Numerics::Fast),
        (Numerics::Fast, Numerics::Exact),
    ] {
        let plan = network.entry([output]).lower(numerics);
        let (_, offers) = recorded(|| other.scope(|| plan.forward(&parameters, [])));
        assert_eq!(plan.describe().contains("fused 1 groups"), fuses);
        let formula = if fuses {
            Formula::BatchNormTraining
        } else {
            Formula::Map
        };
        assert_told(&offers, &[formula], numerics);
    }
}
