//! The run half of the Rust emission suite: the functions checked in
//! under `tests/emitted/` are compiled into this target and held to
//! the plan postures they were emitted from.
//!
//! A function emitted from an `Exact` plan must return, bit for bit,
//! what `Network::forward`, the exact plan run, and the reverse mode
//! compute. A function emitted from a `Portable` plan (the `_portable`
//! files, written for every case with maps) must return, bit for bit,
//! what a run of that plan computes, in every build, and stay near
//! `Network::forward`, with a bound pinned per case from a
//! measurement.
//!
//! Every case runs over several input vectors, among them one seeded
//! with infinities, NaNs, and signed zeros, and over two parameter
//! sets: the recorded initials and a remapped copy, so a function
//! that read the initials instead of its sources would differ. Cases
//! run in `f64` and in `f32`, because one emitted text serves both.
//!
//! The `sliced` case is a function that starts at a computed value. It
//! is handed what a run of the whole recording computed there, and
//! must return the bits of that same run.
//!
//! The `slot_` cases make each kind of writer store into an array that
//! an earlier value has filled, and hold values across statements that
//! reuse the others. The `deep` case also runs on a thread too small
//! for an array per value.
//!
//! The target also installs a counting global allocator, which is
//! what lets it prove that a call allocates nothing.

#[path = "emit_rust/cases.rs"]
mod cases;

/// The checked-in functions, kept in a module of their own so their
/// names cannot clash with the tests'.
///
/// Emitted code must compile without a single warning, so every
/// warning rustc raises on it is an error here; the emitted items'
/// own `#[allow(clippy::all)]` covers only clippy's style lints.
#[deny(warnings)]
mod emitted {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/mlp_relu.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/mlp_tanh_batch.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/mlp_tanh_batch_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/elementwise.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/elementwise_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/views.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/inputs_only.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/inputs_only_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/scalars.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/scalars_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/wide.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/wide_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/training.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/reductions.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/reductions_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/convolution.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/convolution_strided.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/batched.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/heads.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/heads_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/embedding.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/embedding_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/lookups.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/folds.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/folds_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/degenerate.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/degenerate_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/degenerate_lookups.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/named.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/named_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/reordered.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/sliced.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/sliced_portable.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_pad.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_gather.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_fold.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_scatter.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_skip.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_deferred.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_view.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/slot_sum.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/deep.rs"
    ));
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::array;
use std::cell::Cell;
use std::hint::black_box;
use std::thread;

use topos::{Numerics, Parameters, Plan, Sources, Tensor};

use cases::{Case, Literal};

/// An element whose results are compared by their bits, or by their
/// distance in its own epsilon.
trait Bits: Literal + Copy {
    /// The element's machine epsilon, widened to `f64`.
    const EPSILON: f64;

    /// Returns the element's bit pattern, widened to 64 bits.
    fn bits(self) -> u64;

    /// Returns the element's value, widened to `f64` exactly.
    fn widen(self) -> f64;
}

impl Bits for f32 {
    const EPSILON: f64 = f32::EPSILON as f64;

    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    fn widen(self) -> f64 {
        f64::from(self)
    }
}

impl Bits for f64 {
    const EPSILON: f64 = f64::EPSILON;

    fn bits(self) -> u64 {
        self.to_bits()
    }

    fn widen(self) -> f64 {
        self
    }
}

/// How many input vectors every case runs over; the last one carries
/// the special values.
const FEEDS: usize = 4;

/// Returns input vector `feed` for the input at `position`.
///
/// The values are a deterministic ramp over zero and both signs, so
/// `ln`, `sqrt`, `powf`, and division already meet zeros and
/// negatives. The last feed also overwrites a few positions with
/// infinities, a NaN, and signed zeros.
fn feed<E: Literal, const VOLUME: usize>(feed: usize, position: usize) -> [E; VOLUME] {
    let mut values = array::from_fn(|index| {
        let residue = (index * 53 + feed * 7 + position * 13) % 31;
        E::from((residue as f32 - 15.0) / 8.0)
    });
    if feed == FEEDS - 1 {
        let specials = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.0, 0.0];
        for (offset, special) in specials.into_iter().enumerate() {
            let index = (offset * 5 + position) % VOLUME;
            values[index] = E::from(special);
        }
    }
    values
}

/// Returns the parameter sets every case runs over: the recorded
/// initials, and every tensor reversed and rescaled.
fn parameter_sets<E: Literal>(case: &Case<E>) -> Vec<Parameters<E>> {
    let initials = case.network.parameters();
    let remapped = initials.map(|tensor| {
        let elements: Vec<E> = tensor
            .to_vec()
            .into_iter()
            .rev()
            .map(|value| E::from(0.0625) - value * E::from(0.75))
            .collect();
        Tensor::new(tensor.shape(), elements)
    });
    vec![initials, remapped]
}

/// What an emitted function was passed for one input, in the form
/// the interpreter is fed the same input.
enum Feed<E> {
    /// The elements of a dense input, in row-major order.
    Elements(Vec<E>),
    /// The row indices of a selection input, which the interpreter is
    /// fed as a one-hot `Tensor::selection` over the input's recorded
    /// vocabulary.
    Rows(Vec<usize>),
}

/// Asserts that `actual` holds exactly the bits of `expected`.
fn assert_bitwise<E: Bits>(subject: &str, oracle: &str, expected: &Tensor<E>, actual: &[E]) {
    let expected = expected.to_vec();
    assert_eq!(
        expected.len(),
        actual.len(),
        "{subject}: the volume differs from {oracle}"
    );
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            expected.bits(),
            actual.bits(),
            "{subject}: element {index} is {actual:?}, {oracle} computes {expected:?}"
        );
    }
}

/// Asserts that `returned`, the arrays an emitted function returned
/// for `feeds`, hold exactly the bits of three oracles under
/// `parameters`:
///
/// - `Network::forward`, the interpreter, for every result;
/// - a run of `exact`, the case's plan under `Numerics::Exact`, whose
///   fused kernels (the convolution, the pool) the emitted code does
///   not use;
/// - for a case that records gradients, the engine's reverse mode
///   over the interpreter's run, for every recorded gradient.
fn assert_conforms<E: Bits>(
    subject: &str,
    case: &Case<E>,
    exact: &Plan<E>,
    parameters: &Parameters<E>,
    feeds: &[Feed<E>],
    returned: &[&[E]],
) {
    let network = &case.network;
    let fed = || interpreter_feeds(case, feeds);
    for (&symbol, feed) in case.inputs.iter().zip(feeds) {
        let rows = matches!(feed, Feed::Rows(_));
        assert_eq!(
            rows,
            case.selections.contains(&symbol),
            "{subject}: an input is fed in the wrong form"
        );
    }
    let results = case.results();
    assert_eq!(results.len(), returned.len(), "{subject}: result count");

    let run = network.forward(parameters, fed());
    let planned = exact.forward(parameters, fed());
    for (position, (&symbol, &actual)) in results.iter().zip(returned).enumerate() {
        let subject = format!("{subject}, result {position}");
        assert_bitwise(&subject, "the interpreter", run.of(symbol), actual);
        assert_bitwise(&subject, "the exact plan", planned.of(symbol), actual);
    }

    let Some(loss) = case.loss else {
        return;
    };
    let reverse = run.backward(loss).parameters(parameters);
    for &(parameter, gradient) in &case.gradients {
        let position = results
            .iter()
            .position(|&symbol| symbol == gradient)
            .expect("every recorded gradient is a result");
        let subject = format!("{subject}, the gradient at result {position}");
        assert_bitwise(
            &subject,
            "the reverse mode",
            reverse.of(parameter),
            returned[position],
        );
    }
}

/// Which oracle a run of an emitted function answers to.
#[derive(Clone, Copy)]
enum Oracle {
    /// A function emitted from the `Exact` plan, held bit for bit to
    /// `Network::forward`, the exact plan run, and the reverse mode.
    Exact,
    /// A function emitted from the `Portable` plan, held bit for bit
    /// to a run of the same plan. It holds in every build, because the
    /// posture admits no hardware backend and both read every map
    /// through the same `Elementary::fast`.
    PortableRun,
    /// A function emitted from the `Portable` plan, held near
    /// `Network::forward`: special values in the same positions, and
    /// every finite element within `bound` of the envelope unit; see
    /// [`envelope_ratio`].
    Near { bound: f64 },
}

/// Returns `values` as one vector per array: the results of an
/// emitted function that returns a tuple.
macro_rules! arrays {
    ($tuple:expr; $($index:tt),+) => {{
        let tuple = $tuple;
        vec![$(tuple.$index.to_vec()),+]
    }};
}

/// The fed token rows of `embedding`, by feed: repeated rows that
/// accumulate in the scatter, the first and the last row of the
/// vocabulary, and rows all equal.
const TOKENS: [[usize; 4]; FEEDS] = [[3, 6, 3, 0], [0, 0, 0, 0], [6, 5, 4, 3], [6, 6, 0, 6]];

/// The fed single rows of `lookups`, by feed.
const SINGLE_ROWS: [[usize; 1]; FEEDS] = [[2], [0], [3], [1]];

/// The fed token rows of `named`, by feed: distinct rows, a repeated
/// row, and the first and the last row of the vocabulary.
const NAMED_ROWS: [[usize; 3]; FEEDS] = [[3, 1, 4], [2, 2, 0], [0, 4, 0], [4, 3, 2]];

/// The fed rows of `slot_gather`, by feed: every row of the table in
/// turn, one row throughout, the rows backwards, and a mixture.
const GATHERED_ROWS: [[usize; 16]; FEEDS] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6],
    [4; 16],
    [8, 7, 6, 5, 4, 3, 2, 1, 0, 8, 7, 6, 5, 4, 3, 2],
    [3, 3, 8, 0, 5, 5, 5, 1, 7, 2, 0, 8, 6, 6, 4, 1],
];

/// The fed token rows of `slot_scatter`, by feed. Each leaves at least
/// half of the vocabulary unnamed, so that much of the gradient is
/// zeros the scatter stores.
const SCATTERED_ROWS: [[usize; 6]; FEEDS] = [
    [1, 3, 5, 7, 9, 11],
    [0, 0, 0, 0, 0, 0],
    [10, 2, 10, 4, 2, 10],
    [11, 0, 6, 6, 1, 0],
];

/// Returns the interpreter's feeds for the inputs `case` was called
/// with.
fn interpreter_feeds<'feeds, E: Bits>(
    case: &'feeds Case<E>,
    feeds: &'feeds [Feed<E>],
) -> impl Iterator<Item = (topos::Symbol, Tensor<E>)> + 'feeds {
    case.inputs.iter().zip(feeds).map(|(&symbol, feed)| {
        let shape = case.network.node(symbol).shape().clone();
        let payload = match feed {
            Feed::Elements(elements) => Tensor::new(shape, elements.clone()),
            Feed::Rows(rows) => Tensor::selection(rows.clone(), shape.axes()[1], E::from(1.0)),
        };
        (symbol, payload)
    })
}

/// Asserts that `returned` holds exactly the bits a run of `portable`,
/// the case's `Portable` plan, computes for every result.
fn assert_matches_portable_run<E: Bits>(
    subject: &str,
    case: &Case<E>,
    portable: &Plan<E>,
    parameters: &Parameters<E>,
    feeds: &[Feed<E>],
    returned: &[&[E]],
) {
    let run = portable.forward(parameters, interpreter_feeds(case, feeds));
    let results = case.results();
    assert_eq!(results.len(), returned.len(), "{subject}: result count");
    for (position, (&symbol, &actual)) in results.iter().zip(returned).enumerate() {
        let subject = format!("{subject}, result {position}");
        assert_bitwise(&subject, "the portable plan run", run.of(symbol), actual);
    }
}

/// Returns how far `actual` is from `expected` in units of the
/// crate's map envelope, `EPSILON * (1 + |expected|)`: the envelope a
/// single fast map keeps is a ratio of 4.
///
/// # Panics
/// Panics unless NaNs and infinities sit in the same positions, with
/// the same infinities.
fn envelope_ratio<E: Bits>(subject: &str, expected: &Tensor<E>, actual: &[E]) -> f64 {
    let expected = expected.to_vec();
    assert_eq!(
        expected.len(),
        actual.len(),
        "{subject}: the volume differs"
    );
    let mut worst = 0.0_f64;
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let (expected, actual) = (expected.widen(), actual.widen());
        if expected.is_nan() || actual.is_nan() {
            assert!(
                expected.is_nan() && actual.is_nan(),
                "{subject}: element {index} is {actual}, the interpreter computes {expected}"
            );
            continue;
        }
        if expected.is_infinite() || actual.is_infinite() {
            assert_eq!(
                expected, actual,
                "{subject}: element {index} is {actual}, the interpreter computes {expected}"
            );
            continue;
        }
        let ratio = (actual - expected).abs() / (E::EPSILON * (1.0 + expected.abs()));
        worst = worst.max(ratio);
    }
    worst
}

/// Returns the worst envelope ratio of `returned` against what
/// `Network::forward` computes for every result.
fn worst_ratio<E: Bits>(
    subject: &str,
    case: &Case<E>,
    parameters: &Parameters<E>,
    feeds: &[Feed<E>],
    returned: &[&[E]],
) -> f64 {
    let run = case
        .network
        .forward(parameters, interpreter_feeds(case, feeds));
    let results = case.results();
    assert_eq!(results.len(), returned.len(), "{subject}: result count");
    results
        .iter()
        .zip(returned)
        .enumerate()
        .map(|(position, (&symbol, &actual))| {
            let subject = format!("{subject}, result {position}");
            envelope_ratio(&subject, run.of(symbol), actual)
        })
        .fold(0.0, f64::max)
}

/// Runs `call` over every parameter set and every feed of `case`, and
/// asserts each call answers `oracle`.
///
/// `call` receives the packed sources and the feed index, and returns
/// the inputs it passed and the arrays the function returned. Sources
/// are packed from the plan of the oracle's posture; they would serve
/// either function, which a test of its own proves.
fn assert_case_conforms<E: Bits>(
    subject: &str,
    case: &Case<E>,
    oracle: Oracle,
    mut call: impl FnMut(&Sources<E>, usize) -> (Vec<Feed<E>>, Vec<Vec<E>>),
) {
    let exact = case.exact_plan();
    let portable = case.portable_plan();
    let plan = match oracle {
        Oracle::Exact => &exact,
        Oracle::PortableRun | Oracle::Near { .. } => &portable,
    };
    let mut worst = 0.0_f64;
    for (set, parameters) in parameter_sets(case).iter().enumerate() {
        let sources = plan.sources(parameters);
        for feed in 0..FEEDS {
            let (inputs, returned) = call(&sources, feed);
            let returned: Vec<&[E]> = returned.iter().map(Vec::as_slice).collect();
            let subject = format!("{subject}, parameter set {set}, feed {feed}");
            match oracle {
                Oracle::Exact => {
                    assert_conforms(&subject, case, &exact, parameters, &inputs, &returned);
                }
                Oracle::PortableRun => {
                    assert_matches_portable_run(
                        &subject, case, &portable, parameters, &inputs, &returned,
                    );
                }
                Oracle::Near { .. } => {
                    let ratio = worst_ratio(&subject, case, parameters, &inputs, &returned);
                    worst = worst.max(ratio);
                }
            }
        }
    }
    if let Oracle::Near { bound } = oracle {
        assert!(
            worst <= bound,
            "{subject}: the worst envelope ratio is {worst}, above the pinned {bound}"
        );
    }
}

fn mlp_relu_runs<E: Bits>(oracle: Oracle, function: impl Fn(&Sources<E>, &[E; 32]) -> [E; 1]) {
    let case = cases::mlp_relu::<E>();
    assert_case_conforms("mlp_relu", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 32>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn mlp_tanh_batch_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 32]) -> ([E; 12], [E; 64]),
) {
    let case = cases::mlp_tanh_batch::<E>();
    assert_case_conforms("mlp_tanh_batch", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 32>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn elementwise_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 12], &[E; 12]) -> ([E; 12], [E; 12], [E; 12], [E; 12]),
) {
    let case = cases::elementwise::<E>();
    assert_case_conforms("elementwise", &case, oracle, |sources, feed| {
        let input_0 = self::feed::<E, 12>(feed, 0);
        let input_1 = self::feed::<E, 12>(feed, 1);
        let returned = arrays!(function(sources, &input_0, &input_1); 0, 1, 2, 3);
        (
            vec![
                Feed::Elements(input_0.to_vec()),
                Feed::Elements(input_1.to_vec()),
            ],
            returned,
        )
    });
}

fn views_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(
        &Sources<E>,
        &[E; 12],
    ) -> (
        [E; 10],
        [E; 12],
        [E; 25],
        [E; 20],
        [E; 6],
        [E; 15],
        [E; 10],
        [E; 12],
        [E; 20],
    ),
) {
    let case = cases::views::<E>();
    assert_case_conforms("views", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 12>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4, 5, 6, 7, 8);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn inputs_only_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 6], &[E; 6]) -> ([E; 4], [E; 6]),
) {
    let case = cases::inputs_only::<E>();
    assert_case_conforms("inputs_only", &case, oracle, |sources, feed| {
        let input_0 = self::feed::<E, 6>(feed, 0);
        let input_1 = self::feed::<E, 6>(feed, 1);
        let returned = arrays!(function(sources, &input_0, &input_1); 0, 1);
        (
            vec![
                Feed::Elements(input_0.to_vec()),
                Feed::Elements(input_1.to_vec()),
            ],
            returned,
        )
    });
}

fn scalars_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 1], &[E; 1]) -> ([E; 1], [E; 1]),
) {
    let case = cases::scalars::<E>();
    assert_case_conforms("scalars", &case, oracle, |sources, feed| {
        let input_0 = self::feed::<E, 1>(feed, 0);
        let input_1 = self::feed::<E, 1>(feed, 1);
        let returned = arrays!(function(sources, &input_0, &input_1); 0, 1);
        (
            vec![
                Feed::Elements(input_0.to_vec()),
                Feed::Elements(input_1.to_vec()),
            ],
            returned,
        )
    });
}

fn wide_runs<E: Bits>(oracle: Oracle, function: impl Fn(&Sources<E>, &[E; 60]) -> [E; 210]) {
    let case = cases::wide::<E>();
    assert_case_conforms("wide", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 60>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn training_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 32], &[E; 12]) -> ([E; 1], [E; 128], [E; 16], [E; 48], [E; 3]),
) {
    let case = cases::training::<E>();
    assert_case_conforms("training", &case, oracle, |sources, feed| {
        let input_0 = self::feed::<E, 32>(feed, 0);
        let input_1 = self::feed::<E, 12>(feed, 1);
        let returned = arrays!(function(sources, &input_0, &input_1); 0, 1, 2, 3, 4);
        (
            vec![
                Feed::Elements(input_0.to_vec()),
                Feed::Elements(input_1.to_vec()),
            ],
            returned,
        )
    });
}

fn reductions_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(
        &Sources<E>,
        &[E; 24],
    ) -> (
        [E; 12],
        [E; 8],
        [E; 6],
        [E; 1],
        [E; 1],
        [E; 1],
        [E; 6],
        [E; 8],
        [E; 6],
        [E; 12],
        [E; 1],
        [E; 24],
    ),
) {
    let case = cases::reductions::<E>();
    assert_case_conforms("reductions", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 24>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn convolution_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 384]) -> ([E; 128], [E; 512]),
) {
    let case = cases::convolution::<E>();
    assert_case_conforms("convolution", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 384>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn convolution_strided_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 98]) -> [E; 27],
) {
    let case = cases::convolution_strided::<E>();
    assert_case_conforms("convolution_strided", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 98>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn batched_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 120], &[E; 24]) -> ([E; 120], [E; 12], [E; 378], [E; 144]),
) {
    let case = cases::batched::<E>();
    assert_case_conforms("batched", &case, oracle, |sources, feed| {
        let input_0 = self::feed::<E, 120>(feed, 0);
        let input_1 = self::feed::<E, 24>(feed, 1);
        let returned = arrays!(function(sources, &input_0, &input_1); 0, 1, 2, 3);
        (
            vec![
                Feed::Elements(input_0.to_vec()),
                Feed::Elements(input_1.to_vec()),
            ],
            returned,
        )
    });
}

fn heads_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(
        &Sources<E>,
        &[E; 12],
    ) -> (
        [E; 15],
        [E; 15],
        [E; 24],
        [E; 3],
        [E; 5],
        [E; 15],
        [E; 3],
        [E; 15],
        [E; 1],
        [E; 20],
    ),
) {
    let case = cases::heads::<E>();
    assert_case_conforms("heads", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 12>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4, 5, 6, 7, 8, 9);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn embedding_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[usize; 4]) -> ([E; 12], [E; 1], [E; 35], [E; 30], [E; 15]),
) {
    let case = cases::embedding::<E>();
    assert_case_conforms("embedding", &case, oracle, |sources, feed| {
        let input = TOKENS[feed];
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4);
        (vec![Feed::Rows(input.to_vec())], returned)
    });
}

fn lookups_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[usize; 1]) -> ([E; 24], [E; 6], [E; 12], [E; 18], [E; 18], [E; 24]),
) {
    let case = cases::lookups::<E>();
    assert_case_conforms("lookups", &case, oracle, |sources, feed| {
        let input = SINGLE_ROWS[feed];
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4, 5);
        (vec![Feed::Rows(input.to_vec())], returned)
    });
}

fn folds_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(
        &Sources<E>,
        &[E; 98],
    ) -> (
        [E; 1],
        [E; 98],
        [E; 98],
        [E; 98],
        [E; 54],
        [E; 3],
        [E; 54],
        [E; 2],
    ),
) {
    let case = cases::folds::<E>();
    assert_case_conforms("folds", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 98>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4, 5, 6, 7);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn degenerate_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(
        &Sources<E>,
        &[E; 6],
    ) -> (
        [E; 2],
        [E; 6],
        [E; 4],
        [E; 1],
        [E; 3],
        [E; 4],
        [E; 6],
        [E; 6],
    ),
) {
    let case = cases::degenerate::<E>();
    assert_case_conforms("degenerate", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 6>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1, 2, 3, 4, 5, 6, 7);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn degenerate_lookups_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(
        &Sources<E>,
    ) -> (
        [E; 3],
        [E; 12],
        [E; 12],
        [E; 4],
        [E; 12],
        [E; 12],
        [E; 8],
        [E; 8],
        [E; 12],
        [E; 10],
        [E; 12],
    ),
) {
    let case = cases::degenerate_lookups::<E>();
    assert_case_conforms("degenerate_lookups", &case, oracle, |sources, _| {
        let returned = arrays!(function(sources); 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        (vec![], returned)
    });
}

fn named_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[usize; 3], &[E; 12]) -> ([E; 3], [E; 12]),
) {
    let case = cases::named::<E>();
    assert_case_conforms("named", &case, oracle, |sources, feed| {
        let indices = NAMED_ROWS[feed];
        let total = self::feed::<E, 12>(feed, 1);
        let returned = arrays!(function(sources, &indices, &total); 0, 1);
        (
            vec![Feed::Rows(indices.to_vec()), Feed::Elements(total.to_vec())],
            returned,
        )
    });
}

fn reordered_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 6], &[E; 6]) -> [E; 6],
) {
    let case = cases::reordered::<E>();
    assert_case_conforms("reordered", &case, oracle, |sources, feed| {
        // The two inputs hold different values, which is the point:
        // both arguments have one type, so only the bits can show that
        // each array reached the input it was meant for.
        let minuend = self::feed::<E, 6>(feed, 0);
        let subtrahend = self::feed::<E, 6>(feed, 1);
        let returned = vec![function(sources, &subtrahend, &minuend).to_vec()];
        // The interpreter is fed in recording order.
        (
            vec![
                Feed::Elements(minuend.to_vec()),
                Feed::Elements(subtrahend.to_vec()),
            ],
            returned,
        )
    });
}

fn slot_pad_runs<E: Bits>(oracle: Oracle, function: impl Fn(&Sources<E>, &[E; 96]) -> [E; 288]) {
    let case = cases::slot_pad::<E>();
    assert_case_conforms("slot_pad", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 96>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn slot_gather_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[usize; 16]) -> [E; 192],
) {
    let case = cases::slot_gather::<E>();
    assert_case_conforms("slot_gather", &case, oracle, |sources, feed| {
        let input = GATHERED_ROWS[feed];
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Rows(input.to_vec())], returned)
    });
}

fn slot_fold_runs<E: Bits>(oracle: Oracle, function: impl Fn(&Sources<E>, &[E; 96]) -> [E; 192]) {
    let case = cases::slot_fold::<E>();
    assert_case_conforms("slot_fold", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 96>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn slot_scatter_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[usize; 6]) -> [E; 192],
) {
    let case = cases::slot_scatter::<E>();
    assert_case_conforms("slot_scatter", &case, oracle, |sources, feed| {
        let input = SCATTERED_ROWS[feed];
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Rows(input.to_vec())], returned)
    });
}

fn slot_skip_runs<E: Bits>(oracle: Oracle, function: impl Fn(&Sources<E>, &[E; 96]) -> [E; 36]) {
    let case = cases::slot_skip::<E>();
    assert_case_conforms("slot_skip", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 96>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn slot_deferred_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 96]) -> [E; 192],
) {
    let case = cases::slot_deferred::<E>();
    assert_case_conforms("slot_deferred", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 96>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn slot_view_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 96]) -> ([E; 192], [E; 36]),
) {
    let case = cases::slot_view::<E>();
    assert_case_conforms("slot_view", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 96>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn slot_sum_runs<E: Bits>(
    oracle: Oracle,
    function: impl Fn(&Sources<E>, &[E; 96]) -> ([E; 1], [E; 192]),
) {
    let case = cases::slot_sum::<E>();
    assert_case_conforms("slot_sum", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 96>(feed, 0);
        let returned = arrays!(function(sources, &input); 0, 1);
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn deep_runs<E: Bits>(oracle: Oracle, function: impl Fn(&Sources<E>, &[E; 12288]) -> [E; 768]) {
    let case = cases::deep::<E>();
    assert_case_conforms("deep", &case, oracle, |sources, feed| {
        let input = self::feed::<E, 12288>(feed, 0);
        let returned = vec![function(sources, &input).to_vec()];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

/// Calls `function`, emitted from the `deep` plan, on a thread whose
/// stack holds half of the values the function computes, and asserts
/// that it returns the interpreter's bits.
///
/// The 32 values of the layers would take 1536 KiB in `f32` and 3072
/// KiB in `f64`, each in an array of its own. The stack is 768 KiB
/// and 1536 KiB. The smallest stack a call survived on, measured on an
/// M1 Pro without the optimizer, was 321 KiB and 465 KiB on a 1.100
/// nightly, and 369 KiB and 513 KiB on Rust 1.88. The sources and the
/// input are on the heap, so the stack serves the call alone.
fn deep_runs_on_a_small_stack<E: Bits + Send + Sync>(
    function: impl Fn(&Sources<E>, &[E; 12288]) -> [E; 768] + Sync,
) {
    let stack = 16 * 12288 * size_of::<E>();
    let case = cases::deep::<E>();
    let parameters = case.network.parameters();
    let sources = case.exact_plan().sources(&parameters);
    let input = Box::new(feed::<E, 12288>(0, 0));
    let output = thread::scope(|scope| {
        thread::Builder::new()
            .stack_size(stack)
            .spawn_scoped(scope, || function(&sources, &input))
            .expect("the thread starts")
            .join()
            .expect("the call returns")
    });
    let fed = [Feed::Elements(input.to_vec())];
    let run = case
        .network
        .forward(&parameters, interpreter_feeds(&case, &fed));
    let expected = run.of(case.results()[0]);
    assert!(
        expected.iter().any(|element| element.widen() != 0.0),
        "the layers pass nothing on, so equal bits would say nothing"
    );
    assert_bitwise("deep", "the interpreter", expected, &output);
}

/// Runs `function`, emitted from the `sliced` plan under `numerics`,
/// over every parameter set and every feed, handing it the value the
/// whole plan computes at the given, and asserts that it returns the
/// whole plan's bits.
///
/// The whole plan is the same results lowered without the given, so
/// this is the law of `Entry::given` with compiled code as the slice.
fn sliced_runs<E: Bits>(
    numerics: Numerics,
    function: impl Fn(&Sources<E>, &[E; 12], &[E; 18]) -> ([E; 12], [E; 12]),
) {
    let case = cases::sliced::<E>();
    let (input, given) = (case.inputs[0], case.givens[0]);
    let slice = case.plan(numerics);
    let whole = case
        .network
        .entry(case.results())
        .observe([given])
        .lower(numerics);
    for (set, parameters) in parameter_sets(&case).iter().enumerate() {
        let sources = slice.sources(parameters);
        for feed in 0..FEEDS {
            let elements = self::feed::<E, 12>(feed, 0);
            let fed = || [(input, Tensor::new([3, 4], elements))];
            let run = whole.forward(parameters, fed());
            let handed: [E; 18] = run
                .of(given)
                .to_vec()
                .try_into()
                .expect("the given holds 18 elements");
            let returned = arrays!(function(&sources, &elements, &handed); 0, 1);
            let oracle = case.network.forward(parameters, fed());
            for (position, (symbol, actual)) in
                case.results().into_iter().zip(&returned).enumerate()
            {
                let subject =
                    format!("sliced, parameter set {set}, feed {feed}, result {position}");
                assert_bitwise(&subject, "the whole plan", run.of(symbol), actual);
                if numerics == Numerics::Exact {
                    assert_bitwise(&subject, "the interpreter", oracle.of(symbol), actual);
                }
            }
        }
    }
}

#[test]
fn mlp_relu_conforms_in_f64() {
    mlp_relu_runs::<f64>(Oracle::Exact, emitted::mlp_relu);
}

#[test]
fn mlp_relu_conforms_in_f32() {
    mlp_relu_runs::<f32>(Oracle::Exact, emitted::mlp_relu);
}

#[test]
fn mlp_tanh_batch_conforms_in_f64() {
    mlp_tanh_batch_runs::<f64>(Oracle::Exact, emitted::mlp_tanh_batch);
}

#[test]
fn mlp_tanh_batch_conforms_in_f32() {
    mlp_tanh_batch_runs::<f32>(Oracle::Exact, emitted::mlp_tanh_batch);
}

#[test]
fn mlp_tanh_batch_portable_matches_the_portable_run_in_f64() {
    mlp_tanh_batch_runs::<f64>(Oracle::PortableRun, emitted::mlp_tanh_batch_portable);
}

/// Measured worst envelope ratio: 1.36; pinned at 4.
#[test]
fn mlp_tanh_batch_portable_stays_near_the_interpreter_in_f64() {
    mlp_tanh_batch_runs::<f64>(
        Oracle::Near { bound: 4.0 },
        emitted::mlp_tanh_batch_portable,
    );
}

#[test]
fn mlp_tanh_batch_portable_matches_the_portable_run_in_f32() {
    mlp_tanh_batch_runs::<f32>(Oracle::PortableRun, emitted::mlp_tanh_batch_portable);
}

/// Measured worst envelope ratio: 0.99; pinned at 2.
#[test]
fn mlp_tanh_batch_portable_stays_near_the_interpreter_in_f32() {
    mlp_tanh_batch_runs::<f32>(
        Oracle::Near { bound: 2.0 },
        emitted::mlp_tanh_batch_portable,
    );
}

#[test]
fn elementwise_conforms_in_f64() {
    elementwise_runs::<f64>(Oracle::Exact, emitted::elementwise);
}

#[test]
fn elementwise_conforms_in_f32() {
    elementwise_runs::<f32>(Oracle::Exact, emitted::elementwise);
}

#[test]
fn elementwise_portable_matches_the_portable_run_in_f64() {
    elementwise_runs::<f64>(Oracle::PortableRun, emitted::elementwise_portable);
}

/// Measured worst envelope ratio: 48.6; pinned at 100.
#[test]
fn elementwise_portable_stays_near_the_interpreter_in_f64() {
    elementwise_runs::<f64>(Oracle::Near { bound: 100.0 }, emitted::elementwise_portable);
}

#[test]
fn elementwise_portable_matches_the_portable_run_in_f32() {
    elementwise_runs::<f32>(Oracle::PortableRun, emitted::elementwise_portable);
}

/// Measured worst envelope ratio: 7.04; pinned at 16.
#[test]
fn elementwise_portable_stays_near_the_interpreter_in_f32() {
    elementwise_runs::<f32>(Oracle::Near { bound: 16.0 }, emitted::elementwise_portable);
}

#[test]
fn views_conform_in_f64() {
    views_runs::<f64>(Oracle::Exact, emitted::views);
}

#[test]
fn views_conform_in_f32() {
    views_runs::<f32>(Oracle::Exact, emitted::views);
}

#[test]
fn inputs_only_conforms_in_f64() {
    inputs_only_runs::<f64>(Oracle::Exact, emitted::inputs_only);
}

#[test]
fn inputs_only_conforms_in_f32() {
    inputs_only_runs::<f32>(Oracle::Exact, emitted::inputs_only);
}

#[test]
fn inputs_only_portable_matches_the_portable_run_in_f64() {
    inputs_only_runs::<f64>(Oracle::PortableRun, emitted::inputs_only_portable);
}

/// Measured worst envelope ratio: 0.48; pinned at 1.
#[test]
fn inputs_only_portable_stays_near_the_interpreter_in_f64() {
    inputs_only_runs::<f64>(Oracle::Near { bound: 1.0 }, emitted::inputs_only_portable);
}

#[test]
fn inputs_only_portable_matches_the_portable_run_in_f32() {
    inputs_only_runs::<f32>(Oracle::PortableRun, emitted::inputs_only_portable);
}

/// Measured worst envelope ratio: 0.48; pinned at 1.
#[test]
fn inputs_only_portable_stays_near_the_interpreter_in_f32() {
    inputs_only_runs::<f32>(Oracle::Near { bound: 1.0 }, emitted::inputs_only_portable);
}

#[test]
fn scalars_conform_in_f64() {
    scalars_runs::<f64>(Oracle::Exact, emitted::scalars);
}

#[test]
fn scalars_conform_in_f32() {
    scalars_runs::<f32>(Oracle::Exact, emitted::scalars);
}

#[test]
fn scalars_portable_matches_the_portable_run_in_f64() {
    scalars_runs::<f64>(Oracle::PortableRun, emitted::scalars_portable);
}

/// Measured worst envelope ratio: 0.17; pinned at 0.5.
#[test]
fn scalars_portable_stays_near_the_interpreter_in_f64() {
    scalars_runs::<f64>(Oracle::Near { bound: 0.5 }, emitted::scalars_portable);
}

#[test]
fn scalars_portable_matches_the_portable_run_in_f32() {
    scalars_runs::<f32>(Oracle::PortableRun, emitted::scalars_portable);
}

/// Measured worst envelope ratio: 0.17; pinned at 0.5.
#[test]
fn scalars_portable_stays_near_the_interpreter_in_f32() {
    scalars_runs::<f32>(Oracle::Near { bound: 0.5 }, emitted::scalars_portable);
}

#[test]
fn wide_conforms_in_f64() {
    wide_runs::<f64>(Oracle::Exact, emitted::wide);
}

#[test]
fn wide_conforms_in_f32() {
    wide_runs::<f32>(Oracle::Exact, emitted::wide);
}

#[test]
fn wide_portable_matches_the_portable_run_in_f64() {
    wide_runs::<f64>(Oracle::PortableRun, emitted::wide_portable);
}

/// Measured worst envelope ratio: 0.33; pinned at 1.
#[test]
fn wide_portable_stays_near_the_interpreter_in_f64() {
    wide_runs::<f64>(Oracle::Near { bound: 1.0 }, emitted::wide_portable);
}

#[test]
fn wide_portable_matches_the_portable_run_in_f32() {
    wide_runs::<f32>(Oracle::PortableRun, emitted::wide_portable);
}

/// Measured worst envelope ratio: 0.33; pinned at 1.
#[test]
fn wide_portable_stays_near_the_interpreter_in_f32() {
    wide_runs::<f32>(Oracle::Near { bound: 1.0 }, emitted::wide_portable);
}

#[test]
fn an_emitted_training_step_is_the_oracle_training_step_in_f64() {
    training_runs::<f64>(Oracle::Exact, emitted::training);
}

#[test]
fn an_emitted_training_step_is_the_oracle_training_step_in_f32() {
    training_runs::<f32>(Oracle::Exact, emitted::training);
}

#[test]
fn reductions_conform_in_f64() {
    reductions_runs::<f64>(Oracle::Exact, emitted::reductions);
}

#[test]
fn reductions_conform_in_f32() {
    reductions_runs::<f32>(Oracle::Exact, emitted::reductions);
}

#[test]
fn reductions_portable_matches_the_portable_run_in_f64() {
    reductions_runs::<f64>(Oracle::PortableRun, emitted::reductions_portable);
}

/// Measured worst envelope ratio: 0.41; pinned at 1.
#[test]
fn reductions_portable_stays_near_the_interpreter_in_f64() {
    reductions_runs::<f64>(Oracle::Near { bound: 1.0 }, emitted::reductions_portable);
}

#[test]
fn reductions_portable_matches_the_portable_run_in_f32() {
    reductions_runs::<f32>(Oracle::PortableRun, emitted::reductions_portable);
}

/// Measured worst envelope ratio: 0.46; pinned at 1.
#[test]
fn reductions_portable_stays_near_the_interpreter_in_f32() {
    reductions_runs::<f32>(Oracle::Near { bound: 1.0 }, emitted::reductions_portable);
}

#[test]
fn convolution_conforms_in_f64() {
    convolution_runs::<f64>(Oracle::Exact, emitted::convolution);
}

#[test]
fn convolution_conforms_in_f32() {
    convolution_runs::<f32>(Oracle::Exact, emitted::convolution);
}

#[test]
fn convolution_strided_conforms_in_f64() {
    convolution_strided_runs::<f64>(Oracle::Exact, emitted::convolution_strided);
}

#[test]
fn convolution_strided_conforms_in_f32() {
    convolution_strided_runs::<f32>(Oracle::Exact, emitted::convolution_strided);
}

#[test]
fn batched_conforms_in_f64() {
    batched_runs::<f64>(Oracle::Exact, emitted::batched);
}

#[test]
fn batched_conforms_in_f32() {
    batched_runs::<f32>(Oracle::Exact, emitted::batched);
}

#[test]
fn heads_conform_in_f64() {
    heads_runs::<f64>(Oracle::Exact, emitted::heads);
}

#[test]
fn heads_conform_in_f32() {
    heads_runs::<f32>(Oracle::Exact, emitted::heads);
}

#[test]
fn heads_portable_matches_the_portable_run_in_f64() {
    heads_runs::<f64>(Oracle::PortableRun, emitted::heads_portable);
}

/// Measured worst envelope ratio: 3.82; pinned at 8.
#[test]
fn heads_portable_stays_near_the_interpreter_in_f64() {
    heads_runs::<f64>(Oracle::Near { bound: 8.0 }, emitted::heads_portable);
}

#[test]
fn heads_portable_matches_the_portable_run_in_f32() {
    heads_runs::<f32>(Oracle::PortableRun, emitted::heads_portable);
}

/// Measured worst envelope ratio: 0.77; pinned at 2.
#[test]
fn heads_portable_stays_near_the_interpreter_in_f32() {
    heads_runs::<f32>(Oracle::Near { bound: 2.0 }, emitted::heads_portable);
}

#[test]
fn embedding_conforms_in_f64() {
    embedding_runs::<f64>(Oracle::Exact, emitted::embedding);
}

#[test]
fn embedding_conforms_in_f32() {
    embedding_runs::<f32>(Oracle::Exact, emitted::embedding);
}

#[test]
fn embedding_portable_matches_the_portable_run_in_f64() {
    embedding_runs::<f64>(Oracle::PortableRun, emitted::embedding_portable);
}

/// Measured worst envelope ratio: 0.92; pinned at 2.
#[test]
fn embedding_portable_stays_near_the_interpreter_in_f64() {
    embedding_runs::<f64>(Oracle::Near { bound: 2.0 }, emitted::embedding_portable);
}

#[test]
fn embedding_portable_matches_the_portable_run_in_f32() {
    embedding_runs::<f32>(Oracle::PortableRun, emitted::embedding_portable);
}

/// Measured worst envelope ratio: 2.03; pinned at 4.
#[test]
fn embedding_portable_stays_near_the_interpreter_in_f32() {
    embedding_runs::<f32>(Oracle::Near { bound: 4.0 }, emitted::embedding_portable);
}

#[test]
fn lookups_conform_in_f64() {
    lookups_runs::<f64>(Oracle::Exact, emitted::lookups);
}

#[test]
fn lookups_conform_in_f32() {
    lookups_runs::<f32>(Oracle::Exact, emitted::lookups);
}

#[test]
fn folds_conform_in_f64() {
    folds_runs::<f64>(Oracle::Exact, emitted::folds);
}

#[test]
fn folds_conform_in_f32() {
    folds_runs::<f32>(Oracle::Exact, emitted::folds);
}

#[test]
fn folds_portable_matches_the_portable_run_in_f64() {
    folds_runs::<f64>(Oracle::PortableRun, emitted::folds_portable);
}

/// Measured worst envelope ratio: 14.0; pinned at 32.
#[test]
fn folds_portable_stays_near_the_interpreter_in_f64() {
    folds_runs::<f64>(Oracle::Near { bound: 32.0 }, emitted::folds_portable);
}

#[test]
fn folds_portable_matches_the_portable_run_in_f32() {
    folds_runs::<f32>(Oracle::PortableRun, emitted::folds_portable);
}

/// Measured worst envelope ratio: 10.1; pinned at 24.
#[test]
fn folds_portable_stays_near_the_interpreter_in_f32() {
    folds_runs::<f32>(Oracle::Near { bound: 24.0 }, emitted::folds_portable);
}

#[test]
fn degenerate_conforms_in_f64() {
    degenerate_runs::<f64>(Oracle::Exact, emitted::degenerate);
}

#[test]
fn degenerate_conforms_in_f32() {
    degenerate_runs::<f32>(Oracle::Exact, emitted::degenerate);
}

#[test]
fn degenerate_portable_matches_the_portable_run_in_f64() {
    degenerate_runs::<f64>(Oracle::PortableRun, emitted::degenerate_portable);
}

/// Measured worst envelope ratio: 0, every result exact; pinned at 0.
#[test]
fn degenerate_portable_stays_near_the_interpreter_in_f64() {
    degenerate_runs::<f64>(Oracle::Near { bound: 0.0 }, emitted::degenerate_portable);
}

#[test]
fn degenerate_portable_matches_the_portable_run_in_f32() {
    degenerate_runs::<f32>(Oracle::PortableRun, emitted::degenerate_portable);
}

/// Measured worst envelope ratio: 0, every result exact; pinned at 0.
#[test]
fn degenerate_portable_stays_near_the_interpreter_in_f32() {
    degenerate_runs::<f32>(Oracle::Near { bound: 0.0 }, emitted::degenerate_portable);
}

#[test]
fn degenerate_lookups_conform_in_f64() {
    degenerate_lookups_runs::<f64>(Oracle::Exact, emitted::degenerate_lookups);
}

#[test]
fn degenerate_lookups_conform_in_f32() {
    degenerate_lookups_runs::<f32>(Oracle::Exact, emitted::degenerate_lookups);
}

#[test]
fn named_conforms_in_f64() {
    named_runs::<f64>(Oracle::Exact, emitted::named);
}

#[test]
fn named_conforms_in_f32() {
    named_runs::<f32>(Oracle::Exact, emitted::named);
}

#[test]
fn named_portable_matches_the_portable_run_in_f64() {
    named_runs::<f64>(Oracle::PortableRun, emitted::named_portable);
}

/// Measured worst envelope ratio: 0.75; pinned at 2.
#[test]
fn named_portable_stays_near_the_interpreter_in_f64() {
    named_runs::<f64>(Oracle::Near { bound: 2.0 }, emitted::named_portable);
}

#[test]
fn named_portable_matches_the_portable_run_in_f32() {
    named_runs::<f32>(Oracle::PortableRun, emitted::named_portable);
}

/// Measured worst envelope ratio: 0.45; pinned at 1.
#[test]
fn named_portable_stays_near_the_interpreter_in_f32() {
    named_runs::<f32>(Oracle::Near { bound: 1.0 }, emitted::named_portable);
}

#[test]
fn reordered_conforms_in_f64() {
    reordered_runs::<f64>(Oracle::Exact, emitted::reordered);
}

#[test]
fn reordered_conforms_in_f32() {
    reordered_runs::<f32>(Oracle::Exact, emitted::reordered);
}

#[test]
fn an_emitted_slice_answers_the_whole_plan_in_f64() {
    sliced_runs::<f64>(Numerics::Exact, emitted::sliced);
}

#[test]
fn an_emitted_slice_answers_the_whole_plan_in_f32() {
    sliced_runs::<f32>(Numerics::Exact, emitted::sliced);
}

#[test]
fn a_portable_emitted_slice_answers_the_whole_portable_plan_in_f64() {
    sliced_runs::<f64>(Numerics::Portable, emitted::sliced_portable);
}

#[test]
fn a_portable_emitted_slice_answers_the_whole_portable_plan_in_f32() {
    sliced_runs::<f32>(Numerics::Portable, emitted::sliced_portable);
}

#[test]
fn slot_pad_conforms_in_f64() {
    slot_pad_runs::<f64>(Oracle::Exact, emitted::slot_pad);
}

#[test]
fn slot_pad_conforms_in_f32() {
    slot_pad_runs::<f32>(Oracle::Exact, emitted::slot_pad);
}

#[test]
fn slot_gather_conforms_in_f64() {
    slot_gather_runs::<f64>(Oracle::Exact, emitted::slot_gather);
}

#[test]
fn slot_gather_conforms_in_f32() {
    slot_gather_runs::<f32>(Oracle::Exact, emitted::slot_gather);
}

#[test]
fn slot_fold_conforms_in_f64() {
    slot_fold_runs::<f64>(Oracle::Exact, emitted::slot_fold);
}

#[test]
fn slot_fold_conforms_in_f32() {
    slot_fold_runs::<f32>(Oracle::Exact, emitted::slot_fold);
}

#[test]
fn slot_scatter_conforms_in_f64() {
    slot_scatter_runs::<f64>(Oracle::Exact, emitted::slot_scatter);
}

#[test]
fn slot_scatter_conforms_in_f32() {
    slot_scatter_runs::<f32>(Oracle::Exact, emitted::slot_scatter);
}

#[test]
fn slot_skip_conforms_in_f64() {
    slot_skip_runs::<f64>(Oracle::Exact, emitted::slot_skip);
}

#[test]
fn slot_skip_conforms_in_f32() {
    slot_skip_runs::<f32>(Oracle::Exact, emitted::slot_skip);
}

#[test]
fn slot_deferred_conforms_in_f64() {
    slot_deferred_runs::<f64>(Oracle::Exact, emitted::slot_deferred);
}

#[test]
fn slot_deferred_conforms_in_f32() {
    slot_deferred_runs::<f32>(Oracle::Exact, emitted::slot_deferred);
}

#[test]
fn slot_view_conforms_in_f64() {
    slot_view_runs::<f64>(Oracle::Exact, emitted::slot_view);
}

#[test]
fn slot_view_conforms_in_f32() {
    slot_view_runs::<f32>(Oracle::Exact, emitted::slot_view);
}

#[test]
fn slot_sum_conforms_in_f64() {
    slot_sum_runs::<f64>(Oracle::Exact, emitted::slot_sum);
}

#[test]
fn slot_sum_conforms_in_f32() {
    slot_sum_runs::<f32>(Oracle::Exact, emitted::slot_sum);
}

#[test]
fn deep_conforms_in_f64() {
    deep_runs::<f64>(Oracle::Exact, emitted::deep);
}

#[test]
fn deep_conforms_in_f32() {
    deep_runs::<f32>(Oracle::Exact, emitted::deep);
}

/// A stack overflow kills the whole test binary instead of failing
/// this test.
#[test]
fn a_deep_function_runs_on_a_small_stack_in_f64() {
    deep_runs_on_a_small_stack::<f64>(emitted::deep);
}

/// A stack overflow kills the whole test binary instead of failing
/// this test.
#[test]
fn a_deep_function_runs_on_a_small_stack_in_f32() {
    deep_runs_on_a_small_stack::<f32>(emitted::deep);
}

#[test]
#[should_panic(expected = "emit it again from the current plan")]
fn sources_of_another_structure_are_refused() {
    let other = cases::scalars::<f64>();
    let sources = other.exact_plan().sources(&other.network.parameters());
    let input = feed::<f64, 32>(0, 0);
    let _ = emitted::mlp_relu(&sources, &input);
}

#[test]
fn sources_from_a_second_recording_are_accepted() {
    let first = cases::wide::<f64>();
    let second = cases::wide::<f64>();
    let plan = second.exact_plan();
    assert_eq!(first.exact_plan().fingerprint(), plan.fingerprint());
    let parameters = &parameter_sets(&second)[1];
    let sources = plan.sources(parameters);
    let input = feed::<f64, 60>(1, 0);
    let output = emitted::wide(&sources, &input);
    let first_parameters = &parameter_sets(&first)[1];
    assert_conforms(
        "wide, packed from a second recording",
        &first,
        &first.exact_plan(),
        first_parameters,
        &[Feed::Elements(input.to_vec())],
        &[&output],
    );
}

#[test]
fn calls_are_pure_and_reentrant() {
    let case = cases::mlp_tanh_batch::<f64>();
    let sources = case.exact_plan().sources(&case.network.parameters());
    let first = feed::<f64, 32>(0, 0);
    let second = feed::<f64, 32>(1, 0);
    let bits = |(output, hidden): ([f64; 12], [f64; 64])| -> Vec<u64> {
        output
            .iter()
            .chain(&hidden)
            .map(|value| value.to_bits())
            .collect()
    };
    let once = bits(emitted::mlp_tanh_batch(&sources, &first));
    let again = bits(emitted::mlp_tanh_batch(&sources, &first));
    assert_eq!(once, again, "a second call with the same arguments differs");
    let other = bits(emitted::mlp_tanh_batch(&sources, &second));
    assert_ne!(once, other, "the two inputs are meant to differ");
    let after = bits(emitted::mlp_tanh_batch(&sources, &first));
    assert_eq!(
        once, after,
        "a call with another input disturbed the next one"
    );
    let other_again = bits(emitted::mlp_tanh_batch(&sources, &second));
    assert_eq!(other, other_again);
}

thread_local! {
    /// The number of allocations this thread has asked for.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, counting every allocation per thread.
///
/// Counting per thread keeps the measurement of one test exact while
/// other tests allocate on other threads.
struct Counting;

impl Counting {
    /// Counts one allocation on the current thread. During thread
    /// teardown the counter may already be gone, and the count is
    /// skipped.
    fn count() {
        let _ = ALLOCATIONS.try_with(|allocations| allocations.set(allocations.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with its arguments
// unchanged; counting touches only a const-initialized thread-local
// `Cell`, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::count();
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::count();
        // SAFETY: the caller upholds `GlobalAlloc::alloc_zeroed`'s
        // contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        Self::count();
        // SAFETY: the caller upholds `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(pointer, layout, size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Returns how many allocations the current thread has asked for.
fn allocations() -> usize {
    ALLOCATIONS.with(Cell::get)
}

#[test]
fn a_call_allocates_nothing() {
    let before = allocations();
    drop(black_box(vec![0u8; 16]));
    assert!(allocations() > before, "the allocation counter is live");

    let case = cases::mlp_relu::<f64>();
    let sources = case.exact_plan().sources(&case.network.parameters());
    let input = feed::<f64, 32>(0, 0);
    let before = allocations();
    let output = emitted::mlp_relu(black_box(&sources), black_box(&input));
    let after = allocations();
    black_box(output);
    assert_eq!(
        after - before,
        0,
        "a call of the emitted function allocated"
    );
}

#[test]
fn an_emitted_training_step_allocates_nothing() {
    let case = cases::training::<f64>();
    let sources = case.exact_plan().sources(&case.network.parameters());
    let input = feed::<f64, 32>(0, 0);
    let target = feed::<f64, 12>(0, 1);
    let before = allocations();
    let step = emitted::training(black_box(&sources), black_box(&input), black_box(&target));
    let after = allocations();
    black_box(step);
    assert_eq!(after - before, 0, "a loss-and-gradients call allocated");
}

#[test]
#[should_panic(expected = "a selection index is outside the vocabulary")]
fn a_gathered_index_outside_the_vocabulary_is_refused() {
    let case = cases::embedding::<f64>();
    let sources = case.exact_plan().sources(&case.network.parameters());
    let _ = emitted::embedding(&sources, &[1, 7, 2, 3]);
}

#[test]
#[should_panic(expected = "a selection index is outside the vocabulary")]
fn a_scattered_index_outside_the_vocabulary_is_refused() {
    // The `lookups` function scatters by its fed selection before it
    // gathers by it, so the scatter's check is the one that fires.
    let case = cases::lookups::<f64>();
    let sources = case.exact_plan().sources(&case.network.parameters());
    let _ = emitted::lookups(&sources, &[4]);
}

#[test]
fn an_embedding_call_allocates_nothing() {
    let case = cases::embedding::<f64>();
    let sources = case.exact_plan().sources(&case.network.parameters());
    let tokens = TOKENS[0];
    let before = allocations();
    let step = emitted::embedding(black_box(&sources), black_box(&tokens));
    let after = allocations();
    black_box(step);
    assert_eq!(
        after - before,
        0,
        "a call with gathers and scatters allocated"
    );
}

#[test]
fn sources_serve_either_reading() {
    let case = cases::elementwise::<f64>();
    let parameters = &parameter_sets(&case)[1];
    let exact = case.exact_plan().sources(parameters);
    let portable = case.portable_plan().sources(parameters);
    assert_eq!(exact.fingerprint(), portable.fingerprint());
    let left = feed::<f64, 12>(1, 0);
    let right = feed::<f64, 12>(1, 1);
    let bits = |arrays: Vec<Vec<f64>>| -> Vec<u64> {
        arrays
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect()
    };
    let exact_by_exact = bits(arrays!(emitted::elementwise(&exact, &left, &right); 0, 1, 2, 3));
    let exact_by_portable =
        bits(arrays!(emitted::elementwise(&portable, &left, &right); 0, 1, 2, 3));
    assert_eq!(
        exact_by_exact, exact_by_portable,
        "the exact function read the portable block differently"
    );
    let portable_by_portable =
        bits(arrays!(emitted::elementwise_portable(&portable, &left, &right); 0, 1, 2, 3));
    let portable_by_exact =
        bits(arrays!(emitted::elementwise_portable(&exact, &left, &right); 0, 1, 2, 3));
    assert_eq!(
        portable_by_portable, portable_by_exact,
        "the portable function read the exact block differently"
    );
}

#[test]
fn a_portable_tanh_call_allocates_nothing() {
    let case = cases::mlp_tanh_batch::<f64>();
    let sources = case.portable_plan().sources(&case.network.parameters());
    let input = feed::<f64, 32>(0, 0);
    let before = allocations();
    let output = emitted::mlp_tanh_batch_portable(black_box(&sources), black_box(&input));
    let after = allocations();
    black_box(output);
    assert_eq!(after - before, 0, "a call with portable maps allocated");
}
