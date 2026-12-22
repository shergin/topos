//! The run half of the Rust emission suite: the functions checked in
//! under `tests/emitted/` are compiled into this target and must
//! return, bit for bit, what `Network::forward` computes for the same
//! sources and inputs.
//!
//! Every case runs over several input vectors, among them one seeded
//! with infinities, NaNs, and signed zeros, and over two parameter
//! sets: the recorded initials and a remapped copy, so a function
//! that read the initials instead of its sources would differ. Cases
//! run in `f64` and in `f32`, because one emitted text serves both.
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
        "/tests/emitted/elementwise.rs"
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
        "/tests/emitted/scalars.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/wide.rs"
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
        "/tests/emitted/embedding.rs"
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
        "/tests/emitted/degenerate.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/emitted/degenerate_lookups.rs"
    ));
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::array;
use std::cell::Cell;
use std::hint::black_box;

use topos::{Parameters, Plan, Sources, Tensor};

use cases::{Case, Literal};

/// An element whose results are compared by their bits.
trait Bits: Literal + Copy {
    /// Returns the element's bit pattern, widened to 64 bits.
    fn bits(self) -> u64;
}

impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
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
    let fed = || {
        case.inputs.iter().zip(feeds).map(|(&symbol, feed)| {
            let shape = network.node(symbol).shape().clone();
            let payload = match feed {
                Feed::Elements(elements) => Tensor::new(shape, elements.clone()),
                Feed::Rows(rows) => Tensor::selection(rows.clone(), shape.axes()[1], E::from(1.0)),
            };
            (symbol, payload)
        })
    };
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

/// Runs `call` over every parameter set and every feed of `case`, and
/// asserts each call conforms.
///
/// `call` receives the packed sources and the feed index, and returns
/// the inputs it passed and the arrays the function returned.
fn assert_case_conforms<E: Bits>(
    subject: &str,
    case: &Case<E>,
    mut call: impl FnMut(&Sources<E>, usize) -> (Vec<Feed<E>>, Vec<Vec<E>>),
) {
    let plan = case.plan();
    let exact = case.exact_plan();
    for (set, parameters) in parameter_sets(case).iter().enumerate() {
        let sources = plan.sources(parameters);
        for feed in 0..FEEDS {
            let (inputs, returned) = call(&sources, feed);
            let returned: Vec<&[E]> = returned.iter().map(Vec::as_slice).collect();
            let subject = format!("{subject}, parameter set {set}, feed {feed}");
            assert_conforms(&subject, case, &exact, parameters, &inputs, &returned);
        }
    }
}

fn mlp_relu_conforms<E: Bits>() {
    let case = cases::mlp_relu::<E>();
    assert_case_conforms("mlp_relu", &case, |sources, feed| {
        let input = self::feed::<E, 32>(feed, 0);
        let output = emitted::mlp_relu(sources, &input);
        (vec![Feed::Elements(input.to_vec())], vec![output.to_vec()])
    });
}

fn mlp_tanh_batch_conforms<E: Bits>() {
    let case = cases::mlp_tanh_batch::<E>();
    assert_case_conforms("mlp_tanh_batch", &case, |sources, feed| {
        let input = self::feed::<E, 32>(feed, 0);
        let (output, hidden) = emitted::mlp_tanh_batch(sources, &input);
        (
            vec![Feed::Elements(input.to_vec())],
            vec![output.to_vec(), hidden.to_vec()],
        )
    });
}

fn elementwise_conforms<E: Bits>() {
    let case = cases::elementwise::<E>();
    assert_case_conforms("elementwise", &case, |sources, feed| {
        let left = self::feed::<E, 12>(feed, 0);
        let right = self::feed::<E, 12>(feed, 1);
        let (combined, logarithmic, power, quotient) = emitted::elementwise(sources, &left, &right);
        let returned = vec![
            combined.to_vec(),
            logarithmic.to_vec(),
            power.to_vec(),
            quotient.to_vec(),
        ];
        (
            vec![
                Feed::Elements(left.to_vec()),
                Feed::Elements(right.to_vec()),
            ],
            returned,
        )
    });
}

fn views_conforms<E: Bits>() {
    let case = cases::views::<E>();
    assert_case_conforms("views", &case, |sources, feed| {
        let input = self::feed::<E, 12>(feed, 0);
        let (folded, blended, sliced, flat, gated, transposed, prefix, echoed, weights) =
            emitted::views(sources, &input);
        let returned = vec![
            folded.to_vec(),
            blended.to_vec(),
            sliced.to_vec(),
            flat.to_vec(),
            gated.to_vec(),
            transposed.to_vec(),
            prefix.to_vec(),
            echoed.to_vec(),
            weights.to_vec(),
        ];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn inputs_only_conforms<E: Bits>() {
    let case = cases::inputs_only::<E>();
    assert_case_conforms("inputs_only", &case, |sources, feed| {
        let left = self::feed::<E, 6>(feed, 0);
        let right = self::feed::<E, 6>(feed, 1);
        let (product, difference) = emitted::inputs_only(sources, &left, &right);
        (
            vec![
                Feed::Elements(left.to_vec()),
                Feed::Elements(right.to_vec()),
            ],
            vec![product.to_vec(), difference.to_vec()],
        )
    });
}

fn scalars_conforms<E: Bits>() {
    let case = cases::scalars::<E>();
    assert_case_conforms("scalars", &case, |sources, feed| {
        let input = self::feed::<E, 1>(feed, 0);
        let target = self::feed::<E, 1>(feed, 1);
        let (squashed, residual) = emitted::scalars(sources, &input, &target);
        (
            vec![
                Feed::Elements(input.to_vec()),
                Feed::Elements(target.to_vec()),
            ],
            vec![squashed.to_vec(), residual.to_vec()],
        )
    });
}

fn wide_conforms<E: Bits>() {
    let case = cases::wide::<E>();
    assert_case_conforms("wide", &case, |sources, feed| {
        let input = self::feed::<E, 60>(feed, 0);
        let output = emitted::wide(sources, &input);
        (vec![Feed::Elements(input.to_vec())], vec![output.to_vec()])
    });
}

fn training_conforms<E: Bits>() {
    let case = cases::training::<E>();
    assert_case_conforms("training", &case, |sources, feed| {
        let input = self::feed::<E, 32>(feed, 0);
        let target = self::feed::<E, 12>(feed, 1);
        let (loss, hidden_weights, hidden_bias, output_weights, output_bias) =
            emitted::training(sources, &input, &target);
        let returned = vec![
            loss.to_vec(),
            hidden_weights.to_vec(),
            hidden_bias.to_vec(),
            output_weights.to_vec(),
            output_bias.to_vec(),
        ];
        (
            vec![
                Feed::Elements(input.to_vec()),
                Feed::Elements(target.to_vec()),
            ],
            returned,
        )
    });
}

fn reductions_conform<E: Bits>() {
    let case = cases::reductions::<E>();
    assert_case_conforms("reductions", &case, |sources, feed| {
        let input = self::feed::<E, 24>(feed, 0);
        let (
            first,
            middle,
            last,
            flat,
            deferred,
            strided,
            reread,
            window,
            mean,
            unit,
            single,
            permuted,
        ) = emitted::reductions(sources, &input);
        let returned = vec![
            first.to_vec(),
            middle.to_vec(),
            last.to_vec(),
            flat.to_vec(),
            deferred.to_vec(),
            strided.to_vec(),
            reread.to_vec(),
            window.to_vec(),
            mean.to_vec(),
            unit.to_vec(),
            single.to_vec(),
            permuted.to_vec(),
        ];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn convolution_conforms<E: Bits>() {
    let case = cases::convolution::<E>();
    assert_case_conforms("convolution", &case, |sources, feed| {
        let image = self::feed::<E, 384>(feed, 0);
        let (pooled, features) = emitted::convolution(sources, &image);
        (
            vec![Feed::Elements(image.to_vec())],
            vec![pooled.to_vec(), features.to_vec()],
        )
    });
}

fn convolution_strided_conforms<E: Bits>() {
    let case = cases::convolution_strided::<E>();
    assert_case_conforms("convolution_strided", &case, |sources, feed| {
        let image = self::feed::<E, 98>(feed, 0);
        let features = emitted::convolution_strided(sources, &image);
        (
            vec![Feed::Elements(image.to_vec())],
            vec![features.to_vec()],
        )
    });
}

fn batched_conforms<E: Bits>() {
    let case = cases::batched::<E>();
    assert_case_conforms("batched", &case, |sources, feed| {
        let query = self::feed::<E, 120>(feed, 0);
        let lone = self::feed::<E, 24>(feed, 1);
        let (mixed, projected, padded, scores) = emitted::batched(sources, &query, &lone);
        let returned = vec![
            mixed.to_vec(),
            projected.to_vec(),
            padded.to_vec(),
            scores.to_vec(),
        ];
        (
            vec![
                Feed::Elements(query.to_vec()),
                Feed::Elements(lone.to_vec()),
            ],
            returned,
        )
    });
}

fn heads_conform<E: Bits>() {
    let case = cases::heads::<E>();
    assert_case_conforms("heads", &case, |sources, feed| {
        let input = self::feed::<E, 12>(feed, 0);
        let (
            rows,
            columns,
            middle,
            reduced_rows,
            reduced_columns,
            probabilities,
            unit,
            attended,
            loss,
            gradient,
        ) = emitted::heads(sources, &input);
        let returned = vec![
            rows.to_vec(),
            columns.to_vec(),
            middle.to_vec(),
            reduced_rows.to_vec(),
            reduced_columns.to_vec(),
            probabilities.to_vec(),
            unit.to_vec(),
            attended.to_vec(),
            loss.to_vec(),
            gradient.to_vec(),
        ];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

#[test]
fn an_emitted_training_step_is_the_oracle_training_step_in_f64() {
    training_conforms::<f64>();
}

#[test]
fn an_emitted_training_step_is_the_oracle_training_step_in_f32() {
    training_conforms::<f32>();
}

#[test]
fn reductions_conform_in_f64() {
    reductions_conform::<f64>();
}

#[test]
fn reductions_conform_in_f32() {
    reductions_conform::<f32>();
}

#[test]
fn convolution_conforms_in_f64() {
    convolution_conforms::<f64>();
}

#[test]
fn convolution_conforms_in_f32() {
    convolution_conforms::<f32>();
}

#[test]
fn convolution_strided_conforms_in_f64() {
    convolution_strided_conforms::<f64>();
}

#[test]
fn convolution_strided_conforms_in_f32() {
    convolution_strided_conforms::<f32>();
}

#[test]
fn batched_conforms_in_f64() {
    batched_conforms::<f64>();
}

#[test]
fn batched_conforms_in_f32() {
    batched_conforms::<f32>();
}

#[test]
fn heads_conform_in_f64() {
    heads_conform::<f64>();
}

#[test]
fn heads_conform_in_f32() {
    heads_conform::<f32>();
}

/// The fed token rows, by feed: repeated rows that accumulate in the
/// scatter, the first and the last row of the vocabulary, and rows
/// all equal.
const TOKENS: [[usize; 4]; FEEDS] = [[3, 6, 3, 0], [0, 0, 0, 0], [6, 5, 4, 3], [6, 6, 0, 6]];

fn embedding_conforms<E: Bits>() {
    let case = cases::embedding::<E>();
    assert_case_conforms("embedding", &case, |sources, feed| {
        let tokens = TOKENS[feed];
        let (output, loss, table, position_table, head) = emitted::embedding(sources, &tokens);
        let returned = vec![
            output.to_vec(),
            loss.to_vec(),
            table.to_vec(),
            position_table.to_vec(),
            head.to_vec(),
        ];
        (vec![Feed::Rows(tokens.to_vec())], returned)
    });
}

fn lookups_conform<E: Bits>() {
    let case = cases::lookups::<E>();
    assert_case_conforms("lookups", &case, |sources, feed| {
        let one = [[2], [0], [3], [1]][feed];
        let (routed, single, strided, ranked, dense, scattered) = emitted::lookups(sources, &one);
        let returned = vec![
            routed.to_vec(),
            single.to_vec(),
            strided.to_vec(),
            ranked.to_vec(),
            dense.to_vec(),
            scattered.to_vec(),
        ];
        (vec![Feed::Rows(one.to_vec())], returned)
    });
}

fn folds_conform<E: Bits>() {
    let case = cases::folds::<E>();
    assert_case_conforms("folds", &case, |sources, feed| {
        let image = self::feed::<E, 98>(feed, 0);
        let (loss, overlapping, dilated, whole, first, first_bias, second, second_bias) =
            emitted::folds(sources, &image);
        let returned = vec![
            loss.to_vec(),
            overlapping.to_vec(),
            dilated.to_vec(),
            whole.to_vec(),
            first.to_vec(),
            first_bias.to_vec(),
            second.to_vec(),
            second_bias.to_vec(),
        ];
        (vec![Feed::Elements(image.to_vec())], returned)
    });
}

#[test]
fn embedding_conforms_in_f64() {
    embedding_conforms::<f64>();
}

#[test]
fn embedding_conforms_in_f32() {
    embedding_conforms::<f32>();
}

#[test]
fn lookups_conform_in_f64() {
    lookups_conform::<f64>();
}

#[test]
fn lookups_conform_in_f32() {
    lookups_conform::<f32>();
}

#[test]
fn folds_conform_in_f64() {
    folds_conform::<f64>();
}

#[test]
fn folds_conform_in_f32() {
    folds_conform::<f32>();
}

fn degenerate_conforms<E: Bits>() {
    let case = cases::degenerate::<E>();
    assert_case_conforms("degenerate", &case, |sources, feed| {
        let input = self::feed::<E, 6>(feed, 0);
        let (
            unit_fold,
            unit_windows,
            unit_sum,
            one_element,
            unit_softmax,
            unit_batch,
            unpadded,
            unchanged,
        ) = emitted::degenerate(sources, &input);
        let returned = vec![
            unit_fold.to_vec(),
            unit_windows.to_vec(),
            unit_sum.to_vec(),
            one_element.to_vec(),
            unit_softmax.to_vec(),
            unit_batch.to_vec(),
            unpadded.to_vec(),
            unchanged.to_vec(),
        ];
        (vec![Feed::Elements(input.to_vec())], returned)
    });
}

fn degenerate_lookups_conform<E: Bits>() {
    let case = cases::degenerate_lookups::<E>();
    assert_case_conforms("degenerate_lookups", &case, |sources, _| {
        let (
            collapsed,
            repeated,
            from_broadcast,
            single,
            broadcast_then_table,
            table_after_broadcast,
            table_then_broadcast,
            broadcast_after_table,
            before_scatter,
            scattered,
            after_scatter,
        ) = emitted::degenerate_lookups(sources);
        let returned = vec![
            collapsed.to_vec(),
            repeated.to_vec(),
            from_broadcast.to_vec(),
            single.to_vec(),
            broadcast_then_table.to_vec(),
            table_after_broadcast.to_vec(),
            table_then_broadcast.to_vec(),
            broadcast_after_table.to_vec(),
            before_scatter.to_vec(),
            scattered.to_vec(),
            after_scatter.to_vec(),
        ];
        (Vec::new(), returned)
    });
}

#[test]
fn degenerate_lookups_conform_in_f64() {
    degenerate_lookups_conform::<f64>();
}

#[test]
fn degenerate_lookups_conform_in_f32() {
    degenerate_lookups_conform::<f32>();
}

#[test]
fn degenerate_conforms_in_f64() {
    degenerate_conforms::<f64>();
}

#[test]
fn degenerate_conforms_in_f32() {
    degenerate_conforms::<f32>();
}

#[test]
fn mlp_relu_conforms_in_f64() {
    mlp_relu_conforms::<f64>();
}

#[test]
fn mlp_relu_conforms_in_f32() {
    mlp_relu_conforms::<f32>();
}

#[test]
fn mlp_tanh_batch_conforms_in_f64() {
    mlp_tanh_batch_conforms::<f64>();
}

#[test]
fn mlp_tanh_batch_conforms_in_f32() {
    mlp_tanh_batch_conforms::<f32>();
}

#[test]
fn elementwise_conforms_in_f64() {
    elementwise_conforms::<f64>();
}

#[test]
fn elementwise_conforms_in_f32() {
    elementwise_conforms::<f32>();
}

#[test]
fn views_conform_in_f64() {
    views_conforms::<f64>();
}

#[test]
fn views_conform_in_f32() {
    views_conforms::<f32>();
}

#[test]
fn inputs_only_conforms_in_f64() {
    inputs_only_conforms::<f64>();
}

#[test]
fn inputs_only_conforms_in_f32() {
    inputs_only_conforms::<f32>();
}

#[test]
fn scalars_conform_in_f64() {
    scalars_conforms::<f64>();
}

#[test]
fn scalars_conform_in_f32() {
    scalars_conforms::<f32>();
}

#[test]
fn wide_conforms_in_f64() {
    wide_conforms::<f64>();
}

#[test]
fn wide_conforms_in_f32() {
    wide_conforms::<f32>();
}

#[test]
#[should_panic(expected = "emit it again from the current plan")]
fn sources_of_another_structure_are_refused() {
    let other = cases::scalars::<f64>();
    let sources = other.plan().sources(&other.network.parameters());
    let input = feed::<f64, 32>(0, 0);
    let _ = emitted::mlp_relu(&sources, &input);
}

#[test]
fn sources_from_a_second_recording_are_accepted() {
    let first = cases::wide::<f64>();
    let second = cases::wide::<f64>();
    let plan = second.plan();
    assert_eq!(first.plan().fingerprint(), plan.fingerprint());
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
    let sources = case.plan().sources(&case.network.parameters());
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
    let sources = case.plan().sources(&case.network.parameters());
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
    let sources = case.plan().sources(&case.network.parameters());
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
    let sources = case.plan().sources(&case.network.parameters());
    let _ = emitted::embedding(&sources, &[1, 7, 2, 3]);
}

#[test]
#[should_panic(expected = "a selection index is outside the vocabulary")]
fn a_scattered_index_outside_the_vocabulary_is_refused() {
    // The `lookups` function scatters by its fed selection before it
    // gathers by it, so the scatter's check is the one that fires.
    let case = cases::lookups::<f64>();
    let sources = case.plan().sources(&case.network.parameters());
    let _ = emitted::lookups(&sources, &[4]);
}

#[test]
fn an_embedding_call_allocates_nothing() {
    let case = cases::embedding::<f64>();
    let sources = case.plan().sources(&case.network.parameters());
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
