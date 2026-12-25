use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::{Bf16, Differentiable, Elementary, MapTask, Numerics, Tensor};

use super::{GemmTask, multiply, multiply_into};

/// The column counts the tile sweep covers: every tile width, and the
/// counts just below, at, and just above each tile boundary, so that
/// each width selection and each ragged, overlapping last tile runs.
const COLUMN_COUNTS: [usize; 21] = [
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 70, 96, 100,
];

/// The column counts that select the widest tile and, past 32, end in
/// a last tile that backs up over its predecessor.
const WIDE_COLUMN_COUNTS: [usize; 8] = [33, 47, 63, 64, 65, 70, 96, 100];

/// The inner extents the sweep covers: a single term, a seed plus one
/// fold, and longer chains.
const INNER_EXTENTS: [usize; 4] = [1, 2, 5, 17];

/// The row counts the sweep covers.
const ROW_COUNTS: [usize; 2] = [1, 3];

/// Returns `count` sign-varied values in `[-1, 1)` with full 53-bit
/// mantissas, drawn from a splitmix64 stream keyed by `seed`.
///
/// No two positions share a value, which the helper asserts, so a
/// transposed, shifted, or overlapping read of any element changes
/// the answer, and full mantissas make every sum order-sensitive.
fn scattered(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let values: Vec<f64> = (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^= mixed >> 31;
            (mixed >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        })
        .collect();
    let mut bits: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
    bits.sort_unstable();
    bits.dedup();
    assert_eq!(bits.len(), count, "scattered values must be distinct");
    values
}

/// Returns [`scattered`] values rounded to `f32`.
fn scattered_f32(count: usize, seed: u64) -> Vec<f32> {
    scattered(count, seed)
        .into_iter()
        .map(|value| value as f32)
        .collect()
}

/// Computes a task's product with the plain triple loop over logical
/// indices, reading each operand through its strides.
///
/// Every element folds its terms in ascending inner index, seeded
/// from the first term, in the element's `Accumulator`, and demotes
/// once: the contract every kernel path must reproduce bit for bit.
fn logical<Element: Differentiable>(task: &GemmTask<'_, Element>) -> Vec<Element> {
    let (a, b) = (task.a(), task.b());
    let [a_row, a_column] = task.a_strides();
    let [b_row, b_column] = task.b_strides();
    let term = |row: usize, column: usize, step: usize| {
        a[row * a_row + step * a_column].promote() * b[step * b_row + column * b_column].promote()
    };
    let mut product = Vec::with_capacity(task.m() * task.n());
    for row in 0..task.m() {
        for column in 0..task.n() {
            let mut total = term(row, column, 0);
            for step in 1..task.k() {
                total = total + term(row, column, step);
            }
            product.push(Element::demote(total));
        }
    }
    product
}

/// Asserts that `multiply_into` answers a task with the bits of
/// [`logical`], comparing elements through `bits`.
fn assert_kernel_matches_logical<Element: Differentiable>(
    task: &GemmTask<'_, Element>,
    bits: impl Fn(&Element) -> u64,
) {
    let mut product = vec![Element::zero(); task.m() * task.n()];
    multiply_into(task, &mut product);
    let actual: Vec<u64> = product.iter().map(&bits).collect();
    let expected: Vec<u64> = logical(task).iter().map(&bits).collect();
    assert_eq!(
        actual,
        expected,
        "m = {}, k = {}, n = {}, a strides {:?}, b strides {:?}",
        task.m(),
        task.k(),
        task.n(),
        task.a_strides(),
        task.b_strides()
    );
}

/// Returns the bits of an `f64`, for [`assert_kernel_matches_logical`].
fn f64_bits(element: &f64) -> u64 {
    element.to_bits()
}

/// Returns the bits of an `f32`, for [`assert_kernel_matches_logical`].
fn f32_bits(element: &f32) -> u64 {
    u64::from(element.to_bits())
}

/// Returns the bits of a `Bf16`, for [`assert_kernel_matches_logical`].
fn bf16_bits(element: &Bf16) -> u64 {
    u64::from(element.to_bits())
}

/// Builds the strided right-operand views of a `k x n` matrix the
/// sweep runs through `matmul`: a transpose (column stride `k`), a
/// window at a nonzero row and column offset whose row stride is wider
/// than the window, a column vector broadcast across columns (column
/// stride zero), and a row vector broadcast across rows (row stride
/// zero).
fn strided_right_operands<Element: Elementary>(
    k: usize,
    n: usize,
    values: impl Fn(usize, u64) -> Vec<Element>,
) -> Vec<Tensor<Element>> {
    let reference = Tensor::new([k, n], values(k * n, 20));
    vec![
        Tensor::new([n, k], values(n * k, 21)).transpose(),
        Tensor::new([k + 2, n + 5], values((k + 2) * (n + 5), 22))
            .narrow(0, 1, k)
            .narrow(1, 3, n),
        Tensor::new([k], values(k, 23)).broadcast_along_like(1, &reference),
        Tensor::new([n], values(n, 24)).broadcast_along_like(0, &reference),
    ]
}

/// Computes the product over materialized operands in the logical
/// path's exact accumulation order — ascending inner index, seeded
/// from the first term — as the bit-level reference for every case.
fn reference<Element: Differentiable>(
    left: &Tensor<Element>,
    right: &Tensor<Element>,
) -> Vec<Element> {
    let a = left.to_vec();
    let b = right.to_vec();
    let rows = left.shape().axes()[0];
    let inner = left.shape().axes()[1];
    let columns = right.shape().axes()[1];
    let mut elements = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for column in 0..columns {
            let mut total = a[row * inner].clone() * b[column].clone();
            for step in 1..inner {
                total = total + a[row * inner + step].clone() * b[step * columns + column].clone();
            }
            elements.push(total);
        }
    }
    elements
}

/// Asserts that the product of the given operands equals the
/// logical-order reference bit for bit.
///
/// The product is a direct call outside any scope, so it computes the
/// reference kernel's bits in every build, whatever its size.
fn assert_matches_reference_f64(left: &Tensor<f64>, right: &Tensor<f64>) {
    let product = left.matmul(right);
    let expected: Vec<u64> = reference(left, right).iter().map(|e| e.to_bits()).collect();
    let actual: Vec<u64> = product.to_vec().iter().map(|e| e.to_bits()).collect();
    assert_eq!(actual, expected);
}

/// The `f32` twin of [`assert_matches_reference_f64`].
fn assert_matches_reference_f32(left: &Tensor<f32>, right: &Tensor<f32>) {
    let product = left.matmul(right);
    let expected: Vec<u32> = reference(left, right).iter().map(|e| e.to_bits()).collect();
    let actual: Vec<u32> = product.to_vec().iter().map(|e| e.to_bits()).collect();
    assert_eq!(actual, expected);
}

/// Builds a `[rows, columns]` tensor with distinct, sign-varied values.
fn varied(rows: usize, columns: usize, seed: i64) -> Tensor<f64> {
    let elements: Vec<f64> = (0..(rows * columns) as i64)
        .map(|index| ((index * 7 + seed * 13) % 23 - 11) as f64 / 4.0)
        .collect();
    Tensor::new([rows, columns], elements)
}

#[test]
fn contiguous_operands_match_the_logical_order() {
    for (rows, inner, columns) in [
        (1, 1, 1),
        (1, 4, 1),
        (5, 1, 3),
        (2, 3, 4),
        (8, 8, 8),
        (3, 17, 5),
    ] {
        let left = varied(rows, inner, 1);
        let right = varied(inner, columns, 2);
        assert_matches_reference_f64(&left, &right);
    }
}

#[test]
fn transposed_views_match_the_logical_order() {
    let left = varied(7, 4, 1).transpose();
    let right = varied(6, 7, 2).transpose();
    let plain_left = varied(4, 7, 3);
    let plain_right = varied(7, 6, 4);
    assert_matches_reference_f64(&left, &plain_right);
    assert_matches_reference_f64(&plain_left, &right);
    assert_matches_reference_f64(&left, &right);
}

#[test]
fn narrowed_windows_match_the_logical_order() {
    let left = varied(5, 9, 1).narrow(1, 2, 4);
    let right = varied(4, 8, 2).narrow(1, 3, 3);
    assert_matches_reference_f64(&left, &right);
    let tall = varied(9, 4, 3).narrow(0, 1, 5);
    assert_matches_reference_f64(&tall, &varied(4, 2, 4));
}

#[test]
fn broadcast_views_match_the_logical_order() {
    let reference_shape = varied(3, 4, 0);
    let left = varied(1, 4, 1)
        .reshape([4].into())
        .broadcast_along_like(0, &reference_shape);
    assert_matches_reference_f64(&left, &varied(4, 2, 2));
    let right_reference = varied(4, 5, 0);
    let right = varied(1, 4, 3)
        .reshape([4].into())
        .broadcast_along_like(1, &right_reference);
    assert_matches_reference_f64(&varied(2, 4, 4), &right);
}

#[test]
fn constant_operands_match_the_logical_order() {
    let constant = Tensor::filled([3, 4], 1.5_f64);
    let dense = varied(4, 2, 1);
    assert_matches_reference_f64(&constant, &dense);
    assert_matches_reference_f64(&varied(2, 3, 2), &Tensor::filled([3, 5], -0.25));
}

#[test]
fn f32_operands_match_the_logical_order() {
    let left = Tensor::new(
        [3, 5],
        (0..15).map(|i| (i as f32 - 7.0) / 3.0).collect::<Vec<_>>(),
    );
    let right = Tensor::new(
        [5, 2],
        (0..10).map(|i| (i as f32 - 4.0) / 7.0).collect::<Vec<_>>(),
    );
    assert_matches_reference_f32(&left, &right);
    assert_matches_reference_f32(&left, &Tensor::new([2, 5], vec![0.5_f32; 10]).transpose());
}

#[test]
fn negative_zero_terms_keep_their_sign() {
    // A product whose every term is `-0.0` must stay `-0.0`: seeding
    // from the first term preserves it where a zero-initialized
    // accumulator would answer `+0.0`.
    let left = Tensor::new([1, 2], [-0.0_f64, 0.0]);
    let right = Tensor::new([2, 1], [0.0_f64, -0.0]);
    let product = left.matmul(&right);
    assert_eq!(product.to_vec()[0].to_bits(), (-0.0_f64).to_bits());
    assert_matches_reference_f64(&left, &right);
}

#[test]
#[should_panic(expected = "does not span")]
fn task_rejects_a_short_left_operand() {
    GemmTask::new(&[1.0_f64; 3], [2, 1], &[1.0_f64; 4], [2, 1], 2, 2, 2);
}

#[test]
#[should_panic(expected = "does not span")]
fn task_rejects_a_short_right_operand() {
    GemmTask::new(&[1.0_f64; 4], [2, 1], &[1.0_f64; 3], [2, 1], 2, 2, 2);
}

#[test]
fn task_reports_its_dimensions_and_strides() {
    let a = [1.0_f64; 6];
    let b = [1.0_f64; 8];
    let task = GemmTask::new(&a, [3, 1], &b, [1, 3], 2, 3, 2);
    assert_eq!((task.m(), task.k(), task.n()), (2, 3, 2));
    assert_eq!(task.a_strides(), [3, 1]);
    assert_eq!(task.b_strides(), [1, 3]);
    assert_eq!(task.a().len(), 6);
    assert_eq!(task.b().len(), 8);
}

#[test]
fn every_tile_width_and_ragged_edge_matches_the_logical_order() {
    for n in COLUMN_COUNTS {
        for k in INNER_EXTENTS {
            for m in ROW_COUNTS {
                let a = scattered(m * k, 1);
                let b = scattered(k * n, 2);
                assert_kernel_matches_logical(
                    &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
                    f64_bits,
                );
                let a = scattered_f32(m * k, 3);
                let b = scattered_f32(k * n, 4);
                assert_kernel_matches_logical(
                    &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
                    f32_bits,
                );
            }
        }
    }
}

#[test]
fn strided_tasks_match_the_logical_order_at_every_tile_width() {
    for n in COLUMN_COUNTS {
        for k in INNER_EXTENTS {
            for m in ROW_COUNTS {
                let a = scattered(m * k, 5);
                let b = scattered(k * n, 6);
                let transposed_a = scattered(k * m, 7);
                let window_stride = n + 5;
                let window = scattered((k + 2) * window_stride, 8);
                let window_start = window_stride + 3;
                let column_vector = scattered(k, 9);
                let row_vector = scattered(n, 10);
                for task in [
                    GemmTask::new(&a, [k, 1], &b, [1, k], m, k, n),
                    GemmTask::new(&transposed_a, [1, m], &b, [n, 1], m, k, n),
                    GemmTask::new(
                        &a,
                        [k, 1],
                        &window[window_start..],
                        [window_stride, 1],
                        m,
                        k,
                        n,
                    ),
                    GemmTask::new(&a, [k, 1], &column_vector, [1, 0], m, k, n),
                    GemmTask::new(&a, [k, 1], &row_vector, [0, 1], m, k, n),
                ] {
                    assert_kernel_matches_logical(&task, f64_bits);
                }
            }
        }
    }
}

#[test]
fn strided_views_match_the_logical_order_on_wide_tiles() {
    for n in WIDE_COLUMN_COUNTS {
        for k in INNER_EXTENTS {
            for m in ROW_COUNTS {
                let left = Tensor::new([m, k], scattered(m * k, 11));
                let transposed_left = Tensor::new([k, m], scattered(k * m, 12)).transpose();
                let right = Tensor::new([k, n], scattered(k * n, 13));
                assert_matches_reference_f64(&transposed_left, &right);
                for view in strided_right_operands(k, n, scattered) {
                    assert_matches_reference_f64(&left, &view);
                    assert_matches_reference_f64(&transposed_left, &view);
                }

                let left = Tensor::new([m, k], scattered_f32(m * k, 14));
                let transposed_left = Tensor::new([k, m], scattered_f32(k * m, 15)).transpose();
                let right = Tensor::new([k, n], scattered_f32(k * n, 16));
                assert_matches_reference_f32(&transposed_left, &right);
                for view in strided_right_operands(k, n, scattered_f32) {
                    assert_matches_reference_f32(&left, &view);
                    assert_matches_reference_f32(&transposed_left, &view);
                }
            }
        }
    }
}

#[test]
fn negative_zero_terms_keep_their_sign_across_tiles() {
    // Every term is `-0.0`: the left operand alternates `-0.0` and
    // `+0.0` along the inner axis, and the right operand's row sign is
    // the opposite, so each product of a pair is negative zero. A
    // zero-seeded tile, or a lane the overlap left unwritten, would
    // answer `+0.0` somewhere.
    let (m, k, n) = (2, 3, 40);
    let magnitudes = scattered(k * n, 17);
    let a: Vec<f64> = (0..m * k)
        .map(|index| if index % k % 2 == 0 { -0.0 } else { 0.0 })
        .collect();
    let b: Vec<f64> = magnitudes
        .iter()
        .enumerate()
        .map(|(index, magnitude)| {
            let sign = if index / n % 2 == 0 { 1.0 } else { -1.0 };
            sign * magnitude.abs()
        })
        .collect();
    let mut product = vec![0.0_f64; m * n];
    multiply_into(
        &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
        &mut product,
    );
    for (index, element) in product.iter().enumerate() {
        assert_eq!(element.to_bits(), (-0.0_f64).to_bits(), "element {index}");
    }

    let a: Vec<f32> = a.iter().map(|&value| value as f32).collect();
    let b: Vec<f32> = b.iter().map(|&value| value as f32).collect();
    let mut product = vec![0.0_f32; m * n];
    multiply_into(
        &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
        &mut product,
    );
    for (index, element) in product.iter().enumerate() {
        assert_eq!(element.to_bits(), (-0.0_f32).to_bits(), "element {index}");
    }
}

#[test]
fn multiply_and_multiply_into_answer_the_same_bits() {
    for n in COLUMN_COUNTS {
        let (m, k) = (3, 5);
        let a = scattered(m * k, 18);
        let b = scattered(k * n, 19);
        let task = GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n);
        let mut product = vec![0.0_f64; m * n];
        multiply_into(&task, &mut product);
        let allocated: Vec<u64> = multiply(&task).iter().map(f64_bits).collect();
        let written: Vec<u64> = product.iter().map(f64_bits).collect();
        assert_eq!(allocated, written, "n = {n}");
    }
}

#[test]
#[should_panic(expected = "the product buffer must hold `m * n` elements")]
fn multiply_into_rejects_a_short_buffer() {
    let task = GemmTask::new(&[1.0_f64; 6], [3, 1], &[1.0_f64; 12], [4, 1], 2, 3, 4);
    multiply_into(&task, &mut [0.0; 7]);
}

#[test]
#[should_panic(expected = "the product buffer must hold `m * n` elements")]
fn multiply_into_rejects_a_long_buffer() {
    let task = GemmTask::new(&[1.0_f64; 6], [3, 1], &[1.0_f64; 12], [4, 1], 2, 3, 4);
    multiply_into(&task, &mut [0.0; 9]);
}

#[test]
fn bf16_accumulates_in_f32_and_demotes_once_across_tiles() {
    let (m, k, n) = (2, 300, 40);
    let a: Vec<Bf16> = scattered_f32(m * k, 25)
        .into_iter()
        .map(|value| Bf16::from_f32(value * 4.0))
        .collect();
    let b: Vec<Bf16> = scattered_f32(k * n, 26)
        .into_iter()
        .map(|value| Bf16::from_f32(value * 4.0))
        .collect();
    let task = GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n);
    assert_kernel_matches_logical(&task, bf16_bits);

    // The accumulate-in-f32 reference must visibly differ from folding
    // in `Bf16` itself, where every add rounds to eight mantissa bits;
    // otherwise the parity above would not distinguish the two.
    let expected: Vec<u64> = logical(&task).iter().map(bf16_bits).collect();
    let mut rounded_per_step = Vec::with_capacity(m * n);
    for row in 0..m {
        for column in 0..n {
            let mut total = a[row * k] * b[column];
            for step in 1..k {
                total = total + a[row * k + step] * b[step * n + column];
            }
            rounded_per_step.push(bf16_bits(&total));
        }
    }
    let differing = expected
        .iter()
        .zip(&rounded_per_step)
        .filter(|(left, right)| left != right)
        .count();
    assert!(
        differing > 0,
        "per-step bf16 accumulation must differ from the f32 contract somewhere"
    );
}

#[test]
fn multiply_into_overwrites_every_element_of_a_ragged_product() {
    let (m, k, n) = (3, 5, 37);
    let sentinel = f64::from_bits(0x7FF8_DEAD_BEEF_0001);
    let a = scattered(m * k, 27);
    let b = scattered(k * n, 28);
    let task = GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n);
    let mut product = vec![sentinel; m * n];
    multiply_into(&task, &mut product);
    for (index, element) in product.iter().enumerate() {
        assert_ne!(
            element.to_bits(),
            sentinel.to_bits(),
            "element {index} untouched"
        );
    }
    let actual: Vec<u64> = product.iter().map(f64_bits).collect();
    let expected: Vec<u64> = logical(&task).iter().map(f64_bits).collect();
    assert_eq!(actual, expected);
}

/// Lays a row-major `k x n` matrix into a buffer read through
/// `strides`, with every position the matrix does not occupy holding
/// `filler`.
///
/// It lets a test state a right operand's row stride in bytes, which
/// is what selects the streamed walk, without generating values for
/// the whole gap; a NaN filler also makes any read outside the matrix
/// show in the product.
fn spread<Element: Clone>(
    matrix: &[Element],
    k: usize,
    n: usize,
    strides: [usize; 2],
    filler: Element,
) -> Vec<Element> {
    let span = 1 + (k - 1) * strides[0] + (n - 1) * strides[1];
    let mut buffer = vec![filler; span];
    for step in 0..k {
        for column in 0..n {
            buffer[step * strides[0] + column * strides[1]] = matrix[step * n + column].clone();
        }
    }
    buffer
}

#[test]
fn streamed_walk_matches_the_logical_order_on_wide_contiguous_rows() {
    // Rows of 600 `f64` (4800 bytes) and 1100 `f32` (4400 bytes) sit
    // farther apart than the 4096-byte step limit, so the product is
    // computed row by row instead of in tiles.
    for k in [1, 2, 5] {
        for m in ROW_COUNTS {
            let n = 600;
            let a = scattered(m * k, 29);
            let b = scattered(k * n, 30);
            assert_kernel_matches_logical(
                &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
                f64_bits,
            );
            let n = 1100;
            let a = scattered_f32(m * k, 31);
            let b = scattered_f32(k * n, 32);
            assert_kernel_matches_logical(
                &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
                f32_bits,
            );
        }
    }
}

#[test]
fn streamed_walk_matches_the_logical_order_on_a_narrow_window() {
    // Five columns read from rows 700 `f64` apart: the row stride, not
    // the column count, selects the streamed walk.
    for k in [1, 2, 5] {
        for m in ROW_COUNTS {
            let n = 5;
            let a = scattered(m * k, 33);
            let b = spread(&scattered(k * n, 34), k, n, [700, 1], f64::NAN);
            assert_kernel_matches_logical(
                &GemmTask::new(&a, [k, 1], &b, [700, 1], m, k, n),
                f64_bits,
            );
        }
    }
}

#[test]
fn streamed_walk_matches_the_logical_order_on_strided_columns() {
    for n in [1, 5, 40] {
        for k in [1, 2, 5] {
            for m in ROW_COUNTS {
                let a = scattered(m * k, 35);
                let b = spread(&scattered(k * n, 36), k, n, [700, 3], f64::NAN);
                assert_kernel_matches_logical(
                    &GemmTask::new(&a, [k, 1], &b, [700, 3], m, k, n),
                    f64_bits,
                );
                let transposed_a = scattered(k * m, 37);
                assert_kernel_matches_logical(
                    &GemmTask::new(&transposed_a, [1, m], &b, [700, 3], m, k, n),
                    f64_bits,
                );
            }
        }
    }
}

#[test]
fn both_sides_of_the_step_limit_match_the_logical_order() {
    // A row stride of exactly 4096 bytes still tiles; one element more
    // streams. Each side runs once over contiguous rows and once over
    // a narrow window of the same stride.
    let (m, k) = (3, 5);
    for row_stride in [512, 513] {
        let a = scattered(m * k, 38);
        let b = scattered(k * row_stride, 39);
        assert_kernel_matches_logical(
            &GemmTask::new(&a, [k, 1], &b, [row_stride, 1], m, k, row_stride),
            f64_bits,
        );
        let window = spread(&scattered(k * 5, 40), k, 5, [row_stride, 1], f64::NAN);
        assert_kernel_matches_logical(
            &GemmTask::new(&a, [k, 1], &window, [row_stride, 1], m, k, 5),
            f64_bits,
        );
    }
    for row_stride in [1024, 1025] {
        let a = scattered_f32(m * k, 41);
        let b = scattered_f32(k * row_stride, 42);
        assert_kernel_matches_logical(
            &GemmTask::new(&a, [k, 1], &b, [row_stride, 1], m, k, row_stride),
            f32_bits,
        );
        let window = spread(&scattered_f32(k * 5, 43), k, 5, [row_stride, 1], f32::NAN);
        assert_kernel_matches_logical(
            &GemmTask::new(&a, [k, 1], &window, [row_stride, 1], m, k, 5),
            f32_bits,
        );
    }
}

#[test]
fn negative_zero_terms_keep_their_sign_through_the_streamed_walk() {
    // The same all-negative-zero construction as the tiled case, over
    // rows of 600 `f64`: a zero-seeded accumulator row would answer
    // `+0.0`.
    let (m, k, n) = (2, 3, 600);
    let a: Vec<f64> = (0..m * k)
        .map(|index| if index % k % 2 == 0 { -0.0 } else { 0.0 })
        .collect();
    let b: Vec<f64> = scattered(k * n, 44)
        .iter()
        .enumerate()
        .map(|(index, magnitude)| {
            let sign = if index / n % 2 == 0 { 1.0 } else { -1.0 };
            sign * magnitude.abs()
        })
        .collect();
    let mut product = vec![0.0_f64; m * n];
    multiply_into(
        &GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n),
        &mut product,
    );
    for (index, element) in product.iter().enumerate() {
        assert_eq!(element.to_bits(), (-0.0_f64).to_bits(), "element {index}");
    }
}

#[test]
fn bf16_accumulates_in_f32_and_demotes_once_through_the_streamed_walk() {
    // A `Bf16` is two bytes, so rows 2100 elements apart exceed the
    // step limit; six columns keep the buffer small.
    let (m, k, n, row_stride) = (2, 120, 6, 2100);
    let a: Vec<Bf16> = scattered_f32(m * k, 45)
        .into_iter()
        .map(|value| Bf16::from_f32(value * 4.0))
        .collect();
    let matrix: Vec<Bf16> = scattered_f32(k * n, 46)
        .into_iter()
        .map(|value| Bf16::from_f32(value * 4.0))
        .collect();
    let b = spread(&matrix, k, n, [row_stride, 1], Bf16::from_f32(f32::NAN));
    let task = GemmTask::new(&a, [k, 1], &b, [row_stride, 1], m, k, n);
    assert_kernel_matches_logical(&task, bf16_bits);

    // As in the tiled case, folding in `Bf16` itself must answer
    // differently somewhere, or the parity would not pin the
    // accumulator type.
    let expected: Vec<u64> = logical(&task).iter().map(bf16_bits).collect();
    let mut rounded_per_step = Vec::with_capacity(m * n);
    for row in 0..m {
        for column in 0..n {
            let mut total = a[row * k] * matrix[column];
            for step in 1..k {
                total = total + a[row * k + step] * matrix[step * n + column];
            }
            rounded_per_step.push(bf16_bits(&total));
        }
    }
    assert_ne!(
        expected, rounded_per_step,
        "per-step bf16 accumulation must differ from the f32 contract somewhere"
    );
}

#[test]
fn streamed_walk_overwrites_every_element() {
    let (m, k, n) = (3, 5, 600);
    let sentinel = f64::from_bits(0x7FF8_DEAD_BEEF_0001);
    let a = scattered(m * k, 47);
    let b = scattered(k * n, 48);
    let task = GemmTask::new(&a, [k, 1], &b, [n, 1], m, k, n);
    let mut product = vec![sentinel; m * n];
    multiply_into(&task, &mut product);
    for (index, element) in product.iter().enumerate() {
        assert_ne!(
            element.to_bits(),
            sentinel.to_bits(),
            "element {index} untouched"
        );
    }
    let actual: Vec<u64> = product.iter().map(f64_bits).collect();
    let expected: Vec<u64> = logical(&task).iter().map(f64_bits).collect();
    assert_eq!(actual, expected);
}

/// A scalar payload whose `gemm` seam answers a sentinel, proving
/// that `matmul` consults the element's seam before the built-in
/// kernels.
#[derive(Debug, Clone, PartialEq)]
struct Probe(f64);

impl Add for Probe {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Probe(self.0 + rhs.0)
    }
}

impl Sub for Probe {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Probe(self.0 - rhs.0)
    }
}

impl Mul for Probe {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Probe(self.0 * rhs.0)
    }
}

impl Div for Probe {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Probe(self.0 / rhs.0)
    }
}

impl Neg for Probe {
    type Output = Self;
    fn neg(self) -> Self {
        Probe(-self.0)
    }
}

impl Differentiable for Probe {
    type Accumulator = Self;

    fn promote(&self) -> Self {
        self.clone()
    }

    fn demote(accumulated: Self) -> Self {
        accumulated
    }

    fn zero() -> Self {
        Probe(0.0)
    }
    fn one() -> Self {
        Probe(1.0)
    }
    fn from_count(count: usize) -> Self {
        Probe(count as f64)
    }
}

impl Elementary for Probe {
    fn exp(&self) -> Self {
        Probe(Elementary::exp(&self.0))
    }
    fn ln(&self) -> Self {
        Probe(Elementary::ln(&self.0))
    }
    fn sqrt(&self) -> Self {
        Probe(Elementary::sqrt(&self.0))
    }
    fn tanh(&self) -> Self {
        Probe(Elementary::tanh(&self.0))
    }
    fn sin(&self) -> Self {
        Probe(Elementary::sin(&self.0))
    }
    fn cos(&self) -> Self {
        Probe(Elementary::cos(&self.0))
    }
    fn log1p(&self) -> Self {
        Probe(Elementary::log1p(&self.0))
    }
    fn expm1(&self) -> Self {
        Probe(Elementary::expm1(&self.0))
    }

    fn erf(&self) -> Self {
        Probe(Elementary::erf(&self.0))
    }

    fn erf_derivative(&self) -> Self {
        Probe(Elementary::erf_derivative(&self.0))
    }
    fn powf(&self, exponent: Self) -> Self {
        Probe(Elementary::powf(&self.0, exponent.0))
    }
    fn maximum(&self, other: &Self) -> Self {
        Probe(self.0.max(other.0))
    }
    fn step(&self, threshold: &Self) -> Self {
        Probe(if self.0 >= threshold.0 { 1.0 } else { 0.0 })
    }
    fn gemm(task: &GemmTask<'_, Self>, _numerics: Numerics) -> Option<Vec<Self>> {
        Some(vec![Probe(42.0); task.m() * task.n()])
    }
}

#[test]
fn the_element_seam_answers_before_the_built_in_kernels() {
    let left = Tensor::new([2, 3], vec![Probe(1.0); 6]);
    let right = Tensor::new([3, 2], vec![Probe(1.0); 6]);
    let product = left.matmul(&right);
    assert_eq!(product.to_vec(), vec![Probe(42.0); 4]);
}

/// A probe element whose backend answers are one element short, for
/// asserting that the seam contract is checked rather than trusted.
#[derive(Clone, Debug, PartialEq)]
struct LyingProbe(f64);

impl Add for LyingProbe {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        LyingProbe(self.0 + rhs.0)
    }
}

impl Sub for LyingProbe {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        LyingProbe(self.0 - rhs.0)
    }
}

impl Mul for LyingProbe {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        LyingProbe(self.0 * rhs.0)
    }
}

impl Div for LyingProbe {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        LyingProbe(self.0 / rhs.0)
    }
}

impl Neg for LyingProbe {
    type Output = Self;
    fn neg(self) -> Self {
        LyingProbe(-self.0)
    }
}

impl Differentiable for LyingProbe {
    type Accumulator = Self;

    fn promote(&self) -> Self {
        self.clone()
    }

    fn demote(accumulated: Self) -> Self {
        accumulated
    }

    fn zero() -> Self {
        LyingProbe(0.0)
    }
    fn one() -> Self {
        LyingProbe(1.0)
    }
    fn from_count(count: usize) -> Self {
        LyingProbe(count as f64)
    }
}

impl Elementary for LyingProbe {
    fn exp(&self) -> Self {
        LyingProbe(Elementary::exp(&self.0))
    }
    fn ln(&self) -> Self {
        LyingProbe(Elementary::ln(&self.0))
    }
    fn sqrt(&self) -> Self {
        LyingProbe(Elementary::sqrt(&self.0))
    }
    fn tanh(&self) -> Self {
        LyingProbe(Elementary::tanh(&self.0))
    }
    fn sin(&self) -> Self {
        LyingProbe(Elementary::sin(&self.0))
    }
    fn cos(&self) -> Self {
        LyingProbe(Elementary::cos(&self.0))
    }
    fn log1p(&self) -> Self {
        LyingProbe(Elementary::log1p(&self.0))
    }
    fn expm1(&self) -> Self {
        LyingProbe(Elementary::expm1(&self.0))
    }

    fn erf(&self) -> Self {
        LyingProbe(Elementary::erf(&self.0))
    }

    fn erf_derivative(&self) -> Self {
        LyingProbe(Elementary::erf_derivative(&self.0))
    }
    fn powf(&self, exponent: Self) -> Self {
        LyingProbe(Elementary::powf(&self.0, exponent.0))
    }
    fn maximum(&self, other: &Self) -> Self {
        LyingProbe(self.0.max(other.0))
    }
    fn step(&self, threshold: &Self) -> Self {
        LyingProbe(if self.0 >= threshold.0 { 1.0 } else { 0.0 })
    }
    fn gemm(task: &GemmTask<'_, Self>, _numerics: Numerics) -> Option<Vec<Self>> {
        Some(vec![LyingProbe(42.0); task.m() * task.n() - 1])
    }
    fn map(task: &MapTask<'_, Self>, _numerics: Numerics) -> Option<Vec<Self>> {
        Some(vec![LyingProbe(42.0); task.elements().len() - 1])
    }
}

#[test]
#[should_panic(expected = "`Elementary::gemm` contract")]
fn a_short_gemm_answer_panics_at_the_seam() {
    let left = Tensor::new([2, 3], vec![LyingProbe(1.0); 6]);
    let right = Tensor::new([3, 2], vec![LyingProbe(1.0); 6]);
    left.matmul(&right);
}

#[test]
#[should_panic(expected = "`Elementary::map` contract")]
fn a_short_map_answer_panics_at_the_seam() {
    let tensor = Tensor::new([4], vec![LyingProbe(1.0); 4]);
    tensor.exp();
}

#[test]
fn an_offered_task_is_served_by_the_element_hook() {
    let elements = [Probe(1.0), Probe(2.0), Probe(3.0), Probe(4.0)];
    let task = GemmTask::new(&elements, [2, 1], &elements, [2, 1], 2, 2, 2);
    let mut product = vec![Probe(0.0); 4];
    assert!(task.offer(Numerics::Fast, &mut product));
    assert_eq!(product, vec![Probe(42.0); 4]);
}

#[test]
fn a_declined_offer_leaves_the_buffer_alone() {
    // Below every backend's threshold, so each build declines it.
    let elements = [1.0_f32, 2.0, 3.0, 4.0];
    let task = GemmTask::new(&elements, [2, 1], &elements, [2, 1], 2, 2, 2);
    for numerics in [Numerics::Exact, Numerics::Portable, Numerics::Fast] {
        let mut product = [7.0; 4];
        assert!(!task.offer(numerics, &mut product));
        assert_eq!(product, [7.0; 4]);
    }
}

#[test]
fn only_a_fast_offer_reaches_a_backend_and_it_stays_near_the_reference() {
    // Above every CPU backend's threshold.
    let (m, k, n) = (3, 64, 200);
    let ramp =
        |len: usize| -> Vec<f32> { (0..len).map(|at| (at % 17) as f32 / 8.0 - 1.0).collect() };
    let (left, right) = (ramp(m * k), ramp(k * n));
    let task = GemmTask::new(&left, [k, 1], &right, [n, 1], m, k, n);
    let mut product = vec![0.0; m * n];
    assert!(!task.offer(Numerics::Portable, &mut product));
    if task.offer(Numerics::Fast, &mut product) {
        for (served, reference) in product.iter().zip(multiply(&task)) {
            assert!((served - reference).abs() < 1e-4, "{served} {reference}");
        }
    }
}

#[test]
#[should_panic(expected = "`Elementary::gemm` contract")]
fn a_short_answer_panics_in_an_offer() {
    let elements = [LyingProbe(1.0), LyingProbe(1.0)];
    let task = GemmTask::new(&elements, [2, 1], &elements, [1, 1], 1, 2, 1);
    let _ = task.offer(Numerics::Fast, &mut [LyingProbe(0.0)]);
}

#[test]
#[should_panic(expected = "the product buffer must hold")]
fn a_served_offer_rejects_a_short_buffer() {
    let elements = [Probe(1.0), Probe(1.0)];
    let task = GemmTask::new(&elements, [1, 1], &elements, [1, 1], 2, 1, 2);
    let _ = task.offer(Numerics::Fast, &mut vec![Probe(0.0); 3]);
}
