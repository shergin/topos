//! The dense matrix-multiplication job and its slice-path kernels.
//!
//! The logical-access path reads every element through
//! `Layout::storage_index` — a per-axis unravel on each access — which
//! costs two orders of magnitude at any size. These kernels read the
//! same elements through the backing slice with precomputed stride
//! arithmetic instead. They change memory access only, never
//! arithmetic: every output element accumulates its terms in
//! ascending inner-index order, seeded from the first term exactly
//! like the logical path, so the two paths answer bit-identically.
//!
//! There is no explicit SIMD and no dispatch to special instructions
//! here; the loops are shaped so the compiler's auto-vectorizer is
//! *allowed* to emit them. Every output element owns an independent
//! accumulator, so vectorizing across columns reorders no
//! floating-point sum — vectorization stays legal under strict IEEE
//! semantics, with no fast math and no loss of the bit parity above.
//!
//! The kernel carries a *tile* of adjacent output columns through the
//! whole inner axis at once. The tile is a fixed-size array, which
//! the compiler keeps in vector registers; a row of accumulators in a
//! buffer would instead be loaded and stored at every inner step,
//! and that traffic, not the arithmetic, is what bounds a small
//! product. A tile reads the right operand in a narrow strip from
//! top to bottom, so once that operand's rows are far apart the
//! kernel streams them whole instead, one accumulator row at a time.
//! The two walks differ in memory access alone and answer the same
//! bits.
//!
//! The same kernel serves the interpreter through [`multiply`] and
//! callers that own their buffers through [`multiply_into`], so every
//! reading of a product shares one accumulation order by
//! construction.

use crate::Numerics;

use super::{Differentiable, Elementary};

/// One dense matrix-multiplication job: `m x k` times `k x n`, each
/// operand a spanning slice read through two strides.
///
/// Element `(i, j)` of `a` lives at
/// `a[i * a_strides[0] + j * a_strides[1]]`; a contiguous operand has
/// strides `[k, 1]`, a transposed view `[1, m]`, a narrowed window a
/// first stride wider than its column count, and a broadcast axis a
/// stride of zero — so views pass through without materializing. The
/// product is contiguous row-major `[m, n]`.
///
/// Tasks are built by `Tensor`'s `matmul` (the constructor validates
/// that each slice spans its matrix under its strides) and read by
/// backend code and by [`Elementary::gemm`](super::Elementary::gemm)
/// implementations. The constructor is public so an out-of-tree
/// element can build the same validated tasks its differential tests
/// need.
#[derive(Debug)]
pub struct GemmTask<'buffers, Element> {
    a: &'buffers [Element],
    b: &'buffers [Element],
    m: usize,
    n: usize,
    k: usize,
    a_strides: [usize; 2],
    b_strides: [usize; 2],
}

impl<'buffers, Element> GemmTask<'buffers, Element> {
    /// Creates a validated task; the first logical element of each
    /// operand is the first element of its slice.
    ///
    /// # Panics
    /// Panics if any extent is zero or a slice does not span its
    /// matrix under its strides.
    pub fn new(
        a: &'buffers [Element],
        a_strides: [usize; 2],
        b: &'buffers [Element],
        b_strides: [usize; 2],
        m: usize,
        k: usize,
        n: usize,
    ) -> Self {
        assert!(
            m > 0 && k > 0 && n > 0,
            "a gemm task needs non-empty extents"
        );
        let a_span = 1 + (m - 1) * a_strides[0] + (k - 1) * a_strides[1];
        assert!(
            a.len() >= a_span,
            "the left operand slice does not span its {m} x {k} matrix"
        );
        let b_span = 1 + (k - 1) * b_strides[0] + (n - 1) * b_strides[1];
        assert!(
            b.len() >= b_span,
            "the right operand slice does not span its {k} x {n} matrix"
        );
        Self {
            a,
            b,
            m,
            n,
            k,
            a_strides,
            b_strides,
        }
    }

    /// Returns the left operand's spanning slice.
    pub fn a(&self) -> &'buffers [Element] {
        self.a
    }

    /// Returns the right operand's spanning slice.
    pub fn b(&self) -> &'buffers [Element] {
        self.b
    }

    /// Returns the number of product rows.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Returns the number of product columns.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Returns the inner (contracted) extent.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Returns the left operand's `(row, column)` element strides.
    pub fn a_strides(&self) -> [usize; 2] {
        self.a_strides
    }

    /// Returns the right operand's `(row, column)` element strides.
    pub fn b_strides(&self) -> [usize; 2] {
        self.b_strides
    }
}

impl<Element: Elementary> GemmTask<'_, Element> {
    /// Offers the task to the element's [`gemm`](Elementary::gemm)
    /// hook under `numerics`, which for `f32` and `f64` is the compiled
    /// backend chain, and writes a served product into `product`, a
    /// contiguous row-major `[m, n]` buffer.
    ///
    /// A `false` answer means the hook declined and `product` is
    /// untouched: the caller computes the task itself, with
    /// [`reference::multiply_into`](crate::reference::multiply_into).
    /// The two together are the product of a run of a plan under
    /// `numerics`, for a caller that owns its buffer; a function
    /// written by [`Plan::emit_rust`](crate::Plan::emit_rust) from a
    /// [`Fast`](Numerics::Fast) plan spells them so.
    ///
    /// The hook answers in a buffer of its own, so a served product
    /// costs one allocation and one copy. Both are linear in the
    /// output, and a backend takes only products large enough for the
    /// arithmetic to outweigh them.
    ///
    /// # Panics
    /// Panics if the hook serves the task and `product` does not hold
    /// exactly `m * n` elements, or the hook answers another number of
    /// them.
    #[must_use = "a declined task is still to be computed"]
    pub fn offer(&self, numerics: Numerics, product: &mut [Element]) -> bool {
        let Some(served) = Element::gemm(self, numerics) else {
            return false;
        };
        assert_eq!(
            product.len(),
            self.m * self.n,
            "the product buffer must hold `m * n` elements"
        );
        assert_eq!(
            served.len(),
            product.len(),
            "the `Elementary::gemm` contract requires `rows * columns` elements"
        );
        product.clone_from_slice(&served);
        true
    }
}

/// The widest accumulator tile: how many adjacent output columns the
/// kernel carries through the inner axis at once.
///
/// The width has to be a compile-time constant for the tile to live
/// in registers: with a run-time width the compiler keeps the
/// accumulators on the stack and reloads them at every inner step.
/// Thirty-two `f32` lanes fill eight 128-bit registers, which is
/// about what one floating-point add's latency keeps in flight; the
/// figure was measured on NEON.
const TILE: usize = 32;

/// The furthest apart, in bytes, two consecutive rows of the right
/// operand may sit for the kernel to tile.
///
/// A tile steps down the right operand one row per inner step. Up to
/// a 4 KiB step the tiled walk won at every shape measured. Just past
/// it a single-row product loses a quarter to a third at row widths
/// that are not a multiple of the tile, and from 8 KiB on tiling
/// never wins: reading whole rows in order is twice as fast there and
/// seven times at 16 KiB. The bound is a cost heuristic and never a
/// correctness boundary.
const STEP_LIMIT: usize = 4096;

/// Computes a task's product into a fresh contiguous row-major
/// buffer.
///
/// It is [`multiply_into`] over a buffer it allocates, and is
/// published through [`reference`](crate::reference) as the bitwise
/// oracle an out-of-tree element's `gemm` hook is differentially
/// tested against.
pub fn multiply<Element: Differentiable>(task: &GemmTask<'_, Element>) -> Vec<Element> {
    let mut product = vec![Element::zero(); task.m * task.n];
    multiply_into(task, &mut product);
    product
}

/// Computes a task's product into `product`, a contiguous row-major
/// `[m, n]` buffer, without allocating.
///
/// Every output element owns one accumulator that folds its terms in
/// ascending inner-index order, seeded from the first term, so the
/// per-element summation matches the logical path bit for bit. The
/// accumulators travel in tiles of adjacent columns held in
/// registers, and the tile is as wide as the product allows, up to
/// thirty-two columns.
///
/// The dot-product form was rejected on purpose: with reassociation
/// forbidden by bit parity, a single accumulator over the inner axis
/// is a serial dependency chain the compiler can neither vectorize
/// nor pipeline, while a tile of per-column accumulators keeps every
/// update independent.
///
/// The one exception to "without allocating" is a right operand whose
/// consecutive rows sit more than 4 KiB apart: the kernel then
/// streams that operand row by row through one row of accumulators,
/// which it allocates. That is a right operand of more than a
/// thousand `f32` columns.
///
/// The kernel is always inlined, because its caller often knows the
/// shapes: a function written by
/// [`Plan::emit_rust`](crate::Plan::emit_rust) passes them as
/// literals, and the compiler then keeps the one tile width that
/// applies, with constant trip counts and no bounds checks left to
/// make. That specialization measured a sixth off a small network's
/// whole run.
///
/// # Panics
/// Panics if `product` does not hold exactly `m * n` elements.
#[inline(always)]
pub fn multiply_into<Element: Differentiable>(
    task: &GemmTask<'_, Element>,
    product: &mut [Element],
) {
    assert_eq!(
        product.len(),
        task.m * task.n,
        "the product buffer must hold `m * n` elements"
    );
    if task.b_strides[0].saturating_mul(size_of::<Element>()) > STEP_LIMIT {
        return streamed(task, product);
    }
    match task.n {
        TILE.. => tiled::<Element, TILE>(task, product),
        16.. => tiled::<Element, 16>(task, product),
        8.. => tiled::<Element, 8>(task, product),
        4.. => tiled::<Element, 4>(task, product),
        2.. => tiled::<Element, 2>(task, product),
        _ => tiled::<Element, 1>(task, product),
    }
}

/// Computes the product in tiles of `WIDTH` adjacent columns; the
/// caller guarantees `WIDTH <= n`.
///
/// Tiles are the outer loop and rows the inner one, so the strip of
/// the right operand a tile reads stays in cache for every row that
/// multiplies against it.
#[inline(always)]
fn tiled<Element: Differentiable, const WIDTH: usize>(
    task: &GemmTask<'_, Element>,
    product: &mut [Element],
) {
    for start in (0..task.n).step_by(WIDTH) {
        // The last tile backs up to end flush with the row instead of
        // narrowing. The columns it shares with the tile before are
        // computed twice to the same bits, because every column is a
        // pure function of the operands; that costs less than a
        // narrower tile, whose time is bound by the inner axis, not
        // by its width.
        let column = start.min(task.n - WIDTH);
        for row in 0..task.m {
            let tile = accumulated::<Element, WIDTH>(task, row, column);
            let output = &mut product[row * task.n + column..][..WIDTH];
            for (element, total) in output.iter_mut().zip(tile) {
                *element = Element::demote(total);
            }
        }
    }
}

/// Returns the accumulated totals of output row `row` for the `WIDTH`
/// columns starting at `column`.
///
/// The tile is seeded with the first term of every product: a generic
/// element has no zero to start from, and a float zero would break
/// parity — `0.0 + -0.0` answers `+0.0`, so a zero-seeded accumulator
/// flips the sign of an all negative-zero sum that the logical path
/// keeps negative. Terms promote into the element's declared
/// `Accumulator` (its own type for the IEEE singles) and the caller
/// demotes each total once.
///
/// When the right operand's rows are contiguous the inner loop runs
/// over a plain slice and vectorizes; a strided right operand (a
/// transposed one, most often) reads each lane through the stride,
/// which is the measured cost of that case.
#[inline(always)]
fn accumulated<Element: Differentiable, const WIDTH: usize>(
    task: &GemmTask<'_, Element>,
    row: usize,
    column: usize,
) -> [Element::Accumulator; WIDTH] {
    let a_row_start = row * task.a_strides[0];
    let a_first = task.a[a_row_start].promote();
    if task.b_strides[1] == 1 {
        let b_row = &task.b[column..][..WIDTH];
        let mut tile: [Element::Accumulator; WIDTH] =
            std::array::from_fn(|lane| a_first.clone() * b_row[lane].promote());
        for step in 1..task.k {
            let a_value = task.a[a_row_start + step * task.a_strides[1]].promote();
            let b_row = &task.b[step * task.b_strides[0] + column..][..WIDTH];
            for (total, b_element) in tile.iter_mut().zip(b_row) {
                *total = total.clone() + a_value.clone() * b_element.promote();
            }
        }
        return tile;
    }
    let b_column_start = column * task.b_strides[1];
    let mut tile: [Element::Accumulator; WIDTH] = std::array::from_fn(|lane| {
        a_first.clone() * task.b[b_column_start + lane * task.b_strides[1]].promote()
    });
    for step in 1..task.k {
        let a_value = task.a[a_row_start + step * task.a_strides[1]].promote();
        let b_start = step * task.b_strides[0] + b_column_start;
        for (lane, total) in tile.iter_mut().enumerate() {
            *total = total.clone()
                + a_value.clone() * task.b[b_start + lane * task.b_strides[1]].promote();
        }
    }
    tile
}

/// Computes the product one output row at a time, folding whole rows
/// of the right operand into a row of accumulators: the walk for a
/// right operand too widely spaced to tile.
///
/// It reads the right operand in order, once per output row, which is
/// what the hardware prefetches best; the accumulator row lives in a
/// buffer and is loaded and stored at every inner step.
fn streamed<Element: Differentiable>(task: &GemmTask<'_, Element>, product: &mut [Element]) {
    let mut accumulators: Vec<Element::Accumulator> = Vec::with_capacity(task.n);
    for (row, output) in product.chunks_exact_mut(task.n).enumerate() {
        let a_row_start = row * task.a_strides[0];
        let a_first = task.a[a_row_start].promote();
        seed_row(&mut accumulators, &a_first, task);
        for step in 1..task.k {
            let a_value = task.a[a_row_start + step * task.a_strides[1]].promote();
            accumulate_row(&mut accumulators, &a_value, task, step);
        }
        for (element, total) in output.iter_mut().zip(accumulators.drain(..)) {
            *element = Element::demote(total);
        }
    }
}

/// Appends one seed row, `a_first * b[0, column]` per column, to the
/// accumulator buffer.
fn seed_row<Element: Differentiable>(
    accumulators: &mut Vec<Element::Accumulator>,
    a_first: &Element::Accumulator,
    task: &GemmTask<'_, Element>,
) {
    if task.b_strides[1] == 1 {
        let b_row = &task.b[..task.n];
        accumulators.extend(
            b_row
                .iter()
                .map(|b_element| a_first.clone() * b_element.promote()),
        );
        return;
    }
    accumulators.extend(
        (0..task.n).map(|column| a_first.clone() * task.b[column * task.b_strides[1]].promote()),
    );
}

/// Folds one inner step into an accumulator row:
/// `output[column] += a_value * b[step, column]` for every column.
fn accumulate_row<Element: Differentiable>(
    output: &mut [Element::Accumulator],
    a_value: &Element::Accumulator,
    task: &GemmTask<'_, Element>,
    step: usize,
) {
    let b_row_start = step * task.b_strides[0];
    if task.b_strides[1] == 1 {
        let b_row = &task.b[b_row_start..b_row_start + task.n];
        for (output_element, b_element) in output.iter_mut().zip(b_row) {
            *output_element = output_element.clone() + a_value.clone() * b_element.promote();
        }
        return;
    }
    for (column, output_element) in output.iter_mut().enumerate() {
        *output_element = output_element.clone()
            + a_value.clone() * task.b[b_row_start + column * task.b_strides[1]].promote();
    }
}

#[cfg(test)]
#[path = "tests/gemm_tests.rs"]
mod tests;
