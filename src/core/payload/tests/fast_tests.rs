use std::f32::consts::LN_2 as LN_2_F32;
use std::f64::consts::LN_2 as LN_2_F64;

use crate::{Backend, Elementary, Formula, MapOperation, Numerics, Precision, Tensor};

use super::{exp_f32, exp_f64, tanh_f32, tanh_f64};

/// The largest distance from the reference, in units in the last place
/// of the reference value, that any kernel may answer.
const ULP_BOUND: f64 = 2.0;

/// The envelope factor of the accelerated maps: the distance must stay
/// within `4 * EPSILON * (1 + |expected|)`.
const ENVELOPE_FACTOR: f64 = 4.0;

/// How many adjacent floats each structural window spans on either side
/// of its center.
const WINDOW_RADIUS: usize = 256;

/// How many adjacent floats each monotonicity window spans on either
/// side of its center.
const MONOTONIC_RADIUS: usize = 2048;

/// How many evenly spaced points each dense stride takes.
const STRIDE_POINTS: usize = 20_001;

/// Returns a power of two as an `f64`, built from its bits so that
/// exponents down to the smallest subnormal stay exact.
fn power_of_two(exponent: i32) -> f64 {
    if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << (exponent + 1074))
    }
}

/// Returns the spacing of floats just above `|expected|` for a format
/// with `mantissa_bits` stored bits and `min_exponent` as its smallest
/// normal exponent; zero and subnormal values take the subnormal
/// spacing.
fn ulp(expected: f64, mantissa_bits: i32, min_exponent: i32) -> f64 {
    let magnitude = expected.abs();
    let exponent = if magnitude == 0.0 {
        min_exponent
    } else {
        let raw = ((magnitude.to_bits() >> 52) & 0x7ff) as i32;
        if raw == 0 { -1022 } else { raw - 1023 }
    };
    power_of_two(exponent.max(min_exponent) - mantissa_bits)
}

/// Asserts that `actual` is the reference `expected` for `input` within
/// both the ulp bound and the envelope, measured in `f64`, where an
/// `f32` difference is exact. Not-a-number must answer not-a-number and
/// an infinity must answer itself.
fn assert_close(name: &str, input: f64, actual: f64, expected: f64, epsilon: f64, spacing: f64) {
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{name}({input:e}) = {actual:e}, expected NaN"
        );
        return;
    }
    if expected.is_infinite() || actual.is_infinite() {
        assert_eq!(actual, expected, "{name}({input:e})");
        return;
    }
    let distance = (actual - expected).abs();
    assert!(
        distance <= ULP_BOUND * spacing,
        "{name}({input:e}) = {actual:e}, expected {expected:e}: {} ulp",
        distance / spacing
    );
    assert!(
        distance <= ENVELOPE_FACTOR * epsilon * (1.0 + expected.abs()),
        "{name}({input:e}) = {actual:e}, expected {expected:e}: outside the envelope"
    );
}

/// Asserts an `f32` kernel against its reference at every input.
fn assert_close_f32(
    name: &str,
    inputs: impl IntoIterator<Item = f32>,
    kernel: impl Fn(f32) -> f32,
    reference: impl Fn(f32) -> f32,
) {
    for input in inputs {
        let expected = reference(input);
        assert_close(
            name,
            input as f64,
            kernel(input) as f64,
            expected as f64,
            f32::EPSILON as f64,
            ulp(expected as f64, 23, -126),
        );
    }
}

/// Asserts an `f64` kernel against its reference at every input.
fn assert_close_f64(
    name: &str,
    inputs: impl IntoIterator<Item = f64>,
    kernel: impl Fn(f64) -> f64,
    reference: impl Fn(f64) -> f64,
) {
    for input in inputs {
        let expected = reference(input);
        assert_close(
            name,
            input,
            kernel(input),
            expected,
            f64::EPSILON,
            ulp(expected, 52, -1022),
        );
    }
}

/// Returns `points` evenly spaced `f32` values from `low` to `high`.
fn stride_f32(low: f32, high: f32, points: usize) -> impl Iterator<Item = f32> {
    let step = (high as f64 - low as f64) / (points - 1) as f64;
    (0..points).map(move |index| (low as f64 + step * index as f64) as f32)
}

/// Returns `points` evenly spaced `f64` values from `low` to `high`.
fn stride_f64(low: f64, high: f64, points: usize) -> impl Iterator<Item = f64> {
    let step = (high - low) / (points - 1) as f64;
    (0..points).map(move |index| low + step * index as f64)
}

/// Maps an `f32` to an integer whose order is the float order, so that
/// adjacent integers are adjacent floats across zero as well.
fn ordered_f32(value: f32) -> i64 {
    let bits = value.to_bits();
    if bits >> 31 == 1 {
        -((bits & 0x7fff_ffff) as i64)
    } else {
        bits as i64
    }
}

/// Inverts [`ordered_f32`]; the key zero answers positive zero.
fn from_ordered_f32(key: i64) -> f32 {
    if key < 0 {
        f32::from_bits((-key) as u32 | 0x8000_0000)
    } else {
        f32::from_bits(key as u32)
    }
}

/// Maps an `f64` to an integer whose order is the float order.
fn ordered_f64(value: f64) -> i64 {
    let bits = value.to_bits();
    if bits >> 63 == 1 {
        -((bits & 0x7fff_ffff_ffff_ffff) as i64)
    } else {
        bits as i64
    }
}

/// Inverts [`ordered_f64`]; the key zero answers positive zero.
fn from_ordered_f64(key: i64) -> f64 {
    if key < 0 {
        f64::from_bits((-key) as u64 | 0x8000_0000_0000_0000)
    } else {
        f64::from_bits(key as u64)
    }
}

/// Returns the `2 * radius + 1` adjacent `f32` values centered on
/// `center`, in ascending order.
fn window_f32(center: f32, radius: usize) -> impl Iterator<Item = f32> {
    let middle = ordered_f32(center);
    let radius = radius as i64;
    (middle - radius..=middle + radius).map(from_ordered_f32)
}

/// Returns the `2 * radius + 1` adjacent `f64` values centered on
/// `center`, in ascending order.
fn window_f64(center: f64, radius: usize) -> impl Iterator<Item = f64> {
    let middle = ordered_f64(center);
    let radius = radius as i64;
    (middle - radius..=middle + radius).map(from_ordered_f64)
}

/// The structural boundaries of `exp_f32`: zero, the arguments where the
/// reduction's `n` changes (odd multiples of `ln 2 / 2`), the subnormal
/// onset, and the overflow and underflow thresholds.
fn exp_f32_boundaries() -> Vec<f32> {
    let mut centers = vec![
        0.0,
        88.722_83,
        88.722_84,
        -87.336_55,
        -103.278_93,
        -103.972_08,
    ];
    for whole in [
        -150, -149, -127, -126, -64, -8, -2, -1, 0, 1, 2, 8, 64, 126, 127,
    ] {
        centers.push((whole as f32 + 0.5) * LN_2_F32);
    }
    centers
}

/// The structural boundaries of `tanh_f32`: zero, the switch between
/// the polynomial and the exponential form, the arguments where the
/// inner exponential's `n` changes, and the saturation point.
fn tanh_f32_boundaries() -> Vec<f32> {
    let mut centers = vec![0.0, 0.625, -0.625, 9.010_913, -9.010_913];
    for whole in [2, 3, 4, 5, 10, 20] {
        let center = (whole as f32 + 0.5) * LN_2_F32 / 2.0;
        centers.push(center);
        centers.push(-center);
    }
    centers
}

/// The structural boundaries of `exp_f64`, as for [`exp_f32_boundaries`].
fn exp_f64_boundaries() -> Vec<f64> {
    let mut centers = vec![
        0.0,
        709.782_712_893_384,
        -708.396_418_532_264_1,
        -744.440_071_921_381,
        -745.133_219_101_941_1,
        -745.133_219_101_941_2,
    ];
    for whole in [
        -1075, -1074, -1023, -1022, -1000, -512, -64, -7, -2, -1, 0, 1, 2, 7, 63, 511, 1000, 1022,
        1023,
    ] {
        centers.push((whole as f64 + 0.5) * LN_2_F64);
    }
    centers
}

/// The structural boundaries of `tanh_f64`, as for [`tanh_f32_boundaries`].
fn tanh_f64_boundaries() -> Vec<f64> {
    let mut centers = vec![
        0.0,
        0.625,
        -0.625,
        19.061_547_465_398_5,
        -19.061_547_465_398_5,
    ];
    for whole in [2, 3, 4, 5, 10, 20, 54] {
        let center = (whole as f64 + 0.5) * LN_2_F64 / 2.0;
        centers.push(center);
        centers.push(-center);
    }
    centers
}

/// Returns every `f32` sample of a kernel: a dense stride over its useful
/// range and a window of adjacent floats around each boundary.
fn samples_f32(low: f32, high: f32, boundaries: &[f32]) -> Vec<f32> {
    let mut samples: Vec<f32> = stride_f32(low, high, STRIDE_POINTS).collect();
    for &center in boundaries {
        samples.extend(window_f32(center, WINDOW_RADIUS));
    }
    samples
}

/// Returns every `f64` sample of a kernel, as for [`samples_f32`].
fn samples_f64(low: f64, high: f64, boundaries: &[f64]) -> Vec<f64> {
    let mut samples: Vec<f64> = stride_f64(low, high, STRIDE_POINTS).collect();
    for &center in boundaries {
        samples.extend(window_f64(center, WINDOW_RADIUS));
    }
    samples
}

/// The not-a-number patterns every kernel must answer with not-a-number:
/// quiet and signalling, both signs, the smallest and largest payloads.
const NAN_BITS_F32: [u32; 6] = [
    0x7fc0_0000,
    0xffc0_0000,
    0x7f80_0001,
    0xff80_0001,
    0x7fff_ffff,
    0xffff_ffff,
];

/// The `f64` twin of [`NAN_BITS_F32`].
const NAN_BITS_F64: [u64; 6] = [
    0x7ff8_0000_0000_0000,
    0xfff8_0000_0000_0000,
    0x7ff0_0000_0000_0001,
    0xfff0_0000_0000_0001,
    0x7fff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
];

#[test]
fn exp_f32_is_within_the_bound_of_the_reference() {
    let samples = samples_f32(-104.0, 89.0, &exp_f32_boundaries());
    assert_close_f32("exp_f32", samples, exp_f32, libm::expf);
}

#[test]
fn tanh_f32_is_within_the_bound_of_the_reference() {
    let samples = samples_f32(-10.0, 10.0, &tanh_f32_boundaries());
    assert_close_f32("tanh_f32", samples, tanh_f32, libm::tanhf);
}

#[test]
fn exp_f64_is_within_the_bound_of_the_reference() {
    let samples = samples_f64(-745.2, 709.8, &exp_f64_boundaries());
    assert_close_f64("exp_f64", samples, exp_f64, libm::exp);
}

#[test]
fn tanh_f64_is_within_the_bound_of_the_reference() {
    let mut samples = samples_f64(-20.0, 20.0, &tanh_f64_boundaries());
    // The polynomial range again, denser: the measured two-unit cases
    // lie there.
    samples.extend(stride_f64(-0.7, 0.7, STRIDE_POINTS));
    assert_close_f64("tanh_f64", samples, tanh_f64, libm::tanh);
}

#[test]
fn not_a_number_answers_not_a_number() {
    for bits in NAN_BITS_F32 {
        let input = f32::from_bits(bits);
        assert!(exp_f32(input).is_nan(), "exp_f32(0x{bits:08x})");
        assert!(tanh_f32(input).is_nan(), "tanh_f32(0x{bits:08x})");
    }
    for bits in NAN_BITS_F64 {
        let input = f64::from_bits(bits);
        assert!(exp_f64(input).is_nan(), "exp_f64(0x{bits:016x})");
        assert!(tanh_f64(input).is_nan(), "tanh_f64(0x{bits:016x})");
    }
}

#[test]
fn infinities_and_the_largest_finite_inputs_saturate() {
    for input in [f32::INFINITY, f32::MAX] {
        assert_eq!(exp_f32(input), f32::INFINITY);
        assert_eq!(exp_f32(-input).to_bits(), 0.0_f32.to_bits());
        assert_eq!(tanh_f32(input).to_bits(), 1.0_f32.to_bits());
        assert_eq!(tanh_f32(-input).to_bits(), (-1.0_f32).to_bits());
    }
    for input in [f64::INFINITY, f64::MAX] {
        assert_eq!(exp_f64(input), f64::INFINITY);
        assert_eq!(exp_f64(-input).to_bits(), 0.0_f64.to_bits());
        assert_eq!(tanh_f64(input).to_bits(), 1.0_f64.to_bits());
        assert_eq!(tanh_f64(-input).to_bits(), (-1.0_f64).to_bits());
    }
}

#[test]
fn zeros_keep_their_sign_through_tanh() {
    for zero in [0.0_f32, -0.0] {
        assert_eq!(exp_f32(zero).to_bits(), 1.0_f32.to_bits());
        assert_eq!(tanh_f32(zero).to_bits(), zero.to_bits());
    }
    for zero in [0.0_f64, -0.0] {
        assert_eq!(exp_f64(zero).to_bits(), 1.0_f64.to_bits());
        assert_eq!(tanh_f64(zero).to_bits(), zero.to_bits());
    }
}

#[test]
fn subnormal_inputs_answer_as_the_reference() {
    // The exponential of a subnormal rounds to one; the hyperbolic
    // tangent of a subnormal is the subnormal itself.
    for bits in [0x0000_0001_u32, 0x0040_0000, 0x007f_ffff] {
        for input in [f32::from_bits(bits), -f32::from_bits(bits)] {
            assert_eq!(exp_f32(input).to_bits(), libm::expf(input).to_bits());
            assert_eq!(tanh_f32(input).to_bits(), input.to_bits());
            assert_eq!(tanh_f32(input).to_bits(), libm::tanhf(input).to_bits());
        }
    }
    for bits in [
        0x0000_0000_0000_0001_u64,
        0x0008_0000_0000_0000,
        0x000f_ffff_ffff_ffff,
    ] {
        for input in [f64::from_bits(bits), -f64::from_bits(bits)] {
            assert_eq!(exp_f64(input).to_bits(), libm::exp(input).to_bits());
            assert_eq!(tanh_f64(input).to_bits(), input.to_bits());
            assert_eq!(tanh_f64(input).to_bits(), libm::tanh(input).to_bits());
        }
    }
}

#[test]
fn the_overflow_and_underflow_thresholds_answer_as_the_reference() {
    // The last finite result and the first infinite one, then the
    // smallest subnormal result and the first zero, each with the
    // floats on either side of the threshold.
    let overflow = 88.722_84_f32;
    let underflow = -103.972_08_f32;
    for input in [
        overflow.next_down(),
        overflow,
        overflow.next_up(),
        underflow.next_down(),
        underflow,
        underflow.next_up(),
    ] {
        assert_eq!(
            exp_f32(input).to_bits(),
            libm::expf(input).to_bits(),
            "exp_f32({input:e})"
        );
    }
    assert!(exp_f32(overflow.next_down()).is_finite());
    assert_eq!(exp_f32(overflow), f32::INFINITY);
    assert_eq!(exp_f32(underflow).to_bits(), 1);
    assert_eq!(exp_f32(underflow.next_down()).to_bits(), 0);

    let overflow = 709.782_712_893_384_f64;
    let underflow = -745.133_219_101_941_2_f64;
    for input in [
        overflow.next_down(),
        overflow,
        overflow.next_up(),
        underflow.next_down(),
        underflow,
        underflow.next_up(),
    ] {
        assert_eq!(
            exp_f64(input).to_bits(),
            libm::exp(input).to_bits(),
            "exp_f64({input:e})"
        );
    }
    assert_eq!(exp_f64(overflow).to_bits(), 0x7fef_ffff_ffff_ff2a);
    assert_eq!(exp_f64(overflow.next_up()), f64::INFINITY);
    assert_eq!(exp_f64(underflow.next_up()).to_bits(), 1);
    assert_eq!(exp_f64(underflow).to_bits(), 0);
}

#[test]
fn tanh_never_leaves_the_unit_interval() {
    let mut inputs_f32 = samples_f32(-10.0, 10.0, &tanh_f32_boundaries());
    inputs_f32.extend([20.0, 88.0, 1.0e10, f32::MAX, f32::INFINITY]);
    for input in inputs_f32 {
        for signed in [input, -input] {
            assert!(tanh_f32(signed).abs() <= 1.0, "tanh_f32({signed:e})");
        }
    }
    let mut inputs_f64 = samples_f64(-20.0, 20.0, &tanh_f64_boundaries());
    inputs_f64.extend([40.0, 710.0, 1.0e300, f64::MAX, f64::INFINITY]);
    for input in inputs_f64 {
        for signed in [input, -input] {
            assert!(tanh_f64(signed).abs() <= 1.0, "tanh_f64({signed:e})");
        }
    }
}

/// Asserts that `kernel` never decreases across the adjacent floats of
/// `window`, which ascend.
fn assert_monotonic<Float: Copy + PartialOrd + std::fmt::LowerExp>(
    name: &str,
    window: impl IntoIterator<Item = Float>,
    kernel: impl Fn(Float) -> Float,
) {
    let mut previous: Option<(Float, Float)> = None;
    for input in window {
        let value = kernel(input);
        if let Some((previous_input, previous_value)) = previous {
            assert!(
                value >= previous_value,
                "{name}({input:e}) = {value:e} is below {name}({previous_input:e}) = {previous_value:e}"
            );
        }
        previous = Some((input, value));
    }
}

#[test]
fn the_f32_kernels_and_tanh_f64_are_monotonic_across_adjacent_floats() {
    for center in [0.0_f32, 0.5 * LN_2_F32, 1.0, 20.0, 88.7, -87.3] {
        assert_monotonic("exp_f32", window_f32(center, MONOTONIC_RADIUS), exp_f32);
    }
    for center in [0.0_f32, 0.625, -0.625, 2.5 * LN_2_F32 / 2.0, 3.0, 9.0] {
        assert_monotonic("tanh_f32", window_f32(center, MONOTONIC_RADIUS), tanh_f32);
    }
    // 0.3 is where the reference `tanh` itself steps backwards; the
    // kernel does not.
    for center in [0.0_f64, 0.3, 0.625, -0.625, 2.5 * LN_2_F64 / 2.0, 19.06] {
        assert_monotonic("tanh_f64", window_f64(center, MONOTONIC_RADIUS), tanh_f64);
    }
}

#[test]
fn exp_f64_steps_backwards_at_the_first_reduction_switch() {
    // A known defect, asserted so that it is documented: across the
    // two adjacent arguments where the reduction's `n` changes from 0
    // to 1 (at `ln 2 / 2`), the rational approximation's error
    // changes sign and the result drops by two units in the last
    // place; the reference is flat there. If an improved `exp_f64`
    // makes this test fail, the kernel has become monotonic at this
    // pair: delete this test and add `exp_f64` to the monotonicity
    // test above.
    let before = f64::from_bits(0x3fd6_2e42_fefa_6835);
    let after = f64::from_bits(0x3fd6_2e42_fefa_6836);
    assert_eq!(after, before.next_up());
    assert_eq!(exp_f64(before).to_bits(), 0x3ff6_a09e_667f_4c2a);
    assert_eq!(exp_f64(after).to_bits(), 0x3ff6_a09e_667f_4c28);
    assert!(exp_f64(after) < exp_f64(before));
    assert!(libm::exp(after) >= libm::exp(before));
}

/// The strides of the walks over bit patterns. Both are odd, so a walk
/// visits every exponent, both signs, and changing low mantissa bits;
/// each takes about half a million steps.
const PATTERN_STRIDE_F32: u32 = 8_191;
const PATTERN_STRIDE_F64: u64 = 0x0000_2000_0000_0b1d;

/// Values that sit on an edge of the number line, both signs of each:
/// zero, the smallest and largest subnormals, the smallest normal, the
/// largest finite value, and infinity.
fn edges_f32() -> impl Iterator<Item = f32> {
    [
        0x0000_0000_u32,
        0x0000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x7f7f_ffff,
        0x7f80_0000,
    ]
    .into_iter()
    .flat_map(|bits| [f32::from_bits(bits), f32::from_bits(bits | 1 << 31)])
}

/// The `f64` twin of [`edges_f32`].
fn edges_f64() -> impl Iterator<Item = f64> {
    [
        0x0000_0000_0000_0000_u64,
        0x0000_0000_0000_0001,
        0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x7fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
    ]
    .into_iter()
    .flat_map(|bits| [f64::from_bits(bits), f64::from_bits(bits | 1 << 63)])
}

/// Returns the inputs around every boundary of both `f32` kernels: the
/// useful range densely, a window of adjacent floats at each threshold,
/// and the edges of the number line. None is not-a-number.
fn structural_f32() -> Vec<f32> {
    let mut samples = samples_f32(-104.0, 89.0, &exp_f32_boundaries());
    samples.extend(samples_f32(-10.0, 10.0, &tanh_f32_boundaries()));
    samples.extend(edges_f32());
    samples
}

/// The `f64` twin of [`structural_f32`].
fn structural_f64() -> Vec<f64> {
    let mut samples = samples_f64(-745.2, 709.8, &exp_f64_boundaries());
    samples.extend(samples_f64(-20.0, 20.0, &tanh_f64_boundaries()));
    samples.extend(edges_f64());
    samples
}

/// Returns the 64-bit FNV-1a hash of `patterns`, each taken as its
/// eight little-endian bytes.
fn digest(patterns: impl Iterator<Item = u64>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for pattern in patterns {
        for byte in pattern.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// Returns the digest of `operation`'s `f32` reading over the
/// structural inputs and the strided walk over all `2^32` bit patterns.
///
/// Every not-a-number answer enters as one pattern, because IEEE 754
/// leaves the sign and payload of a computed not-a-number to the
/// target.
fn digest_f32(operation: MapOperation) -> u64 {
    let walk = (0..=u32::MAX)
        .step_by(PATTERN_STRIDE_F32 as usize)
        .map(f32::from_bits);
    digest(structural_f32().into_iter().chain(walk).map(|input| {
        let answer = input.fast(operation);
        let canonical = if answer.is_nan() { f32::NAN } else { answer };
        u64::from(canonical.to_bits())
    }))
}

/// The `f64` twin of [`digest_f32`], whose walk covers all `2^64` bit
/// patterns.
fn digest_f64(operation: MapOperation) -> u64 {
    let walk =
        (0..=u64::MAX / PATTERN_STRIDE_F64).map(|step| f64::from_bits(step * PATTERN_STRIDE_F64));
    digest(structural_f64().into_iter().chain(walk).map(|input| {
        let answer = input.fast(operation);
        let canonical = if answer.is_nan() { f64::NAN } else { answer };
        canonical.to_bits()
    }))
}

/// It pins the bits of the portable kernels.
///
/// The `Portable` posture promises the same bits in every build and on
/// every machine, and this digest is the check: a target or a compiler
/// that rounds differently, or fuses a multiply with an add, fails
/// here. A deliberate change to a kernel fails here too; it moves the
/// bits of every `Portable` plan, so it re-records these constants and
/// names the kernel in the changelog.
///
/// The constants cover the helpers that choose the inputs as well, so
/// changing a boundary list or a window radius also moves them.
#[test]
fn the_portable_kernels_answer_the_pinned_bits() {
    let digests = [
        digest_f32(MapOperation::Exp),
        digest_f32(MapOperation::Tanh),
        digest_f64(MapOperation::Exp),
        digest_f64(MapOperation::Tanh),
    ];
    const PINNED: [u64; 4] = [
        0xee6d_b731_295d_5fbf,
        0x113d_f0d1_82ff_9b8e,
        0x186a_2552_6db6_3fd7,
        0xff32_52e0_fea7_3aa0,
    ];
    assert_eq!(
        digests, PINNED,
        "the kernels answer {digests:#018x?} for f32 exp, f32 tanh, f64 exp, f64 tanh"
    );
}

#[test]
fn a_portable_buffer_map_answers_the_per_element_bits() {
    let inputs = structural_f32();
    let operand = Tensor::new([inputs.len()], inputs.clone());
    for operation in [MapOperation::Exp, MapOperation::Tanh] {
        let (mapped, services) = Backend::tallied(|| {
            Numerics::Portable.scope(|| match operation {
                MapOperation::Exp => operand.exp(),
                _ => operand.tanh(),
            })
        });
        assert!(services.iter().any(|service| {
            (service.formula, service.precision, service.backend)
                == (Formula::Map, Precision::F32, Some(Backend::Vector))
        }));
        for (output, input) in mapped.iter().zip(&inputs) {
            assert_eq!(
                output.to_bits(),
                input.fast(operation).to_bits(),
                "f32 {operation:?}({input:e})"
            );
        }
    }

    let inputs = structural_f64();
    let operand = Tensor::new([inputs.len()], inputs.clone());
    for operation in [MapOperation::Exp, MapOperation::Tanh] {
        let (mapped, services) = Backend::tallied(|| {
            Numerics::Portable.scope(|| match operation {
                MapOperation::Exp => operand.exp(),
                _ => operand.tanh(),
            })
        });
        assert!(services.iter().any(|service| {
            (service.formula, service.precision, service.backend)
                == (Formula::Map, Precision::F64, Some(Backend::Vector))
        }));
        for (output, input) in mapped.iter().zip(&inputs) {
            assert_eq!(
                output.to_bits(),
                input.fast(operation).to_bits(),
                "f64 {operation:?}({input:e})"
            );
        }
    }
}
