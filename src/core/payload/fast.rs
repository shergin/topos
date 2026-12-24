//! The portable kernels: `exp` and `tanh` for `f32` and `f64` as the
//! `Portable` posture computes them.
//!
//! The reference transcendentals are scalar `libm` calls, a few
//! nanoseconds each, which no compiler can vectorize: at the scale of
//! a small network they cost more than its matrix products. These
//! kernels are written without branches, calls, or fused
//! multiply-add, so a loop over them is one the auto-vectorizer may
//! take on any target, including baseline x86-64. They do not answer
//! the reference bits, which is why the `Exact` posture never reaches
//! them. They are also a function of their argument alone, built from
//! arithmetic every target rounds the same way, which is what lets
//! the `Portable` posture promise the same bits in every build and
//! on every machine. [`Elementary::fast`](super::Elementary::fast) is
//! their one entry point.
//!
//! Measured against the reference over every `f32` input, `exp_f32`
//! differs by at most one unit in the last place and `tanh_f32` by at
//! most two; against the correctly rounded value both are within one,
//! which is closer than `libm`'s `tanhf`. Both are monotonic across
//! every pair of adjacent `f32` values. Over sampled `f64` inputs the
//! `f64` kernels differ from the reference by at most two units, and
//! `exp_f64` is not monotonic: adjacent arguments can answer up to
//! two units out of order. The infinities, signed zero, subnormals,
//! and the overflow and underflow thresholds answer as the reference
//! does, and not-a-number stays not-a-number, though a signalling
//! one comes back quiet.
//!
//! The polynomial and rational coefficients are the Cephes
//! library's, quoted at their published precision.

/// Returns `e` raised to `x`, within a few units in the last place of
/// the correctly rounded value.
///
/// The argument is reduced as `x = n * ln 2 + r` with `|r| <= ln 2 / 2`,
/// `e^r` comes from a polynomial, and the result is scaled by `2^n` in
/// two halves so that neither scale leaves the exponent range: that
/// is what lets results near overflow and in the subnormal range come
/// out of the same arithmetic.
#[inline]
#[allow(clippy::excessive_precision)]
pub(crate) fn exp_f32(x: f32) -> f32 {
    // The split of `ln 2` leaves the high part with enough trailing
    // zero bits that `n * LN_2_HIGH` is exact for every `n` in range.
    const LN_2_HIGH: f32 = 0.693_359_375;
    const LN_2_LOW: f32 = -2.121_944_4e-4;
    // Past these the true result overflows to infinity or rounds to
    // zero.
    const OVERFLOW: f32 = 88.722_84;
    const UNDERFLOW: f32 = -103.972_08;

    // Adding `1.5 * 2^23` lands in the binade whose floats are the
    // integers, so the sum is the bias plus `n`, rounded to nearest,
    // and `n` is the difference of the two bit patterns. A cast would
    // round too, but a float-to-integer cast saturates in Rust, and
    // x86-64 has no packed instruction that does.
    const ROUND: f32 = 12_582_912.0;

    let clamped = x.clamp(UNDERFLOW, OVERFLOW);
    let biased = clamped * std::f32::consts::LOG2_E + ROUND;
    let whole = biased - ROUND;
    let n = (biased.to_bits() as i32).wrapping_sub(ROUND.to_bits() as i32);
    let r = (clamped - whole * LN_2_HIGH) - whole * LN_2_LOW;
    let polynomial =
        ((((1.987_569_1e-4 * r + 1.398_2e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
            + 1.666_666_5e-1)
            * r
            + 5.0e-1;
    let reduced = polynomial * (r * r) + r + 1.0;
    let half = n >> 1;
    let low = f32::from_bits(((half + 127) as u32) << 23);
    let high = f32::from_bits(((n - half + 127) as u32) << 23);
    let result = reduced * low * high;
    if x > OVERFLOW {
        f32::INFINITY
    } else if x < UNDERFLOW {
        0.0
    } else {
        result
    }
}

/// Returns the hyperbolic tangent of `x`, within a few units in the
/// last place of the correctly rounded value.
///
/// Small arguments take an odd polynomial, where the exponential form
/// would cancel; the rest take `1 - 2 / (e^(2|x|) + 1)` with the
/// argument's sign. Both are computed and one is selected, so the
/// function has no branch.
#[inline]
#[allow(clippy::excessive_precision)]
pub(crate) fn tanh_f32(x: f32) -> f32 {
    let magnitude = x.abs();
    let square = x * x;
    let small = ((((-5.704_988_7e-3 * square + 2.063_909e-2) * square - 5.373_971_6e-2) * square
        + 1.333_144_2e-1)
        * square
        - 3.333_328_2e-1)
        * square
        * x
        + x;
    let large = 1.0 - 2.0 / (exp_f32(magnitude + magnitude) + 1.0);
    let result = if magnitude < 0.625 { small } else { large };
    // The hyperbolic tangent is odd, and taking the argument's sign
    // outright is what keeps `tanh(-0.0)` a negative zero.
    result.copysign(x)
}

/// Returns `e` raised to `x`: the `f64` twin of [`exp_f32`], with a
/// rational approximation of `e^r` in place of the polynomial.
#[inline]
#[allow(clippy::excessive_precision)]
pub(crate) fn exp_f64(x: f64) -> f64 {
    const LN_2_HIGH: f64 = 6.931_457_519_531_25e-1;
    const LN_2_LOW: f64 = 1.428_606_820_309_417_232_12e-6;
    const OVERFLOW: f64 = 7.097_827_128_933_84e2;
    const UNDERFLOW: f64 = -7.451_332_191_019_412e2;

    // `1.5 * 2^52`: see `exp_f32`.
    const ROUND: f64 = 6_755_399_441_055_744.0;

    let clamped = x.clamp(UNDERFLOW, OVERFLOW);
    let biased = clamped * std::f64::consts::LOG2_E + ROUND;
    let whole = biased - ROUND;
    let n = (biased.to_bits() as i64).wrapping_sub(ROUND.to_bits() as i64);
    let r = (clamped - whole * LN_2_HIGH) - whole * LN_2_LOW;
    let square = r * r;
    let numerator = r
        * ((1.261_771_930_748_105_908_78e-4 * square + 3.029_944_077_074_419_613e-2) * square
            + 9.999_999_999_999_999_999_1e-1);
    let denominator =
        ((3.001_985_051_386_644_550_42e-6 * square + 2.524_483_403_496_841_041_92e-3) * square
            + 2.272_655_482_081_550_287_66e-1)
            * square
            + 2.000_000_000_000_000_000_09;
    let reduced = 1.0 + 2.0 * (numerator / (denominator - numerator));
    let half = n >> 1;
    let low = f64::from_bits(((half + 1023) as u64) << 52);
    let high = f64::from_bits(((n - half + 1023) as u64) << 52);
    let result = reduced * low * high;
    if x > OVERFLOW {
        f64::INFINITY
    } else if x < UNDERFLOW {
        0.0
    } else {
        result
    }
}

/// Returns the hyperbolic tangent of `x`: the `f64` twin of
/// [`tanh_f32`], with a rational approximation for small arguments.
#[inline]
#[allow(clippy::excessive_precision)]
pub(crate) fn tanh_f64(x: f64) -> f64 {
    let magnitude = x.abs();
    let square = x * x;
    let numerator = (-9.643_991_794_250_522_386_28e-1 * square - 9.928_772_310_019_185_865_64e1)
        * square
        - 1.614_687_684_417_084_479_52e3;
    let denominator = ((square + 1.128_116_784_916_329_314_02e2) * square
        + 2.235_488_390_601_004_485_83e3)
        * square
        + 4.844_063_053_251_254_860_48e3;
    let small = x + x * square * (numerator / denominator);
    let large = 1.0 - 2.0 / (exp_f64(magnitude + magnitude) + 1.0);
    let result = if magnitude < 0.625 { small } else { large };
    result.copysign(x)
}

#[cfg(test)]
#[path = "tests/fast_tests.rs"]
mod tests;
