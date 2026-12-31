//! `libm`'s `log10f` and `sincosf`, eight values at a time.
//!
//! The QIM alignment search takes one of each per carrier, up to 24 blocks of
//! 384 carriers at each of up to 124 alignments, and that outweighed its
//! transforms. The functions here take the steps of `libm` 0.2 without its
//! branches, on arrays of eight, which the compiler turns into vector code on
//! every target that has any. Nothing is fused or reordered, so each lane holds
//! exactly what the `libm` function returns and detector scores keep their bits.
//!
//! `libm` took both from FreeBSD's msun, whose files carry this notice:
//!
//! > Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//! >
//! > Developed at SunPro, a Sun Microsystems, Inc. business.
//! > Permission to use, copy, modify, and distribute this
//! > software is freely granted, provided that this notice
//! > is preserved.

// The constants are copied as `libm` writes them, so each parses to the same
// value.
#![allow(clippy::excessive_precision)]

use core::f64::consts::{FRAC_2_PI, FRAC_PI_2};

/// Lanes per call.
pub(super) const LANES: usize = 8;

/// `libm::log10f` of eight positive, finite, normal values.
///
/// Anything else gives a meaningless number, not `libm`'s special values.
#[inline]
pub(super) fn log10_lanes(x: [f32; LANES]) -> [f32; LANES] {
    x.map(log10)
}

/// `libm::sincosf` of eight angles below `2^28` in magnitude, as
/// `(sines, cosines)`. An infinite or NaN angle gives NaN, and the sign of a
/// zero may differ.
#[inline]
pub(super) fn sincos_lanes(x: [f32; LANES]) -> ([f32; LANES], [f32; LANES]) {
    let (mut sin, mut cos) = ([0.0; LANES], [0.0; LANES]);
    for i in 0..LANES {
        (sin[i], cos[i]) = sincos(x[i]);
    }
    (sin, cos)
}

#[inline(always)]
fn log10(x: f32) -> f32 {
    const IVLN10_HI: f32 = 4.3432617188e-01;
    const IVLN10_LO: f32 = -3.1689971365e-05;
    const LOG10_2_HI: f32 = 3.0102920532e-01;
    const LOG10_2_LO: f32 = 7.9034151668e-07;
    const LG1: f32 = 0.66666662693;
    const LG2: f32 = 0.40000972152;
    const LG3: f32 = 0.28498786688;
    const LG4: f32 = 0.24279078841;
    const ONE: u32 = 0x3f80_0000;
    const SQRT_HALF: u32 = 0x3f35_04f3;

    // x = 2^k * (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)].
    let shifted = x.to_bits().wrapping_add(ONE - SQRT_HALF);
    let k = ((shifted >> 23) as i32 - 0x7f) as f32;
    let f = f32::from_bits((shifted & 0x007f_ffff) + SQRT_HALF) - 1.0;

    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let r = z * (LG1 + w * LG3) + w * (LG2 + w * LG4);
    let hfsq = 0.5 * f * f;
    let hi = f32::from_bits((f - hfsq).to_bits() & 0xffff_f000);
    let lo = f - hi - hfsq + s * (hfsq + r);
    k * LOG10_2_LO + (lo + hi) * IVLN10_LO + lo * IVLN10_HI + hi * IVLN10_HI + k * LOG10_2_HI
}

#[inline(always)]
fn sincos(x: f32) -> (f32, f32) {
    const TO_INT: f64 = 1.5 / f64::EPSILON;
    /// The first 25 bits of pi/2, and the rest of it.
    const PIO2_1: f64 = 1.57079631090164184570e+00;
    const PIO2_1T: f64 = 1.58932547735281966916e-08;
    /// 9/4 pi, up to which `libm` subtracts a rounded multiple of pi/2
    /// instead of the two parts.
    const NEAR: f32 = f32::from_bits(0x40e2_31d5);
    const S1: f64 = -0.166666666416265235595;
    const S2: f64 = 0.0083333293858894631756;
    const S3: f64 = -0.000198393348360966317347;
    const S4: f64 = 0.0000027183114939898219064;
    const C0: f64 = -0.499999997251031003120;
    const C1: f64 = 0.0416666233237390631894;
    const C2: f64 = -0.00138867637746099294692;
    const C3: f64 = 0.0000243904487962774090654;

    // x = n * pi/2 + y with |y| <= pi/4. Adding `TO_INT` rounds to a whole
    // number and leaves its last bits at the bottom of the mantissa.
    let wide = f64::from(x);
    let shifted = wide * FRAC_2_PI + TO_INT;
    let quadrant = shifted.to_bits() as u32;
    let n = shifted - TO_INT;
    let near = wide - n * FRAC_PI_2;
    let far = wide - n * PIO2_1 - n * PIO2_1T;
    let y = if x.abs() <= NEAR { near } else { far };

    let z = y * y;
    let w = z * z;
    let s = z * y;
    let sin = ((y + s * (S1 + z * S2)) + s * w * (S3 + z * S4)) as f32;
    let cos = (((1.0 + z * C0) + w * C1) + (w * z) * (C2 + z * C3)) as f32;

    // Odd quadrants swap the two; the sine is negative in quadrants 2 and 3,
    // the cosine in 1 and 2.
    let swap = 0u32.wrapping_sub(quadrant & 1);
    let (sin, cos) = (sin.to_bits(), cos.to_bits());
    let sin_sign = (quadrant & 2) << 30;
    let cos_sign = (quadrant.wrapping_add(1) & 2) << 30;
    (
        f32::from_bits(((sin & !swap) | (cos & swap)) ^ sin_sign),
        f32::from_bits(((cos & !swap) | (sin & swap)) ^ cos_sign),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Largest angle checked. The detector's largest is about 1614: the level
    /// of `f32::MAX`, 771 dB, at 2π per 3 dB.
    const MAX_ANGLE: f32 = 100_000.0;

    /// Check both functions on the values with the bit patterns of `patterns`.
    fn assert_matches_libm(patterns: impl Iterator<Item = u32>) {
        let mut lanes = [1.0f32; LANES];
        let mut filled = 0;
        for bits in patterns {
            lanes[filled] = f32::from_bits(bits);
            filled += 1;
            if filled < LANES {
                continue;
            }
            filled = 0;
            if lanes.iter().all(|x| x.is_normal() && *x > 0.0) {
                let got = log10_lanes(lanes);
                for (x, got) in lanes.iter().zip(got) {
                    let want = libm::log10f(*x);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "log10({x:e}): {got} vs {want}"
                    );
                }
            }
            if lanes.iter().all(|x| x.abs() <= MAX_ANGLE) {
                let (sin, cos) = sincos_lanes(lanes);
                for (i, x) in lanes.iter().enumerate() {
                    // `==`, not bits: the sign of a zero is not kept.
                    let want = libm::sincosf(*x);
                    assert!((sin[i], cos[i]) == want, "sincos({x:e}): {want:?}");
                }
            }
        }
    }

    #[test]
    fn lanes_match_libm_across_the_range() {
        // Every 1009th positive and negative value.
        assert_matches_libm((0..f32::INFINITY.to_bits()).step_by(1009));
        assert_matches_libm((1 << 31..(1 << 31) + MAX_ANGLE.to_bits()).step_by(1009));
    }

    #[test]
    fn lanes_match_libm_where_its_branches_meet() {
        // The angles at which `sincosf` changes its way of reducing, the
        // multiples of pi/4, and 3.0061, where the two ways differ in a bit.
        let edges = [
            0x3980_0000,
            0x3f49_0fda,
            0x4016_cbe3,
            0x407b_53d1,
            0x40af_eddf,
            0x40e2_31d5,
            0x4040_6406,
            0x3f80_0000,
            0x3f35_04f3,
        ];
        let multiples = (1..2_000).map(|k| (k as f32 * core::f32::consts::FRAC_PI_4).to_bits());
        for around in edges.into_iter().chain(multiples) {
            assert_matches_libm(around - 64..around + 64);
            assert_matches_libm((around | 1 << 31) - 64..(around | 1 << 31) + 64);
        }
    }

    #[test]
    fn an_angle_that_is_not_a_number_gives_none() {
        let (sin, cos) = sincos_lanes([
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]);
        assert!(sin[..3].iter().chain(&cos[..3]).all(|v| v.is_nan()));
        assert_eq!((sin[3], cos[3]), (0.0, 1.0));
    }

    /// Every input there is. Run with
    /// `cargo test --release --features classical-watermark --lib lane_math -- --ignored`.
    #[test]
    #[ignore = "exhaustive: about 2^32 evaluations"]
    fn lanes_match_libm_exhaustively() {
        assert_matches_libm(0..f32::INFINITY.to_bits());
        assert_matches_libm(1 << 31..(1 << 31) + MAX_ANGLE.to_bits() + 1);
    }
}
