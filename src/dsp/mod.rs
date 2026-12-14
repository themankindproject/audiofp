//! Digital signal processing primitives.
//!
//! Each fingerprinter in [`crate::classical`] composes a fixed pipeline
//! out of these primitives, but they're public so users can build their
//! own analysis chains on top of `audiofp`.
//!
//! | Module                | Purpose                                                  |
//! | --------------------- | -------------------------------------------------------- |
//! | [`windows`]           | Tapered Hann / Hamming / Blackman generators             |
//! | [`stft`]              | Pre-planned real-input STFT with reusable scratch        |
//! | [`mel`]               | Triangular mel filterbank (HTK + Slaney scales)          |
//! | [`peaks`]             | 2-D peak picker (streaming separable rolling max)        |
//! | [`resample`]          | Linear and windowed-sinc Kaiser resamplers               |
//!
//! All modules compile under `no_std + alloc` so they can be reused on
//! hosted targets without `std`. Bare-metal embedded support is on the
//! roadmap (currently blocked by `rustfft` transitively requiring
//! `num-traits/std`).

pub(crate) mod lane_fft;
pub mod mel;
pub mod peaks;
pub mod resample;
pub(crate) mod simd;
pub mod stft;
pub mod windows;

/// Conversion factor: `10·log10(x) = DB_LOG2_FACTOR·log2(x)`.
///
/// Used by the Wang and Panako front-ends to compute dB magnitude from
/// power spectra without a `log10` call (`log2` is cheaper to evaluate
/// than `log10` on the supported targets).
pub(crate) const DB_LOG2_FACTOR: f32 = 10.0 / core::f32::consts::LOG2_10;

/// Test-only `assert_relative_eq!` for `f32`: the values must be equal,
/// within `epsilon` of each other, or within `max_relative` of the larger
/// magnitude. The tolerance that is not named defaults to `f32::EPSILON`.
#[cfg(test)]
macro_rules! assert_relative_eq {
    ($left:expr, $right:expr, max_relative = $max_relative:expr) => {
        $crate::dsp::assert_relative_eq_f32($left, $right, f32::EPSILON, $max_relative)
    };
    ($left:expr, $right:expr, epsilon = $epsilon:expr) => {
        $crate::dsp::assert_relative_eq_f32($left, $right, $epsilon, f32::EPSILON)
    };
}
#[cfg(test)]
pub(crate) use assert_relative_eq;

/// The check behind `assert_relative_eq!`.
#[cfg(test)]
#[track_caller]
pub(crate) fn assert_relative_eq_f32(left: f32, right: f32, epsilon: f32, max_relative: f32) {
    let diff = (left - right).abs();
    let close = left == right
        || (left.is_finite()
            && right.is_finite()
            && (diff <= epsilon || diff <= left.abs().max(right.abs()) * max_relative));
    assert!(
        close,
        "assert_relative_eq failed: left = {left}, right = {right}"
    );
}
