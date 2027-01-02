//! Shared PCM validation helpers (range checks, push truncation).

use alloc::vec::Vec;

use crate::{AfpError, Result};

/// Largest magnitude the fingerprinters take. Full scale is 1.0, and audio in
/// any integer unit is far below this too.
///
/// From about 3e16 the power in an FFT bin can overflow. Infinite bins all tie,
/// so peaks and hashes no longer depend on the audio: recordings that have
/// nothing in common then match each other perfectly.
pub(crate) const MAX_SAMPLE: f32 = 1e16;

/// Reject buffers a fingerprinter cannot use: with a NaN or ±Inf, or else with
/// a magnitude above [`MAX_SAMPLE`].
///
/// Offline `extract` paths call this so that such PCM cannot poison
/// peaks/hashes with an `Ok` result.
#[inline]
pub(crate) fn check_samples(samples: &[f32]) -> Result<()> {
    if all_usable(samples) {
        return Ok(());
    }
    reject_non_finite(samples)?;
    match samples.iter().position(|&s| !is_usable(s)) {
        Some(index) => Err(AfpError::SampleOutOfRange { index }),
        None => Ok(()),
    }
}

/// Reject buffers that contain NaN or ±Inf.
#[inline]
pub(crate) fn reject_non_finite(samples: &[f32]) -> Result<()> {
    if all_of(samples, f32::is_finite) {
        return Ok(());
    }
    match samples.iter().position(|s| !s.is_finite()) {
        Some(index) => Err(AfpError::NonFiniteSample { index }),
        None => Ok(()),
    }
}

/// False for a NaN too.
#[inline(always)]
fn is_usable(sample: f32) -> bool {
    sample.abs() <= MAX_SAMPLE
}

#[inline]
fn all_usable(samples: &[f32]) -> bool {
    all_of(samples, is_usable)
}

/// Whether `test` holds for every sample.
///
/// Checks a block at a time without leaving it early, which the compiler
/// can vectorise; a plain `all` tests one sample per step.
#[inline(always)]
fn all_of(samples: &[f32], test: impl Fn(f32) -> bool) -> bool {
    samples
        .chunks(64)
        .all(|block| block.iter().fold(true, |ok, &s| ok & test(s)))
}

/// Truncate a streaming `push` chunk to `max` samples when configured.
#[inline]
pub(crate) fn truncate_push(samples: &[f32], max: Option<usize>) -> &[f32] {
    match max {
        Some(limit) if samples.len() > limit => &samples[..limit],
        _ => samples,
    }
}

/// How many samples a classical streaming `push` copies into its carry at
/// a time.
///
/// Frames are cut from the carry as each block lands, so the carry never
/// holds more than `n_fft − 1 + PUSH_BLOCK` samples however large the push
/// is. Copying a whole push in first made the carry — whose capacity a
/// stream keeps for life — as large as the largest push it ever received
/// (19 MB after one 10-minute push at 8 kHz), and reallocated it, on the
/// hot path, whenever a push outgrew every earlier one.
pub(crate) const PUSH_BLOCK: usize = 1024;

/// Append `samples` to `carry`, replacing with `0.0` any value that
/// [`check_samples`] would reject.
///
/// Streaming `push` is infallible, so sanitize rather than error. Clean
/// chunks take the fast `extend_from_slice` path.
#[inline]
pub(crate) fn extend_sanitized(carry: &mut Vec<f32>, samples: &[f32]) {
    if all_usable(samples) {
        carry.extend_from_slice(samples);
        return;
    }
    carry.reserve(samples.len());
    for &s in samples {
        carry.push(if is_usable(s) { s } else { 0.0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn reject_ok_on_finite() {
        assert!(reject_non_finite(&[0.0, 1.0, -0.5]).is_ok());
    }

    #[test]
    fn reject_reports_first_nan_index() {
        let err = reject_non_finite(&[0.0, f32::NAN, f32::INFINITY]).unwrap_err();
        assert!(matches!(err, AfpError::NonFiniteSample { index: 1 }));
    }

    #[test]
    fn a_bad_sample_is_found_wherever_it_sits_in_a_block() {
        for index in [0, 1, 63, 64, 65, 127, 128, 199] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut samples = vec![0.25_f32; 200];
                samples[index] = bad;
                let err = reject_non_finite(&samples).unwrap_err();
                assert!(matches!(err, AfpError::NonFiniteSample { index: i } if i == index));
            }
        }
        assert!(reject_non_finite(&[]).is_ok());
        assert!(reject_non_finite(&[f32::MAX; 130]).is_ok());
    }

    #[test]
    fn samples_past_the_limit_are_rejected_after_non_finite_ones() {
        let over = f32::from_bits(MAX_SAMPLE.to_bits() + 1);
        assert!(check_samples(&[MAX_SAMPLE, -MAX_SAMPLE, 0.0, f32::MIN_POSITIVE]).is_ok());
        for bad in [over, -over, f32::MAX] {
            let mut samples = vec![0.25_f32; 200];
            samples[130] = bad;
            let err = check_samples(&samples).unwrap_err();
            assert!(matches!(err, AfpError::SampleOutOfRange { index: 130 }));
            samples[190] = f32::NAN;
            let err = check_samples(&samples).unwrap_err();
            assert!(matches!(err, AfpError::NonFiniteSample { index: 190 }));
        }
    }

    #[test]
    fn truncate_push_respects_limit() {
        let s = [1.0_f32; 10];
        assert_eq!(truncate_push(&s, Some(4)).len(), 4);
        assert_eq!(truncate_push(&s, None).len(), 10);
    }

    #[test]
    fn extend_sanitized_replaces_what_cannot_be_used() {
        let mut carry = vec![];
        extend_sanitized(&mut carry, &[1.0, f32::NAN, 2.0, 2.0 * MAX_SAMPLE, 3.0]);
        extend_sanitized(&mut carry, &[MAX_SAMPLE, 4.0]);
        assert_eq!(carry, vec![1.0, 0.0, 2.0, 0.0, 3.0, MAX_SAMPLE, 4.0]);
    }
}
