//! Shared PCM validation helpers (finite checks, push truncation).

use alloc::vec::Vec;

use crate::{AfpError, Result};

/// Reject buffers that contain NaN or ±Inf.
///
/// Offline `extract` paths call this so non-finite PCM cannot poison
/// peaks/hashes with an `Ok` result.
#[inline]
pub(crate) fn reject_non_finite(samples: &[f32]) -> Result<()> {
    if all_finite(samples) {
        return Ok(());
    }
    match samples.iter().position(|s| !s.is_finite()) {
        Some(index) => Err(AfpError::NonFiniteSample { index }),
        None => Ok(()),
    }
}

/// `true` when no sample is NaN or ±Inf.
///
/// Checks a block at a time without leaving it early, which the compiler
/// can vectorise; a plain `all` tests one sample per step.
#[inline]
fn all_finite(samples: &[f32]) -> bool {
    samples
        .chunks(64)
        .all(|block| block.iter().fold(true, |ok, s| ok & s.is_finite()))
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

/// Append `samples` to `carry`, replacing any non-finite value with `0.0`.
///
/// Streaming `push` is infallible, so sanitize rather than error. Clean
/// (all-finite) chunks take the fast `extend_from_slice` path.
#[inline]
pub(crate) fn extend_sanitized(carry: &mut Vec<f32>, samples: &[f32]) {
    if all_finite(samples) {
        carry.extend_from_slice(samples);
        return;
    }
    carry.reserve(samples.len());
    for &s in samples {
        carry.push(if s.is_finite() { s } else { 0.0 });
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
    fn truncate_push_respects_limit() {
        let s = [1.0_f32; 10];
        assert_eq!(truncate_push(&s, Some(4)).len(), 4);
        assert_eq!(truncate_push(&s, None).len(), 10);
    }

    #[test]
    fn extend_sanitized_replaces_nan() {
        let mut carry = vec![];
        extend_sanitized(&mut carry, &[1.0, f32::NAN, 2.0]);
        assert_eq!(carry, vec![1.0, 0.0, 2.0]);
    }
}
