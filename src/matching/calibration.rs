//! Calibrated confidence scores: map each matcher's heterogeneous raw
//! evidence onto one shared probability scale.
//!
//! [`MatchResult::score`] lives in incompatible units per algorithm (share of
//! landmarks found, `1 − BER`). Thresholds therefore do not transfer, and
//! fusing matchers (cascades, ensembles, similarity-style APIs) needs a common
//! scale. This module provides it: one closed-form logistic map per algorithm,
//! `σ(k·(x − mid))`. For Wang and Panako `x` is the score; for Haitsma see
//! [`calibrated_haitsma`].
//!
//! # How the numbers were chosen
//!
//! From the scores of 143 recordings, each as clips of 2.2 to 10 seconds
//! played at other speeds and tempos, with noise and as MP3, against
//! themselves and against each other (20,306 pairs of different recordings);
//! see `docs/ROBUSTNESS.md`, "Calibrated confidence".
//!
//! `mid`, the score of even odds, is the default decision threshold of the
//! matcher. That is deliberately careful: a logistic regression on the same
//! scores puts it lower and makes the map steeper, but 143 recordings are not
//! every recording. `k` puts the highest score two different recordings
//! reached well below even odds: at 0.27 for Wang, and below 0.1 for the others.
//! Two numbers per algorithm, auditable in one glance,
//! refittable by users on their own catalogs. The constants carry a version of
//! their own (`WANG_V2_*`), so that a stored probability can be told from one
//! of another map.
//!
//! # Non-goals
//!
//! - Raw fields are untouched: [`MatchResult`], configs, thresholds, and
//!   `is_match` semantics are frozen. A caller that never invokes these
//!   maps observes zero change.
//! - The maps are *not* clamped and are not a shared floor: a
//!   [`MatchResult::NONE`] (score 0) maps to a small value whose magnitude
//!   depends on the algorithm's midpoint and slope: ≈5e-5 for Wang and
//!   Panako, ≈1e-21 for Haitsma.
//!   Treat the output as a probability, not as a signal that a match
//!   exists; `is_match` remains the decision. A `NaN` in the result
//!   propagates.

use crate::matching::MatchResult;

#[inline]
fn logistic(z: f32) -> f32 {
    // `libm` rather than `f32::exp`: std defers to the platform C library,
    // so the same score could map to a different probability per OS.
    1.0 / (1.0 + libm::expf(-z))
}

/// Wang calibration: even odds at a score of 0.05. The highest score of two
/// different recordings, 0.045 in a clip of 2.2 s, maps to ≈0.27; that of 10 s
/// clips, 0.016, to ≈0.001.
pub const WANG_V2_MID: f32 = 0.05;
/// See [`WANG_V2_MID`].
pub const WANG_V2_SLOPE: f32 = 200.0;

/// Panako calibration: even odds at a score of 0.05. The highest score of two
/// different recordings, 0.035, maps to ≈0.05.
pub const PANAKO_V2_MID: f32 = 0.05;
/// See [`PANAKO_V2_MID`].
pub const PANAKO_V2_SLOPE: f32 = 200.0;

/// Haitsma calibration: even odds at a score of 0.60, which is a bit error
/// rate of 0.40. The highest score of two different recordings, 0.57, maps to
/// ≈0.09.
pub const HAITSMA_V2_MID: f32 = 0.60;
/// See [`HAITSMA_V2_MID`].
pub const HAITSMA_V2_SLOPE: f32 = 80.0;

/// Estimated P(same recording | Wang evidence): logistic map of the
/// score. Map version 2; see module docs.
#[inline]
#[must_use]
pub fn calibrated_wang(r: &MatchResult) -> f32 {
    logistic(WANG_V2_SLOPE * (r.score - WANG_V2_MID))
}

/// Estimated P(same recording | Panako evidence): logistic map of the
/// score. Map version 2; see module docs.
#[inline]
#[must_use]
pub fn calibrated_panako(r: &MatchResult) -> f32 {
    logistic(PANAKO_V2_SLOPE * (r.score - PANAKO_V2_MID))
}

/// Estimated P(same recording | Haitsma evidence): logistic map of `1 − BER`.
/// Map version 2; see module docs.
///
/// That is the score of an alignment over the whole query. The score of one
/// over a part of it is lower, which ranks them, but a minute that two
/// recordings share is no less certain for the hour they do not. What makes a
/// rate less certain is a short overlap, where chance varies more: it counts for
/// no more than its significance (`prominence`) is worth, with even odds at
/// the 6 standard deviations that [`HaitsmaMatchConfig`] asks for.
///
/// [`HaitsmaMatchConfig`]: crate::matching::HaitsmaMatchConfig
#[inline]
#[must_use]
pub fn calibrated_haitsma(r: &MatchResult) -> f32 {
    let x = if r.votes == 0 {
        // No alignment.
        r.score
    } else {
        let below_chance = r.prominence * super::haitsma::chance_deviation(r.votes as usize) as f32;
        let most = (HAITSMA_V2_MID - 0.5) / 6.0 * r.prominence;
        0.5 + if most < below_chance {
            most
        } else {
            below_chance
        }
    };
    logistic(HAITSMA_V2_SLOPE * (x - HAITSMA_V2_MID))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching::MatchResult;

    fn scored(score: f32) -> MatchResult {
        MatchResult {
            score,
            ..MatchResult::NONE
        }
    }

    #[test]
    fn maps_are_bit_exact_everywhere() {
        // `logistic` goes through `libm`, so these bits are the same on
        // every target and OS; `f32::exp` would make them depend on the
        // platform C library.
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for i in 0..=1000_u16 {
            let r = scored(f32::from(i) / 1000.0);
            for p in [
                calibrated_wang(&r),
                calibrated_panako(&r),
                calibrated_haitsma(&r),
            ] {
                for b in p.to_bits().to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        assert_eq!(
            h, 0xff25_4190_609b_31b2,
            "calibrated outputs changed: {h:#018x}"
        );
    }

    #[test]
    fn maps_span_unit_interval_monotonically() {
        for f in [
            calibrated_wang as fn(&MatchResult) -> f32,
            calibrated_panako,
            calibrated_haitsma,
        ] {
            let a = f(&scored(0.0));
            let b = f(&scored(0.5));
            let c = f(&scored(1.0));
            assert!(a < b && b <= c, "map must be monotone increasing");
            assert!(a < 0.05 && c > 0.95, "map must span the interval");
        }
    }

    /// Even odds at the default threshold, little below it for the highest
    /// score two different recordings reached (docs/ROBUSTNESS.md).
    #[test]
    fn maps_are_anchored_at_the_default_thresholds() {
        use crate::matching::{HaitsmaMatchConfig, PanakoMatchConfig, WangMatchConfig};

        let wang = WangMatchConfig::default().min_score;
        assert_eq!(calibrated_wang(&scored(wang)), 0.5);
        assert!(calibrated_wang(&scored(0.045)) < 0.3);
        assert!(calibrated_wang(&scored(0.016)) < 0.002);
        let panako = PanakoMatchConfig::default().min_score;
        assert_eq!(calibrated_panako(&scored(panako)), 0.5);
        assert!(calibrated_panako(&scored(0.035)) < 0.05);
        let haitsma = 1.0 - HaitsmaMatchConfig::default().max_ber;
        assert!((calibrated_haitsma(&scored(haitsma)) - 0.5).abs() < 1e-4);
        assert!(calibrated_haitsma(&scored(0.57)) < 0.1);
    }

    /// The minute that two long recordings share is as certain as the same
    /// minute alone, and a low rate over a moment is not.
    #[test]
    fn haitsma_evidence_counts_whatever_else_the_recordings_hold() {
        use crate::classical::HaitsmaFingerprint;
        use crate::matching::{HaitsmaMatchConfig, HaitsmaMatcher, Matcher, XorShift};

        let mut rng = XorShift(0xCA11);
        let mut frames =
            |n: usize| -> alloc::vec::Vec<u32> { (0..n).map(|_| rng.next()).collect() };
        let (shared, before, after) = (frames(1_000), frames(9_000), frames(9_000));
        let mut flips = XorShift(0xF11B);
        // Three bits in ten are wrong, in 19 frames of 20.
        let noisy = shared.iter().enumerate().map(|(i, &frame)| {
            let wrong = (0..32).filter(|_| i % 20 > 0 && flips.next() % 10 < 3);
            wrong.fold(frame, |frame, bit| frame ^ (1 << bit))
        });
        let fp = |parts: [&[u32]; 2]| HaitsmaFingerprint {
            frames: parts.concat(),
            frames_per_sec: 78.125,
        };
        let noisy: alloc::vec::Vec<u32> = noisy.collect();
        let matcher = HaitsmaMatcher::default();
        let alone = matcher.match_one(&fp([&noisy, &[]]), &fp([&shared, &[]]));
        let within = matcher.match_one(&fp([&noisy, &before]), &fp([&after, &shared]));
        assert!(alone.is_match && within.is_match);
        assert_eq!((alone.votes, within.votes), (1_000, 1_000));
        assert!(within.score < 0.6 && alone.score > 0.65);
        let p = calibrated_haitsma(&alone);
        assert!(p > 0.95, "{p}");
        assert_eq!(calibrated_haitsma(&within), p);

        // Forty frames that agree no better than the best of some thousand
        // offsets do by chance.
        let lucky = MatchResult {
            score: 0.74,
            votes: 40,
            prominence: 4.0,
            ..MatchResult::NONE
        };
        let p = calibrated_haitsma(&lucky);
        assert!(p < 0.1, "{p}");
        let least = HaitsmaMatchConfig::default();
        let on_the_line = MatchResult {
            votes: least.min_overlap_frames,
            prominence: least.min_significance,
            ..lucky
        };
        assert!((calibrated_haitsma(&on_the_line) - 0.5).abs() < 0.02);
    }

    #[test]
    fn none_maps_to_epsilon_not_zero() {
        for f in [
            calibrated_wang as fn(&MatchResult) -> f32,
            calibrated_panako,
            calibrated_haitsma,
        ] {
            let p = f(&MatchResult::NONE);
            assert!(
                p > 0.0 && p < 0.05,
                "NONE must map to a small epsilon, got {p}"
            );
        }
    }

    #[test]
    fn inherent_methods_delegate_to_free_functions() {
        use crate::matching::{
            HaitsmaIndex, HaitsmaMatchConfig, HaitsmaMatcher, Matcher, PanakoIndex,
            PanakoMatchConfig, PanakoMatcher, WangIndex, WangMatchConfig, WangMatcher,
        };

        let r = scored(0.5);
        let wang = WangMatcher::new(WangMatchConfig::default());
        assert_eq!(wang.calibrated_score(&r), calibrated_wang(&r));
        let panako = PanakoMatcher::new(PanakoMatchConfig::default());
        assert_eq!(panako.calibrated_score(&r), calibrated_panako(&r));
        let haitsma = HaitsmaMatcher::new(HaitsmaMatchConfig::default());
        assert_eq!(haitsma.calibrated_score(&r), calibrated_haitsma(&r));

        assert_eq!(
            WangIndex::build(&[], 100).calibrated_score(&r),
            calibrated_wang(&r)
        );
        assert_eq!(
            HaitsmaIndex::build(&[], 100).calibrated_score(&r),
            calibrated_haitsma(&r)
        );
        assert_eq!(
            PanakoIndex::build(&[], 100).calibrated_score(&r),
            calibrated_panako(&r)
        );
    }
}
