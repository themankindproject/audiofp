//! Panako matcher — tempo-invariant 2-D Hough voter.
//!
//! Panako's β does not depend on tempo, but under a time scale `s` the
//! alignment is a **line** `t_ref ≈ s·t_query + b`, not a constant
//! offset. So voting happens in 2-D `(scale, offset)` space.
//!
//! # Algorithm
//!
//! 1. **Index the reference** — `hash → [(t_anchor, t_c)]`, dropping
//!    hashes whose posting list exceeds `max_postings_per_hash`.
//! 2. **Match & vote** — for each query triple, for each ref triple with
//!    the same hash: compute the local scale `s = ref_span / query_span` and
//!    the reference frame that the middle of the query lines up with (of a
//!    window of about ten seconds, if the query is longer). Vote into a
//!    sparse 2-D accumulator `(scale_bin, offset_bin)` if
//!    `s ∈ [scale_min, scale_max]`.
//! 3. **Peak** — find the accumulator bin with the most votes, each summed
//!    with its ±(1 scale-bin, ±tol offset-bin) neighbourhood by a sorted sweep
//!    and prefix sums — `O(B log B)` for `B` occupied bins.
//! 4. **Fit** `t_ref = s·t_query + b` by least squares to the anchor pairs near
//!    the peak, then to those near the better line, over the whole query.
//! 5. **Score** — the share of the query's hashes that lie on the line, with
//!    checks on the prominence of the peak and on how many different moments
//!    of the query are involved.
//!
//! # Performance
//!
//! - Time: `O(R + matched_pairs + B log B)`. Heavier than Wang (2-D grid)
//!   but still fast for song-length inputs.
//! - Memory: sparse accumulator, transient per-match.
//!
//! See [#100](https://github.com/themankindproject/audiofp/issues/100)
//! for tracking.

extern crate alloc;

use alloc::vec::Vec;

use crate::classical::PanakoFingerprint;
use crate::matching::consolidate::{MAX_VOTES_PER_QUERY, push_capped, votes_needed};
use crate::matching::maps::{KeyFilter, SortedPostings};
use crate::matching::panako_align::{Aligner, Hit};
use crate::matching::{MatchResult, Matcher, frames_per_sec_compatible};

/// Configuration for [`PanakoMatcher`].
///
/// # Scale search vs reported `time_scale`
///
/// `scale_min` / `scale_max` / `scale_bins` describe the **internal**
/// Hough grid for `s = ref_span / query_span`. The public
/// [`MatchResult::time_scale`] is the reciprocal `1/s` (query/reference
/// duration), clamped to `[0.5, 2.0]` on output.
///
/// Default search is `s ∈ [0.80, 1.25]` (~±25 %). A true 2× speed-up
/// (`s ≈ 2`) is outside that grid and will not be recovered — widen
/// `scale_min`/`scale_max` if you need larger tempo ratios. The wider
/// output clamp cannot invent votes the accumulator never saw.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PanakoMatchConfig {
    /// Minimum **internal** time-scale `s = ref/query` to search. Default 0.80.
    pub scale_min: f32,
    /// Maximum **internal** time-scale `s = ref/query` to search. Default 1.25.
    pub scale_max: f32,
    /// Number of scale bins. Default 24 (~2% resolution). Must be > 0.
    pub scale_bins: u32,
    /// Consolidate votes within ±N frames. Default 1.
    pub offset_tolerance_frames: u32,
    /// Absolute floor on peak vote count. Default 5.
    pub min_votes: u32,
    /// Decision threshold on the normalised score in `[0, 1]`. Default 0.05.
    ///
    /// `docs/ROBUSTNESS.md` has the scores of unrelated recordings it was set
    /// from.
    pub min_score: f32,
    /// Peak ÷ background floor. Default 5.0.
    pub min_prominence: f32,
    /// Skip hashes whose reference posting list exceeds this. Default 100.
    ///
    /// Read by [`PanakoMatcher`] and [`PanakoRefIndex::build`]. A
    /// [`PanakoIndex`](super::PanakoIndex) takes its limit as an argument
    /// to `build` / `insert` instead, and its `query` ignores this field.
    pub max_postings_per_hash: u32,
    /// How many different moments of the query must support the match, in
    /// quarter seconds. Default 2. One drum hit gives many hashes and is one
    /// moment.
    pub min_moments: u32,
}

impl Default for PanakoMatchConfig {
    fn default() -> Self {
        Self {
            scale_min: 0.80,
            scale_max: 1.25,
            scale_bins: 24,
            offset_tolerance_frames: 1,
            min_votes: 5,
            min_score: 0.05,
            min_prominence: 5.0,
            max_postings_per_hash: 100,
            min_moments: 2,
        }
    }
}

crate::setters::impl_setters!(PanakoMatchConfig {
    with_scale_min => scale_min: f32,
    with_scale_max => scale_max: f32,
    with_scale_bins => scale_bins: u32,
    with_offset_tolerance_frames => offset_tolerance_frames: u32,
    with_min_votes => min_votes: u32,
    with_min_score => min_score: f32,
    with_min_prominence => min_prominence: f32,
    with_max_postings_per_hash => max_postings_per_hash: u32,
    with_min_moments => min_moments: u32,
});

/// Offline 1:1 Panako matcher (2-D Hough + least-squares fit).
///
/// The only matcher that produces a meaningful [`MatchResult::time_scale`];
/// all others report 1.0 (constant tempo). Scale estimates outside the
/// wider `[0.5, 2.0]` range are clamped (see `match_one`).
pub struct PanakoMatcher {
    cfg: PanakoMatchConfig,
}

impl core::fmt::Debug for PanakoMatcher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PanakoMatcher")
            .field("config", &self.cfg)
            .finish()
    }
}

/// Prebuilt reference index for [`PanakoMatcher::match_one_prebuilt`].
///
/// Holds the stop-hash-filtered inverted index `hash → [(t_anchor, t_c)]`
/// (the two triplet times matching reads) plus the reference's
/// `frames_per_sec`. Build once with [`PanakoRefIndex::build`], then
/// match many queries against the same reference without rebuilding the
/// index on every call.
///
/// The two entry points are guaranteed to agree: `match_one` runs
/// `match_one_prebuilt` on an index of just the reference hashes its query
/// carries, which answers every lookup that query makes exactly as the
/// full index does.
pub struct PanakoRefIndex {
    postings: SortedPostings<(u32, u32)>,
    frames_per_sec: f32,
    hash_count: usize,
}

impl core::fmt::Debug for PanakoRefIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PanakoRefIndex")
            .field("frames_per_sec", &self.frames_per_sec)
            .field("hash_count", &self.hash_count)
            .field("unique_hashes", &self.postings.num_hashes())
            .finish_non_exhaustive()
    }
}

impl PanakoRefIndex {
    /// Build the index for `reference` using the stop-hash policy from
    /// `cfg` (`max_postings_per_hash`). Returns `None` when the reference
    /// has no hashes or every hash is filtered out.
    #[must_use]
    pub fn build(reference: &PanakoFingerprint, cfg: &PanakoMatchConfig) -> Option<Self> {
        Self::build_for(reference, cfg, None)
    }

    /// [`PanakoRefIndex::build`], indexing only the reference hashes
    /// `wanted` may contain when it is given. A kept hash keeps all of its
    /// postings, in order, so its stop-hash count and every lookup of it
    /// are those of the full index.
    fn build_for(
        reference: &PanakoFingerprint,
        cfg: &PanakoMatchConfig,
        wanted: Option<&KeyFilter>,
    ) -> Option<Self> {
        let postings = SortedPostings::build_from_panako(
            &reference.hashes,
            cfg.max_postings_per_hash,
            wanted,
        )?;
        Some(Self {
            postings,
            frames_per_sec: reference.frames_per_sec,
            hash_count: reference.hashes.len(),
        })
    }

    /// Number of hashes in the (unfiltered) reference fingerprint.
    #[must_use]
    pub fn len(&self) -> usize {
        self.hash_count
    }

    /// `true` when the reference fingerprint was empty / non-matchable.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hash_count == 0
    }
}

impl Matcher for PanakoMatcher {
    type Fingerprint = PanakoFingerprint;
    type Config = PanakoMatchConfig;

    fn new(cfg: Self::Config) -> Self {
        Self {
            cfg: normalize_config(cfg),
        }
    }

    fn config(&self) -> &Self::Config {
        &self.cfg
    }

    fn match_one(&self, query: &Self::Fingerprint, reference: &Self::Fingerprint) -> MatchResult {
        // Soft-fail on fps mismatch in all builds (audit 67-5). A silent
        // conversion with the reference rate would produce wrong `offset.ms`.
        if !frames_per_sec_compatible(query.frames_per_sec, reference.frames_per_sec) {
            return MatchResult::NONE;
        }

        if query.hashes.is_empty() || reference.hashes.is_empty() {
            return MatchResult::NONE;
        }

        // Build-then-prebuilt, so both paths agree. Only a reference hash
        // the query carries can be looked up, so only those are indexed:
        // a map entry for every hash of a whole track was most of the cost
        // of matching a short clip against it.
        let wanted = KeyFilter::new(query.hashes.iter().map(|h| h.hash), 64);
        match PanakoRefIndex::build_for(reference, &self.cfg, Some(&wanted)) {
            Some(index) => self.match_one_prebuilt(query, &index),
            None => MatchResult::NONE,
        }
    }
}

impl PanakoMatcher {
    /// Estimated P(same recording | Panako evidence) for a `match_one` /
    /// `match_one_prebuilt` result: logistic map of the
    /// score, map version 2 (see `matching::calibration`).
    ///
    /// Raw fields are untouched — this maps them onto the shared
    /// cross-matcher probability scale. `MatchResult::NONE` maps to ≈5e-5.
    #[must_use]
    pub fn calibrated_score(&self, r: &MatchResult) -> f32 {
        super::calibration::calibrated_panako(r)
    }

    /// Match `query` against a reference whose index was built once
    /// ([`PanakoRefIndex::build`]), skipping the per-call index
    /// build.
    ///
    /// Produces exactly the [`Matcher::match_one`] result for the same
    /// query/reference pair.
    #[must_use]
    pub fn match_one_prebuilt(
        &self,
        query: &PanakoFingerprint,
        reference: &PanakoRefIndex,
    ) -> MatchResult {
        // Soft-fail on fps mismatch.
        if !frames_per_sec_compatible(query.frames_per_sec, reference.frames_per_sec) {
            return MatchResult::NONE;
        }

        if query.hashes.is_empty() || reference.is_empty() {
            return MatchResult::NONE;
        }

        let postings = &reference.postings;
        // Capped like the index queries: the reference side is stop-hash
        // filtered but the query side is not, so a query that repeats one
        // hash (a loop, or a crafted `.afp`) multiplies its hits by up to
        // `max_postings_per_hash`.
        let mut hits: Vec<Hit> =
            Vec::with_capacity((query.hashes.len() * 2).min(MAX_VOTES_PER_QUERY));
        'query: for (query, h) in (0..).zip(&query.hashes) {
            for &reference in postings.get(h.hash) {
                let hit = Hit { query, reference };
                if !push_capped(&mut hits, hit, MAX_VOTES_PER_QUERY) {
                    break 'query;
                }
            }
        }
        let needed = votes_needed(self.cfg.min_votes, self.cfg.min_score, query.hashes.len());
        if hits.len() < needed as usize {
            return MatchResult::NONE;
        }
        Aligner::new(&query.hashes, &self.cfg)
            .align(&hits, query.hashes.len(), reference.frames_per_sec, 0.0)
            .unwrap_or(MatchResult::NONE)
    }
}

/// Normalize a [`PanakoMatchConfig`] so the Hough grid is always
/// well-formed.
///
/// A degenerate scale grid (`scale_bins == 0`, non-finite bounds, or
/// `scale_max ≤ scale_min`) used to be caught only by a `debug_assert`
/// — in release builds it silently produced `scale_per_bin` = 0 / ∞ /
/// NaN, collapsing every vote into saturated bins and yielding garbage
/// results. Normalization replaces those fields with the defaults so
/// every build behaves identically; well-formed configs pass through
/// untouched.
pub(crate) fn normalize_config(mut cfg: PanakoMatchConfig) -> PanakoMatchConfig {
    const DEFAULT_SCALE_MIN: f32 = 0.80;
    const DEFAULT_SCALE_MAX: f32 = 1.25;
    const DEFAULT_SCALE_BINS: u32 = 24;

    if cfg.scale_bins == 0 {
        cfg.scale_bins = DEFAULT_SCALE_BINS;
    }
    if !(cfg.scale_min.is_finite() && cfg.scale_max.is_finite() && cfg.scale_max > cfg.scale_min) {
        cfg.scale_min = DEFAULT_SCALE_MIN;
        cfg.scale_max = DEFAULT_SCALE_MAX;
    }
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classical::PanakoHash;
    use crate::matching::PanakoIndex;
    use alloc::vec;

    /// Build a synthetic Panako fingerprint.
    fn make_fp(triples: &[(u32, u32, u32)], hash_offset: u32) -> PanakoFingerprint {
        PanakoFingerprint {
            hashes: triples
                .iter()
                .enumerate()
                .map(|(i, &(ta, _, tc))| PanakoHash {
                    hash: (i as u32).wrapping_add(hash_offset),
                    t_anchor: ta,
                    t_c: tc,
                })
                .collect(),
            frames_per_sec: 62.5,
        }
    }

    /// `match_one` indexes only the reference hashes its query carries; the
    /// result must be exactly what the full prebuilt index gives — stop
    /// hashes and misses included.
    #[test]
    fn match_one_agrees_with_the_full_prebuilt_index() {
        let mut x: u32 = 0x2545_F491;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut matched = 0;
        for case in 0..300_usize {
            let hash_space = [50, 400, 5_000][case % 3];
            let cfg = PanakoMatchConfig {
                max_postings_per_hash: [1, 3, 100][case / 3 % 3],
                min_votes: [0, 3][case / 9 % 2],
                ..Default::default()
            };
            let triplet = |hash: u32, t_anchor: u32, span: u32| PanakoHash {
                hash,
                t_anchor,
                t_c: t_anchor + span,
            };
            let reference = PanakoFingerprint {
                hashes: (0..600)
                    .map(|_| triplet(next() % hash_space, next() % 3_000, 8 + next() % 8))
                    .collect(),
                frames_per_sec: 62.5,
            };
            // A shifted clip of the reference diluted with unrelated
            // triplets, or (every fourth case) unrelated triplets alone.
            let start = (next() % 400) as usize;
            let clip = &reference.hashes[start..start + 80];
            let mut hashes: Vec<PanakoHash> = if case % 4 == 0 {
                Vec::new()
            } else {
                clip.iter()
                    .map(|h| {
                        let (hash, t_anchor, span) = (h.hash, h.t_anchor, h.t_c - h.t_anchor);
                        triplet(hash, t_anchor + 17, span)
                    })
                    .collect()
            };
            hashes.extend(
                (0..40).map(|_| triplet(next() % (hash_space * 2), next() % 500, 8 + next() % 8)),
            );
            let query = PanakoFingerprint {
                hashes,
                frames_per_sec: 62.5,
            };

            let matcher = PanakoMatcher::new(cfg.clone());
            let direct = matcher.match_one(&query, &reference);
            let prebuilt = PanakoRefIndex::build(&reference, &cfg)
                .map_or(MatchResult::NONE, |index| {
                    matcher.match_one_prebuilt(&query, &index)
                });
            assert_eq!(direct, prebuilt, "case {case}");
            matched += usize::from(direct.is_match);
        }
        assert!(matched > 20, "only {matched} of 300 cases matched");
    }

    #[test]
    fn config_defaults() {
        let c = PanakoMatchConfig::default();
        assert!((c.scale_min - 0.80).abs() < 1e-6);
        assert!((c.scale_max - 1.25).abs() < 1e-6);
        assert_eq!(c.scale_bins, 24);
        assert_eq!(c.min_moments, 2);
    }

    #[test]
    fn empty_query_returns_none() {
        let m = PanakoMatcher::new(PanakoMatchConfig::default());
        let q = make_fp(&[], 0);
        let r = make_fp(&[(10, 20, 30)], 0);
        assert_eq!(m.match_one(&q, &r), MatchResult::NONE);
    }

    #[test]
    fn empty_reference_returns_none() {
        let m = PanakoMatcher::new(PanakoMatchConfig::default());
        let q = make_fp(&[(10, 20, 30)], 0);
        let r = make_fp(&[], 0);
        assert_eq!(m.match_one(&q, &r), MatchResult::NONE);
    }

    #[test]
    fn self_match() {
        let m = PanakoMatcher::new(PanakoMatchConfig::default());
        let fp = make_fp(
            &[
                (10, 15, 25),
                (50, 55, 65),
                (90, 95, 105),
                (130, 135, 145),
                (170, 175, 185),
                (210, 215, 225),
                (250, 255, 265),
                (290, 295, 305),
            ],
            0,
        );
        let res = m.match_one(&fp, &fp);
        assert!(res.is_match, "self-match must be positive: {res:?}");
        assert_eq!(res.offset.frames, 0, "self-match offset must be zero");
        assert!(
            (res.time_scale - 1.0).abs() < 0.1,
            "self-match scale must be ~1.0: {}",
            res.time_scale
        );
    }

    #[test]
    fn constant_tempo_offset_recovery() {
        // Query is shifted +50 frames relative to reference; same tempo.
        let m = PanakoMatcher::new(PanakoMatchConfig {
            ..Default::default()
        });
        let r = make_fp(
            &[
                (150, 155, 165),
                (190, 195, 205),
                (230, 235, 245),
                (270, 275, 285),
                (310, 315, 325),
                (350, 355, 365),
                (390, 395, 405),
                (430, 435, 445),
            ],
            0,
        );
        let q = make_fp(
            &[
                (100, 105, 115),
                (140, 145, 155),
                (180, 185, 195),
                (220, 225, 235),
                (260, 265, 275),
                (300, 305, 315),
                (340, 345, 355),
                (380, 385, 395),
            ],
            0,
        );
        let res = m.match_one(&q, &r);
        assert!(res.is_match, "shifted match expected: {res:?}");
        assert_eq!(
            res.offset.frames, 50,
            "offset must be +50, got {}",
            res.offset.frames
        );
    }

    #[test]
    fn tempo_stretch_still_matches() {
        // Simulate ~10% query speed-up: query timestamps are compressed.
        // Internal s = ref_span / query_span ≈ 1/0.9 ≈ 1.111.
        // Public time_scale = 1/s ≈ 0.90 (query/reference duration).
        let m = PanakoMatcher::new(PanakoMatchConfig {
            scale_min: 0.85,
            scale_max: 1.20,
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        });

        let normal = make_fp(
            &[
                (100, 120, 150),
                (200, 220, 250),
                (300, 320, 350),
                (400, 420, 450),
                (500, 520, 550),
                (600, 620, 650),
                (700, 720, 750),
                (800, 820, 850),
            ],
            0,
        );
        // ~10% faster query (timestamps compressed by 0.9).
        let fast = make_fp(
            &[
                (90, 108, 135),
                (180, 198, 225),
                (270, 288, 315),
                (360, 378, 405),
                (450, 468, 495),
                (540, 558, 585),
                (630, 648, 675),
                (720, 738, 765),
            ],
            0,
        );
        let res = m.match_one(&fast, &normal);
        assert!(res.is_match, "tempo-stretched variant must match: {res:?}");
        assert!(
            (res.time_scale - 0.9).abs() < 0.08,
            "expected public time_scale ~0.90 (query/ref), got {}",
            res.time_scale
        );
        assert!(res.score.is_finite() && res.prominence.is_finite());
    }

    #[test]
    fn negative_offset_recovery() {
        // Query starts before reference → negative δ.
        let m = PanakoMatcher::new(PanakoMatchConfig {
            ..Default::default()
        });
        let r = make_fp(
            &[
                (100, 105, 115),
                (140, 145, 155),
                (180, 185, 195),
                (220, 225, 235),
                (260, 265, 275),
                (300, 305, 315),
                (340, 345, 355),
                (380, 385, 395),
            ],
            0,
        );
        let q = make_fp(
            &[
                (150, 155, 165),
                (190, 195, 205),
                (230, 235, 245),
                (270, 275, 285),
                (310, 315, 325),
                (350, 355, 365),
                (390, 395, 405),
                (430, 435, 445),
            ],
            0,
        );
        let res = m.match_one(&q, &r);
        assert!(res.is_match, "negative-offset match expected: {res:?}");
        assert_eq!(
            res.offset.frames, -50,
            "offset must be -50, got {}",
            res.offset.frames
        );
    }

    #[test]
    fn prominence_clear_spike_exceeds_flat() {
        // Self-match on a sharp alignment must have higher prominence than
        // a near-empty unrelated pair (regression for B1/B5 — prominence
        // from the consolidated peak, not a HashMap-order-dependent bin).
        let m = PanakoMatcher::new(PanakoMatchConfig {
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        });
        let spike = make_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
                (210, 220, 230),
                (250, 260, 270),
                (290, 300, 310),
            ],
            0,
        );
        let flat_q = make_fp(&[(10, 20, 30), (50, 60, 70)], 9_000);
        let flat_r = make_fp(&[(10, 20, 30), (50, 60, 70)], 0);

        let spike_res = m.match_one(&spike, &spike);
        let flat_res = m.match_one(&flat_q, &flat_r);
        assert!(spike_res.is_match, "self-match must succeed: {spike_res:?}");
        assert!(
            spike_res.prominence > flat_res.prominence,
            "clear spike prominence {} must exceed flat {}",
            spike_res.prominence,
            flat_res.prominence
        );
        assert!(spike_res.prominence.is_finite());
    }

    #[test]
    fn mismatched_frames_per_sec_returns_none() {
        let m = PanakoMatcher::new(PanakoMatchConfig::default());
        let mut a = make_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
                (210, 220, 230),
                (250, 260, 270),
                (290, 300, 310),
            ],
            0,
        );
        let b = a.clone();
        a.frames_per_sec = 31.25;
        let res = m.match_one(&a, &b);
        assert_eq!(res, MatchResult::NONE);
    }

    #[test]
    fn self_match_time_scale_near_one() {
        let m = PanakoMatcher::new(PanakoMatchConfig::default());
        let fp = make_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
                (210, 220, 230),
                (250, 260, 270),
                (290, 300, 310),
            ],
            0,
        );
        let res = m.match_one(&fp, &fp);
        assert!(res.is_match, "self-match must be positive: {res:?}");
        assert_eq!(res.offset.frames, 0);
        assert!(
            (res.time_scale - 1.0).abs() < 0.05,
            "self-match time_scale must be ~1.0, got {}",
            res.time_scale
        );
    }

    #[test]
    fn unrelated_signals_no_match() {
        let m = PanakoMatcher::new(PanakoMatchConfig::default());
        let r = make_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
            ],
            0,
        );
        let q = make_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
            ],
            10_000,
        );
        let res = m.match_one(&q, &r);
        assert!(!res.is_match, "unrelated signals must not match: {res:?}");
    }

    #[test]
    fn determinism() {
        let m = PanakoMatcher::new(PanakoMatchConfig {
            ..Default::default()
        });
        let a = make_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
                (210, 220, 230),
                (250, 260, 270),
                (290, 300, 310),
            ],
            1,
        );
        let b = make_fp(
            &[
                (15, 25, 35),
                (55, 65, 75),
                (95, 105, 115),
                (135, 145, 155),
                (175, 185, 195),
                (215, 225, 235),
                (255, 265, 275),
                (295, 305, 315),
            ],
            1,
        );
        let r1 = m.match_one(&a, &b);
        let r2 = m.match_one(&a, &b);
        assert_eq!(r1, r2, "match_one must be deterministic");
    }

    #[test]
    fn low_votes_below_threshold_no_match() {
        let m = PanakoMatcher::new(PanakoMatchConfig {
            min_votes: 100,
            ..Default::default()
        });
        let fp = make_fp(&[(10, 20, 30), (50, 60, 70)], 0);
        let res = m.match_one(&fp, &fp);
        assert!(!res.is_match);
    }

    /// 20 matching triplets, alternately jittered by one frame, and no noise:
    /// the generic prominence averaged the peak's own neighbour bins as
    /// "background" (20 / (20 + 1) ≈ 0.95), so this clean match failed the
    /// default `min_prominence` of 5 in the matcher and the index.
    #[test]
    fn a_clean_jittered_match_is_prominent() {
        let mut q = Vec::new();
        let mut r = Vec::new();
        for i in 0..20_u32 {
            let ta = 30 * i;
            let jitter = i % 2;
            q.push(PanakoHash {
                hash: i,
                t_anchor: ta,
                t_c: ta + 10,
            });
            r.push(PanakoHash {
                hash: i,
                t_anchor: ta + 500 + jitter,
                t_c: ta + 510 + jitter,
            });
        }
        let q = PanakoFingerprint {
            hashes: q,
            frames_per_sec: 62.5,
        };
        let r = PanakoFingerprint {
            hashes: r,
            frames_per_sec: 62.5,
        };
        let cfg = PanakoMatchConfig::default();
        let m = PanakoMatcher::new(cfg.clone()).match_one(&q, &r);
        assert!(m.is_match, "{m:?}");
        assert!((m.offset.frames - 500).abs() <= 1, "{m:?}");
        let ix = PanakoIndex::build(core::slice::from_ref(&r), 100).query(&q, &cfg);
        assert_eq!(ix, Some((0, m)));
    }

    fn fp(hashes: Vec<PanakoHash>) -> PanakoFingerprint {
        PanakoFingerprint {
            hashes,
            frames_per_sec: 62.5,
        }
    }

    fn random(seed: u32) -> impl FnMut(u32) -> u32 {
        let mut rng = crate::matching::XorShift(seed);
        move |below| rng.next() % below
    }

    /// A query of `n` hashes over `frames` frames and its reference, which
    /// has the query from frame 700 on, `scale` times as long, with the times
    /// a frame off now and then.
    fn stretched(seed: u32, n: u32, frames: u32, scale: f64) -> (Vec<PanakoHash>, Vec<PanakoHash>) {
        let mut next = random(seed);
        let (mut q, mut r) = (Vec::new(), Vec::new());
        for i in 0..n {
            let (t_anchor, span) = (next(frames), 20 + next(70));
            q.push(PanakoHash {
                hash: seed + i,
                t_anchor,
                t_c: t_anchor + span,
            });
            let mut at = |t: u32| (f64::from(t) * scale).round() as u32 + 700 + next(2);
            r.push(PanakoHash {
                hash: seed + i,
                t_anchor: at(t_anchor),
                t_c: at(t_anchor + span),
            });
        }
        q.sort_by_key(|h| (h.t_anchor, h.t_c, h.hash));
        r.sort_by_key(|h| (h.t_anchor, h.t_c, h.hash));
        (q, r)
    }

    /// The scale one hash gives is off by a few percent. Votes that turn
    /// around the start of the query are then off by hundreds of frames at the
    /// end of a long one, and only its first seconds would agree.
    #[test]
    fn a_long_query_at_another_tempo_is_found_whole() {
        for (minutes, scale) in [(1, 1.04), (5, 0.93), (30, 1.1), (30, 1.0)] {
            let frames = minutes * 60 * 62;
            let (q, r) = stretched(0x7E57 + minutes, frames / 4, frames, scale);
            let m = PanakoMatcher::new(PanakoMatchConfig::default()).match_one(&fp(q), &fp(r));
            assert!(m.is_match, "{minutes} min at {scale}: {m:?}");
            assert!(m.score > 0.95, "{minutes} min at {scale}: {m:?}");
            assert!((m.offset.frames - 700).abs() <= 2, "{m:?}");
            assert!(
                (f64::from(m.time_scale) * scale - 1.0).abs() < 1e-3,
                "{m:?}"
            );
        }
    }

    /// Only the middle minute of a broadcast is the reference.
    #[test]
    fn a_reference_inside_a_longer_query_is_found() {
        let (mut q, r) = stretched(0xB0A7, 900, 3_750, 0.96);
        for h in &mut q {
            h.t_anchor += 9_000;
            h.t_c += 9_000;
        }
        let mut next = random(77);
        q.extend((0..3_000).map(|i| {
            let t_anchor = next(18_000);
            PanakoHash {
                hash: 0x8000_0000 + i,
                t_anchor,
                t_c: t_anchor + 30,
            }
        }));
        q.sort_by_key(|h| (h.t_anchor, h.t_c, h.hash));
        let m = PanakoMatcher::new(PanakoMatchConfig::default()).match_one(&fp(q), &fp(r));
        assert!(m.is_match, "{m:?}");
        let expected = 700 - (9_000.0 * 0.96_f64).round() as i64;
        assert!((m.offset.frames - expected).abs() <= 20, "{m:?}");
    }

    /// Three reference hashes on the line for one query hash are one piece of
    /// evidence, not three.
    #[test]
    fn score_counts_query_hashes_not_votes() {
        let (mut q, r) = stretched(0x5C0, 100, 600, 1.0);
        let r: Vec<PanakoHash> = r
            .iter()
            .flat_map(|&h| {
                (0..3).map(move |late| PanakoHash {
                    t_anchor: h.t_anchor + late,
                    t_c: h.t_c + late,
                    ..h
                })
            })
            .collect();
        // Half of the query is not in the reference.
        for h in q.iter_mut().step_by(2) {
            h.hash |= 0x8000_0000;
        }
        let m = PanakoMatcher::new(PanakoMatchConfig::default()).match_one(&fp(q), &fp(r));
        assert!(m.is_match, "{m:?}");
        assert!(m.score <= 0.5 && m.score > 0.45, "{m:?}");
        assert!(m.votes > 50, "{m:?}");
    }

    /// Any number of hashes from one instant is one coincidence.
    #[test]
    fn one_moment_is_not_enough() {
        let burst = |at: u32| -> Vec<PanakoHash> {
            (0..40)
                .map(|i| PanakoHash {
                    hash: i,
                    t_anchor: at + i % 3,
                    t_c: at + i % 3 + 40 + i,
                })
                .collect()
        };
        let (q, r) = (fp(burst(64)), fp(burst(500)));
        let cfg = PanakoMatchConfig::default();
        let m = PanakoMatcher::new(cfg.clone()).match_one(&q, &r);
        assert_eq!(m, MatchResult::NONE);
        let m = PanakoMatcher::new(cfg.with_min_moments(1)).match_one(&q, &r);
        assert!(m.is_match, "{m:?}");
    }

    #[test]
    fn the_index_scores_as_the_matcher_does() {
        let cfg = PanakoMatchConfig::default()
            .with_min_votes(2)
            .with_min_score(0.0)
            .with_min_prominence(0.0);
        let matcher = PanakoMatcher::new(cfg.clone());
        let mut matched = 0;
        for seed in 1..30 {
            let mut next = random(seed * 991);
            let scale = 0.9 + f64::from(next(20)) / 100.0;
            let (q, r) = stretched(1, 60 + next(200), 100 + next(3_000), scale);
            let mut refs = vec![fp(r)];
            // Others share some of the hashes, at times of their own.
            refs.extend((0..12).map(|_| {
                fp((0..300)
                    .map(|_| {
                        let t_anchor = next(3_000);
                        PanakoHash {
                            hash: next(260),
                            t_anchor,
                            t_c: t_anchor + 15 + next(80),
                        }
                    })
                    .collect())
            }));
            let q = fp(q);
            let index = PanakoIndex::build(&refs, cfg.max_postings_per_hash);
            let mut found = index.query_top_k(&q, &cfg, refs.len());
            found.sort_by_key(|&(id, _)| id);
            let expected: Vec<(usize, MatchResult)> = refs
                .iter()
                .map(|r| matcher.match_one(&q, r))
                .enumerate()
                .filter(|(_, m)| m.is_match)
                .collect();
            assert_eq!(found, expected, "seed {seed}");
            matched += found.len();
        }
        assert!(matched > 40, "{matched}");
    }

    /// A background vote one frame below the true offset gives both bins the
    /// same consolidated sum, and the first maximum in `(scale, offset)`
    /// order won: the offset leaned one frame low. The coarse offset now
    /// comes from the most-voted offset in the peak's neighbourhood.
    #[test]
    fn background_vote_does_not_pull_the_coarse_offset_low() {
        let mut q = Vec::new();
        let mut r = Vec::new();
        for i in 0..40_u32 {
            let ta = 20 * i;
            q.push(PanakoHash {
                hash: i,
                t_anchor: ta,
                t_c: ta + 8,
            });
            r.push(PanakoHash {
                hash: i,
                t_anchor: ta + 1_000,
                t_c: ta + 1_008,
            });
        }
        q.push(PanakoHash {
            hash: 500,
            t_anchor: 900,
            t_c: 908,
        });
        // Scattered background votes far from the peak, so prominence has a
        // background to measure against.
        for k in 0..12_u32 {
            let (ta, tr) = (100 + 30 * k, 4_000 + 300 * k);
            q.push(PanakoHash {
                hash: 600 + k,
                t_anchor: ta,
                t_c: ta + 8,
            });
            r.push(PanakoHash {
                hash: 600 + k,
                t_anchor: tr,
                t_c: tr + 8,
            });
        }
        // b = 1 899 − 900 = 999: one frame below the true offset, which
        // ties the two bins' consolidated sums.
        r.push(PanakoHash {
            hash: 500,
            t_anchor: 1_899,
            t_c: 1_907,
        });
        let mk = |mut hashes: Vec<PanakoHash>| {
            hashes.sort_by_key(|h| (h.t_anchor, h.t_c, h.hash));
            PanakoFingerprint {
                hashes,
                frames_per_sec: 62.5,
            }
        };
        let (q, r) = (mk(q), mk(r));
        let cfg = PanakoMatchConfig {
            ..Default::default()
        };
        let m = PanakoMatcher::new(cfg.clone()).match_one(&q, &r);
        assert!(m.is_match, "{m:?}");
        assert_eq!(m.offset.frames, 1_000);
        let (_, ix) = PanakoIndex::build(core::slice::from_ref(&r), 100)
            .query(&q, &cfg)
            .expect("index match");
        assert_eq!(ix.offset.frames, 1_000);
    }

    /// 40 true triplets at `s = 1, b = 1000` hidden among 50 noise hashes
    /// with 100 reference postings each: the peak is clear, but the true hits
    /// are a small fraction of all. The fit must stay with those near the peak.
    #[test]
    fn the_fit_keeps_a_strong_peak_among_noise() {
        let mut x: u32 = 0x9E37_79B9;
        let mut rng = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for trial in 0..20_u32 {
            let mut q = Vec::new();
            let mut r = Vec::new();
            for i in 0..40_u32 {
                let ta = 10 * i + trial;
                let span = 6 + i % 5;
                q.push(PanakoHash {
                    hash: i,
                    t_anchor: ta,
                    t_c: ta + span,
                });
                r.push(PanakoHash {
                    hash: i,
                    t_anchor: ta + 1000,
                    t_c: ta + 1000 + span,
                });
            }
            for j in 0..50_u32 {
                let hash = 10_000 + j;
                let ta = rng() % 400;
                q.push(PanakoHash {
                    hash,
                    t_anchor: ta,
                    t_c: ta + 8,
                });
                for _ in 0..100 {
                    let ta = rng() % 5_000;
                    let span = 7 + rng() % 3;
                    r.push(PanakoHash {
                        hash,
                        t_anchor: ta,
                        t_c: ta + span,
                    });
                }
            }
            let mk = |mut hashes: Vec<PanakoHash>| {
                hashes.sort_by_key(|h| (h.t_anchor, h.t_c, h.hash));
                PanakoFingerprint {
                    hashes,
                    frames_per_sec: 62.5,
                }
            };
            let m = PanakoMatcher::new(PanakoMatchConfig::default()).match_one(&mk(q), &mk(r));
            assert!(m.is_match, "trial {trial}: {m:?}");
            assert!(
                (m.offset.frames - 1000).abs() <= 2,
                "trial {trial}: offset {} (expected 1000)",
                m.offset.frames
            );
            assert!(
                (m.time_scale - 1.0).abs() < 0.05,
                "trial {trial}: time_scale {}",
                m.time_scale
            );
        }
    }

    // ── 1-frame offset-bin granularity (±tol consolidation window) ──
    //
    // Pre-fix, offsets were binned at `tol`-frame granularity and the
    // ±tol-bin consolidation window spanned ±tol² frames, quantizing
    // the reported offset to multiples of `tol`. A query shifted by exactly 7 frames (plus distant decoys outside
    // the window) must report offset 7, not a quantized 8 (or 0).

    #[test]
    fn hough_offset_is_frame_precise_with_tolerance_4() {
        use crate::classical::PanakoHash;

        // Reference triplets: spans of exactly 10 frames, distinct hashes.
        let mut hashes = alloc::vec::Vec::new();
        for i in 0..10_u32 {
            hashes.push(PanakoHash {
                hash: 1_000 + i,
                t_anchor: 100 + i * 10,
                t_c: 110 + i * 10,
            });
        }
        // Two decoy triplets far outside the ±4 window of the peak.
        hashes.push(PanakoHash {
            hash: 2_000,
            t_anchor: 560,
            t_c: 570,
        });
        hashes.push(PanakoHash {
            hash: 2_001,
            t_anchor: 570,
            t_c: 580,
        });
        let reference = PanakoFingerprint {
            hashes,
            frames_per_sec: 62.5,
        };

        // Query: the same ten triplets shifted by exactly 7 frames
        // (spans preserved → s = 1.0), plus the two decoys at δ=60.
        let mut q_hashes = alloc::vec::Vec::new();
        for i in 0..10_u32 {
            let t = 100 + i * 10 - 7;
            q_hashes.push(PanakoHash {
                hash: 1_000 + i,
                t_anchor: t,
                t_c: t + 10,
            });
        }
        q_hashes.push(PanakoHash {
            hash: 2_000,
            t_anchor: 500,
            t_c: 510,
        });
        q_hashes.push(PanakoHash {
            hash: 2_001,
            t_anchor: 510,
            t_c: 520,
        });
        let query = PanakoFingerprint {
            hashes: q_hashes,
            frames_per_sec: 62.5,
        };

        // min_prominence 2: the sparse accumulator (peak bin + one
        // decoy bin) caps prominence at ~3, below the default 5 — the
        // assertion under test is the offset, not the threshold.
        let m = crate::matching::PanakoMatcher::new(crate::matching::PanakoMatchConfig {
            offset_tolerance_frames: 4,
            min_votes: 5,
            min_prominence: 2.0,
            ..Default::default()
        });
        let res = m.match_one(&query, &reference);
        assert!(res.is_match, "query must match: {res:?}");
        assert_eq!(
            res.offset.frames, 7,
            "coarse Hough offset must be frame-precise, not quantized to tol"
        );
    }

    // ── Config normalization: degenerate scale grids are repaired at
    //    construction instead of silently corrupting Hough binning. ──

    #[test]
    fn degenerate_scale_config_is_normalized_at_construction() {
        use crate::matching::{PanakoMatchConfig, PanakoMatcher};

        let m = PanakoMatcher::new(PanakoMatchConfig {
            scale_bins: 0,
            ..Default::default()
        });
        assert_eq!(m.config().scale_bins, 24);

        let m = PanakoMatcher::new(PanakoMatchConfig {
            scale_min: 2.0,
            scale_max: 1.0, // inverted range
            ..Default::default()
        });
        assert_eq!(m.config().scale_min, 0.80);
        assert_eq!(m.config().scale_max, 1.25);

        let m = PanakoMatcher::new(PanakoMatchConfig {
            scale_min: f32::NAN,
            ..Default::default()
        });
        assert!(m.config().scale_min.is_finite());
        assert!(m.config().scale_max > m.config().scale_min);

        // And a normalized degenerate config still matches correctly.
        let fp = PanakoFingerprint {
            hashes: (0..6_u32)
                .map(|i| crate::classical::PanakoHash {
                    hash: 100 + i,
                    t_anchor: 10 + i * 10,
                    t_c: 20 + i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let m = PanakoMatcher::new(PanakoMatchConfig {
            scale_bins: 0,
            min_votes: 3,
            ..Default::default()
        });
        let res = m.match_one(&fp, &fp);
        assert!(
            res.is_match,
            "self-match must survive normalization: {res:?}"
        );
    }

    #[test]
    fn prebuilt_matches_one_to_one_parity() {
        // Same technique as Wang's parity tests: the prebuilt path
        // must produce exactly the same result as the plain path.
        let fp = PanakoFingerprint {
            hashes: (0..20_u32)
                .map(|i| crate::classical::PanakoHash {
                    hash: 500 + i,
                    t_anchor: 100 + i * 10,
                    t_c: 110 + i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let cfg = PanakoMatchConfig::default();
        let matcher = PanakoMatcher::new(cfg.clone());

        let plain = matcher.match_one(&fp, &fp);
        let index = PanakoRefIndex::build(&fp, &cfg).expect("fp has hashes");
        let prebuilt = matcher.match_one_prebuilt(&fp, &index);

        assert_eq!(plain, prebuilt);
        assert!(plain.is_match);
        assert!(!index.is_empty());
        assert_eq!(index.len(), 20);
    }

    #[test]
    fn prebuilt_empty_reference_returns_none() {
        let empty = PanakoFingerprint {
            hashes: vec![],
            frames_per_sec: 62.5,
        };
        let cfg = PanakoMatchConfig::default();
        assert!(PanakoRefIndex::build(&empty, &cfg).is_none());
    }

    #[test]
    fn prebuilt_fps_mismatch_returns_none() {
        let fp = PanakoFingerprint {
            hashes: (0..10_u32)
                .map(|i| crate::classical::PanakoHash {
                    hash: 500 + i,
                    t_anchor: 100 + i * 10,
                    t_c: 110 + i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let cfg = PanakoMatchConfig::default();
        let index = PanakoRefIndex::build(&fp, &cfg).unwrap();

        let query = PanakoFingerprint {
            hashes: fp.hashes.clone(),
            frames_per_sec: 31.25, // different rate
        };
        let matcher = PanakoMatcher::new(cfg);
        assert_eq!(
            matcher.match_one_prebuilt(&query, &index),
            MatchResult::NONE
        );
    }

    /// From the first frame number to the last, whatever the scale grid: the
    /// finest one leaves keys for a single window only.
    #[test]
    fn a_query_may_span_every_frame_number() {
        let mut triples: Vec<(u32, u32, u32)> = (0..60).map(|i| (i * 9, 0, i * 9 + 50)).collect();
        triples.extend((0..60).map(|i| (u32::MAX - 600 + i * 9, 0, u32::MAX - 550 + i * 9)));
        triples.push((u32::MAX, 0, u32::MAX));
        let fp = make_fp(&triples, 0);
        // The same hash with a longer span: a scale without end.
        *triples.last_mut().unwrap() = (40, 0, 90);
        let other = make_fp(&triples, 0);
        for scale_bins in [1, 24, 1 << 20, u32::MAX / 2, u32::MAX] {
            let cfg = PanakoMatchConfig::default().with_scale_bins(scale_bins);
            let found = PanakoMatcher::new(cfg.clone()).match_one(&fp, &fp);
            assert!(found.is_match, "{scale_bins} bins");
            assert_eq!(found.offset.frames, 0);
            let index = PanakoIndex::build(core::slice::from_ref(&fp), 100);
            assert_eq!(index.query(&fp, &cfg), Some((0, found)));
            let found = PanakoMatcher::new(cfg).match_one(&fp, &other);
            assert!(found.is_match, "{scale_bins} bins");
        }
    }

    #[test]
    fn malformed_triplet_spans_do_not_panic_or_wrap() {
        // `PanakoHash` fields are `pub` and `Pod`, so `t_c <= t_anchor` is
        // constructible in safe Rust (and reachable from `from_bytes`).
        // Before the `saturating_sub` fix this panicked in debug
        // (`attempt to subtract with overflow`) and silently wrapped to a
        // garbage scale in release.
        let malformed = PanakoFingerprint {
            hashes: alloc::vec![
                crate::classical::PanakoHash {
                    hash: 7,
                    t_anchor: 100,
                    t_c: 10, // violates t_b < t_c
                },
                crate::classical::PanakoHash {
                    hash: 7,
                    t_anchor: u32::MAX,
                    t_c: 0,
                },
            ],
            frames_per_sec: 62.5,
        };
        let cfg = PanakoMatchConfig::default();
        let matcher = PanakoMatcher::new(cfg.clone());
        // Must not panic; degenerate spans carry no alignment evidence.
        let _ = matcher.match_one(&malformed, &malformed);
        // The reference-side arithmetic must also be total.
        let _ = matcher.match_one(&malformed, &malformed);
        // Same for the 1:N index path.
        let index = PanakoIndex::build(core::slice::from_ref(&malformed), 100);
        let _ = index.query(&malformed, &cfg);
        // And the prebuilt path.
        if let Some(ri) = PanakoRefIndex::build(&malformed, &cfg) {
            let _ = matcher.match_one_prebuilt(&malformed, &ri);
        }
    }
}
