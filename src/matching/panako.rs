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
//!    the same hash: compute local scale `s = ref_span / query_span` and
//!    predicted offset `b = t_anchor_ref − s·t_anchor_query`. Vote into a
//!    sparse 2-D accumulator `(scale_bin, offset_bin)` if
//!    `s ∈ [scale_min, scale_max]`.
//! 3. **Peak** — find the accumulator bin with the most votes. This is
//!    the coarse `(s*, b*, votes)`. Peak finding consolidates each bin's
//!    ±(1 scale-bin, ±tol offset-bin) neighbourhood with a sorted sweep
//!    and prefix sums — `O(B log B)` for `B` occupied bins.
//! 4. **RANSAC refine** (if `ransac_refine`): iteratively sample 2 of the
//!    `(t_q, t_r)` anchor pairs that voted into the peak's neighbourhood,
//!    fit `t_ref = s·t_query + b`, count inliers over all pairs, and keep
//!    the largest inlier set (no least-squares refit).
//! 5. **Score** — normalised vote count + prominence + decision.
//!
//! # Performance
//!
//! - Time: `O(R + matched_pairs + B log B)`. Heavier than Wang (2-D grid
//!   + RANSAC) but still fast for song-length inputs.
//! - Memory: sparse accumulator, transient per-match.
//!
//! See [#100](https://github.com/themankindproject/audiofp/issues/100)
//! for tracking.

extern crate alloc;

use alloc::vec::Vec;

use crate::classical::PanakoFingerprint;
use crate::matching::consolidate::{MAX_VOTES_PER_QUERY, ScaleGrid, push_capped};
use crate::matching::maps::{KeyFilter, SortedPostings};
use crate::matching::{MatchResult, Matcher, TimeOffset, clamp_score, frames_per_sec_compatible};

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
    /// Decision threshold on the normalised score in `[0, 1]`. Default 0.15.
    pub min_score: f32,
    /// Peak ÷ background floor. Default 5.0.
    pub min_prominence: f32,
    /// Skip hashes whose reference posting list exceeds this. Default 100.
    ///
    /// Read by [`PanakoMatcher`] and [`PanakoRefIndex::build`]. A
    /// [`PanakoIndex`](super::PanakoIndex) takes its limit as an argument
    /// to `build` / `insert` instead, and its `query` ignores this field.
    pub max_postings_per_hash: u32,
    /// Refine the coarse 2-D Hough peak with RANSAC line-fitting. Default true.
    pub ransac_refine: bool,
}

impl Default for PanakoMatchConfig {
    fn default() -> Self {
        Self {
            scale_min: 0.80,
            scale_max: 1.25,
            scale_bins: 24,
            offset_tolerance_frames: 1,
            min_votes: 5,
            min_score: 0.15,
            min_prominence: 5.0,
            max_postings_per_hash: 100,
            ransac_refine: true,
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
    with_ransac_refine => ransac_refine: bool,
});

/// Offline 1:1 Panako matcher (2-D Hough + optional RANSAC).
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
        let wanted = KeyFilter::new(query.hashes.iter().map(|h| h.hash), 16);
        match PanakoRefIndex::build_for(reference, &self.cfg, Some(&wanted)) {
            Some(index) => self.match_one_prebuilt(query, &index),
            None => MatchResult::NONE,
        }
    }
}

impl PanakoMatcher {
    /// Estimated P(same recording | Panako evidence) for a `match_one` /
    /// `match_one_prebuilt` result: logistic map of the RANSAC-inlier-ratio
    /// score, versioned `panako-v1` (see `matching::calibration`).
    ///
    /// Raw fields are untouched — this maps them onto the shared
    /// cross-matcher probability scale. `MatchResult::NONE` maps to ≈0.010.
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

        let cfg = &self.cfg;
        let postings = &reference.postings;

        // --- 2. Match → (scale, offset) vote pairs ---
        //
        // Each matched (query triple, ref triple) with equal hash yields
        // one candidate. The local scale `s` comes from comparing the
        // temporal spans of the two triples:  s = ref_span / query_span.
        // The predicted alignment is  b = t_a_ref − s·t_a_query.
        //
        // Capped like the index queries: the reference side is stop-hash
        // filtered but the query side is not, so a query that repeats one
        // hash (a loop, or a crafted `.afp`) multiplies its votes by up to
        // `max_postings_per_hash`.
        let grid = ScaleGrid::new(cfg);
        let tol = cfg.offset_tolerance_frames as i64;

        // Votes as a flat `(scale_bin, offset_bin)` list, counted after one
        // sort below — cheaper than a map entry per vote (≈ 4× on a
        // 100k-vote accumulator with the no_std `BTreeMap`), and the sort
        // yields the key order consolidation needs anyway.
        let mut votes: Vec<(u32, i64)> = Vec::new();
        // The query hash and the posting behind each vote, for the refinement:
        // 8 bytes a vote, and no second round of lookups.
        let mut cast_by: Vec<(u32, u32)> = Vec::new();
        'voting: for (q, h) in query.hashes.iter().enumerate() {
            let range = postings.range(h.hash);
            for (r, &r_times) in range.clone().zip(&postings.all()[range]) {
                let Some(vote) = grid.vote((h.t_anchor, h.t_c), r_times) else {
                    continue;
                };
                if !push_capped(&mut votes, vote, MAX_VOTES_PER_QUERY) {
                    break 'voting;
                }
                if cfg.ransac_refine {
                    cast_by.push((q as u32, r as u32));
                }
            }
        }

        if votes.is_empty() {
            return MatchResult::NONE;
        }

        // --- 3. Find peak in 2-D accumulator ---
        // Consolidate each candidate bin by summing votes in its ±tol
        // neighbourhood (scale: ±1 bin, offset: ±offset_tolerance).
        // Snapshot the accumulator ONCE — every subsequent step (peak
        // finding, prominence, bin lookup) reads from this single
        // ordering, so there is no possibility of positional mismatch.
        //
        // `consolidated[i]` holds the neighbourhood-summed vote count for
        // the same bin as `acc_vec[i]`. Prominence is then computed on
        // `consolidated` (not raw bin values), matching the
        // neighbourhood-aware peak selection and the Wang gold standard
        // (audit B5).
        let tol_i64 = tol;
        // Sorted by (s_bin, off_key) so consolidation can binary-search the
        // offset dimension within each scale-bin neighbourhood.
        votes.sort_unstable();
        let mut acc_vec: Vec<((u32, i64), u32)> = Vec::new();
        super::consolidate::count_sorted(&votes, &mut acc_vec);
        drop(votes);

        let mut scratch = super::consolidate::HoughScratch::default();
        let (peak_votes, peak_linear_idx) =
            super::consolidate::panako_hough_peak(&acc_vec, tol_i64, &mut scratch);

        if peak_votes == 0 || peak_votes < cfg.min_votes {
            return MatchResult::NONE;
        }

        // --- 4. Prominence ---
        // Computed on the consolidated histogram so a peak whose true mass
        // is spread across neighbouring bins (framing / scale jitter) is
        // not understated relative to its background. `peak_linear_idx`
        // indexes both `acc_vec` and `consolidated` consistently.
        let (peak_s_bin, peak_off_key) = acc_vec[peak_linear_idx].0;
        let prominence = super::consolidate::panako_prominence(
            &acc_vec,
            &scratch.consolidated,
            peak_linear_idx,
            tol_i64,
        );
        if super::below_threshold(prominence, cfg.min_prominence) {
            return MatchResult::NONE;
        }

        // Coarse scale from the peak bin centre; offset from the most-voted
        // offset in the peak's neighbourhood (`consolidate::mode_offset`) —
        // the first consolidated maximum in `(scale, offset)` order leans
        // toward lower offsets when background votes border the peak.
        let coarse_s = grid.centre(peak_s_bin);
        let coarse_b = super::consolidate::panako_peak_offset(
            &acc_vec,
            peak_linear_idx,
            tol_i64,
            &mut scratch,
        ) as f64;

        // --- 5. RANSAC refinement ---
        // Works on the (t_q, t_r) pairs behind the votes. Candidate lines are
        // fitted only from pairs that voted into the peak's consolidation
        // neighbourhood (±1 scale bin, ±tol offset): sampling from *all* pairs
        // let a line through two noise pairs replace a strong Hough peak
        // whenever true pairs were a small fraction of the votes, reporting a
        // wrong offset and scale. Inliers are still counted over all pairs, so
        // a true line whose votes straddle bins is not undercounted. When
        // RANSAC finds no inliers (degenerate input), fall back to the coarse
        // Hough result.
        let (final_scale, final_offset, votes) = if cfg.ransac_refine {
            let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(cast_by.len());
            let mut peak_pairs: Vec<(f64, f64)> = Vec::new();
            for &(q, r) in &cast_by {
                let h = &query.hashes[q as usize];
                let r_times = postings.all()[r as usize];
                let pair = (f64::from(h.t_anchor), f64::from(r_times.0));
                pairs.push(pair);
                let near_peak =
                    grid.vote((h.t_anchor, h.t_c), r_times)
                        .is_some_and(|(s_bin, off_key)| {
                            s_bin.abs_diff(peak_s_bin) <= 1
                                && (off_key - peak_off_key).abs() <= tol_i64
                        });
                if near_peak {
                    peak_pairs.push(pair);
                }
            }
            let (s, b, n) =
                ransac_refine(&peak_pairs, &pairs, coarse_s as f32, coarse_b, tol_i64, cfg);
            // Refinement fits a SINGLE line, so a consolidated coarse peak
            // spread over ±1 scale bins can yield fewer inliers than the
            // neighbourhood count. Falling back only on `n == 0` used to turn
            // an accepted match into `NONE` (the smaller `n` was then
            // compared against `min_votes`). Fall back whenever refinement
            // does not itself clear the vote floor.
            if n >= cfg.min_votes {
                (s, b, n)
            } else {
                (coarse_s as f32, coarse_b, peak_votes)
            }
        } else {
            (coarse_s as f32, coarse_b, peak_votes)
        };

        // --- 6. Score ---
        let denom = query.hashes.len().max(1) as f32;
        let score = clamp_score(votes as f32 / denom);

        if super::below_threshold(score, cfg.min_score) {
            return MatchResult::NONE;
        }

        let offset =
            TimeOffset::from_frames(libm::round(final_offset) as i64, reference.frames_per_sec);

        // The model `t_ref = s·t_query + b` yields s = ref/query frame
        // rate. The public contract on `MatchResult::time_scale` is
        // query/reference duration, so report the reciprocal. Clamped
        // to a wider [0.5, 2.0] range than the search grid so genuine
        // large tempo changes aren't silently saturated.
        let time_scale = if final_scale.abs() > 1e-6 {
            (1.0 / final_scale).clamp(0.5, 2.0)
        } else {
            1.0
        };

        MatchResult {
            is_match: true,
            score,
            votes,
            prominence,
            offset,
            time_scale,
        }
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

/// Count inliers for a candidate line `t_ref = s * t_query + b`.
/// Written as a tight loop without per-element branching so LLVM can
/// auto-vectorize the abs-diff + compare into SIMD instructions.
///
/// Only a count above `beat` matters to the caller, so the scan stops once
/// the pairs still to come could not lift it there; what it returns then is
/// at most `beat`.
#[inline]
fn count_inliers_wide(pairs: &[(f64, f64)], s: f64, b: f64, tol: f64, beat: u32) -> u32 {
    let mut count: u32 = 0;
    let mut left = pairs.len();
    for chunk in pairs.chunks(64) {
        if count as usize + left <= beat as usize {
            break;
        }
        left -= chunk.len();
        for &(tq, tr) in chunk {
            let predicted = s * tq + b;
            // Branchless: cast bool to u32 — allows LLVM to vectorize.
            count += ((tr - predicted).abs() <= tol) as u32;
        }
    }
    count
}

/// Iterative RANSAC over the `(t_query, t_ref)` anchor pairs collected
/// during Hough voting. Samples 2 pairs from `samples` (the Hough peak's
/// own pairs), fits `t_ref = s·t_query + b`, counts inliers over all
/// `pairs` within `tol_frames`, and keeps the best fit.
///
/// Returns `(scale, offset, inlier_count)`. When fewer than 2 samples are
/// available or no valid model is found, returns `(coarse_s, coarse_b, 0)`
/// so the caller can fall back to the Hough peak geometry without mixing
/// the RANSAC score with the Hough vote count (audit B4).
fn ransac_refine(
    samples: &[(f64, f64)],
    pairs: &[(f64, f64)],
    coarse_s: f32,
    coarse_b: f64,
    tol_frames: i64,
    cfg: &PanakoMatchConfig,
) -> (f32, f64, u32) {
    if samples.len() < 2 {
        return (coarse_s, coarse_b, 0);
    }

    // Inlier tolerance in offset-space (frames). `tol_frames` is the same
    // ±N consolidation window used by the Hough peak, floored at 2 so a
    // single-frame jitter still admits real inliers.
    let inlier_tol = (tol_frames.max(2)) as f64;

    // Budget: at least 4 draws per sample, capped at 128 — more iterations
    // cost time, fewer hurt the inlier estimate on noisy data.
    let n_iter = 128usize.min(samples.len() * 4);
    // Deterministic seed derived from the data so repeated runs on the
    // same input produce identical results (no_std has no system RNG).
    let seed = samples.len().wrapping_mul(2_654_435_761) as u64;
    let mut rng = XorShift64(seed.max(1));

    let mut best_inliers = 0u32;
    let mut best_s = coarse_s;
    let mut best_b = coarse_b;
    // Lines already counted. The pairs of a strong match mostly lie on one
    // exact line, so draw after draw proposes the same `(s, b)`; a line's
    // count never changes, and a count that did not win the first time
    // cannot win later. Counting each line once is the same search with a
    // fraction of the passes over `pairs`.
    let mut counted: Vec<(f32, f64)> = Vec::with_capacity(n_iter);

    for _ in 0..n_iter {
        let i = (rng.next() % samples.len() as u64) as usize;
        let j = (rng.next() % samples.len() as u64) as usize;
        if i == j {
            continue;
        }

        let (tq1, tr1) = samples[i];
        let (tq2, tr2) = samples[j];

        let dq = tq2 - tq1;
        if dq.abs() < 1.0 {
            continue;
        }
        let s = ((tr2 - tr1) / dq) as f32;
        if !s.is_finite() || s < cfg.scale_min || s > cfg.scale_max {
            continue;
        }
        let b = tr1 - s as f64 * tq1;
        if counted.contains(&(s, b)) {
            continue;
        }
        counted.push((s, b));

        let inliers = count_inliers_wide(pairs, s as f64, b, inlier_tol, best_inliers);

        if inliers > best_inliers {
            best_inliers = inliers;
            best_s = s;
            best_b = b;
        }
    }

    (best_s, best_b, best_inliers)
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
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
                .map(|(i, &(ta, tb, tc))| PanakoHash {
                    hash: (i as u32).wrapping_add(hash_offset),
                    t_anchor: ta,
                    t_b: tb,
                    t_c: tc,
                })
                .collect(),
            frames_per_sec: 62.5,
        }
    }

    /// `ransac_refine` as it was before it remembered the lines it had
    /// counted and gave up on lines that cannot win: every draw that yields a
    /// valid line counts all pairs.
    fn ransac_recounting_every_draw(
        samples: &[(f64, f64)],
        pairs: &[(f64, f64)],
        coarse: (f32, f64),
        tol_frames: i64,
        cfg: &PanakoMatchConfig,
    ) -> (f32, f64, u32) {
        if samples.len() < 2 {
            return (coarse.0, coarse.1, 0);
        }
        let inlier_tol = (tol_frames.max(2)) as f64;
        let n_iter = 128usize.min(samples.len() * 4);
        let seed = samples.len().wrapping_mul(2_654_435_761) as u64;
        let mut rng = XorShift64(seed.max(1));
        let (mut best_inliers, mut best_s, mut best_b) = (0u32, coarse.0, coarse.1);
        for _ in 0..n_iter {
            let i = (rng.next() % samples.len() as u64) as usize;
            let j = (rng.next() % samples.len() as u64) as usize;
            if i == j {
                continue;
            }
            let ((tq1, tr1), (tq2, tr2)) = (samples[i], samples[j]);
            let dq = tq2 - tq1;
            if dq.abs() < 1.0 {
                continue;
            }
            let s = ((tr2 - tr1) / dq) as f32;
            if !s.is_finite() || s < cfg.scale_min || s > cfg.scale_max {
                continue;
            }
            let b = tr1 - s as f64 * tq1;
            let on_line = |&&(tq, tr): &&(f64, f64)| (tr - (s as f64 * tq + b)).abs() <= inlier_tol;
            let inliers = pairs.iter().filter(on_line).count() as u32;
            if inliers > best_inliers {
                (best_inliers, best_s, best_b) = (inliers, s, b);
            }
        }
        (best_s, best_b, best_inliers)
    }

    #[test]
    fn ransac_counting_each_line_once_changes_no_result() {
        let cfg = normalize_config(PanakoMatchConfig::default());
        let mut x: u32 = 0x2545_F491;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for case in 0..200_u32 {
            // Pairs on one of two lines (an exact one and a 3 % stretch),
            // with frame jitter in some cases, plus unrelated pairs.
            let on_line: usize = [0, 2, 9, 60, 400][case as usize % 5];
            let jitter = case / 5 % 2 == 1;
            let mut pairs: Vec<(f64, f64)> = (0..on_line)
                .map(|_| {
                    let tq = f64::from(next() % 2_000);
                    let scale = if case / 10 % 2 == 0 { 1.0 } else { 1.03 };
                    let wobble = if jitter { f64::from(next() % 3) } else { 0.0 };
                    (tq, (tq * scale).round() + 250.0 + wobble)
                })
                .collect();
            pairs.extend((0..40).map(|_| (f64::from(next() % 2_000), f64::from(next() % 2_500))));
            let samples = &pairs[..pairs.len().min(on_line + 5)];

            let got = ransac_refine(samples, &pairs, 1.0, 250.0, 2, &cfg);
            let want = ransac_recounting_every_draw(samples, &pairs, (1.0, 250.0), 2, &cfg);
            assert_eq!(
                (got.0.to_bits(), got.1.to_bits(), got.2),
                (want.0.to_bits(), want.1.to_bits(), want.2),
                "case {case}"
            );
        }
    }

    #[test]
    fn a_count_that_gives_up_is_never_above_the_one_to_beat() {
        let mut x: u32 = 0x9E37_79B9;
        let pairs: Vec<(f64, f64)> = (0..300)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let on_line = !x.is_multiple_of(3);
                (f64::from(i), f64::from(i + if on_line { 40 } else { 500 }))
            })
            .collect();
        for len in [0, 1, 63, 64, 65, 128, 300] {
            let pairs = &pairs[..len];
            let all = pairs.iter().filter(|(q, r)| r - q == 40.0).count() as u32;
            for beat in 0..=len as u32 + 1 {
                let got = count_inliers_wide(pairs, 1.0, 40.0, 2.0, beat);
                if all > beat {
                    assert_eq!(got, all, "{len} pairs, {beat} to beat");
                } else {
                    assert!(got <= beat, "{len} pairs, {beat} to beat: {got}");
                }
            }
        }
    }

    /// `match_one` indexes only the reference hashes its query carries; the
    /// result must be exactly what the full prebuilt index gives — stop
    /// hashes, misses and RANSAC refinement included.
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
                ransac_refine: case / 18 % 2 == 0,
                ..Default::default()
            };
            let triplet = |hash: u32, t_anchor: u32, span: u32| PanakoHash {
                hash,
                t_anchor,
                t_b: t_anchor + span / 2,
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
        assert!(c.ransac_refine);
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
            ransac_refine: false,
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
            ransac_refine: false,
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
            ransac_refine: false,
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
            ransac_refine: false,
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
    fn ransac_self_match_time_scale_near_one() {
        let m = PanakoMatcher::new(PanakoMatchConfig {
            ransac_refine: true,
            ..Default::default()
        });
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
        assert!(res.is_match, "RANSAC self-match must be positive: {res:?}");
        assert_eq!(res.offset.frames, 0);
        assert!(
            (res.time_scale - 1.0).abs() < 0.05,
            "RANSAC self-match time_scale must be ~1.0, got {}",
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
            ransac_refine: true,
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
            ransac_refine: false,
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
                t_b: ta + 5,
                t_c: ta + 10,
            });
            r.push(PanakoHash {
                hash: i,
                t_anchor: ta + 500 + jitter,
                t_b: ta + 505 + jitter,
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
        for ransac_refine in [false, true] {
            let cfg = PanakoMatchConfig {
                ransac_refine,
                ..Default::default()
            };
            let m = PanakoMatcher::new(cfg.clone()).match_one(&q, &r);
            assert!(m.is_match, "ransac {ransac_refine}: {m:?}");
            assert!((m.offset.frames - 500).abs() <= 1, "{m:?}");
            let ix = PanakoIndex::build(core::slice::from_ref(&r), 100).query(&q, &cfg);
            assert!(ix.is_some(), "index, ransac {ransac_refine}");
        }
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
                t_b: ta + 4,
                t_c: ta + 8,
            });
            r.push(PanakoHash {
                hash: i,
                t_anchor: ta + 1_000,
                t_b: ta + 1_004,
                t_c: ta + 1_008,
            });
        }
        q.push(PanakoHash {
            hash: 500,
            t_anchor: 900,
            t_b: 904,
            t_c: 908,
        });
        // Scattered background votes far from the peak, so prominence has a
        // background to measure against.
        for k in 0..12_u32 {
            let (ta, tr) = (100 + 30 * k, 4_000 + 300 * k);
            q.push(PanakoHash {
                hash: 600 + k,
                t_anchor: ta,
                t_b: ta + 4,
                t_c: ta + 8,
            });
            r.push(PanakoHash {
                hash: 600 + k,
                t_anchor: tr,
                t_b: tr + 4,
                t_c: tr + 8,
            });
        }
        // b = 1 899 − 900 = 999: one frame below the true offset, which
        // ties the two bins' consolidated sums.
        r.push(PanakoHash {
            hash: 500,
            t_anchor: 1_899,
            t_b: 1_903,
            t_c: 1_907,
        });
        let mk = |mut hashes: Vec<PanakoHash>| {
            hashes.sort_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
            PanakoFingerprint {
                hashes,
                frames_per_sec: 62.5,
            }
        };
        let (q, r) = (mk(q), mk(r));
        let cfg = PanakoMatchConfig {
            ransac_refine: false,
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
    /// with 100 reference postings each: the Hough peak is clear, but
    /// RANSAC used to sample candidate lines from every pair, so with true
    /// pairs a small fraction of the votes it usually kept a line through
    /// noise (wrong offset and scale) or dropped the match. Sampling from
    /// the peak's own pairs must recover the true alignment on every seed.
    #[test]
    fn ransac_keeps_a_strong_hough_peak_among_noise_pairs() {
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
                    t_b: ta + span / 2,
                    t_c: ta + span,
                });
                r.push(PanakoHash {
                    hash: i,
                    t_anchor: ta + 1000,
                    t_b: ta + 1000 + span / 2,
                    t_c: ta + 1000 + span,
                });
            }
            for j in 0..50_u32 {
                let hash = 10_000 + j;
                let ta = rng() % 400;
                q.push(PanakoHash {
                    hash,
                    t_anchor: ta,
                    t_b: ta + 4,
                    t_c: ta + 8,
                });
                for _ in 0..100 {
                    let ta = rng() % 5_000;
                    let span = 7 + rng() % 3;
                    r.push(PanakoHash {
                        hash,
                        t_anchor: ta,
                        t_b: ta + span / 2,
                        t_c: ta + span,
                    });
                }
            }
            let mk = |mut hashes: Vec<PanakoHash>| {
                hashes.sort_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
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

    #[test]
    fn ransac_refine_enabled_does_not_crash() {
        let m = PanakoMatcher::new(PanakoMatchConfig {
            ransac_refine: true,
            ..Default::default()
        });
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
        assert!(res.is_match, "RANSAC self-match must be positive: {res:?}");
        assert_eq!(res.offset.frames, 0);
    }

    // ── 1-frame offset-bin granularity (±tol consolidation window) ──
    //
    // Pre-fix, offsets were binned at `tol`-frame granularity and the
    // ±tol-bin consolidation window spanned ±tol² frames, quantizing
    // the reported offset to multiples of `tol`. With RANSAC disabled,
    // a query shifted by exactly 7 frames (plus distant decoys outside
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
                t_b: 105 + i * 10,
                t_c: 110 + i * 10,
            });
        }
        // Two decoy triplets far outside the ±4 window of the peak.
        hashes.push(PanakoHash {
            hash: 2_000,
            t_anchor: 500,
            t_b: 505,
            t_c: 510,
        });
        hashes.push(PanakoHash {
            hash: 2_001,
            t_anchor: 510,
            t_b: 515,
            t_c: 520,
        });
        let reference = PanakoFingerprint {
            hashes,
            frames_per_sec: 62.5,
        };

        // Query: the same ten triplets shifted by exactly 7 frames
        // (spans preserved → s = 1.0), plus the two decoys at δ=0.
        let mut q_hashes = alloc::vec::Vec::new();
        for i in 0..10_u32 {
            let t = 100 + i * 10 - 7;
            q_hashes.push(PanakoHash {
                hash: 1_000 + i,
                t_anchor: t,
                t_b: t + 5,
                t_c: t + 10,
            });
        }
        q_hashes.push(PanakoHash {
            hash: 2_000,
            t_anchor: 500,
            t_b: 505,
            t_c: 510,
        });
        q_hashes.push(PanakoHash {
            hash: 2_001,
            t_anchor: 510,
            t_b: 515,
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
            ransac_refine: false,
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
                    t_b: 15 + i * 10,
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
                    t_b: 105 + i * 10,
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
                    t_b: 105 + i * 10,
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
                    t_b: 90, // violates t_anchor < t_b
                    t_c: 10, // violates t_b < t_c
                },
                crate::classical::PanakoHash {
                    hash: 7,
                    t_anchor: u32::MAX,
                    t_b: 0,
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
