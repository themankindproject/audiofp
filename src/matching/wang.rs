//! Wang (Shazam-style) matcher — offset-histogram voter.
//!
//! The canonical Shazam alignment: matching landmark hashes must agree
//! on a single **constant time offset**. Random collisions scatter
//! across offsets while a true match spikes at one.
//!
//! # Algorithm
//!
//! 1. **Index the reference** — `HashMap<hash, Vec<t_anchor>>`, dropping
//!    hashes whose posting list exceeds `max_postings_per_hash`.
//! 2. **Vote** — for each query landmark, for each ref anchor with the
//!    same hash, compute `δ = t_ref − t_query` and bump a dense
//!    histogram bin.
//! 3. **Consolidate** — box-convolve with `±offset_tolerance_frames` so
//!    framing-jitter votes coalesce into a single peak.
//! 4. **Prominence** — `peak ÷ (mean of non-peak bins + 1)` — the
//!    discriminator between a true spike and flat random collisions.
//! 5. **Score** — normalised to `[0, 1]`: the number of distinct query
//!    hashes with at least one posting inside the winning offset window,
//!    divided by the number of query hashes.
//!
//! # Performance
//!
//! - Time: `O(R + Q + range)` — sub-millisecond for song-length inputs.
//! - Memory: dense histogram ≈ 4 bytes/frame → ~60 KB for 4 min @ 62.5 fps.
//! - Index: flat arrays grouped by hash, with a slot table in front
//!   ([`SortedPostings`](super::maps::SortedPostings)).

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use crate::classical::{WangFingerprint, WangHash};
use crate::matching::consolidate::{
    MAX_VOTES_PER_QUERY, MomentCount, count_sorted, dense_mode_offset, first_connected_plateau,
    push_capped, sparse_wang_box_peak,
};
use crate::matching::maps::{KeyFilter, SortedPostings};
use crate::matching::{
    MatchResult, Matcher, TimeOffset, clamp_score, compute_prominence, frames_per_sec_compatible,
};

/// Configuration for [`WangMatcher`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WangMatchConfig {
    /// Consolidate votes within ±N frames of the peak (framing jitter). Default 1.
    pub offset_tolerance_frames: u32,
    /// Absolute floor on peak vote count. Default 5.
    ///
    /// With `min_prominence` at its default, 5.0, it takes one more: the
    /// offsets next to the peak count as background, which keeps five votes
    /// alone just below that.
    pub min_votes: u32,
    /// Decision threshold on the normalised score in `[0, 1]`. Default 0.05.
    ///
    /// `docs/ROBUSTNESS.md` has the scores of unrelated recordings it was set
    /// from.
    pub min_score: f32,
    /// Peak ÷ background floor (false-positive guard). Default 5.0.
    pub min_prominence: f32,
    /// Skip hashes whose reference posting list exceeds this. Default 100.
    ///
    /// Read by [`WangMatcher`] and [`WangRefIndex::build`]. A
    /// [`WangIndex`](super::WangIndex) takes its limit as an argument to
    /// `build` / `insert` instead, and its `query` ignores this field.
    pub max_postings_per_hash: u32,
    /// How many different moments of the query must support the match, in
    /// quarter seconds. Default 2. One drum hit gives many hashes and is one
    /// moment.
    pub min_moments: u32,
}

impl Default for WangMatchConfig {
    fn default() -> Self {
        Self {
            offset_tolerance_frames: 1,
            min_votes: 5,
            min_score: 0.05,
            min_prominence: 5.0,
            max_postings_per_hash: 100,
            min_moments: 2,
        }
    }
}

crate::setters::impl_setters!(WangMatchConfig {
    with_offset_tolerance_frames => offset_tolerance_frames: u32,
    with_min_votes => min_votes: u32,
    with_min_score => min_score: f32,
    with_min_prominence => min_prominence: f32,
    with_max_postings_per_hash => max_postings_per_hash: u32,
    with_min_moments => min_moments: u32,
});

/// Prebuilt single-reference index for [`WangMatcher`].
///
/// [`WangMatcher::match_one`] rebuilds the reference's inverted index on
/// **every call** (`SortedPostings`, one O(R) pass per match —
/// audit C1). When the same reference is matched repeatedly (batch 1:1,
/// query loops against a fixed catalog, streaming identification), build
/// the [`WangRefIndex`] once and call
/// [`WangMatcher::match_one_prebuilt`]; the per-query cost then drops to
/// the pure O(Q + range) voting pass, and the index applies the
/// same stop-hash filter the 1:1 path would.
///
/// The two entry points are guaranteed to agree: `match_one` runs
/// `match_one_prebuilt` on an index of just the reference hashes its query
/// carries, which answers every lookup that query makes exactly as the
/// full index does.
pub struct WangRefIndex {
    postings: SortedPostings<u32>,
    r_max: i64,
    frames_per_sec: f32,
}

impl core::fmt::Debug for WangRefIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WangRefIndex")
            .field("frames_per_sec", &self.frames_per_sec)
            .field("r_max", &self.r_max)
            .field("postings", &self.postings.len())
            .finish_non_exhaustive()
    }
}

impl WangRefIndex {
    /// Build the index for `reference` using the stop-hash policy from
    /// `cfg` (`max_postings_per_hash`). Returns `None` when the reference
    /// has no hashes or every hash is filtered out — the same conditions
    /// under which `match_one` returns [`MatchResult::NONE`].
    #[must_use]
    pub fn build(reference: &WangFingerprint, cfg: &WangMatchConfig) -> Option<Self> {
        Self::build_for(reference, cfg, None)
    }

    /// [`WangRefIndex::build`], indexing only the reference hashes `wanted`
    /// may contain when it is given. `r_max` always spans the whole
    /// reference: it sets the histogram range, whatever was indexed.
    fn build_for(
        reference: &WangFingerprint,
        cfg: &WangMatchConfig,
        wanted: Option<&KeyFilter>,
    ) -> Option<Self> {
        let postings =
            SortedPostings::build_from_wang(&reference.hashes, cfg.max_postings_per_hash, wanted)?;
        let r_max = reference
            .hashes
            .iter()
            .map(|h| h.t_anchor as i64)
            .max()
            .unwrap_or(0);
        Some(Self {
            postings,
            r_max,
            frames_per_sec: reference.frames_per_sec,
        })
    }
}

/// Offline 1:1 Wang matcher (Shazam-style offset-histogram voter).
pub struct WangMatcher {
    cfg: WangMatchConfig,
}

impl core::fmt::Debug for WangMatcher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WangMatcher")
            .field("config", &self.cfg)
            .finish()
    }
}

impl Matcher for WangMatcher {
    type Fingerprint = WangFingerprint;
    type Config = WangMatchConfig;

    fn new(cfg: Self::Config) -> Self {
        Self { cfg }
    }

    fn config(&self) -> &Self::Config {
        &self.cfg
    }

    fn match_one(&self, query: &Self::Fingerprint, reference: &Self::Fingerprint) -> MatchResult {
        // Soft-fail on fps mismatch in all builds (audit 67-5).
        if !frames_per_sec_compatible(query.frames_per_sec, reference.frames_per_sec) {
            return MatchResult::NONE;
        }

        if query.hashes.is_empty() || reference.hashes.is_empty() {
            return MatchResult::NONE;
        }

        // audit C1: the prebuilt index path and the 1:1 path must agree, so
        // this is build-then-`match_one_prebuilt`. Only a reference hash the
        // query carries can be looked up, so only those are indexed: sorting
        // a whole track to match a short clip against it was most of the
        // cost of this call.
        let wanted = KeyFilter::new(query.hashes.iter().map(|h| h.hash), 64);
        match WangRefIndex::build_for(reference, &self.cfg, Some(&wanted)) {
            Some(index) => self.match_one_prebuilt(query, &index),
            None => MatchResult::NONE,
        }
    }
}

impl WangMatcher {
    /// Estimated P(same recording | Wang evidence) for a `match_one` /
    /// `match_one_prebuilt` result: logistic map of the
    /// score, map version 2 (see `matching::calibration`).
    ///
    /// Raw fields are untouched — this maps them onto the shared
    /// cross-matcher probability scale so thresholds transfer and
    /// matchers compose (cascades, ensembles). `MatchResult::NONE`
    /// maps to ≈5e-5 (a small value, not exactly 0).
    #[must_use]
    pub fn calibrated_score(&self, r: &MatchResult) -> f32 {
        super::calibration::calibrated_wang(r)
    }

    /// Match `query` against a reference whose index was built once
    /// (`WangRefIndex::build`), skipping the per-call O(R log R) index
    /// rebuild (audit C1).
    ///
    /// Produces exactly the [`Matcher::match_one`] result for the same
    /// query/reference pair.
    #[must_use]
    pub fn match_one_prebuilt(
        &self,
        query: &WangFingerprint,
        reference: &WangRefIndex,
    ) -> MatchResult {
        // Soft-fail on fps mismatch in all builds (audit 67-5).
        if !frames_per_sec_compatible(query.frames_per_sec, reference.frames_per_sec) {
            return MatchResult::NONE;
        }

        if query.hashes.is_empty() {
            return MatchResult::NONE;
        }

        let cfg = &self.cfg;
        let index = &reference.postings;

        // --- 2. Vote for offsets ---
        // δ = t_ref − t_query ∈ [−q_max, r_max]
        //
        // `query.hashes` is iterated directly: the previous
        // `Vec<(u32, u32)>` projection allocated and memcpy'd the whole
        // query on every call for no benefit — `WangHash` already stores
        // exactly `(hash, t_anchor)`.
        let q_max = query
            .hashes
            .iter()
            .map(|h| h.t_anchor as i64)
            .max()
            .unwrap_or(0);
        let r_max = reference.r_max;

        let dmin: i64 = -q_max;
        let dmax: i64 = r_max;
        // Range arithmetic in u64: on 32-bit targets a span beyond
        // 4 Gi bins used to truncate through `as usize` and silently
        // fold distant offsets onto the same bins.
        let range_u64 = (dmax - dmin + 1) as u64;

        let tol = cfg.offset_tolerance_frames;
        let votes = if range_u64 <= ALWAYS_COUNTED {
            let mut hist = vec![0_u32; range_u64 as usize];
            for h in &query.hashes {
                for &t_ref in index.get(h.hash) {
                    count_vote(&mut hist, i64::from(t_ref) - i64::from(h.t_anchor) - dmin);
                }
            }
            Votes::Counted(hist)
        } else {
            let votes = query.hashes.iter().flat_map(|h| {
                let anchors = index.get(h.hash).iter();
                anchors.map(|&t_ref| i64::from(t_ref) - i64::from(h.t_anchor))
            });
            gather(votes, dmin, range_u64)
        };
        let peak = match votes {
            Votes::Counted(hist) => dense_peak(hist, tol as usize, dmin, cfg.min_votes),
            Votes::Listed(votes) => sparse_peak(votes, i64::from(tol), dmin, dmax, cfg.min_votes),
        };
        let Some(peak) = peak else {
            return MatchResult::NONE;
        };
        if super::below_threshold(peak.prominence, cfg.min_prominence) {
            return MatchResult::NONE;
        }

        // --- 6. Score ---
        // Counts how many distinct query hashes contribute at least one
        // vote to the winning offset. `SortedPostings::get` returns the
        // group sorted ascending, so the "is there a posting whose δ lands
        // within ±tol of δ*" test is a binary search for the first anchor
        // at or past the window's lower edge — O(log P) instead of the
        // previous O(P) linear scan over every posting.
        let tol_i64 = cfg.offset_tolerance_frames as i64;
        let delta_star = peak.centre;
        let contributes = |h: &&WangHash| {
            let postings = index.get(h.hash);
            // t_ref must satisfy |(t_ref − q_t) − δ*| ≤ tol, i.e.
            // t_ref ∈ [q_t + δ* − tol, q_t + δ* + tol].
            let centre = h.t_anchor as i64 + delta_star;
            let lo = centre - tol_i64;
            let hi = centre + tol_i64;
            let start = postings.partition_point(|&tr| (tr as i64) < lo);
            postings
                .get(start)
                .is_some_and(|&t_ref| i64::from(t_ref) <= hi)
        };
        let mut contrib_count: u32 = 0;
        let mut moments = MomentCount::default();
        for h in query.hashes.iter().filter(contributes) {
            contrib_count += 1;
            moments.add(h.t_anchor);
        }

        let denom = query.hashes.len().max(1) as f32;
        let score = clamp_score(contrib_count as f32 / denom);

        let all_anchors = || {
            let contributing = query.hashes.iter().filter(contributes);
            contributing.map(|h| h.t_anchor).collect()
        };
        if super::below_threshold(score, cfg.min_score)
            || !moments.cover(cfg.min_moments, all_anchors)
        {
            return MatchResult::NONE;
        }

        let offset = TimeOffset::from_frames(peak.mode, reference.frames_per_sec);

        MatchResult {
            is_match: true,
            score,
            votes: peak.votes,
            prominence: peak.prominence,
            offset,
            time_scale: 1.0,
        }
    }
}

/// Spans of offsets up to this are always counted in a histogram: a second or
/// two of audio against 17 minutes.
const ALWAYS_COUNTED: u64 = 1 << 16;
/// To sort one vote takes about as long as this many offsets of a histogram do.
const OFFSETS_PER_VOTE: u64 = 8;
/// The largest histogram, 40 MB. The offsets of a clip from late in a live
/// stream, or of made-up frame numbers, span up to 2³³.
const MAX_HIST_BINS: u64 = 10_000_000;

/// The offsets that hashes of a query and a reference have in common.
enum Votes {
    /// How many there are of each, from the lowest offset there can be.
    Counted(Vec<u32>),
    /// Each of them, in no order.
    Listed(Vec<i64>),
}

#[inline]
fn count_vote(hist: &mut [u32], bin: i64) {
    let n = &mut hist[bin as usize];
    *n = n.saturating_add(1);
}

/// Collect `votes`, which lie in the `range` offsets from `dmin` and more than
/// [`ALWAYS_COUNTED`], in the form that takes less time to search: a list if they
/// are few for that range. A list in place of a histogram that would be too large
/// stops at [`MAX_VOTES_PER_QUERY`].
fn gather(mut votes: impl Iterator<Item = i64>, dmin: i64, range: u64) -> Votes {
    let room = if range <= MAX_HIST_BINS {
        (range / OFFSETS_PER_VOTE) as usize
    } else {
        MAX_VOTES_PER_QUERY
    };
    let mut listed: Vec<i64> = Vec::new();
    let fits = votes
        .by_ref()
        .all(|vote| push_capped(&mut listed, vote, room) && listed.len() < room);
    if fits || range > MAX_HIST_BINS {
        return Votes::Listed(listed);
    }
    let mut hist = vec![0_u32; range as usize];
    for vote in listed.into_iter().chain(votes) {
        count_vote(&mut hist, vote - dmin);
    }
    Votes::Counted(hist)
}

/// Where the most votes are.
#[derive(Debug, PartialEq)]
struct Peak {
    /// Votes within the tolerance.
    votes: u32,
    prominence: f32,
    /// The middle of the offsets that have that many.
    centre: i64,
    /// The most voted offset around it, which is the one to report.
    mode: i64,
}

/// The peak of a histogram that starts at offset `dmin`; `None` if it has fewer
/// than `min_votes`, or none.
fn dense_peak(mut hist: Vec<u32>, tol: usize, dmin: i64, min_votes: u32) -> Option<Peak> {
    let len = hist.len();
    let tol = tol.min(len);
    // --- 3. Consolidate ±tolerance with a sliding window ---
    // Equivalent to a ±tol box filter, but O(1) per bin with no
    // transient O(range)-byte u64 prefix array (the previous
    // prefix-sum approach peaked at ~3× the histogram's memory).
    //
    // The running `window` sum is `u64` because it adds up to
    // `2·tol + 1` `u32` bins; narrowing back to `u32` saturates so a
    // crafted fingerprint whose bin sum overflows cannot wrap a huge
    // peak down to a small value (which would silently drop a match).
    let consolidated: Vec<u32> = if tol > 0 {
        let mut out = vec![0u32; len];
        let mut window: u64 = 0;
        // Window for bin 0: hist[0 ..= min(tol, len-1)].
        let init_hi = tol.min(len - 1);
        for &v in &hist[..=init_hi] {
            window += v as u64;
        }
        out[0] = u32::try_from(window).unwrap_or(u32::MAX);
        for i in 1..len {
            let enter = i + tol;
            if enter < len {
                window += hist[enter] as u64;
            }
            // The bin leaving the window on the left.
            if i > tol {
                window -= hist[i - tol - 1] as u64;
            }
            out[i] = u32::try_from(window).unwrap_or(u32::MAX);
        }
        out
    } else {
        // Zero tolerance: histogram IS the consolidated view — avoid clone.
        core::mem::take(&mut hist)
    };

    // --- 4. Find peak (use consolidated for robustness, but pick
    //     the plateau centre to avoid jitter bias) ---
    let votes = *consolidated.iter().max().unwrap_or(&0);
    // No votes at all are no evidence: with `min_votes: 0` that used
    // to "match" at offset `-q_max`.
    if votes == 0 || votes < min_votes {
        return None;
    }

    let (plateau_start, plateau_end) = first_connected_plateau(&consolidated, votes);
    let peak_idx = (plateau_start + plateau_end) / 2;
    // Reported offset: the most-voted raw offset near the plateau (see
    // `consolidate::mode_offset`). With zero tolerance the histogram is
    // the consolidated view and the plateau centre already is that.
    let mode_idx = if tol > 0 {
        dense_mode_offset(
            &hist,
            plateau_start.saturating_sub(tol),
            plateau_end.saturating_add(tol),
        )
        .unwrap_or(peak_idx)
    } else {
        peak_idx
    };

    Some(Peak {
        votes,
        // --- 5. Prominence (on consolidated histogram) ---
        prominence: compute_prominence(&consolidated, peak_idx),
        centre: peak_idx as i64 + dmin,
        mode: mode_idx as i64 + dmin,
    })
}

/// [`dense_peak`] of the histogram that `votes` would give over the offsets
/// `dmin` to `dmax`.
fn sparse_peak(
    mut votes: Vec<i64>,
    tol: i64,
    dmin: i64,
    dmax: i64,
    min_votes: u32,
) -> Option<Peak> {
    votes.sort_unstable();
    let mut bins = Vec::new();
    count_sorted(&votes, &mut bins);
    let (peak, centre, mode, sum) = sparse_wang_box_peak(&bins, tol, dmin, dmax);
    if peak == 0 || peak < min_votes {
        return None;
    }
    let others = (dmax - dmin) as f32;
    let mean = if others > 0.0 {
        (sum - u64::from(peak)) as f32 / others
    } else {
        0.0
    };
    Some(Peak {
        votes: peak,
        prominence: peak as f32 / (mean + 1.0),
        centre,
        mode: if tol > 0 { mode } else { centre },
    })
}

impl Default for WangMatcher {
    fn default() -> Self {
        Self::new(WangMatchConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classical::WangHash;

    /// Build a synthetic Wang fingerprint with known anchor positions.
    fn make_fp(anchors: &[u32], hash_offset: u32) -> WangFingerprint {
        WangFingerprint {
            hashes: anchors
                .iter()
                .enumerate()
                .map(|(i, &t)| WangHash {
                    hash: (i as u32).wrapping_add(hash_offset),
                    t_anchor: t,
                })
                .collect(),
            frames_per_sec: 62.5,
        }
    }

    /// `match_one` indexes only the reference hashes its query carries; the
    /// result must be exactly what the full prebuilt index gives — stop
    /// hashes, misses and all.
    /// A list of votes and a histogram of them have the same peak.
    #[test]
    fn listed_and_counted_votes_have_the_same_peak() {
        let mut rng = crate::matching::XorShift(0xD15C);
        let mut peaks = 0;
        for case in 0..3_000 {
            let range = [1, 2, 9, 60, 3_000][case % 5];
            let dmin = -i64::from(rng.next() % range);
            let dmax = dmin + i64::from(range) - 1;
            let n = rng.next() % [1, 8, 90][case % 3];
            let crowd = 1 + rng.next() % range;
            let votes: Vec<i64> = (0..n)
                .map(|_| dmin + i64::from(rng.next() % range.min(crowd)))
                .collect();
            let mut hist = vec![0; range as usize];
            votes.iter().for_each(|d| hist[(d - dmin) as usize] += 1);
            for tol in [0, 1, 2, 7, 5_000] {
                for min_votes in [0, 2, 6] {
                    let dense = dense_peak(hist.clone(), tol, dmin, min_votes);
                    let sparse = sparse_peak(votes.clone(), tol as i64, dmin, dmax, min_votes);
                    assert_eq!(sparse, dense, "case {case}, tol {tol}, {min_votes} votes");
                    peaks += usize::from(dense.is_some());
                }
            }
        }
        assert!(peaks > 10_000, "{peaks}");
    }

    /// Whichever form they are kept in, no vote is lost.
    #[test]
    fn votes_are_gathered_whole() {
        for (range, n) in [
            (100, 7),
            (ALWAYS_COUNTED, 9_000),
            (ALWAYS_COUNTED + 1, 0),
            (ALWAYS_COUNTED + 1, 8_191),
            (ALWAYS_COUNTED + 1, 8_192),
            (ALWAYS_COUNTED + 1, 8_193),
            (80_000, 50_000),
            (MAX_HIST_BINS, 40),
            (MAX_HIST_BINS + 1, 2_000_000),
        ] {
            let dmin = -50;
            let all = (0..n).map(|i| i64::from(i) * 7_919 % range as i64 + dmin);
            let mut votes: Vec<i64> = all.clone().collect();
            votes.sort_unstable();
            let gathered: Vec<i64> = match gather(all, dmin, range) {
                Votes::Listed(mut votes) => {
                    votes.sort_unstable();
                    votes
                }
                Votes::Counted(hist) => {
                    assert!(range <= MAX_HIST_BINS);
                    (dmin..)
                        .zip(hist)
                        .flat_map(|(d, n)| core::iter::repeat_n(d, n as usize))
                        .collect()
                }
            };
            assert!(gathered == votes, "{n} votes for {range} offsets");
        }
    }

    /// Two days into a stream, or into a recording, a clip is found as it is at
    /// the start. Votes past ten million offsets used to be dropped.
    #[test]
    fn frame_numbers_may_be_as_large_as_they_get() {
        let anchors: Vec<u32> = (0..200).map(|i| i * 7).collect();
        let near = WangMatcher::default().match_one(&make_fp(&anchors, 0), &make_fp(&anchors, 0));
        assert!(near.is_match);
        for (q_start, r_start) in [
            (0, 11_000_000),
            (11_000_000, 0),
            (0, u32::MAX - 1_400),
            (u32::MAX - 1_400, 0),
            (u32::MAX - 1_400, u32::MAX - 1_400),
        ] {
            let at = |start: u32| -> Vec<u32> { anchors.iter().map(|a| a + start).collect() };
            let (q, r) = (make_fp(&at(q_start), 0), make_fp(&at(r_start), 0));
            let far = WangMatcher::default().match_one(&q, &r);
            assert!(far.is_match, "{q_start} against {r_start}");
            assert_eq!((far.score, far.votes), (near.score, near.votes));
            let offset = i64::from(r_start) - i64::from(q_start);
            assert_eq!(far.offset.frames, offset);
        }
    }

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
            let cfg = WangMatchConfig {
                max_postings_per_hash: [1, 3, 100][case / 3 % 3],
                min_votes: [0, 3][case / 9 % 2],
                ..Default::default()
            };
            let reference = WangFingerprint {
                hashes: (0..600)
                    .map(|_| WangHash {
                        hash: next() % hash_space,
                        t_anchor: next() % 3_000,
                    })
                    .collect(),
                frames_per_sec: 62.5,
            };
            // A shifted clip of the reference diluted with unrelated hashes,
            // or (every fourth case) unrelated hashes alone.
            let start = (next() % 400) as usize;
            let clip = &reference.hashes[start..start + 80];
            let mut hashes: Vec<WangHash> = if case % 4 == 0 {
                Vec::new()
            } else {
                clip.iter()
                    .map(|h| WangHash {
                        hash: h.hash,
                        t_anchor: h.t_anchor + 17,
                    })
                    .collect()
            };
            hashes.extend((0..40).map(|_| WangHash {
                hash: next() % (hash_space * 2),
                t_anchor: next() % 500,
            }));
            let query = WangFingerprint {
                hashes,
                frames_per_sec: 62.5,
            };

            let matcher = WangMatcher::new(cfg.clone());
            let direct = matcher.match_one(&query, &reference);
            let prebuilt = WangRefIndex::build(&reference, &cfg)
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
        let c = WangMatchConfig::default();
        assert_eq!(c.offset_tolerance_frames, 1);
        assert_eq!(c.min_votes, 5);
        assert!((c.min_score - 0.05).abs() < 1e-6);
        assert_eq!(c.max_postings_per_hash, 100);
    }

    #[test]
    fn empty_query_returns_none() {
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let q = WangFingerprint {
            hashes: alloc::vec![],
            frames_per_sec: 62.5,
        };
        let r = make_fp(&[10, 20, 30], 0);
        assert_eq!(matcher.match_one(&q, &r), MatchResult::NONE);
    }

    #[test]
    fn empty_reference_returns_none() {
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let q = make_fp(&[10, 20, 30], 0);
        let r = WangFingerprint {
            hashes: alloc::vec![],
            frames_per_sec: 62.5,
        };
        assert_eq!(matcher.match_one(&q, &r), MatchResult::NONE);
    }

    #[test]
    fn self_match_score_near_one() {
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let fp = make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let result = matcher.match_one(&fp, &fp);
        assert!(result.is_match, "self-match must be positive");
        assert!(
            result.score > 0.8,
            "self-match score too low: {}",
            result.score
        );
        assert_eq!(result.offset.frames, 0, "self-match offset must be zero");
        assert_eq!(result.time_scale, 1.0);
    }

    #[test]
    fn offset_recovery_query_starts_after_reference() {
        // The query is the segment of the reference that starts 50 frames
        // in: a shared landmark sits at reference frame t_query + 50, so
        // δ = t_ref − t_query = +50 (query starts *after* the reference).
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let ref_fp = make_fp(&[150, 250, 350, 450, 550, 650, 750, 850], 0);
        let query_fp = make_fp(&[100, 200, 300, 400, 500, 600, 700, 800], 0);
        let result = matcher.match_one(&query_fp, &ref_fp);
        assert!(result.is_match, "offset match expected");
        assert_eq!(
            result.offset.frames, 50,
            "query starts +50 frames into the reference"
        );
        assert!(result.score > 0.5, "score too low: {}", result.score);
    }

    #[test]
    fn offset_recovery_query_starts_before_reference() {
        // The query has 50 frames of extra lead-in, so its landmarks sit at
        // higher local frame indices than the reference's: δ = t_ref −
        // t_query = −50 (query starts *before* the reference).
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let ref_fp = make_fp(&[100, 200, 300, 400, 500, 600, 700, 800], 0);
        let query_fp = make_fp(&[150, 250, 350, 450, 550, 650, 750, 850], 0);
        let result = matcher.match_one(&query_fp, &ref_fp);
        assert!(result.is_match, "negative offset match expected");
        assert_eq!(
            result.offset.frames, -50,
            "query starts 50 frames before the reference"
        );
    }

    #[test]
    fn unrelated_signals_no_match() {
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let ref_fp = make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        // Different hashes → no collisions
        let query_fp = make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 1000);
        let result = matcher.match_one(&query_fp, &ref_fp);
        assert!(!result.is_match, "unrelated signals must not match");
        assert_eq!(result.votes, 0);
    }

    #[test]
    fn low_votes_below_threshold_no_match() {
        // Only 3 hashes total, min_votes=5 → no match
        let matcher = WangMatcher::new(WangMatchConfig {
            min_votes: 5,
            ..Default::default()
        });
        let fp = make_fp(&[10, 20, 30], 0);
        let result = matcher.match_one(&fp, &fp);
        assert!(!result.is_match);
    }

    /// One background vote two frames below a 40-vote spike collapsed the
    /// consolidated plateau to `δ* − 1`, so the reported offset leaned one
    /// frame low. Both the matcher and the index now report the spike.
    #[test]
    fn background_vote_does_not_pull_the_offset_low() {
        let anchors: Vec<u32> = (0..40).map(|i| 50 * i + 5).collect();
        let mut query = make_fp(&anchors, 0);
        let mut reference = make_fp(&anchors.iter().map(|t| t + 1_000).collect::<Vec<_>>(), 0);
        query.hashes.push(WangHash {
            hash: 9_999,
            t_anchor: 3_000,
        });
        reference.hashes.push(WangHash {
            hash: 9_999,
            t_anchor: 3_998,
        });
        reference.hashes.sort_by_key(|h| (h.t_anchor, h.hash));
        let cfg = WangMatchConfig::default();
        let m = WangMatcher::new(cfg.clone()).match_one(&query, &reference);
        assert!(m.is_match);
        assert_eq!(m.offset.frames, 1_000);
        let idx = crate::matching::WangIndex::build(core::slice::from_ref(&reference), 100);
        let (_, r) = idx.query(&query, &cfg).expect("index match");
        assert_eq!(r, m, "index and matcher must agree");
    }

    /// Every gate set to zero must still require *some* evidence: with no
    /// shared hash the matcher used to report a match with zero votes.
    #[test]
    fn zero_thresholds_still_need_a_vote() {
        let matcher = WangMatcher::new(WangMatchConfig {
            min_votes: 0,
            min_score: 0.0,
            min_prominence: 0.0,
            ..Default::default()
        });
        let r = make_fp(&[10, 20, 30, 40], 0);
        let q = make_fp(&[10, 20, 30, 40], 1_000);
        assert_eq!(matcher.match_one(&q, &r), MatchResult::NONE);
    }

    /// A `NaN` threshold fails the gate instead of disabling it: `x < NaN`
    /// is false, so a 3-hash self-match (prominence ≈ 1.2) used to pass a
    /// `NaN` `min_prominence` / `min_score`.
    #[test]
    fn nan_thresholds_fail_closed() {
        let fp = make_fp(&[10, 20, 30], 0);
        for cfg in [
            WangMatchConfig {
                min_votes: 3,
                min_prominence: f32::NAN,
                ..Default::default()
            },
            WangMatchConfig {
                min_votes: 3,
                min_prominence: 0.0,
                min_score: f32::NAN,
                ..Default::default()
            },
        ] {
            let m = WangMatcher::new(cfg.clone()).match_one(&fp, &fp);
            assert!(!m.is_match, "{cfg:?} -> {m:?}");
            let idx = crate::matching::WangIndex::build(core::slice::from_ref(&fp), 100);
            assert!(idx.query(&fp, &cfg).is_none(), "index, {cfg:?}");
        }
    }

    #[test]
    fn determinism() {
        let matcher = WangMatcher::new(WangMatchConfig::default());
        let a = make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let b = make_fp(&[15, 25, 35, 45, 55, 65, 75, 85], 0);
        let r1 = matcher.match_one(&a, &b);
        let r2 = matcher.match_one(&a, &b);
        assert_eq!(r1, r2, "match_one must be deterministic");
    }

    #[test]
    fn stop_hashes_filtered_out() {
        let matcher = WangMatcher::new(WangMatchConfig {
            max_postings_per_hash: 1,
            min_votes: 3,
            min_prominence: 2.0,
            ..Default::default()
        });
        let fp = make_fp(&[10, 20, 30, 40, 50], 0);
        let result = matcher.match_one(&fp, &fp);
        assert!(result.is_match, "non-stop hashes should still match");
    }

    #[test]
    fn prominence_guards_against_random_collisions() {
        // Two signals with different hash values but same anchor pattern —
        // this should produce low prominence (flat histogram).
        let matcher = WangMatcher::new(WangMatchConfig {
            min_prominence: 5.0,
            ..Default::default()
        });
        let ref_fp = make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        // Hashes with duplicates → some collisions but spread across offsets
        let query_fp = WangFingerprint {
            hashes: (0..50)
                .map(|i| WangHash {
                    hash: (i / 5),
                    t_anchor: i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let result = matcher.match_one(&query_fp, &ref_fp);
        // Should fail due to low prominence (spread out, not a sharp spike)
        assert!(!result.is_match);
    }

    #[test]
    fn disconnected_equal_peaks_use_first_connected_plateau() {
        let cfg = WangMatchConfig {
            offset_tolerance_frames: 0,
            min_votes: 4,
            min_score: 0.1,
            min_prominence: 1.0,
            ..Default::default()
        };
        let matcher = WangMatcher::new(cfg);
        let q = make_fp(&[10, 20, 30, 40], 0);
        let mut r = make_fp(&[10, 20, 30, 40], 0);
        r.hashes.extend(
            make_fp(&[10, 20, 30, 40], 0)
                .hashes
                .into_iter()
                .map(|h| WangHash {
                    hash: h.hash,
                    t_anchor: h.t_anchor + 1000,
                }),
        );
        let result = matcher.match_one(&q, &r);
        assert!(result.is_match, "must match first connected peak");
        assert_eq!(
            result.offset.frames, 0,
            "first plateau wins over later copy"
        );
        assert_eq!(result.votes, 4);
    }

    #[test]
    fn consolidation_coalesces_jitter_votes() {
        // Hashes that are offset by ±1 frame should coalesce into one peak
        let cfg = WangMatchConfig {
            offset_tolerance_frames: 2,
            min_votes: 3,
            min_score: 0.1,
            min_prominence: 2.0,
            ..Default::default()
        };
        let matcher = WangMatcher::new(cfg);

        // Reference: 100, 200, 300
        let ref_fp = make_fp(&[100, 200, 300], 0);
        // Query: 150 (+50), 249 (+49), 351 (+51) — jittered around +50
        let query_fp = WangFingerprint {
            hashes: alloc::vec![
                WangHash {
                    hash: 0,
                    t_anchor: 150,
                },
                WangHash {
                    hash: 1,
                    t_anchor: 249
                },
                WangHash {
                    hash: 2,
                    t_anchor: 351
                },
            ],
            frames_per_sec: 62.5,
        };
        let result = matcher.match_one(&query_fp, &ref_fp);
        assert!(
            result.is_match,
            "jittered votes should consolidate: {:?}",
            result
        );
    }

    // ── WangRefIndex (audit C1) ──
    //
    // `match_one_prebuilt` must agree with `match_one` for every query /
    // reference pair and configuration, and reusing one built index
    // across queries must stay deterministic.

    fn parity_cases() -> alloc::vec::Vec<(
        WangFingerprint,
        WangFingerprint,
        WangMatchConfig,
        &'static str,
    )> {
        alloc::vec![
            (
                make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0),
                make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0),
                WangMatchConfig::default(),
                "self match",
            ),
            (
                make_fp(&[100, 200, 300, 400, 500, 600, 700, 800], 0),
                make_fp(&[150, 250, 350, 450, 550, 650, 750, 850], 0),
                WangMatchConfig::default(),
                "positive offset",
            ),
            (
                make_fp(&[150, 250, 350, 450, 550, 650, 750, 850], 0),
                make_fp(&[100, 200, 300, 400, 500, 600, 700, 800], 0),
                WangMatchConfig::default(),
                "negative offset",
            ),
            (
                make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 1000),
                make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0),
                WangMatchConfig::default(),
                "unrelated hashes",
            ),
        ]
    }

    #[test]
    fn prebuilt_matches_one_to_one_for_all_cases() {
        for (query, reference, cfg, name) in parity_cases() {
            let matcher = WangMatcher::new(cfg.clone());
            let direct = matcher.match_one(&query, &reference);
            let index = WangRefIndex::build(&reference, &cfg)
                .expect("reference with hashes must build an index");
            let prebuilt = matcher.match_one_prebuilt(&query, &index);
            assert_eq!(
                direct, prebuilt,
                "match_one_prebuilt diverged from match_one for case: {name}"
            );
        }
    }

    #[test]
    fn prebuilt_reuse_across_queries_is_deterministic() {
        let reference = make_fp(&[100, 200, 300, 400, 500, 600, 700, 800], 0);
        let cfg = WangMatchConfig::default();
        let matcher = WangMatcher::new(cfg.clone());
        let index = WangRefIndex::build(&reference, &cfg).unwrap();

        for query in [10u32, 60, 110, 160, 210] {
            let q = make_fp(&[query, query + 100, query + 200, query + 300], 0);
            // Same query → same result, no matter how many times the
            // index has been reused.
            let a = matcher.match_one_prebuilt(&q, &index);
            let b = matcher.match_one_prebuilt(&q, &index);
            assert_eq!(a, b, "prebuilt matching must be deterministic");
            let c = matcher.match_one(&q, &reference);
            assert_eq!(a, c, "prebuilt must equal the 1:1 path");
        }
    }

    #[test]
    fn prebuilt_handles_empty_and_fps_mismatch() {
        let cfg = WangMatchConfig::default();
        let matcher = WangMatcher::new(cfg.clone());
        let empty = WangFingerprint {
            hashes: alloc::vec![],
            frames_per_sec: 62.5,
        };
        assert!(WangRefIndex::build(&empty, &cfg).is_none());

        let reference = make_fp(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let index = WangRefIndex::build(&reference, &cfg)
            .expect("reference with hashes must build an index");

        // fps mismatch → NONE even with a prebuilt index.
        let mismatched = WangFingerprint {
            hashes: reference.hashes.clone(),
            frames_per_sec: 31.25,
        };
        assert_eq!(
            matcher.match_one_prebuilt(&mismatched, &index),
            MatchResult::NONE
        );
        // Empty query → NONE.
        assert_eq!(
            matcher.match_one_prebuilt(&empty, &index),
            MatchResult::NONE
        );
    }
}
