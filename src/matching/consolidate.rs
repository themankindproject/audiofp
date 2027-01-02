//! Shared vote-consolidation helpers for Wang and Panako matchers/indexes.
//!
//! Centralises peak/plateau selection and neighbourhood sums so the 1:1
//! matcher paths and index paths cannot drift.

extern crate alloc;

use alloc::vec::Vec;

use wide::f64x4;

/// Hard cap on the votes one match may gather: the **total** across all
/// references for [`WangIndex::query`](super::WangIndex::query),
/// [`PanakoIndex::query`](super::PanakoIndex::query) and
/// [`HaitsmaIndex::query`](super::HaitsmaIndex::query), and the votes of
/// one [`PanakoMatcher`](super::PanakoMatcher) 1:1 match (audit §4.1 #6,
/// 67-6).
///
/// One flat-list entry is 16 bytes, so a vote list is bounded at 160 MB,
/// and [`push_capped`] keeps its capacity from growing past this value
/// either; the in-place unstable sort adds no buffer. What is then made of the
/// votes takes more: a [`PanakoMatcher`](super::PanakoMatcher) match whose
/// votes all fall into different cells peaks near 650 MB. A legitimate
/// query — a few thousand hashes, each hitting stop-hash-pruned postings —
/// lands orders of magnitude below it; one that does reach it is scored on
/// the votes gathered so far. (A separate per-reference cap of the same
/// size used to exist; with the per-query cap equal to it, it could never
/// bind.)
pub(crate) const MAX_VOTES_PER_QUERY: usize = 10_000_000;

/// Append `vote` unless the list already holds `cap` of them; `false` means
/// it was full and the vote was dropped.
///
/// Grows by doubling as [`Vec::push`] does, but never reserves past `cap`:
/// plain doubling takes a list that fills up just under the cap to nearly
/// twice it.
#[inline]
pub(crate) fn push_capped<T>(votes: &mut Vec<T>, vote: T, cap: usize) -> bool {
    if votes.len() >= cap {
        return false;
    }
    if votes.len() == votes.capacity() {
        let capacity = votes.capacity().saturating_mul(2).max(4).min(cap);
        votes.reserve_exact(capacity - votes.len());
    }
    votes.push(vote);
    true
}

/// The scale axis of Panako's `(scale, offset)` Hough accumulator.
///
/// [`PanakoMatcher`](super::PanakoMatcher) and
/// [`PanakoIndex`](super::PanakoIndex) both bin their votes through this,
/// so the two cannot come to place a vote differently.
pub(crate) struct ScaleGrid {
    min: f64,
    max: f64,
    per_bin: f64,
    /// `1 / per_bin`.
    bins_per_unit: f64,
    last_bin: f64,
}

/// Four hits for [`ScaleGrid::vote`], in frames: how far the query's anchor is
/// from the middle of its window, the query's span, the reference's anchor and
/// the reference's span. A hit with an empty span does not vote.
#[derive(Default)]
pub(crate) struct Spans(pub(crate) [[f64; 4]; 4]);

/// What [`ScaleGrid::vote`] makes of them.
pub(crate) struct Cells {
    pub(crate) bins: [u32; 4],
    pub(crate) offsets: [i64; 4],
    pub(crate) votes: [bool; 4],
}

impl ScaleGrid {
    /// The grid of a normalized config (see `panako::normalize_config`).
    pub(crate) fn new(cfg: &super::PanakoMatchConfig) -> Self {
        let (min, max) = (cfg.scale_min as f64, cfg.scale_max as f64);
        let per_bin = (max - min) / cfg.scale_bins as f64;
        Self {
            min,
            max,
            per_bin,
            bins_per_unit: 1.0 / per_bin,
            last_bin: (cfg.scale_bins - 1) as f64,
        }
    }

    /// The accumulator cells that four hits vote for, and whether they vote at
    /// all: not when a span is empty or the scale between the two falls outside
    /// the grid. Without a branch, since that is as good as random.
    ///
    /// The local scale is `s = ref_span / query_span` and the offset is
    /// the `b` of `t_ref = s·(t_query − middle) + b`, at 1-frame granularity:
    /// the reference frame that query frame `middle` lines up with. (Binning
    /// offsets `tol` frames wide would turn the ±`tol`-bin consolidation
    /// into a ±`tol`² frame window and quantize the reported offset.)
    #[inline]
    pub(crate) fn vote(&self, hits: &Spans) -> Cells {
        // Added and taken away again, this leaves no room for a fraction.
        const ROUND: f64x4 = f64x4::splat(6_755_399_441_055_744.0);
        let [query_from_middle, query_span, ref_anchor, ref_span] = hits.0.map(f64x4::from);
        let s = ref_span / query_span;
        // Half a bin of slack, so a scale at the grid edge still votes
        // into the boundary bin.
        let slack = self.per_bin * 0.5;
        let votes = query_span.simd_gt(f64x4::ZERO)
            & ref_span.simd_gt(f64x4::ZERO)
            & s.simd_ge(f64x4::splat(self.min - slack))
            & s.simd_le(f64x4::splat(self.max + slack));
        let bin = (s - f64x4::splat(self.min)) * f64x4::splat(self.bins_per_unit);
        let offset = ref_anchor - s * query_from_middle;
        Cells {
            bins: bin
                .to_array()
                .map(|bin| bin.clamp(0.0, self.last_bin) as u32),
            offsets: ((offset + ROUND) - ROUND).to_array().map(|b| b as i64),
            votes: (votes & f64x4::ONE).to_array().map(|vote| vote != 0.0),
        }
    }

    /// Whether `scale` is in the grid, or less than a bin outside it.
    pub(crate) fn contains(&self, scale: f64) -> bool {
        scale > self.min - self.per_bin && scale < self.max + self.per_bin
    }

    /// The scale at the centre of `s_bin`.
    #[inline]
    pub(crate) fn centre(&self, s_bin: u32) -> f64 {
        self.min + (s_bin as f64 + 0.5) * self.per_bin
    }
}

/// The fewest votes in one peak that can still be a match: `min_votes`, or
/// what `min_score` asks for if that is more, since a score is at most
/// `peak votes / query hashes`.
pub(crate) fn votes_needed(min_votes: u32, min_score: f32, query_hashes: usize) -> u32 {
    // Rounded down by more than the `f32` division of the real check can be
    // off. The cast sends NaN and negative values to 0.
    let by_score = f64::from(min_score) * query_hashes as f64 * (1.0 - 1e-6);
    min_votes.max(libm::ceil(by_score) as u32)
}

/// A cheap look at whether enough offsets lie close together to be a match.
#[derive(Default)]
pub(crate) struct Crowding {
    table: Vec<u8>,
}

impl Crowding {
    /// `false` if no `needed` of the `offsets` lie within `2 · tol + 1` frames.
    /// `true` means nothing: it may still be so.
    ///
    /// The hits a reference has by chance are scattered over all offsets, and
    /// this turns it away without sorting them. Offsets fall into buckets at
    /// least as wide as the window, so the ones in any window lie in two
    /// adjacent buckets. Buckets share counters, which can only make a count too
    /// high, and counters stop at 255.
    pub(crate) fn reaches(
        &mut self,
        needed: u32,
        tol: i64,
        offsets: impl ExactSizeIterator<Item = i64> + Clone,
    ) -> bool {
        let buckets = self.count(tol, offsets.clone());
        offsets
            .map(|offset| self.around(buckets, offset))
            .any(|n| n >= needed.min(255))
    }

    /// Drop the `votes` that have fewer than `needed` around them. Any `needed`
    /// within `2 · tol + 1` frames all stay, and few others do.
    pub(crate) fn keep<T: Copy>(
        &mut self,
        votes: &mut Vec<T>,
        needed: u32,
        tol: i64,
        offset: impl Fn(&T) -> i64,
    ) {
        let buckets = self.count(tol, votes.iter().map(&offset));
        // `retain` would take a branch for each, and guess many of them wrong.
        let needed = needed.min(255);
        let mut kept = 0;
        for i in 0..votes.len() {
            let vote = votes[i];
            votes[kept] = vote;
            kept += usize::from(self.around(buckets, offset(&vote)) >= needed);
        }
        votes.truncate(kept);
    }

    fn count(&mut self, tol: i64, offsets: impl ExactSizeIterator<Item = i64>) -> Buckets {
        let width = (2 * tol + 1).unsigned_abs().next_power_of_two();
        let n = (offsets.len() * 4).next_power_of_two().clamp(64, 1 << 24);
        let buckets = Buckets {
            bits: width.trailing_zeros(),
            mask: n - 1,
        };
        self.table.clear();
        self.table.resize(n, 0);
        for offset in offsets {
            let count = &mut self.table[buckets.of(offset)];
            *count = count.saturating_add(1);
        }
        buckets
    }

    /// At least the offsets counted in any window that holds `offset`.
    #[inline]
    fn around(&self, buckets: Buckets, offset: i64) -> u32 {
        let at = buckets.of(offset);
        let count = |at: usize| u32::from(self.table[at & buckets.mask]);
        count(at) + count(at.wrapping_sub(1)).max(count(at + 1))
    }
}

#[derive(Clone, Copy)]
struct Buckets {
    bits: u32,
    mask: usize,
}

impl Buckets {
    #[inline]
    fn of(self, offset: i64) -> usize {
        (offset >> self.bits) as usize & self.mask
    }
}

/// A quarter second. The peaks of one drum hit fall into neighbouring frames,
/// and all count as one moment.
const MOMENT_FRAMES: u32 = 16;

/// Whether `frames` cover at least `least` different moments. Sorts `frames`.
///
/// Time is cut into moments twice, half a moment apart, and the lower count is
/// the one that decides: a drum hit that lies across a cut, and would count as
/// two, lies within a moment of the other division.
fn cover_moments(frames: &mut [u32], least: u32) -> bool {
    frames.sort_unstable();
    let count = |shift: u32| {
        let mut moments = MomentCount::default();
        for frame in frames.iter() {
            moments.add(frame.saturating_add(shift));
        }
        moments.n
    };
    let n = count(0);
    n >= twice(least) || (n >= least && count(MOMENT_FRAMES / 2) >= least)
}

/// So many moments of one division are at least half as many of the other: none
/// of those has frames from more than two.
fn twice(least: u32) -> u32 {
    least.saturating_mul(2)
}

/// [`cover_moments`] of frames that come one by one, and in order as far as
/// anyone knows: those of an extracted fingerprint do.
#[derive(Default)]
pub(crate) struct MomentCount {
    /// By the first division of time.
    n: u32,
    last: u32,
    out_of_order: bool,
}

impl MomentCount {
    #[inline]
    pub(crate) fn add(&mut self, frame: u32) {
        let moment = frame / MOMENT_FRAMES;
        if self.n == 0 || moment != self.last {
            self.out_of_order |= self.n > 0 && moment < self.last;
            self.n += 1;
            self.last = moment;
        }
    }

    /// Whether there were `least` moments. `again` gives all frames once more,
    /// if they were not in order or it is a close call.
    pub(crate) fn cover(self, least: u32, again: impl FnOnce() -> Vec<u32>) -> bool {
        if !self.out_of_order && (self.n < least || self.n >= twice(least)) {
            return self.n >= least;
        }
        cover_moments(&mut again(), least)
    }
}

/// Bounds `(start, end)` (inclusive) of the **first** connected maximal
/// plateau at `peak_val` in a dense consolidated histogram; `(0, 0)` when
/// there is none. Taking the first connected run means disconnected equal
/// peaks never yield a midpoint through a zero-valued gap (audit F02).
#[must_use]
pub(crate) fn first_connected_plateau(consolidated: &[u32], peak_val: u32) -> (usize, usize) {
    if peak_val == 0 {
        return (0, 0);
    }
    match consolidated.iter().position(|&v| v == peak_val) {
        Some(start) => {
            let len = consolidated[start..]
                .iter()
                .take_while(|&&v| v == peak_val)
                .count();
            (start, start + len - 1)
        }
        None => (0, 0),
    }
}

/// Reported offset for a consolidated peak: the most-voted raw offset in
/// the plateau's ±`tol` window; when several offsets tie for the most votes,
/// the integer nearest their mean (ties to the lower one). `None` when the
/// window holds no votes.
///
/// The plateau centre alone is a biased estimate: one background vote at
/// `δ* − 2` turns a lone spike's 3-wide plateau into a 1-wide one at
/// `δ* − 1`, and a vote at `δ* − 1` makes it 2 wide with a floored midpoint
/// of `δ* − 1`. Votes split evenly across `δ* ± 1` still report `δ*`.
/// Scores and prominence keep coming from the plateau.
#[must_use]
pub(crate) fn mode_offset(votes: impl Iterator<Item = (i64, u32)>) -> Option<i64> {
    let (mut best, mut sum, mut n) = (0u32, 0i128, 0i128);
    for (d, v) in votes {
        if v > best {
            (best, sum, n) = (v, i128::from(d), 1);
        } else if v == best && v > 0 {
            sum += i128::from(d);
            n += 1;
        }
    }
    if best == 0 {
        return None;
    }
    // Nearest integer to `sum / n`, ties to the lower: ceil((2·sum − n) / 2n).
    let num = 2 * sum - n;
    let den = 2 * n;
    Some((-(-num).div_euclid(den)) as i64)
}

/// [`mode_offset`] over a dense histogram window `raw[lo..=hi]`, as an index.
#[must_use]
pub(crate) fn dense_mode_offset(raw: &[u32], lo: usize, hi: usize) -> Option<usize> {
    let hi = hi.min(raw.len().saturating_sub(1));
    mode_offset((lo..=hi).map(|i| (i as i64, raw[i]))).map(|i| i as usize)
}

/// Peak vote count and offset for sparse Wang bins using a ±`tol` box
/// filter over every integer centre in `[dmin, dmax]`.
///
/// Returns `(peak_votes, peak_center_offset, peak_mode_offset,
/// dense_consolidated_sum)`: the plateau centre (scoring), the most-voted
/// raw offset near it (the reported offset, see [`mode_offset`]), and the
/// sum of consolidated values across the whole dense span (for prominence
/// parity with [`WangMatcher`](super::WangMatcher)).
#[must_use]
pub(crate) fn sparse_wang_box_peak(
    bins: &[(i64, u32)],
    tol: i64,
    dmin: i64,
    dmax: i64,
) -> (u32, i64, i64, u64) {
    if bins.is_empty() || dmax < dmin {
        return (0, dmin, dmin, 0);
    }

    // The sorted bins produce two individually sorted event streams:
    // enter at d-tol, leave at d+tol+1. Merge them without materializing
    // events or visiting the (possibly billions of) empty frame positions.
    let end = dmax + 1;
    let (mut enter, mut leave) = (0usize, 0usize);
    let mut current = 0u64;
    let mut position = dmin;
    let mut peak = 0u32;
    let (mut best_start, mut best_end) = (dmin, dmin);
    let mut dense_sum = 0u64;
    while position < end {
        while enter < bins.len() && bins[enter].0 - tol <= position {
            current += u64::from(bins[enter].1);
            enter += 1;
        }
        while leave < bins.len() && bins[leave].0 + tol < position {
            current -= u64::from(bins[leave].1);
            leave += 1;
        }
        let next_enter = bins.get(enter).map_or(end, |&(d, _)| d - tol);
        let next_leave = bins.get(leave).map_or(end, |&(d, _)| d + tol + 1);
        let next = next_enter.min(next_leave).min(end);
        let value = current.min(u64::from(u32::MAX)) as u32;
        dense_sum += u64::from(value) * (next - position) as u64;
        if value > peak {
            peak = value;
            best_start = position;
            best_end = next - 1;
        } else if value == peak && position == best_end + 1 {
            // Zero-net event positions do not split a connected plateau.
            best_end = next - 1;
        }
        position = next;
    }
    let center = best_start + (best_end - best_start) / 2;
    let (lo, hi) = (best_start - tol, best_end + tol);
    let start = bins.partition_point(|&(d, _)| d < lo);
    let end = bins.partition_point(|&(d, _)| d <= hi);
    let mode = mode_offset(bins[start..end].iter().copied()).unwrap_or(center);
    (peak, center, mode, dense_sum)
}

/// Sum of consolidated vote counts across every integer centre in the dense
/// span — used for Wang prominence background parity.
#[cfg(test)]
#[must_use]
pub(crate) fn dense_wang_consolidated_sum(
    bins: &[(i64, u32)],
    tol: i64,
    dmin: i64,
    dmax: i64,
) -> u64 {
    if bins.is_empty() || dmax < dmin {
        return 0;
    }
    let mut total = 0u64;
    for &(d, c) in bins {
        let win_lo = (d - tol).max(dmin);
        let win_hi = (d + tol).min(dmax);
        if win_hi >= win_lo {
            let centers = (win_hi - win_lo + 1) as u64;
            total += (c as u64) * centers;
        }
    }
    total
}

/// Reusable buffers for [`panako_hough_peak`]: callers that consolidate
/// many accumulators (one per candidate in `PanakoIndex::query`) keep one
/// and pay the allocations once.
#[derive(Default)]
pub(crate) struct HoughScratch {
    rows: Vec<(u32, usize, usize)>,
    prefix: Vec<u64>,
    by_offset: Vec<(i64, u32)>,
    /// `consolidated[i]`: neighbourhood vote sum around `bin_vec[i]`.
    pub(crate) consolidated: Vec<u32>,
}

/// Consolidate a Panako `(scale_bin, offset) → votes` accumulator sorted by
/// key and find its peak: returns `(peak_votes, peak_idx)`, the first bin
/// with the largest neighbourhood sum (±1 scale bin, ±`tol` frames).
/// `scratch.consolidated` is left aligned with `bin_vec` for prominence.
///
/// Shared by `PanakoMatcher` and `PanakoIndex::query`, which previously
/// carried their own copies of this loop.
pub(crate) fn panako_hough_peak(
    bin_vec: &[((u32, i64), u32)],
    tol: i64,
    scratch: &mut HoughScratch,
) -> (u32, usize) {
    let HoughScratch {
        rows,
        prefix,
        consolidated,
        ..
    } = scratch;
    panako_scale_rows_into(bin_vec, rows);
    panako_vote_prefix_into(bin_vec, prefix);
    consolidated.clear();
    consolidated.reserve(bin_vec.len());

    let mut peak_votes = 0u32;
    let mut peak_idx = 0usize;
    for (r, &(s_bin, start, end)) in rows.iter().enumerate() {
        // A bin consolidates over its own scale row and the rows one scale
        // bin either side, where those are occupied. Scanning each row on
        // its own means running out of one does not skip valid neighbours
        // in another (audit F04).
        let below = r
            .checked_sub(1)
            .map(|i| rows[i])
            .filter(|&(s, _, _)| s.checked_add(1) == Some(s_bin));
        let above = rows
            .get(r + 1)
            .filter(|&&(s, _, _)| s_bin.checked_add(1) == Some(s));
        // Bins are sorted by offset within a row, so as the centre walks
        // along this row every neighbour's `[offset − tol, offset + tol]`
        // window only slides forward. Two cursors per neighbour row
        // (`lo`, `hi`, and the row's end) follow it in O(1) amortised per
        // bin, where a pair of binary searches per bin and row used to.
        let mut windows = [below, Some((s_bin, start, end)), above.copied()]
            .map(|row| row.map(|(_, start, end)| (start, start, end)));

        for (i, &((_, offset), _)) in bin_vec.iter().enumerate().take(end).skip(start) {
            let first = offset.saturating_sub(tol);
            let last = offset.saturating_add(tol);
            let mut sum = 0u64;
            for (lo, hi, row_end) in windows.iter_mut().flatten() {
                while *lo < *row_end && bin_vec[*lo].0.1 < first {
                    *lo += 1;
                }
                while *hi < *row_end && bin_vec[*hi].0.1 <= last {
                    *hi += 1;
                }
                sum += prefix[*hi] - prefix[*lo];
            }
            let neigh = sum.min(u64::from(u32::MAX)) as u32;
            consolidated.push(neigh);
            if neigh > peak_votes {
                peak_votes = neigh;
                peak_idx = i;
            }
        }
    }
    (peak_votes, peak_idx)
}

/// Reported offset for the Panako peak at `bin_vec[peak_idx]`: the
/// [`mode_offset`] of its consolidation neighbourhood (±1 scale bin,
/// ±`tol` frames), with votes at one offset summed across scale bins.
pub(crate) fn panako_peak_offset(
    bin_vec: &[((u32, i64), u32)],
    peak_idx: usize,
    tol: i64,
    scratch: &mut HoughScratch,
) -> i64 {
    let ((s_bin, off_key), _) = bin_vec[peak_idx];
    let (lo, hi) = (off_key.saturating_sub(tol), off_key.saturating_add(tol));
    let by_offset = &mut scratch.by_offset;
    by_offset.clear();
    for &((s, o), v) in bin_vec {
        if s.abs_diff(s_bin) <= 1 && (lo..=hi).contains(&o) {
            by_offset.push((o, v));
        }
    }
    by_offset.sort_unstable_by_key(|&(o, _)| o);
    let mut merged = 0usize;
    for i in 0..by_offset.len() {
        if merged > 0 && by_offset[merged - 1].0 == by_offset[i].0 {
            by_offset[merged - 1].1 += by_offset[i].1;
        } else {
            by_offset[merged] = by_offset[i];
            merged += 1;
        }
    }
    by_offset.truncate(merged);
    mode_offset(by_offset.iter().copied()).unwrap_or(off_key)
}

/// Run-length count a key-sorted vote list into `(key, votes)` bins, in key
/// order. Equal to collecting a `key → count` map and sorting its entries,
/// without the map.
pub(crate) fn count_sorted<K: Copy + PartialEq>(sorted: &[K], out: &mut Vec<(K, u32)>) {
    out.clear();
    let runs = sorted.chunk_by(|a, b| a == b);
    out.extend(runs.map(|run| (run[0], run.len() as u32)));
}

/// `(scale_bin, start, end)` row bounds for a `bin_vec` sorted by
/// `(scale_bin, offset)`.
fn panako_scale_rows_into(bin_vec: &[((u32, i64), u32)], rows: &mut Vec<(u32, usize, usize)>) {
    rows.clear();
    let mut i = 0usize;
    while i < bin_vec.len() {
        let s = bin_vec[i].0.0;
        let start = i;
        while i < bin_vec.len() && bin_vec[i].0.0 == s {
            i += 1;
        }
        rows.push((s, start, i));
    }
}

fn panako_vote_prefix_into(bins: &[((u32, i64), u32)], prefix: &mut Vec<u64>) {
    prefix.clear();
    prefix.reserve(bins.len() + 1);
    prefix.push(0);
    let mut total = 0u64;
    for &(_, votes) in bins {
        total += u64::from(votes);
        prefix.push(total);
    }
}

/// Naive O(B²) Panako neighbourhood oracle for regression tests.
#[cfg(test)]
pub(crate) fn panako_neighborhood_sum_naive(
    bin_vec: &[((u32, i64), u32)],
    center_i: usize,
    tol: i64,
) -> u32 {
    let (s_bin, off_key) = bin_vec[center_i].0;
    let mut sum = 0u32;
    for &((ns, no), v) in bin_vec.iter() {
        if ns.abs_diff(s_bin) <= 1 && (no - off_key).abs() <= tol {
            sum += v;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Four at a time, and it is still what the formulas say.
    #[test]
    fn votes_are_where_the_spans_put_them() {
        let cfg = crate::matching::PanakoMatchConfig::default();
        let grid = ScaleGrid::new(&cfg);
        let mut x: u32 = 0xBEEF;
        let mut next = |n: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            f64::from(x % n)
        };
        let mut n_votes = 0;
        for _ in 0..20_000 {
            let hits: [[f64; 4]; 4] =
                core::array::from_fn(|_| [next(641) - 320.0, next(90), next(1 << 20), next(90)]);
            let spans = Spans(core::array::from_fn(|what| hits.map(|hit| hit[what])));
            let cells = grid.vote(&spans);
            for (i, [from_middle, query_span, anchor, ref_span]) in hits.into_iter().enumerate() {
                let s = ref_span / query_span;
                let slack = grid.per_bin / 2.0;
                let in_grid = (grid.min - slack..=grid.max + slack).contains(&s);
                let votes = query_span > 0.0 && ref_span > 0.0 && in_grid;
                assert_eq!(cells.votes[i], votes, "{:?}", hits[i]);
                if votes {
                    n_votes += 1;
                    let offset = libm::rint(anchor - s * from_middle) as i64;
                    assert_eq!(cells.offsets[i], offset, "{:?}", hits[i]);
                    let centre = grid.centre(cells.bins[i]);
                    assert!((s - centre).abs() <= grid.per_bin * 1.001, "{:?}", hits[i]);
                }
            }
        }
        assert!(n_votes > 5_000);
    }

    /// Whether `needed` of the sorted `offsets` lie in one window.
    fn has_full_window(offsets: &[i64], needed: u32, tol: i64) -> bool {
        offsets
            .windows(needed as usize)
            .any(|w| w[w.len() - 1] - w[0] <= 2 * tol)
    }

    /// Enough offsets in one window are always noticed, wherever the window
    /// lies against the buckets, and all of them kept. Of the rest, most are
    /// turned away.
    #[test]
    fn crowding_never_misses_a_full_window() {
        let mut x: u32 = 0x5EED;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut crowding = Crowding::default();
        let (mut turned_away, mut full, mut empty, mut kept_all) = (0, 0, 0, 0);
        for round in 0..6_000 {
            let tol = i64::from(next() % 6);
            let needed = 2 + next() % if round % 8 == 0 { 400 } else { 20 };
            let mut offsets: Vec<i64> = (0..50)
                .map(|_| i64::from(next() % 90_000) - 40_000)
                .collect();
            if round % 2 == 0 {
                let at = i64::from(next() % 90_000) - 40_000;
                for _ in 0..needed - next() % 2 {
                    offsets.push(at + i64::from(next()) % (2 * tol + 1));
                }
            }
            let reaches = crowding.reaches(needed, tol, offsets.iter().copied());
            let mut kept = offsets.clone();
            crowding.keep(&mut kept, needed, tol, |&offset| offset);
            assert_eq!(kept.is_empty(), !reaches);
            let mut rest = offsets.iter();
            assert!(kept.iter().all(|k| rest.any(|o| o == k)), "out of order");
            kept_all += usize::from(kept.len() == offsets.len());

            offsets.sort_unstable();
            kept.sort_unstable();
            if has_full_window(&offsets, needed, tol) {
                assert!(reaches, "round {round}");
                assert!(has_full_window(&kept, needed, tol), "round {round}");
                full += 1;
            } else {
                empty += 1;
                turned_away += usize::from(!reaches);
            }
        }
        assert!(
            full > 1_500 && turned_away * 10 > empty * 7,
            "{full}, {turned_away} of {empty}"
        );
        assert!(kept_all < 60, "{kept_all}");
    }

    #[test]
    fn moments_are_counted_in_any_order() {
        let count = |frames: &[u32]| {
            let mut n = 0;
            for least in 0..9 {
                let mut moments = MomentCount::default();
                frames.iter().for_each(|&frame| moments.add(frame));
                let enough = moments.cover(least, || frames.to_vec());
                assert_eq!(
                    enough,
                    cover_moments(&mut frames.to_vec(), least),
                    "{frames:?}"
                );
                assert!(!enough || least == 0 || n == least - 1, "{frames:?}");
                n = if enough { least } else { n };
            }
            n
        };
        assert_eq!(count(&[]), 0);
        assert_eq!(count(&[0, 3, 15]), 1);
        assert_eq!(count(&[0, 16, 33, 50, 900]), 5);
        assert_eq!(count(&[900, 16, 901, 17, 16]), 2);
        assert_eq!(count(&[40, 0, 40]), 2);
        assert_eq!(count(&[0, 0, u32::MAX]), 2);
        // Close together is one moment wherever it lies, and a quarter second
        // apart is two.
        for frame in 1_000..1_040 {
            assert_eq!(count(&[frame, frame + 1, frame + 8]), 1, "{frame}");
            assert_eq!(count(&[frame, frame + 16]), 2, "{frame}");
        }
        // Pairs across the cuts of the first division: half as many moments.
        let pairs: Vec<u32> = (1..=6).flat_map(|i| [i * 32 - 1, i * 32]).collect();
        assert_eq!(count(&pairs), 6);
    }

    #[test]
    fn votes_needed_never_asks_for_more_than_the_score_check_does() {
        for q in [1_usize, 3, 7, 66, 1_000, 3_501, 72_000] {
            for min_score in [0.0_f32, 0.01, 0.1, 0.15, 1.0 / 3.0, 0.5, 0.999, 1.0] {
                let needed = votes_needed(0, min_score, q);
                for votes in needed.saturating_sub(3)..needed {
                    let score = crate::matching::clamp_score(votes as f32 / q as f32);
                    assert!(score < min_score, "{votes} of {q} reach {min_score}");
                }
            }
        }
        assert_eq!(votes_needed(5, 0.15, 10), 5);
        assert_eq!(votes_needed(5, 0.15, 100), 15);
        assert_eq!(votes_needed(5, -1.0, 100), 5);
        assert_eq!(votes_needed(5, f32::NAN, 100), 5);
    }

    /// Only `WangIndex::query` clamped its vote list; the other two grew
    /// theirs with plain `push`, which doubles a list filling up just under
    /// the cap to nearly twice it. All three now go through `push_capped`.
    #[test]
    fn push_capped_never_reserves_past_the_cap() {
        for cap in [1_usize, 3, 4, 5, 100, 1_000] {
            let mut votes: Vec<u64> = Vec::new();
            let mut accepted = 0;
            for vote in 0..cap as u64 + 10 {
                accepted += usize::from(push_capped(&mut votes, vote, cap));
                assert!(votes.capacity() <= cap, "cap {cap}: {}", votes.capacity());
            }
            assert_eq!(accepted, cap);
            assert!(votes.iter().copied().eq(0..cap as u64));
        }

        // A pre-sized list that fills up just under the cap.
        let mut votes: Vec<u64> = Vec::with_capacity(90);
        for vote in 0..200 {
            push_capped(&mut votes, vote, 100);
        }
        assert_eq!(votes.len(), 100);
        assert!(votes.capacity() <= 100, "{}", votes.capacity());
    }

    #[test]
    fn panako_neighborhood_efficient_matches_naive() {
        let bins = vec![
            ((0u32, -10i64), 1u32),
            ((0, 0), 3),
            ((0, 10), 1),
            ((1, -5), 2),
            ((1, 0), 3),
            ((1, 5), 1),
            ((2, 0), 2),
        ];
        let mut scratch = HoughScratch::default();
        let (peak, peak_idx) = panako_hough_peak(&bins, 1, &mut scratch);
        for i in 0..bins.len() {
            assert_eq!(
                scratch.consolidated[i],
                panako_neighborhood_sum_naive(&bins, i, 1),
                "mismatch at center index {i}"
            );
        }
        assert_eq!(peak, scratch.consolidated[peak_idx]);
        assert_eq!(peak, *scratch.consolidated.iter().max().unwrap());
    }

    /// The cursor sweep must give every bin the sum the naive scan over all
    /// bins gives it, and report the first bin holding the largest one.
    #[test]
    fn panako_hough_sweep_matches_the_naive_scan_on_random_accumulators() {
        let mut rng = crate::matching::XorShift(0x5EED);
        let mut scratch = HoughScratch::default();
        for case in 0..300 {
            // Scale rows with gaps (so some bins have one neighbour row or
            // none) over an offset range narrow enough for windows to
            // overlap and wide enough for them to run off both ends.
            let scale_rows = [3, 8, 24][case % 3];
            let mut bins: Vec<((u32, i64), u32)> = Vec::new();
            for s in 0..scale_rows {
                if rng.next().is_multiple_of(4) {
                    continue;
                }
                for offset in -40_i64..=40 {
                    let votes = rng.next() % 9;
                    if votes > 5 {
                        bins.push(((s, offset), votes - 5));
                    }
                }
            }
            if case % 7 == 0 {
                bins.truncate(1);
            }
            for tol in [0_i64, 1, 3, 17, 1_000] {
                let (peak, peak_idx) = panako_hough_peak(&bins, tol, &mut scratch);
                let naive: Vec<u32> = (0..bins.len())
                    .map(|i| panako_neighborhood_sum_naive(&bins, i, tol))
                    .collect();
                assert_eq!(scratch.consolidated, naive, "case {case}, tol {tol}");
                let want_peak = naive.iter().copied().max().unwrap_or(0);
                let want_idx = naive.iter().position(|&v| v == want_peak).unwrap_or(0);
                assert_eq!(
                    (peak, peak_idx),
                    (want_peak, want_idx),
                    "case {case}, tol {tol}"
                );
            }
        }
    }

    #[test]
    fn mode_offset_resists_background_votes_and_splits_ties() {
        // Lone spike with a background vote two frames below: the plateau
        // collapses to δ* − 1, the mode does not.
        assert_eq!(mode_offset([(998, 1), (1000, 40)].into_iter()), Some(1000));
        // Even split: the mean of the tied offsets.
        assert_eq!(mode_offset([(0, 3), (2, 3)].into_iter()), Some(1));
        // Half-way between two integers: the lower one.
        assert_eq!(mode_offset([(999, 20), (1000, 20)].into_iter()), Some(999));
        assert_eq!(mode_offset([(-3, 5), (-2, 5)].into_iter()), Some(-3));
        assert_eq!(mode_offset([(-3, 0)].into_iter()), None);
        assert_eq!(dense_mode_offset(&[0, 1, 0, 40, 0], 0, 9), Some(3));
    }

    #[test]
    fn sparse_wang_jitter_peak_at_unoccupied_center() {
        let bins = vec![(0i64, 3u32), (2, 3)];
        let (peak, center, mode, _) = sparse_wang_box_peak(&bins, 1, -10, 10);
        assert_eq!(peak, 6);
        assert_eq!(center, 1);
        assert_eq!(mode, 1, "an even split reports the midpoint");
    }

    #[test]
    fn sparse_peak_searches_past_lower_local_maximum() {
        assert_eq!(
            sparse_wang_box_peak(&[(0, 1), (10, 9)], 0, -5, 20),
            (9, 10, 10, 10)
        );
    }

    #[test]
    fn sparse_peak_negative_plateau_rounds_like_dense_indices() {
        assert_eq!(sparse_wang_box_peak(&[(-4, 3)], 1, -4, 10), (3, -4, -4, 6));
    }

    #[test]
    fn sparse_peak_large_span_does_not_materialize_empty_frames() {
        assert_eq!(
            sparse_wang_box_peak(&[(4_000_000_000, 9)], 1, -4_000_000_000, 4_000_000_001),
            (9, 4_000_000_000, 4_000_000_000, 27)
        );
    }

    #[test]
    fn sparse_peak_matches_dense_randomized_oracle() {
        let mut rng = crate::matching::XorShift(17);
        for _ in 0..200 {
            let bins: Vec<_> = (-20i64..=20)
                .filter_map(|d| {
                    let c = rng.next() % 7;
                    (c > 3).then_some((d, c))
                })
                .collect();
            for tol in [0i64, 1, 4, 100] {
                let dense: Vec<u32> = (-20i64..=20)
                    .map(|x| {
                        bins.iter()
                            .filter(|(d, _)| (x - d).abs() <= tol)
                            .map(|(_, c)| c)
                            .sum()
                    })
                    .collect();
                let peak = *dense.iter().max().unwrap();
                let start = dense.iter().position(|&v| v == peak).unwrap();
                let end = start + dense[start..].iter().take_while(|&&v| v == peak).count() - 1;
                let center = -20 + ((start + end) / 2) as i64;
                let (lo, hi) = (-20 + start as i64 - tol, -20 + end as i64 + tol);
                let in_window: Vec<_> =
                    bins.iter().filter(|(d, _)| (lo..=hi).contains(d)).collect();
                let top = in_window.iter().map(|(_, c)| *c).max().unwrap();
                let tied: Vec<f64> = in_window
                    .iter()
                    .filter(|(_, c)| *c == top)
                    .map(|(d, _)| *d as f64)
                    .collect();
                let mean = tied.iter().sum::<f64>() / tied.len() as f64;
                let mode = (mean - 0.5).ceil() as i64;
                let expected = (
                    peak,
                    center,
                    mode,
                    dense.iter().map(|&v| u64::from(v)).sum(),
                );
                assert_eq!(sparse_wang_box_peak(&bins, tol, -20, 20), expected);
                assert_eq!(dense_wang_consolidated_sum(&bins, tol, -20, 20), expected.3);
            }
        }
    }
}
