//! Lines up a Panako query with one reference, given the hashes they share.
//!
//! [`PanakoMatcher`](super::PanakoMatcher) and
//! [`PanakoIndex`](super::PanakoIndex) both do it here, so the same evidence
//! gets the same answer from either.
//!
//! Played at another speed, a recording lines up along `t_ref = s·t_query + b`.
//! Each shared hash gives an estimate of `s` from its own time span, good to a
//! few percent, and a point the line goes through. Two steps find the line:
//!
//! 1. **Vote.** The query is cut into windows of about ten seconds, and every
//!    shared hash votes for `(s, reference time at the middle of its window)`.
//!    An error in `s` moves that time in proportion to the distance from the
//!    middle, so it stays within a few frames however long the query is.
//! 2. **Fit.** A least-squares line through the hashes near the winning cell
//!    fixes `s` far better than any one hash, which brings hashes further away
//!    into reach. A few rounds of that take in the whole query.

use alloc::vec::Vec;

use wide::f64x4;

use super::consolidate::{
    Crowding, HoughScratch, MomentCount, ScaleGrid, Spans, count_sorted, panako_hough_peak,
    panako_peak_offset, votes_needed,
};
use super::{MatchResult, PanakoMatchConfig, TimeOffset, below_threshold, clamp_score};
use crate::classical::PanakoHash;

/// A query hash found in the reference. The order is that of the query, which
/// [`Aligner::align`] needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Hit {
    /// Index of the hash in the query.
    pub(crate) query: u32,
    /// Anchor and far-target frame of the hash in the reference.
    pub(crate) reference: (u32, u32),
}

/// A query hash, as far as its votes depend on it.
#[derive(Clone, Copy, Debug)]
struct Voter {
    anchor: u32,
    /// Frames to the far target.
    span: f64,
    window: u32,
    /// Frames from the middle of that window, which scales turn around.
    from_middle: f64,
}

/// `t_ref = scale · t_query + offset`, both times from the peak of the vote.
#[derive(Clone, Copy, Debug)]
struct Line {
    scale: f64,
    offset: f64,
}

impl Line {
    /// How far four points lie above the line, in reference frames.
    #[inline]
    fn above(self, (x, y): (f64x4, f64x4)) -> f64x4 {
        y - (f64x4::splat(self.scale) * x + f64x4::splat(self.offset))
    }
}

/// A hit, as far as a line is concerned: the anchor frames in the query and in
/// the reference.
#[derive(Clone, Copy, Debug, Default)]
struct Point {
    /// Index of the hash in the query.
    query: u32,
    at: u32,
    reference: u32,
}

/// How well a line fits the hits.
#[derive(Clone, Copy, Debug)]
struct Support {
    /// Hits on the line.
    votes: u32,
    /// Query hashes with a hit on the line.
    hashes: u32,
    /// `votes` over one more than the hits a parallel line has on average.
    prominence: f32,
    /// Different moments of the query with a hit on the line.
    enough_moments: bool,
}

/// Frames in a voting window, at most: ten seconds and a bit.
const WINDOW_FRAMES: u64 = 640;

/// One query and the buffers for lining it up with reference after reference.
pub(crate) struct Aligner<'q> {
    query: &'q [PanakoHash],
    cfg: &'q PanakoMatchConfig,
    grid: ScaleGrid,
    /// Earliest anchor of the query.
    start: u32,
    window_len: u32,
    last_window: u32,
    /// Scale keys from one window to the next. Three more than there are scale
    /// bins, so the neighbourhoods of two windows never touch.
    keys_per_window: u32,
    points: Vec<Point>,
    /// Query and reference frames of the points, four at a time.
    quads: Vec<(f64x4, f64x4)>,
    votes: Vec<(u32, i64)>,
    crowding: Crowding,
    bins: Vec<((u32, i64), u32)>,
    scratch: HoughScratch,
}

impl<'q> Aligner<'q> {
    /// `cfg` must be normalized (see `panako::normalize_config`).
    pub(crate) fn new(query: &'q [PanakoHash], cfg: &'q PanakoMatchConfig) -> Self {
        let anchors = || query.iter().map(|h| h.t_anchor);
        let start = anchors().min().unwrap_or(0);
        let span = u64::from(anchors().max().unwrap_or(0) - start) + 1;
        let keys_per_window = cfg.scale_bins.saturating_add(3);
        // As many windows as there are keys for; only absurd frame numbers or
        // grids meet that limit, and get longer windows.
        let windows = span
            .div_ceil(WINDOW_FRAMES)
            .min(u64::from(u32::MAX / keys_per_window));
        Self {
            query,
            cfg,
            grid: ScaleGrid::new(cfg),
            start,
            window_len: u32::try_from(span.div_ceil(windows)).unwrap_or(u32::MAX),
            last_window: windows as u32 - 1,
            keys_per_window,
            points: Vec::new(),
            quads: Vec::new(),
            votes: Vec::new(),
            crowding: Crowding::default(),
            bins: Vec::new(),
            scratch: HoughScratch::default(),
        }
    }

    /// The frame scales in `window` turn around.
    fn middle(&self, window: u32) -> i64 {
        i64::from(self.start)
            + i64::from(window) * i64::from(self.window_len)
            + i64::from(self.window_len / 2)
    }

    /// What the hits of the query hash at index `query` have in common.
    #[inline]
    fn voter(&self, query: u32) -> Voter {
        let hash = &self.query[query as usize];
        let since_start = hash.t_anchor - self.start;
        // A division takes time, and most queries are one window long.
        let window = if since_start < self.window_len {
            0
        } else {
            // A window of 2³² frames, all there are, is one short.
            (since_start / self.window_len).min(self.last_window)
        };
        // `PanakoHash` documents `t_anchor < t_c`, but its fields are `pub` and
        // the type is `Pod`, so a malformed triplet can be built in safe Rust and
        // arrives verbatim through `from_bytes`. An empty span does not vote.
        Voter {
            anchor: hash.t_anchor,
            span: f64::from(hash.t_c.saturating_sub(hash.t_anchor)),
            window,
            from_middle: (i64::from(hash.t_anchor) - self.middle(window)) as f64,
        }
    }

    /// Line the query up with the reference that `hits` come from, in order.
    /// `n_looked_up` of the query's hashes were looked for. `None` if it is no
    /// match, or one that scores less than `to_beat`.
    pub(crate) fn align(
        &mut self,
        hits: &[Hit],
        n_looked_up: usize,
        frames_per_sec: f32,
        to_beat: f32,
    ) -> Option<MatchResult> {
        let cfg = self.cfg;
        let tol = i64::from(cfg.offset_tolerance_frames);
        let score = |hashes: u32| clamp_score(hashes as f32 / n_looked_up.max(1) as f32);

        if to_beat > 0.0 {
            // At best every query hash that was found is on the line.
            let found = hits.chunk_by(|a, b| a.query == b.query).count();
            if score(found as u32) < to_beat {
                return None;
            }
        }

        // Hits whose spans give no scale in the grid are out for good: the next
        // one takes their place, and there is room for one after the last.
        self.points.resize(hits.len() + 1, Point::default());
        self.votes.resize(hits.len() + 1, (0, 0));
        let mut n = 0;
        let (fours, rest) = hits.as_chunks::<4>();
        // Filled up with hits that have empty spans.
        let mut last = [Hit::default(); 4];
        last[..rest.len()].copy_from_slice(rest);
        fours.iter().chain([&last]).for_each(|four| {
            let voters = four.map(|hit| self.voter(hit.query));
            let mut spans = Spans::default();
            for (i, (hit, voter)) in four.iter().zip(&voters).enumerate() {
                let (anchor, far) = hit.reference;
                spans.0[0][i] = voter.from_middle;
                spans.0[1][i] = voter.span;
                spans.0[2][i] = f64::from(anchor);
                spans.0[3][i] = f64::from(far.saturating_sub(anchor));
            }
            let cells = self.grid.vote(&spans);
            for (i, (hit, voter)) in four.iter().zip(&voters).enumerate() {
                self.points[n] = Point {
                    query: hit.query,
                    at: voter.anchor,
                    reference: hit.reference.0,
                };
                let key = voter.window * self.keys_per_window + cells.bins[i];
                self.votes[n] = (key, cells.offsets[i]);
                n += usize::from(cells.votes[i]);
            }
        });
        self.points.truncate(n);
        self.votes.truncate(n);
        // `min_score` bounds the hits of all windows together, `min_votes` those
        // of one. Most unrelated references go no further than this.
        let needed = votes_needed(cfg.min_votes, cfg.min_score, n_looked_up);
        if self.points.len() < needed as usize {
            return None;
        }
        self.crowding
            .keep(&mut self.votes, cfg.min_votes, tol, |&(_, offset)| offset);
        if self.votes.is_empty() {
            return None;
        }
        // As one number, which takes no branch to compare: the same order.
        self.votes.sort_unstable_by_key(|&(key, offset)| {
            (u128::from(key) << 64) | u128::from(offset.cast_unsigned() ^ (1 << 63))
        });
        count_sorted(&self.votes, &mut self.bins);

        // Consolidated over the neighbouring cells, so that a peak spread over
        // several of them by jitter is not understated.
        let (peak_votes, peak) = panako_hough_peak(&self.bins, tol, &mut self.scratch);
        if peak_votes == 0 || peak_votes < cfg.min_votes {
            return None;
        }

        let (key, _) = self.bins[peak].0;
        let coarse = Line {
            scale: self.grid.centre(key % self.keys_per_window),
            offset: 0.0,
        };
        let peak_at = self.middle(key / self.keys_per_window) as f64;
        let peak_reference = panako_peak_offset(&self.bins, peak, tol, &mut self.scratch) as f64;
        // From the peak the frames are small whole numbers, which keeps the sums
        // of the fit exact. No line is near a NaN, which fills up the last four.
        self.quads.clear();
        self.quads.extend(self.points.chunks(4).map(|four| {
            let (mut x, mut y) = ([f64::NAN; 4], [f64::NAN; 4]);
            for (lane, point) in four.iter().enumerate() {
                x[lane] = f64::from(point.at) - peak_at;
                y[lane] = f64::from(point.reference) - peak_reference;
            }
            (f64x4::from(x), f64x4::from(y))
        }));
        // A shared hash is on the line within the consolidation window and one
        // frame for the rounding of the two anchor times.
        let on_line = tol as f64 + 1.0;
        let line = self.fit(coarse, on_line);
        let support = self.support(line, on_line);
        let score = score(support.hashes);
        if support.votes == 0
            || support.votes < cfg.min_votes
            || below_threshold(score, cfg.min_score)
            || below_threshold(support.prominence, cfg.min_prominence)
            || !support.enough_moments
        {
            return None;
        }
        let at_zero = peak_reference + line.offset - line.scale * peak_at;
        Some(MatchResult {
            is_match: true,
            score,
            votes: support.votes,
            prominence: support.prominence,
            offset: TimeOffset::from_frames(libm::round(at_zero) as i64, frames_per_sec),
            // Reported the other way up: query duration / reference duration.
            // The clamp is wider than the default search grid.
            time_scale: (1.0 / line.scale).clamp(0.5, 2.0) as f32,
        })
    }

    /// Improve `line` by least squares over the hits near it: four frames
    /// further away than `on_line` at first, and then ever closer.
    fn fit(&self, mut line: Line, on_line: f64) -> Line {
        for further in [4.0, 1.0, 0.0] {
            let reach = f64x4::splat(on_line + further);
            let mut sums = [f64x4::ZERO; 5];
            for &(x, y) in &self.quads {
                // All bits set for a point within reach, none for the others. A
                // branch would be guessed wrong for many of them.
                let near = line.above((x, y)).abs().simd_le(reach);
                for (sum, term) in sums.iter_mut().zip([f64x4::ONE, x, y, x * x, x * y]) {
                    *sum += near & term;
                }
            }
            let [n, sum_x, sum_y, sum_xx, sum_xy] =
                sums.map(|sum| sum.to_array().iter().sum::<f64>());
            let spread = n * sum_xx - sum_x * sum_x;
            if n < 3.0 || spread <= 0.0 {
                break;
            }
            let scale = (n * sum_xy - sum_x * sum_y) / spread;
            if !self.grid.contains(scale) {
                break;
            }
            line.offset = (sum_y - scale * sum_x) / n;
            line.scale = scale;
        }
        line
    }

    /// What speaks for `line`.
    fn support(&self, line: Line, on_line: f64) -> Support {
        let (mut votes, mut hashes, mut last) = (0, 0, None);
        let (mut least, mut most) = (f64x4::ZERO, f64x4::ZERO);
        let mut moments = MomentCount::default();
        for (four, &quad) in self.points.chunks(4).zip(&self.quads) {
            let above = line.above(quad);
            least = least.min(above);
            most = most.max(above);
            let near = above.abs().simd_le(f64x4::splat(on_line)).to_bitmask();
            votes += near.count_ones();
            for (lane, point) in four.iter().enumerate() {
                if near >> lane & 1 != 0 && last != Some(point.query) {
                    hashes += 1;
                    last = Some(point.query);
                    moments.add(point.at);
                }
            }
        }
        let least = least.to_array().into_iter().fold(0.0, f64::min);
        let most = most.to_array().into_iter().fold(0.0, f64::max);
        // Against the hits a parallel line has on average.
        let width = 2.0 * on_line + 1.0;
        let others = (self.points.len() - votes as usize) as f64;
        let background = others * width / (most - least + 1.0).max(width);
        Support {
            votes,
            hashes,
            prominence: (f64::from(votes) / (background + 1.0)) as f32,
            enough_moments: moments.cover(self.cfg.min_moments, || {
                let above = self
                    .quads
                    .iter()
                    .flat_map(|&quad| line.above(quad).to_array());
                let on_line = self
                    .points
                    .iter()
                    .zip(above)
                    .filter(|(_, above)| above.abs() <= on_line);
                on_line.map(|(point, _)| point.at).collect()
            }),
        }
    }
}
