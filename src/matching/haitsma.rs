//! Haitsma–Kalker matcher — BER sliding window + sub-fingerprint LUT.
//!
//! Haitsma is a dense per-frame 32-bit code; matching looks for the alignment
//! whose **bit error rate (BER)** lies furthest below the 0.5 of chance, in
//! standard deviations: a rate means more the more frames it is taken over.
//! Frames that are silent on both sides are left out, so that two clips padded
//! with zeros do not match on the padding.
//!
//! # Two tiers
//!
//! **Exact BER** — slide query over reference at every offset `δ`,
//! compute Hamming via hardware `POPCNT`, checking a rate-normalised
//! early-abort bound every 64 frames once a good candidate exists.
//!
//! **Sub-fingerprint LUT** — when `reference.len() > 512`, build a
//! sorted `(u32, pos)` table over reference frames. Haitsma's key
//! property: when `BER < ~0.35`, at least one query frame is bit-exact,
//! so probe each query frame's exact `u32` (plus optional 1–2 bit-flip
//! probes) → candidate offsets → run exact BER verification only there.
//! Turns `O(Q·R)` into `O(Q + candidates·overlap)`.
//!
//! # Low-information guard
//!
//! Digital silence, a steady tone or a short repeating pattern is bit-identical
//! to itself at many alignments, so a BER near zero on such a region proves
//! nothing. A fingerprint — and the region an alignment covers — must hold at
//! least four distinct frames and four varying bit positions, otherwise the
//! result is [`MatchResult::NONE`](crate::matching::MatchResult::NONE). Runs
//! shorter than 32 frames are not checked. This is a screen for degenerate
//! input, not a measure of how distinctive a recording is.
//!
//! # Performance
//!
//! - Exact: `O(Q·R)` popcounts with aggressive early-abort.
//! - LUT: `O(Q + candidates·overlap)` — sub-millisecond for song-length, and
//!   at most 8,192 candidates, which two long recordings with silence or other
//!   repeated frames in both can have.
//! - Memory: transient sorted LUT of `r_len` `(frame, position)` pairs
//!   (8 bytes each) plus a `q_len + r_len`-bit seen-offset set.

extern crate alloc;

use alloc::vec::Vec;

use crate::classical::HaitsmaFingerprint;
use crate::matching::maps::KeyFilter;
use crate::matching::{MatchResult, Matcher, TimeOffset, clamp_score, frames_per_sec_compatible};

/// Hamming distance over `overlap` frames at offset `delta`.
///
/// Returns `u64::MAX` if the cumulative Hamming exceeds `best_sofar`
/// (early-abort). The caller initialises `best_sofar` to `u64::MAX`
/// when no bound exists.
///
/// `delta = t_reference − t_query`, so `delta ≥ 0` means query
/// starts after reference (query[0] ↔ ref[delta]).
#[inline]
pub(crate) fn hamming_at_offset(
    query: &[u32],
    reference: &[u32],
    delta: i64,
    overlap: usize,
    best_sofar: u64,
) -> u64 {
    let q_start = if delta >= 0 {
        0usize
    } else {
        (-delta) as usize
    };
    let r_start = if delta >= 0 { delta as usize } else { 0usize };

    let q_slice = &query[q_start..q_start + overlap];
    let r_slice = &reference[r_start..r_start + overlap];

    // Process in chunks of 64 frames without a per-element early-abort.
    // This allows LLVM to auto-vectorize the XOR + POPCNT into SIMD
    // instructions (on x86: vpxor + vpopcntd or scalar popcnt unrolled).
    // The early-abort check every 64 frames retains the short-circuit
    // benefit while amortizing the branch cost.
    let mut hamming: u64 = 0;
    let mut q_iter = q_slice.chunks_exact(64);
    let mut r_iter = r_slice.chunks_exact(64);
    for (q_chunk, r_chunk) in q_iter.by_ref().zip(r_iter.by_ref()) {
        let mut block_sum: u64 = 0;
        for (qa, ra) in q_chunk.iter().zip(r_chunk.iter()) {
            block_sum += (qa ^ ra).count_ones() as u64;
        }
        hamming += block_sum;
        if hamming > best_sofar {
            return u64::MAX;
        }
    }
    // Scalar tail (< 64 remaining frames).
    for (qa, ra) in q_iter.remainder().iter().zip(r_iter.remainder().iter()) {
        hamming += (qa ^ ra).count_ones() as u64;
    }
    if hamming > best_sofar {
        return u64::MAX;
    }
    hamming
}

/// Overlap length (in frames) at a given `delta`.
#[inline]
pub(crate) fn overlap_at(q_len: usize, r_len: usize, delta: i64) -> usize {
    if delta >= 0 {
        q_len.min(r_len.saturating_sub(delta as usize))
    } else {
        let d_abs = (-delta) as usize;
        q_len.saturating_sub(d_abs).min(r_len)
    }
}

/// Shortest frame run the low-information check applies to. Below this there
/// is too little evidence to call a region uninformative, so short overlaps
/// (reachable only through an explicitly small `min_overlap_frames`) keep
/// their historical behaviour.
const INFORMATIVE_MIN_FRAMES: usize = 32;
/// Distinct 32-bit frames a region needs to carry any information.
const INFORMATIVE_DISTINCT_FRAMES: usize = 4;
/// Bit positions that must vary somewhere in a region.
const INFORMATIVE_VARYING_BITS: u32 = 4;

/// `true` when `frames` holds enough variation to be evidence of identity.
///
/// Digital silence, a steady tone, or a short repeating pattern all produce
/// a handful of distinct frames. Two such regions are bit-identical at many
/// alignments, so their BER of ~0 proves nothing: without this check a clip
/// of silence matched itself (and any other silence) with score 1.0.
///
/// A region is informative when it has at least four distinct frames and at
/// least four bit positions that are not constant across it. Runs shorter
/// than 32 frames are always accepted (see [`INFORMATIVE_MIN_FRAMES`]).
/// The scan stops as soon as both conditions hold, so real audio costs a few
/// frames; only genuinely uninformative regions are read to the end.
#[inline]
pub(crate) fn informative_frames(frames: &[u32]) -> bool {
    if frames.len() < INFORMATIVE_MIN_FRAMES {
        return true;
    }
    let mut seen = [0u32; INFORMATIVE_DISTINCT_FRAMES];
    let mut distinct = 0usize;
    let mut any = 0u32;
    let mut all = u32::MAX;
    for &frame in frames {
        any |= frame;
        all &= frame;
        if distinct < INFORMATIVE_DISTINCT_FRAMES && !seen[..distinct].contains(&frame) {
            seen[distinct] = frame;
            distinct += 1;
        }
        if distinct == INFORMATIVE_DISTINCT_FRAMES
            && (any ^ all).count_ones() >= INFORMATIVE_VARYING_BITS
        {
            return true;
        }
    }
    false
}

/// [`informative_frames`] for both sides of the `overlap` frames aligned at
/// `delta` (`delta = t_reference − t_query`, as in [`hamming_at_offset`]).
#[inline]
pub(crate) fn informative_overlap(
    query: &[u32],
    reference: &[u32],
    delta: i64,
    overlap: usize,
) -> bool {
    let q_start = if delta >= 0 { 0 } else { (-delta) as usize };
    let r_start = if delta >= 0 { delta as usize } else { 0 };
    informative_frames(&query[q_start..q_start + overlap])
        && informative_frames(&reference[r_start..r_start + overlap])
}

/// Bit pairs of `overlap` frames.
#[inline]
fn bits(overlap: usize) -> f64 {
    overlap as f64 * 32.0
}

/// Standard deviation of the bit error rate of `overlap` frames lined up at
/// random, around its mean of 0.5.
///
/// It would be `0.5 / √bits` if the bits were independent. Neighbouring frames
/// share most of their audio, and Haitsma and Kalker measured three times that.
#[inline]
pub(crate) fn chance_deviation(overlap: usize) -> f64 {
    1.5 / libm::sqrt(bits(overlap))
}

/// Frames that are zero on both sides of the `overlap` aligned at `delta`.
/// Digital silence gives zero frames, and two silences agree about nothing.
fn silent_on_both_sides(query: &[u32], reference: &[u32], delta: i64, overlap: usize) -> usize {
    let q_start = delta.min(0).unsigned_abs() as usize;
    let r_start = delta.max(0) as usize;
    let query = &query[q_start..q_start + overlap];
    let reference = &reference[r_start..r_start + overlap];
    query
        .iter()
        .zip(reference)
        .map(|(&q, &r)| usize::from(q | r == 0))
        .sum()
}

/// Running best alignment across candidate offsets, compared by how far the
/// bit error rate (hamming ÷ overlap-bits) lies below what chance gives.
///
/// Short overlaps vary more, so among thousands of offsets one of them has a
/// low rate by luck. Measured in standard deviations a longer alignment with
/// the same rate, or a slightly worse one, wins.
///
/// The early-abort bound follows from the incumbent: at a given overlap there is
/// a highest bit count that still beats it, and a candidate over that is
/// dropped mid-way.
pub(crate) struct BestAlignment {
    pub(crate) ber: f64,
    /// `(0.5 − ber)` in units of [`chance_deviation`].
    pub(crate) significance: f64,
    pub(crate) delta: i64,
    /// Frames compared, without those silent on both sides.
    pub(crate) overlap: usize,
    /// Frames silent on both sides.
    silent: usize,
    /// No alignment with a higher rate is of use.
    max_ber: f64,
    /// Both fingerprints have silent frames.
    silence: bool,
}

impl BestAlignment {
    pub(crate) fn new(query: &[u32], reference: &[u32]) -> Self {
        Self::above(query, reference, f64::NEG_INFINITY, 1.0)
    }

    /// Start with limits: only an alignment that is more significant than
    /// `significance` and has a BER of at most `max_ber` counts as found, and
    /// one that cannot get there is abandoned early.
    pub(crate) fn above(query: &[u32], reference: &[u32], significance: f64, max_ber: f64) -> Self {
        Self {
            ber: f64::INFINITY,
            significance,
            delta: 0,
            overlap: 0,
            silent: 0,
            max_ber,
            silence: query.contains(&0) && reference.contains(&0),
        }
    }

    pub(crate) fn found(&self) -> bool {
        self.overlap > 0
    }

    /// Whether no other alignment can beat this one: no bit errors over the
    /// largest overlap there is.
    fn is_perfect(&self, q_len: usize, r_len: usize) -> bool {
        self.ber == 0.0 && self.overlap == q_len.min(r_len)
    }

    /// Verify `delta` and update the incumbent if this alignment is strictly
    /// more significant and its region carries information (see
    /// [`informative_frames`]). Ties keep the first-found candidate (the
    /// exact path scans deltas in ascending order; the LUT path probes query
    /// frames in order), so selection is deterministic.
    #[inline]
    pub(crate) fn consider(
        &mut self,
        query: &[u32],
        reference: &[u32],
        delta: i64,
        min_overlap: usize,
    ) {
        let aligned = overlap_at(query.len(), reference.len(), delta);
        // Checked before counting silence: `delta` may lie outside.
        if aligned == 0 || aligned < min_overlap {
            return;
        }
        // At most every bit, whatever the limits: the bound below must fit.
        //
        // Frames silent on both sides add no bit errors, and without them the
        // limit is lower still. Counting them, which reads the whole overlap,
        // can wait for an alignment that meets this one.
        let highest = (0.5 - self.significance * chance_deviation(aligned))
            .min(self.max_ber)
            .min(1.0);
        if highest < 0.0 {
            return;
        }
        // One bit more than the rounded limit; the comparison below decides.
        let bound = (highest * bits(aligned)) as u64 + 1;
        let hamming = hamming_at_offset(query, reference, delta, aligned, bound);
        if hamming == u64::MAX {
            return;
        }
        let mut overlap = aligned;
        if self.silence {
            overlap -= silent_on_both_sides(query, reference, delta, aligned);
            if overlap == 0 || overlap < min_overlap {
                return;
            }
        }
        let deviation = chance_deviation(overlap);
        let ber = hamming as f64 / bits(overlap);
        let significance = (0.5 - ber) / deviation;
        // The informativeness scan runs only for a candidate that would
        // become the new best, so it is off the hot path.
        if ber <= self.max_ber
            && significance > self.significance
            && informative_overlap(query, reference, delta, aligned)
        {
            self.ber = ber;
            self.significance = significance;
            self.delta = delta;
            self.overlap = overlap;
            self.silent = aligned - overlap;
        }
    }

    /// Only look for alignments that can score `at_least` that much, or a hair
    /// less. (Shared silence raises a score, by an amount not known
    /// beforehand; with silence on both sides nothing is left out.)
    pub(crate) fn require_score(&mut self, at_least: f32, (q_len, r_len): (usize, usize)) {
        if !self.silence {
            let needed = (f64::from(at_least) - 0.5) / chance_deviation(q_len.min(r_len));
            self.significance = self.significance.max(needed - needed.abs() * 1e-6);
        }
    }

    /// The result to report. `q_len` and `r_len` are the lengths of the two
    /// fingerprints.
    pub(crate) fn result(
        &self,
        (q_len, r_len): (usize, usize),
        frames_per_sec: f32,
        cfg: &HaitsmaMatchConfig,
    ) -> MatchResult {
        let significance = self.significance as f32;
        MatchResult {
            is_match: self.ber as f32 <= cfg.max_ber && significance >= cfg.min_significance,
            score: score(self.ber, self.overlap, q_len.min(r_len) - self.silent),
            votes: self.overlap as u32,
            prominence: significance.max(0.0),
            offset: TimeOffset::from_frames(self.delta, frames_per_sec),
            time_scale: 1.0,
        }
    }
}

/// `1 − BER` for an alignment of as many frames as `possible`, and closer to
/// the 0.5 of chance the fewer it has: `0.5 + (0.5 − BER) · √(overlap /
/// possible)`. For one query that ranks alignments as their significance does.
fn score(ber: f64, overlap: usize, possible: usize) -> f32 {
    let share = libm::sqrt(overlap as f64 / possible.max(1) as f64);
    clamp_score((0.5 + (0.5 - ber) * share) as f32)
}

/// Sub-fingerprint LUT: `(frame, position)` pairs sorted by frame, then
/// position.
///
/// One allocation and one sort. The previous `HashMap<u32, Vec<usize>>`
/// paid one `Vec` per distinct frame — nearly every frame of a real
/// reference — and since `match_one` rebuilds the LUT on every call, that
/// build was most of its cost (≈ 5 ms of 5.6 ms on a 4-minute reference).
/// Each frame's positions come back ascending, as the map's insertion
/// order gave them, so candidates are considered in the same order.
/// Positions are stored as `u32` (half the bytes to sort and scan on 64-bit
/// targets), so the caller only builds a table for a reference of at most
/// `u32::MAX` frames.
///
/// Bit-flip probing does up to 529 lookups per query frame, nearly all
/// misses, so a one-bit-per-slot membership filter (≥ 16 slots per
/// reference frame, ~3–6 % false positives) answers most of them before
/// the binary search.
struct Lut {
    pairs: Vec<(u32, u32)>,
    filter: KeyFilter,
}

impl Lut {
    /// Index `reference`. With `wanted`, only the frames it may contain
    /// are indexed: every position of such a frame is kept, so looking one
    /// up returns what the full table would.
    fn build(reference: &[u32], wanted: Option<&KeyFilter>) -> Self {
        let mut pairs: Vec<(u32, u32)> = reference
            .iter()
            .enumerate()
            .filter(|&(_, &frame)| wanted.is_none_or(|wanted| wanted.may_contain(frame)))
            .map(|(pos, &frame)| (frame, pos as u32))
            .collect();
        pairs.sort_unstable();
        let filter = KeyFilter::new(pairs.iter().map(|&(frame, _)| frame), 16);
        Self { pairs, filter }
    }

    /// Every `(frame, position)` entry for `frame`, positions ascending.
    #[inline]
    fn get(&self, frame: u32) -> &[(u32, u32)] {
        if !self.filter.may_contain(frame) {
            return &[];
        }
        let start = self.pairs.partition_point(|&(f, _)| f < frame);
        let pairs = &self.pairs[start..];
        let len = pairs.iter().take_while(|&&(f, _)| f == frame).count();
        &pairs[..len]
    }
}

/// Look up `frame` and its variants with up to `bit_flips` bits changed.
#[inline]
fn probe<'a>(frame: u32, bit_flips: u8, lut: &'a Lut, f: &mut impl FnMut(&'a [(u32, u32)])) {
    match bit_flips {
        0 => probe_exact(frame, lut, f),
        1 => probe_1flip(frame, lut, f),
        _ => probe_2flip(frame, lut, f),
    }
}

/// Probe all 1-bit-flip variants of `frame` (32 variants).
#[inline]
fn probe_1flip<'a>(frame: u32, lut: &'a Lut, f: &mut impl FnMut(&'a [(u32, u32)])) {
    probe_exact(frame, lut, f);
    for bit in 0..32 {
        probe_exact(frame ^ (1u32 << bit), lut, f);
    }
}

/// Probe exact + 1-bit + 2-bit-flip variants (1 + 32 + 496 = 529 probes).
#[inline]
fn probe_2flip<'a>(frame: u32, lut: &'a Lut, f: &mut impl FnMut(&'a [(u32, u32)])) {
    probe_1flip(frame, lut, f);
    for b1 in 0..32 {
        for b2 in (b1 + 1)..32 {
            probe_exact(frame ^ (1u32 << b1) ^ (1u32 << b2), lut, f);
        }
    }
}

/// Probe exact only (no bit flips).
#[inline]
fn probe_exact<'a>(frame: u32, lut: &'a Lut, f: &mut impl FnMut(&'a [(u32, u32)])) {
    let hits = lut.get(frame);
    if !hits.is_empty() {
        f(hits);
    }
}

/// Configuration for [`HaitsmaMatcher`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HaitsmaMatchConfig {
    /// Maximum acceptable bit error rate. Default 0.40. (The paper uses 0.35;
    /// see `docs/ROBUSTNESS.md` for what the difference finds, and how far
    /// from it unrelated recordings stay.)
    pub max_ber: f32,
    /// How many standard deviations the bit error rate must lie below the 0.5
    /// that chance gives. Default 6. Every overlap of 256 frames or more with a
    /// rate of 0.40 is there; it matters once `min_overlap_frames` is lowered,
    /// because the rate of a short overlap varies more.
    pub min_significance: f32,
    /// Minimum overlapping frames for a decision. Default 256 (~one
    /// sub-fingerprint block at 78.125 fps ≈ 3.3 s).
    pub min_overlap_frames: u32,
    /// Enable sub-fingerprint LUT acceleration for references with
    /// more than 512 frames. Default true.
    pub use_lut: bool,
    /// Bit-flip probes per query frame: 0 = exact only, 1 = +32
    /// single-bit-flip variants, 2 = +496 two-bit-flip variants.
    /// Default 0.
    ///
    /// **Recall caveat:** with `probe_bit_flips = 0` the LUT path only
    /// discovers an alignment when at least one query frame is
    /// *bit-exactly* present in the reference. Under codec/noise
    /// distortion this can miss a true match that the exhaustive
    /// exact-BER path (or a higher `probe_bit_flips`) would find. Raise
    /// this — or set `use_lut = false` — when matching noisy queries;
    /// the LUT and exact paths are only guaranteed to agree when a
    /// bit-exact query frame exists at the true offset.
    pub probe_bit_flips: u8,
}

impl Default for HaitsmaMatchConfig {
    fn default() -> Self {
        Self {
            max_ber: 0.40,
            min_significance: 6.0,
            min_overlap_frames: 256,
            use_lut: true,
            probe_bit_flips: 0,
        }
    }
}

crate::setters::impl_setters!(HaitsmaMatchConfig {
    with_max_ber => max_ber: f32,
    with_min_significance => min_significance: f32,
    with_min_overlap_frames => min_overlap_frames: u32,
    with_use_lut => use_lut: bool,
    with_probe_bit_flips => probe_bit_flips: u8,
});

/// Offline 1:1 Haitsma matcher (BER minimisation).
pub struct HaitsmaMatcher {
    cfg: HaitsmaMatchConfig,
}

impl core::fmt::Debug for HaitsmaMatcher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HaitsmaMatcher")
            .field("config", &self.cfg)
            .finish()
    }
}

impl HaitsmaMatcher {
    /// Estimated P(same recording | Haitsma evidence): logistic map of the
    /// score, map version 2 (see `matching::calibration`). Shared
    /// with `HaitsmaIndex::query`, which scores the same way.
    #[must_use]
    pub fn calibrated_score(&self, r: &MatchResult) -> f32 {
        super::calibration::calibrated_haitsma(r)
    }
}

impl Matcher for HaitsmaMatcher {
    type Fingerprint = HaitsmaFingerprint;
    type Config = HaitsmaMatchConfig;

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

        let q_frames = &query.frames;
        let r_frames = &reference.frames;
        let q_len = q_frames.len();
        let r_len = r_frames.len();

        // Silence, a steady tone or a short repeating pattern is not
        // evidence of identity: it aligns with itself at BER ~0 everywhere.
        if q_len == 0
            || r_len == 0
            || !informative_frames(q_frames)
            || !informative_frames(r_frames)
        {
            return MatchResult::NONE;
        }

        // No alignment of two fingerprints overlaps by more than the
        // shorter one, so none can reach the required overlap.
        let min_overlap = self.cfg.min_overlap_frames as usize;
        if q_len.min(r_len) < min_overlap {
            return MatchResult::NONE;
        }

        // The table stores positions as `u32`. A longer reference (16 GiB of
        // frames) takes the exhaustive path.
        let best = if self.cfg.use_lut && r_len > 512 && u32::try_from(r_len).is_ok() {
            // With exact probing a reference frame can only be hit if it
            // equals a query frame, so only those are indexed: sorting a
            // whole track to match a short clip against it was most of the
            // cost of this call. Bit-flip probing looks up frames the query
            // does not contain, and needs the full table.
            let wanted = (self.cfg.probe_bit_flips == 0)
                .then(|| KeyFilter::new(q_frames.iter().copied(), 16));
            let lut = Lut::build(r_frames, wanted.as_ref());
            best_lut_alignment(
                q_frames,
                r_frames,
                &lut,
                self.cfg.probe_bit_flips,
                min_overlap,
            )
        } else {
            best_exact_alignment(q_frames, r_frames, min_overlap)
        };
        if !best.found() {
            return MatchResult::NONE;
        }
        best.result((q_len, r_len), reference.frames_per_sec, &self.cfg)
    }
}

/// Offsets [`best_lut_alignment`] verifies in the order it comes across them.
/// Ordinary pairs have fewer, mostly a handful.
const IN_ORDER: usize = 4_096;
/// Offsets it verifies after that, those of the rarest frames first.
const RAREST_FIRST: usize = 4_096;

/// The best alignment among the offsets at which a query frame (or, with
/// `probe_bit_flips`, a 1- or 2-bit variant of one) equals a reference
/// frame in `lut`, each verified by BER with a rate-normalized early-abort
/// bound.
///
/// A frame that both sides repeat, as in digital silence, makes candidates of
/// nearly all offsets, and to verify them all takes time in proportion to the
/// product of the two lengths, which is minutes for recordings of hours. So after
/// [`IN_ORDER`] of them only [`RAREST_FIRST`] more are verified. A frame found
/// in few places says most about the alignment, and the true one has such frames.
fn best_lut_alignment(
    q_frames: &[u32],
    r_frames: &[u32],
    lut: &Lut,
    probe_bit_flips: u8,
    min_overlap: usize,
) -> BestAlignment {
    let (q_len, r_len) = (q_frames.len(), r_frames.len());
    let mut best = BestAlignment::new(q_frames, r_frames);

    // A repeated exact frame hit can identify the same alignment hundreds
    // of times. Remember deltas for this entire query; consideration still
    // occurs in first-seen order for stable ties. Deltas span
    // `[-(q_len - 1), r_len - 1]`, so a bitset over that range replaces a
    // `BTreeSet` (one node per candidate).
    let d_min = -(q_len as i64 - 1);
    let mut seen = alloc::vec![0_u64; (q_len + r_len).div_ceil(64)];
    let mut left = IN_ORDER;
    for (q_pos, &q_frame) in q_frames.iter().enumerate() {
        let before = left;
        let mut consider = |hits: &[(u32, u32)]| {
            for &(_, r_pos) in hits {
                let delta = i64::from(r_pos) - q_pos as i64;
                let bit = (delta - d_min) as usize;
                let (word, mask) = (bit / 64, 1_u64 << (bit % 64));
                if seen[word] & mask != 0 || left == 0 {
                    continue;
                }
                seen[word] |= mask;
                left -= 1;
                best.consider(q_frames, r_frames, delta, min_overlap);
            }
        };
        probe(q_frame, probe_bit_flips, lut, &mut consider);
        if left == before {
            continue;
        }
        if best.is_perfect(q_len, r_len) {
            break;
        }
        if left == 0 {
            // This frame once more, for the offsets that were left out.
            let mut rest = Vec::new();
            for (q_pos, &q_frame) in q_frames.iter().enumerate().skip(q_pos) {
                probe(q_frame, probe_bit_flips, lut, &mut |hits| {
                    rest.push((q_pos, hits));
                });
            }
            consider_rarest(&mut best, q_frames, r_frames, min_overlap, &mut seen, rest);
            break;
        }
    }
    best
}

/// Verify [`RAREST_FIRST`] of the offsets in `found`, hits by position in the
/// query, that are not in `seen`.
#[cold]
#[inline(never)]
fn consider_rarest(
    best: &mut BestAlignment,
    q_frames: &[u32],
    r_frames: &[u32],
    min_overlap: usize,
    seen: &mut [u64],
    mut found: Vec<(usize, &[(u32, u32)])>,
) {
    found.sort_by_key(|(_, hits)| hits.len());
    let offsets = found.iter().flat_map(|&(q_pos, hits)| {
        hits.iter()
            .map(move |&(_, r_pos)| i64::from(r_pos) - q_pos as i64)
    });
    let new = offsets.filter(|delta| {
        let bit = (delta + q_frames.len() as i64 - 1) as usize;
        let (word, mask) = (bit / 64, 1_u64 << (bit % 64));
        let new = seen[word] & mask == 0;
        seen[word] |= mask;
        new
    });
    for delta in new.take(RAREST_FIRST) {
        best.consider(q_frames, r_frames, delta, min_overlap);
    }
}

/// The best alignment over every offset, by exact BER. Offsets are scanned
/// in ascending order and a tie keeps the first, so ties resolve to the
/// smallest offset.
fn best_exact_alignment(q_frames: &[u32], r_frames: &[u32], min_overlap: usize) -> BestAlignment {
    let (q_len, r_len) = (q_frames.len(), r_frames.len());
    let dmin: i64 = -((q_len as i64).saturating_sub(1));
    let dmax: i64 = (r_len as i64).saturating_sub(1);

    let mut best = BestAlignment::new(q_frames, r_frames);
    for delta in dmin..=dmax {
        best.consider(q_frames, r_frames, delta, min_overlap);
        if best.is_perfect(q_len, r_len) {
            break;
        }
    }
    best
}

impl Default for HaitsmaMatcher {
    fn default() -> Self {
        Self::new(HaitsmaMatchConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    /// Build a synthetic Haitsma fingerprint from known 32-bit frame values.
    fn make_fp(frames: &[u32]) -> HaitsmaFingerprint {
        HaitsmaFingerprint {
            frames: frames.to_vec(),
            frames_per_sec: 78.125,
        }
    }

    // ── BER-normalized early-abort regression ──
    //
    // A short-overlap candidate with a small *absolute* hamming total
    // but a *worse* bit-error rate must not suppress a longer,
    // better-rate alignment via the early-abort bound. Pre-fix, the
    // bound was the raw incumbent total: 256 frames @ 30 % BER
    // (2 458 bits) evaluated first would abort 300 frames @ 28 % BER
    // (2 688 bits) mid-scan and win with the wrong offset.

    use crate::matching::XorShift;

    /// Copy `src`, flipping each bit independently with probability
    /// `pct`% (deterministic given the seed).
    fn flip_bits(src: &[u32], pct: u32, rng: &mut XorShift) -> Vec<u32> {
        src.iter()
            .map(|&f| {
                let mut v = f;
                for b in 0..32 {
                    if rng.next() % 100 < pct {
                        v ^= 1 << b;
                    }
                }
                v
            })
            .collect()
    }

    /// Two recordings with pauses in both line up their silence at nearly every
    /// offset. The one at which the music agrees is found all the same, and not by
    /// looking at all of them.
    #[test]
    fn a_match_is_found_among_ever_so_many_silent_offsets() {
        let mut rng = XorShift(0x51CE);
        let mut music = |n: usize| -> Vec<u32> { (0..n).map(|_| rng.next() | 1).collect() };
        let mut reference = Vec::new();
        for _ in 0..40 {
            reference.extend(music(400));
            reference.extend([0; 30]);
        }
        let mut query = vec![0; 2_000];
        query.extend(flip_bits(
            &reference[9_000..12_000],
            20,
            &mut XorShift(0xB175),
        ));
        // One frame in thirty is exact, as in a recording of that error rate.
        for i in (2_000..5_000).step_by(30) {
            query[i] = reference[i + 7_000];
        }
        query.extend([0; 2_000]);

        let lut = Lut::build(&reference, None);
        let silent = (reference.iter().filter(|&&frame| frame == 0)).count();
        assert!(silent > 1_000);
        let found = best_lut_alignment(&query, &reference, &lut, 0, 256);
        assert_eq!(found.delta, 7_000);
        let every = best_exact_alignment(&query, &reference, 256);
        assert_eq!(alignment_bits(&found), alignment_bits(&every));
    }

    fn alignment_bits(best: &BestAlignment) -> (u64, u64, i64, usize) {
        (
            best.ber.to_bits(),
            best.significance.to_bits(),
            best.delta,
            best.overlap,
        )
    }

    /// With exact probing `match_one` indexes only the reference frames
    /// that equal a query frame; the alignment it settles on must be the one
    /// the full table gives.
    #[test]
    fn filtered_lut_finds_the_same_alignment_as_the_full_one() {
        let mut x: u32 = 0x2545_F491;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut found = 0;
        for case in 0..80 {
            // Stretches drawn from 16 values (repeats, shared with any
            // query) between stretches of distinct frames.
            let reference: Vec<u32> = (0..2_000)
                .map(|i| {
                    if (i / 100) % 3 == 0 {
                        next() % 16
                    } else {
                        next()
                    }
                })
                .collect();
            let start = (next() % 1_500) as usize;
            let mut query: Vec<u32> = if case % 5 == 0 {
                (0..300).map(|_| next()).collect()
            } else {
                reference[start..start + 300].to_vec()
            };
            for frame in &mut query {
                if next() % 4 == 0 {
                    *frame ^= 1 << (next() % 32);
                }
            }

            let wanted = KeyFilter::new(query.iter().copied(), 16);
            let full = Lut::build(&reference, None);
            let filtered = Lut::build(&reference, Some(&wanted));
            assert!(filtered.pairs.len() <= full.pairs.len());
            let full = best_lut_alignment(&query, &reference, &full, 0, 64);
            let filtered = best_lut_alignment(&query, &reference, &filtered, 0, 64);
            assert_eq!(
                alignment_bits(&filtered),
                alignment_bits(&full),
                "case {case}"
            );
            found += usize::from(full.found());
        }
        assert!(found > 40, "only {found} of 80 cases found an alignment");
    }

    /// The exact scan stops at the first alignment with no bit errors;
    /// nothing after it could have replaced it.
    #[test]
    fn exact_scan_stops_at_a_perfect_alignment_without_changing_the_answer() {
        let reference: Vec<u32> = (0..400_u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect();
        // The clip occurs twice in the reference: at 40 and again at 200.
        let mut twice = reference.clone();
        twice.copy_within(40..104, 200);
        let query = twice[40..104].to_vec();

        let best = best_exact_alignment(&query, &twice, 32);
        let mut every_offset = BestAlignment::new(&query, &twice);
        for delta in -63..400 {
            every_offset.consider(&query, &twice, delta, 32);
        }
        assert_eq!(alignment_bits(&best), alignment_bits(&every_offset));
        assert_eq!((best.delta, best.ber), (40, 0.0));
    }

    #[test]
    fn fingerprints_shorter_than_the_required_overlap_never_match() {
        let frames = random_frames(0x0A11, 1_000);
        let matcher = HaitsmaMatcher::new(HaitsmaMatchConfig::default());
        let min_overlap = matcher.config().min_overlap_frames as usize;
        let long = make_fp(&frames);
        let short = make_fp(&frames[..min_overlap - 1]);
        assert_eq!(matcher.match_one(&short, &long), MatchResult::NONE);
        assert_eq!(matcher.match_one(&long, &short), MatchResult::NONE);
        assert!(
            matcher
                .match_one(&make_fp(&frames[..min_overlap]), &long)
                .is_match
        );
    }

    #[test]
    fn short_overlap_worse_ber_does_not_beat_longer_better_ber() {
        // Reference: 900 random frames.
        let mut rng = XorShift(0xBEEF_5EED);
        let r: Vec<u32> = (0..900).map(|_| rng.next() | 1).collect();

        // Query, 800 frames, two crafted alignments on disjoint windows:
        // - TRUE, delta = +600: Q[0..299]  = R[600..899] @ 28% flips
        //   → overlap 300, BER ≈ 0.28 (total ≈ 2 688 bits).
        // - SPURIOUS, delta = -544 (evaluated FIRST in the ascending
        //   exact-path scan): Q[544..799] = R[0..255] @ 30% flips
        //   → overlap 256, BER ≈ 0.30 (total ≈ 2 458 bits).
        // The middle stretch Q[300..543] is fresh random noise.
        let true_win = flip_bits(&r[600..900], 28, &mut rng);
        let spur_win = flip_bits(&r[0..256], 30, &mut rng);
        let mid: Vec<u32> = (0..244).map(|_| rng.next() | 1).collect();

        let mut q: Vec<u32> = Vec::with_capacity(800);
        q.extend_from_slice(&true_win); // 300
        q.extend_from_slice(&mid); // 244
        q.extend_from_slice(&spur_win); // 256 → 800 total
        assert_eq!(q.len(), 800);

        let query = make_fp(&q);
        let reference = make_fp(&r);

        // Exact path (LUT would find no bit-exact frames under 28/30%
        // flips and is covered by its own tests).
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            use_lut: false,
            ..Default::default()
        });
        let res = m.match_one(&query, &reference);
        assert!(res.is_match, "true alignment (BER≈0.28) must match");
        assert_eq!(
            res.offset.frames, 600,
            "must pick the longer better-rate alignment (delta 600), not the \
             short worse-rate one (delta -544); ber-based selection broken?",
        );

        // The score is 0.5 + 0.22 · √(300 / 800): the rate, held closer to
        // chance because it is over 300 of 800 frames only.
        assert_eq!(res.votes, 300);
        assert!((res.score - 0.635).abs() < 0.005, "score {}", res.score);
    }

    /// Among many short overlaps one has a low rate by chance.
    #[test]
    fn a_longer_overlap_beats_a_slightly_lower_rate() {
        let mut rng = XorShift(0x0E1A);
        let reference = random_frames(0xAB1E, 1_500);
        // 1 000 frames at 20 % from frame 500 on, or, 260 frames before the
        // end of the query, 260 frames of the reference's start at 17 %.
        let mut query = flip_bits(&reference[500..1_500], 20, &mut rng);
        query.extend(flip_bits(&reference[..260], 17, &mut rng));
        let m = HaitsmaMatcher::default();
        let r = m.match_one(&make_fp(&query), &make_fp(&reference));
        assert_eq!((r.offset.frames, r.votes), (500, 1_000), "{r:?}");
        assert!(r.is_match);
    }

    /// Two unrelated clips, each padded with the same length of silence, agree
    /// on the padding alone.
    #[test]
    fn shared_silence_is_not_evidence() {
        let padded = |seed| {
            let mut frames = random_frames(seed, 500);
            frames.resize(1_300, 0);
            make_fp(&frames)
        };
        for use_lut in [true, false] {
            let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
                use_lut,
                ..Default::default()
            });
            let r = m.match_one(&padded(1), &padded(2));
            assert!(!r.is_match, "{r:?}");
            let r = m.match_one(&padded(1), &padded(1));
            assert_eq!((r.score, r.votes, r.offset.frames), (1.0, 500, 0), "{r:?}");
        }
    }

    /// With a small `min_overlap_frames` a low rate alone would be found by
    /// chance.
    #[test]
    fn a_short_overlap_needs_a_lower_rate() {
        let mut rng = XorShift(0x5077);
        let reference = random_frames(0x7007, 400);
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            min_overlap_frames: 40,
            use_lut: false,
            ..Default::default()
        });
        let mut at = |percent| {
            let query = flip_bits(&reference[100..150], percent, &mut rng);
            m.match_one(&make_fp(&query), &make_fp(&reference))
        };
        // Six deviations at 50 frames are a rate of 0.275.
        assert!(at(15).is_match);
        let r = at(36);
        assert!(r.prominence < 6.0 && !r.is_match, "{r:?}");
    }

    #[test]
    fn config_defaults() {
        let c = HaitsmaMatchConfig::default();
        assert!((c.max_ber - 0.40).abs() < 1e-6);
        assert_eq!(c.min_significance, 6.0);
        assert_eq!(c.min_overlap_frames, 256);
        assert!(c.use_lut);
        assert_eq!(c.probe_bit_flips, 0);
    }

    #[test]
    fn empty_query_returns_none() {
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig::default());
        let q = make_fp(&[]);
        let r = make_fp(&[0xAAAAAAAA, 0x55555555]);
        assert_eq!(m.match_one(&q, &r), MatchResult::NONE);
    }

    #[test]
    fn empty_reference_returns_none() {
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig::default());
        let q = make_fp(&[0xAAAAAAAA, 0x55555555]);
        let r = make_fp(&[]);
        assert_eq!(m.match_one(&q, &r), MatchResult::NONE);
    }

    #[test]
    fn self_match_ber_zero() {
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            min_overlap_frames: 1,
            ..Default::default()
        });
        // Use enough frames for the prominence sampler to work
        let frames: Vec<u32> = (0..400).map(|i| (i * 7919) as u32).collect();
        let fp = make_fp(&frames);
        let r = m.match_one(&fp, &fp);
        assert!(r.is_match, "self-match must be positive");
        assert!(
            (r.score - 1.0).abs() < 0.001,
            "self-match BER must be ~0, got score={}",
            r.score
        );
        assert_eq!(r.offset.frames, 0, "self-match offset must be zero");
        assert_eq!(r.time_scale, 1.0);
        assert!(
            r.prominence > 2.0,
            "prominence should be high for self-match: {}",
            r.prominence
        );
    }

    #[test]
    fn self_match_lut_path() {
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        });
        // 600 frames → triggers LUT path (r_len > 512)
        let frames: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(0x01010101))
            .collect();
        let fp = make_fp(&frames);
        let r = m.match_one(&fp, &fp);
        assert!(r.is_match, "self-match via LUT must be positive");
        assert!(
            (r.score - 1.0).abs() < 0.001,
            "LUT self-match BER must be ~0"
        );
        assert_eq!(r.offset.frames, 0);
    }

    #[test]
    fn offset_recovery_positive() {
        // Query shifted +100 frames relative to reference
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg);
        let ref_frames: Vec<u32> = (0..500).map(|i| i as u32).collect();
        let query_frames: Vec<u32> = (0..400).map(|i| (i + 100) as u32).collect();
        // query[i] == ref[i+100], so delta = +100
        let q = make_fp(&query_frames);
        let r = make_fp(&ref_frames);
        let result = m.match_one(&q, &r);
        assert!(result.is_match, "must match shifted copy");
        assert_eq!(result.offset.frames, 100);
    }

    #[test]
    fn offset_recovery_negative() {
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg);
        // ref: 100..600, query: 50..450 — q[i]=50+i, r[i]=100+i
        // q[50] = 100 = r[0], so delta = -50
        let r3 = make_fp(&(100u32..600u32).collect::<Vec<_>>());
        let q3 = make_fp(&(50u32..450u32).collect::<Vec<_>>());
        let result = m.match_one(&q3, &r3);
        assert!(result.is_match, "must match shifted copy");
        assert_eq!(result.offset.frames, -50);
    }

    #[test]
    fn unrelated_signals_no_match() {
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg);
        // Two completely different signals
        let q = make_fp(&(0u32..400u32).collect::<Vec<_>>());
        let r = make_fp(&(0xDEADBEEFu32..0xDEADBEEFu32 + 500).collect::<Vec<_>>());
        let result = m.match_one(&q, &r);
        // Even with min_overlap=1, BER should be ~0.5 (random) which >> 0.35
        assert!(!result.is_match, "unrelated signals must not match");
    }

    #[test]
    fn determinism() {
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            min_overlap_frames: 1,
            ..Default::default()
        });
        let q = make_fp(&(0..400).map(|i| (i * 7) as u32).collect::<Vec<_>>());
        let r = make_fp(&(20..520).map(|i| (i * 7) as u32).collect::<Vec<_>>());
        let r1 = m.match_one(&q, &r);
        let r2 = m.match_one(&q, &r);
        assert_eq!(r1, r2, "match_one must be deterministic");
    }

    #[test]
    fn lut_path_matches_exact_path() {
        // Small input: under 512 ref frames → uses exact path
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            use_lut: true,
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg.clone());
        let q = make_fp(&(0..200).map(|i| (i * 3 + 7) as u32).collect::<Vec<_>>());
        let r = make_fp(&(50..300).map(|i| (i * 3 + 7) as u32).collect::<Vec<_>>());

        // Exact path result
        let cfg_exact = HaitsmaMatchConfig {
            use_lut: false,
            ..cfg.clone()
        };
        let m_exact = HaitsmaMatcher::new(cfg_exact);
        let r_exact = m_exact.match_one(&q, &r);

        // LUT path result (with forced small input, LUT still used since use_lut=true
        // but r<512 so it won't use it)
        let r_lut = m.match_one(&q, &r);

        assert_eq!(r_exact, r_lut, "LUT and exact paths must agree");
    }

    #[test]
    fn lut_path_matches_exact_path_large() {
        // >512 reference frames → the LUT path is genuinely exercised
        // (the small-input test above only ever hits the exact path).
        let cfg_lut = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            use_lut: true,
            ..Default::default()
        };
        let cfg_exact = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            use_lut: false,
            ..Default::default()
        };
        let m_lut = HaitsmaMatcher::new(cfg_lut);
        let m_exact = HaitsmaMatcher::new(cfg_exact);

        // Distinct 32-bit values via a multiplicative hash.
        let reference: Vec<u32> = (0..700u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        // Bit-exact subsequence starting at frame 100 → offset +100.
        let query: Vec<u32> = reference[100..500].to_vec();
        let r = make_fp(&reference);
        let q = make_fp(&query);

        let res_lut = m_lut.match_one(&q, &r);
        let res_exact = m_exact.match_one(&q, &r);

        assert!(
            res_lut.is_match,
            "LUT path must find the bit-exact subsequence"
        );
        assert_eq!(
            res_lut.offset.frames, 100,
            "offset must be +100 (query after ref)"
        );
        assert!((res_lut.score - 1.0).abs() < 1e-6, "BER must be 0");
        assert_eq!(
            res_lut, res_exact,
            "LUT and exact paths must agree on a bit-exact subsequence"
        );
    }

    #[test]
    fn ber_increases_with_noise() {
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            max_ber: 1.0, // accept anything so we can compare scores
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg);

        // Perfect match
        let q_clean = make_fp(&[0xAAAAAAAA, 0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF]);
        let score_clean = m.match_one(&q_clean, &q_clean).score;
        assert!((score_clean - 1.0).abs() < 0.001);

        // Flip 1 bit in one frame → BER = 1/(32*5) ≈ 0.00625
        let mut q_noisy = q_clean.clone();
        q_noisy.frames[2] ^= 1;
        let score_noisy = m.match_one(&q_noisy, &q_clean).score;
        assert!(
            score_noisy < score_clean,
            "noisy score {} should be < clean {}",
            score_noisy,
            score_clean
        );
    }

    #[test]
    fn min_overlap_enforced() {
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1000,
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg);
        let fp = make_fp(&(0..50).map(|i| i as u32).collect::<Vec<_>>());
        let r = m.match_one(&fp, &fp);
        assert!(!r.is_match, "below min_overlap must not match");
    }

    #[test]
    fn prominence_spike_for_true_match() {
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 1,
            ..Default::default()
        };
        let m = HaitsmaMatcher::new(cfg);

        // True match: identical data
        let frames: Vec<u32> = (0..400).map(|i| (i * 123 + 456) as u32).collect();
        let q = make_fp(&frames);
        let r = make_fp(&frames);
        let true_result = m.match_one(&q, &r);
        assert!(true_result.is_match);
        assert!(
            true_result.prominence > 1.5,
            "true match prominence too low: {}",
            true_result.prominence
        );

        // Random data → low prominence
        let mut rng = XorShift(42);
        let q_rand: Vec<u32> = (0..400).map(|_| rng.next()).collect();
        let r_rand: Vec<u32> = (0..400).map(|_| rng.next()).collect();
        let rand_result = m.match_one(&make_fp(&q_rand), &make_fp(&r_rand));
        // Random data might still not match, but if it does, prominence should be low
        if rand_result.is_match {
            assert!(
                rand_result.prominence < true_result.prominence,
                "random prominence {} should be < true prominence {}",
                rand_result.prominence,
                true_result.prominence
            );
        }
    }

    // ── Low-information guard ──

    /// Frame sequences that carry no evidence of identity.
    fn degenerate_sequences(len: usize) -> Vec<(&'static str, Vec<u32>)> {
        vec![
            ("silence", vec![0; len]),
            ("all ones", vec![u32::MAX; len]),
            ("alternating 0/1", (0..len).map(|i| i as u32 % 2).collect()),
            (
                "period 3",
                (0..len)
                    .map(|i| [0xAAAA_AAAA_u32, 0x5555_5555, 0][i % 3])
                    .collect(),
            ),
        ]
    }

    fn random_frames(seed: u32, len: usize) -> Vec<u32> {
        let mut rng = XorShift(seed);
        (0..len).map(|_| rng.next()).collect()
    }

    #[test]
    fn silence_and_repeated_frames_are_not_evidence() {
        // 400 frames exercises the exact path; 900 (> 512) the LUT path.
        for len in [400, 900] {
            for (name, frames) in degenerate_sequences(len) {
                let fp = make_fp(&frames);
                for use_lut in [true, false] {
                    let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
                        use_lut,
                        ..Default::default()
                    });
                    assert_eq!(
                        m.match_one(&fp, &fp),
                        MatchResult::NONE,
                        "{name} len={len} use_lut={use_lut}: self-match"
                    );
                    // Either side degenerate is enough to reject.
                    let real = make_fp(&random_frames(0x1234_5678, 900));
                    assert_eq!(
                        m.match_one(&fp, &real),
                        MatchResult::NONE,
                        "{name} as query"
                    );
                    assert_eq!(
                        m.match_one(&real, &fp),
                        MatchResult::NONE,
                        "{name} as reference"
                    );
                }
            }
        }
    }

    #[test]
    fn real_content_still_matches_and_is_unaffected_by_the_guard() {
        let reference = random_frames(0xBEEF_0001, 900);
        let excerpt = make_fp(&reference[200..600]);
        let reference = make_fp(&reference);
        for use_lut in [true, false] {
            let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
                use_lut,
                ..Default::default()
            });
            let r = m.match_one(&excerpt, &reference);
            assert!(r.is_match, "use_lut={use_lut}: {r:?}");
            assert_eq!(r.offset.frames, 200);
            assert_eq!(r.score, 1.0);
        }
    }

    #[test]
    fn informative_frames_thresholds() {
        // < 32 frames are never judged.
        assert!(informative_frames(&[]));
        assert!(informative_frames(&[0; 31]));
        // 32 identical frames are uninformative.
        assert!(!informative_frames(&[0; 32]));
        assert!(!informative_frames(&[0xDEAD_BEEF; 32]));
        // Three distinct frames are not enough, even with many varying bits.
        let three: Vec<u32> = (0..64)
            .map(|i| [0u32, u32::MAX, 0x0F0F_0F0F][i % 3])
            .collect();
        assert!(!informative_frames(&three));
        // Four distinct frames that differ in four bit positions are enough.
        let four: Vec<u32> = (0..64).map(|i| (i % 4) as u32 | 0xF0).collect();
        assert!(!informative_frames(&four), "only 2 varying bits");
        let four_wide: Vec<u32> = (0..64)
            .map(|i| [0u32, 0b0011, 0b1100, 0b1111][i % 4])
            .collect();
        assert!(informative_frames(&four_wide));
        // Real audio is informative.
        assert!(informative_frames(&random_frames(7, 64)));
    }

    #[test]
    fn short_overlap_requests_keep_historical_behaviour() {
        // With an explicit tiny `min_overlap_frames`, runs under 32 frames
        // are not screened, so a 20-frame constant still self-matches.
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            min_overlap_frames: 16,
            use_lut: false,
            ..Default::default()
        });
        let fp = make_fp(&[7; 20]);
        assert!(m.match_one(&fp, &fp).is_match);
    }

    #[test]
    fn silent_alignment_does_not_beat_a_real_one() {
        // The query is real content padded with silence; the reference holds
        // the same real content. The true alignment must win.
        let real = random_frames(0xC0FF_EE01, 500);
        let mut query = real.clone();
        query.extend(vec![0; 300]);
        let mut reference = real;
        reference.extend(vec![0; 300]);
        let m = HaitsmaMatcher::new(HaitsmaMatchConfig {
            use_lut: false,
            ..Default::default()
        });
        let r = m.match_one(&make_fp(&query), &make_fp(&reference));
        assert!(r.is_match, "{r:?}");
        assert_eq!(r.offset.frames, 0);
        assert_eq!(r.score, 1.0);
    }
}
