//! Panako-style triplet fingerprinter.
//!
//! Same front-end as [`super::Wang`] (8 kHz, STFT `n_fft=1024 hop=128`
//! Hann, dB log-magnitude peak picking) but each anchor produces hashes
//! over *triplets* `(a, b, c)` rather than pairs. The third peak gives a
//! ratio of times `β` that does not depend on tempo.
//!
//! Frequencies enter as ratios, on a logarithmic scale. Playing a recording
//! faster multiplies every frequency by the same factor and leaves the ratios
//! alone, so the hash stands a speed change that moves the pitch as well as
//! a tempo change that does not (`tests/speed.rs` measures both on real
//! tracks). Peak positions are interpolated between FFT bins and frames first:
//! at the low end of the spectrum one bin is a tenth of an octave.
//!
//! Hash layout (this crate's `panako-v3`), high to low bit:
//! ```text
//! [31..23]  f_b / f_a  (9 bits, round(48 · log2), clamped to ±255, + 256)
//! [22..14]  f_c / f_b  (9 bits, the same)
//! [13.. 9]  β          (5 bits, round(23 · (t_c - t_b) / (t_c - t_a)), 0 to 23)
//! [ 8.. 7]  mag_order  (2 bits, which of {a, b, c} has the largest magnitude)
//! [ 6.. 3]  band       (4 bits, floor(2 · log2 f_a) mod 16, f_a in bins)
//! [ 2.. 0]  reserved   (3 bits, zero)
//! ```
//!
//! `band` is the half octave the anchor lies in. It does depend on pitch, but
//! coarsely: a 5 % change moves one anchor in seven into the next half octave,
//! and in return a hash is shared by far fewer unrelated triplets.
//!
//! ## Relationship to Panako (Six 2014, Six 2021)
//!
//! The hash layout, peak-zone constraints, and `fan_out` cap are the
//! authors' own and are documented inline in [`PanakoConfig`]. The
//! fingerprinting idea — encoding a tempo-invariant ratio and
//! pitch-invariant frequency differences from a peak triplet — comes
//! from Panako:
//!
//! - Six, J., Leman, M. (2014). *Panako — A Scalable Acoustic
//!   Fingerprinting System Handling Time-Scale and Pitch Modifications.*
//!   proceedings of ISMIR.
//! - Six, J. (2021). *Panako 2.0 — Updates for an Acoustic
//!   Fingerprinting System.* Late-Breaking ISMIR.
//!
//! Deliberate divergences from the original Panako:
//!
//! 1. **Front-end.** Six uses a Constant-Q transform; this crate uses a
//!    Hann-windowed STFT (same front-end as [`super::Wang`]) to share
//!    the DSP stack.
//! 2. **Time-ratio resolution.** Six 2021 quantises the ratio
//!    `(t2 − t1) / (t3 − t1)` to 8 bits; this crate stores `β =
//!    (t_c − t_b) / (t_c − t_a)` in 24 steps. As a result, this crate's
//!    hashes are *not* drop-in compatible with a Six-format Panako
//!    database — they share the invariance *principle* but not the bit
//!    layout.
//! 3. **Frequency differences.** On the logarithmic axis of a Constant-Q
//!    transform a difference is a ratio already. Here the logarithm is
//!    taken of the interpolated FFT bin.
//! 4. **One coarse band.** Six's 32-bit layout stores coarse band indices
//!    for the anchor and the second target; this crate stores the anchor's,
//!    and `mag_order`.
//!
//! # Patent status
//!
//! The Panako algorithm was published as academic research (ISMIR 2014,
//! ISMIR 2021 late-breaking) by Joren Six at Ghent University. No
//! utility patents were filed on the triplet-ratio fingerprinting
//! method. The algorithm is free to use commercially worldwide.
//! Note: Six's reference implementation is AGPL-licensed (software
//! copyright), but this is an independent MIT-licensed reimplementation
//! from the published paper — no AGPL code was used.

use alloc::vec::Vec;

use wide::f32x8;

use crate::classical::landmark_common::{
    FRAMES_PER_SEC, FrontEnd, HOP, LOG_FLOOR_POWER, MIN_SAMPLES, N_FFT, PEAK_NEIGHBOURHOOD, SR,
    check_peaks, latency_ms, peak_cfg,
};
use crate::classical::stream;
use crate::dsp::peaks::Peak;
use crate::dsp::simd::log2_lanes;
use crate::{AfpError, Fingerprinter, Result, SampleRate, StreamingFingerprinter, TimestampMs};

/// One anchor-target-target triplet packed into a 32-bit hash plus the
/// STFT frame indices of its first and last peak.
///
/// The type is `#[repr(C)]` and implements [`bytemuck::Pod`], enabling
/// zero-copy persistence (mmap, flat files) and C FFI. Layout is three
/// native-endian `u32` fields (12 bytes total, no padding).
///
/// # Frame index invariants
///
/// `t_anchor < t_c` — the anchor is the earliest peak of the triplet and
/// `t_c` belongs to the farther target. The time of the nearer target only
/// matters relative to these two, and that ratio is in the hash.
///
/// See the module-level doc for the full 32-bit hash layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PanakoHash {
    /// 32-bit hash; see module docs for the bit layout.
    pub hash: u32,
    /// STFT frame index of the anchor peak (earliest of the three).
    pub t_anchor: u32,
    /// STFT frame index of the farther target (`t_anchor < t_c`).
    pub t_c: u32,
}

/// All triplet hashes produced by [`Panako`] over an audio buffer.
///
/// # Ordering invariant
///
/// `hashes` is sorted by `(t_anchor, t_c, hash)`. Consumers may
/// rely on this for binary search or merge-join during matching.
///
/// # Typical output size
///
/// At default config (`fan_out = 5`, `peaks_per_sec = 30`) the hard cap
/// is **150 hashes per second** (`30 anchors/s × 5 triplets`), i.e.
/// ≤ 1.8 KB/s (`150 × 12 bytes`); dense audio approaches that ceiling
/// while typical music lands lower. Silence produces zero hashes.
#[derive(Clone, Debug)]
pub struct PanakoFingerprint {
    /// Hashes sorted by `(t_anchor, t_c, hash)`.
    pub hashes: Vec<PanakoHash>,
    /// Frame rate of the underlying STFT — always 62.5 for `panako-v3`.
    pub frames_per_sec: f32,
}

/// Tunable parameters for [`Panako`].
///
/// Marked `#[non_exhaustive]` so future additive fields stay compatible: start
/// from `PanakoConfig::default()` and change what you need with the setters
/// (`PanakoConfig::default().with_fan_out(3)`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PanakoConfig {
    /// Triplets emitted per anchor. Default 5; raising this fattens the
    /// hash database with marginally weaker triplets.
    pub fan_out: u16,
    /// Both targets are less than this many frames after the anchor: with the
    /// default, 96, at most 95.
    pub target_zone_t: u16,
    /// Both targets are less than this many bins from the anchor, either way.
    /// Default 96.
    pub target_zone_f: u16,
    /// Per-second cap on peak count. Default 30.
    pub peaks_per_sec: u16,
    /// Magnitude floor (dB) below which peaks are ignored. Default −50.
    /// Clamped to `[-119, 0]` (lower floors would turn digital silence,
    /// which sits on the −120 dB log floor, into peaks); `NaN` is replaced
    /// by the default (a `NaN` floor would otherwise drop every peak and
    /// still return `Ok`).
    pub min_anchor_mag_db: f32,
    /// Maximum input sample count accepted by [`extract`]. `None` disables
    /// the check. Default: 14_400_000 (30 minutes at 8 kHz).
    ///
    /// [`extract`]: Panako::extract
    pub max_input_samples: Option<usize>,
    /// Maximum number of hashes offline [`extract`](Panako::extract) may
    /// produce before returning [`AfpError::InputTooLarge`]. `None`
    /// disables. Default: 500_000. Streaming does not enforce it; bound a
    /// stream with `max_pending_anchors` / `max_push_samples` instead.
    pub max_hashes: Option<usize>,
    /// Maximum number of pending anchors in the streaming pipeline.
    /// `None` disables (default, unbounded). When set, anchors exceeding
    /// this cap are dropped oldest-first so memory stays bounded.
    /// **Dropped anchors and their accumulated target hashes are lost,
    /// not deferred** — under sustained pressure with a small cap the
    /// streaming output can shrink well below what offline extraction
    /// would produce, with no error signal.
    /// Recommended: `Some(10_000)` for untrusted input.
    /// Relevant only for [`StreamingPanako`].
    pub max_pending_anchors: Option<usize>,
    /// Maximum samples accepted in a single `push` call. `None` disables
    /// (default). When set, excess samples beyond the cap are **dropped**
    /// (streaming `push` is infallible). Use this to bound per-push
    /// memory under hostile chunk sizes.
    pub max_push_samples: Option<usize>,
}

impl Default for PanakoConfig {
    fn default() -> Self {
        Self {
            fan_out: 5,
            target_zone_t: 96,
            target_zone_f: 96,
            peaks_per_sec: 30,
            min_anchor_mag_db: -50.0,
            max_input_samples: Some(30 * 60 * SR as usize),
            max_hashes: Some(500_000),
            max_pending_anchors: None,
            max_push_samples: None,
        }
    }
}

crate::setters::impl_setters!(PanakoConfig {
    with_fan_out => fan_out: u16,
    with_target_zone_t => target_zone_t: u16,
    with_target_zone_f => target_zone_f: u16,
    with_peaks_per_sec => peaks_per_sec: u16,
    with_min_anchor_mag_db => min_anchor_mag_db: f32,
    with_max_input_samples => max_input_samples: Option<usize>,
    with_max_hashes => max_hashes: Option<usize>,
    with_max_pending_anchors => max_pending_anchors: Option<usize>,
    with_max_push_samples => max_push_samples: Option<usize>,
});

/// Panako offline fingerprinter.
///
/// # Example
///
/// ```
/// # fn main() -> audiofp::Result<()> {
/// use audiofp::{Fingerprinter, SampleRate};
/// use audiofp::classical::Panako;
///
/// let mut fp = Panako::default();
/// let samples = vec![0.0_f32; 8_000 * 3];
///
/// let fpr = fp.extract(&samples, SampleRate::HZ_8000)?;
/// assert_eq!(fpr.frames_per_sec, 62.5);
/// assert!(fpr.hashes.is_empty());
/// # Ok(())
/// # }
/// ```
pub struct Panako {
    cfg: PanakoConfig,
    frontend: FrontEnd,
}

impl core::fmt::Debug for Panako {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Panako")
            .field("config", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl Default for Panako {
    fn default() -> Self {
        Self::new(PanakoConfig::default())
    }
}

impl Panako {
    /// Build a Panako extractor with the given config.
    ///
    /// Clamps `target_zone_t` to a minimum of 2 (see
    /// [`PanakoConfig::target_zone_t`]) and `fan_out` to a minimum of 1 to
    /// prevent underflows/empty output from degenerate
    /// configurations. Caps `target_zone_t` at 512 and `fan_out` at 64
    /// to prevent OOM from extreme values.
    #[must_use]
    pub fn new(mut cfg: PanakoConfig) -> Self {
        crate::classical::sanitize_cfg!(cfg, 2);
        let frontend = FrontEnd::new(
            N_FFT,
            HOP,
            PEAK_NEIGHBOURHOOD,
            cfg.min_anchor_mag_db,
            cfg.peaks_per_sec as usize,
        );
        Self { cfg, frontend }
    }
}

impl Panako {
    /// Extract fingerprint with a progress callback.
    ///
    /// `progress` is called periodically with a value in `[0.0, 1.0]`
    /// representing the fraction of work completed. The final call is
    /// always made with `1.0`. The callback is invoked at most once per
    /// ~500 ms of audio to avoid overhead.
    ///
    /// # Errors
    ///
    /// Same as [`Fingerprinter::extract`].
    pub fn extract_with_progress<F: FnMut(f32)>(
        &mut self,
        samples: &[f32],
        rate: SampleRate,
        progress: F,
    ) -> Result<PanakoFingerprint> {
        let cfg = &self.cfg;
        let hashes = self.frontend.extract_hashes::<_, true>(
            samples,
            rate,
            cfg.max_input_samples,
            progress,
            |peaks| build_triplet_hashes(peaks, cfg),
        )?;
        Ok(PanakoFingerprint {
            hashes,
            frames_per_sec: FRAMES_PER_SEC,
        })
    }

    /// The spectral peaks [`extract`](Fingerprinter::extract) builds its
    /// hashes from, in `(t_frame, f_bin)` order with magnitudes in dB.
    ///
    /// [`fingerprint_peaks`](Self::fingerprint_peaks) turns them into the
    /// fingerprint `extract` returns, bit for bit. Peaks are worth keeping
    /// on their own: at most `peaks_per_sec` of them per second stand for
    /// every fingerprint any `fan_out` or target zone can give, and
    /// [`Wang`](crate::classical::Wang) picks the same ones when its
    /// `peaks_per_sec` and `min_anchor_mag_db` are the same (the defaults
    /// are), so a caller who wants both kinds analyses the audio once.
    ///
    /// # Errors
    ///
    /// Same as [`Fingerprinter::extract`], except that `max_hashes` is not
    /// checked here.
    pub fn extract_peaks(&mut self, samples: &[f32], rate: SampleRate) -> Result<Vec<Peak>> {
        self.frontend
            .extract_peaks(samples, rate, self.cfg.max_input_samples)
    }

    /// Build the fingerprint of the audio that `peaks` were picked from. See
    /// [`extract_peaks`](Self::extract_peaks).
    ///
    /// # Errors
    ///
    /// - [`AfpError::Config`] when `peaks` are not in `(t_frame, f_bin)`
    ///   order or a magnitude is not finite.
    /// - [`AfpError::InputTooLarge`] past `max_hashes`.
    pub fn fingerprint_peaks(&self, peaks: &[Peak]) -> Result<PanakoFingerprint> {
        check_peaks(peaks)?;
        Ok(PanakoFingerprint {
            hashes: build_triplet_hashes(peaks, &self.cfg)?,
            frames_per_sec: FRAMES_PER_SEC,
        })
    }
}

impl Fingerprinter for Panako {
    type Output = PanakoFingerprint;
    type Config = PanakoConfig;

    fn name(&self) -> &'static str {
        "panako-v3"
    }

    fn config(&self) -> &Self::Config {
        &self.cfg
    }

    fn required_sample_rate(&self) -> SampleRate {
        // SR is a compile-time constant; unwrap is trivially safe.
        SampleRate::new(SR).expect("SR is non-zero")
    }

    fn min_samples(&self) -> usize {
        MIN_SAMPLES
    }

    fn extract(&mut self, samples: &[f32], rate: SampleRate) -> Result<Self::Output> {
        self.extract_with_progress(samples, rate, |_| {})
    }
}

/// Wrapper that orders triplets so the **smallest** combined magnitude
/// (with the largest position as tiebreak) compares **greatest** —
/// suitable as the element of a max-heap that maintains the top-K
/// largest triplets in `O(N log K)` work. Owned `Peak` copies so the
/// same type serves both the offline and pooled streaming builders.
#[derive(Copy, Clone)]
struct MinByScoreOwned {
    b: Peak,
    c: Peak,
    score: f64,
}

impl MinByScoreOwned {
    fn new(b: &Peak, c: &Peak, score: f64) -> Self {
        Self {
            b: *b,
            c: *c,
            score,
        }
    }
}

impl PartialEq for MinByScoreOwned {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == core::cmp::Ordering::Equal
    }
}
impl Eq for MinByScoreOwned {}
impl PartialOrd for MinByScoreOwned {
    fn partial_cmp(&self, o: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for MinByScoreOwned {
    fn cmp(&self, o: &Self) -> core::cmp::Ordering {
        o.score
            .total_cmp(&self.score)
            .then_with(|| (o.b.t_frame, o.b.f_bin).cmp(&(self.b.t_frame, self.b.f_bin)))
            .then_with(|| (o.c.t_frame, o.c.f_bin).cmp(&(self.c.t_frame, self.c.f_bin)))
    }
}

/// Offer the pair `(b, c)` to a heap that holds the best `fan_out` pairs
/// seen so far.
///
/// Leaves the heap holding the same pairs as pushing the new one and then
/// popping the worst once the heap is over `fan_out`, but a pair that would
/// be popped straight away — most of them — costs one comparison instead of
/// a push and a pop. Two pairs never compare equal (they differ in a peak
/// position), so "would be popped" is exactly "does not beat the worst".
#[inline]
fn offer_pair(
    heap: &mut alloc::collections::BinaryHeap<MinByScoreOwned>,
    fan_out: usize,
    b: &Peak,
    c: &Peak,
) {
    let candidate = MinByScoreOwned::new(b, c, f64::from(b.mag) + f64::from(c.mag));
    if heap.len() < fan_out {
        heap.push(candidate);
    } else if let Some(mut worst) = heap.peek_mut()
        && candidate < *worst
    {
        *worst = candidate;
    }
}

/// Walk `peaks` (sorted by `(t_frame, f_bin)`) and emit triplet hashes.
fn build_triplet_hashes(peaks: &[Peak], cfg: &PanakoConfig) -> Result<Vec<PanakoHash>> {
    let target_zone_t = cfg.target_zone_t as i32;
    let target_zone_f = cfg.target_zone_f as i32;
    let fan_out = cfg.fan_out as usize;
    let max_hashes = cfg.max_hashes;
    let mut total_emits = 0usize;

    let capacity = peaks
        .len()
        .saturating_mul(fan_out)
        .min(max_hashes.unwrap_or(usize::MAX));
    let mut hashes = Vec::with_capacity(capacity);

    // Capacity heuristics; both grow on demand.
    let mut targets: Vec<&Peak> = Vec::with_capacity(64);
    let mut heap: alloc::collections::BinaryHeap<MinByScoreOwned> =
        alloc::collections::BinaryHeap::with_capacity(fan_out + 1);
    let mut triplets: Vec<(Peak, Peak, f64)> = Vec::with_capacity(fan_out);
    let mut suffix_max: Vec<f32> = Vec::with_capacity(64);

    for (i, anchor) in peaks.iter().enumerate() {
        // Binary search for the upper bound: first peak with
        // t_frame >= anchor.t_frame + target_zone_t.
        // Panako uses STRICT inequality (dt < target_zone_t).
        let zone_limit = anchor.t_frame.saturating_add(target_zone_t as u32 - 1);
        let zone_end = peaks[i + 1..].partition_point(|p| p.t_frame <= zone_limit);

        // Collect peaks in the cone (time + freq zone, strict inequalities).
        targets.clear();
        for target in &peaks[i + 1..i + 1 + zone_end] {
            if target.t_frame == anchor.t_frame {
                continue;
            }
            let df = target.f_bin as i32 - anchor.f_bin as i32;
            if df.abs() >= target_zone_f {
                continue;
            }
            targets.push(target);
        }
        // A pair with a target that `2 * fan_out` others beat is beaten by
        // `2 * fan_out - 1` pairs.
        let cap = 2 * fan_out;
        if targets.len() > cap {
            targets.select_nth_unstable_by(cap - 1, |a, b| {
                b.mag
                    .total_cmp(&a.mag)
                    .then_with(|| (b.t_frame, b.f_bin).cmp(&(a.t_frame, a.f_bin)))
            });
            targets.truncate(cap);
            targets.sort_unstable_by_key(|p| (p.t_frame, p.f_bin));
        }

        // Heap-based top-K over (b, c) tuples, scored by `b.mag + c.mag`.
        // `suffix_max[j]` is the largest magnitude among `targets[j..]`,
        // which bounds every pair a given `b` can still form without
        // reordering the targets. The empty suffix is −∞: magnitudes are
        // dB and usually negative, so the `0.0` used before sat above
        // all of them and the bound never pruned anything.
        let targets_len = targets.len();
        suffix_max.clear();
        suffix_max.resize(targets_len + 1, f32::NEG_INFINITY);
        for j in (0..targets_len).rev() {
            suffix_max[j] = targets[j].mag.max(suffix_max[j + 1]);
        }

        heap.clear();
        for (j, b) in targets.iter().enumerate() {
            // Early skip: if b.mag + best remaining c can't beat the
            // heap minimum, no pair involving this b can win.
            if heap.len() >= fan_out
                && heap
                    .peek()
                    .is_some_and(|min| f64::from(b.mag) + f64::from(suffix_max[j + 1]) < min.score)
            {
                continue;
            }
            for c in &targets[j + 1..] {
                offer_pair(&mut heap, fan_out, b, c);
            }
        }

        // Drain and re-sort the kept K for deterministic emission.
        triplets.clear();
        triplets.extend(heap.drain().map(|w| (w.b, w.c, w.score)));
        triplets.sort_unstable_by(|x, y| {
            y.2.partial_cmp(&x.2)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| (x.0.t_frame, x.0.f_bin).cmp(&(y.0.t_frame, y.0.f_bin)))
                .then_with(|| (x.1.t_frame, x.1.f_bin).cmp(&(y.1.t_frame, y.1.f_bin)))
        });

        for (b, c, _) in &triplets {
            total_emits += 1;
            if max_hashes.is_some_and(|limit| total_emits > limit) {
                continue;
            }
            let hash = pack_triplet(anchor, b, c);
            hashes.push(PanakoHash {
                hash,
                t_anchor: anchor.t_frame,
                t_c: c.t_frame,
            });
        }
    }

    if let Some(limit) = max_hashes
        && total_emits > limit
    {
        return Err(AfpError::InputTooLarge {
            limit,
            provided: total_emits,
        });
    }
    // Stable, deterministic ordering for round-trip and golden tests.
    hashes.sort_unstable_by_key(|h| (h.t_anchor, h.t_c, h.hash));
    Ok(hashes)
}

/// Steps per octave of a frequency ratio. One step is 1.45 %.
const RATIO_STEPS: f32 = 48.0;
/// Largest value of the time ratio `β`.
const BETA_STEPS: f32 = 23.0;
/// Anchor bands per octave.
const BANDS_PER_OCTAVE: f32 = 2.0;

/// Pack one anchor-b-c triplet into a 32-bit hash (layout in the module docs).
#[inline]
fn pack_triplet(a: &Peak, b: &Peak, c: &Peak) -> u32 {
    // The crate's own logarithm: the same bits on every target.
    let mut bins = [1.0_f32; 8];
    for (bin, peak) in bins.iter_mut().zip([a, b, c]) {
        // Bin 0 has no logarithm; half a bin is as low as a position gets.
        *bin = peak.bin_position().max(0.5);
    }
    let [log_a, log_b, log_c, ..] = log2_lanes(f32x8::from(bins)).to_array();

    let ratio = |from: f32, to: f32| {
        let steps = libm::roundf((to - from) * RATIO_STEPS);
        ((steps as i32).clamp(-255, 255) + 256) as u32
    };

    // Whole frames are subtracted first, so that a peak late in a long
    // recording loses no precision.
    let between = |from: &Peak, to: &Peak| {
        let fraction = i16::from(to.t_frac) - i16::from(from.t_frac);
        (to.t_frame - from.t_frame) as f32 + f32::from(fraction) / 256.0
    };
    let beta = between(b, c) / between(a, c).max(1.0) * BETA_STEPS;
    let beta = libm::roundf(beta).clamp(0.0, BETA_STEPS) as u32;

    let mag_order: u32 = if a.mag >= b.mag && a.mag >= c.mag {
        0
    } else if b.mag >= c.mag {
        1
    } else {
        2
    };
    let band = libm::floorf(log_a * BANDS_PER_OCTAVE) as i32 as u32 & 0xF;

    (ratio(log_a, log_b) << 23)
        | (ratio(log_b, log_c) << 14)
        | (beta << 9)
        | (mag_order << 7)
        | (band << 3)
}

/// Streaming Panako fingerprinter.
///
/// Same deferred-emission strategy as [`super::StreamingWang`]: hashes are
/// emitted only once their anchor has accrued the full lookahead. Ending
/// the stream with [`flush_complete`](Self::flush_complete) makes the
/// output multiset match [`Panako::extract`] for the same total input;
/// the legacy `flush` can drop hashes near a fractional-second end of
/// stream (audit F01).
///
/// Latency is higher than Wang because the triplet zone is wider
/// (`target_zone_t = 96` vs Wang's 63).
///
/// The pipeline is shared with [`StreamingWang`](crate::classical::StreamingWang)
/// via the crate-internal streaming core; this wrapper supplies
/// only the Panako-specific triplet emission.
pub struct StreamingPanako {
    cfg: PanakoConfig,
    core: stream::StreamCore<PanakoHash, true>,
    /// Pooled triplet-selection heap across anchors (`emit_anchor` clears
    /// per anchor, capacity retained) — steady-state zero-alloc.
    emit_heap: alloc::collections::BinaryHeap<MinByScoreOwned>,
    /// Pooled top-K scratch across anchors (cleared per anchor).
    emit_scratch: Vec<(Peak, Peak, f64)>,
}

impl core::fmt::Debug for StreamingPanako {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamingPanako")
            .field("config", &self.cfg)
            .field("emit_pool_len", &self.emit_heap.len())
            .field("emit_scratch_len", &self.emit_scratch.len())
            .finish_non_exhaustive()
    }
}

impl Default for StreamingPanako {
    fn default() -> Self {
        Self::new(PanakoConfig::default())
    }
}

impl StreamingPanako {
    /// Build a streaming Panako extractor with the given config.
    ///
    /// Clamps `target_zone_t` to a minimum of 2 (see
    /// [`PanakoConfig::target_zone_t`]) and `fan_out` to a minimum of 1 to
    /// prevent underflows/empty output from degenerate
    /// configurations. Caps `target_zone_t` at 512 and `fan_out` at 64
    /// to prevent OOM from extreme values.
    #[must_use]
    pub fn new(mut cfg: PanakoConfig) -> Self {
        crate::classical::sanitize_cfg!(cfg, 2);
        Self {
            cfg: cfg.clone(),
            core: stream::StreamCore::new(
                N_FFT,
                HOP,
                SR,
                PEAK_NEIGHBOURHOOD,
                LOG_FLOOR_POWER,
                stream::Zone::Strict,
                peak_cfg!(cfg),
            ),
            emit_heap: alloc::collections::BinaryHeap::new(),
            emit_scratch: Vec::new(),
        }
    }

    /// Borrow the configuration this stream was built with.
    #[must_use]
    pub fn config(&self) -> &PanakoConfig {
        &self.cfg
    }

    /// Reset all internal state. The stream behaves as if freshly
    /// constructed: no buffered audio, no pending peaks or anchors.
    /// Call between independent streams sharing one instance so stale
    /// data from a previous stream doesn't bleed into new hashes.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    fn peak_cfg(&self) -> stream::PeakCfg {
        peak_cfg!(self.cfg)
    }

    /// Run `step` through the shared core, collecting the emitted hashes.
    fn run_collect(&mut self, step: stream::Step<'_>) -> Vec<(TimestampMs, PanakoHash)> {
        let cfg = self.peak_cfg();
        // Disjoint field borrows: `core` (receiver) vs `emit_heap` /
        // `emit_scratch` (captured by the closure) — no conflict.
        let (core, heap, scratch) = (&mut self.core, &mut self.emit_heap, &mut self.emit_scratch);
        core.run_collect(step, cfg, Self::add_target, |a, c, o| {
            Self::emit_anchor(a, c, o, heap, scratch)
        })
    }

    /// Run `step` through the shared core, passing each emitted hash to
    /// `callback`.
    fn run_with(
        &mut self,
        step: stream::Step<'_>,
        callback: impl FnMut(TimestampMs, &PanakoHash),
    ) -> usize {
        let cfg = self.peak_cfg();
        let (core, heap, scratch) = (&mut self.core, &mut self.emit_heap, &mut self.emit_scratch);
        core.run_with(
            step,
            cfg,
            Self::add_target,
            |a, c, o| Self::emit_anchor(a, c, o, heap, scratch),
            callback,
        )
    }

    /// Panako target maintenance: keep all in-cone targets, capped at
    /// `2·fan_out` with weakest-magnitude eviction.
    fn add_target(targets: &mut Vec<Peak>, target: Peak, cfg: stream::PeakCfg) {
        let target_cap = 2 * cfg.fan_out;
        targets.push(target);
        if targets.len() > target_cap {
            let min_idx = targets
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.mag
                        .partial_cmp(&b.mag)
                        .unwrap_or(core::cmp::Ordering::Equal)
                        .then_with(|| (a.t_frame, a.f_bin).cmp(&(b.t_frame, b.f_bin)))
                })
                .map(|(i, _)| i)
                .expect("targets non-empty after cap check");
            targets.swap_remove(min_idx);
        }
    }

    /// Emit Panako triplet hashes for a finalised anchor: sort targets by
    /// `(t_frame, f_bin)` and keep the top-K `(b, c)` pairs by
    /// `b.mag + c.mag`. `heap` / `scratch` are caller-pooled buffers kept
    /// across anchors (cleared per call, capacity retained) — allocating
    /// them per anchor would violate the steady-state zero-alloc contract.
    /// Returns the consumed target buffer for the core free-list.
    fn emit_anchor(
        mut anchor: stream::PendingAnchor,
        cfg: stream::PeakCfg,
        out: &mut Vec<(TimestampMs, PanakoHash)>,
        heap: &mut alloc::collections::BinaryHeap<MinByScoreOwned>,
        scratch: &mut Vec<(Peak, Peak, f64)>,
    ) -> Vec<Peak> {
        let fan_out = cfg.fan_out;
        anchor
            .targets
            .sort_unstable_by_key(|p| (p.t_frame, p.f_bin));
        heap.clear();
        for (j, b) in anchor.targets.iter().enumerate() {
            for c in &anchor.targets[j + 1..] {
                offer_pair(heap, fan_out, b, c);
            }
        }
        scratch.clear();
        scratch.extend(heap.drain().map(|w| (w.b, w.c, w.score)));
        // Select the top `fan_out` triplets by score (the heap above
        // already capped the set), then re-sort the selected triplets in
        // place by `(t_b, f_b, t_c, f_c)` — a unique key per anchor (b and
        // c are distinct peaks), so the emission order is deterministic.
        // This is a stable per-anchor order, **not** the global
        // `(t_anchor, t_c, hash)` order of `PanakoFingerprint` (anchors in
        // one frame interleave): sort the collected stream if you need
        // that. The emitted set is unchanged, so streaming↔offline
        // multiset parity holds.
        scratch.sort_unstable_by_key(|x| (x.0.t_frame, x.0.f_bin, x.1.t_frame, x.1.f_bin));
        for (b, c, _) in &*scratch {
            let hash = pack_triplet(&anchor.peak, b, c);
            let t_ms = (anchor.peak.t_frame as u64 * HOP as u64 * 1000) / SR as u64;
            out.push((
                TimestampMs(t_ms),
                PanakoHash {
                    hash,
                    t_anchor: anchor.peak.t_frame,
                    t_c: c.t_frame,
                },
            ));
        }
        anchor.targets
    }

    /// Corrected end-of-stream finalisation matching offline
    /// [`Panako::extract`].
    ///
    /// See [`StreamingWang::flush_complete`](super::StreamingWang::flush_complete) for the legacy-vs-corrected
    /// flush contract and when to opt in.
    ///
    /// # Errors
    ///
    /// Currently infallible for every stream state; the `Result` matches
    /// the [`StreamingFingerprinter`] contract.
    pub fn flush_complete(&mut self) -> Result<Vec<(TimestampMs, PanakoHash)>> {
        Ok(self.run_collect(stream::Step::FlushComplete))
    }

    /// Callback variant of [`flush_complete`](Self::flush_complete).
    ///
    /// # Errors
    ///
    /// Currently infallible; see [`flush_complete`](Self::flush_complete).
    pub fn flush_complete_with<F>(&mut self, callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &PanakoHash),
    {
        Ok(self.run_with(stream::Step::FlushComplete, callback))
    }
}

impl StreamingFingerprinter for StreamingPanako {
    type Frame = PanakoHash;

    fn required_sample_rate(&self) -> u32 {
        SR
    }

    fn push(&mut self, samples: &[f32]) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        Ok(self.run_collect(stream::Step::Push(samples)))
    }

    fn push_with<F>(&mut self, samples: &[f32], callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        Ok(self.run_with(stream::Step::Push(samples), callback))
    }

    fn flush(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        Ok(self.run_collect(stream::Step::Flush))
    }

    fn flush_with<F>(&mut self, callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        Ok(self.run_with(stream::Step::Flush, callback))
    }

    fn flush_complete(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        Self::flush_complete(self)
    }

    fn flush_complete_with<F>(&mut self, callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        Self::flush_complete_with(self, callback)
    }

    fn latency_ms(&self) -> u32 {
        latency_ms(self.cfg.target_zone_t)
    }
}

// `push_with` / `flush_with` drain the pre-allocated `emitted` buffer —
// allocation-free after warmup (pinned by counting-allocator tests).
impl crate::ZeroAllocStreaming for StreamingPanako {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SampleRate;
    use crate::classical::testing::{chunk_sizes, frames, landmark_shared_tests, synthetic_audio};
    use alloc::vec;

    landmark_shared_tests!(Panako, StreamingPanako, PanakoConfig);

    /// Targets lie 0 to 95 frames after their anchor.
    const LAST_ZONE_FRAME: u32 = 95;
    const MIN_ZONE_T: u16 = 2;
    /// About a second and a half of anchors, at 30 a second.
    const MAX_WAITING_ANCHORS: usize = 60;

    fn sorted(mut hashes: Vec<PanakoHash>) -> Vec<PanakoHash> {
        hashes.sort_unstable_by_key(|h| (h.t_anchor, h.t_c, h.hash));
        hashes
    }

    fn anchor(t_frame: u32, f_bin: u16) -> stream::PendingAnchor {
        let peak = |t_frame, f_bin, mag| Peak {
            t_frame,
            f_bin,
            f_frac: 0,
            t_frac: 0,
            mag,
        };
        // A triplet takes two targets.
        stream::PendingAnchor {
            peak: peak(t_frame, f_bin, 1.0),
            targets: vec![
                peak(t_frame + 10, f_bin + 2, 0.9),
                peak(t_frame + 11, f_bin + 3, 0.8),
            ],
        }
    }

    fn emit_finalized(s: &mut StreamingPanako) {
        s.core.emitted.clear();
        s.core.emit_finalized_anchors(s.peak_cfg(), |a, c, o| {
            let (heap, scratch) = (&mut s.emit_heap, &mut s.emit_scratch);
            StreamingPanako::emit_anchor(a, c, o, heap, scratch)
        });
    }

    #[test]
    fn synthetic_signal_produces_hashes() {
        let mut fp = Panako::default();
        let samples = synthetic_audio(0xC0FFEE, 8_000 * 5);

        let fpr = fp.extract(&samples, SampleRate::HZ_8000).unwrap();
        assert!(
            (500..=900).contains(&fpr.hashes.len()),
            "expected 500..=900 hashes from a 5s tone, got {}",
            fpr.hashes.len(),
        );
        let distinct: alloc::collections::BTreeSet<u32> =
            fpr.hashes.iter().map(|h| h.hash).collect();
        assert!(
            distinct.len() > 400,
            "expected most hashes to be distinct, got {} distinct of {}",
            distinct.len(),
            fpr.hashes.len(),
        );
        assert!(fpr.hashes.is_sorted_by_key(|h| (h.t_anchor, h.t_c, h.hash)));
    }

    /// A peak at `frame` and `bin`, both given with their fraction.
    fn peak(frame: f32, bin: f32, mag: f32) -> Peak {
        let split = |at: f32| {
            let whole = libm::roundf(at);
            (whole, ((at - whole) * 256.0) as i8)
        };
        let ((t_frame, t_frac), (f_bin, f_frac)) = (split(frame), split(bin));
        Peak {
            t_frame: t_frame as u32,
            f_bin: f_bin as u16,
            f_frac,
            t_frac,
            mag,
        }
    }

    /// `(f_b / f_a, f_c / f_b, β, mag_order, band)` of a hash, the ratios in
    /// steps of 1/48 octave.
    fn unpack(hash: u32) -> (i32, i32, u32, u32, u32) {
        assert_eq!(hash & 0x7, 0, "reserved bits");
        (
            (hash >> 23) as i32 - 256,
            (hash >> 14 & 0x1FF) as i32 - 256,
            hash >> 9 & 0x1F,
            hash >> 7 & 0x3,
            hash >> 3 & 0xF,
        )
    }

    fn pack(a: Peak, b: Peak, c: Peak) -> (i32, i32, u32, u32, u32) {
        unpack(pack_triplet(&a, &b, &c))
    }

    #[test]
    fn hash_fields() {
        // An octave up, then a fifth down (7/12 octave is 28 steps).
        let (a, b, c) = (
            peak(100.0, 50.0, 3.0),
            peak(110.0, 100.0, 1.0),
            peak(130.0, 66.74, 2.0),
        );
        // β = round(20 / 30 · 23) = 15; log2(50) = 5.64 is in half octave 11.
        assert_eq!(pack(a, b, c), (48, -28, 15, 0, 11));
        // The largest of the three magnitudes; the earliest if they are equal.
        let louder = |p: Peak| Peak { mag: 9.0, ..p };
        assert_eq!(pack(a, louder(b), c).3, 1);
        assert_eq!(pack(a, b, louder(c)).3, 2);
        assert_eq!(pack(louder(a), louder(b), louder(c)).3, 0);
    }

    #[test]
    fn hash_fields_stay_in_range() {
        // DC to the top bin is more than five octaves.
        let h = pack(
            peak(0.0, 0.0, 0.0),
            peak(1.0, 511.0, 0.0),
            peak(95.0, 0.0, 0.0),
        );
        assert_eq!((h.0, h.1), (255, -255));
        assert_eq!(h.2, 23, "b right after a");
        assert_eq!(h.4, 14, "log2 of half a bin is -1: half octave -2 mod 16");
        let late = pack(
            peak(0.0, 9.0, 0.0),
            peak(95.0, 9.0, 0.0),
            peak(95.0, 12.0, 0.0),
        );
        assert_eq!(late.2, 0, "b and c at once");
    }

    /// What the hash is for: a recording played faster or slower, pitch
    /// included, keeps its hashes unless a value sits on the edge of a step.
    #[test]
    fn hash_survives_a_change_of_speed() {
        let mut x: u32 = 0x5EED;
        let mut next = |below: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % (below * 16)) as f32 / 16.0
        };
        let (mut same, mut near, mut n) = (0, 0, 0);
        for _ in 0..2_000 {
            let mut place = |after: f32| (after + 1.0 + next(40), 40.0 + next(300));
            let a = place(1_000.0);
            let b = place(a.0);
            let c = place(b.0);
            for speed in [0.95, 0.98, 1.02, 1.05] {
                let at = |s: f32| {
                    let p = |(t, f): (f32, f32), mag| peak(t / s, f * s, mag);
                    pack(p(a, 1.0), p(b, 2.0), p(c, 3.0))
                };
                let (was, is) = (at(1.0), at(speed));
                n += 1;
                same += u32::from(was == is);
                near += u32::from(
                    was.0.abs_diff(is.0) <= 1
                        && was.1.abs_diff(is.1) <= 1
                        && was.2.abs_diff(is.2) <= 1
                        && was.3 == is.3,
                );
            }
        }
        assert_eq!(near, n, "every value moves by a step at most");
        assert!(same * 2 > n, "{same} of {n} unchanged");
    }

    // Public API contract pins. See wang.rs for motivation.

    #[test]
    fn public_api_name_and_config_match_documented_values() {
        let fp = Panako::default();
        assert_eq!(fp.name(), "panako-v3");
        assert_eq!(fp.required_sample_rate(), SampleRate::HZ_8000);
        assert_eq!(fp.min_samples(), 16_000);
        assert_eq!(fp.config().fan_out, 5);
        assert_eq!(fp.config().target_zone_t, 96);
        assert_eq!(fp.config().peaks_per_sec, 30);

        // (96 target zone + 15 picker + 63 bucket) frames of 128 / 8000 s.
        let s = StreamingPanako::default();
        assert_eq!(s.latency_ms(), 2_912);
    }

    #[test]
    fn complete_callback_matches_offline_across_chunk_sizes() {
        let samples = synthetic_audio(0xF01, 18_000);
        let mut expected = Panako::default()
            .extract(&samples, SampleRate::HZ_8000)
            .unwrap()
            .hashes;
        assert!(!expected.is_empty());
        expected.sort_unstable_by_key(|h| (h.t_anchor, h.t_c, h.hash));
        for chunk in [1, 127, 1_024, samples.len()] {
            let mut stream = StreamingPanako::default();
            let mut actual = Vec::new();
            for part in samples.chunks(chunk) {
                stream.push_with(part, |_, h| actual.push(*h)).unwrap();
            }
            let before = actual.len();
            let emitted = stream.flush_complete_with(|_, h| actual.push(*h)).unwrap();
            assert!(emitted > 0, "fixture must exercise buffered finalization");
            assert_eq!(actual.len() - before, emitted);
            assert_eq!(
                stream
                    .flush_complete_with(|_, _| panic!("duplicate flush"))
                    .unwrap(),
                0
            );
            actual.sort_unstable_by_key(|h| (h.t_anchor, h.t_c, h.hash));
            assert_eq!(actual, expected, "chunk={chunk}");
        }
    }
}
