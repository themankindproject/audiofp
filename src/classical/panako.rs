//! Panako-style triplet fingerprinter.
//!
//! Same front-end as [`super::Wang`] (8 kHz, STFT `n_fft=1024 hop=128`
//! Hann, dB log-magnitude peak picking) but each anchor produces hashes
//! over *triplets* `(a, b, c)` rather than pairs. The third peak gives a
//! ratio of times `β` that does not depend on tempo.
//!
//! The frequency differences in the hash do depend on pitch, and are hashed
//! exactly: real tracks played 2 % faster, pitch included, do not match
//! today (pinned by `tests/degradation.rs`).
//!
//! Hash layout (this crate's `panako-v2`), high to low bit:
//! ```text
//! [31..30]  sign       (2 bits, sign of Δf_ab and Δf_bc)
//! [29..28]  mag_order  (2 bits, which of {a, b, c} has the largest magnitude)
//! [27..23]  β          (5 bits, round((t_c - t_b) / (t_c - t_a) · 31))
//! [22..15]  Δf_ab      (8 bits, signed, clamped to ±127)
//! [14.. 7]  Δf_bc      (8 bits, signed, clamped to ±127)
//! [ 6.. 0]  reserved   (7 bits, zero)
//! ```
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
//!    the DSP stack. A CQT front-end is tracked under `future.md` §1.3.
//! 2. **Time-ratio resolution.** Six 2021 quantises the ratio
//!    `(t2 − t1) / (t3 − t1)` to 8 bits; this crate stores `β =
//!    (t_c − t_b) / (t_c − t_a)` to 5 bits and leaves the remaining
//!    bits reserved. As a result, this crate's hashes are *not*
//!    drop-in compatible with a Six-format Panako database — they share
//!    the invariance *principle* but not the bit layout.
//! 3. **Frequency differences.** Six quantises unsigned `|Δf|`; this
//!    crate uses signed `Δf` clamped to ±127 to fit the 8-bit slot and
//!    signs are packed into the top 2 bits.
//! 4. **No coarse band indices.** Six's 32-bit layout also stores
//!    4-bit coarse band indices for the anchor and second target; this
//!    crate uses the 4 bits for `sign` and `mag_order` instead.
//!
//! Robustness claims (e.g. "±10 % speed / ±200 cents pitch") are
//! matcher-side properties in the Panako papers and depend on the
//! downstream alignment procedure. This crate only guarantees
//! deterministic, codec-tolerant hashes; callers are responsible for
//! the matching logic.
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

use crate::classical::landmark_common::{
    FRAMES_PER_SEC, FrontEnd, HOP, LOG_FLOOR_POWER, MIN_SAMPLES, N_FFT, PEAK_NEIGHBOURHOOD, SR,
    check_peaks, lookahead_frames, peak_cfg,
};
use crate::classical::stream;
use crate::dsp::peaks::Peak;
use crate::{AfpError, Fingerprinter, Result, SampleRate, StreamingFingerprinter, TimestampMs};

/// One anchor-target-target triplet packed into a 32-bit hash plus the
/// three STFT frame indices.
///
/// The type is `#[repr(C)]` and implements [`bytemuck::Pod`], enabling
/// zero-copy persistence (mmap, flat files) and C FFI. Layout is four
/// native-endian `u32` fields (16 bytes total, no padding).
///
/// # Frame index invariants
///
/// `t_anchor < t_b <= t_c` — the anchor is always the earliest peak,
/// `t_b` is the nearer target, and `t_c` is the farther one (two targets
/// can share a frame, so `t_b == t_c` occurs). The hash
/// field encodes a ratio `β = (t_c − t_b) / (t_c − t_a)` that does not
/// depend on tempo.
///
/// See the module-level doc for the full 32-bit hash layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PanakoHash {
    /// 32-bit hash; see module docs for the bit layout.
    pub hash: u32,
    /// STFT frame index of the anchor peak (earliest of the three).
    pub t_anchor: u32,
    /// STFT frame index of the nearer target (`t_anchor < t_b <= t_c`).
    pub t_b: u32,
    /// STFT frame index of the farther target (`t_b <= t_c`).
    pub t_c: u32,
}

/// All triplet hashes produced by [`Panako`] over an audio buffer.
///
/// # Ordering invariant
///
/// `hashes` is sorted by `(t_anchor, t_b, t_c, hash)`. Consumers may
/// rely on this for binary search or merge-join during matching.
///
/// # Typical output size
///
/// At default config (`fan_out = 5`, `peaks_per_sec = 30`) the hard cap
/// is **150 hashes per second** (`30 anchors/s × 5 triplets`), i.e.
/// ≤ 2.4 KB/s (`150 × 16 bytes`); dense audio approaches that ceiling
/// while typical music lands lower. Silence produces zero hashes.
#[derive(Clone, Debug)]
pub struct PanakoFingerprint {
    /// Hashes sorted by `(t_anchor, t_b, t_c, hash)`.
    pub hashes: Vec<PanakoHash>,
    /// Frame rate of the underlying STFT — always 62.5 for `panako-v2`.
    pub frames_per_sec: f32,
}

/// Tunable parameters for [`Panako`].
///
/// Always construct with FRU so future additive fields stay compatible:
/// `PanakoConfig { fan_out: 3, ..Default::default() }`.
#[derive(Clone, Debug)]
pub struct PanakoConfig {
    /// Triplets emitted per anchor. Default 5; raising this fattens the
    /// hash database with marginally weaker triplets.
    pub fan_out: u16,
    /// Maximum `Δt` between anchor and the *farther* target. Default 96.
    pub target_zone_t: u16,
    /// Maximum `|Δf|` between anchor and either target. Default 96.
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
    /// Clamps `target_zone_t` to a minimum of 1 and `fan_out` to a
    /// minimum of 1 to prevent underflows/empty output from degenerate
    /// configurations. Caps `target_zone_t` at 512 and `fan_out` at 64
    /// to prevent OOM from extreme values.
    #[must_use]
    pub fn new(mut cfg: PanakoConfig) -> Self {
        crate::classical::sanitize_cfg!(cfg);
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
        let hashes = self.frontend.extract_hashes(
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
        "panako-v2"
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
    score: f32,
}

impl MinByScoreOwned {
    fn new(b: &Peak, c: &Peak, score: f32) -> Self {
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
    let candidate = MinByScoreOwned::new(b, c, b.mag + c.mag);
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
    let mut triplets: Vec<(Peak, Peak, f32)> = Vec::with_capacity(fan_out);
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
                    .is_some_and(|min| b.mag + suffix_max[j + 1] < min.score)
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
                t_b: b.t_frame,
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
    hashes.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
    Ok(hashes)
}

/// Pack one anchor-b-c triplet into a 32-bit hash.
#[inline]
fn pack_triplet(a: &Peak, b: &Peak, c: &Peak) -> u32 {
    let f_a = a.f_bin as i32;
    let f_b = b.f_bin as i32;
    let f_c = c.f_bin as i32;

    let df_ab = (f_b - f_a).clamp(-127, 127);
    let df_bc = (f_c - f_b).clamp(-127, 127);

    let sign: u32 = ((f_b >= f_a) as u32) | (((f_c >= f_b) as u32) << 1);

    let mag_order: u32 = if a.mag >= b.mag && a.mag >= c.mag {
        0
    } else if b.mag >= c.mag {
        1
    } else {
        2
    };

    let dt_ac = (c.t_frame - a.t_frame).max(1) as f32;
    let dt_bc = (c.t_frame - b.t_frame) as f32;
    // Round without libm: (x + 0.5) as i32 ≡ roundf(x) as i32 for x ≥ 0.
    let beta = ((dt_bc / dt_ac * 31.0 + 0.5) as i32).clamp(0, 31) as u32;

    let dab_u = (df_ab as i8 as u8) as u32;
    let dbc_u = (df_bc as i8 as u8) as u32;

    ((sign & 0x3) << 30)
        | ((mag_order & 0x3) << 28)
        | ((beta & 0x1F) << 23)
        | ((dab_u & 0xFF) << 15)
        | ((dbc_u & 0xFF) << 7)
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
    core: stream::StreamCore<PanakoHash>,
    /// Pooled triplet-selection heap across anchors (`emit_anchor` clears
    /// per anchor, capacity retained) — steady-state zero-alloc.
    emit_heap: alloc::collections::BinaryHeap<MinByScoreOwned>,
    /// Pooled top-K scratch across anchors (cleared per anchor).
    emit_scratch: Vec<(Peak, Peak, f32)>,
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
    /// Clamps `target_zone_t` to a minimum of 1 and `fan_out` to a
    /// minimum of 1 to prevent underflows/empty output from degenerate
    /// configurations. Caps `target_zone_t` at 512 and `fan_out` at 64
    /// to prevent OOM from extreme values.
    #[must_use]
    pub fn new(mut cfg: PanakoConfig) -> Self {
        crate::classical::sanitize_cfg!(cfg);
        Self {
            cfg: cfg.clone(),
            core: stream::StreamCore::new(
                N_FFT,
                HOP,
                SR,
                PEAK_NEIGHBOURHOOD,
                LOG_FLOOR_POWER,
                stream::Zone::Strict,
                // Pool buffers pre-reserved at the pop-time size
                // (`2·fan_out + 2`, see `StreamCore::new`) so they never
                // regrow — not even on first use.
                2 * cfg.fan_out as usize + 2,
                stream::TARGETS_POOL_PREFILL,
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
                        .then_with(|| (b.t_frame, b.f_bin).cmp(&(a.t_frame, a.f_bin)))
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
        scratch: &mut Vec<(Peak, Peak, f32)>,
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
        // `(t_anchor, t_b, t_c)` order of `PanakoFingerprint` (anchors in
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
                    t_b: b.t_frame,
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

    fn latency_ms(&self) -> u32 {
        (lookahead_frames(self.cfg.target_zone_t) * HOP as u32 * 1000) / SR
    }
}

// `push_with` / `flush_with` drain the pre-allocated `emitted` buffer —
// allocation-free after warmup (pinned by counting-allocator tests).
impl crate::ZeroAllocStreaming for StreamingPanako {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SampleRate;
    use crate::classical::testing::{chunk_sizes, landmark_shared_tests, synthetic_audio};
    use alloc::vec;

    landmark_shared_tests!(Panako, StreamingPanako, PanakoConfig);

    #[test]
    fn nan_peak_floor_falls_back_to_the_default_floor() {
        let audio = synthetic_audio(7, 40_000);
        let nan = PanakoConfig {
            min_anchor_mag_db: f32::NAN,
            ..Default::default()
        };
        let expected = Panako::default()
            .extract(&audio, SampleRate::HZ_8000)
            .unwrap();
        assert!(!expected.hashes.is_empty(), "fixture must produce hashes");
        let actual = Panako::new(nan.clone())
            .extract(&audio, SampleRate::HZ_8000)
            .unwrap();
        assert_eq!(actual.hashes, expected.hashes);

        let mut default_stream = StreamingPanako::default();
        let mut nan_stream = StreamingPanako::new(nan);
        let mut a = default_stream.push(&audio).unwrap();
        a.extend(default_stream.flush_complete().unwrap());
        let mut b = nan_stream.push(&audio).unwrap();
        b.extend(nan_stream.flush_complete().unwrap());
        assert!(!a.is_empty());
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_wrong_sample_rate() {
        let mut fp = Panako::default();
        let samples = vec![0.0_f32; 16_000];

        match fp.extract(&samples, SampleRate::HZ_16000) {
            Err(AfpError::UnsupportedSampleRate(16_000)) => {}
            other => panic!("expected UnsupportedSampleRate, got {other:?}"),
        }
    }

    #[test]
    fn rejects_short_audio() {
        let mut fp = Panako::default();
        let samples = vec![0.0_f32; 8_000];

        match fp.extract(&samples, SampleRate::HZ_8000) {
            Err(AfpError::AudioTooShort {
                needed: 16_000,
                got: 8_000,
            }) => {}
            other => panic!("expected AudioTooShort, got {other:?}"),
        }
    }

    #[test]
    fn silence_gives_empty_fingerprint() {
        let mut fp = Panako::default();
        let samples = vec![0.0_f32; 8_000 * 3];

        let fpr = fp.extract(&samples, SampleRate::HZ_8000).unwrap();
        assert_eq!(fpr.frames_per_sec, 62.5);
        assert!(fpr.hashes.is_empty());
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
        // Ordering invariant: sorted by (t_anchor, t_b, t_c).
        for w in fpr.hashes.windows(2) {
            assert!((w[0].t_anchor, w[0].t_b, w[0].t_c) <= (w[1].t_anchor, w[1].t_b, w[1].t_c));
        }
    }

    #[test]
    fn extraction_is_deterministic() {
        let samples = synthetic_audio(0xDEAD, 8_000 * 4);

        let mut fp1 = Panako::default();
        let f1 = fp1.extract(&samples, SampleRate::HZ_8000).unwrap();

        let mut fp2 = Panako::default();
        let f2 = fp2.extract(&samples, SampleRate::HZ_8000).unwrap();

        assert_eq!(f1.hashes, f2.hashes);
    }

    #[test]
    fn different_signals_diverge() {
        let a = synthetic_audio(0x1111, 8_000 * 3);
        let b = synthetic_audio(0x2222, 8_000 * 3);

        let mut fp = Panako::default();
        let fa = fp.extract(&a, SampleRate::HZ_8000).unwrap();
        let fb = fp.extract(&b, SampleRate::HZ_8000).unwrap();
        assert_ne!(fa.hashes, fb.hashes);
    }

    #[test]
    fn pack_triplet_decodes_correctly() {
        let a = Peak {
            t_frame: 100,
            f_bin: 50,
            _pad: 0,
            mag: 0.0,
        };
        let b = Peak {
            t_frame: 110,
            f_bin: 70,
            _pad: 0,
            mag: 0.0,
        };
        let c = Peak {
            t_frame: 130,
            f_bin: 60,
            _pad: 0,
            mag: 0.0,
        };

        let h = pack_triplet(&a, &b, &c);

        let sign = (h >> 30) & 0x3;
        let mag_order = (h >> 28) & 0x3;
        let beta = (h >> 23) & 0x1F;
        let dab = ((h >> 15) & 0xFF) as u8 as i8;
        let dbc = ((h >> 7) & 0xFF) as u8 as i8;

        // f_b (70) >= f_a (50) → sign bit 0 = 1.
        // f_c (60) <  f_b (70) → sign bit 1 = 0.
        assert_eq!(sign, 0b01);
        // All mags equal → top1_idx = 0 (anchor wins by precedence).
        assert_eq!(mag_order, 0);
        // β = round((130-110)/(130-100) * 31) = round(20/30 * 31) = round(20.6) = 21.
        assert_eq!(beta, 21);
        assert_eq!(dab as i32, 20);
        assert_eq!(dbc as i32, -10);
        // Bottom 7 bits reserved.
        assert_eq!(h & 0x7F, 0);
    }

    #[test]
    fn pack_triplet_clamps_large_freq_diffs() {
        let a = Peak {
            t_frame: 0,
            f_bin: 0,
            _pad: 0,
            mag: 0.0,
        };
        let b = Peak {
            t_frame: 5,
            f_bin: 400,
            _pad: 0,
            mag: 0.0,
        };
        let c = Peak {
            t_frame: 10,
            f_bin: 0,
            _pad: 0,
            mag: 0.0,
        };

        let h = pack_triplet(&a, &b, &c);
        let dab = ((h >> 15) & 0xFF) as u8 as i8;
        let dbc = ((h >> 7) & 0xFF) as u8 as i8;
        assert_eq!(dab as i32, 127); // clamped
        assert_eq!(dbc as i32, -127); // clamped
    }

    #[test]
    fn streaming_latency_matches_lookahead() {
        let s = StreamingPanako::default();
        // (96 + 15 + 63) frames * 128 / 8000 * 1000 = 2784 ms.
        assert_eq!(s.latency_ms(), 2_784);
    }

    #[test]
    fn streaming_silence_emits_nothing() {
        let mut s = StreamingPanako::default();
        let zeros = vec![0.0_f32; 8_000 * 4];
        assert!(s.push(&zeros).unwrap().is_empty());
        assert!(s.flush().unwrap().is_empty());
    }

    #[test]
    fn streaming_flush_is_idempotent() {
        // `StreamingFingerprinter::flush` lifecycle contract: a second
        // flush after the stream is drained returns nothing. Pins the
        // `IncrementalPeakDetector` emitted-row cursor at the Panako
        // public API (shared StreamCore with Wang).
        let mut s = StreamingPanako::default();
        let samples = synthetic_audio(0x2D2D, 8_000 * 3);
        let _ = s.push(&samples).unwrap();
        let first = s.flush().unwrap();
        let second = s.flush().unwrap();
        assert!(
            second.is_empty(),
            "second flush returned {} frames after {} in the first",
            second.len(),
            first.len(),
        );
    }

    #[test]
    fn mag_order_picks_largest_of_three() {
        // mag_order = 1 (b largest)
        let a = Peak {
            t_frame: 0,
            f_bin: 10,
            _pad: 0,
            mag: 1.0,
        };
        let b = Peak {
            t_frame: 5,
            f_bin: 20,
            _pad: 0,
            mag: 5.0,
        };
        let c = Peak {
            t_frame: 10,
            f_bin: 15,
            _pad: 0,
            mag: 3.0,
        };
        let h = pack_triplet(&a, &b, &c);
        assert_eq!((h >> 28) & 0x3, 1);

        // mag_order = 2 (c largest)
        let a = Peak {
            t_frame: 0,
            f_bin: 10,
            _pad: 0,
            mag: 1.0,
        };
        let b = Peak {
            t_frame: 5,
            f_bin: 20,
            _pad: 0,
            mag: 2.0,
        };
        let c = Peak {
            t_frame: 10,
            f_bin: 15,
            _pad: 0,
            mag: 9.0,
        };
        let h = pack_triplet(&a, &b, &c);
        assert_eq!((h >> 28) & 0x3, 2);

        // mag_order = 0 (anchor largest)
        let a = Peak {
            t_frame: 0,
            f_bin: 10,
            _pad: 0,
            mag: 9.0,
        };
        let b = Peak {
            t_frame: 5,
            f_bin: 20,
            _pad: 0,
            mag: 2.0,
        };
        let c = Peak {
            t_frame: 10,
            f_bin: 15,
            _pad: 0,
            mag: 3.0,
        };
        let h = pack_triplet(&a, &b, &c);
        assert_eq!((h >> 28) & 0x3, 0);
    }

    #[test]
    fn sign_bit_combinations() {
        // Both descending: f_b < f_a, f_c < f_b → sign = 0b00
        let a = Peak {
            t_frame: 0,
            f_bin: 100,
            _pad: 0,
            mag: 0.0,
        };
        let b = Peak {
            t_frame: 5,
            f_bin: 80,
            _pad: 0,
            mag: 0.0,
        };
        let c = Peak {
            t_frame: 10,
            f_bin: 60,
            _pad: 0,
            mag: 0.0,
        };
        assert_eq!((pack_triplet(&a, &b, &c) >> 30) & 0x3, 0b00);

        // Both ascending: f_b > f_a, f_c > f_b → sign = 0b11
        let a = Peak {
            t_frame: 0,
            f_bin: 100,
            _pad: 0,
            mag: 0.0,
        };
        let b = Peak {
            t_frame: 5,
            f_bin: 120,
            _pad: 0,
            mag: 0.0,
        };
        let c = Peak {
            t_frame: 10,
            f_bin: 140,
            _pad: 0,
            mag: 0.0,
        };
        assert_eq!((pack_triplet(&a, &b, &c) >> 30) & 0x3, 0b11);
    }

    #[test]
    fn beta_saturates_near_extremes() {
        // β ≈ 31 when t_b is right after t_a (ratio (t_c - t_b)/(t_c - t_a) → 1).
        let a = Peak {
            t_frame: 0,
            f_bin: 0,
            _pad: 0,
            mag: 0.0,
        };
        let b = Peak {
            t_frame: 1,
            f_bin: 5,
            _pad: 0,
            mag: 0.0,
        };
        let c = Peak {
            t_frame: 95,
            f_bin: 8,
            _pad: 0,
            mag: 0.0,
        };
        let h = pack_triplet(&a, &b, &c);
        let beta = (h >> 23) & 0x1F;
        assert!(beta >= 30, "beta should saturate near 31, got {beta}");

        // β ≈ 0 when t_b is just before t_c.
        let a = Peak {
            t_frame: 0,
            f_bin: 0,
            _pad: 0,
            mag: 0.0,
        };
        let b = Peak {
            t_frame: 90,
            f_bin: 5,
            _pad: 0,
            mag: 0.0,
        };
        let c = Peak {
            t_frame: 91,
            f_bin: 8,
            _pad: 0,
            mag: 0.0,
        };
        let h = pack_triplet(&a, &b, &c);
        let beta = (h >> 23) & 0x1F;
        assert!(beta <= 1, "beta should saturate near 0, got {beta}");
    }

    #[test]
    fn streaming_offline_equivalence() {
        let samples = synthetic_audio(0xBEEF, 8_000 * 6);

        let mut offline = Panako::default();
        let off = offline.extract(&samples, SampleRate::HZ_8000).unwrap();

        let mut streaming = StreamingPanako::default();
        let mut online: Vec<PanakoHash> = Vec::new();
        let mut cursor = 0;
        for n in chunk_sizes(0xCAFE, samples.len(), 4_000) {
            let end = cursor + n;
            online.extend(
                streaming
                    .push(&samples[cursor..end])
                    .unwrap()
                    .into_iter()
                    .map(|(_, h)| h),
            );
            cursor = end;
        }
        online.extend(streaming.flush().unwrap().into_iter().map(|(_, h)| h));

        let mut a = off.hashes;
        let mut b = online;
        a.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
        b.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
        assert_eq!(a.len(), b.len(), "hash count mismatch");
        assert_eq!(a, b, "hash sequences differ");
    }

    #[test]
    fn streaming_state_stays_bounded_under_long_input() {
        // Same shape as the Wang invariant test: 30 s of audio in
        // 256-sample chunks, peak-tracked ceilings on every buffer.
        let secs = 30usize;
        let samples = synthetic_audio(11, SR as usize * secs);
        let chunk = 256usize;

        let mut s = StreamingPanako::default();
        // One waiting candidate per box of the picker, across the spectrum.
        let max_waiting = (N_FFT / 2 + 1).div_ceil(PEAK_NEIGHBOURHOOD + 1);

        let mut peak_carry = 0usize;
        let mut peak_waiting = 0usize;
        let mut peak_bucket_pending = 0usize;
        let mut peak_anchors = 0usize;

        let mut start = 0usize;
        while start < samples.len() {
            let end = (start + chunk).min(samples.len());
            let _ = s.push(&samples[start..end]).unwrap();
            peak_carry = peak_carry.max(s.core.sample_carry.len());
            peak_waiting = peak_waiting.max(s.core.scan.n_waiting());
            peak_bucket_pending = peak_bucket_pending.max(s.core.bucket_pending.len());
            peak_anchors = peak_anchors.max(s.core.pending_anchors.len());

            assert!(s.core.sample_carry.len() < N_FFT);
            assert!(s.core.scan.n_waiting() <= max_waiting);
            start = end;
        }

        // target_zone_t=96 frames ≈ 1.54 s of bucket coverage at 62.5
        // fps; peaks_per_sec=30 → ~46 anchors at peak.
        assert!(peak_waiting > 0, "no candidate ever waited");
        assert!(peak_carry < N_FFT, "peak_carry {peak_carry}");
        assert!(
            peak_bucket_pending <= 3,
            "bucket_pending peaked at {peak_bucket_pending} (steady state should be ≤ 2)",
        );
        assert!(
            peak_anchors <= 60,
            "pending_anchors peaked at {peak_anchors} (expected ≤ 60)",
        );

        let _ = s.flush().unwrap();
        assert_eq!(s.core.bucket_pending.len(), 0);
        assert_eq!(s.core.pending_anchors.len(), 0);
    }

    // Direct unit tests for `emit_finalized_anchors`.
    //
    // Same re-queue invariant as the wang.rs counterpart. See the
    // comment block there for motivation; this is the Panako
    // mirror. Panako's `last_target_frame = t + (target_zone_t - 1)`
    // (strict `dt < target_zone_t`).

    fn panako_anchor_with_target(
        t_frame: u32,
        f_bin: u16,
        target_t: u32,
        target_f: u16,
    ) -> stream::PendingAnchor {
        // Two targets so that the triplet emission (which iterates over
        // `(b, c)` pairs) produces at least one hash.
        stream::PendingAnchor {
            peak: Peak {
                t_frame,
                f_bin,
                _pad: 0,
                mag: 1.0,
            },
            targets: vec![
                Peak {
                    t_frame: target_t,
                    f_bin: target_f,
                    _pad: 0,
                    mag: 0.9,
                },
                Peak {
                    t_frame: target_t + 1,
                    f_bin: target_f + 1,
                    _pad: 0,
                    mag: 0.8,
                },
            ],
        }
    }

    /// Bucket index for a frame at the Panako default rate
    /// (`FRAMES_PER_SEC = 62.5`).
    fn panako_bucket_of(t_frame: u32) -> i64 {
        (t_frame as f32 / FRAMES_PER_SEC) as i64
    }

    #[test]
    fn panako_emit_finalized_anchors_emits_all_when_zones_covered() {
        // Three anchors, all of whose target zones are covered.
        // Panako default `target_zone_t = 96` → last_target_frame
        // = t_frame + 95.
        let mut s = StreamingPanako::default();
        // t=0 → last target frame 95 → bucket 1
        s.core
            .pending_anchors
            .push_back(panako_anchor_with_target(0, 10, 10, 12));
        // t=5 → last target frame 100 → bucket 1
        s.core
            .pending_anchors
            .push_back(panako_anchor_with_target(5, 20, 15, 22));
        // t=100 → last target frame 195 → bucket 3
        s.core
            .pending_anchors
            .push_back(panako_anchor_with_target(100, 30, 110, 32));
        s.core.last_finalized_bucket = panako_bucket_of(195);

        s.core.emitted.clear();
        s.core.emit_finalized_anchors(s.peak_cfg(), |a, c, o| {
            let (heap, scratch) = (&mut s.emit_heap, &mut s.emit_scratch);
            StreamingPanako::emit_anchor(a, c, o, heap, scratch)
        });
        assert_eq!(s.core.emitted.len(), 3);
        assert!(s.core.pending_anchors.is_empty());
    }

    #[test]
    fn panako_emit_finalized_anchors_re_queues_unfinalised() {
        // Two anchors; only the first is covered. The second must
        // remain in `pending_anchors` after the emit.
        let mut s = StreamingPanako::default();
        s.core
            .pending_anchors
            .push_back(panako_anchor_with_target(0, 10, 10, 12));
        s.core
            .pending_anchors
            .push_back(panako_anchor_with_target(100, 30, 110, 32));
        // Only cover bucket 1 (last target frame ≤ 95).
        s.core.last_finalized_bucket = 1;

        s.core.emitted.clear();
        s.core.emit_finalized_anchors(s.peak_cfg(), |a, c, o| {
            let (heap, scratch) = (&mut s.emit_heap, &mut s.emit_scratch);
            StreamingPanako::emit_anchor(a, c, o, heap, scratch)
        });
        assert_eq!(s.core.emitted.len(), 1);
        assert_eq!(s.core.pending_anchors.len(), 1);
        assert_eq!(s.core.pending_anchors.front().unwrap().peak.t_frame, 100);
    }

    #[test]
    fn panako_emit_finalized_anchors_idempotent_under_repeated_calls() {
        // With one anchor covered, two consecutive calls must emit
        // the same hashes (no double-emit, no lost anchor).
        let mut s = StreamingPanako::default();
        s.core
            .pending_anchors
            .push_back(panako_anchor_with_target(0, 10, 10, 12));
        s.core.last_finalized_bucket = panako_bucket_of(95);

        s.core.emitted.clear();
        s.core.emit_finalized_anchors(s.peak_cfg(), |a, c, o| {
            let (heap, scratch) = (&mut s.emit_heap, &mut s.emit_scratch);
            StreamingPanako::emit_anchor(a, c, o, heap, scratch)
        });
        let first_len = s.core.emitted.len();
        s.core.emitted.clear();
        s.core.emit_finalized_anchors(s.peak_cfg(), |a, c, o| {
            let (heap, scratch) = (&mut s.emit_heap, &mut s.emit_scratch);
            StreamingPanako::emit_anchor(a, c, o, heap, scratch)
        });
        let second_len = s.core.emitted.len();
        assert_eq!(first_len, 1);
        assert_eq!(second_len, 0);
        assert!(s.core.pending_anchors.is_empty());
    }

    // Public API contract pins. See wang.rs for motivation.

    #[test]
    fn public_api_name_and_config_match_documented_values() {
        let fp = Panako::default();
        assert_eq!(fp.name(), "panako-v2");
        assert_eq!(fp.required_sample_rate(), SampleRate::HZ_8000);
        assert_eq!(fp.min_samples(), 16_000);

        let s = StreamingPanako::default();
        assert_eq!(s.latency_ms(), 2_784);
    }

    // ── Backward-compat (& forward-safe) constructor clamping tests ──

    #[test]
    fn default_config_is_unchanged_by_guard_clamps() {
        let fp = Panako::default();
        assert_eq!(fp.config().fan_out, 5);
        assert_eq!(fp.config().target_zone_t, 96);
        assert_eq!(fp.config().peaks_per_sec, 30);
    }

    #[test]
    fn zero_target_zone_is_clamped_to_one_not_underflow() {
        let cfg = PanakoConfig {
            target_zone_t: 0,
            fan_out: 0,
            ..PanakoConfig::default()
        };
        let fp = Panako::new(cfg);
        assert_eq!(fp.config().target_zone_t, 1);
        assert_eq!(fp.config().fan_out, 1);
    }

    #[test]
    fn streaming_default_config_is_unchanged_by_guard_clamps() {
        let s = StreamingPanako::default();
        let cfg = s.config();
        assert_eq!(cfg.fan_out, 5);
        assert_eq!(cfg.target_zone_t, 96);
        assert_eq!(cfg.peaks_per_sec, 30);
    }

    #[test]
    fn streaming_reset_clears_all_state() {
        let mut s = StreamingPanako::default();
        let samples = synthetic_audio(0xFEED, 8_000 * 5);
        let before = s.push(&samples).unwrap();
        assert!(!before.is_empty(), "should produce hashes");

        s.reset();
        assert!(s.push(&[]).unwrap().is_empty(), "reset should clear state");
        let after_reset = s.push(&samples).unwrap();
        assert!(!after_reset.is_empty());
        assert_eq!(
            before, after_reset,
            "reset+replay must produce identical hashes"
        );
    }

    // ── Performance regression: zero-alloc push_with contract ──

    #[test]
    fn push_with_matches_push_output_count() {
        let mut a = StreamingPanako::default();
        let mut b = StreamingPanako::default();
        let samples = synthetic_audio(0xABCD, 8_000 * 5);

        let via_push = a.push(&samples).unwrap();
        let mut via_cb: Vec<(TimestampMs, PanakoHash)> = Vec::new();
        let n = b.push_with(&samples, |t, f| via_cb.push((t, *f))).unwrap();
        let via_flush = b.flush().unwrap();
        let flush_len = via_flush.len();
        via_cb.extend(via_flush);

        let mut all_via_push = via_push;
        all_via_push.extend(a.flush().unwrap());

        assert_eq!(n + flush_len, all_via_push.len());
        assert_eq!(
            via_cb, all_via_push,
            "push_with must emit exactly what push+flush emits"
        );
    }

    #[test]
    fn flush_with_matches_flush_output() {
        let mut a = StreamingPanako::default();
        let mut b = StreamingPanako::default();
        let samples = synthetic_audio(0xF00D, 8_000 * 5);
        let _ = a.push(&samples).unwrap();
        let _ = b.push(&samples).unwrap();

        let via_flush = a.flush().unwrap();
        let mut via_cb: Vec<(TimestampMs, PanakoHash)> = Vec::new();
        let n = b.flush_with(|t, f| via_cb.push((t, *f))).unwrap();

        assert_eq!(n, via_flush.len());
        assert_eq!(via_cb, via_flush);
    }

    #[test]
    fn complete_callback_matches_offline_across_chunk_sizes() {
        let samples = synthetic_audio(0xF01, 18_000);
        let mut expected = Panako::default()
            .extract(&samples, SampleRate::HZ_8000)
            .unwrap()
            .hashes;
        assert!(!expected.is_empty());
        expected.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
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
            actual.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
            assert_eq!(actual, expected, "chunk={chunk}");
        }
    }

    // ── OOM protection: max_input_samples enforcement ──

    #[test]
    fn input_larger_than_max_is_rejected() {
        let cfg = PanakoConfig {
            max_input_samples: Some(1_000),
            ..PanakoConfig::default()
        };
        let mut fp = Panako::new(cfg);
        let samples = vec![0.0_f32; 2_000];

        let err = fp.extract(&samples, SampleRate::HZ_8000).unwrap_err();
        assert!(matches!(err, AfpError::InputTooLarge { .. }));
    }

    // ── Progress callback tests ──

    #[test]
    fn legacy_flush_fewer_hashes_than_offline_at_18000_samples() {
        let samples = synthetic_audio(0xF01, 18_000);
        let mut offline = Panako::default();
        let off = offline.extract(&samples, SampleRate::HZ_8000).unwrap();

        let mut streaming = StreamingPanako::default();
        let mut legacy: Vec<PanakoHash> = streaming
            .push(&samples)
            .unwrap()
            .into_iter()
            .map(|(_, h)| h)
            .collect();
        legacy.extend(streaming.flush().unwrap().into_iter().map(|(_, h)| h));

        assert!(legacy.len() < off.hashes.len());
    }

    #[test]
    fn flush_complete_matches_offline_at_18000_samples() {
        let samples = synthetic_audio(0xF01, 18_000);
        let mut offline = Panako::default();
        let off = offline.extract(&samples, SampleRate::HZ_8000).unwrap();

        let mut streaming = StreamingPanako::default();
        let mut online: Vec<PanakoHash> = streaming
            .push(&samples)
            .unwrap()
            .into_iter()
            .map(|(_, h)| h)
            .collect();
        online.extend(
            streaming
                .flush_complete()
                .unwrap()
                .into_iter()
                .map(|(_, h)| h),
        );

        let mut a = off.hashes;
        let mut b = online;
        a.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
        b.sort_unstable_by_key(|h| (h.t_anchor, h.t_b, h.t_c, h.hash));
        assert_eq!(a, b);
    }
}
