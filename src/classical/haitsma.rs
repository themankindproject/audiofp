//! Haitsma–Kalker / Philips robust hash.
//!
//! Reference: Haitsma, J. & Kalker, T. "A Highly Robust Audio
//! Fingerprinting System." Proceedings of the 3rd International
//! Conference on Music Information Retrieval (ISMIR), Paris, France,
//! 2002. <https://www.ismir.net/resources/ismir-conferences/>
//!
//! # Patent status
//!
//! Philips filed related patents on multimedia fingerprinting
//! (US20020178410A1, US20060075237A1, US20060041753A1 by Haitsma/Kalker).
//! These are either expired, abandoned, or never granted as utility
//! patents covering the specific band-energy sign-bit algorithm described
//! in the ISMIR 2002 paper. The algorithm as published is in the public
//! domain and free to use commercially worldwide.
//!
//! The closest granted patent (US7174293B2, "Audio identification system
//! and method", Iceberg Industries) expired 2022-02-10 and was assigned
//! to a different entity with different claims.
//!
//!
//! Algorithm:
//!
//! 1. Resample the input to 5 kHz mono *(caller's responsibility)*.
//! 2. Take a Hann-windowed STFT with `n_fft = 2048`, `hop = 64`
//!    (≈78.125 frames/s).
//! 3. Sum power across **33 logarithmically-spaced bands** from 300 Hz
//!    to 2000 Hz → `E[n][b]`.
//! 4. For each frame `n ≥ 1` and band index `b ∈ {0..=31}` emit one bit:
//!
//!    ```text
//!    F[n][b] = ((E[n][b] − E[n][b+1]) − (E[n−1][b] − E[n−1][b+1])) > 0
//!    ```
//!
//! 5. Pack the 32 bits per frame into a `u32` with band 0 in the most
//!    significant bit (the spec's "MSB-zero" ordering) and band 31 in
//!    the least significant.
//!
//! ## Divergence from the paper
//!
//! The bit-packing order in this implementation (band 0 → bit 31,
//! "MSB-zero") is **not** the natural band-index order described in
//! the Haitsma & Kalker 2002 paper. The paper packs bands in their
//! natural index order. This is a deliberate, stable divergence — the
//! `haitsma-v1` hash layout in [`Haitsma::name`] is part of the crate's
//! versioned contract, and changing it would invalidate every
//! persisted `haitsma-v1` fingerprint. Callers porting an existing
//! Haitsma database must convert each 32-bit frame with
//! `u32::reverse_bits()` (band 0 lands in bit 0); neither XOR with
//! `0xFFFF_FFFF` nor `swap_bytes` produces the paper's natural order.

use alloc::vec;
use alloc::vec::Vec;

use libm::powf;

use crate::dsp::lane_fft::LANES;
use crate::dsp::stft::{ShortTimeFFT, StftConfig};
use crate::dsp::windows::WindowKind;
use crate::{Fingerprinter, Result, SampleRate, StreamingFingerprinter, TimestampMs};

/// All bit-frames produced by [`Haitsma`] over an audio buffer.
///
/// Each `u32` in `frames` represents one STFT frame as 32 sign-difference
/// bits. Band `b` is stored in bit `31 - b` (the "MSB-zero" layout — band
/// 0 in the most significant bit, band 31 in the least; see the module
/// docs on the deliberate divergence from the paper). Bit `31 - b` is `1`
/// when the energy in band `b` exceeds the energy in band `b+1` at that
/// frame, relative to the previous frame. Two fingerprints are compared
/// by computing the **Bit Error Rate** (Hamming distance / 32) at the
/// best alignment.
///
/// # Ordering invariant
///
/// `frames` are in strict temporal order — `frames[i]` corresponds to
/// STFT frame `i + 1` (frame 0 is consumed as the "previous" reference).
///
/// # Typical output size
///
/// At 78.125 fps the fingerprint produces **312 bytes per second**
/// (`78.125 × 4 bytes`). A 30 s clip yields ~2 344 frames (~9 KB).
#[derive(Clone, Debug)]
pub struct HaitsmaFingerprint {
    /// One `u32` per STFT frame from `n=1` onwards. Bit `31 - k` encodes
    /// the sign of `E[k](n) − E[k+1](n) − (E[k](n−1) − E[k+1](n−1))`.
    pub frames: Vec<u32>,
    /// Frame rate of the underlying STFT — always 78.125 for `haitsma-v1`
    /// (`5000 / 64`).
    pub frames_per_sec: f32,
}

/// Tunable parameters for [`Haitsma`].
///
/// Always construct with FRU so future additive fields stay compatible:
/// `HaitsmaConfig { fmin: 400.0, ..Default::default() }`.
#[derive(Clone, Debug)]
pub struct HaitsmaConfig {
    /// Lowest band edge in Hz. Default 300.
    pub fmin: f32,
    /// Highest band edge in Hz. Default 2000.
    pub fmax: f32,
    /// Maximum input sample count accepted by [`extract`]. `None` disables
    /// the check. Default: 9_000_000 (30 minutes at 5 kHz).
    ///
    /// [`extract`]: Haitsma::extract
    pub max_input_samples: Option<usize>,
    /// Maximum samples accepted in a single streaming `push`. `None`
    /// disables (default). Excess samples are dropped.
    pub max_push_samples: Option<usize>,
}

impl Default for HaitsmaConfig {
    fn default() -> Self {
        Self {
            fmin: 300.0,
            fmax: 2_000.0,
            max_input_samples: Some(30 * 60 * HAITSMA_SR as usize),
            max_push_samples: None,
        }
    }
}

const HAITSMA_N_FFT: usize = 2048;
const HAITSMA_HOP: usize = 64;
const HAITSMA_SR: u32 = 5_000;
const HAITSMA_FRAMES_PER_SEC: f32 = HAITSMA_SR as f32 / HAITSMA_HOP as f32;
const HAITSMA_N_BANDS: usize = 33;

/// Sentinel value meaning "this FFT bin falls outside the band range".
const NO_BAND: u8 = u8::MAX;

/// Haitsma–Kalker offline fingerprinter.
///
/// # Example
///
/// ```
/// # fn main() -> audiofp::Result<()> {
/// use audiofp::{Fingerprinter, SampleRate};
/// use audiofp::classical::Haitsma;
///
/// let mut fp = Haitsma::default();
/// let samples = vec![0.0_f32; 5_000 * 3];
///
/// // Wrong rate is rejected immediately.
/// assert!(fp.extract(&samples, SampleRate::HZ_8000).is_err());
///
/// let fpr = fp.extract(&samples, SampleRate::HZ_5000)?;
/// assert_eq!(fpr.frames_per_sec, 78.125);
/// // Silence → all-zero hash frames (no band differences).
/// for &h in &fpr.frames {
///     assert_eq!(h, 0);
/// }
/// # Ok(())
/// # }
/// ```
pub struct Haitsma {
    cfg: HaitsmaConfig,
    stft: ShortTimeFFT,
    /// Precomputed contiguous bin ranges for each band. `band_ranges[b] =
    /// (start_bin, end_bin)` (exclusive end). Eliminates per-bin branching
    /// in the energy accumulation loop and enables SIMD auto-vectorization.
    band_ranges: Vec<(usize, usize)>,
    /// Reused power spectra of up to eight frames (`LANES · n_bins`
    /// elements) across `extract` calls, one row per frame.
    power_buf: Vec<f32>,
}

impl core::fmt::Debug for Haitsma {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Haitsma")
            .field("config", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl Default for Haitsma {
    fn default() -> Self {
        Self::new(HaitsmaConfig::default())
    }
}

impl Haitsma {
    /// Build a Haitsma extractor with the given config.
    ///
    /// # Panics
    ///
    /// Panics if `cfg.fmin <= 0`, `cfg.fmax <= cfg.fmin`, or
    /// `cfg.fmax >= HAITSMA_SR / 2` (above Nyquist). Use [`try_new`]
    /// for a fallible alternative.
    ///
    /// [`try_new`]: Haitsma::try_new
    #[must_use]
    pub fn new(cfg: HaitsmaConfig) -> Self {
        Self::try_new(cfg).expect("invalid HaitsmaConfig (see AfpError::Config)")
    }

    /// Fallible constructor — returns [`AfpError::Config`](crate::AfpError::Config) on invalid
    /// `fmin`/`fmax`/Nyquist instead of panicking.
    ///
    /// # Errors
    ///
    /// [`AfpError::Config`](crate::AfpError::Config) when `cfg.fmin` is not
    /// positive, `cfg.fmax <= cfg.fmin`, `cfg.fmax` is at or above Nyquist,
    /// or the band layout leaves an FFT bin range empty.
    pub fn try_new(cfg: HaitsmaConfig) -> crate::Result<Self> {
        let (cfg, stft, band_ranges) = front_end(cfg)?;
        Ok(Self {
            cfg,
            stft,
            band_ranges,
            power_buf: Vec::new(),
        })
    }
}

/// Sanitised config, STFT, and per-band `(start, end)` bin ranges.
type FrontEnd = (HaitsmaConfig, ShortTimeFFT, Vec<(usize, usize)>);

/// Shared constructor body for [`Haitsma`] and [`StreamingHaitsma`]:
/// validate the band range, sanitise the limits, and build the STFT and
/// band table.
///
/// `Some(0)` limits are bumped to `Some(1)`, as Wang and Panako do: a zero
/// `max_push_samples` would make every streaming `push` silently yield no
/// frames.
fn front_end(mut cfg: HaitsmaConfig) -> crate::Result<FrontEnd> {
    if cfg.fmin <= 0.0 || cfg.fmin.is_nan() {
        return Err(crate::AfpError::Config("fmin must be positive".into()));
    }
    if cfg.fmax <= cfg.fmin || cfg.fmax.is_nan() {
        return Err(crate::AfpError::Config("fmax must exceed fmin".into()));
    }
    if cfg.fmax >= HAITSMA_SR as f32 / 2.0 {
        return Err(crate::AfpError::Config(alloc::format!(
            "fmax must be below Nyquist ({} Hz)",
            HAITSMA_SR / 2
        )));
    }

    let stft = ShortTimeFFT::new(StftConfig {
        n_fft: HAITSMA_N_FFT,
        hop: HAITSMA_HOP,
        window: WindowKind::Hann,
        center: false,
    });

    if cfg.max_input_samples == Some(0) {
        cfg.max_input_samples = Some(1);
    }
    if cfg.max_push_samples == Some(0) {
        cfg.max_push_samples = Some(1);
    }
    let bin_to_band = build_bin_to_band(&cfg, stft.n_bins());
    ensure_all_bands_have_bins(&bin_to_band)?;
    let band_ranges = build_band_ranges(&bin_to_band);
    Ok((cfg, stft, band_ranges))
}

/// Progress callback reporting interval for Haitsma (78.125 fps):
/// every 39 frames ≈ 500 ms of audio.
const HAITSMA_PROGRESS_INTERVAL: usize = 39;

impl Haitsma {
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
    ///
    /// # Panics
    ///
    /// Panics only if the internal STFT scratch buffer is inconsistent with
    /// the configured FFT size (a bug, not input-dependent), or if
    /// `progress` itself panics.
    pub fn extract_with_progress<F: FnMut(f32)>(
        &mut self,
        samples: &[f32],
        rate: SampleRate,
        mut progress: F,
    ) -> Result<HaitsmaFingerprint> {
        crate::classical::landmark_common::check_extract_preamble(
            samples,
            rate,
            HAITSMA_SR,
            self.min_samples(),
            self.cfg.max_input_samples,
        )?;

        progress(0.0);

        let n_frames = self.stft.n_frames(samples.len());
        if n_frames < 2 {
            progress(1.0);
            return Ok(HaitsmaFingerprint {
                frames: Vec::new(),
                frames_per_sec: HAITSMA_FRAMES_PER_SEC,
            });
        }

        let n_bins = self.stft.n_bins();
        if self.power_buf.len() != LANES * n_bins {
            self.power_buf.resize(LANES * n_bins, 0.0);
        }

        let total_frames = n_frames;
        let interval = HAITSMA_PROGRESS_INTERVAL;

        // The output vector itself: one allocation per call, moved into the
        // returned fingerprint.
        let mut frames = Vec::with_capacity(total_frames.saturating_sub(1));

        let hop = HAITSMA_HOP;
        let n_fft = HAITSMA_N_FFT;
        let mut prev_energy: Option<[f32; HAITSMA_N_BANDS]> = None;
        // Up to eight frames share one eight-lane transform; each row is
        // bit-identical to one frame at a time and is consumed in order.
        let mut first = 0;
        while first < n_frames {
            let batch = (n_frames - first).min(LANES);
            let windows: [&[f32]; LANES] = core::array::from_fn(|j| {
                let start = (first + j.min(batch - 1)) * hop;
                &samples[start..start + n_fft]
            });
            let rows = &mut self.power_buf[..batch * n_bins];
            self.stft
                .process_frames_power(&windows[..batch], rows)
                .expect("power_buf holds batch * n_bins values and frames are exactly n_fft");
            for (f, row) in (first..).zip(rows.chunks_exact(n_bins)) {
                let e = band_energies(row, &self.band_ranges);
                if let Some(prev) = prev_energy {
                    frames.push(pack_frame_bits(&e, &prev));
                }
                prev_energy = Some(e);

                if (f + 1) % interval == 0 {
                    progress((f + 1) as f32 / total_frames as f32);
                }
            }
            first += batch;
        }
        progress(1.0);

        Ok(HaitsmaFingerprint {
            frames,
            frames_per_sec: HAITSMA_FRAMES_PER_SEC,
        })
    }
}

impl Fingerprinter for Haitsma {
    type Output = HaitsmaFingerprint;
    type Config = HaitsmaConfig;

    fn name(&self) -> &'static str {
        "haitsma-v1"
    }

    fn config(&self) -> &Self::Config {
        &self.cfg
    }

    fn required_sample_rate(&self) -> SampleRate {
        // HAITSMA_SR is a compile-time constant; unwrap is trivially safe.
        SampleRate::new(HAITSMA_SR).expect("HAITSMA_SR is non-zero")
    }

    fn min_samples(&self) -> usize {
        HAITSMA_SR as usize * 2
    }

    fn extract(&mut self, samples: &[f32], rate: SampleRate) -> Result<Self::Output> {
        self.extract_with_progress(samples, rate, |_| {})
    }
}

/// Sum one power-spectrum row into the 33 Haitsma band energies.
/// Shared by the offline extractor and the streaming push path (whose
/// loops were identical). Kept scalar: the ranges are short and
/// non-contiguous, so this stays a plain sum — the SIMD site remains
/// `pack_frame_bits`.
#[inline]
fn band_energies(power_row: &[f32], band_ranges: &[(usize, usize)]) -> [f32; HAITSMA_N_BANDS] {
    let mut e = [0.0_f32; HAITSMA_N_BANDS];
    for (b, &(start, end)) in band_ranges.iter().enumerate() {
        e[b] = power_row[start..end].iter().sum();
    }
    e
}

/// Pack 32 sign bits comparing band-difference deltas between frame `n`
/// and frame `n−1`.
#[inline]
fn pack_frame_bits(curr: &[f32; HAITSMA_N_BANDS], prev: &[f32; HAITSMA_N_BANDS]) -> u32 {
    // SIMD loop assumes 4 chunks × 8 lanes = 32 bits from 33 bands.
    // If HAITSMA_N_BANDS ever changes, this function must be updated.
    debug_assert_eq!(
        HAITSMA_N_BANDS,
        4 * 8 + 1,
        "pack_frame_bits assumes 33 bands (4 SIMD chunks x 8 lanes + 1)"
    );

    let mut hash = 0_u32;

    // Vectorize the band-difference computation using f32x8.
    // Compute all 32 diffs in 4 SIMD iterations, then extract sign bits.
    // Each iteration reads curr[off..off+8] and curr[off+1..off+9] to
    // compute 8 adjacent-band differences from the 33-band array.
    use crate::dsp::simd::load8;
    use wide::f32x8;

    let zero = f32x8::ZERO;
    for chunk in 0..4 {
        let off = chunk * 8;
        let curr_lo = load8(curr, off);
        let curr_hi = load8(curr, off + 1);
        let prev_lo = load8(prev, off);
        let prev_hi = load8(prev, off + 1);

        // diff[i] = (curr[i] - curr[i+1]) - (prev[i] - prev[i+1])
        let diff = (curr_lo - curr_hi) - (prev_lo - prev_hi);

        // `simd_gt` uses GreaterThanOrdered (NaN and signed zero compare
        // false), matching the previous scalar `d > 0.0` exactly, and
        // `> 0.0` is an exact IEEE comparison, so the mask is bit-identical
        // on every target. `to_bitmask` sets bit `i` iff lane `i` is
        // positive, with the same lane->bit convention on AVX and the
        // scalar/SSE fallback — so this is cross-platform deterministic.
        let bm = diff.simd_gt(zero).to_bitmask() as u8;

        // Band at offset+i maps to hash bit (31 - off - i). Reversing the
        // 8-bit lane mask (lane i -> bit 7-i) places lane i at bit
        // (24 - off) + (7 - i) = 31 - off - i after the shift.
        hash |= (bm.reverse_bits() as u32) << (24 - off);
    }

    hash
}

/// Precompute contiguous bin ranges for each band.
/// `band_ranges[b] = (first_bin_inclusive, last_bin_exclusive)` for band b.
fn build_band_ranges(bin_to_band: &[u8]) -> Vec<(usize, usize)> {
    let mut ranges = vec![(0usize, 0usize); HAITSMA_N_BANDS];
    let mut found_start = [false; HAITSMA_N_BANDS];
    for (i, &b) in bin_to_band.iter().enumerate() {
        if b != NO_BAND {
            let band = b as usize;
            if !found_start[band] {
                ranges[band].0 = i;
                found_start[band] = true;
            }
            ranges[band].1 = i + 1;
        }
    }
    ranges
}

/// Compute the FFT-bin → band-index lookup table.
///
/// 33 bands defined by 34 logarithmically-spaced edges from `fmin` to
/// `fmax`. Bin `i`'s frequency is `i · sr / n_fft`. A bin in
/// `[edge_b, edge_{b+1})` is mapped to band `b`. Bins outside the range
/// are mapped to `NO_BAND` (255).
fn build_bin_to_band(cfg: &HaitsmaConfig, n_bins: usize) -> Vec<u8> {
    let n_edges = HAITSMA_N_BANDS + 1;
    let mut edges = [0.0_f32; HAITSMA_N_BANDS + 1];
    let ratio = cfg.fmax / cfg.fmin;
    for (k, e) in edges.iter_mut().enumerate() {
        let frac = k as f32 / HAITSMA_N_BANDS as f32;
        *e = cfg.fmin * powf(ratio, frac);
    }

    let bin_hz = HAITSMA_SR as f32 / HAITSMA_N_FFT as f32;

    let mut out = Vec::with_capacity(n_bins);
    for i in 0..n_bins {
        let f = i as f32 * bin_hz;
        if f < edges[0] || f >= edges[n_edges - 1] {
            out.push(NO_BAND);
            continue;
        }
        // Linear scan is fine — only 33 edges.
        let mut found = NO_BAND;
        for b in 0..HAITSMA_N_BANDS {
            if f >= edges[b] && f < edges[b + 1] {
                found = b as u8;
                break;
            }
        }
        out.push(found);
    }
    out
}

/// Reject a `fmin..fmax` range so narrow that some band receives no FFT bin.
///
/// A band with no bins contributes `0.0` energy forever, so the whole
/// sub-fingerprint degenerates to a constant (often all-zero) value and
/// two unrelated recordings compare with BER 0 — a universal false
/// positive. The default range covers every band; the in-file
/// `band_lookup_table_covers_in_band_frequencies` test pins that for the
/// default only, so `try_new` must enforce it for caller-supplied configs.
fn ensure_all_bands_have_bins(bin_to_band: &[u8]) -> crate::Result<()> {
    let mut hit = [false; HAITSMA_N_BANDS];
    for &b in bin_to_band {
        if b != NO_BAND {
            hit[b as usize] = true;
        }
    }
    for (band, &covered) in hit.iter().enumerate() {
        if !covered {
            return Err(crate::AfpError::Config(alloc::format!(
                "fmin/fmax range is too narrow: band {band} of {HAITSMA_N_BANDS} \
                 receives no FFT bin; widen the range so every band spans at \
                 least one {:.1} Hz bin",
                HAITSMA_SR as f32 / HAITSMA_N_FFT as f32,
            )));
        }
    }
    Ok(())
}

/// Streaming Haitsma–Kalker fingerprinter.
///
/// Trivially incremental: each output bit-frame depends only on the
/// current and previous frames' band energies, so we just keep one
/// previous-frame energy vector. No spectrogram window, no peak picker,
/// no per-second adaptive threshold. Per-push CPU cost is proportional
/// to the number of new samples, independent of total stream length,
/// and latency is bounded by the STFT window length (`n_fft / sr ≈
/// 410 ms`) — much lower than the landmark extractors.
///
/// Output is bit-exactly equivalent to [`Haitsma::extract`].
pub struct StreamingHaitsma {
    cfg: HaitsmaConfig,

    stft: ShortTimeFFT,
    /// Input samples not yet consumed by a frame. Allocated once and never
    /// grown (see [`PUSH_BLOCK`](crate::pcm::PUSH_BLOCK)).
    sample_carry: Vec<f32>,
    /// Precomputed contiguous bin ranges for each band.
    band_ranges: Vec<(usize, usize)>,

    /// Power spectra of up to eight frames, one `n_bins` row each.
    frame_power: Vec<f32>,

    /// Whether we've seen any frame at all (frame 0 has no hash but we
    /// still need its band energies as the "prev" for frame 1).
    has_prev: bool,
    prev_energy: [f32; HAITSMA_N_BANDS],

    /// Next absolute frame index whose hash hasn't been emitted yet
    /// (1-based — frame 0 has no hash).
    next_frame_idx: u32,

    /// Output frames produced but not yet drained (incremental push).
    pending: Vec<(TimestampMs, u32)>,
}

impl core::fmt::Debug for StreamingHaitsma {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamingHaitsma")
            .field("config", &self.cfg)
            .field("next_frame_idx", &self.next_frame_idx)
            .field("pending", &self.pending.len())
            .finish_non_exhaustive()
    }
}

impl Default for StreamingHaitsma {
    fn default() -> Self {
        Self::new(HaitsmaConfig::default())
    }
}

impl StreamingHaitsma {
    /// Build a streaming Haitsma extractor with the given config.
    ///
    /// # Panics
    ///
    /// Panics if `cfg.fmin <= 0`, `cfg.fmax <= cfg.fmin`, or
    /// `cfg.fmax >= HAITSMA_SR / 2` (above Nyquist). Use [`try_new`]
    /// for a fallible alternative.
    ///
    /// [`try_new`]: StreamingHaitsma::try_new
    #[must_use]
    pub fn new(cfg: HaitsmaConfig) -> Self {
        Self::try_new(cfg).expect("invalid HaitsmaConfig (see AfpError::Config)")
    }

    /// Fallible constructor — returns [`AfpError::Config`](crate::AfpError::Config) on invalid
    /// `fmin`/`fmax`/Nyquist instead of panicking.
    ///
    /// # Errors
    ///
    /// [`AfpError::Config`](crate::AfpError::Config) when `cfg.fmin` is not
    /// positive, `cfg.fmax <= cfg.fmin`, `cfg.fmax` is at or above Nyquist,
    /// or the band layout leaves an FFT bin range empty.
    pub fn try_new(cfg: HaitsmaConfig) -> crate::Result<Self> {
        let (cfg, stft, band_ranges) = front_end(cfg)?;
        let n_bins = stft.n_bins();
        Ok(Self {
            cfg,
            stft,
            sample_carry: Vec::with_capacity(HAITSMA_N_FFT + crate::pcm::PUSH_BLOCK),
            band_ranges,
            frame_power: alloc::vec![0.0_f32; LANES * n_bins],
            has_prev: false,
            prev_energy: [0.0_f32; HAITSMA_N_BANDS],
            next_frame_idx: 1,
            pending: Vec::new(),
        })
    }

    /// Borrow the configuration this stream was built with.
    #[must_use]
    pub fn config(&self) -> &HaitsmaConfig {
        &self.cfg
    }

    /// Reset all internal state. The stream behaves as if freshly
    /// constructed: no buffered audio, no pending frames, frame
    /// counter restarted. Call between independent input streams
    /// sharing one instance.
    pub fn reset(&mut self) {
        self.sample_carry.clear();
        self.has_prev = false;
        self.next_frame_idx = 1;
        self.pending.clear();
    }

    /// Core processing: advance the STFT, pack hashes, push into
    /// `self.pending`. Shared by `push()` and `push_with()`.
    fn process_push(&mut self, samples: &[f32]) {
        let samples = crate::pcm::truncate_push(samples, self.cfg.max_push_samples);

        for block in samples.chunks(crate::pcm::PUSH_BLOCK) {
            crate::pcm::extend_sanitized(&mut self.sample_carry, block);

            let n_bins = self.stft.n_bins();
            let mut off = 0usize;
            while self.sample_carry.len() - off >= HAITSMA_N_FFT {
                // Every complete frame in the carry, up to eight at a time.
                let ready = (self.sample_carry.len() - off - HAITSMA_N_FFT) / HAITSMA_HOP + 1;
                let batch = ready.min(LANES);
                let carry = &self.sample_carry;
                let windows: [&[f32]; LANES] = core::array::from_fn(|j| {
                    let start = off + j.min(batch - 1) * HAITSMA_HOP;
                    &carry[start..start + HAITSMA_N_FFT]
                });
                let rows = &mut self.frame_power[..batch * n_bins];
                self.stft
                    .process_frames_power(&windows[..batch], rows)
                    .expect("frame_power holds batch * n_bins values and frames are exactly n_fft");
                for row in rows.chunks_exact(n_bins) {
                    let e = band_energies(row, &self.band_ranges);
                    if self.has_prev {
                        let hash = pack_frame_bits(&e, &self.prev_energy);
                        let abs_frame = self.next_frame_idx;
                        let t_ms =
                            (abs_frame as u64 * HAITSMA_HOP as u64 * 1000) / HAITSMA_SR as u64;
                        self.pending.push((TimestampMs(t_ms), hash));
                        self.next_frame_idx += 1;
                    } else {
                        self.has_prev = true;
                    }
                    self.prev_energy = e;
                }
                off += batch * HAITSMA_HOP;
            }
            self.sample_carry.drain(0..off);
        }
    }
}

impl StreamingFingerprinter for StreamingHaitsma {
    type Frame = u32;

    fn required_sample_rate(&self) -> u32 {
        HAITSMA_SR
    }

    fn push(&mut self, samples: &[f32]) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        self.process_push(samples);
        Ok(core::mem::take(&mut self.pending))
    }

    fn push_with<F>(&mut self, samples: &[f32], mut callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        self.process_push(samples);
        let mut n = 0usize;
        for (t, frame) in self.pending.drain(..) {
            callback(t, &frame);
            n += 1;
        }
        Ok(n)
    }

    fn flush(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        Ok(core::mem::take(&mut self.pending))
    }

    fn flush_with<F>(&mut self, mut callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        let mut n = 0usize;
        for (t, frame) in self.pending.drain(..) {
            callback(t, &frame);
            n += 1;
        }
        Ok(n)
    }

    fn latency_ms(&self) -> u32 {
        (HAITSMA_N_FFT as u32 * 1000) / HAITSMA_SR
    }
}

// `push_with` / `flush_with` drain the pre-allocated `pending` buffer —
// allocation-free after warmup (pinned by counting-allocator tests).
impl crate::ZeroAllocStreaming for StreamingHaitsma {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AfpError;
    use crate::SampleRate;
    use crate::classical::testing::{chunk_sizes, synthetic_audio_5k as synthetic_audio};
    use alloc::vec;

    #[test]
    fn rejects_wrong_sample_rate() {
        let mut fp = Haitsma::default();
        let samples = vec![0.0_f32; 10_000];

        match fp.extract(&samples, SampleRate::HZ_16000) {
            Err(AfpError::UnsupportedSampleRate(16_000)) => {}
            other => panic!("expected UnsupportedSampleRate, got {other:?}"),
        }
    }

    #[test]
    fn rejects_short_audio() {
        let mut fp = Haitsma::default();
        let samples = vec![0.0_f32; 5_000];

        match fp.extract(&samples, SampleRate::HZ_5000) {
            Err(AfpError::AudioTooShort {
                needed: 10_000,
                got: 5_000,
            }) => {}
            other => panic!("expected AudioTooShort, got {other:?}"),
        }
    }

    #[test]
    fn silence_gives_all_zero_frames() {
        let mut fp = Haitsma::default();
        let samples = vec![0.0_f32; 5_000 * 3];

        let fpr = fp.extract(&samples, SampleRate::HZ_5000).unwrap();
        assert_eq!(fpr.frames_per_sec, 78.125);
        assert!(!fpr.frames.is_empty());
        for &h in &fpr.frames {
            assert_eq!(h, 0, "silence should produce zero hash");
        }
    }

    #[test]
    fn synthetic_signal_produces_nonzero_hashes() {
        let mut fp = Haitsma::default();
        let samples = synthetic_audio(0xC0FFEE, 5_000 * 4);

        let fpr = fp.extract(&samples, SampleRate::HZ_5000).unwrap();
        assert!(
            (200..=400).contains(&fpr.frames.len()),
            "expected 200..=400 frames from a 4s tone @ 5 kHz, got {}",
            fpr.frames.len(),
        );
        let nonzero = fpr.frames.iter().filter(|&&h| h != 0).count();
        assert!(
            nonzero > fpr.frames.len() * 3 / 4,
            "expected > 75% of frames to have at least one bit set, got {nonzero}/{}",
            fpr.frames.len()
        );
        let distinct: alloc::collections::BTreeSet<u32> = fpr.frames.iter().copied().collect();
        assert!(
            distinct.len() > 200,
            "expected most frames to be distinct, got {} distinct of {}",
            distinct.len(),
            fpr.frames.len(),
        );
    }

    #[test]
    fn synthetic_signal_is_deterministic() {
        let samples = synthetic_audio(0xBEEF, 5_000 * 3);
        let mut a = Haitsma::default();
        let mut b = Haitsma::default();
        let fa = a.extract(&samples, SampleRate::HZ_5000).unwrap();
        let fb = b.extract(&samples, SampleRate::HZ_5000).unwrap();
        assert_eq!(fa.frames, fb.frames);
    }

    #[test]
    fn extraction_is_deterministic() {
        let samples = synthetic_audio(0xDEAD, 5_000 * 3);

        let mut fp1 = Haitsma::default();
        let f1 = fp1.extract(&samples, SampleRate::HZ_5000).unwrap();

        let mut fp2 = Haitsma::default();
        let f2 = fp2.extract(&samples, SampleRate::HZ_5000).unwrap();

        assert_eq!(f1.frames, f2.frames);
    }

    #[test]
    fn different_signals_diverge() {
        let a = synthetic_audio(0x1111, 5_000 * 3);
        let b = synthetic_audio(0x2222, 5_000 * 3);

        let mut fp = Haitsma::default();
        let fa = fp.extract(&a, SampleRate::HZ_5000).unwrap();
        let fb = fp.extract(&b, SampleRate::HZ_5000).unwrap();
        assert_ne!(fa.frames, fb.frames);
    }

    #[test]
    fn pack_frame_bits_msb_zero_band_layout() {
        // Construct energies so that band 0's delta is positive but bands
        // 1..31 are all zero.
        let mut curr = [0.0_f32; HAITSMA_N_BANDS];
        let prev = [0.0_f32; HAITSMA_N_BANDS];
        // E[curr][0] - E[curr][1] - 0 > 0 → set band 0.
        curr[0] = 1.0;

        let h = pack_frame_bits(&curr, &prev);
        // Band 0 → MSB (bit 31).
        assert_eq!(h, 1 << 31);
    }

    #[test]
    fn band_31_lives_in_the_lsb() {
        // Make band 31's delta positive: E[31] - E[32] > 0 (with all prev zero).
        let mut curr = [0.0_f32; HAITSMA_N_BANDS];
        let prev = [0.0_f32; HAITSMA_N_BANDS];
        curr[31] = 1.0;

        let h = pack_frame_bits(&curr, &prev);
        // Band 31 → bit 0.
        assert_eq!(h, 1);
    }

    #[test]
    fn streaming_latency_matches_n_fft() {
        let s = StreamingHaitsma::default();
        // 2048 samples / 5000 sr * 1000 = 409 ms (integer).
        assert_eq!(s.latency_ms(), 409);
    }

    #[test]
    fn band_lookup_table_covers_in_band_frequencies() {
        let cfg = HaitsmaConfig::default();
        let n_bins = HAITSMA_N_FFT / 2 + 1;
        let lookup = build_bin_to_band(&cfg, n_bins);
        assert_eq!(lookup.len(), n_bins);

        let bin_hz = HAITSMA_SR as f32 / HAITSMA_N_FFT as f32;
        // At least one bin in each band should be tagged.
        let mut hit_per_band = [false; HAITSMA_N_BANDS];
        for &b in &lookup {
            if b != NO_BAND {
                hit_per_band[b as usize] = true;
            }
        }
        for (i, &h) in hit_per_band.iter().enumerate() {
            assert!(h, "band {i} has no FFT bins");
        }

        // Bins outside [fmin, fmax) are NO_BAND.
        let bin_at_100hz = (100.0 / bin_hz) as usize;
        assert_eq!(
            lookup[bin_at_100hz], NO_BAND,
            "100 Hz should be below fmin=300"
        );
    }

    #[test]
    fn custom_band_range() {
        let cfg = HaitsmaConfig {
            fmin: 500.0,
            fmax: 1500.0,
            max_input_samples: None,
            max_push_samples: None,
        };
        let mut h = Haitsma::new(cfg.clone());
        let samples = synthetic_audio(0xC0FFEE, 5_000 * 3);

        let f = h.extract(&samples, SampleRate::HZ_5000).unwrap();
        // Should still produce frames; band edges differ but algorithm runs.
        assert!(!f.frames.is_empty());
    }

    #[test]
    fn invalid_band_range_returns_config_error() {
        let result = Haitsma::try_new(HaitsmaConfig {
            fmin: 1000.0,
            fmax: 1000.0,
            max_input_samples: None,
            max_push_samples: None,
        });
        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("expected Config error"),
        };
        assert!(
            matches!(err, crate::AfpError::Config(ref msg) if msg.contains("fmax must exceed fmin")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn narrow_band_range_rejected_instead_of_constant_zero_fingerprint() {
        // A range so narrow that a band receives no FFT bin degenerates the
        // whole sub-fingerprint to a constant (all-zero) value: two
        // unrelated recordings then compare with BER 0 and `HaitsmaMatcher`
        // reports score 1.0. `try_new` must reject the config instead.
        let degenerate = HaitsmaConfig {
            fmin: 1000.0,
            fmax: 1000.5,
            max_input_samples: None,
            max_push_samples: None,
        };
        let err = match Haitsma::try_new(degenerate.clone()) {
            Err(e) => e,
            Ok(_) => panic!("degenerate band range must be rejected"),
        };
        assert!(
            matches!(err, crate::AfpError::Config(ref msg) if msg.contains("no FFT bin")),
            "unexpected error: {err:?}"
        );
        // The streaming twin validates identically.
        assert!(StreamingHaitsma::try_new(degenerate).is_err());
        // A narrower-but-viable range still constructs (300..400 spans at
        // least one bin in every band), and the default is always valid.
        for fmax in [400.0_f32, 2_000.0] {
            assert!(
                Haitsma::try_new(HaitsmaConfig {
                    fmin: 300.0,
                    fmax,
                    max_input_samples: None,
                    max_push_samples: None,
                })
                .is_ok(),
                "300..{fmax} must remain a valid config"
            );
        }
    }

    #[test]
    fn fmax_above_nyquist_returns_config_error() {
        let result = Haitsma::try_new(HaitsmaConfig {
            fmin: 300.0,
            fmax: 3_000.0,
            max_input_samples: None,
            max_push_samples: None,
        });
        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("expected Config error"),
        };
        assert!(
            matches!(err, crate::AfpError::Config(ref msg) if msg.contains("Nyquist")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn streaming_offline_equivalence() {
        let samples = synthetic_audio(0xBEEF, 5_000 * 5);

        let mut offline = Haitsma::default();
        let off = offline.extract(&samples, SampleRate::HZ_5000).unwrap();

        let mut streaming = StreamingHaitsma::default();
        let mut online: Vec<u32> = Vec::new();
        let mut cursor = 0;
        for n in chunk_sizes(0xCAFE, samples.len(), 3_000) {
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

        assert_eq!(off.frames, online, "streaming != offline frame sequence");
    }

    /// One push of any size must leave the sample carry at the capacity it
    /// was built with, and produce the offline frame sequence.
    #[test]
    fn a_large_push_does_not_grow_the_sample_carry() {
        let samples = synthetic_audio(13, HAITSMA_SR as usize * 60);
        let offline = Haitsma::default()
            .extract(&samples, SampleRate::new(HAITSMA_SR).unwrap())
            .unwrap();

        let mut s = StreamingHaitsma::default();
        let capacity = s.sample_carry.capacity();
        let frames: Vec<u32> = s
            .push(&samples)
            .unwrap()
            .into_iter()
            .map(|(_, h)| h)
            .collect();
        assert_eq!(s.sample_carry.capacity(), capacity);
        assert!(s.sample_carry.len() < HAITSMA_N_FFT);
        assert!(frames == offline.frames, "one large push != offline frames");
    }

    #[test]
    fn streaming_state_stays_bounded_under_long_input() {
        // 30 s of audio in 256-sample chunks. Haitsma's streaming
        // state is just `sample_carry` (drained per push) and
        // `prev_energy` (fixed array); `pending` is `mem::take`d on
        // every return.
        let secs = 30usize;
        let samples = synthetic_audio(13, HAITSMA_SR as usize * secs);
        let chunk = 256usize;

        let mut s = StreamingHaitsma::default();
        let mut peak_carry = 0usize;

        let mut start = 0usize;
        while start < samples.len() {
            let end = (start + chunk).min(samples.len());
            let _ = s.push(&samples[start..end]).unwrap();
            peak_carry = peak_carry.max(s.sample_carry.len());

            assert!(s.sample_carry.len() < HAITSMA_N_FFT);
            // `pending` is drained by `mem::take` at the end of every
            // push, so it must be empty between calls.
            assert_eq!(s.pending.len(), 0, "pending leaked between pushes");
            start = end;
        }

        // sample_carry should reach close to (but never equal) N_FFT
        // — that's the "almost-a-frame's-worth of leftover" steady state.
        assert!(peak_carry < HAITSMA_N_FFT, "peak_carry {peak_carry}");
        assert!(
            peak_carry >= HAITSMA_N_FFT - HAITSMA_HOP,
            "expected the carry to fill close to N_FFT under continuous input, got {peak_carry}",
        );

        let _ = s.flush().unwrap();
        assert_eq!(s.pending.len(), 0, "pending after flush");
    }

    // Public API contract pins. See wang.rs for motivation.

    #[test]
    fn public_api_name_and_config_match_documented_values() {
        let fp = Haitsma::default();
        assert_eq!(fp.name(), "haitsma-v1");
        assert_eq!(fp.required_sample_rate(), SampleRate::HZ_5000);
        assert_eq!(fp.min_samples(), 10_000);

        let s = StreamingHaitsma::default();
        assert_eq!(s.latency_ms(), 409);
    }

    // ── Backward-compat correctness tests ──

    #[test]
    fn streaming_reset_clears_all_state() {
        let mut s = StreamingHaitsma::default();
        let samples = synthetic_audio(0xFEED, 5_000 * 3);
        let before = s.push(&samples).unwrap();
        assert!(!before.is_empty(), "should produce frames");

        s.reset();
        assert!(s.push(&[]).unwrap().is_empty(), "reset should clear state");
        let after_reset = s.push(&samples).unwrap();
        assert!(!after_reset.is_empty());
        assert_eq!(
            before, after_reset,
            "reset+replay must produce identical frames"
        );
    }

    // Constructor panic coverage.
    //
    // `Haitsma::new` (used by the `Haitsma` extractor) validates
    // `fmin > 0`, `fmax > fmin`, and `fmax < Nyquist`. The latter two
    // are already covered by `invalid_band_range_returns_config_error`
    // and `fmax_above_nyquist_returns_config_error`. The fmin>0 case:

    #[test]
    fn haitsma_new_rejects_zero_fmin() {
        let cfg = HaitsmaConfig {
            fmin: 0.0,
            ..HaitsmaConfig::default()
        };
        let err = match Haitsma::try_new(cfg) {
            Err(e) => e,
            Ok(_) => panic!("expected Config error"),
        };
        assert!(
            matches!(err, crate::AfpError::Config(ref msg) if msg.contains("fmin must be positive"))
        );
    }

    #[test]
    fn haitsma_new_rejects_negative_fmin() {
        let cfg = HaitsmaConfig {
            fmin: -10.0,
            ..HaitsmaConfig::default()
        };
        let err = match Haitsma::try_new(cfg) {
            Err(e) => e,
            Ok(_) => panic!("expected Config error"),
        };
        assert!(
            matches!(err, crate::AfpError::Config(ref msg) if msg.contains("fmin must be positive"))
        );
    }

    // ── Performance regression: zero-alloc push_with contract ──

    #[test]
    fn push_with_matches_push_output_count() {
        let mut a = StreamingHaitsma::default();
        let mut b = StreamingHaitsma::default();
        let samples = synthetic_audio(0xABCD, 5_000 * 4);

        let via_push = a.push(&samples).unwrap();
        let mut via_cb: Vec<(TimestampMs, u32)> = Vec::new();
        let n = b.push_with(&samples, |t, f| via_cb.push((t, *f))).unwrap();

        assert_eq!(n, via_push.len());
        assert_eq!(via_cb, via_push);
    }

    #[test]
    fn flush_with_matches_flush_output() {
        let mut a = StreamingHaitsma::default();
        let mut b = StreamingHaitsma::default();
        let samples = synthetic_audio(0xF00D, 5_000 * 4);
        let _ = a.push(&samples).unwrap();
        let _ = b.push(&samples).unwrap();

        let via_flush = a.flush().unwrap();
        let mut via_cb: Vec<(TimestampMs, u32)> = Vec::new();
        let n = b.flush_with(|t, f| via_cb.push((t, *f))).unwrap();

        assert_eq!(n, via_flush.len());
        assert_eq!(via_cb, via_flush);
    }

    // ── OOM protection: max_input_samples enforcement ──

    #[test]
    fn input_larger_than_max_is_rejected() {
        let cfg = HaitsmaConfig {
            max_input_samples: Some(1_000),
            ..HaitsmaConfig::default()
        };
        let mut fp = Haitsma::new(cfg);
        let samples = vec![0.0_f32; 2_000];

        let err = fp.extract(&samples, SampleRate::HZ_5000).unwrap_err();
        assert!(matches!(err, AfpError::InputTooLarge { .. }));
    }

    #[test]
    fn none_disables_max_input_check() {
        let cfg = HaitsmaConfig {
            max_input_samples: None,
            ..HaitsmaConfig::default()
        };
        let mut fp = Haitsma::new(cfg);
        let samples = vec![0.0_f32; 10_000];

        fp.extract(&samples, SampleRate::HZ_5000).unwrap();
    }

    // ── Progress callback tests ──

    #[test]
    fn extract_with_progress_is_called_and_monotonic() {
        let mut fp = Haitsma::default();
        let samples = synthetic_audio(0xCAFE, 5_000 * 5);

        let mut values: Vec<f32> = Vec::new();
        let result = fp.extract_with_progress(&samples, SampleRate::HZ_5000, |v| values.push(v));
        assert!(result.is_ok());
        // Must be called at least a few times.
        assert!(
            values.len() >= 3,
            "expected at least 3 progress calls, got {}",
            values.len()
        );
        // First value must be 0.0.
        assert_eq!(values[0], 0.0);
        // Last value must be 1.0.
        assert_eq!(*values.last().unwrap(), 1.0);
        // Must be monotonically non-decreasing.
        for w in values.windows(2) {
            assert!(w[1] >= w[0], "progress went backwards: {} → {}", w[0], w[1]);
        }
        // All values must be in [0, 1].
        for &v in &values {
            assert!((0.0..=1.0).contains(&v), "progress out of range: {v}");
        }
    }

    #[test]
    fn extract_with_progress_matches_extract_output() {
        let samples = synthetic_audio(0xDEAD, 5_000 * 4);

        let mut fp1 = Haitsma::default();
        let result1 = fp1.extract(&samples, SampleRate::HZ_5000).unwrap();

        let mut fp2 = Haitsma::default();
        let result2 = fp2
            .extract_with_progress(&samples, SampleRate::HZ_5000, |_| {})
            .unwrap();

        assert_eq!(result1.frames, result2.frames);
        assert_eq!(result1.frames_per_sec, result2.frames_per_sec);
    }

    #[test]
    fn extract_with_progress_short_audio_still_reports_0_and_1() {
        let mut fp = Haitsma::default();
        let samples = synthetic_audio(0xFACE, 5_000 * 2);

        let mut values: Vec<f32> = Vec::new();
        let _ = fp.extract_with_progress(&samples, SampleRate::HZ_5000, |v| values.push(v));
        assert_eq!(values[0], 0.0);
        assert_eq!(*values.last().unwrap(), 1.0);
    }
}
