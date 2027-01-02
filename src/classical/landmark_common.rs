//! Shared offline-extract helpers for the classical fingerprinters.
//!
//! [`Wang`](super::Wang) and [`Panako`](super::Panako) run the same
//! front-end (8 kHz, 1024-pt Hann STFT, dB peak picking) and differ only
//! in hash emission, so the input-validation preamble and the STFT-phase
//! progress reporting live here once instead of drifting in two copies.

use alloc::vec::Vec;

use crate::dsp::lane_fft::LANES;
use crate::dsp::peak_scan::PowerDb;
use crate::dsp::peaks::{Peak, PeakPicker, PeakPickerConfig};
use crate::dsp::stft::{ShortTimeFFT, StftConfig};
use crate::dsp::windows::WindowKind;
use crate::{AfpError, Result, SampleRate};

/// STFT window length of the landmark front-end.
pub(crate) const N_FFT: usize = 1024;
/// STFT hop of the landmark front-end.
pub(crate) const HOP: usize = 128;
/// Sample rate the landmark fingerprinters require.
pub(crate) const SR: u32 = 8_000;
/// Shortest accepted input: two seconds.
pub(crate) const MIN_SAMPLES: usize = SR as usize * 2;
/// STFT frame rate (62.5 fps).
pub(crate) const FRAMES_PER_SEC: f32 = SR as f32 / HOP as f32;
/// Half-width (frames and bins) of the peak-picking neighbourhood.
pub(crate) const PEAK_NEIGHBOURHOOD: usize = 15;
const LOG_FLOOR: f32 = 1e-6;
/// Squared form of the magnitude floor — fed to `log10(power)` instead of
/// `log10(magnitude)`, which lets us skip the per-bin `sqrt` in STFT.
/// Equivalent to `LOG_FLOOR.powi(2)`.
pub(crate) const LOG_FLOOR_POWER: f32 = LOG_FLOOR * LOG_FLOOR;
/// Progress callback reporting interval (62.5 fps): every 32 frames
/// ≈ 500 ms of audio.
pub(crate) const PROGRESS_INTERVAL: usize = 32;

/// Longest time, rounded up to a millisecond, from the first sample of an
/// anchor's frame to the `push` that emits its hashes: the frame itself, and
/// the frames after it until its last target is known to be one. Used only for
/// `latency_ms` — emission timing in the incremental implementation is driven
/// by anchor finalisation.
pub(crate) fn latency_ms(target_zone_t: u16) -> u32 {
    let second = libm::ceilf(FRAMES_PER_SEC) as u32;
    let frames = u32::from(target_zone_t) + PEAK_NEIGHBOURHOOD as u32 + second;
    ((frames * HOP as u32 + N_FFT as u32) * 1000).div_ceil(SR)
}

/// Build the shared pipeline's [`PeakCfg`](super::stream::PeakCfg) from a
/// [`WangConfig`](super::WangConfig) / [`PanakoConfig`](super::PanakoConfig)
/// (same-named fields, distinct types).
macro_rules! peak_cfg {
    ($cfg:expr) => {
        $crate::classical::stream::PeakCfg {
            min_anchor_mag_db: $cfg.min_anchor_mag_db,
            target_zone_t: $cfg.target_zone_t as i32,
            target_zone_f: $cfg.target_zone_f as i32,
            fan_out: $cfg.fan_out as usize,
            peaks_per_sec: $cfg.peaks_per_sec as usize,
            max_pending_anchors: $cfg.max_pending_anchors,
            max_push_samples: $cfg.max_push_samples,
        }
    };
}
pub(crate) use peak_cfg;

/// Validate offline-extract inputs: samples in range, input-size cap,
/// expected sample rate, minimum length — in that order.
///
/// Error precedence is part of the contract (pinned by each
/// extractor's `rejects_*` tests): size cap before rate before length.
pub(crate) fn check_extract_preamble(
    samples: &[f32],
    rate: SampleRate,
    expected_sr: u32,
    min_samples: usize,
    max_input: Option<usize>,
) -> Result<()> {
    crate::pcm::check_samples(samples)?;
    if let Some(limit) = max_input
        && samples.len() > limit
    {
        return Err(AfpError::InputTooLarge {
            limit,
            provided: samples.len(),
        });
    }
    if rate.hz() != expected_sr {
        return Err(AfpError::UnsupportedSampleRate(rate.hz()));
    }
    if samples.len() < min_samples {
        return Err(AfpError::AudioTooShort {
            needed: min_samples,
            got: samples.len(),
        });
    }
    Ok(())
}

/// Check that peaks from outside the crate are what the hash builders rely
/// on: in `(t_frame, f_bin)` order, with finite magnitudes.
pub(crate) fn check_peaks(peaks: &[Peak]) -> Result<()> {
    if !peaks.is_sorted_by_key(|p| (p.t_frame, p.f_bin)) {
        return Err(AfpError::Config(
            "peaks must be sorted by (t_frame, f_bin)".into(),
        ));
    }
    if peaks.iter().any(|p| !p.mag.is_finite()) {
        return Err(AfpError::Config("peak magnitudes must be finite".into()));
    }
    Ok(())
}

/// Shared offline front-end for the landmark fingerprinters: Hann STFT,
/// per-frame dB conversion, and a pooled row-streaming peak picker.
///
/// [`Wang`](super::Wang) and [`Panako`](super::Panako) embed one and
/// differ only in hash emission, so construction and the
/// STFT→dB→pick pipeline live here once.
///
/// Frames are transformed and fed to the picker a few at a time, so the
/// spectrogram is never materialised: scratch is `O(neighborhood · n_bins)`
/// (≈ 110 KB) instead of three `n_frames × n_bins` buffers (≈ 39 MB per
/// minute of audio). The picker compares powers and converts only the peaks
/// to dB. They are bit-identical to those of the full dB spectrogram; see
/// [`PowerDb`] and [`crate::dsp::simd::db_into_split`].
pub(crate) struct FrontEnd {
    stft: ShortTimeFFT,
    picker: PeakPicker,
    /// Pooled power rows, one per frame of an eight-frame batch, and one more
    /// for the last of all in dB.
    rows: Vec<f32>,
}

impl FrontEnd {
    pub(crate) fn new(
        n_fft: usize,
        hop: usize,
        neighborhood: usize,
        min_anchor_mag_db: f32,
        peaks_per_sec: usize,
    ) -> Self {
        let stft = ShortTimeFFT::new(StftConfig {
            n_fft,
            hop,
            window: WindowKind::Hann,
            // No reflect-padding: hashes are most stable when the first
            // frame starts at sample 0 of the input buffer.
            center: false,
        });
        let picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: neighborhood,
            neighborhood_f: neighborhood,
            min_magnitude_db: min_anchor_mag_db,
            min_magnitude_linear: None,
            target_per_sec: peaks_per_sec,
        });
        let rows = alloc::vec![0.0_f32; (LANES + 1) * stft.n_bins()];
        Self { stft, picker, rows }
    }

    /// Offline-extract sequence shared by `Wang` and `Panako`: validate the
    /// input, pick peaks while reporting progress, then build and sort the
    /// hashes.
    ///
    /// `FRACTIONS` says whether the hashes depend on the fractions of the
    /// peaks; they are 0 otherwise.
    /// `build_hashes` turns the `(t, f)`-sorted peaks into hashes in their
    /// deterministic output order (round-trip and golden tests). Progress is reported as `0.0`, the front-end's own
    /// frame-by-frame values scaled to `0.7`, `0.80`, `0.90`, then `1.0`; an
    /// input shorter than one frame reports `0.0` then `1.0` and yields no
    /// hashes.
    pub(crate) fn extract_hashes<H, const FRACTIONS: bool>(
        &mut self,
        samples: &[f32],
        rate: SampleRate,
        max_input: Option<usize>,
        mut progress: impl FnMut(f32),
        build_hashes: impl FnOnce(&[Peak]) -> Result<Vec<H>>,
    ) -> Result<Vec<H>> {
        check_extract_preamble(samples, rate, SR, MIN_SAMPLES, max_input)?;

        progress(0.0);

        // Compute power (|X|2) directly from the FFT — skips a per-bin
        // sqrt that the dB conversion would immediately undo.
        // 20 · log10(sqrt(p)) ≡ 10 · log10(p).
        // The STFT → dB → peak-pick phase is ~70 % of the work; it reports
        // its own progress as frames are processed.
        let (n_frames, peaks) = self.pick_peaks::<FRACTIONS>(
            samples,
            FRAMES_PER_SEC,
            LOG_FLOOR_POWER,
            0.7,
            PROGRESS_INTERVAL,
            &mut progress,
        );
        if n_frames == 0 {
            progress(1.0);
            return Ok(Vec::new());
        }

        progress(0.80);
        progress(0.90);

        let hashes = build_hashes(&peaks)?;

        progress(1.0);

        Ok(hashes)
    }

    /// The peaks [`extract_hashes`](Self::extract_hashes) builds from, after
    /// the same input checks.
    pub(crate) fn extract_peaks(
        &mut self,
        samples: &[f32],
        rate: SampleRate,
        max_input: Option<usize>,
    ) -> Result<Vec<Peak>> {
        check_extract_preamble(samples, rate, SR, MIN_SAMPLES, max_input)?;
        let (_, peaks) = self.pick_peaks::<true>(
            samples,
            FRAMES_PER_SEC,
            LOG_FLOOR_POWER,
            1.0,
            PROGRESS_INTERVAL,
            &mut |_| {},
        );
        Ok(peaks)
    }

    /// Run STFT → dB → peak pick. Picker config is fixed at construction
    /// (the extractor config is immutable after `new`), so this just
    /// reuses the pooled scratch on every call.
    ///
    /// This phase is `weight` of the extractor's work: every `interval`
    /// frames it reports `weight · done / total`, then `weight` once the
    /// peaks are picked — as the frames are processed, not after (the
    /// values used to be replayed once the whole phase had finished).
    /// Nothing is reported for an input shorter than one frame.
    fn pick_peaks<const FRACTIONS: bool>(
        &mut self,
        samples: &[f32],
        frames_per_sec: f32,
        log_floor_power: f32,
        weight: f32,
        interval: usize,
        progress: &mut impl FnMut(f32),
    ) -> (usize, Vec<Peak>) {
        let n_frames = self.stft.n_frames(samples.len());
        let n_bins = self.stft.n_bins();
        if n_frames == 0 {
            return (0, Vec::new());
        }
        let n_fft = self.stft.config().n_fft;
        let hop = self.stft.config().hop;
        let scale = PowerDb::<FRACTIONS> {
            floor: log_floor_power,
            factor: crate::dsp::DB_LOG2_FACTOR,
        };
        self.picker.begin(n_frames, n_bins, frames_per_sec);
        // Up to eight frames share one eight-lane transform; the rows come
        // back bit-identical to one frame at a time.
        let mut first = 0;
        while first < n_frames {
            let batch = (n_frames - first).min(LANES);
            let frames: [&[f32]; LANES] = core::array::from_fn(|j| {
                let start = (first + j.min(batch - 1)) * hop;
                &samples[start..start + n_fft]
            });
            let rows = &mut self.rows[..batch * n_bins];
            self.stft
                .process_frames_power(&frames[..batch], rows)
                .expect("rows hold batch * n_bins values and every frame is exactly n_fft");
            for (f, row) in (first..).zip(rows.chunks_exact(n_bins)) {
                let done = f + 1;
                if done == n_frames {
                    break;
                }
                self.picker.push_power(scale, row);
                if done % interval == 0 && done < n_frames {
                    progress(weight * (done as f32 / n_frames as f32));
                }
            }
            first += batch;
        }
        // The dB conversion once ran over the whole spectrogram at a time, whose
        // last `len % 8` cells took the scalar path. That decides between cells
        // that tie, in clicks, square waves and loops, and stored `wang-v1`
        // fingerprints depend on it.
        let (rows, db) = self.rows.split_at_mut(LANES * n_bins);
        let last = &rows[(n_frames - 1) % LANES * n_bins..][..n_bins];
        db.copy_from_slice(last);
        let scalar_from = n_bins - n_frames * n_bins % 8;
        crate::dsp::simd::db_into_split(db, scale.floor, scale.factor, scalar_from);
        let peaks = self.picker.finish_power(scale, last, db);
        progress(weight);
        (n_frames, peaks)
    }
}
