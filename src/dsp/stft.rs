//! Short-Time Fourier Transform.
//!
//! [`ShortTimeFFT`] holds the FFT plan, the window, and reusable scratch
//! buffers; it can be invoked many times for buffers of arbitrary length
//! without allocating again.
//!
//! When [`StftConfig::center`] is `true` (the default), the input is
//! reflect-padded by `n_fft / 2` samples on each side before framing —
//! matching `librosa.stft(..., center=True, pad_mode="reflect")`. (Current
//! librosa defaults to `pad_mode="constant"`, i.e. zero padding.)

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, Mul, Sub};

use num_complex::Complex;
use rustfft::{Fft, FftPlannerScalar};
use wide::f32x8;

use crate::dsp::lane_fft::{self, LaneFft};
use crate::dsp::simd;
use crate::dsp::windows::{WindowKind, make_window};

/// Forward real-input FFT with a fixed, target-independent backend.
///
/// The complex FFT comes from rustfft's **scalar** planner, never
/// `FftPlanner::new()`: that one switches to AVX/SSE/NEON code whenever
/// rustfft's SIMD features are on — and any crate in the dependency graph
/// can turn them on — and those backends round differently, which changed
/// fingerprints depending on the host CPU and on what else the
/// application depended on.
///
/// The even-length packing and post-processing are the algorithm of
/// `realfft`'s `RealToComplexEven` (the crate's previous backend), kept
/// operation-for-operation so spectra are bit-identical to before; the
/// only change is that its twiddles come from `libm` instead of the
/// platform C library.
///
/// `pub(crate)`: the classical watermark detector also transforms real
/// windows and only needs the `n_fft / 2 + 1` bins this emits.
pub(crate) struct RealFft {
    len: usize,
    /// Complex FFT of length `len / 2`; `None` when `len == 1`.
    fft: Option<Arc<dyn Fft<f32>>>,
    /// Real and imaginary parts of `0.5 * e^{-2πik/len}` for
    /// `k in 1..ceil(len/4)`, kept as two arrays so the post-processing
    /// loop can load eight of each at a time.
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
    scratch: Vec<Complex<f32>>,
}

impl RealFft {
    pub(crate) fn new(len: usize) -> Self {
        debug_assert!(
            len.is_power_of_two(),
            "FFT length must be a power of two, got {len}"
        );
        if len == 1 {
            return Self {
                len,
                fft: None,
                twiddle_re: Vec::new(),
                twiddle_im: Vec::new(),
                scratch: Vec::new(),
            };
        }
        let twiddle_count = if len.is_multiple_of(4) {
            len / 4
        } else {
            len / 4 + 1
        };
        let angle = |k: usize| -2.0 * core::f64::consts::PI / len as f64 * k as f64;
        let twiddle_re = (1..twiddle_count)
            .map(|k| libm::cos(angle(k)) as f32 * 0.5)
            .collect();
        let twiddle_im = (1..twiddle_count)
            .map(|k| libm::sin(angle(k)) as f32 * 0.5)
            .collect();
        let fft = FftPlannerScalar::new().plan_fft_forward(len / 2);
        let scratch = vec![Complex::new(0.0, 0.0); fft.get_outofplace_scratch_len()];
        Self {
            len,
            fft: Some(fft),
            twiddle_re,
            twiddle_im,
            scratch,
        }
    }

    /// The post-processing twiddles: real and imaginary parts of
    /// `0.5 * e^{-2πik/len}` for `k in 1..ceil(len/4)`.
    pub(crate) fn post_twiddles(&self) -> (&[f32], &[f32]) {
        (&self.twiddle_re, &self.twiddle_im)
    }

    /// Transform `input` (`len` samples; used as scratch) into `output`
    /// (`len / 2 + 1` bins, DC and Nyquist purely real).
    pub(crate) fn process(&mut self, input: &mut [f32], output: &mut [Complex<f32>]) {
        debug_assert_eq!(input.len(), self.len, "input must have self.len() samples");
        debug_assert_eq!(
            output.len(),
            self.len / 2 + 1,
            "output must hold self.len() / 2 + 1 bins"
        );
        let Some(fft) = &self.fft else {
            output[0] = Complex::new(input[0], 0.0);
            return;
        };

        // Treat the real samples as `len / 2` interleaved complex values.
        let half = self.len / 2;
        let packed: &mut [Complex<f32>] = bytemuck::cast_slice_mut(input);
        fft.process_outofplace_with_scratch(packed, &mut output[..half], &mut self.scratch);

        let (left, right) = output.split_at_mut(output.len() / 2);
        let (Some(first), Some(last)) = (left.first_mut(), right.last_mut()) else {
            return;
        };
        let dc = *first;
        *first = Complex::new(dc.re + dc.im, 0.0);
        *last = Complex::new(dc.re - dc.im, 0.0);
        let right_len = right.len();
        let left = &mut left[1..];
        let right = &mut right[..right_len - 1];

        // Bin `1 + i` (`left[i]`) pairs with its mirror `right[pairs - 1 - i]`.
        let pairs = self.twiddle_re.len().min(left.len()).min(right.len());
        let left = &mut left[..pairs];
        let right = &mut right[right_len - 1 - pairs..];

        // Eight pairs at a time, then one at a time. Both run `untangle`,
        // whose lane-wise adds, subtracts and multiplies round exactly like
        // the scalar ones, so the spectrum does not depend on the split.
        let (left_wide, left_tail) = left.as_chunks_mut::<8>();
        let (right_tail, right_wide) = right.as_rchunks_mut::<8>();
        let (re_wide, re_tail) = self.twiddle_re[..pairs].as_chunks::<8>();
        let (im_wide, im_tail) = self.twiddle_im[..pairs].as_chunks::<8>();

        let mirrored = left_wide.iter_mut().zip(right_wide.iter_mut().rev());
        for ((out, rev), twiddle) in mirrored.zip(re_wide.iter().zip(im_wide)) {
            let (bin, mirror) = untangle(
                simd::load_complex8(out),
                simd::load_complex8_reversed(rev),
                (f32x8::from(*twiddle.0), f32x8::from(*twiddle.1)),
                f32x8::splat(0.5),
            );
            simd::store_complex8(out, bin.0, bin.1);
            simd::store_complex8_reversed(rev, mirror.0, mirror.1);
        }

        let mirrored = left_tail.iter_mut().zip(right_tail.iter_mut().rev());
        for ((out, rev), twiddle) in mirrored.zip(re_tail.iter().zip(im_tail)) {
            let (bin, mirror) = untangle(
                (out.re, out.im),
                (rev.re, rev.im),
                (*twiddle.0, *twiddle.1),
                0.5,
            );
            *out = Complex::new(bin.0, bin.1);
            *rev = Complex::new(mirror.0, mirror.1);
        }

        // Odd bin count: the centre bin has no partner; conjugate it.
        if output.len() % 2 == 1 {
            let centre = output.len() / 2;
            output[centre].im = -output[centre].im;
        }
    }
}

/// One step of the real-FFT post-processing: turns a bin of the half-length
/// complex FFT and its mirror bin (each `(re, im)`) into the two bins of
/// the real-input spectrum they stand for. `twiddle` is that pair's
/// `0.5 * e^{-2πik/len}`.
///
/// Generic so the scalar tail and the 8-lane loop share one definition of
/// the arithmetic, and with it one rounding sequence.
#[inline(always)]
pub(crate) fn untangle<T>(bin: (T, T), mirror: (T, T), twiddle: (T, T), half: T) -> ((T, T), (T, T))
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let (sum_re, sum_im) = (bin.0 + mirror.0, bin.1 + mirror.1);
    let (diff_re, diff_im) = (bin.0 - mirror.0, bin.1 - mirror.1);
    let half_sum_re = half * sum_re;
    let half_diff_im = half * diff_im;
    let twiddled_re = sum_im * twiddle.0 + diff_re * twiddle.1;
    let twiddled_im = sum_im * twiddle.1 - diff_re * twiddle.0;
    (
        (half_sum_re + twiddled_re, half_diff_im + twiddled_im),
        (half_sum_re - twiddled_re, twiddled_im - half_diff_im),
    )
}

/// Parameters controlling an [`ShortTimeFFT`] instance.
#[derive(Clone, Debug)]
pub struct StftConfig {
    /// Length of each FFT in samples. Must be a non-zero power of two.
    pub n_fft: usize,
    /// Step between successive frames in samples. `0 < hop ≤ n_fft`.
    pub hop: usize,
    /// Window function applied to each frame before transformation.
    pub window: WindowKind,
    /// When `true`, reflect-pad the input so frame `i` is centred at
    /// sample `i * hop` (librosa `center=True, pad_mode="reflect"`). When
    /// `false`, frame `i` starts at sample `i * hop`.
    pub center: bool,
}

impl StftConfig {
    /// Build a config with `hop = n_fft / 4`, Hann window, centred framing.
    ///
    /// # Example
    ///
    /// ```
    /// use audiofp::dsp::stft::StftConfig;
    /// let cfg = StftConfig::new(2048);
    /// assert_eq!(cfg.n_fft, 2048);
    /// assert_eq!(cfg.hop, 512);
    /// assert!(cfg.center);
    /// ```
    #[must_use]
    pub fn new(n_fft: usize) -> Self {
        Self {
            n_fft,
            // `n_fft / 4` is zero for n_fft ∈ {1, 2, 3}; clamp to 1 so the
            // helper never builds a config that `try_new` would reject.
            hop: (n_fft / 4).max(1),
            window: WindowKind::Hann,
            center: true,
        }
    }
}

/// Pre-planned short-time Fourier transform.
///
/// Construct once with [`ShortTimeFFT::new`], then call [`magnitude`] for a
/// whole buffer or [`process_frame`] for streaming use. Both methods reuse
/// internal scratch — no per-call allocation beyond the output container
/// in [`magnitude`].
///
/// [`magnitude`]: ShortTimeFFT::magnitude
/// [`process_frame`]: ShortTimeFFT::process_frame
///
/// # Example
///
/// ```
/// use audiofp::dsp::stft::{ShortTimeFFT, StftConfig};
///
/// let mut stft = ShortTimeFFT::new(StftConfig::new(1024));
/// let samples = vec![0.0_f32; 16_000];
/// let (spec, n_frames, n_bins) = stft.magnitude_flat(&samples);
/// // n_bins = n_fft/2 + 1 = 513 for n_fft=1024.
/// assert_eq!(n_bins, 513);
/// assert_eq!(spec.len(), n_frames * n_bins);
/// ```
pub struct ShortTimeFFT {
    cfg: StftConfig,
    fft: RealFft,
    window: Vec<f32>,
    scratch_in: Vec<f32>,
    scratch_out: Vec<Complex<f32>>,
    /// Eight-frame transform for [`process_frames_power`](Self::process_frames_power),
    /// built on its first batch when `n_fft` is a size it reproduces.
    lanes: Option<LaneFft>,
}

impl core::fmt::Debug for ShortTimeFFT {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ShortTimeFFT")
            .field("config", &self.cfg)
            .field("n_bins", &(self.cfg.n_fft / 2 + 1))
            .finish_non_exhaustive()
    }
}

impl ShortTimeFFT {
    /// Plan an STFT.
    ///
    /// # Panics
    ///
    /// Panics if `cfg.n_fft` is zero or not a power of two, or if
    /// `cfg.hop` is zero or larger than `cfg.n_fft`.
    #[must_use]
    pub fn new(cfg: StftConfig) -> Self {
        Self::try_new(cfg).expect("invalid StftConfig")
    }

    /// Fallible constructor — returns [`AfpError::Config`](crate::AfpError::Config) on invalid
    /// parameters instead of panicking.
    ///
    /// # Errors
    ///
    /// - `n_fft` is zero or not a power of two
    /// - `hop` is zero or larger than `n_fft`
    pub fn try_new(cfg: StftConfig) -> crate::Result<Self> {
        if cfg.n_fft == 0 || !cfg.n_fft.is_power_of_two() {
            return Err(crate::AfpError::Config(alloc::format!(
                "n_fft must be a non-zero power of two, got {}",
                cfg.n_fft
            )));
        }
        if cfg.hop == 0 || cfg.hop > cfg.n_fft {
            return Err(crate::AfpError::Config(alloc::format!(
                "hop must be in (0, n_fft], got hop={} n_fft={}",
                cfg.hop,
                cfg.n_fft
            )));
        }

        let fft = RealFft::new(cfg.n_fft);
        let window = make_window(cfg.window, cfg.n_fft);
        let scratch_in = vec![0.0_f32; cfg.n_fft];
        let scratch_out = vec![Complex::new(0.0_f32, 0.0); cfg.n_fft / 2 + 1];

        Ok(Self {
            cfg,
            fft,
            window,
            scratch_in,
            scratch_out,
            lanes: None,
        })
    }

    /// Borrow the configuration this instance was built with.
    #[must_use]
    pub fn config(&self) -> &StftConfig {
        &self.cfg
    }

    /// Number of frequency bins emitted per frame: `n_fft / 2 + 1`.
    #[must_use]
    pub const fn n_bins(&self) -> usize {
        self.cfg.n_fft / 2 + 1
    }

    /// Number of frames [`magnitude`] would emit for an input of
    /// `n_samples` samples.
    ///
    /// [`magnitude`]: ShortTimeFFT::magnitude
    #[must_use]
    pub const fn n_frames(&self, n_samples: usize) -> usize {
        if n_samples == 0 {
            return 0;
        }
        if self.cfg.center {
            // `n_fft == 1` has zero centre padding; the legacy `1 + n/hop`
            // formula invents a phantom trailing frame (audit F15).
            if self.cfg.n_fft == 1 {
                n_samples / self.cfg.hop
            } else {
                1 + n_samples / self.cfg.hop
            }
        } else if n_samples < self.cfg.n_fft {
            0
        } else {
            1 + (n_samples - self.cfg.n_fft) / self.cfg.hop
        }
    }

    /// Compute the magnitude spectrogram of `samples`.
    ///
    /// Result shape is `(n_frames, n_bins)` with `n_bins = n_fft/2 + 1`.
    /// Returns an empty `Vec` for empty input.
    #[must_use]
    #[deprecated(
        since = "0.3.9",
        note = "use magnitude_flat() instead — same data, single allocation, better cache locality"
    )]
    pub fn magnitude(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let (flat, n_frames, n_bins) = self.magnitude_flat(samples);
        if n_frames == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            out.push(flat[f * n_bins..(f + 1) * n_bins].to_vec());
        }
        out
    }

    /// Compute the **power** spectrogram of `samples` into a caller-owned
    /// `out` buffer, returning `(n_frames, n_bins)`. Each cell is
    /// `re² + im²`. The buffer is resized to `n_frames * n_bins` if
    /// smaller; excess capacity is reused.
    ///
    /// Avoids the allocation of [`power_flat`] when the caller already
    /// owns a suitably-sized buffer.
    ///
    /// [`power_flat`]: ShortTimeFFT::power_flat
    pub fn power_flat_into(&mut self, samples: &[f32], out: &mut Vec<f32>) -> (usize, usize) {
        if samples.is_empty() {
            out.clear();
            return (0, 0);
        }
        self.flat_frames::<false>(samples, out)
    }

    /// Shared frame loop for the flat spectrogram APIs: the power of every
    /// frame, or its magnitude with `SQRT`, into its row of `out`. `samples`
    /// must be non-empty.
    ///
    /// Frames that lie inside `samples` go eight at a time where
    /// [`process_frames_power`](Self::process_frames_power) can; the few that
    /// reach past an end are padded one by one.
    fn flat_frames<const SQRT: bool>(
        &mut self,
        samples: &[f32],
        out: &mut Vec<f32>,
    ) -> (usize, usize) {
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop;
        let n_frames = self.n_frames(samples.len());
        let n_bins = self.n_bins();

        let center_off = if self.cfg.center {
            (n_fft / 2) as isize
        } else {
            0
        };

        out.resize(n_frames * n_bins, 0.0);

        let mut f = 0;
        while f < n_frames {
            let start = (f * hop) as isize - center_off;
            // The frames from `f` on that need no padding, up to eight.
            let whole = match usize::try_from(start) {
                Ok(start) if start + n_fft <= samples.len() => {
                    let fitting = (samples.len() - start - n_fft) / hop + 1;
                    fitting.min(n_frames - f).min(lane_fft::LANES)
                }
                _ => 0,
            };
            if whole >= 2 && lane_fft::supports(n_fft) {
                let frames: [&[f32]; lane_fft::LANES] = core::array::from_fn(|j| {
                    let start = start as usize + j.min(whole - 1) * hop;
                    &samples[start..start + n_fft]
                });
                let rows = &mut out[f * n_bins..(f + whole) * n_bins];
                let (fft, window) = (&self.fft, &self.window);
                self.lanes
                    .get_or_insert_with(|| LaneFft::new(fft, window))
                    .power_rows(&frames[..whole], rows);
                if SQRT {
                    simd::sqrt_in_place(rows);
                }
                f += whole;
                continue;
            }
            self.fill_windowed(samples, start);
            self.fft
                .process(&mut self.scratch_in, &mut self.scratch_out);
            let row = &mut out[f * n_bins..(f + 1) * n_bins];
            if SQRT {
                simd::complex_magnitude_into(&self.scratch_out, row);
            } else {
                simd::complex_power_into(&self.scratch_out, row);
            }
            f += 1;
        }

        (n_frames, n_bins)
    }

    /// Compute the **power** spectrogram of `samples` into a single
    /// contiguous `Vec<f32>` of shape `(n_frames, n_bins)`. Each cell is
    /// `re² + im²` — equivalent to `magnitude_flat`'s output squared,
    /// but without the per-bin `sqrt`.
    ///
    /// Useful when the next stage applies `log10` (which combines
    /// algebraically with the missing `sqrt`: `20·log10(sqrt(p)) ==
    /// 10·log10(p)`) or any other operation that doesn't need the
    /// magnitude itself. The classical fingerprinters work on power for
    /// this reason, a frame at a time through `process_frame_power`.
    ///
    /// # Example
    ///
    /// ```
    /// use audiofp::dsp::stft::{ShortTimeFFT, StftConfig};
    ///
    /// let mut stft = ShortTimeFFT::new(StftConfig::new(1024));
    /// let samples = vec![1.0_f32; 4096];
    /// let (power, n_frames, n_bins) = stft.power_flat(&samples);
    /// assert_eq!(power.len(), n_frames * n_bins);
    /// // Centre frame's DC bin dominates by orders of magnitude.
    /// let mid = (n_frames / 2) * n_bins;
    /// assert!(power[mid] > power[mid + 2] * 1_000.0);
    /// ```
    #[must_use]
    pub fn power_flat(&mut self, samples: &[f32]) -> (Vec<f32>, usize, usize) {
        let mut out = Vec::new();
        let (n_frames, n_bins) = self.power_flat_into(samples, &mut out);
        (out, n_frames, n_bins)
    }

    /// Compute the magnitude spectrogram of `samples` into a single
    /// contiguous `Vec<f32>` of shape `(n_frames, n_bins)` (row-major).
    ///
    /// Returns `(data, n_frames, n_bins)`. Far cheaper than [`magnitude`]
    /// for large inputs because it does a single allocation instead of
    /// one per frame, and it lets downstream consumers slice the
    /// spectrogram directly without indirection.
    ///
    /// [`magnitude`]: ShortTimeFFT::magnitude
    ///
    /// # Example
    ///
    /// ```
    /// use audiofp::dsp::stft::{ShortTimeFFT, StftConfig};
    ///
    /// let mut stft = ShortTimeFFT::new(StftConfig::new(1024));
    /// let samples = vec![0.0_f32; 16_000];
    /// let (mag, n_frames, n_bins) = stft.magnitude_flat(&samples);
    /// assert_eq!(mag.len(), n_frames * n_bins);
    /// assert_eq!(n_bins, 513);
    /// ```
    #[must_use]
    pub fn magnitude_flat(&mut self, samples: &[f32]) -> (Vec<f32>, usize, usize) {
        if samples.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let mut out = Vec::new();
        let (n_frames, n_bins) = self.flat_frames::<true>(samples, &mut out);
        (out, n_frames, n_bins)
    }

    /// Streaming variant: window one `n_fft`-sized frame and emit its
    /// **power** spectrum (`re² + im²`) into `out` (`n_bins` long).
    ///
    /// Same as [`process_frame`] but skips the per-bin `sqrt`. Useful in
    /// the streaming fingerprinter front-ends, where every step downstream
    /// applies `log10` (or band-summing) and absorbing the `sqrt` is a
    /// simple constant adjustment.
    ///
    /// [`process_frame`]: ShortTimeFFT::process_frame
    ///
    /// # Errors
    ///
    /// Returns [`AfpError::Config`](crate::AfpError::Config) if
    /// `frame.len() != n_fft` or `out.len() != n_bins`.
    ///
    /// # Example
    ///
    /// ```
    /// # fn main() -> audiofp::Result<()> {
    /// use audiofp::dsp::stft::{ShortTimeFFT, StftConfig};
    ///
    /// let mut stft = ShortTimeFFT::new(StftConfig::new(256));
    /// let frame = vec![0.0_f32; 256];
    /// let mut out = vec![0.0_f32; 129]; // n_fft/2 + 1
    /// stft.process_frame_power(&frame, &mut out)?;
    /// assert!(out.iter().all(|&p| p == 0.0)); // silent input → zero power
    /// # Ok(())
    /// # }
    /// ```
    pub fn process_frame_power(&mut self, frame: &[f32], out: &mut [f32]) -> crate::Result<()> {
        self.run_frame(frame, out, crate::dsp::simd::complex_power_into)
    }

    /// Streaming variant: window one `n_fft`-sized frame and emit its
    /// magnitude spectrum into `out` (`n_bins` long).
    ///
    /// # Errors
    ///
    /// Returns [`AfpError::Config`](crate::AfpError::Config) if
    /// `frame.len() != n_fft` or `out.len() != n_bins`.
    pub fn process_frame(&mut self, frame: &[f32], out: &mut [f32]) -> crate::Result<()> {
        self.run_frame(frame, out, crate::dsp::simd::complex_magnitude_into)
    }

    /// Power spectra of up to eight frames at once: frame `j` into row `j`
    /// of `out` (`n_bins` values each), bit-identical to calling
    /// [`process_frame_power`](Self::process_frame_power) on every frame.
    ///
    /// For an `n_fft` that [`lane_fft::supports`] and two or more frames the
    /// frames share one eight-lane transform; otherwise they go one at a
    /// time. The eight-lane tables are built on the first such batch.
    ///
    /// # Errors
    ///
    /// [`AfpError::Config`](crate::AfpError::Config) if `frames` is empty or
    /// holds more than eight frames, a frame is not `n_fft` samples, or
    /// `out.len() != frames.len() * n_bins`.
    pub(crate) fn process_frames_power(
        &mut self,
        frames: &[&[f32]],
        out: &mut [f32],
    ) -> crate::Result<()> {
        let n_bins = self.n_bins();
        if frames.is_empty()
            || frames.len() > lane_fft::LANES
            || out.len() != frames.len() * n_bins
            || frames.iter().any(|f| f.len() != self.cfg.n_fft)
        {
            return Err(crate::AfpError::Config(alloc::format!(
                "process_frames_power needs 1..={} frames of n_fft = {} samples and \
                 frames.len() * {n_bins} output values (got {} frames, {} values)",
                lane_fft::LANES,
                self.cfg.n_fft,
                frames.len(),
                out.len()
            )));
        }
        if frames.len() >= 2 && lane_fft::supports(self.cfg.n_fft) {
            let (fft, window) = (&self.fft, &self.window);
            self.lanes
                .get_or_insert_with(|| LaneFft::new(fft, window))
                .power_rows(frames, out);
            return Ok(());
        }
        for (frame, row) in frames.iter().zip(out.chunks_exact_mut(n_bins)) {
            self.process_frame_power(frame, row)?;
        }
        Ok(())
    }

    /// Band powers of up to eight frames at once: lane `j` of `sums[b]` is
    /// the sum of frame `j`'s power over the bins of `bands[b]`
    /// (`(first, one past the last)`), bit-identical to summing that range of
    /// its [`process_frame_power`](Self::process_frame_power) row. Lanes past
    /// `frames.len()` are zero.
    ///
    /// # Panics
    ///
    /// If `frames` is empty or holds more than eight frames, a frame is not
    /// `n_fft` samples, a band reaches past `n_bins`, or `sums` is not as
    /// long as `bands`.
    pub(crate) fn frames_band_power(
        &mut self,
        frames: &[&[f32]],
        bands: &[(usize, usize)],
        sums: &mut [f32x8],
    ) {
        assert!((1..=lane_fft::LANES).contains(&frames.len()));
        assert!(frames.iter().all(|f| f.len() == self.cfg.n_fft));
        assert_eq!(bands.len(), sums.len());
        if frames.len() >= 2 && lane_fft::supports(self.cfg.n_fft) {
            let (fft, window) = (&self.fft, &self.window);
            self.lanes
                .get_or_insert_with(|| LaneFft::new(fft, window))
                .band_sums(frames, bands, sums);
            return;
        }
        sums.fill(f32x8::ZERO);
        let sums: &mut [f32] = bytemuck::cast_slice_mut(sums);
        for (j, frame) in frames.iter().enumerate() {
            simd::mul_into(frame, &self.window, &mut self.scratch_in);
            self.fft
                .process(&mut self.scratch_in, &mut self.scratch_out);
            let sums = sums.chunks_exact_mut(lane_fft::LANES);
            for (sum, &(from, to)) in sums.zip(bands) {
                sum[j] = self.scratch_out[from..to]
                    .iter()
                    .map(|c| c.re * c.re + c.im * c.im)
                    .sum();
            }
        }
    }

    /// Shared single-frame pipeline: validate lengths, apply the window,
    /// run the FFT, then reduce the complex spectrum with `compute`
    /// ([`simd::complex_power_into`](crate::dsp::simd::complex_power_into) or
    /// [`simd::complex_magnitude_into`](crate::dsp::simd::complex_magnitude_into)).
    fn run_frame(
        &mut self,
        frame: &[f32],
        out: &mut [f32],
        compute: fn(&[Complex<f32>], &mut [f32]),
    ) -> crate::Result<()> {
        if frame.len() != self.cfg.n_fft {
            return Err(crate::AfpError::Config(alloc::format!(
                "frame length must equal n_fft: got {}, expected {}",
                frame.len(),
                self.cfg.n_fft
            )));
        }
        if out.len() != self.n_bins() {
            return Err(crate::AfpError::Config(alloc::format!(
                "out length must equal n_bins: got {}, expected {}",
                out.len(),
                self.n_bins()
            )));
        }

        crate::dsp::simd::mul_into(frame, &self.window, &mut self.scratch_in);

        self.fft
            .process(&mut self.scratch_in, &mut self.scratch_out);

        compute(&self.scratch_out, out);

        Ok(())
    }

    /// Fill `scratch_in` with `samples[start..start+n_fft] * window`,
    /// reflecting indices that fall outside `samples` when the config
    /// uses centred framing.
    ///
    /// Hot-path optimised: when the window slot lives entirely inside
    /// the input buffer (which is true for almost every frame in any
    /// non-edge audio), we take a fast path with no per-sample bounds
    /// or reflect check.
    fn fill_windowed(&mut self, samples: &[f32], start: isize) {
        let n_fft = self.cfg.n_fft;
        let len = samples.len();

        // Fast inner path — window slot fully inside `samples`.
        if start >= 0 && (start as usize).saturating_add(n_fft) <= len {
            let s_off = start as usize;
            let src = &samples[s_off..s_off + n_fft];
            let win = &self.window[..n_fft];
            let dst = &mut self.scratch_in[..n_fft];

            crate::dsp::simd::mul_into(src, win, dst);
            return;
        }

        // Slow path — at the buffer edges, with bounds + reflect check.
        for k in 0..n_fft {
            let idx = start + k as isize;
            let s = if (0..len as isize).contains(&idx) {
                samples[idx as usize]
            } else if self.cfg.center {
                samples[reflect(idx, len)]
            } else {
                0.0
            };
            self.scratch_in[k] = s * self.window[k];
        }
    }
}

/// Reflect `i` into `[0, len)` using the convention `numpy.pad(mode="reflect")`
/// uses: edges are not repeated. Pattern for `len = 5`: `…3 2 1 2 3 4 5 4 3…`.
fn reflect(i: isize, len: usize) -> usize {
    let n = len as isize;
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut j = i.rem_euclid(period);
    if j >= n {
        j = period - j;
    }
    j as usize
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::dsp::assert_relative_eq;
    use alloc::string::ToString;
    use core::f32::consts::PI;

    /// The real FFT as it was before the post-processing ran eight pairs
    /// at a time: the same packing and complex FFT, then one bin and its
    /// mirror per step.
    fn reference_real_fft(input: &[f32]) -> Vec<Complex<f32>> {
        let len = input.len();
        if len == 1 {
            return vec![Complex::new(input[0], 0.0)];
        }
        let mut output: Vec<Complex<f32>> = input
            .chunks_exact(2)
            .map(|pair| Complex::new(pair[0], pair[1]))
            .collect();
        FftPlannerScalar::new()
            .plan_fft_forward(len / 2)
            .process(&mut output);
        output.push(Complex::new(0.0, 0.0));

        let twiddle_count = if len.is_multiple_of(4) {
            len / 4
        } else {
            len / 4 + 1
        };
        let twiddles: Vec<Complex<f32>> = (1..twiddle_count)
            .map(|k| {
                let angle = -2.0 * core::f64::consts::PI / len as f64 * k as f64;
                Complex::new(libm::cos(angle) as f32, libm::sin(angle) as f32) * 0.5
            })
            .collect();

        let n_bins = output.len();
        let (left, right) = output.split_at_mut(n_bins / 2);
        let dc = left[0];
        left[0] = Complex::new(dc.re + dc.im, 0.0);
        let right_len = right.len();
        right[right_len - 1] = Complex::new(dc.re - dc.im, 0.0);
        let left = &mut left[1..];
        let right = &mut right[..right_len - 1];
        for (twiddle, (out, out_rev)) in twiddles
            .iter()
            .zip(left.iter_mut().zip(right.iter_mut().rev()))
        {
            let sum = *out + *out_rev;
            let diff = *out - *out_rev;
            let twiddled_re_sum = sum * twiddle.re;
            let twiddled_im_sum = sum * twiddle.im;
            let twiddled_re_diff = diff * twiddle.re;
            let twiddled_im_diff = diff * twiddle.im;
            let half_sum_re = 0.5 * sum.re;
            let half_diff_im = 0.5 * diff.im;
            let output_twiddled_real = twiddled_re_sum.im + twiddled_im_diff.re;
            let output_twiddled_im = twiddled_im_sum.im - twiddled_re_diff.re;
            *out = Complex::new(
                half_sum_re + output_twiddled_real,
                half_diff_im + output_twiddled_im,
            );
            *out_rev = Complex::new(
                half_sum_re - output_twiddled_real,
                output_twiddled_im - half_diff_im,
            );
        }
        if n_bins % 2 == 1 {
            output[n_bins / 2].im = -output[n_bins / 2].im;
        }
        output
    }

    #[test]
    fn real_fft_matches_the_one_pair_per_step_reference_bit_for_bit() {
        let mut state = 0x9E37_79B9_u32;
        let mut noise = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as i32 as f32 * (1.0 / 2_147_483_648.0)
        };
        // Every length from "no pairs at all" through "tail only", "one
        // wide chunk" and "wide chunks plus a tail" (len / 4 - 1 pairs).
        for exp in 0..=13 {
            let len = 1_usize << exp;
            let input: Vec<f32> = (0..len).map(|_| noise()).collect();
            let want = reference_real_fft(&input);

            let mut fft = RealFft::new(len);
            let mut scratch = input.clone();
            let mut got = vec![Complex::new(f32::NAN, f32::NAN); len / 2 + 1];
            fft.process(&mut scratch, &mut got);

            let bits = |spectrum: &[Complex<f32>]| -> Vec<(u32, u32)> {
                spectrum
                    .iter()
                    .map(|bin| (bin.re.to_bits(), bin.im.to_bits()))
                    .collect()
            };
            assert!(bits(&got) == bits(&want), "len {len}: spectrum differs");
        }
    }

    #[test]
    fn reflect_matches_numpy() {
        // np.pad([0,1,2,3,4], 3, mode='reflect') == [3,2,1,0,1,2,3,4,3,2,1]
        let want = [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1];
        for (i, w) in (-3..8).zip(want) {
            assert_eq!(reflect(i, 5), w, "i={i}");
        }
    }

    #[test]
    fn n_bins_and_frames() {
        let s = ShortTimeFFT::new(StftConfig::new(1024));
        assert_eq!(s.n_bins(), 513);
        // center=true, hop=256: 16000 / 256 + 1 = 63
        assert_eq!(s.n_frames(16_000), 63);
    }

    #[test]
    #[should_panic(expected = "n_fft must be a non-zero power of two")]
    fn new_panics_on_zero_n_fft() {
        let _ = ShortTimeFFT::new(StftConfig {
            n_fft: 0,
            hop: 256,
            window: WindowKind::Hann,
            center: true,
        });
    }

    #[test]
    #[should_panic(expected = "n_fft must be a non-zero power of two")]
    fn new_panics_on_non_power_of_two_n_fft() {
        let _ = ShortTimeFFT::new(StftConfig {
            n_fft: 1000,
            hop: 250,
            window: WindowKind::Hann,
            center: true,
        });
    }

    #[test]
    #[should_panic(expected = "hop must be in (0, n_fft]")]
    fn new_panics_on_zero_hop() {
        let _ = ShortTimeFFT::new(StftConfig {
            n_fft: 1024,
            hop: 0,
            window: WindowKind::Hann,
            center: true,
        });
    }

    #[test]
    #[should_panic(expected = "hop must be in (0, n_fft]")]
    fn new_panics_on_hop_greater_than_n_fft() {
        let _ = ShortTimeFFT::new(StftConfig {
            n_fft: 1024,
            hop: 2048,
            window: WindowKind::Hann,
            center: true,
        });
    }

    #[test]
    fn empty_input_produces_no_frames() {
        let mut s = ShortTimeFFT::new(StftConfig::new(1024));
        assert!(s.magnitude(&[]).is_empty());
    }

    #[test]
    fn dc_signal_concentrates_energy_in_bin_zero() {
        // For a DC input, the windowed frame is just the window, whose DFT
        // has support only on bins {0, 1, N-1} for Hann. Bin 1 carries half
        // the DC energy, but bins ≥ 2 are numerically zero.
        let mut s = ShortTimeFFT::new(StftConfig::new(1024));
        let samples = alloc::vec![1.0_f32; 4096];
        let spec = s.magnitude(&samples);
        let mid = spec.len() / 2;
        let f = &spec[mid];
        assert!(f[0] > 0.0);
        for (k, &v) in f.iter().enumerate().skip(2) {
            assert!(
                f[0] > v * 1000.0,
                "bin {k} ({v}) not negligible vs DC ({})",
                f[0]
            );
        }
    }

    #[test]
    fn pure_sine_peaks_at_expected_bin() {
        let n_fft = 1024;
        let sr = 16_000.0_f32;
        let freq = 1000.0_f32;
        let mut s = ShortTimeFFT::new(StftConfig::new(n_fft));

        // 4096 samples of a 1 kHz tone at sr=16 kHz.
        let samples: alloc::vec::Vec<f32> = (0..4096)
            .map(|n| libm::sinf(2.0 * PI * freq * n as f32 / sr))
            .collect();
        let spec = s.magnitude(&samples);

        // Expected bin = freq / (sr / n_fft) = 1000 / (16000/1024) = 64.
        let expected_bin = (freq * n_fft as f32 / sr) as usize;
        let mid = spec.len() / 2;
        let f = &spec[mid];

        let (peak_bin, _) = f
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert_eq!(peak_bin, expected_bin);
    }

    #[test]
    fn process_frame_matches_magnitude() {
        let cfg = StftConfig {
            n_fft: 256,
            hop: 256,
            window: WindowKind::Hann,
            center: false,
        };
        let mut s = ShortTimeFFT::new(cfg.clone());

        let samples: alloc::vec::Vec<f32> = (0..256)
            .map(|n| libm::sinf(2.0 * PI * n as f32 / 32.0))
            .collect();

        let mut frame_out = alloc::vec![0.0_f32; s.n_bins()];
        s.process_frame(&samples, &mut frame_out).unwrap();

        let mut s2 = ShortTimeFFT::new(cfg);
        let buf_out = s2.magnitude(&samples);

        assert_eq!(buf_out.len(), 1);
        for (a, b) in frame_out.iter().zip(buf_out[0].iter()) {
            assert_relative_eq!(*a, *b, max_relative = 1e-5);
        }
    }

    #[test]
    fn process_frame_rejects_wrong_frame_and_out_lengths() {
        let mut s = ShortTimeFFT::new(StftConfig::new(256));
        let frame = alloc::vec![0.0_f32; 256];
        let mut out = alloc::vec![0.0_f32; s.n_bins()];

        // Wrong frame length.
        let err = s.process_frame(&frame[..128], &mut out).unwrap_err();
        assert!(matches!(err, crate::AfpError::Config(_)));
        assert!(err.to_string().contains("frame length"));

        // Wrong out length.
        let mut short_out = alloc::vec![0.0_f32; s.n_bins() - 1];
        let err = s.process_frame(&frame, &mut short_out).unwrap_err();
        assert!(matches!(err, crate::AfpError::Config(_)));
        assert!(err.to_string().contains("out length"));

        // Power variant behaves identically.
        let err = s.process_frame_power(&frame[..128], &mut out).unwrap_err();
        assert!(matches!(err, crate::AfpError::Config(_)));
        let err = s.process_frame_power(&frame, &mut short_out).unwrap_err();
        assert!(matches!(err, crate::AfpError::Config(_)));

        // And the happy path still works after failed calls (no state corruption).
        s.process_frame(&frame, &mut out).unwrap();
        s.process_frame_power(&frame, &mut out).unwrap();
    }

    // `power_flat` / `power_flat_into` direct coverage.
    //
    // These two functions are the inputs to the Wang/Panako/Haitsma
    // hash builders and are exercised transitively by every classical
    // test, but had no direct unit test. They also encode the
    // identity `power = |magnitude|²` (modulo float-rounding), which
    // is the contract that lets the hash builders skip the redundant
    // `sqrt`.

    /// The flat APIs must equal transforming the padded frames one by one,
    /// whichever frames share an eight-lane transform.
    #[test]
    fn flat_spectrograms_match_one_frame_at_a_time_bit_for_bit() {
        let audio: Vec<f32> = (0..9_000_u32)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 8) as f32 / 8_388_608.0) - 1.0)
            .collect();
        for (n_fft, hop) in [(64, 16), (256, 64), (1024, 256), (2048, 2048)] {
            for center in [true, false] {
                let mut stft = ShortTimeFFT::new(StftConfig {
                    n_fft,
                    hop,
                    window: WindowKind::Hann,
                    center,
                });
                for len in [1, n_fft / 2 + 1, n_fft, 2 * n_fft + hop, audio.len()] {
                    let audio = &audio[..len];
                    let (power, n_frames, n_bins) = stft.power_flat(audio);
                    let (magnitude, ..) = stft.magnitude_flat(audio);
                    assert_eq!(n_frames, stft.n_frames(len));
                    let pad = if center { n_fft as isize / 2 } else { 0 };
                    for f in 0..n_frames {
                        let start = (f * hop) as isize - pad;
                        let frame: Vec<f32> = (start..start + n_fft as isize)
                            .map(|i| audio[reflect(i, len)])
                            .collect();
                        let row = f * n_bins..(f + 1) * n_bins;
                        let mut want = vec![0.0; n_bins];
                        let same = |a: &[f32], b: &[f32]| {
                            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
                        };
                        let at = (n_fft, center, len, f);
                        stft.process_frame_power(&frame, &mut want).unwrap();
                        assert!(same(&power[row.clone()], &want), "power {at:?}");
                        stft.process_frame(&frame, &mut want).unwrap();
                        assert!(same(&magnitude[row], &want), "magnitude {at:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn power_flat_matches_magnitude_squared() {
        // 1 kHz tone at 16 kHz — same input as `pure_sine_peaks_at_expected_bin`.
        let n_fft = 1024;
        let sr = 16_000.0_f32;
        let freq = 1_000.0_f32;
        let mut s = ShortTimeFFT::new(StftConfig::new(n_fft));

        let samples: alloc::vec::Vec<f32> = (0..4_096)
            .map(|n| libm::sinf(2.0 * core::f32::consts::PI * freq * n as f32 / sr))
            .collect();

        let (power, n_frames, n_bins) = s.power_flat(&samples);
        let magnitude = s.magnitude(&samples);

        assert_eq!(n_frames, magnitude.len());
        assert_eq!(n_bins, magnitude[0].len());
        assert_eq!(power.len(), n_frames * n_bins);
        for (f, mag_row) in magnitude.iter().enumerate() {
            for (b, &m) in mag_row.iter().enumerate() {
                let p = power[f * n_bins + b];
                // power == |magnitude|². Use a relative epsilon for
                // large magnitudes, absolute for small ones.
                let want = m * m;
                if want.abs() > 1e-3 {
                    assert_relative_eq!(p, want, max_relative = 1e-5);
                } else {
                    assert!((p - want).abs() < 1e-6, "frame={f} bin={b}: {p} vs {want}");
                }
            }
        }
    }

    #[test]
    fn power_flat_into_writes_into_caller_vec_without_realloc() {
        // Reuse a `Vec` across calls; `power_flat_into` must `resize`
        // to the right size without throwing away the existing
        // capacity (this is what makes it zero-alloc on the hot path).
        let n_fft = 1024;
        let sr = 16_000.0_f32;
        let freq = 1_000.0_f32;
        let mut s = ShortTimeFFT::new(StftConfig::new(n_fft));

        let samples: alloc::vec::Vec<f32> = (0..4_096)
            .map(|n| libm::sinf(2.0 * core::f32::consts::PI * freq * n as f32 / sr))
            .collect();

        let mut buf: alloc::vec::Vec<f32> = alloc::vec::Vec::new();
        let initial_cap = buf.capacity();
        let (n_frames, n_bins) = s.power_flat_into(&samples, &mut buf);
        let after_first = buf.capacity();

        assert_eq!(n_frames * n_bins, buf.len());
        // Capacity should be ≥ len, and on the second call should
        // not grow (the Vec already has room for this size).
        assert!(after_first >= n_frames * n_bins);

        let (n_frames2, _) = s.power_flat_into(&samples, &mut buf);
        assert_eq!(n_frames2, n_frames);
        // Capacity must be preserved (no realloc, no shrink).
        assert_eq!(buf.capacity(), after_first);

        // And: empty input clears without growing.
        let mut empty_buf: alloc::vec::Vec<f32> = alloc::vec![1.0; 64];
        let (nf, nb) = s.power_flat_into(&[], &mut empty_buf);
        assert_eq!((nf, nb), (0, 0));
        assert!(empty_buf.is_empty());
        // (Don't assert capacity here — clear() is allowed to shrink.)
        let _ = initial_cap;
    }

    #[test]
    fn n_fft_one_centered_two_samples_has_two_frames() {
        let cfg = StftConfig {
            n_fft: 1,
            hop: 1,
            window: WindowKind::Hann,
            center: true,
        };
        let s = ShortTimeFFT::new(cfg);
        assert_eq!(s.n_frames(0), 0);
        assert_eq!(s.n_frames(2), 2);
    }

    #[test]
    fn n_fft_one_centered_power_matches_two_frames() {
        let mut s = ShortTimeFFT::new(StftConfig {
            n_fft: 1,
            hop: 1,
            window: WindowKind::Hann,
            center: true,
        });
        let samples = [2.0_f32, 3.0];
        let (power, n_frames, _) = s.power_flat(&samples);
        assert_eq!(n_frames, 2);
        assert_eq!(power.len(), 2);
        assert_eq!(power, [4.0, 9.0]);
    }
}
