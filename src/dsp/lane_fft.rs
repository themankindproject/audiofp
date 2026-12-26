//! Power spectra of eight STFT frames at once, one frame per SIMD lane.
//!
//! [`ShortTimeFFT::process_frame_power`](super::stft::ShortTimeFFT::process_frame_power)
//! transforms one frame at a time, and its FFT was about half of what Wang
//! and Panako extraction spent and nearly all of what Haitsma spent. This
//! module runs the same [`Fft`] on eight frames side by side: every `f32`
//! operation becomes the same operation on an `f32x8` whose lane `j` holds
//! frame `j`, in the same order and with nothing fused, so each power value
//! is bit-identical to the one-frame path on every target.
//!
//! The real-FFT post-processing is [`untangle`] from [`stft`](super::stft)
//! and the power step is the one in
//! [`simd::complex_power_into`](super::simd::complex_power_into), both
//! applied lane-wise.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use num_complex::Complex;
use wide::f32x8;

use super::fft::Fft;
use super::simd::transpose8;
use super::stft::{RealFft, untangle};

/// Frames transformed per call: one per `f32x8` lane.
pub(crate) const LANES: usize = 8;

/// Whether [`LaneFft`] takes frames of `n_fft` samples. Shorter ones are not
/// worth the transposes, and frames under eight samples do not fill one.
pub(crate) fn supports(n_fft: usize) -> bool {
    n_fft >= 256 && n_fft.is_power_of_two()
}

/// Eight-lane power spectra for one `n_fft` (see the module docs).
///
/// Built with [`new`](Self::new) it is the packed real-input transform
/// described there. Built with [`new_unpacked`](Self::new_unpacked) it runs the
/// complex transform of length `n_fft` itself on samples with a zero
/// imaginary part, for callers pinned to that arithmetic.
///
/// Holds about `n_fft · 46` bytes of tables and lane buffers (47 KB at
/// `n_fft = 1024`, 94 KB at 2048, most of it the lane buffer).
pub(crate) struct LaneFft {
    n_fft: usize,
    /// Complex FFT length: `n_fft / 2`, or `n_fft` when unpacked.
    half: usize,
    fft: Fft,
    window: Vec<f32>,
    /// The real-FFT post-processing twiddles, copied from the one-frame
    /// [`RealFft`] so both paths use the same values.
    post_re: Vec<f32>,
    post_im: Vec<f32>,
    /// `half + 1` complex values per lane (the extra one is the Nyquist bin
    /// of the real spectrum).
    bins: Vec<Complex<f32x8>>,
}

impl LaneFft {
    /// Tables for `n_fft` (which [`supports`] must accept), from the scalar
    /// transform `fft` and the analysis `window` it is paired with.
    pub(crate) fn new(fft: &RealFft, window: &[f32]) -> Self {
        let (post_re, post_im) = fft.post_twiddles();
        Self {
            post_re: post_re.to_vec(),
            post_im: post_im.to_vec(),
            ..Self::with_complex_len(window.len() / 2, window)
        }
    }

    /// Tables for the complex transform of `window.len()` windowed real
    /// samples. Only [`power_at`](Self::power_at) works on it.
    #[cfg(feature = "classical-watermark")]
    pub(crate) fn new_unpacked(window: &[f32]) -> Self {
        Self::with_complex_len(window.len(), window)
    }

    fn with_complex_len(half: usize, window: &[f32]) -> Self {
        let n_fft = window.len();
        assert!(
            supports(n_fft),
            "no eight-lane transform of {n_fft} samples"
        );
        Self {
            n_fft,
            half,
            fft: Fft::forward(half),
            window: window.to_vec(),
            post_re: Vec::new(),
            post_im: Vec::new(),
            bins: vec![Complex::new(f32x8::ZERO, f32x8::ZERO); half + 1],
        }
    }

    /// Power spectra (`n_fft / 2 + 1` bins) of `frames` (one to eight, each
    /// `n_fft` samples) into consecutive rows of `out`, each bit-identical
    /// to `ShortTimeFFT::process_frame_power` on that frame.
    pub(crate) fn power_rows(&mut self, frames: &[&[f32]], out: &mut [f32]) {
        let n_bins = self.half + 1;
        debug_assert!((1..=LANES).contains(&frames.len()));
        debug_assert!(frames.iter().all(|f| f.len() == self.n_fft));
        debug_assert_eq!(out.len(), frames.len() * n_bins);
        self.transform(frames);
        self.power(0..n_bins);
        let (blocks, tail) = self.bins.as_chunks::<LANES>();
        for (k, block) in blocks.iter().enumerate() {
            let at = k * LANES;
            let rows = transpose8(core::array::from_fn(|j| block[j].re));
            for (row, values) in out.chunks_exact_mut(n_bins).zip(rows) {
                row[at..at + LANES].copy_from_slice(&values.to_array());
            }
        }
        let at = n_bins - tail.len();
        for (k, bin) in tail.iter().enumerate() {
            for (row, value) in out.chunks_exact_mut(n_bins).zip(bin.re.to_array()) {
                row[at + k] = value;
            }
        }
    }

    /// Sum the power of `frames` (one to eight) over each of `bands`,
    /// `(first bin, one past the last)`: lane `j` of `sums[b]` is band `b`
    /// of frame `j`, and lanes without a frame are zero.
    ///
    /// Each sum adds its bins in ascending order, as summing that range of a
    /// [`power_rows`](Self::power_rows) row does, so it is bit-identical to
    /// that sum. Only the bins between the lowest and highest band are
    /// computed, and no row is ever written out.
    pub(crate) fn band_sums(
        &mut self,
        frames: &[&[f32]],
        bands: &[(usize, usize)],
        sums: &mut [f32x8],
    ) {
        debug_assert!((1..=LANES).contains(&frames.len()));
        debug_assert!(frames.iter().all(|f| f.len() == self.n_fft));
        debug_assert_eq!(bands.len(), sums.len());
        let first = bands.iter().map(|b| b.0).min().unwrap_or(0);
        let end = bands.iter().map(|b| b.1).max().unwrap_or(0);
        self.transform(frames);
        self.power(first..end);
        for (sum, &(from, to)) in sums.iter_mut().zip(bands) {
            *sum = self.bins[from..to]
                .iter()
                .fold(f32x8::ZERO, |acc, bin| acc + bin.re);
        }
    }

    /// The power of `frames` (one to eight) at `bins` alone: value `k` of row
    /// `j` of `out` is bin `bins[k]` of frame `j`.
    #[cfg(feature = "classical-watermark")]
    pub(crate) fn power_at(&mut self, frames: &[&[f32]], bins: &[usize], out: &mut [f32]) {
        debug_assert!((1..=LANES).contains(&frames.len()));
        debug_assert!(frames.iter().all(|f| f.len() == self.n_fft));
        debug_assert_eq!(out.len(), frames.len() * bins.len());
        let (Some(first), Some(last)) = (bins.iter().min(), bins.iter().max()) else {
            return;
        };
        self.transform(frames);
        let packed = self.half != self.n_fft;
        if packed {
            self.power(*first..last + 1);
        }
        for (k, &bin) in bins.iter().enumerate() {
            let Complex { re, im } = self.bins[bin];
            let power = if packed { re } else { re * re + im * im };
            let rows = out.chunks_exact_mut(bins.len());
            for (row, power) in rows.zip(power.to_array()) {
                row[k] = power;
            }
        }
    }

    /// The FFT of the windowed `frames`, one per lane.
    ///
    /// Lanes without a frame are zero, so whatever the last call left there
    /// stays out of the arithmetic.
    fn transform(&mut self, frames: &[&[f32]]) {
        // The full batch, nearly every call, gets a copy of the loop with no
        // question of which lanes have a frame.
        if let Ok(all) = <&[&[f32]; LANES]>::try_from(frames) {
            self.gather(|lane| Some(all[lane]));
        } else {
            self.gather(|lane| frames.get(lane).copied());
        }
        self.fft.process_eight(&mut self.bins[..self.half]);
    }

    /// Window the frame of every lane and put its samples in their slots.
    ///
    /// The frames are read eight values of each at a time, windowed as
    /// `simd::mul_into` does it, then transposed so that each sample's real
    /// and imaginary parts are one vector over the lanes.
    ///
    /// The slots are filled one stretch of them after another. In the order of
    /// the samples, neighbouring writes would lie a power of two apart and
    /// keep evicting each other from the cache.
    #[inline(always)]
    fn gather<'a>(&mut self, frame: impl Fn(usize) -> Option<&'a [f32]>) {
        let frames: [Option<&[[f32; 8]]>; LANES] =
            core::array::from_fn(|lane| frame(lane).map(|f| f.as_chunks::<8>().0));
        let (windows, _) = self.window.as_chunks::<8>();
        let columns = |k: usize| {
            let window = f32x8::from(windows[k]);
            transpose8(core::array::from_fn(|lane| match frames[lane] {
                Some(frame) => f32x8::from(frame[k]) * window,
                None => f32x8::ZERO,
            }))
        };
        let bins = &mut self.bins;
        let (starts, base) = self.fft.slots();
        if self.half == self.n_fft {
            // Unpacked: every sample is a real part of its own.
            let (stretches, _) = starts.as_chunks::<8>();
            for (x, starts) in stretches.iter().enumerate() {
                for y in 0..base {
                    let columns = columns(x + y * stretches.len());
                    for (start, column) in starts.iter().zip(columns) {
                        bins[start + y] = Complex::new(column, f32x8::ZERO);
                    }
                }
            }
            return;
        }
        let (stretches, _) = starts.as_chunks::<4>();
        for (x, starts) in stretches.iter().enumerate() {
            for y in 0..base {
                let columns = columns(x + y * stretches.len());
                for (j, start) in starts.iter().enumerate() {
                    bins[start + y] = Complex::new(columns[2 * j], columns[2 * j + 1]);
                }
            }
        }
    }

    /// `RealFft::process`'s post-processing, then `|X|²` into the real part,
    /// for `range`. Other bins are left meaningless.
    fn power(&mut self, range: Range<usize>) {
        let half = self.half;
        let bins = &mut self.bins[..=half];
        let dc = bins[0];
        bins[0] = Complex::new(dc.re + dc.im, f32x8::ZERO);
        bins[half] = Complex::new(dc.re - dc.im, f32x8::ZERO);
        // Bin `1 + i` is computed together with bin `half - 1 - i`. Pairs
        // move inwards, so those before the first one with a bin in range
        // can be skipped.
        let outside = range.start.min((half + 1).saturating_sub(range.end));
        let twiddles = self.post_re.iter().zip(&self.post_im);
        for (i, (&t_re, &t_im)) in twiddles.enumerate().skip(outside.saturating_sub(1)) {
            let (at, mirror) = (1 + i, half - 1 - i);
            let (bin, mirrored) = untangle(
                (bins[at].re, bins[at].im),
                (bins[mirror].re, bins[mirror].im),
                (f32x8::splat(t_re), f32x8::splat(t_im)),
                f32x8::splat(0.5),
            );
            bins[at] = Complex::new(bin.0, bin.1);
            bins[mirror] = Complex::new(mirrored.0, mirrored.1);
        }
        // `half + 1` bins: the centre one has no partner and is conjugated.
        bins[half / 2].im = -bins[half / 2].im;
        for bin in &mut bins[range] {
            bin.re = bin.re * bin.re + bin.im * bin.im;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::stft::{ShortTimeFFT, StftConfig};
    use crate::dsp::windows::WindowKind;
    #[cfg(feature = "classical-watermark")]
    use rustfft::FftPlannerScalar;

    /// Deterministic samples with a spread of magnitudes, signed zeros and
    /// subnormals mixed in.
    fn signal(seed: u32, n: usize) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                match x % 97 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f32::from_bits(x % 0x007F_FFFF + 1),
                    3 => (x as i32 as f32) * 1e-3,
                    _ => {
                        let t = i as f32 / 8_000.0;
                        0.6 * (2.0 * core::f32::consts::PI * 440.0 * t).sin()
                            + (x as i32 as f32) / i32::MAX as f32 * 0.2
                    }
                }
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn supports_powers_of_two_from_256() {
        for n_fft in [256, 512, 1024, 2048, 16_384] {
            assert!(supports(n_fft), "{n_fft}");
        }
        for n_fft in [0, 1, 2, 16, 128, 1000, 1536, 3000] {
            assert!(!supports(n_fft), "{n_fft}");
        }
    }

    /// The unpacked transform against rustfft on `sample * window + 0i`.
    #[cfg(feature = "classical-watermark")]
    #[test]
    fn unpacked_power_matches_the_full_complex_fft_bit_for_bit() {
        for n_fft in [256, 1024, 2048] {
            let window: Vec<f32> = (0..n_fft).map(|i| 0.5 + (i % 7) as f32 / 9.0).collect();
            let mut lanes = LaneFft::new_unpacked(&window);
            let fft = FftPlannerScalar::new().plan_fft_forward(n_fft);
            let bins = [3, 0, n_fft / 2, 17, n_fft / 2 - 1, 40];
            for count in [LANES, 1, 5] {
                let frames: Vec<Vec<f32>> = (0..count as u32)
                    .map(|s| signal(0xACE + s, n_fft))
                    .collect();
                let refs: Vec<&[f32]> = frames.iter().map(Vec::as_slice).collect();
                let mut got = vec![0.0; count * bins.len()];
                lanes.power_at(&refs, &bins, &mut got);
                for (frame, row) in frames.iter().zip(got.chunks_exact(bins.len())) {
                    let mut buffer: Vec<Complex<f32>> = frame
                        .iter()
                        .zip(&window)
                        .map(|(s, w)| Complex::new(s * w, 0.0))
                        .collect();
                    fft.process(&mut buffer);
                    let want: Vec<f32> = bins
                        .iter()
                        .map(|&bin| {
                            buffer[bin].re * buffer[bin].re + buffer[bin].im * buffer[bin].im
                        })
                        .collect();
                    assert_eq!(bits(row), bits(&want), "n_fft {n_fft}, {count} frames");
                }
            }
        }
    }

    /// Band sums must equal summing the same bins of each frame's own power
    /// row, wherever the bands lie: at either end of the spectrum, around
    /// its centre, and with gaps.
    #[test]
    fn band_sums_match_summing_the_rows_bit_for_bit() {
        for n_fft in [256, 512, 2048] {
            let half = n_fft / 2;
            let window: Vec<f32> = (0..n_fft).map(|i| 0.5 + (i % 7) as f32 / 9.0).collect();
            let mut lanes = LaneFft::new(&RealFft::new(n_fft), &window);
            let n_bins = half + 1;
            let layouts: [&[(usize, usize)]; 8] = [
                &[(0, n_bins)],
                &[(0, 1), (half, n_bins)],
                &[(1, 2), (2, 5)],
                &[(half - 2, half)],
                &[(half / 2, half / 2 + 1)],
                &[
                    (half / 8, half / 4),
                    (half / 4, half / 2),
                    (half / 2, half - half / 5),
                ],
                &[(half / 2 + 3, half - 9), (half - 9, half - 8)],
                &[(half / 3, half / 3 + 2), (half / 2 + 1, half / 2 + 2)],
            ];
            for (seed, bands) in layouts.into_iter().enumerate() {
                for count in [1, 3, LANES] {
                    let frames: Vec<Vec<f32>> = (0..count as u32)
                        .map(|s| signal(0x51 + 16 * seed as u32 + s, n_fft))
                        .collect();
                    let refs: Vec<&[f32]> = frames.iter().map(Vec::as_slice).collect();
                    let mut rows = vec![0.0; count * n_bins];
                    lanes.power_rows(&refs, &mut rows);
                    let mut sums = vec![f32x8::splat(f32::NAN); bands.len()];
                    lanes.band_sums(&refs, bands, &mut sums);
                    for (sum, &(from, to)) in sums.iter().zip(bands) {
                        let mut want = [0.0_f32; LANES];
                        for (want, row) in want.iter_mut().zip(rows.chunks_exact(n_bins)) {
                            *want = row[from..to].iter().sum();
                        }
                        assert_eq!(
                            bits(&sum.to_array()),
                            bits(&want),
                            "n_fft {n_fft}, bins {from}..{to}, {count} frames"
                        );
                    }
                }
            }
        }
    }

    /// Batches of every size, through `ShortTimeFFT`, against one frame at
    /// a time — including a full batch of loud frames before each partial
    /// one, so stale lanes would show up.
    #[test]
    fn power_rows_match_process_frame_power_bit_for_bit() {
        for n_fft in [256, 512, 1024, 2048, 4096] {
            for window in [WindowKind::Hann, WindowKind::Hamming] {
                let hop = n_fft / 8;
                let mut stft = ShortTimeFFT::new(StftConfig {
                    n_fft,
                    hop,
                    window,
                    center: false,
                });
                let n_bins = stft.n_bins();
                let audio = signal(n_fft as u32, n_fft + 16 * hop);
                let loud: Vec<f32> = audio.iter().map(|v| v * 3e4).collect();
                for count in 1..=LANES {
                    let louds: Vec<&[f32]> = (0..LANES)
                        .map(|j| &loud[j * hop..j * hop + n_fft])
                        .collect();
                    let mut sink = vec![0.0; LANES * n_bins];
                    stft.process_frames_power(&louds, &mut sink).unwrap();

                    let frames: Vec<&[f32]> = (0..count)
                        .map(|j| &audio[(j + 3) * hop..(j + 3) * hop + n_fft])
                        .collect();
                    let mut got = vec![0.0; count * n_bins];
                    stft.process_frames_power(&frames, &mut got).unwrap();
                    for (j, frame) in frames.iter().enumerate() {
                        let mut want = vec![0.0; n_bins];
                        stft.process_frame_power(frame, &mut want).unwrap();
                        assert!(
                            bits(&got[j * n_bins..(j + 1) * n_bins]) == bits(&want),
                            "n_fft {n_fft}, {window:?}, batch of {count}, frame {j}"
                        );
                    }
                }
            }
        }
    }
}
