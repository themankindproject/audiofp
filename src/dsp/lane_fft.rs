//! Power spectra of eight STFT frames at once, one frame per SIMD lane.
//!
//! [`ShortTimeFFT::process_frame_power`](super::stft::ShortTimeFFT::process_frame_power)
//! transforms one frame at a time with rustfft's scalar plan, and that FFT
//! is about half of what Wang and Panako extraction spend and nearly all of
//! what Haitsma spends. This module runs
//! the same plan on eight frames side by side: every `f32` operation of the
//! scalar code becomes the same operation on an `f32x8` whose lane `j`
//! holds frame `j`. Lanes never mix, and every lane gets the scalar code's
//! adds, subtracts, multiplies and negations, in the same order and with
//! nothing fused, so each power value is bit-identical to the one-frame
//! path on every target.
//!
//! The plan reproduced is the one rustfft 6.4's `FftPlannerScalar` builds
//! for a complex length `2^e` with `e ≥ 7` (128, 256, 512, …), that is
//! `n_fft` = 256, 512, 1024, …: `Radix4` over an 8-point base when `e` is
//! odd and over a 16-point base when it is even. That is a base-4
//! digit-reversed transpose, `Butterfly8` or `Butterfly16` on every
//! base-length chunk, then radix-4 layers with twiddles. The real-FFT
//! post-processing is [`untangle`] from [`stft`](super::stft) and the power
//! step is the one in
//! [`simd::complex_power_into`](super::simd::complex_power_into), both
//! applied lane-wise. [`supports`] says which sizes this covers; callers
//! use the one-frame path for the rest.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use wide::{f32x4, f32x8};

use super::stft::{RealFft, untangle};

/// Frames transformed per call: one per `f32x8` lane.
pub(crate) const LANES: usize = 8;

/// Whether [`LaneFft`] reproduces rustfft's scalar plan for `n_fft`: a
/// complex length `n_fft / 2 = 2^e` with `e ≥ 7`, which rustfft's scalar
/// planner turns into `Radix4` over a [`base_len`]-point butterfly. Shorter
/// lengths get dedicated butterflies, not reproduced here.
pub(crate) fn supports(n_fft: usize) -> bool {
    n_fft >= 256 && n_fft.is_power_of_two()
}

/// The base butterfly rustfft's planner puts under `Radix4` for the complex
/// length `half` (a power of two): 8 points when `log2(half)` is odd, 16
/// when it is even, so that `half / base` is a power of four.
fn base_len(half: usize) -> usize {
    if half.trailing_zeros() % 2 == 1 {
        8
    } else {
        16
    }
}

/// Turn eight rows of eight values into eight columns, or back: value `j` of
/// result `k` is value `k` of row `j`.
///
/// Built from 4×4 blocks, which are shuffles on every target with 128-bit
/// vectors; `f32x8::transpose` moves the values one by one without AVX.
#[inline(always)]
fn transpose8(rows: [f32x8; LANES]) -> [f32x8; LANES] {
    let rows: [[f32x4; 2]; LANES] = bytemuck::cast(rows);
    let block =
        |from: usize, half: usize| f32x4::transpose(core::array::from_fn(|j| rows[from + j][half]));
    let (left, left_low) = (block(0, 0), block(4, 0));
    let (right, right_low) = (block(0, 1), block(4, 1));
    core::array::from_fn(|k| {
        bytemuck::cast(if k < 4 {
            [left[k], left_low[k]]
        } else {
            [right[k - 4], right_low[k - 4]]
        })
    })
}

/// Eight complex values, one per lane. The methods are the `num_complex`
/// operators rustfft applies, with the same operand pairing.
#[derive(Clone, Copy)]
struct C8 {
    re: f32x8,
    im: f32x8,
}

impl C8 {
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    /// `Complex * Complex` with a twiddle shared by all lanes.
    #[inline(always)]
    fn mul_twiddle(self, (t_re, t_im): (f32, f32)) -> Self {
        let (t_re, t_im) = (f32x8::splat(t_re), f32x8::splat(t_im));
        Self {
            re: self.re * t_re - self.im * t_im,
            im: self.re * t_im + self.im * t_re,
        }
    }

    /// `Complex * T`.
    #[inline(always)]
    fn scale(self, s: f32x8) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// rustfft's forward `rotate_90`: `(im, -re)`. `wide` negates by flipping
    /// the sign bit, as scalar negation does, so signed zeros match too.
    #[inline(always)]
    fn rotate_90(self) -> Self {
        Self {
            re: self.im,
            im: -self.re,
        }
    }
}

/// rustfft's `Butterfly2::perform_fft_strided`.
#[inline(always)]
fn butterfly2(a: C8, b: C8) -> (C8, C8) {
    (a.add(b), a.sub(b))
}

/// rustfft's forward `Butterfly4::perform_fft_contiguous`.
#[inline(always)]
fn butterfly4([v0, v1, v2, v3]: [C8; 4]) -> [C8; 4] {
    let (v0, v2) = butterfly2(v0, v2);
    let (v1, v3) = butterfly2(v1, v3);
    let v3 = v3.rotate_90();
    let (v0, v1) = butterfly2(v0, v1);
    let (v2, v3) = butterfly2(v2, v3);
    [v0, v2, v1, v3]
}

/// rustfft's forward `Butterfly8::perform_fft_contiguous`.
#[inline(always)]
fn butterfly8(x: [C8; 8], root2: f32x8) -> [C8; 8] {
    let s0 = butterfly4([x[0], x[2], x[4], x[6]]);
    let mut s1 = butterfly4([x[1], x[3], x[5], x[7]]);
    s1[1] = s1[1].rotate_90().add(s1[1]).scale(root2);
    s1[2] = s1[2].rotate_90();
    s1[3] = s1[3].rotate_90().sub(s1[3]).scale(root2);
    let (a0, b0) = butterfly2(s0[0], s1[0]);
    let (a1, b1) = butterfly2(s0[1], s1[1]);
    let (a2, b2) = butterfly2(s0[2], s1[2]);
    let (a3, b3) = butterfly2(s0[3], s1[3]);
    [a0, a1, a2, a3, b0, b1, b2, b3]
}

/// Lane `k` of an in-place chunk as one complex value.
#[inline(always)]
fn at<const N: usize>(re: &[f32x8; N], im: &[f32x8; N], k: usize) -> C8 {
    C8 {
        re: re[k],
        im: im[k],
    }
}

/// [`butterfly8`] on one 8-point chunk, in place.
#[inline(always)]
fn butterfly8_in_place(re: &mut [f32x8; 8], im: &mut [f32x8; 8], root2: f32x8) {
    let y = butterfly8(core::array::from_fn(|k| at(re, im, k)), root2);
    for (k, y) in y.into_iter().enumerate() {
        (re[k], im[k]) = (y.re, y.im);
    }
}

/// rustfft's forward `Butterfly16::perform_fft_contiguous` on one 16-point
/// chunk, in place: one split-radix step, `Butterfly8` on the even inputs
/// and `Butterfly4` on the two odd quarters, joined by twiddles.
/// `twiddles` are `compute_twiddle(k, 16)` for `k` = 1, 2, 3; the second
/// quarter takes their conjugates.
///
/// Every intermediate is a fixed-index local, so the 16 values never go
/// through a whole-array copy.
#[inline(always)]
fn butterfly16_in_place(
    re: &mut [f32x8; 16],
    im: &mut [f32x8; 16],
    root2: f32x8,
    twiddles: [(f32, f32); 3],
) {
    let x = |k| at(re, im, k);
    let evens = butterfly8([x(0), x(2), x(4), x(6), x(8), x(10), x(12), x(14)], root2);
    let mut n1 = butterfly4([x(1), x(5), x(9), x(13)]);
    let mut n3 = butterfly4([x(15), x(3), x(7), x(11)]);
    for (k, &(t_re, t_im)) in (1..4).zip(&twiddles) {
        n1[k] = n1[k].mul_twiddle((t_re, t_im));
        n3[k] = n3[k].mul_twiddle((t_re, -t_im));
    }
    for k in 0..4 {
        let (sum, diff) = butterfly2(n1[k], n3[k]);
        (n1[k], n3[k]) = (sum, diff.rotate_90());
    }
    for k in 0..4 {
        let low = evens[k].add(n1[k]);
        let high = evens[k + 4].add(n3[k]);
        let low_back = evens[k].sub(n1[k]);
        let high_back = evens[k + 4].sub(n3[k]);
        (re[k], im[k]) = (low.re, low.im);
        (re[k + 4], im[k + 4]) = (high.re, high.im);
        (re[k + 8], im[k + 8]) = (low_back.re, low_back.im);
        (re[k + 12], im[k + 12]) = (high_back.re, high_back.im);
    }
}

/// The base butterfly on every `N`-point chunk of the lane buffers.
#[inline(always)]
fn base_pass<const N: usize>(
    re: &mut [f32x8],
    im: &mut [f32x8],
    butterfly: impl Fn(&mut [f32x8; N], &mut [f32x8; N]),
) {
    let (re, _) = re.as_chunks_mut::<N>();
    let (im, _) = im.as_chunks_mut::<N>();
    for (re, im) in re.iter_mut().zip(im) {
        butterfly(re, im);
    }
}

/// One radix-4 layer on one `4 · columns` chunk: rustfft's `butterfly_4`
/// (`algorithm::radixn`) with that layer's twiddles, three per column.
#[inline(always)]
fn radix4_layer(re: &mut [f32x8], im: &mut [f32x8], twiddles: &[(f32, f32)], columns: usize) {
    let (re01, re23) = re.split_at_mut(2 * columns);
    let (re0, re1) = re01.split_at_mut(columns);
    let (re2, re3) = re23.split_at_mut(columns);
    let (im01, im23) = im.split_at_mut(2 * columns);
    let (im0, im1) = im01.split_at_mut(columns);
    let (im2, im3) = im23.split_at_mut(columns);
    let (re1, re2, re3) = (
        &mut re1[..columns],
        &mut re2[..columns],
        &mut re3[..columns],
    );
    let (im0, im1, im2, im3) = (
        &mut im0[..columns],
        &mut im1[..columns],
        &mut im2[..columns],
        &mut im3[..columns],
    );
    for (idx, t) in twiddles.chunks_exact(3).take(columns).enumerate() {
        let s = butterfly4([
            C8 {
                re: re0[idx],
                im: im0[idx],
            },
            C8 {
                re: re1[idx],
                im: im1[idx],
            }
            .mul_twiddle(t[0]),
            C8 {
                re: re2[idx],
                im: im2[idx],
            }
            .mul_twiddle(t[1]),
            C8 {
                re: re3[idx],
                im: im3[idx],
            }
            .mul_twiddle(t[2]),
        ]);
        (re0[idx], im0[idx]) = (s[0].re, s[0].im);
        (re1[idx], im1[idx]) = (s[1].re, s[1].im);
        (re2[idx], im2[idx]) = (s[2].re, s[2].im);
        (re3[idx], im3[idx]) = (s[3].re, s[3].im);
    }
}

/// rustfft's `array_utils::reverse_bits::<4>`: `value`'s lowest `digits`
/// base-4 digits in reverse order.
fn reverse_base4(mut value: usize, digits: u32) -> usize {
    let mut out = 0;
    for _ in 0..digits {
        out = out * 4 + value % 4;
        value /= 4;
    }
    out
}

/// rustfft's `twiddles::compute_twiddle` (forward), with `libm` in place of
/// the platform's `f64` `cos` / `sin`. The tests check that the two give
/// the same `f32` for every twiddle these plans use.
fn twiddle(index: usize, fft_len: usize) -> (f32, f32) {
    let constant = -2f64 * core::f64::consts::PI / fft_len as f64;
    let angle = constant * index as f64;
    (libm::cos(angle) as f32, libm::sin(angle) as f32)
}

/// Eight-lane power spectra for one `n_fft` (see the module docs).
///
/// Built with [`new`](Self::new) it is the packed real-input transform
/// described there. Built with [`new_unpacked`](Self::new_unpacked) it runs the
/// complex transform of length `n_fft` itself on samples with a zero
/// imaginary part, for callers pinned to that arithmetic.
///
/// Holds about `n_fft · 46` bytes of tables and lane buffers (47 KB at
/// `n_fft = 1024`, 94 KB at 2048, most of it the two lane buffers).
pub(crate) struct LaneFft {
    n_fft: usize,
    /// Complex FFT length: `n_fft / 2`, or `n_fft` when unpacked.
    half: usize,
    /// Length of the base butterfly, 8 or 16 ([`base_len`]).
    base: usize,
    /// For each packed complex sample `i` (real `2i`, imaginary `2i + 1`),
    /// the slot of the transposed buffer that rustfft's digit-reversed
    /// transpose puts it in.
    slot: Vec<u32>,
    window: Vec<f32>,
    /// Radix-4 twiddles, bottom layer first, three per column, packed as
    /// rustfft's `Radix4` packs them.
    twiddles: Vec<(f32, f32)>,
    /// The real-FFT post-processing twiddles, copied from the scalar
    /// [`RealFft`] so both paths use the same values.
    post_re: Vec<f32>,
    post_im: Vec<f32>,
    /// rustfft's `Butterfly8` constant, `sqrt(0.5)`.
    root2: f32x8,
    /// `Butterfly16`'s twiddles (unused under an 8-point base).
    base_twiddles: [(f32, f32); 3],
    /// Lane buffers: `half + 1` complex values per lane (the extra one is
    /// the Nyquist bin of the real spectrum).
    re: Vec<f32x8>,
    im: Vec<f32x8>,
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
            supports(2 * half),
            "LaneFft does not reproduce the plan for a complex length of {half}"
        );
        let base = base_len(half);
        // `bitreversed_transpose::<4>(base, input, output)`: input
        // `x + y · width` goes to `y + rev(x) · base`.
        let width = half / base;
        let digits = width.trailing_zeros() / 2;
        let mut slot = vec![0_u32; half];
        for x in 0..width {
            let rev = reverse_base4(x, digits);
            for y in 0..base {
                slot[x + y * width] = u32::try_from(y + rev * base).expect("n_fft fits u32");
            }
        }

        // `Radix4::new_with_base`: for each layer, columns `i`, `k` = 1..4.
        let mut twiddles = Vec::with_capacity(half);
        let mut cross = base;
        while cross < half {
            let columns = cross;
            cross *= 4;
            for i in 0..columns {
                for k in 1..4 {
                    twiddles.push(twiddle(i * k, cross));
                }
            }
        }

        Self {
            n_fft,
            half,
            base,
            slot,
            window: window.to_vec(),
            twiddles,
            post_re: Vec::new(),
            post_im: Vec::new(),
            root2: f32x8::splat(libm::sqrt(0.5) as f32),
            base_twiddles: [twiddle(1, 16), twiddle(2, 16), twiddle(3, 16)],
            re: vec![f32x8::ZERO; half + 1],
            im: vec![f32x8::ZERO; half + 1],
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
        let (blocks, tail) = self.re[..n_bins].as_chunks::<LANES>();
        for (k, block) in blocks.iter().enumerate() {
            let at = k * LANES;
            let rows = transpose8(*block);
            for (row, values) in out.chunks_exact_mut(n_bins).zip(rows) {
                row[at..at + LANES].copy_from_slice(&values.to_array());
            }
        }
        let at = n_bins - tail.len();
        for (k, bin) in tail.iter().enumerate() {
            for (row, value) in out.chunks_exact_mut(n_bins).zip(bin.to_array()) {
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
            *sum = self.re[from..to]
                .iter()
                .fold(f32x8::ZERO, |acc, &p| acc + p);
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
            let (re, im) = (self.re[bin], self.im[bin]);
            let power = if packed { re } else { re * re + im * im };
            let rows = out.chunks_exact_mut(bins.len());
            for (row, power) in rows.zip(power.to_array()) {
                row[k] = power;
            }
        }
    }

    /// rustfft's `Radix4::perform_fft_out_of_place` on the windowed
    /// `frames`, one per lane: the digit-reversed transpose, the base
    /// butterfly on every chunk, then the radix-4 layers.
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

        let half = self.half;
        let (re, im) = (&mut self.re[..half], &mut self.im[..half]);
        let root2 = self.root2;
        if self.base == 8 {
            base_pass(re, im, |re, im| butterfly8_in_place(re, im, root2));
        } else {
            let base_twiddles = self.base_twiddles;
            base_pass(re, im, |re, im| {
                butterfly16_in_place(re, im, root2, base_twiddles);
            });
        }
        let mut columns = self.base;
        let mut twiddles: &[(f32, f32)] = &self.twiddles;
        while columns < half {
            let cross = columns * 4;
            let (layer, rest) = twiddles.split_at(columns * 3);
            for (re, im) in re.chunks_exact_mut(cross).zip(im.chunks_exact_mut(cross)) {
                radix4_layer(re, im, layer, columns);
            }
            twiddles = rest;
            columns = cross;
        }
    }

    /// Window the frame of every lane and put its samples in their slots.
    ///
    /// The frames are read in order, four packed samples of each at a time:
    /// eight values per frame, windowed as `simd::mul_into` does it, then
    /// transposed so that each sample's real and imaginary parts are one
    /// vector over the lanes. (Filling one frame's lane at a time touched
    /// every slot once per frame, which at `n_fft = 2048` no longer fits in
    /// L1 and cost more than the FFT.)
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
        if self.half == self.n_fft {
            // Unpacked: every sample is a real part of its own.
            let (slots, _) = self.slot.as_chunks::<8>();
            for (k, slots) in slots.iter().enumerate() {
                for (&slot, column) in slots.iter().zip(columns(k)) {
                    self.re[slot as usize] = column;
                    self.im[slot as usize] = f32x8::ZERO;
                }
            }
            return;
        }
        let (slots, _) = self.slot.as_chunks::<4>();
        for (k, slots) in slots.iter().enumerate() {
            let columns = columns(k);
            for (j, &slot) in slots.iter().enumerate() {
                self.re[slot as usize] = columns[2 * j];
                self.im[slot as usize] = columns[2 * j + 1];
            }
        }
    }

    /// `RealFft::process`'s post-processing, then `|X|²` into `re`, for
    /// `bins`. Other entries of the lane buffers are left meaningless.
    fn power(&mut self, bins: Range<usize>) {
        let half = self.half;
        let (re, im) = (&mut self.re[..=half], &mut self.im[..=half]);
        let (dc_re, dc_im) = (re[0], im[0]);
        (re[0], im[0]) = (dc_re + dc_im, f32x8::ZERO);
        (re[half], im[half]) = (dc_re - dc_im, f32x8::ZERO);
        // Bin `1 + i` is computed together with bin `half - 1 - i`. Pairs
        // move inwards, so those before the first one with a bin in range
        // can be skipped.
        let outside = bins.start.min((half + 1).saturating_sub(bins.end));
        let twiddles = self.post_re.iter().zip(&self.post_im);
        for (i, (&t_re, &t_im)) in twiddles.enumerate().skip(outside.saturating_sub(1)) {
            let mirror = half - 1 - i;
            let (bin, mirrored) = untangle(
                (re[1 + i], im[1 + i]),
                (re[mirror], im[mirror]),
                (f32x8::splat(t_re), f32x8::splat(t_im)),
                f32x8::splat(0.5),
            );
            (re[1 + i], im[1 + i]) = bin;
            (re[mirror], im[mirror]) = mirrored;
        }
        // `half + 1` bins: the centre one has no partner and is conjugated.
        let centre = half / 2;
        im[centre] = -im[centre];
        for (re, &im) in re[bins.clone()].iter_mut().zip(&im[bins]) {
            *re = *re * *re + im * im;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::stft::{ShortTimeFFT, StftConfig};
    use crate::dsp::windows::WindowKind;
    use num_complex::Complex;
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
    fn transpose8_swaps_rows_and_columns() {
        let rows: [[f32; 8]; 8] =
            core::array::from_fn(|j| core::array::from_fn(|k| (10 * j + k) as f32));
        let columns = transpose8(rows.map(f32x8::from)).map(f32x8::to_array);
        for j in 0..8 {
            for k in 0..8 {
                assert_eq!(columns[k][j], rows[j][k]);
            }
        }
    }

    #[test]
    fn supports_exactly_the_radix4_sizes() {
        for n_fft in [256, 512, 1024, 2048, 4096, 8192, 16_384] {
            assert!(supports(n_fft), "{n_fft}");
        }
        for n_fft in [0, 1, 2, 16, 32, 64, 128, 1000, 1536, 3000] {
            assert!(!supports(n_fft), "{n_fft}");
        }
        assert_eq!(base_len(128), 8);
        assert_eq!(base_len(256), 16);
        assert_eq!(base_len(1024), 16);
        assert_eq!(base_len(2048), 8);
    }

    #[cfg(feature = "std")]
    #[test]
    fn libm_twiddles_equal_the_std_ones_rustfft_uses() {
        for half in [16, 128, 256, 512, 1024, 2048, 4096, 8192] {
            for index in 0..half {
                let constant = -2f64 * core::f64::consts::PI / half as f64;
                let angle = constant * index as f64;
                let std = (angle.cos() as f32, angle.sin() as f32);
                let ours = twiddle(index, half);
                assert_eq!(
                    (ours.0.to_bits(), ours.1.to_bits()),
                    (std.0.to_bits(), std.1.to_bits()),
                    "twiddle {index} of {half}"
                );
            }
        }
        assert_eq!(
            (libm::sqrt(0.5) as f32).to_bits(),
            (0.5f64.sqrt() as f32).to_bits()
        );
    }

    /// The lane FFT on eight different inputs must equal rustfft's scalar
    /// plan on each, bit for bit.
    #[test]
    fn fft_matches_rustfft_bit_for_bit() {
        for half in [128, 256, 512, 1024, 2048, 4096, 8192] {
            let n_fft = 2 * half;
            let window = vec![1.0_f32; n_fft];
            let mut lanes = LaneFft::new(&RealFft::new(n_fft), &window);
            let frames: Vec<Vec<f32>> =
                (0..LANES as u32).map(|s| signal(0xF0 + s, n_fft)).collect();
            let refs: Vec<&[f32]> = frames.iter().map(Vec::as_slice).collect();
            lanes.transform(&refs);
            let fft = FftPlannerScalar::new().plan_fft_forward(half);
            let mut scratch = vec![Complex::new(0.0_f32, 0.0); fft.get_outofplace_scratch_len()];
            for (lane, frame) in frames.iter().enumerate() {
                let mut packed: Vec<Complex<f32>> = frame
                    .chunks_exact(2)
                    .map(|p| Complex::new(p[0], p[1]))
                    .collect();
                let mut want = vec![Complex::new(0.0_f32, 0.0); half];
                fft.process_outofplace_with_scratch(&mut packed, &mut want, &mut scratch);
                for (k, w) in want.iter().enumerate() {
                    let got = (lanes.re[k].to_array()[lane], lanes.im[k].to_array()[lane]);
                    assert_eq!(
                        (got.0.to_bits(), got.1.to_bits()),
                        (w.re.to_bits(), w.im.to_bits()),
                        "half {half}, lane {lane}, bin {k}"
                    );
                }
            }
        }
    }

    /// The unpacked transform against rustfft on `sample * window + 0i`.
    #[cfg(feature = "classical-watermark")]
    #[test]
    fn unpacked_power_matches_the_full_complex_fft_bit_for_bit() {
        for n_fft in [128, 256, 1024, 2048] {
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
