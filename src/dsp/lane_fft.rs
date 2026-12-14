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

use wide::f32x8;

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
/// Holds about `n_fft · 44` bytes of tables and lane buffers (45 KB at
/// `n_fft = 1024`, 90 KB at 2048, most of it the two lane buffers).
pub(crate) struct LaneFft {
    n_fft: usize,
    /// Complex FFT length, `n_fft / 2`.
    half: usize,
    /// Length of the base butterfly, 8 or 16 ([`base_len`]).
    base: usize,
    /// For each slot of the transposed buffer, the packed complex sample
    /// (real `2i`, imaginary `2i + 1`) that rustfft's digit-reversed
    /// transpose puts there.
    source: Vec<u32>,
    /// The window values for the real and imaginary half of each slot, in
    /// slot order: `window[2i]` and `window[2i + 1]` for `i = source[slot]`.
    window_re: Vec<f32>,
    window_im: Vec<f32>,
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
        let n_fft = window.len();
        assert!(
            supports(n_fft),
            "LaneFft does not reproduce the plan for n_fft = {n_fft}"
        );
        let half = n_fft / 2;
        let base = base_len(half);
        // `bitreversed_transpose::<4>(base, input, output)`: input
        // `x + y · width` goes to `y + rev(x) · base`.
        let width = half / base;
        let digits = width.trailing_zeros() / 2;
        let mut source = vec![0_u32; half];
        for x in 0..width {
            let rev = reverse_base4(x, digits);
            for y in 0..base {
                source[y + rev * base] = u32::try_from(x + y * width).expect("n_fft fits u32");
            }
        }
        let (window_re, window_im) = source
            .iter()
            .map(|&i| (window[2 * i as usize], window[2 * i as usize + 1]))
            .unzip();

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

        let (post_re, post_im) = fft.post_twiddles();
        Self {
            n_fft,
            half,
            base,
            source,
            window_re,
            window_im,
            twiddles,
            post_re: post_re.to_vec(),
            post_im: post_im.to_vec(),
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
        self.power();
        let power: &[f32] = bytemuck::cast_slice(&self.re[..n_bins]);
        for (lane, row) in out.chunks_exact_mut(n_bins).enumerate() {
            for (o, bin) in row.iter_mut().zip(power.chunks_exact(LANES)) {
                *o = bin[lane];
            }
        }
    }

    /// rustfft's `Radix4::perform_fft_out_of_place` on the windowed
    /// `frames`, one per lane: the digit-reversed transpose, the base
    /// butterfly on every chunk, then the radix-4 layers.
    ///
    /// The transpose is a gather: each slot reads its sample from all the
    /// frames at once and is written once. (Filling one frame's lane at a
    /// time touched every slot once per frame, which at `n_fft = 2048` no
    /// longer fits in L1 and cost more than the FFT.) A slot holds
    /// `sample * window` for each lane with a frame, as `simd::mul_into`
    /// computes it. Lanes without a frame read the last frame and are then
    /// zeroed, so whatever the last call left there stays out of the
    /// arithmetic.
    fn transform(&mut self, frames: &[&[f32]]) {
        let half = self.half;
        let last = frames.len() - 1;
        let pairs: [&[[f32; 2]]; LANES] =
            core::array::from_fn(|lane| frames[lane.min(last)].as_chunks::<2>().0);
        let lane_index = f32x8::from([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let used = lane_index.simd_lt(f32x8::splat(frames.len() as f32));
        let (re, im) = (&mut self.re[..half], &mut self.im[..half]);
        let slots = re.iter_mut().zip(im.iter_mut()).zip(&self.source);
        let windows = self.window_re.iter().zip(&self.window_im);
        for (((re, im), &i), (&w_re, &w_im)) in slots.zip(windows) {
            let i = i as usize;
            let sample_re = f32x8::from(core::array::from_fn(|lane| pairs[lane][i][0]));
            let sample_im = f32x8::from(core::array::from_fn(|lane| pairs[lane][i][1]));
            *re = (sample_re * f32x8::splat(w_re)) & used;
            *im = (sample_im * f32x8::splat(w_im)) & used;
        }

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

    /// `RealFft::process`'s post-processing, then `|X|²` into `re`.
    fn power(&mut self) {
        let half = self.half;
        let (re, im) = (&mut self.re[..=half], &mut self.im[..=half]);
        let (dc_re, dc_im) = (re[0], im[0]);
        (re[0], im[0]) = (dc_re + dc_im, f32x8::ZERO);
        (re[half], im[half]) = (dc_re - dc_im, f32x8::ZERO);
        let twiddles = self.post_re.iter().zip(&self.post_im);
        for (i, (&t_re, &t_im)) in twiddles.enumerate() {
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
        for (re, &im) in re.iter_mut().zip(im.iter()) {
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
