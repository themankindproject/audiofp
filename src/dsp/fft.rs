//! Complex FFT of power-of-two lengths, for one signal or for eight at once.
//!
//! The butterflies are generic over [`Real`]: on `f32` they transform one
//! signal, on `f32x8` eight, one per lane. Lanes never mix and nothing is
//! fused, so both give the same bits, on every target.
//!
//! The arithmetic is that of rustfft 6.4's scalar planner, which the crate
//! used before, operation for operation: fingerprints and marks stored by
//! earlier versions depend on how it rounds. For a length `2^e` that plan is
//!
//! - a single butterfly up to 32 points, and
//! - from 64 points a base-4 digit-reversed transpose, an 8-point (`e` odd)
//!   or 16-point (`e` even) butterfly on every chunk of that length, then
//!   radix-4 layers with twiddles.
//!
//! rustfft remains a dev-dependency, and the tests here compare the two bit
//! for bit.

use alloc::vec::Vec;
use core::ops::{Add, Mul, Neg, Sub};

use num_complex::Complex;
use wide::f32x8;

use super::simd::{load_complex8, store_complex8, transpose8};

/// What the butterflies compute on: one value, or one per lane.
pub(crate) trait Real:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    fn splat(value: f32) -> Self;
}

impl Real for f32 {
    #[inline(always)]
    fn splat(value: f32) -> Self {
        value
    }
}

impl Real for f32x8 {
    #[inline(always)]
    fn splat(value: f32) -> Self {
        f32x8::splat(value)
    }
}

// `num_complex` has these operators for its own number traits only, which
// `f32x8` does not implement. Operand order is the one it uses.

#[inline(always)]
fn add<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re + b.re, a.im + b.im)
}

#[inline(always)]
fn sub<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re - b.re, a.im - b.im)
}

#[inline(always)]
fn mul<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

#[inline(always)]
fn scale<T: Real>(a: Complex<T>, s: T) -> Complex<T> {
    Complex::new(a.re * s, a.im * s)
}

#[inline(always)]
fn splat<T: Real>(a: Complex<f32>) -> Complex<T> {
    Complex::new(T::splat(a.re), T::splat(a.im))
}

/// Multiply by `-i`, or by `i` in an inverse transform.
#[inline(always)]
fn rotate_90<T: Real, const INVERSE: bool>(a: Complex<T>) -> Complex<T> {
    if INVERSE {
        Complex::new(-a.im, a.re)
    } else {
        Complex::new(a.im, -a.re)
    }
}

#[inline(always)]
fn butterfly2<T: Real>(a: Complex<T>, b: Complex<T>) -> (Complex<T>, Complex<T>) {
    (add(a, b), sub(a, b))
}

#[inline(always)]
fn butterfly4<T: Real, const INVERSE: bool>([v0, v1, v2, v3]: [Complex<T>; 4]) -> [Complex<T>; 4] {
    let (v0, v2) = butterfly2(v0, v2);
    let (v1, v3) = butterfly2(v1, v3);
    let v3 = rotate_90::<T, INVERSE>(v3);
    let (v0, v1) = butterfly2(v0, v1);
    let (v2, v3) = butterfly2(v2, v3);
    [v0, v2, v1, v3]
}

#[inline(always)]
fn butterfly8<T: Real, const INVERSE: bool>(x: [Complex<T>; 8], root2: T) -> [Complex<T>; 8] {
    let s0 = butterfly4::<T, INVERSE>([x[0], x[2], x[4], x[6]]);
    let mut s1 = butterfly4::<T, INVERSE>([x[1], x[3], x[5], x[7]]);
    s1[1] = scale(add(rotate_90::<T, INVERSE>(s1[1]), s1[1]), root2);
    s1[2] = rotate_90::<T, INVERSE>(s1[2]);
    s1[3] = scale(sub(rotate_90::<T, INVERSE>(s1[3]), s1[3]), root2);
    let (a0, b0) = butterfly2(s0[0], s1[0]);
    let (a1, b1) = butterfly2(s0[1], s1[1]);
    let (a2, b2) = butterfly2(s0[2], s1[2]);
    let (a3, b3) = butterfly2(s0[3], s1[3]);
    [a0, a1, a2, a3, b0, b1, b2, b3]
}

/// The last step of a split-radix butterfly on `4 · Q` points: joins the
/// transform of the even inputs (`2 · Q` points) with those of the two odd
/// quarters into `out`. `twiddles[k - 1]` is factor `k` of `4 · Q`; the
/// second quarter takes its conjugate.
#[inline(always)]
fn join_quarters<T: Real, const Q: usize, const INVERSE: bool>(
    evens: &[Complex<T>],
    mut n1: [Complex<T>; Q],
    mut n3: [Complex<T>; Q],
    twiddles: &[Complex<f32>],
    out: &mut [Complex<T>],
) {
    for (k, &twiddle) in (1..Q).zip(twiddles) {
        n1[k] = mul(n1[k], splat(twiddle));
        n3[k] = mul(n3[k], splat(twiddle.conj()));
    }
    for k in 0..Q {
        let (sum, diff) = butterfly2(n1[k], n3[k]);
        let diff = rotate_90::<T, INVERSE>(diff);
        (out[k], out[k + 2 * Q]) = butterfly2(evens[k], sum);
        (out[k + Q], out[k + 3 * Q]) = butterfly2(evens[k + Q], diff);
    }
}

#[inline(always)]
fn butterfly16<T: Real, const INVERSE: bool>(
    x: &mut [Complex<T>; 16],
    root2: T,
    twiddles: &[Complex<f32>; 3],
) {
    let evens = [x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]];
    let evens = butterfly8::<T, INVERSE>(evens, root2);
    let n1 = butterfly4::<T, INVERSE>([x[1], x[5], x[9], x[13]]);
    let n3 = butterfly4::<T, INVERSE>([x[15], x[3], x[7], x[11]]);
    join_quarters::<T, 4, INVERSE>(&evens, n1, n3, twiddles, x);
}

fn butterfly32<T: Real, const INVERSE: bool>(
    x: &mut [Complex<T>; 32],
    root2: T,
    twiddles16: &[Complex<f32>; 3],
    twiddles32: &[Complex<f32>; 7],
) {
    let mut evens = core::array::from_fn(|k| x[2 * k]);
    butterfly16::<T, INVERSE>(&mut evens, root2, twiddles16);
    let n1 = butterfly8::<T, INVERSE>(core::array::from_fn(|k| x[4 * k + 1]), root2);
    let n3 = core::array::from_fn(|k| x[(4 * k + 31) % 32]);
    let n3 = butterfly8::<T, INVERSE>(n3, root2);
    join_quarters::<T, 8, INVERSE>(&evens, n1, n3, twiddles32, x);
}

/// The three twiddles of each of eight neighbouring columns of a layer.
type LayerTwiddles = [Complex<[f32; 8]>; 3];

/// One radix-4 layer on one chunk of four rows of eight signals.
#[inline(always)]
fn layer_of_eight<const INVERSE: bool>(data: &mut [Complex<f32x8>], twiddles: &[LayerTwiddles]) {
    let columns = data.len() / 4;
    let (d01, d23) = data.split_at_mut(2 * columns);
    let (d0, d1) = d01.split_at_mut(columns);
    let (d2, d3) = d23.split_at_mut(columns);
    let rows = d0.iter_mut().zip(d1).zip(d2.iter_mut().zip(d3));
    let twiddles = twiddles
        .iter()
        .flat_map(|t| (0..8).map(move |i| [0, 1, 2].map(|k| Complex::new(t[k].re[i], t[k].im[i]))));
    for (((x0, x1), (x2, x3)), t) in rows.zip(twiddles) {
        let t = t.map(splat);
        [*x0, *x1, *x2, *x3] =
            butterfly4::<f32x8, INVERSE>([*x0, mul(*x1, t[0]), mul(*x2, t[1]), mul(*x3, t[2])]);
    }
}

#[inline(always)]
fn load(bins: &[Complex<f32>; 8]) -> Complex<f32x8> {
    let (re, im) = load_complex8(bins);
    Complex::new(re, im)
}

#[inline(always)]
fn store(bins: &mut [Complex<f32>; 8], value: Complex<f32x8>) {
    store_complex8(bins, value.re, value.im);
}

/// The same layer on one signal, eight columns at a time.
#[inline(always)]
fn layer_of_one<const INVERSE: bool>(data: &mut [Complex<f32>], twiddles: &[LayerTwiddles]) {
    let columns = data.len() / 4;
    let (d01, d23) = data.split_at_mut(2 * columns);
    let (d0, d1) = d01.split_at_mut(columns);
    let (d2, d3) = d23.split_at_mut(columns);
    let [d0, d1, d2, d3] = [d0, d1, d2, d3].map(|row| row.as_chunks_mut::<8>().0);
    let rows = d0.iter_mut().zip(d1).zip(d2.iter_mut().zip(d3));
    for (((x0, x1), (x2, x3)), t) in rows.zip(twiddles) {
        let t = t.map(|t| Complex::new(f32x8::from(t.re), f32x8::from(t.im)));
        let y = butterfly4::<f32x8, INVERSE>([
            load(x0),
            mul(load(x1), t[0]),
            mul(load(x2), t[1]),
            mul(load(x3), t[2]),
        ]);
        store(x0, y[0]);
        store(x1, y[1]);
        store(x2, y[2]);
        store(x3, y[3]);
    }
}

/// The digit-reversed transpose and the `N`-point butterflies on one signal,
/// eight butterflies at a time: lane `j` is the one on input column
/// `x + j`, whose result goes to `output` from `starts[x + j]` on.
#[inline(always)]
fn base_of_one<const N: usize>(
    input: &[Complex<f32>],
    output: &mut [Complex<f32>],
    starts: &[usize],
    butterfly: impl Fn(&mut [Complex<f32x8>; N]),
) {
    let width = starts.len();
    let (input, _) = input.as_chunks::<8>();
    for (x, starts) in starts.as_chunks::<8>().0.iter().enumerate() {
        let mut values = core::array::from_fn(|y| load(&input[x + y * width / 8]));
        butterfly(&mut values);
        for (y, values) in values.as_chunks::<8>().0.iter().enumerate() {
            let re = transpose8(values.map(|v| v.re));
            let im = transpose8(values.map(|v| v.im));
            for (lane, start) in starts.iter().enumerate() {
                let (out, _) = output[start + 8 * y..].as_chunks_mut::<8>();
                store_complex8(&mut out[0], re[lane], im[lane]);
            }
        }
    }
}

/// `value`'s lowest `digits` base-4 digits in reverse order.
fn reverse_base4(mut value: usize, digits: u32) -> usize {
    let mut out = 0;
    for _ in 0..digits {
        out = out * 4 + value % 4;
        value /= 4;
    }
    out
}

/// `e^{-2πi · index / len}`, or its conjugate for an inverse transform.
fn twiddle(index: usize, len: usize, inverse: bool) -> Complex<f32> {
    let constant = -2f64 * core::f64::consts::PI / len as f64;
    let angle = constant * index as f64;
    let forward = Complex::new(libm::cos(angle) as f32, libm::sin(angle) as f32);
    if inverse { forward.conj() } else { forward }
}

/// Tables for the transform of one length in one direction. Like rustfft it
/// does not scale: an inverse after a forward transform multiplies by `len`.
pub(crate) struct Fft {
    len: usize,
    /// Length of the butterfly under the radix-4 layers.
    base: usize,
    inverse: bool,
    /// The digit-reversed transpose: input value `x + y · starts.len()` goes
    /// to slot `starts[x] + y`, for `y` below `base`.
    starts: Vec<usize>,
    /// Twiddles of the radix-4 layers, bottom layer first.
    layers: Vec<LayerTwiddles>,
    root2: f32,
    twiddles16: [Complex<f32>; 3],
    twiddles32: [Complex<f32>; 7],
}

impl Fft {
    pub(crate) fn forward(len: usize) -> Self {
        Self::new(len, false)
    }

    #[cfg(feature = "classical-watermark")]
    pub(crate) fn inverse(len: usize) -> Self {
        Self::new(len, true)
    }

    fn new(len: usize, inverse: bool) -> Self {
        assert!(len.is_power_of_two(), "FFT length {len} is no power of two");
        let base = match len {
            1..=32 => len,
            _ if len.trailing_zeros() % 2 == 1 => 8,
            _ => 16,
        };
        let width = len / base;
        let digits = width.trailing_zeros() / 2;
        // Every layer has a multiple of eight columns.
        let mut layers = Vec::with_capacity((len - base) / 24);
        let mut columns = base;
        while columns < len {
            let cross = columns * 4;
            layers.extend((0..columns).step_by(8).map(|first| {
                [1, 2, 3].map(|k| {
                    let t: [Complex<f32>; 8] =
                        core::array::from_fn(|i| twiddle((first + i) * k, cross, inverse));
                    Complex::new(t.map(|t| t.re), t.map(|t| t.im))
                })
            }));
            columns = cross;
        }
        Self {
            len,
            base,
            inverse,
            starts: (0..width)
                .map(|x| reverse_base4(x, digits) * base)
                .collect(),
            layers,
            root2: libm::sqrt(0.5) as f32,
            twiddles16: core::array::from_fn(|k| twiddle(k + 1, 16, inverse)),
            twiddles32: core::array::from_fn(|k| twiddle(k + 1, 32, inverse)),
        }
    }

    /// The slots [`process_eight`](Self::process_eight) expects the input in,
    /// as `(starts, base)`: input value `x + y · starts.len()` belongs in slot
    /// `starts[x] + y`, for `y` below `base`.
    pub(crate) fn slots(&self) -> (&[usize], usize) {
        (&self.starts, self.base)
    }

    /// Transform `input` into `output`, both `len` values long.
    pub(crate) fn process(&self, input: &[Complex<f32>], output: &mut [Complex<f32>]) {
        debug_assert!(input.len() == self.len && output.len() == self.len);
        if self.inverse {
            self.one::<true>(input, output);
        } else {
            self.one::<false>(input, output);
        }
    }

    /// Transform eight signals in place, one per lane, whose values are
    /// already in their [`slots`](Self::slots). The results are in natural
    /// order.
    pub(crate) fn process_eight(&self, data: &mut [Complex<f32x8>]) {
        debug_assert_eq!(data.len(), self.len);
        if self.inverse {
            self.eight::<true>(data);
        } else {
            self.eight::<false>(data);
        }
    }

    fn one<const INVERSE: bool>(&self, input: &[Complex<f32>], output: &mut [Complex<f32>]) {
        let starts = &self.starts;
        if starts.len() < 8 {
            for (y, row) in input.chunks_exact(starts.len()).enumerate() {
                for (&start, &value) in starts.iter().zip(row) {
                    output[start + y] = value;
                }
            }
            self.base_pass::<f32, INVERSE>(output);
        } else if self.base == 8 {
            let root2 = f32x8::splat(self.root2);
            base_of_one::<8>(input, output, starts, |x| {
                *x = butterfly8::<f32x8, INVERSE>(*x, root2);
            });
        } else {
            let root2 = f32x8::splat(self.root2);
            base_of_one::<16>(input, output, starts, |x| {
                butterfly16::<f32x8, INVERSE>(x, root2, &self.twiddles16);
            });
        }
        self.layers(|columns, layer| {
            for chunk in output.chunks_exact_mut(4 * columns) {
                layer_of_one::<INVERSE>(chunk, layer);
            }
        });
    }

    fn eight<const INVERSE: bool>(&self, data: &mut [Complex<f32x8>]) {
        self.base_pass::<f32x8, INVERSE>(data);
        self.layers(|columns, layer| {
            for chunk in data.chunks_exact_mut(4 * columns) {
                layer_of_eight::<INVERSE>(chunk, layer);
            }
        });
    }

    /// Call `run` with the column count and the twiddles of every radix-4
    /// layer, from the bottom up.
    #[inline(always)]
    fn layers(&self, mut run: impl FnMut(usize, &[LayerTwiddles])) {
        let mut columns = self.base;
        let mut layers = self.layers.as_slice();
        while columns < self.len {
            let (layer, rest) = layers.split_at(columns / 8);
            run(columns, layer);
            layers = rest;
            columns *= 4;
        }
    }

    /// The butterfly on every chunk of `base` values.
    #[inline(always)]
    fn base_pass<T: Real, const INVERSE: bool>(&self, data: &mut [Complex<T>]) {
        let root2 = T::splat(self.root2);
        match self.base {
            1 => {
                // rustfft computes a one-point transform as a sum of one
                // product, which turns `-0.0` into `0.0`.
                let x = mul(data[0], splat(twiddle(0, 1, INVERSE)));
                data[0] = add(splat(Complex::new(0.0, 0.0)), x);
            }
            2 => (data[0], data[1]) = butterfly2(data[0], data[1]),
            4 => {
                for x in data.as_chunks_mut::<4>().0 {
                    *x = butterfly4::<T, INVERSE>(*x);
                }
            }
            8 => {
                for x in data.as_chunks_mut::<8>().0 {
                    *x = butterfly8::<T, INVERSE>(*x, root2);
                }
            }
            16 => {
                for x in data.as_chunks_mut::<16>().0 {
                    butterfly16::<T, INVERSE>(x, root2, &self.twiddles16);
                }
            }
            _ => {
                for x in data.as_chunks_mut::<32>().0 {
                    butterfly32::<T, INVERSE>(x, root2, &self.twiddles16, &self.twiddles32);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::{FftDirection, FftPlannerScalar};

    /// Values of many magnitudes, signed zeros and subnormals mixed in.
    fn signal(seed: u32, len: usize) -> Vec<Complex<f32>> {
        let mut x = seed | 1;
        let mut value = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            match x % 29 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(x % 0x007F_FFFF + 1),
                3 => x as i32 as f32,
                _ => x as i32 as f32 / i32::MAX as f32,
            }
        };
        (0..len).map(|_| Complex::new(value(), value())).collect()
    }

    fn bits(value: Complex<f32>) -> (u32, u32) {
        (value.re.to_bits(), value.im.to_bits())
    }

    /// Both directions, one signal and eight, at every length, against the
    /// plan stored fingerprints were made with.
    #[test]
    fn matches_rustfft_bit_for_bit() {
        for exp in 0..=13 {
            let len = 1_usize << exp;
            for inverse in [false, true] {
                let direction = if inverse {
                    FftDirection::Inverse
                } else {
                    FftDirection::Forward
                };
                let reference = FftPlannerScalar::new().plan_fft(len, direction);
                let fft = Fft::new(len, inverse);
                let zero = Complex::new(f32x8::ZERO, f32x8::ZERO);
                let mut lanes = alloc::vec![zero; len];
                let mut wants = Vec::new();
                for lane in 0..8 {
                    let input = signal(0xF0 + lane as u32, len);
                    let (starts, _) = fft.slots();
                    for (i, value) in input.iter().enumerate() {
                        let (x, y) = (i % starts.len(), i / starts.len());
                        let cell = &mut lanes[starts[x] + y];
                        cell.re.as_mut_array()[lane] = value.re;
                        cell.im.as_mut_array()[lane] = value.im;
                    }
                    let mut want = input.clone();
                    reference.process(&mut want);
                    let mut got = alloc::vec![Complex::new(f32::NAN, f32::NAN); len];
                    fft.process(&input, &mut got);
                    for (k, (&got, &want)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(bits(got), bits(want), "len {len}, {direction}, bin {k}");
                    }
                    wants.push(want);
                }
                fft.process_eight(&mut lanes);
                for (lane, want) in wants.iter().enumerate() {
                    for (k, (got, &want)) in lanes.iter().zip(want).enumerate() {
                        let got = Complex::new(got.re.to_array()[lane], got.im.to_array()[lane]);
                        assert_eq!(bits(got), bits(want), "len {len}, {direction}, bin {k}");
                    }
                }
            }
        }
    }

    /// An inverse after a forward transform gives the input back, scaled by
    /// the length.
    #[test]
    fn inverse_undoes_forward() {
        for exp in 0..=11 {
            let len = 1_usize << exp;
            let input: Vec<Complex<f32>> = (0..len)
                .map(|n| Complex::new(libm::sinf(n as f32), libm::cosf(0.7 * n as f32)))
                .collect();
            let mut spectrum = input.clone();
            Fft::forward(len).process(&input, &mut spectrum);
            let mut back = input.clone();
            Fft::new(len, true).process(&spectrum, &mut back);
            for (got, want) in back.iter().zip(&input) {
                let error = got / len as f32 - want;
                assert!(error.re.abs() < 1e-5 && error.im.abs() < 1e-5, "len {len}");
            }
        }
    }
}
