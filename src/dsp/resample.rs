//! Sample-rate conversion.
//!
//! Two implementations:
//!
//! - [`linear`] — straight linear interpolation. Cheap but introduces audible
//!   aliasing on downsamples; only suitable for non-critical paths or as a
//!   sanity baseline.
//! - [`SincResampler`] — windowed-sinc convolution with a Kaiser window.
//!   Higher quality at the cost of `O(N · taps)` work per output sample.
//!
//! Both treat any out-of-range input as silence (zero-pad). Mono `f32` only;
//! callers downmix multi-channel inputs upstream.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use libm::{sinf, sqrtf};

/// Linear resampler. Output length is `ceil(input.len() * to_sr / from_sr)`,
/// or `0` if the input is empty.
///
/// Pass-through when `from_sr == to_sr` (clones the input).
///
/// Prefer [`SincResampler`] for production use — linear interpolation
/// introduces aliasing artefacts above the Nyquist of the target rate.
///
/// # Panics
///
/// Panics if `from_sr == 0` or `to_sr == 0`.
///
/// # Example
///
/// ```
/// use audiofp::dsp::resample::linear;
///
/// // Halve the rate: every other sample is kept.
/// let x = vec![0.0_f32, 1.0, 0.0, 1.0, 0.0, 1.0];
/// let y = linear(&x, 2, 1);
/// assert_eq!(y.len(), 3);
/// ```
#[must_use]
pub fn linear(input: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    assert!(from_sr > 0 && to_sr > 0, "sample rates must be non-zero");
    if input.is_empty() {
        return Vec::new();
    }
    if from_sr == to_sr {
        return input.to_vec();
    }

    let n_in = input.len();
    let n_out = ((n_in as u64 * to_sr as u64).div_ceil(from_sr as u64)) as usize;
    let ratio = from_sr as f64 / to_sr as f64;

    let mut out = Vec::with_capacity(n_out);
    for n in 0..n_out {
        let pos = n as f64 * ratio;
        let whole = libm::floor(pos);
        let i = whole as usize;
        let frac = (pos - whole) as f32;
        let a = input[i.min(n_in - 1)];
        let b = input[(i + 1).min(n_in - 1)];
        out.push(a * (1.0 - frac) + b * frac);
    }
    out
}

/// Quality knobs for [`SincResampler`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SincQuality {
    /// Half the filter width in *input* samples. The filter spans
    /// `2 * half_taps` input samples around each output position.
    /// Typical: 16 (low-latency), 32 (good), 64 (excellent).
    pub half_taps: usize,
    /// Kaiser β parameter: larger values trade a wider transition band
    /// for deeper stopband attenuation. The achievable stopband depth is
    /// set by β *and* by `half_taps`; the β = 8.6 default is the usual
    /// ≈ -80 dB design only when the kernel is long enough.
    ///
    /// **Downsampling caveat.** `half_taps` is measured in *input*
    /// samples, independent of the conversion ratio, so the transition
    /// band of the anti-alias filter is roughly `from_sr / (2·half_taps)`
    /// Hz wide — not a fixed fraction of the output Nyquist. At the
    /// defaults (β = 8.6, half_taps = 32) a 48 kHz → 16 kHz conversion
    /// attenuates content just above the 8 kHz output Nyquist by only
    /// ≈ -23 dB (a 9 kHz tone), not -80 dB. Scale `half_taps` with the
    /// decimation ratio (`half_taps · from_sr / to_sr`) when stopband
    /// rejection matters.
    pub kaiser_beta: f32,
    /// Number of polyphase steps for the precomputed kernel table.
    /// Each step stores `2 * half_taps + 1` kernel coefficients for a
    /// different fractional offset. Default 256.
    pub polyphase_steps: u16,
}

impl Default for SincQuality {
    fn default() -> Self {
        Self {
            half_taps: 32,
            kaiser_beta: 8.6,
            polyphase_steps: 256,
        }
    }
}

crate::setters::impl_setters!(SincQuality {
    with_half_taps => half_taps: usize,
    with_kaiser_beta => kaiser_beta: f32,
    with_polyphase_steps => polyphase_steps: u16,
});

/// Windowed-sinc Kaiser resampler.
///
/// Each output sample is computed by convolving the input with a sinc
/// kernel multiplied by a Kaiser window. The cutoff is automatically set
/// to `min(from_sr, to_sr) / 2` (in the input's sample-rate frame), which
/// limits image content on upsamples and provides anti-alias filtering on
/// downsamples.
///
/// The filter's transition band scales with `SincQuality::half_taps` in
/// *input* samples, so at the default quality the attenuation just above
/// the output Nyquist is modest (≈ -23 dB for a 3:1 downsample). Raise
/// `half_taps` proportionally to the decimation ratio for stronger
/// rejection — see [`SincQuality::kaiser_beta`] for the full caveat.
///
/// # Example
///
/// ```
/// use audiofp::dsp::resample::SincResampler;
///
/// // 1.0 s of 1 kHz tone at 16 kHz → resample to 8 kHz.
/// let sr_in = 16_000u32;
/// let sr_out = 8_000u32;
/// let n = sr_in as usize;
/// let x: Vec<f32> = (0..n)
///     .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr_in as f32).sin())
///     .collect();
///
/// let r = SincResampler::new(sr_in, sr_out);
/// let y = r.process(&x);
/// // Output length is roughly half of input.
/// assert!((y.len() as i64 - sr_out as i64).abs() < 16);
/// ```
pub struct SincResampler {
    from_sr: u32,
    to_sr: u32,
    quality: SincQuality,
    /// Precomputed polyphase kernel table: `[steps][2*half_taps+1]`, or
    /// row 0 alone for an integer decimation ratio, which reads no other.
    /// Each row holds the sinc·Kaiser coefficients for one fractional
    /// offset, pre-multiplied by `1/dc_gain` so the hot loop is a
    /// single dot product with no extra multiply.
    kernel_table: Vec<f32>,
}

impl core::fmt::Debug for SincResampler {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SincResampler")
            .field("from_sr", &self.from_sr)
            .field("to_sr", &self.to_sr)
            .field("quality", &self.quality)
            .finish_non_exhaustive()
    }
}

impl SincResampler {
    /// Build a resampler with default quality (`half_taps=32`, `β=8.6`).
    #[must_use]
    pub fn new(from_sr: u32, to_sr: u32) -> Self {
        Self::with_quality(from_sr, to_sr, SincQuality::default())
    }

    /// Build a resampler with custom quality.
    ///
    /// # Panics
    ///
    /// Panics on any config [`try_with_quality`](Self::try_with_quality)
    /// rejects.
    #[must_use]
    pub fn with_quality(from_sr: u32, to_sr: u32, quality: SincQuality) -> Self {
        Self::try_with_quality(from_sr, to_sr, quality).expect("invalid SincResampler config")
    }

    /// Fallible constructor — returns [`AfpError::Config`](crate::AfpError::Config) on invalid
    /// parameters instead of panicking.
    ///
    /// # Errors
    ///
    /// `from_sr` or `to_sr` is zero (the default quality is always valid).
    pub fn try_new(from_sr: u32, to_sr: u32) -> crate::Result<Self> {
        Self::try_with_quality(from_sr, to_sr, SincQuality::default())
    }

    /// Fallible version of [`with_quality`](Self::with_quality).
    ///
    /// # Errors
    ///
    /// Returns [`AfpError::Config`](crate::AfpError::Config) when:
    ///
    /// - `from_sr` or `to_sr` is zero
    /// - `quality.half_taps` is zero or above 65 536
    /// - `quality.polyphase_steps` is zero
    /// - `quality.kaiser_beta` is non-finite or outside ±50
    /// - the kernel table (`polyphase_steps × (2·half_taps + 1)`) exceeds
    ///   256 MiB
    pub fn try_with_quality(from_sr: u32, to_sr: u32, quality: SincQuality) -> crate::Result<Self> {
        if from_sr == 0 || to_sr == 0 {
            return Err(crate::AfpError::Config(
                "sample rates must be non-zero".into(),
            ));
        }
        if quality.half_taps == 0 {
            return Err(crate::AfpError::Config("half_taps must be > 0".into()));
        }
        if quality.polyphase_steps == 0 {
            return Err(crate::AfpError::Config(
                "polyphase_steps must be > 0".into(),
            ));
        }
        // `modified_bessel_i0` is a 30-term f32 series: a non-finite or
        // large beta overflows it to `inf`, and `inf * 0.0` then poisons
        // every kernel tap with NaN. The default is 8.6; anything at/above
        // ~200 already overflows, so bound well below that.
        if !quality.kaiser_beta.is_finite() || quality.kaiser_beta.abs() > 50.0 {
            return Err(crate::AfpError::Config(alloc::format!(
                "kaiser_beta must be finite and within ±50 (got {})",
                quality.kaiser_beta,
            )));
        }
        // `2 * half + 1` and `steps * taps` are unchecked; a huge
        // half_taps would panic inside this fallible constructor.
        // (`polyphase_steps` is a `u16`, so it cannot overflow the table
        // size on its own.)
        const MAX_HALF_TAPS: usize = 1 << 16;
        if quality.half_taps > MAX_HALF_TAPS {
            return Err(crate::AfpError::Config(alloc::format!(
                "half_taps ({}) must be <= {MAX_HALF_TAPS}",
                quality.half_taps,
            )));
        }

        let half = quality.half_taps;
        let steps = quality.polyphase_steps as usize;
        let taps = 2 * half + 1;
        const MAX_KERNEL_TABLE_BYTES: usize = 1 << 28; // 256 MiB of f32 table
        let table_len = steps
            .checked_mul(taps)
            .ok_or_else(|| crate::AfpError::Config("polyphase kernel table too large".into()))?;
        if table_len > MAX_KERNEL_TABLE_BYTES / core::mem::size_of::<f32>() {
            return Err(crate::AfpError::Config(alloc::format!(
                "polyphase kernel table ({} × {} taps) exceeds {} f32 cells",
                steps,
                taps,
                MAX_KERNEL_TABLE_BYTES / core::mem::size_of::<f32>(),
            )));
        }

        if from_sr == to_sr {
            // `process_into` copies the input through and never reads a
            // kernel, so there is nothing to build.
            return Ok(Self {
                from_sr,
                to_sr,
                quality,
                kernel_table: Vec::new(),
            });
        }

        let cutoff = from_sr.min(to_sr) as f32 / from_sr as f32 / 2.0;
        let inv_i0_beta = 1.0 / modified_bessel_i0(quality.kaiser_beta);
        // Precompute the polyphase kernel table.
        //
        // An integer decimation ratio (48 kHz → 8 kHz, 16 kHz → 8 kHz, …)
        // puts every output sample exactly on an input sample: `phase`
        // multiplies two integers, so the fractional part is always zero
        // and only row 0 is ever read. Build just that row; its cells do
        // not depend on any other row.
        let rows = if from_sr.is_multiple_of(to_sr) {
            1
        } else {
            steps
        };
        let mut kernel_table = vec![0.0_f32; rows * taps];
        let two_cutoff = 2.0 * cutoff;
        let half_f = half as f32;
        // Tap position relative to the kernel centre, shifted by the
        // fractional phase of polyphase step `s`.
        let tap_x = |s: usize, k: usize| {
            let frac = s as f32 / steps as f32;
            (k as isize - half as isize) as f32 - frac
        };
        for s in 0..rows {
            for k in 0..taps {
                let x = tap_x(s, k);
                // The kernel is even in `x`, and phase `s` read forwards is
                // phase `steps - s` read backwards, so about half the cells
                // repeat one computed earlier. Reuse it only when the two
                // positions are exact negatives as `f32`s (always, for a
                // power-of-two step count at ordinary widths): then the
                // value is the one this cell would compute, bit for bit.
                let mirror = if s == 0 {
                    Some((0, taps - 1 - k))
                } else {
                    (k > 0).then(|| (steps - s, taps - k))
                };
                let reused = mirror
                    .filter(|&(ms, mk)| (ms, mk) < (s, k) && tap_x(ms, mk) == -x)
                    .map(|(ms, mk)| kernel_table[ms * taps + mk]);
                // Scale by 2·fc: the ideal low-pass impulse response is
                // 2·fc·sinc(2·fc·x).
                kernel_table[s * taps + k] = reused.unwrap_or_else(|| {
                    kernel_cell(x, two_cutoff, half_f, quality.kaiser_beta, inv_i0_beta)
                });
            }
        }

        // Compute DC gain from the centre step (frac = 0).
        let mut dc_gain = 0.0_f32;
        for &v in &kernel_table[..taps] {
            dc_gain += v;
        }
        if dc_gain.abs() < 1e-10 {
            dc_gain = 1.0;
        }
        let inv_dc_gain = 1.0 / dc_gain;

        // Pre-multiply all kernel coefficients by inv_dc_gain so we don't
        // need a per-sample multiply in the hot loop.
        for v in kernel_table.iter_mut() {
            *v *= inv_dc_gain;
        }

        Ok(Self {
            from_sr,
            to_sr,
            quality,
            kernel_table,
        })
    }

    /// Borrow the quality knobs this resampler was built with.
    #[must_use]
    pub fn quality(&self) -> &SincQuality {
        &self.quality
    }

    /// Resample `input` into the configured target rate.
    ///
    /// Output length is `ceil(input.len() * to_sr / from_sr)`. Out-of-range
    /// neighbours are treated as zero (zero-pad boundary).
    ///
    /// # Performance
    ///
    /// Cost is `O(n_output × taps)` where `taps = 2 · half_taps + 1`
    /// (default `half_taps = 32` → 65 multiply-adds per output sample).
    /// For repeated calls, prefer [`process_into`](Self::process_into)
    /// to reuse the output allocation.
    #[must_use]
    pub fn process(&self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        self.process_into(input, &mut out);
        out
    }

    /// Resample `input` into a caller-owned buffer.
    ///
    /// Same semantics as [`process`](Self::process) but writes into `out`
    /// (cleared and resized to the correct length) instead of allocating
    /// a new buffer, so callers in a hot loop can reuse the allocation
    /// across chunks.
    pub fn process_into(&self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            out.clear();
            return;
        }
        if self.from_sr == self.to_sr {
            out.clear();
            out.extend_from_slice(input);
            return;
        }

        let n_in = input.len();
        let n_out = self.output_len(n_in);
        let ratio = self.from_sr as f64 / self.to_sr as f64;

        // Determine the output-sample range where the kernel is fully
        // inside the input buffer (no bounds check needed).
        //
        // The three regions (left boundary / middle / right boundary) must
        // form an exact partition of `[0, n_out)`. For inputs shorter than
        // the filter width the raw bounds can cross (`n_safe_start > n_out`
        // or `n_safe_end < n_safe_start`), which used to make the boundary
        // loops double-emit samples — clamp so that can't happen.
        let n_safe_start = self.safe_start(ratio).min(n_out);
        let n_safe_end = self.safe_end(n_in, ratio).min(n_out).max(n_safe_start);

        out.clear();
        out.reserve(n_out);

        // Left boundary: kernel may extend past the start of input.
        for n in 0..n_safe_start {
            self.convolve_bounded(input, 0, n, ratio, out);
        }
        self.convolve_inside(input, 0, n_safe_start..n_safe_end, ratio, out);
        // Right boundary: kernel may extend past the end of input.
        for n in n_safe_end..n_out {
            self.convolve_bounded(input, 0, n, ratio, out);
        }
    }

    /// Output samples `range`, whose kernels lie fully inside `input` — no
    /// bounds check. `input[0]` is sample `base` of the signal.
    pub(crate) fn convolve_inside(
        &self,
        input: &[f32],
        base: usize,
        range: Range<usize>,
        ratio: f64,
        out: &mut Vec<f32>,
    ) {
        let half = self.quality.half_taps;
        let taps = 2 * half + 1;

        // Four outputs per step: each is an independent dot product, and
        // running their accumulator chains side by side is several times
        // faster than one after the other (see `simd::dot_core_x4`).
        //
        // The range starts where the f64 product floors to at least `half`,
        // so `centre - half` cannot wrap.
        let window = |centre: usize| {
            debug_assert!(
                centre >= base + half,
                "safe-start bound violated: i_centre={centre}, half={half}, base={base}"
            );
            &input[centre - half - base..][..taps]
        };
        let mut n = range.start;
        while n + 4 <= range.end {
            let phases: [(usize, usize); 4] = core::array::from_fn(|j| self.phase(n + j, ratio));
            let acc = super::simd::dot_core_x4(
                phases.map(|(centre, _)| window(centre)),
                phases.map(|(_, step)| self.kernel(step)),
            );
            out.extend_from_slice(&acc);
            n += 4;
        }
        for n in n..range.end {
            let (centre, step) = self.phase(n, ratio);
            out.push(super::simd::dot_core(window(centre), self.kernel(step)));
        }
    }

    /// The first output sample whose kernel starts inside the input.
    ///
    /// `ceil(half / ratio)` is the exact-arithmetic bound, but the loops
    /// floor `n as f64 * ratio`, and that product can round one ULP below
    /// `half` (e.g. 1920 → 44 100: `147 * ratio` evaluates to 5.999…). Step
    /// forward until the f64 product the loop will actually compute clears
    /// `half`; the product is monotone in `n`, so this runs at most a couple
    /// of iterations.
    pub(crate) fn safe_start(&self, ratio: f64) -> usize {
        let half = self.quality.half_taps;
        let mut n = libm::ceil((half as f64) / ratio) as usize;
        // `n` is `usize::MAX` if no output sample that far along can be counted,
        // which takes a 32-bit target and an extreme ratio.
        while n < usize::MAX && self.phase(n, ratio).0 < half {
            n += 1;
        }
        n
    }

    /// One past the last output sample whose kernel ends inside an input of
    /// `n_in` samples. Never shrinks as `n_in` grows.
    pub(crate) fn safe_end(&self, n_in: usize, ratio: f64) -> usize {
        let half = self.quality.half_taps;
        libm::floor((n_in.saturating_sub(1 + half)) as f64 / ratio) as usize + 1
    }

    /// Length of the output for `n_in` input samples.
    pub(crate) fn output_len(&self, n_in: usize) -> usize {
        ((n_in as u64 * self.to_sr as u64).div_ceil(self.from_sr as u64)) as usize
    }

    /// Where output sample `n` sits in the input: the input index under
    /// the kernel centre, and the polyphase row for the fractional part.
    #[inline]
    pub(crate) fn phase(&self, n: usize, ratio: f64) -> (usize, usize) {
        let steps = self.quality.polyphase_steps as usize;
        let pos = n as f64 * ratio;
        // `pos` is never negative, so the cast truncates to `floor(pos)`
        // exactly — without the libm call `f64::floor` compiles to on
        // targets that lack a rounding instruction (baseline x86_64).
        let centre = pos as usize;
        let frac = (pos - centre as f64) as f32;
        let step = ((frac * steps as f32) as usize).min(steps - 1);
        (centre, step)
    }

    /// Kernel coefficients of polyphase row `step`.
    #[inline]
    fn kernel(&self, step: usize) -> &[f32] {
        let taps = 2 * self.quality.half_taps + 1;
        &self.kernel_table[step * taps..(step + 1) * taps]
    }

    /// Output sample `n` with a bounds-checked kernel gather: taps that
    /// fall outside `input` read as silence. Used for the left and right
    /// edges; the middle region takes the unchecked SIMD path.
    pub(crate) fn convolve_bounded(
        &self,
        input: &[f32],
        base: usize,
        n: usize,
        ratio: f64,
        out: &mut Vec<f32>,
    ) {
        let half = self.quality.half_taps;
        let (centre, step) = self.phase(n, ratio);

        let mut acc = 0.0_f32;
        for (k, &coeff) in self.kernel(step).iter().enumerate() {
            // Tap `k` reads sample `centre + k - half` of the signal.
            if let Some(&sample) = (centre + k)
                .checked_sub(half + base)
                .and_then(|i| input.get(i))
            {
                acc += sample * coeff;
            }
        }
        out.push(acc);
    }
}

/// One kernel coefficient before DC normalisation: the ideal low-pass
/// impulse response `2·fc·sinc(2·fc·x)` under the Kaiser window, for a tap
/// `x` input samples from the kernel centre.
///
/// Even in `x` down to the last bit: `sinc` divides an odd `sin` by an
/// odd argument and the window only sees `x²`. The constructor relies on
/// that to fill mirrored cells without recomputing them.
#[inline]
fn kernel_cell(x: f32, two_cutoff: f32, half: f32, beta: f32, inv_i0_beta: f32) -> f32 {
    sinc(x * two_cutoff) * kaiser_window_input(x, half, beta, inv_i0_beta) * two_cutoff
}

/// Normalised sinc: `sin(π·x) / (π·x)`, with `sinc(0) = 1`.
#[inline]
fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-10 {
        return 1.0;
    }
    let pi_x = core::f32::consts::PI * x;
    sinf(pi_x) / pi_x
}

/// Kaiser window evaluated at `x` measured in input samples from the centre,
/// with width ±`half`. Returns 0 outside the window.
#[inline]
fn kaiser_window_input(x: f32, half: f32, beta: f32, inv_i0_beta: f32) -> f32 {
    let t = x / half;
    if t.abs() > 1.0 {
        return 0.0;
    }
    let arg = beta * sqrtf((1.0 - t * t).max(0.0));
    modified_bessel_i0(arg) * inv_i0_beta
}

/// Modified Bessel function of the first kind, order 0, via series
/// expansion, run until the relative term size drops below `1e-12`.
///
/// The term count needed grows with `|x|` (about 19 at the default
/// β = 8.6, 30 at β = 20, 54 at the ±50 bound `try_with_quality` accepts), so the
/// cap only guards against a runaway loop; it is never the stopping
/// condition for an accepted β.
#[inline]
fn modified_bessel_i0(x: f32) -> f32 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = (x as f64 * x as f64) / 4.0;
    for k in 1..=200 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term / sum < 1e-12 {
            break;
        }
    }
    sum as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::assert_relative_eq;
    use alloc::vec;
    use core::f32::consts::PI;

    #[test]
    fn linear_passthrough_when_rates_match() {
        let x: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let y = linear(&x, 16_000, 16_000);
        assert_eq!(x, y);
    }

    #[test]
    fn linear_halves_length_on_2_to_1() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = linear(&x, 2, 1);
        assert_eq!(y.len(), 3);
        // Linear at t=0,2,4 → exact samples 1, 3, 5.
        assert_relative_eq!(y[0], 1.0, max_relative = 1e-5);
        assert_relative_eq!(y[1], 3.0, max_relative = 1e-5);
        assert_relative_eq!(y[2], 5.0, max_relative = 1e-5);
    }

    #[test]
    fn linear_doubles_length_on_1_to_2() {
        let x = vec![0.0, 2.0, 4.0];
        let y = linear(&x, 1, 2);
        assert_eq!(y.len(), 6);
        // Halfway between 0 and 2 → 1.
        assert_relative_eq!(y[1], 1.0, max_relative = 1e-5);
    }

    #[test]
    fn sinc_resampler_passthrough_when_rates_match() {
        let r = SincResampler::new(16_000, 16_000);
        let x: Vec<f32> = (0..16).map(|i| i as f32 * 0.05).collect();
        assert_eq!(r.process(&x), x);
    }

    #[test]
    fn sinc_resampler_preserves_dc() {
        let r = SincResampler::new(44_100, 16_000);
        let x = vec![1.0_f32; 4096];
        let y = r.process(&x);
        // Skip the boundary region where zero-padding pulls the DC down.
        let mid_lo = y.len() / 4;
        let mid_hi = 3 * y.len() / 4;
        for &s in &y[mid_lo..mid_hi] {
            assert_relative_eq!(s, 1.0, epsilon = 1e-2);
        }
    }

    #[test]
    fn sinc_resampler_output_length_matches_ratio() {
        let r = SincResampler::new(48_000, 8_000);
        let x = vec![0.0_f32; 48_000];
        let y = r.process(&x);
        // 48k → 8k means 6× downsample.
        assert_eq!(y.len(), 8_000);
    }

    #[test]
    fn sinc_resampler_preserves_pure_tone() {
        // 1 kHz tone at 16 kHz, downsampled to 8 kHz. The tone is well below
        // 4 kHz Nyquist, so it should survive.
        let sr_in = 16_000u32;
        let sr_out = 8_000u32;
        let freq = 1000.0_f32;
        let n = (sr_in as usize) * 2;
        let x: Vec<f32> = (0..n)
            .map(|i| libm::sinf(2.0 * PI * freq * i as f32 / sr_in as f32))
            .collect();

        let r = SincResampler::new(sr_in, sr_out);
        let y = r.process(&x);

        // Compute peak frequency via crude DFT bin scan around 1000 Hz.
        // Use centre region to skip boundary roll-off.
        let lo = y.len() / 4;
        let hi = 3 * y.len() / 4;
        let seg = &y[lo..hi];
        let m = seg.len();

        // Probe a handful of frequencies and pick the strongest.
        let mut best = (0.0_f32, 0.0_f32);
        for f in (500..=1500).step_by(10) {
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for (k, &s) in seg.iter().enumerate() {
                let theta = 2.0 * PI * f as f32 * k as f32 / sr_out as f32;
                re += s * libm::cosf(theta);
                im -= s * libm::sinf(theta);
            }
            let mag = sqrtf(re * re + im * im) / m as f32;
            if mag > best.1 {
                best = (f as f32, mag);
            }
        }
        assert!(
            (best.0 - 1000.0).abs() <= 20.0,
            "peak at {} Hz, expected near 1000 Hz",
            best.0
        );
    }

    #[test]
    fn empty_input_produces_empty_output() {
        assert!(linear(&[], 44_100, 16_000).is_empty());
        let r = SincResampler::new(44_100, 16_000);
        assert!(r.process(&[]).is_empty());
    }

    #[test]
    fn linear_output_length_matches_ratio() {
        // Output length follows ceil(n_in * to / from).
        for (n_in, from, to, expect) in [
            (100, 8_000, 16_000, 200),
            (100, 16_000, 8_000, 50),
            (1000, 44_100, 22_050, 500),
            (3, 2, 1, 2), // ceil(3/2) = 2
        ] {
            let x = vec![1.0_f32; n_in];
            let y = linear(&x, from, to);
            assert_eq!(y.len(), expect, "n_in={n_in} {from}->{to}");
        }
    }

    #[test]
    fn sinc_resampler_with_higher_quality_has_lower_passband_droop() {
        // A 1 kHz tone at sr=16k stays well below the cutoff after a
        // 16k→8k downsample. Higher Kaiser β should preserve amplitude
        // closer to 1.0 at midband.
        let sr_in = 16_000u32;
        let sr_out = 8_000u32;
        let freq = 1000.0_f32;
        let n = sr_in as usize;
        let x: Vec<f32> = (0..n)
            .map(|i| libm::sinf(2.0 * PI * freq * i as f32 / sr_in as f32))
            .collect();

        let low_q = SincResampler::with_quality(
            sr_in,
            sr_out,
            SincQuality {
                half_taps: 8,
                kaiser_beta: 4.0,
                polyphase_steps: 256,
            },
        );
        let high_q = SincResampler::with_quality(
            sr_in,
            sr_out,
            SincQuality {
                half_taps: 64,
                kaiser_beta: 12.0,
                polyphase_steps: 256,
            },
        );

        let y_low = low_q.process(&x);
        let y_high = high_q.process(&x);

        // RMS ≈ 0.707 for a clean unit-amplitude sine. Use the centre
        // region to avoid boundary roll-off.
        let mid = |v: &[f32]| {
            let lo = v.len() / 4;
            let hi = 3 * v.len() / 4;
            let s: f32 = v[lo..hi].iter().map(|x| x * x).sum();
            sqrtf(s / (hi - lo) as f32)
        };
        let rms_low = mid(&y_low);
        let rms_high = mid(&y_high);

        // High quality should be closer to ideal RMS than low quality.
        let ideal = 1.0_f32 / sqrtf(2.0);
        assert!(
            (rms_high - ideal).abs() <= (rms_low - ideal).abs() + 1e-3,
            "low_q={rms_low} high_q={rms_high} ideal={ideal}",
        );
    }

    #[test]
    fn linear_doubling_then_halving_recovers_signal() {
        // Round-trip: 1× → 2× → 1× should recover the original up to
        // bilinear interpolation error.
        let n = 64;
        let x: Vec<f32> = (0..n)
            .map(|i| libm::sinf(2.0 * PI * i as f32 / 16.0))
            .collect();
        let up = linear(&x, 1, 2);
        let down = linear(&up, 2, 1);
        assert_eq!(down.len(), n);
        for (a, b) in x.iter().zip(down.iter()) {
            assert!((a - b).abs() < 0.05, "a={a} b={b}");
        }
    }

    #[test]
    fn modified_bessel_i0_matches_known_values() {
        // I0(0) = 1, I0(1) ≈ 1.2660658, I0(5) ≈ 27.2398718
        assert_relative_eq!(modified_bessel_i0(0.0), 1.0, max_relative = 1e-6);
        assert_relative_eq!(modified_bessel_i0(1.0), 1.266_065_8, max_relative = 1e-5);
        assert_relative_eq!(modified_bessel_i0(5.0), 27.239_872, max_relative = 1e-5);
    }

    #[test]
    fn quality_getter_returns_the_quality_passed_in() {
        let q = SincQuality {
            half_taps: 32,
            kaiser_beta: 8.6,
            polyphase_steps: 128,
        };
        let r = SincResampler::with_quality(8_000, 16_000, q);
        assert_eq!(*r.quality(), q);
    }

    // Constructor panic coverage.
    //
    // `linear` and `SincResampler::with_quality` each have documented
    // panics on invalid input. Pin them with `should_panic` tests so
    // a refactor that loosens any assertion is caught.

    #[test]
    #[should_panic(expected = "sample rates must be non-zero")]
    fn linear_panics_on_zero_from_sr() {
        let _ = linear(&[0.0; 16], 0, 8_000);
    }

    #[test]
    #[should_panic(expected = "sample rates must be non-zero")]
    fn linear_panics_on_zero_to_sr() {
        let _ = linear(&[0.0; 16], 8_000, 0);
    }

    #[test]
    #[should_panic(expected = "half_taps must be > 0")]
    fn sinc_resampler_panics_on_zero_half_taps() {
        let q = SincQuality {
            half_taps: 0,
            kaiser_beta: 8.6,
            polyphase_steps: 128,
        };
        let _ = SincResampler::with_quality(8_000, 16_000, q);
    }

    #[test]
    #[should_panic(expected = "polyphase_steps must be > 0")]
    fn sinc_resampler_panics_on_zero_polyphase_steps() {
        let q = SincQuality {
            half_taps: 32,
            kaiser_beta: 8.6,
            polyphase_steps: 0,
        };
        let _ = SincResampler::with_quality(8_000, 16_000, q);
    }

    // Regression: inputs shorter than the filter width (2 * half_taps + 1)
    // used to make the left/middle/right region bounds cross, so the
    // boundary loops double-emitted samples and `process` returned more
    // than the documented `ceil(n_in * to_sr / from_sr)` outputs.
    #[test]
    fn sinc_resampler_short_input_honours_output_length_contract() {
        for &(from, to, n_in) in &[
            (48_000u32, 8_000u32, 10usize), // downsample, n_in << filter width
            (48_000, 8_000, 40),
            (8_000, 48_000, 10), // upsample, n_in << filter width
            (8_000, 48_000, 40),
            (44_100, 16_000, 1), // single sample
            (16_000, 44_100, 1),
            (48_000, 8_000, 65), // exactly 2*half_taps+1 with default quality
        ] {
            let r = SincResampler::new(from, to);
            let x = vec![1.0_f32; n_in];
            let y = r.process(&x);
            let expect = (n_in as u64 * to as u64).div_ceil(from as u64) as usize;
            assert_eq!(
                y.len(),
                expect,
                "{from}->{to} n_in={n_in}: got {} samples, contract says {expect}",
                y.len()
            );
        }
    }

    #[test]
    fn sinc_resampler_short_input_stays_bounded() {
        // Weaker-but-always-true property for short inputs: every output is
        // finite and bounded by the input peak plus the Kaiser window's
        // Gibbs overshoot on the zero-padded step edges (β = 8.6 → ~9%).
        // A regression of the region-overlap bug would double-emit samples
        // and push values far past this envelope.
        let r = SincResampler::new(48_000, 8_000);
        let x = vec![0.5_f32; 10];
        let y = r.process(&x);
        assert_eq!(y.len(), 2);
        for &s in &y {
            assert!(s.is_finite(), "non-finite sample {s}");
            assert!(s.abs() <= 0.55, "gain beyond Gibbs envelope: {s}");
        }
    }

    #[test]
    fn excessive_kernel_table_is_rejected_before_allocation() {
        let quality = SincQuality {
            half_taps: 1 << 16,
            polyphase_steps: u16::MAX,
            ..SincQuality::default()
        };
        let result = SincResampler::try_with_quality(8_000, 16_000, quality);
        // 64-bit: the table size is computed and exceeds the cap. 32-bit:
        // `steps * taps` overflows `usize` first. Both are rejections.
        assert!(matches!(result, Err(crate::AfpError::Config(ref message))
            if message.contains("polyphase kernel table")
                && (message.contains("exceeds") || message.contains("too large"))));
    }

    /// The kernel table as originally built: every cell computed directly.
    fn reference_table(from_sr: u32, to_sr: u32, q: SincQuality) -> Vec<f32> {
        let half = q.half_taps;
        let steps = q.polyphase_steps as usize;
        let taps = 2 * half + 1;
        let two_cutoff = 2.0 * (from_sr.min(to_sr) as f32 / from_sr as f32 / 2.0);
        let inv_i0_beta = 1.0 / modified_bessel_i0(q.kaiser_beta);
        let mut table = vec![0.0_f32; steps * taps];
        for s in 0..steps {
            let frac = s as f32 / steps as f32;
            for k in 0..taps {
                let x = (k as isize - half as isize) as f32 - frac;
                table[s * taps + k] = sinc(x * two_cutoff)
                    * kaiser_window_input(x, half as f32, q.kaiser_beta, inv_i0_beta)
                    * two_cutoff;
            }
        }
        let mut dc_gain = 0.0_f32;
        for &v in &table[..taps] {
            dc_gain += v;
        }
        if dc_gain.abs() < 1e-10 {
            dc_gain = 1.0;
        }
        let inv_dc_gain = 1.0 / dc_gain;
        for v in table.iter_mut() {
            *v *= inv_dc_gain;
        }
        table
    }

    /// The convolution as originally written: positions through
    /// `f64::floor`, one output at a time. The optimised paths must
    /// reproduce it bit for bit.
    fn reference_process(
        input: &[f32],
        table: &[f32],
        from_sr: u32,
        to_sr: u32,
        q: SincQuality,
    ) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        let half = q.half_taps;
        let steps = q.polyphase_steps as usize;
        let taps = 2 * half + 1;
        let n_in = input.len();
        let n_out = ((n_in as u64 * to_sr as u64).div_ceil(from_sr as u64)) as usize;
        let ratio = from_sr as f64 / to_sr as f64;
        let mut n_safe_start = (((half as f64) / ratio).ceil() as usize).min(n_out);
        while n_safe_start < n_out && ((n_safe_start as f64 * ratio).floor() as usize) < half {
            n_safe_start += 1;
        }
        let n_safe_end = (((n_in.saturating_sub(1 + half)) as f64) / ratio).floor() as usize + 1;
        let n_safe_end = n_safe_end.min(n_out).max(n_safe_start);

        let mut out = Vec::with_capacity(n_out);
        for n in 0..n_out {
            let pos = n as f64 * ratio;
            let frac = (pos - pos.floor()) as f32;
            let step = ((frac * steps as f32) as usize).min(steps - 1);
            let kernel = &table[step * taps..(step + 1) * taps];
            if (n_safe_start..n_safe_end).contains(&n) {
                let base = pos.floor() as usize - half;
                out.push(crate::dsp::simd::dot_core(
                    &input[base..base + taps],
                    kernel,
                ));
            } else {
                let i_centre = pos.floor() as isize;
                let mut acc = 0.0_f32;
                for (k, &coeff) in kernel.iter().enumerate() {
                    let idx = i_centre + k as isize - half as isize;
                    if idx < 0 || (idx as usize) >= n_in {
                        continue;
                    }
                    acc += input[idx as usize] * coeff;
                }
                out.push(acc);
            }
        }
        out
    }

    /// Deterministic noise in (-1, 1) built from exact operations.
    fn noise(seed: u32, n: usize) -> Vec<f32> {
        let mut x = seed.max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as i32 as f32 * (1.0 / 2_147_483_648.0)
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The mirrored kernel table, the cast-based phase split and the
    /// four-at-a-time convolution are optimisations only: output must match
    /// the reference bit for bit, including widths and step counts the
    /// mirror cannot apply to and inputs shorter than the kernel.
    #[test]
    fn process_matches_the_reference_bit_for_bit() {
        let qualities = [
            SincQuality::default(),
            SincQuality {
                half_taps: 6,
                kaiser_beta: 5.0,
                polyphase_steps: 64,
            },
            // Odd step count: the phases are not exact binary fractions,
            // so no cell may be mirrored.
            SincQuality {
                half_taps: 9,
                kaiser_beta: 8.6,
                polyphase_steps: 100,
            },
            SincQuality {
                half_taps: 1,
                kaiser_beta: 2.0,
                polyphase_steps: 1,
            },
            SincQuality {
                half_taps: 40,
                kaiser_beta: 12.0,
                polyphase_steps: 3,
            },
        ];
        let rates = [
            (44_100_u32, 8_000_u32),
            (44_100, 5_000),
            (48_000, 16_000),
            (22_050, 44_100),
            (8_000, 48_000),
            (16_000, 8_000),
            (1_920, 44_100),
            (48_000, 44_100),
            (7, 3),
            (3, 7),
        ];
        for (qi, &q) in qualities.iter().enumerate() {
            for &(from, to) in &rates {
                let r = SincResampler::with_quality(from, to, q);
                let table = reference_table(from, to, q);
                // An integer decimation ratio builds only row 0, the one row
                // it reads; `reference_process` below still runs on the full
                // reference table.
                let taps = 2 * q.half_taps + 1;
                let rows = if from.is_multiple_of(to) {
                    1
                } else {
                    q.polyphase_steps as usize
                };
                assert_eq!(
                    r.kernel_table.len(),
                    rows * taps,
                    "kernel table size: quality #{qi}, {from} -> {to}"
                );
                assert!(
                    bits(&r.kernel_table) == bits(&table[..rows * taps]),
                    "kernel table: quality #{qi}, {from} -> {to}"
                );
                for n_in in [1, 2, 13, 64, 65, 66, 127, 200, 1_000, 4_099] {
                    let x = noise(0x5EED ^ n_in as u32, n_in);
                    let want = reference_process(&x, &table, from, to, q);
                    assert!(
                        bits(&r.process(&x)) == bits(&want),
                        "quality #{qi}, {from} -> {to}, n_in {n_in}"
                    );
                }
            }
        }
    }

    /// The mirror must cover the whole default table (otherwise the test
    /// above proves nothing about it), and the exactness guard must have
    /// something to reject: with a step count that is not a power of two
    /// some phase pairs do not add up to exactly one tap.
    #[test]
    fn kernel_mirror_applies_only_to_exact_phases() {
        let mirrored = |q: SincQuality| {
            let half = q.half_taps;
            let steps = q.polyphase_steps as usize;
            let taps = 2 * half + 1;
            let x =
                |s: usize, k: usize| (k as isize - half as isize) as f32 - s as f32 / steps as f32;
            (1..steps)
                .flat_map(|s| (1..taps).map(move |k| (s, k)))
                .filter(|&(s, k)| x(steps - s, taps - k) == -x(s, k))
                .count()
        };
        let q = SincQuality::default();
        let all = |q: SincQuality| (q.polyphase_steps as usize - 1) * 2 * q.half_taps;
        assert_eq!(mirrored(q), all(q));
        let odd = SincQuality {
            half_taps: 9,
            polyphase_steps: 100,
            ..q
        };
        let n = mirrored(odd);
        assert!(0 < n && n < all(odd), "{n} of {} cells mirror", all(odd));
    }

    /// `sinc` is even to the last bit: the kernel mirror depends on it.
    #[test]
    fn kernel_cell_is_exactly_even() {
        let inv = 1.0 / modified_bessel_i0(8.6);
        let mut x = 0x9E37_79B9_u32;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            // Positions across the default kernel width, any fraction.
            let pos = (x >> 8) as f32 * (33.0 / 16_777_216.0);
            for two_cutoff in [1.0_f32, 0.181_405_9, 0.333_333_34, 0.5] {
                let a = kernel_cell(pos, two_cutoff, 32.0, 8.6, inv);
                let b = kernel_cell(-pos, two_cutoff, 32.0, 8.6, inv);
                assert_eq!(a.to_bits(), b.to_bits(), "x = {pos}, 2fc = {two_cutoff}");
            }
        }
    }

    #[test]
    fn passthrough_resampler_builds_no_kernel_table() {
        let r = SincResampler::new(48_000, 48_000);
        assert!(r.kernel_table.is_empty());
        let x = noise(3, 257);
        assert_eq!(r.process(&x), x);
    }

    /// `ceil(half / ratio)` alone is not a safe middle-region start: the
    /// f64 product `n * ratio` the loop floors can land one ULP below
    /// `half`, which wrapped `i_centre - half` and panicked on slicing
    /// (1920 → 44 100 was one of 63 such pairs among common rates).
    #[test]
    fn rate_pairs_whose_safe_start_rounds_below_half_do_not_panic() {
        let rates = [
            15_u32, 960, 1_800, 1_920, 3_840, 5_000, 8_000, 11_025, 16_000, 22_050, 32_000, 44_100,
            48_000, 88_200, 96_000,
        ];
        for &from in &rates {
            for &to in &rates {
                for half_taps in [6, 32] {
                    let q = SincQuality {
                        half_taps,
                        ..SincQuality::default()
                    };
                    // The wrap happened at the first middle-region output,
                    // so the input only has to be longer than the kernel.
                    // Aim for about 4096 outputs: a fixed 4096-sample input
                    // made the steep upsamples (15 Hz → 96 kHz) produce
                    // 26M samples each and the test run for minutes.
                    let taps = 2 * half_taps + 1;
                    let n_in = (4096 * from as usize / to as usize).clamp(taps + 8, 4096);
                    let x = vec![0.1_f32; n_in];
                    let y = SincResampler::with_quality(from, to, q).process(&x);
                    let expected = (x.len() as u64 * to as u64).div_ceil(from as u64) as usize;
                    assert_eq!(y.len(), expected, "{from} -> {to}, half_taps {half_taps}");
                }
            }
        }
    }
}
