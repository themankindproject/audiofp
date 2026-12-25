//! Resampling a signal while it is being decoded.

use crate::dsp::resample::{SincQuality, SincResampler};

/// A [`SincResampler`] fed a piece at a time.
///
/// The pieces together give exactly what [`SincResampler::process`] gives for
/// the whole signal, bit for bit, while holding only the filter's reach of
/// it.
pub(super) struct SincStream {
    resampler: SincResampler,
    ratio: f64,
    /// Samples the filter reaches to either side of its centre.
    half: usize,
    /// Output samples below this have a kernel that starts before the signal.
    safe_start: usize,
    /// The signal from sample `base` on, as far as it was received.
    carry: Vec<f32>,
    base: usize,
    /// Next output sample to compute.
    next: usize,
}

impl SincStream {
    /// A stream from `from_sr` down to `to_sr`, which must be lower.
    pub(super) fn new(from_sr: u32, to_sr: u32) -> Self {
        assert!(0 < to_sr && to_sr < from_sr, "SincStream only downsamples");
        let resampler = SincResampler::new(from_sr, to_sr);
        let ratio = from_sr as f64 / to_sr as f64;
        Self {
            safe_start: resampler.safe_start(ratio),
            resampler,
            ratio,
            half: SincQuality::default().half_taps,
            carry: Vec::new(),
            base: 0,
            next: 0,
        }
    }

    /// Output length for `n_in` input samples in total.
    pub(super) fn output_len(&self, n_in: usize) -> usize {
        self.resampler.output_len(n_in)
    }

    /// Take the next piece of the signal and append the output samples it
    /// completes to `out`.
    pub(super) fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.carry.extend_from_slice(input);
        let received = self.base + self.carry.len();
        while self.next < self.safe_start {
            if self.resampler.phase(self.next, self.ratio).0 + self.half >= received {
                return;
            }
            self.resampler
                .convolve_bounded(&self.carry, self.base, self.next, self.ratio, out);
            self.next += 1;
        }
        let end = self
            .resampler
            .safe_end(received, self.ratio)
            .min(self.resampler.output_len(received));
        if end > self.next {
            self.resampler
                .convolve_inside(&self.carry, self.base, self.next..end, self.ratio, out);
            self.next = end;
        }
        // Everything before the next kernel is done with.
        let reach = self
            .resampler
            .phase(self.next, self.ratio)
            .0
            .saturating_sub(self.half);
        let done = reach.saturating_sub(self.base).min(self.carry.len());
        self.carry.drain(..done);
        self.base += done;
    }

    /// Append the last output samples, whose kernels reach past the end of
    /// the signal.
    pub(super) fn finish(self, out: &mut Vec<f32>) {
        let n_out = self.resampler.output_len(self.base + self.carry.len());
        for n in self.next..n_out {
            self.resampler
                .convolve_bounded(&self.carry, self.base, n, self.ratio, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However the signal is cut, the stream gives the whole-buffer output to
    /// the bit, including for signals shorter than the filter.
    #[test]
    fn stream_matches_the_whole_buffer_bit_for_bit() {
        let mut x: u32 = 0xB0B;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let rates = [
            (44_100, 8_000),
            (44_100, 5_000),
            (48_000, 8_000),
            (48_000, 5_000),
            (22_050, 16_000),
            (8_001, 8_000),
            (96_000, 7),
        ];
        for (from, to) in rates {
            for len in [
                0_usize, 1, 5, 31, 32, 33, 64, 65, 66, 200, 1_152, 9_000, 40_000,
            ] {
                let signal: Vec<f32> = (0..len)
                    .map(|_| next() as i32 as f32 / i32::MAX as f32)
                    .collect();
                let want = SincResampler::new(from, to).process(&signal);
                for largest in [1_u32, 7, 1_152, 5_000, 100_000] {
                    if largest == 1 && len > 2_000 {
                        continue;
                    }
                    let mut stream = SincStream::new(from, to);
                    let mut got = Vec::new();
                    let mut rest = &signal[..];
                    let mut held = 0;
                    while !rest.is_empty() {
                        let n = (next() % largest + 1) as usize;
                        let (piece, after) = rest.split_at(n.min(rest.len()));
                        stream.push(piece, &mut got);
                        held = held.max(stream.carry.len());
                        rest = after;
                    }
                    assert_eq!(stream.output_len(len), want.len());
                    stream.finish(&mut got);
                    let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                    assert!(
                        bits(&got) == bits(&want),
                        "{from} -> {to}, {len} samples, pieces up to {largest}"
                    );
                    let step = from.div_ceil(to) as usize;
                    assert!(held <= 65 + step, "{from} -> {to}: held {held}");
                }
            }
        }
    }
}
