//! Signal degradations and fingerprint-overlap measures shared by the
//! robustness tests (`real_audio`, `robustness`, `speed`).
#![allow(dead_code)]

use std::collections::HashSet;

use audiofp::classical::{Haitsma, Panako, Wang};
use audiofp::dsp::resample::SincResampler;
use audiofp::{Fingerprinter, SampleRate};

/// Add uniform noise at the requested signal-to-noise ratio (dB).
///
/// Uniform `[-1, 1]` noise has RMS `1/√3`; we scale it to the target
/// noise RMS computed from the signal RMS and the requested SNR.
pub fn add_noise(samples: &[f32], snr_db: f32, seed: u32) -> Vec<f32> {
    let signal_power: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    let signal_rms = signal_power.sqrt();
    let noise_rms = signal_rms / 10f32.powf(snr_db / 20.0);
    let noise_amp = noise_rms * 3f32.sqrt();

    let mut x = seed.max(1);
    samples
        .iter()
        .map(|s| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let n = (x as i32 as f32) / (i32::MAX as f32) * noise_amp;
            s + n
        })
        .collect()
}

/// 1-pole IIR lowpass with a normalised cutoff `f_c / sr`.
///
/// Cutoff = 0.05 means the −3 dB point is 5 % of the sample rate
/// (i.e. 400 Hz at 8 kHz, mimicking a fairly aggressive HF rolloff).
pub fn lowpass(samples: &[f32], cutoff_normalised: f32) -> Vec<f32> {
    let alpha = 1.0 - (-2.0 * std::f32::consts::PI * cutoff_normalised).exp();
    let mut y = 0.0_f32;
    samples
        .iter()
        .map(|&s| {
            y = alpha * s + (1.0 - alpha) * y;
            y
        })
        .collect()
}

/// Play `samples` `speed` times as fast, pitch moving along like a record,
/// and resample from `sr` to `out_sr` in the same step.
pub fn change_speed(samples: &[f32], sr: u32, speed: f64, out_sr: u32) -> Vec<f32> {
    let played_at = (f64::from(sr) * speed).round() as u32;
    SincResampler::new(played_at, out_sr).process(samples)
}

/// Make `samples` `tempo` times as fast and keep the pitch: overlap-add of
/// 60 ms pieces, each moved by up to 12 ms to where it continues the last one
/// best (WSOLA). No trigonometry, so it is the same on every platform.
pub fn change_tempo(samples: &[f32], sr: u32, tempo: f64) -> Vec<f32> {
    let hop = sr as usize * 30 / 1_000;
    let reach = sr as usize * 12 / 1_000;
    let mut out = Vec::with_capacity((samples.len() as f64 / tempo) as usize + hop);
    // Where the last piece goes on in the input.
    let mut next = 0;
    for piece in 0.. {
        let wanted = ((piece * hop) as f64 * tempo).round() as usize;
        if wanted + reach + 2 * hop > samples.len() || next + hop > samples.len() {
            break;
        }
        let goes_on = &samples[next..next + hop];
        let mismatch = |start: usize| -> f32 {
            let candidate = &samples[start..start + hop];
            let diffs = goes_on.iter().zip(candidate).step_by(8);
            diffs.map(|(a, b)| (a - b) * (a - b)).sum()
        };
        let best = |starts: &mut dyn Iterator<Item = usize>| {
            starts
                .map(|start| (mismatch(start), start))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("the range is not empty")
                .1
        };
        // Every fourth start, then the ones around the best of those.
        let coarse = best(&mut (wanted.saturating_sub(reach)..=wanted + reach).step_by(4));
        let start = best(&mut (coarse.saturating_sub(3)..=coarse + 3));
        for (i, (old, new)) in goes_on.iter().zip(&samples[start..start + hop]).enumerate() {
            let w = (i as f32 + 0.5) / hop as f32;
            out.push(old * (1.0 - w) + new * w);
        }
        next = start + hop;
    }
    out
}

pub fn jaccard<T: std::hash::Hash + Eq>(a: &HashSet<T>, b: &HashSet<T>) -> f32 {
    let union = a.union(b).count();
    if union == 0 {
        return 0.0;
    }
    a.intersection(b).count() as f32 / union as f32
}

pub fn wang_hash_set(samples: &[f32], sr: u32) -> HashSet<u32> {
    let mut wang = Wang::default();
    wang.extract(samples, SampleRate::new(sr).expect("non-zero rate"))
        .unwrap()
        .hashes
        .into_iter()
        .map(|h| h.hash)
        .collect()
}

pub fn panako_hash_set(samples: &[f32], sr: u32) -> HashSet<u32> {
    let mut p = Panako::default();
    p.extract(samples, SampleRate::new(sr).expect("non-zero rate"))
        .unwrap()
        .hashes
        .into_iter()
        .map(|h| h.hash)
        .collect()
}

pub fn haitsma_frames(samples: &[f32], sr: u32) -> Vec<u32> {
    let mut h = Haitsma::default();
    h.extract(samples, SampleRate::new(sr).expect("non-zero rate"))
        .unwrap()
        .frames
}

/// Bit-level Hamming similarity for Haitsma — frames are aligned 1-to-1
/// with the clean reference, so we can compare them position by position.
pub fn haitsma_similarity(clean: &[u32], dirty: &[u32]) -> f32 {
    let n = clean.len().min(dirty.len());
    if n == 0 {
        return 0.0;
    }
    let total_bits = (n as u32) * 32;
    let matching: u32 = clean[..n]
        .iter()
        .zip(dirty[..n].iter())
        .map(|(a, b)| 32 - (a ^ b).count_ones())
        .sum();
    matching as f32 / total_bits as f32
}
