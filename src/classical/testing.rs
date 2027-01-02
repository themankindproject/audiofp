//! Test helpers shared by the classical fingerprinter unit tests.

use alloc::vec::Vec;
use core::f32::consts::PI;

use crate::TimestampMs;

/// Two-tone (880 Hz + 1320 Hz at 8 kHz) with low-amplitude xorshift32
/// noise: stable across runs, rich enough to produce many peaks.
pub(crate) fn synthetic_audio(seed: u32, len: usize) -> Vec<f32> {
    two_tones(seed, len, 8_000.0, [880.0, 1320.0])
}

/// Haitsma's 5 kHz variant: 600 Hz + 1200 Hz tones (inside the 300-2000 Hz
/// band range) with the same noise generator.
pub(crate) fn synthetic_audio_5k(seed: u32, len: usize) -> Vec<f32> {
    two_tones(seed, len, 5_000.0, [600.0, 1200.0])
}

fn two_tones(seed: u32, len: usize, rate: f32, [low, high]: [f32; 2]) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut x: u32 = seed.max(1);
    for n in 0..len {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let noise = ((x as i32 as f32) / (i32::MAX as f32)) * 0.05;
        let t = n as f32 / rate;
        let s =
            0.5 * libm::sinf(2.0 * PI * low * t) + 0.3 * libm::sinf(2.0 * PI * high * t) + noise;
        out.push(s);
    }
    out
}

/// The fingerprint frames a `push` or a flush returned, without their times.
pub(crate) fn frames<T>(emitted: crate::Result<Vec<(TimestampMs, T)>>) -> impl Iterator<Item = T> {
    emitted.unwrap().into_iter().map(|(_, frame)| frame)
}

/// Clicks every `period` samples: flat spectra, in which whole rows of cells
/// tie. `frames` STFT frames long.
pub(crate) fn clicks(period: usize, frames: usize) -> Vec<f32> {
    (0..1_024 + 128 * (frames - 1))
        .map(|i| if i % period == 0 { 0.9 } else { 0.0 })
        .collect()
}

/// xorshift32 → split into deterministic pseudo-random chunk sizes.
pub(crate) fn chunk_sizes(seed: u32, total: usize, max_chunk: usize) -> Vec<usize> {
    let mut x = seed.max(1);
    let mut out = Vec::new();
    let mut remaining = total;
    while remaining > 0 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let n = ((x as usize) % max_chunk).max(1).min(remaining);
        out.push(n);
        remaining -= n;
    }
    out
}

/// Tests that the Wang and Panako landmark extractors share. Invoke inside a
/// `tests` module that has `super::*`, `SampleRate`, `alloc::vec` and
/// `synthetic_audio` in scope, and defines what differs:
///
/// - `fn sorted(Vec<Hash>) -> Vec<Hash>`, in the order of the offline output;
/// - `fn anchor(t_frame, f_bin) -> stream::PendingAnchor`, with just enough
///   targets for one hash;
/// - `fn emit_finalized(&mut Streaming)`, which clears `core.emitted` and
///   calls `core.emit_finalized_anchors`;
/// - `const LAST_ZONE_FRAME: u32`, the last frame in the default target zone
///   of an anchor at frame 0;
/// - `const MIN_ZONE_T: u16`, the smallest `target_zone_t` with room for a
///   target;
/// - `const MAX_WAITING_ANCHORS: usize`, for a stream with default settings.
macro_rules! landmark_shared_tests {
    ($fp:ident, $stream:ident, $cfg:ident) => {
        #[test]
        fn synthetic_signal_is_deterministic() {
            let samples = synthetic_audio(0xBEEF, 8_000 * 3);
            let mut a = $fp::default();
            let mut b = $fp::default();
            let fa = a.extract(&samples, SampleRate::HZ_8000).unwrap();
            let fb = b.extract(&samples, SampleRate::HZ_8000).unwrap();
            assert_eq!(fa.hashes, fb.hashes);
        }

        /// Peaks are a lossless halfway point: whoever picked them, the
        /// fingerprint built from them is the one `extract` gives.
        #[test]
        fn fingerprint_from_peaks_equals_extract() {
            use crate::classical::{Panako, Wang};
            let samples = synthetic_audio(0xFEED, 8_000 * 6 + 77);
            let rate = SampleRate::HZ_8000;
            let want = $fp::default().extract(&samples, rate).unwrap();
            assert!(!want.hashes.is_empty());
            let peaks = $fp::default().extract_peaks(&samples, rate).unwrap();
            assert_eq!(
                peaks,
                Wang::default().extract_peaks(&samples, rate).unwrap()
            );
            assert_eq!(
                peaks,
                Panako::default().extract_peaks(&samples, rate).unwrap()
            );
            let got = $fp::default().fingerprint_peaks(&peaks).unwrap();
            assert_eq!(got.hashes, want.hashes);
            assert_eq!(got.frames_per_sec, want.frames_per_sec);

            // The same peaks serve another fan-out.
            let cfg = $cfg {
                fan_out: 3,
                ..$cfg::default()
            };
            let want = $fp::new(cfg.clone()).extract(&samples, rate).unwrap();
            let got = $fp::new(cfg).fingerprint_peaks(&peaks).unwrap();
            assert_eq!(got.hashes, want.hashes);

            let cfg = $cfg {
                max_hashes: Some(want.hashes.len() - 1),
                ..$cfg::default()
            };
            assert!(matches!(
                $fp::new(cfg).fingerprint_peaks(&peaks),
                Err(crate::AfpError::InputTooLarge { .. })
            ));
        }

        #[test]
        fn fingerprint_peaks_rejects_what_it_cannot_use() {
            use crate::dsp::peaks::Peak;
            let peak = |t_frame, f_bin, mag| Peak {
                t_frame,
                f_bin,
                f_frac: 0,
                t_frac: 0,
                mag,
            };
            let build = |peaks: &[Peak]| $fp::default().fingerprint_peaks(peaks);
            assert!(build(&[]).unwrap().hashes.is_empty());
            // The far end of the range, and bins no FFT of ours has.
            let last = u32::MAX;
            assert!(
                build(&[
                    peak(0, 0, f32::MIN),
                    peak(last - 30, u16::MAX, f32::MAX),
                    peak(last - 20, u16::MAX, f32::MAX),
                    peak(last, u16::MAX - 9, 0.0),
                ])
                .is_ok()
            );
            for bad in [
                [peak(5, 1, 0.0), peak(4, 1, 0.0)],
                [peak(5, 2, 0.0), peak(5, 1, 0.0)],
                [peak(5, 1, f32::NAN), peak(6, 1, 0.0)],
                [peak(5, 1, 0.0), peak(6, 1, f32::INFINITY)],
            ] {
                assert!(matches!(build(&bad), Err(crate::AfpError::Config(_))));
            }
        }

        #[test]
        fn nan_peak_floor_falls_back_to_the_default_floor() {
            // `f32::clamp` leaves NaN alone and `x >= NaN` is false, so a NaN
            // floor used to drop every peak and still return `Ok`.
            let audio = synthetic_audio(7, 40_000);
            let nan = $cfg {
                min_anchor_mag_db: f32::NAN,
                ..Default::default()
            };
            let expected = $fp::default().extract(&audio, SampleRate::HZ_8000).unwrap();
            assert!(!expected.hashes.is_empty(), "fixture must produce hashes");
            let actual = $fp::new(nan.clone())
                .extract(&audio, SampleRate::HZ_8000)
                .unwrap();
            assert_eq!(actual.hashes, expected.hashes);

            // The streaming extractor shares the sanitiser.
            let mut default_stream = $stream::default();
            let mut nan_stream = $stream::new(nan);
            let mut a = default_stream.push(&audio).unwrap();
            a.extend(default_stream.flush_complete().unwrap());
            let mut b = nan_stream.push(&audio).unwrap();
            b.extend(nan_stream.flush_complete().unwrap());
            assert!(!a.is_empty());
            assert_eq!(a, b);
        }

        #[test]
        fn rejects_wrong_sample_rate() {
            let mut fp = $fp::default();
            let samples = vec![0.0_f32; 16_000];

            match fp.extract(&samples, SampleRate::HZ_16000) {
                Err(AfpError::UnsupportedSampleRate(16_000)) => {}
                other => panic!("expected UnsupportedSampleRate, got {other:?}"),
            }
        }

        #[test]
        fn rejects_short_audio() {
            let mut fp = $fp::default();
            let samples = vec![0.0_f32; 8_000]; // 1 second, need 2

            match fp.extract(&samples, SampleRate::HZ_8000) {
                Err(AfpError::AudioTooShort {
                    needed: 16_000,
                    got: 8_000,
                }) => {}
                other => panic!("expected AudioTooShort, got {other:?}"),
            }
        }

        #[test]
        fn silence_gives_empty_fingerprint() {
            let mut fp = $fp::default();
            let samples = vec![0.0_f32; 8_000 * 3];

            let fpr = fp.extract(&samples, SampleRate::HZ_8000).unwrap();
            assert_eq!(fpr.frames_per_sec, 62.5);
            assert!(fpr.hashes.is_empty());
        }

        #[test]
        fn different_signals_diverge() {
            let mut fp = $fp::default();
            let mut extract = |seed| {
                fp.extract(&synthetic_audio(seed, 8_000 * 3), SampleRate::HZ_8000)
                    .unwrap()
            };
            assert_ne!(extract(0x1111).hashes, extract(0x2222).hashes);
        }

        #[test]
        fn streaming_flush_is_idempotent() {
            let mut s = $stream::default();
            let samples = synthetic_audio(0x1D1D, 8_000 * 3);
            let _ = s.push(&samples).unwrap();
            let first = s.flush().unwrap();
            let second = s.flush().unwrap();
            assert!(
                second.is_empty(),
                "second flush returned {} frames after {} in the first",
                second.len(),
                first.len(),
            );
        }

        #[test]
        fn streaming_silence_emits_nothing() {
            let mut s = $stream::default();
            let zeros = vec![0.0_f32; 8_000 * 4];
            assert!(s.push(&zeros).unwrap().is_empty());
            assert!(s.flush().unwrap().is_empty());
        }

        #[test]
        fn streaming_offline_equivalence() {
            let samples = synthetic_audio(0xBEEF, 8_000 * 6);
            let offline = $fp::default()
                .extract(&samples, SampleRate::HZ_8000)
                .unwrap();

            let mut s = $stream::default();
            let mut online = Vec::new();
            let mut rest = &samples[..];
            for n in chunk_sizes(0xCAFE, samples.len(), 4_000) {
                let (chunk, after) = rest.split_at(n);
                online.extend(frames(s.push(chunk)));
                rest = after;
            }
            online.extend(frames(s.flush()));
            assert_eq!(sorted(offline.hashes), sorted(online));
        }

        /// 30 s of audio in 256-sample chunks: no buffer of a stream with
        /// default settings may grow past its steady state.
        #[test]
        fn streaming_state_stays_bounded_under_long_input() {
            let samples = synthetic_audio(7, SR as usize * 30);
            let mut s = $stream::default();
            // One waiting candidate per box of the picker, across the spectrum.
            let max_waiting = (N_FFT / 2 + 1).div_ceil(PEAK_NEIGHBOURHOOD + 1);
            let (mut waiting, mut buckets, mut anchors) = (0, 0, 0);
            for chunk in samples.chunks(256) {
                let _ = s.push(chunk).unwrap();
                assert!(s.core.sample_carry.len() < N_FFT);
                waiting = waiting.max(s.core.scan.n_waiting());
                buckets = buckets.max(s.core.bucket_pending.len());
                anchors = anchors.max(s.core.pending_anchors.len());
            }
            assert!((1..=max_waiting).contains(&waiting), "{waiting} waiting");
            assert!((1..=3).contains(&buckets), "{buckets} pending buckets");
            assert!(
                (1..=MAX_WAITING_ANCHORS).contains(&anchors),
                "{anchors} pending anchors"
            );

            let _ = s.flush().unwrap();
            assert_eq!(s.core.bucket_pending.len(), 0);
            assert_eq!(s.core.pending_anchors.len(), 0);
        }

        // Direct unit tests for `emit_finalized_anchors`: an anchor whose
        // target zone is not finalised yet must return to the front of the
        // queue intact. `streaming_offline_equivalence` would show the lost
        // hashes, these show the cause.

        /// Bucket of a frame at the default rate.
        fn bucket_of(t_frame: u32) -> i64 {
            (t_frame as f32 / FRAMES_PER_SEC) as i64
        }

        #[test]
        fn emit_finalized_anchors_emits_all_when_zones_covered() {
            let mut s = $stream::default();
            for (t_frame, f_bin) in [(0, 10), (5, 20), (100, 30)] {
                s.core.pending_anchors.push_back(anchor(t_frame, f_bin));
            }
            s.core.last_finalized_bucket = bucket_of(100 + LAST_ZONE_FRAME);
            emit_finalized(&mut s);
            assert_eq!(s.core.emitted.len(), 3);
            assert!(s.core.pending_anchors.is_empty());
        }

        #[test]
        fn emit_finalized_anchors_re_queues_unfinalised() {
            let mut s = $stream::default();
            s.core.pending_anchors.push_back(anchor(0, 10));
            s.core.pending_anchors.push_back(anchor(100, 30));
            // The zone of the second anchor ends in a later bucket.
            s.core.last_finalized_bucket = bucket_of(LAST_ZONE_FRAME);
            assert!(bucket_of(100 + LAST_ZONE_FRAME) > s.core.last_finalized_bucket);
            emit_finalized(&mut s);
            assert_eq!(s.core.emitted.len(), 1);
            assert_eq!(s.core.pending_anchors.len(), 1);
            assert_eq!(s.core.pending_anchors.front().unwrap().peak.t_frame, 100);
        }

        #[test]
        fn emit_finalized_anchors_emits_an_anchor_once() {
            let mut s = $stream::default();
            s.core.pending_anchors.push_back(anchor(0, 10));
            s.core.last_finalized_bucket = bucket_of(LAST_ZONE_FRAME);
            emit_finalized(&mut s);
            assert_eq!(s.core.emitted.len(), 1);
            emit_finalized(&mut s);
            assert_eq!(s.core.emitted.len(), 0);
            assert!(s.core.pending_anchors.is_empty());
        }

        #[test]
        fn guard_clamps_leave_the_default_config_alone() {
            let want = alloc::format!("{:?}", $cfg::default());
            assert_eq!(alloc::format!("{:?}", $fp::default().config()), want);
            assert_eq!(alloc::format!("{:?}", $stream::default().config()), want);
        }

        #[test]
        fn zero_settings_are_clamped_to_what_still_gives_hashes() {
            let cfg = $cfg {
                target_zone_t: 0,
                fan_out: 0,
                peaks_per_sec: 0,
                max_pending_anchors: Some(0),
                ..$cfg::default()
            };
            let mut fp = $fp::new(cfg.clone());
            assert_eq!(fp.config().target_zone_t, MIN_ZONE_T);
            assert_eq!(fp.config().fan_out, 1);
            assert_eq!(fp.config().peaks_per_sec, 1);
            // A limit of 0 that got through would never be met.
            let mut s = $stream::new(cfg);
            assert_eq!(s.config().target_zone_t, MIN_ZONE_T);
            assert_eq!(s.config().max_pending_anchors, Some(1));
            let samples = synthetic_audio(0xCAFE, 8_000 * 4);
            let _ = s.push(&samples).unwrap();
            let _ = fp.extract(&samples, SampleRate::HZ_8000).unwrap();

            // The smallest zone has room for targets when there are peaks.
            let dense = $cfg {
                target_zone_t: 0,
                peaks_per_sec: 500,
                ..$cfg::default()
            };
            let clicks = crate::classical::testing::clicks(128, 200);
            let hashes = $fp::new(dense)
                .extract(&clicks, SampleRate::HZ_8000)
                .unwrap()
                .hashes;
            assert!(!hashes.is_empty());
        }

        #[test]
        fn streaming_reset_clears_all_state() {
            let mut s = $stream::default();
            // Push audio to build up state.
            let samples = synthetic_audio(0xFEED, 8_000 * 4);
            let before = s.push(&samples).unwrap();
            assert!(!before.is_empty(), "should produce hashes");

            s.reset();
            assert!(s.push(&[]).unwrap().is_empty(), "reset should clear state");
            // Fresh push of same audio should produce identical hashes.
            let after_reset = s.push(&samples).unwrap();
            assert!(!after_reset.is_empty());
            assert_eq!(
                before, after_reset,
                "reset+replay must produce identical hashes"
            );
        }

        #[test]
        fn callbacks_receive_what_push_and_flush_return() {
            let samples = synthetic_audio(0xABCD, 8_000 * 5);
            let mut a = $stream::default();
            let mut b = $stream::default();

            let pushed = a.push(&samples).unwrap();
            let mut seen = Vec::new();
            let n = b.push_with(&samples, |t, h| seen.push((t, *h))).unwrap();
            assert!(n > 0);
            assert_eq!(n, pushed.len());
            assert_eq!(seen, pushed);

            let flushed = a.flush().unwrap();
            seen.clear();
            let n = b.flush_with(|t, h| seen.push((t, *h))).unwrap();
            assert!(n > 0);
            assert_eq!(n, flushed.len());
            assert_eq!(seen, flushed);
        }

        #[test]
        fn input_larger_than_max_is_rejected() {
            let cfg = $cfg {
                max_input_samples: Some(1_000),
                ..$cfg::default()
            };
            let mut fp = $fp::new(cfg);
            let samples = vec![0.0_f32; 2_000];

            let err = fp.extract(&samples, SampleRate::HZ_8000).unwrap_err();
            match err {
                AfpError::InputTooLarge { limit, provided } => {
                    assert_eq!(limit, 1_000);
                    assert_eq!(provided, 2_000);
                }
                other => panic!("expected InputTooLarge, got {other:?}"),
            }
        }

        /// `flush` loses hashes when the clip does not end on a whole second;
        /// `flush_complete` gives all that the offline extractor finds.
        #[test]
        fn flush_complete_restores_what_flush_loses_at_18000_samples() {
            let samples = synthetic_audio(0xF01, 18_000);
            let offline = $fp::default()
                .extract(&samples, SampleRate::HZ_8000)
                .unwrap()
                .hashes;

            let mut s = $stream::default();
            let mut online: Vec<_> = frames(s.push(&samples)).collect();
            online.extend(frames(s.flush()));
            assert!(online.len() < offline.len());

            s.reset();
            let mut online: Vec<_> = frames(s.push(&samples)).collect();
            online.extend(frames(s.flush_complete()));
            assert_eq!(sorted(offline), sorted(online));
        }

        #[test]
        fn extreme_config_is_clamped_within_safe_bounds() {
            let cfg = $cfg {
                fan_out: u16::MAX,
                target_zone_t: u16::MAX,
                peaks_per_sec: u16::MAX,
                ..$cfg::default()
            };
            let fp = $fp::new(cfg);
            assert_eq!(fp.config().fan_out, 64);
            assert_eq!(fp.config().target_zone_t, 512);
            assert_eq!(fp.config().peaks_per_sec, 500);
        }

        #[test]
        fn clamped_config_still_produces_valid_hashes() {
            let cfg = $cfg {
                fan_out: u16::MAX,
                target_zone_t: u16::MAX,
                peaks_per_sec: u16::MAX,
                ..$cfg::default()
            };
            let mut fp = $fp::new(cfg);
            let samples = synthetic_audio(0xCAFE, 8_000 * 3);

            let fpr = fp.extract(&samples, SampleRate::HZ_8000).unwrap();
            assert!(!fpr.hashes.is_empty());
        }

        #[test]
        fn streaming_extreme_config_is_clamped_within_safe_bounds() {
            let cfg = $cfg {
                fan_out: u16::MAX,
                target_zone_t: u16::MAX,
                peaks_per_sec: u16::MAX,
                ..$cfg::default()
            };
            let s = $stream::new(cfg);
            assert_eq!(s.config().fan_out, 64);
            assert_eq!(s.config().target_zone_t, 512);
            assert_eq!(s.config().peaks_per_sec, 500);
        }

        #[test]
        fn none_disables_max_input_check() {
            let cfg = $cfg {
                max_input_samples: None,
                ..$cfg::default()
            };
            let mut fp = $fp::new(cfg);
            // 16_000 samples (2 s) is above default limit but None passes.
            let samples = vec![0.0_f32; 16_000];

            fp.extract(&samples, SampleRate::HZ_8000).unwrap();
        }

        #[test]
        fn max_hashes_enforced_rejects_too_many() {
            let cfg = $cfg {
                max_hashes: Some(10),
                ..$cfg::default()
            };
            let mut fp = $fp::new(cfg);
            let samples = synthetic_audio(0xCAFE, 8_000 * 5);

            let err = fp.extract(&samples, SampleRate::HZ_8000).unwrap_err();
            assert!(matches!(err, AfpError::InputTooLarge { .. }));
        }

        #[test]
        fn max_pending_anchors_evicts_oldest() {
            let samples = synthetic_audio(0xCAFE, 8_000 * 20);
            let mut free = $stream::default();
            let _ = free.push(&samples).unwrap();
            let waiting = |s: &$stream| -> Vec<(u32, u16)> {
                let anchors = s.core.pending_anchors.iter();
                anchors.map(|a| (a.peak.t_frame, a.peak.f_bin)).collect()
            };
            let all = waiting(&free);
            assert!(all.len() > 8, "{} anchors wait", all.len());

            let mut capped = $stream::new($cfg {
                max_pending_anchors: Some(5),
                ..$cfg::default()
            });
            let _ = capped.push(&samples).unwrap();
            assert_eq!(waiting(&capped), all[all.len() - 5..]);
        }

        /// A cap drops the same anchors however the audio is cut into pushes,
        /// also when seconds without peaks lie between the others.
        #[test]
        fn a_cap_does_not_depend_on_the_size_of_a_push() {
            for seed in 1..=12 {
                let mut samples = synthetic_audio(seed, 8_000 * 14);
                for (i, sample) in samples.iter_mut().enumerate() {
                    if (i / 6_500 + seed as usize) % 3 == 0 {
                        *sample = 0.0;
                    }
                }
                let cfg = $cfg {
                    max_pending_anchors: Some(25),
                    ..$cfg::default()
                };
                let run = |chunk| {
                    let mut s = $stream::new(cfg.clone());
                    let mut out = Vec::new();
                    for chunk in samples.chunks(chunk) {
                        out.extend(s.push(chunk).unwrap());
                    }
                    out.extend(s.flush_complete().unwrap());
                    out
                };
                let small = run(800);
                assert!(!small.is_empty());
                assert_eq!(small, run(samples.len()), "seed {seed}");
            }
        }

        /// Every cell of a click ties with its neighbours. Which ones are kept
        /// must not depend on whether the audio comes at once or in pieces.
        ///
        /// The frame count is a multiple of 8: the last few cells of a
        /// spectrogram of another length go through a `log2` that can round
        /// differently, which only the offline extractor knows to do.
        #[test]
        fn streaming_equals_offline_when_everything_ties() {
            let mut total = 0;
            for period in [64, 100, 128, 160, 200, 256, 333, 512, 1_000, 4_000] {
                for peaks_per_sec in [30, 7, 200] {
                    let samples = crate::classical::testing::clicks(period, 240);
                    let cfg = $cfg {
                        peaks_per_sec,
                        ..$cfg::default()
                    };
                    let mut fp = $fp::new(cfg.clone());
                    let offline = fp.extract(&samples, SampleRate::HZ_8000).unwrap().hashes;
                    total += offline.len();
                    for chunk in [700, samples.len()] {
                        let mut s = $stream::new(cfg.clone());
                        let mut online = Vec::new();
                        for chunk in samples.chunks(chunk) {
                            online.extend(frames(s.push(chunk)));
                        }
                        online.extend(frames(s.flush_complete()));
                        assert!(
                            sorted(online) == sorted(offline.clone()),
                            "clicks every {period}, {peaks_per_sec} peaks, pushes of {chunk}"
                        );
                    }
                }
            }
            assert!(total > 10_000, "only {total} hashes compared");
        }

        /// A stream that has run for months finds what a new one finds. The
        /// seconds used to be counted in `f32`, which ran out of digits.
        #[test]
        fn months_into_a_stream_the_hashes_are_the_same() {
            use crate::dsp::peaks::Peak;
            let samples = synthetic_audio(0x10E6, 8_000 * 12);
            let peaks = $fp::default()
                .extract_peaks(&samples, SampleRate::HZ_8000)
                .unwrap();
            let run = |start: u32| -> Vec<_> {
                let mut s = $stream::default();
                s.core.scan.skip_rows(start);
                let mut online: Vec<_> = frames(s.push(&samples)).collect();
                online.extend(frames(s.flush_complete()));
                online.into_iter().map(|hash| hash.hash).collect()
            };
            let young = run(0);
            assert!(young.len() > 100);
            // A multiple of 125 frames is a whole number of seconds.
            for start in [20_000_000, 2_147_480_000, 4_294_960_000] {
                assert_eq!(run(start - start % 125), young, "from frame {start}");
            }
            // Peaks carry their frame numbers into the offline builder.
            let late: Vec<Peak> = peaks
                .iter()
                .map(|&peak| Peak {
                    t_frame: peak.t_frame + 4_294_960_000,
                    ..peak
                })
                .collect();
            let fp = $fp::default();
            let hashes = |peaks: &[Peak]| -> Vec<u32> {
                let hashes = fp.fingerprint_peaks(peaks).unwrap().hashes;
                hashes.iter().map(|hash| hash.hash).collect()
            };
            assert_eq!(hashes(&late), hashes(&peaks));
        }

        /// No hash comes later than `latency_ms` after the first sample of its
        /// anchor's frame, and the bound is not a loose one.
        #[test]
        fn hashes_come_within_the_promised_latency() {
            let mut worst = 0;
            for seed in 1..=4 {
                let samples = synthetic_audio(seed, 8_000 * 30);
                let mut s = $stream::default();
                for (i, chunk) in samples.chunks(HOP).enumerate() {
                    let now = ((i + 1) * HOP) as u64 * 1_000 / u64::from(SR);
                    s.push_with(chunk, |at, _| worst = worst.max(now - at.0))
                        .unwrap();
                }
            }
            let promised = u64::from($stream::default().latency_ms());
            assert!(worst <= promised, "{worst} ms, promised {promised}");
            assert!(worst + 150 >= promised, "{worst} ms, promised {promised}");
        }

        /// Code that is generic over the trait gets the complete output too.
        #[test]
        fn the_trait_offers_a_complete_flush() {
            fn run<S: StreamingFingerprinter>(mut s: S, samples: &[f32]) -> (usize, usize) {
                let pushed = s.push(samples).unwrap().len();
                let flushed = s.flush_complete().unwrap().len();
                let _ = s.push(samples).unwrap();
                let called = s.flush_complete_with(|_, _| {}).unwrap();
                (pushed + flushed, called)
            }
            let samples = synthetic_audio(0xF01, 18_000);
            let mut fp = $fp::default();
            let offline = fp.extract(&samples, SampleRate::HZ_8000).unwrap().hashes;
            let (all, called) = run($stream::default(), &samples);
            assert_eq!(all, offline.len());
            assert!(called > 0);
        }

        /// Power that overflows makes every cell tie, and every recording
        /// alike.
        #[test]
        fn samples_too_large_to_transform_are_not_fingerprinted() {
            let huge: Vec<f32> = synthetic_audio(5, 8_000 * 3)
                .iter()
                .map(|s| s * 1e30)
                .collect();
            let first = huge.iter().position(|s| s.abs() > 1e16).unwrap();
            let err = $fp::default()
                .extract(&huge, SampleRate::HZ_8000)
                .unwrap_err();
            assert!(matches!(err, AfpError::SampleOutOfRange { index } if index == first));
            let err = $stream::default().push_strict(&huge).unwrap_err();
            assert!(matches!(err, AfpError::SampleOutOfRange { index } if index == first));
            let mut s = $stream::default();
            assert!(s.push(&huge).unwrap().is_empty());
            assert!(s.flush_complete().unwrap().is_empty());

            // The largest that are taken give ordinary fingerprints.
            let loud = |seed| -> Vec<_> {
                let samples: Vec<f32> = synthetic_audio(seed, 8_000 * 3)
                    .iter()
                    .map(|s| s * 1.1e16)
                    .collect();
                let mut fp = $fp::default();
                fp.extract(&samples, SampleRate::HZ_8000).unwrap().hashes
            };
            assert!(!loud(5).is_empty());
            assert_ne!(loud(5), loud(6));
        }

        #[test]
        fn max_push_samples_truncates_hostile_chunk() {
            let cfg = $cfg {
                max_push_samples: Some(512),
                ..$cfg::default()
            };
            // Only the first 512 samples of each push are kept.
            let samples = synthetic_audio(0xBEEF, 8_000 * 10);
            let run = |mut s: $stream, take: usize| {
                let mut out = Vec::new();
                for chunk in samples.chunks(700) {
                    out.extend(s.push(&chunk[..take.min(chunk.len())]).unwrap());
                }
                out.extend(s.flush_complete().unwrap());
                out
            };
            let truncated = run($stream::new(cfg), 700);
            assert!(!truncated.is_empty());
            assert_eq!(truncated, run($stream::default(), 512));
        }

        #[test]
        fn extract_with_progress_is_called_and_monotonic() {
            let mut fp = $fp::default();
            let samples = synthetic_audio(0xCAFE, 8_000 * 5);

            let mut values: Vec<f32> = Vec::new();
            let result =
                fp.extract_with_progress(&samples, SampleRate::HZ_8000, |v| values.push(v));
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
            let samples = synthetic_audio(0xDEAD, 8_000 * 4);

            let mut fp1 = $fp::default();
            let result1 = fp1.extract(&samples, SampleRate::HZ_8000).unwrap();

            let mut fp2 = $fp::default();
            let result2 = fp2
                .extract_with_progress(&samples, SampleRate::HZ_8000, |_| {})
                .unwrap();

            assert_eq!(result1.hashes, result2.hashes);
            assert_eq!(result1.frames_per_sec, result2.frames_per_sec);
        }

        #[test]
        fn extract_with_progress_short_audio_still_reports_0_and_1() {
            let mut fp = $fp::default();
            let samples = synthetic_audio(0xFACE, 8_000 * 2);

            let mut values: Vec<f32> = Vec::new();
            let _ = fp.extract_with_progress(&samples, SampleRate::HZ_8000, |v| values.push(v));
            assert_eq!(values[0], 0.0);
            assert_eq!(*values.last().unwrap(), 1.0);
        }
    };
}
pub(crate) use landmark_shared_tests;
