//! Speed and tempo changes, and tracks that must not match, on real audio.
//!
//! A 10 s clip of every catalog track is played as it is, 2 % and 5 % slower
//! and faster (the pitch moves along, as on a record), and with the tempo
//! changed by as much while the pitch stays. Each clip is matched against all
//! 17 full tracks with the default settings:
//!
//! - against its own track, to count how many are found, and at the right
//!   place. The counts are pinned to what the matchers do today, low ones
//!   included. If a change moves one, in either direction, update it on
//!   purpose.
//! - against the 16 others: 2 448 pairs per matcher, none of which may match.
//!   They come from 17 recordings, so they are not that many independent
//!   trials.
//!
//! The variants are made here, so no audio files are needed for them. Tables:
//!
//! ```bash
//! cargo test --features all-codecs --test speed -- --nocapture --test-threads 1
//! ```
#![cfg(all(
    feature = "std-wav",
    feature = "std-mp3",
    feature = "std-flac",
    feature = "std-ogg"
))]

mod common;

use std::sync::OnceLock;

use audiofp::classical::{
    Haitsma, HaitsmaFingerprint, Panako, PanakoFingerprint, Wang, WangFingerprint,
};
use audiofp::dsp::resample::SincResampler;
use audiofp::io::decode_to_mono;
use audiofp::matching::{
    HaitsmaMatchConfig, HaitsmaMatcher, Matcher, PanakoMatchConfig, PanakoMatcher, WangMatchConfig,
    WangMatcher,
};
use audiofp::{Fingerprinter, SampleRate};
use common::catalog::{CATALOG, NUM_TRACKS};
use common::degrade::{change_speed, change_tempo};

/// What was done to a clip. The number is how many times as fast it plays.
#[derive(Clone, Copy, Debug)]
enum Change {
    /// Pitch and tempo together.
    Speed(f64),
    /// Tempo only.
    Tempo(f64),
}
use Change::{Speed, Tempo};

const CHANGES: [Change; 9] = [
    Speed(1.0),
    Speed(0.98),
    Speed(1.02),
    Speed(0.95),
    Speed(1.05),
    Tempo(0.98),
    Tempo(1.02),
    Tempo(0.95),
    Tempo(1.05),
];

struct Prints {
    wang: WangFingerprint,
    panako: PanakoFingerprint,
    haitsma: HaitsmaFingerprint,
}

struct Track {
    full: Prints,
    /// Where in the track the clip starts.
    clip_start_ms: i64,
    /// The clip, once per entry of [`CHANGES`].
    clips: Vec<Prints>,
}

/// Fingerprint `samples` with `change` applied.
fn prints(samples: &[f32], sr: u32, change: Change) -> Prints {
    let (at_8k, at_5k) = match change {
        Speed(speed) => (
            change_speed(samples, sr, speed, 8_000),
            change_speed(samples, sr, speed, 5_000),
        ),
        Tempo(tempo) => {
            let at_16k = SincResampler::new(sr, 16_000).process(samples);
            let changed = change_tempo(&at_16k, 16_000, tempo);
            (
                SincResampler::new(16_000, 8_000).process(&changed),
                SincResampler::new(16_000, 5_000).process(&changed),
            )
        }
    };
    Prints {
        wang: Wang::default()
            .extract(&at_8k, SampleRate::HZ_8000)
            .unwrap(),
        panako: Panako::default()
            .extract(&at_8k, SampleRate::HZ_8000)
            .unwrap(),
        haitsma: Haitsma::default()
            .extract(&at_5k, SampleRate::HZ_5000)
            .unwrap(),
    }
}

fn track(number: usize) -> Track {
    let (_, path) = CATALOG.iter().find(|(t, _)| *t == number).unwrap();
    let (samples, sr) = decode_to_mono(path).unwrap_or_else(|e| panic!("decode {path}: {e}"));
    let ms = |ms: usize| ms * sr as usize / 1_000;
    // The two shortest files, 6 and 8 s, are used whole. The start of the
    // others is not a whole number of frames, as in real use.
    let (clip_start_ms, clip) = if samples.len() < ms(11_000) {
        (0, &samples[..])
    } else {
        (533, &samples[ms(533)..ms(10_533)])
    };
    Track {
        full: prints(&samples, sr, Speed(1.0)),
        clip_start_ms,
        clips: CHANGES.map(|change| prints(clip, sr, change)).into(),
    }
}

/// All tracks, built once for the tests of this file.
fn tracks() -> &'static [Track] {
    static TRACKS: OnceLock<Vec<Track>> = OnceLock::new();
    TRACKS.get_or_init(|| {
        std::thread::scope(|scope| {
            let all: Vec<_> = (0..NUM_TRACKS)
                .map(|number| scope.spawn(move || track(number)))
                .collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        })
    })
}

/// How many clips `matcher` finds in their own track, per entry of
/// [`CHANGES`]. A match more than 0.6 s from where the clip was cut does not
/// count: music repeats, and 5 % of 10 s is 0.5 s.
fn found<M: Matcher>(matcher: &M, print: fn(&Prints) -> &M::Fingerprint) -> [usize; 9] {
    let mut found = [0; 9];
    for track in tracks() {
        for ((clip, change), found) in track.clips.iter().zip(CHANGES).zip(&mut found) {
            let result = matcher.match_one(print(clip), print(&track.full));
            if !result.is_match || (result.offset.ms - track.clip_start_ms).abs() > 600 {
                continue;
            }
            *found += 1;
            // Panako also reports the tempo; the others always say 1.
            if result.time_scale != 1.0 {
                let (Speed(rate) | Tempo(rate)) = change;
                assert!(
                    (f64::from(result.time_scale) * rate - 1.0).abs() < 0.004,
                    "{change:?}: reported a time scale of {}",
                    result.time_scale,
                );
            }
        }
    }
    for (change, found) in CHANGES.iter().zip(found) {
        println!("{change:?}: {found} of {NUM_TRACKS} found");
    }
    found
}

/// No clip may match a track it was not cut from. `loose` is a matcher that
/// accepts everything, to show how close the closest pair came.
fn assert_others_rejected<M: Matcher>(
    matcher: &M,
    loose: &M,
    print: fn(&Prints) -> &M::Fingerprint,
) {
    let (mut pairs, mut closest) = (0, (0.0, 0, 0, CHANGES[0]));
    for (from, track) in tracks().iter().enumerate() {
        for (other, reference) in tracks().iter().enumerate().filter(|&(t, _)| t != from) {
            for (clip, change) in track.clips.iter().zip(CHANGES) {
                let result = matcher.match_one(print(clip), print(&reference.full));
                assert!(
                    !result.is_match,
                    "{change:?}: a clip of track {from} matches track {other}: {result:?}",
                );
                let score = loose.match_one(print(clip), print(&reference.full)).score;
                if score > closest.0 {
                    closest = (score, from, other, change);
                }
                pairs += 1;
            }
        }
    }
    assert_eq!(pairs, 17 * 16 * 9);
    println!(
        "{pairs} pairs of different tracks, none matches; closest (score, clip of, track, change): {closest:?}"
    );
}

const PINNED: &str = "the number of clips found changed; if that was intended, update it";

/// Wang has no tempo model. A change of 2 % moves the ends of a 10 s clip by
/// 0.1 s, so part of it still lines up, unless the pitch moves as well.
#[test]
fn wang_finds_small_changes_of_tempo_only() {
    let matcher = WangMatcher::new(WangMatchConfig::default());
    let found = found(&matcher, |p| &p.wang);
    assert_eq!(found, [17, 0, 0, 0, 0, 17, 17, 1, 1], "{PINNED}");
}

/// Panako's hash is made of ratios, of frequencies and of times, which neither
/// kind of change alters.
#[test]
fn panako_finds_every_clip() {
    let matcher = PanakoMatcher::new(PanakoMatchConfig::default());
    let found = found(&matcher, |p| &p.panako);
    assert_eq!(found, [17; 9], "{PINNED}");
}

/// Haitsma has no tempo model but stands a change of 2 %. Its bands are a
/// semitone wide and laid so that notes tuned to A440 have about as much room
/// above as below.
#[test]
fn haitsma_finds_small_changes() {
    let matcher = HaitsmaMatcher::new(HaitsmaMatchConfig::default());
    let found = found(&matcher, |p| &p.haitsma);
    assert_eq!(found, [17, 11, 9, 0, 0, 17, 17, 9, 9], "{PINNED}");
}

#[test]
fn wang_rejects_other_tracks_at_any_speed() {
    let loose = WangMatchConfig::default()
        .with_min_votes(1)
        .with_min_score(0.0)
        .with_min_prominence(0.0);
    let matcher = WangMatcher::new(WangMatchConfig::default());
    assert_others_rejected(&matcher, &WangMatcher::new(loose), |p| &p.wang);
}

#[test]
fn panako_rejects_other_tracks_at_any_speed() {
    let loose = PanakoMatchConfig::default()
        .with_min_votes(1)
        .with_min_score(0.0)
        .with_min_prominence(0.0);
    let matcher = PanakoMatcher::new(PanakoMatchConfig::default());
    assert_others_rejected(&matcher, &PanakoMatcher::new(loose), |p| &p.panako);
}

#[test]
fn haitsma_rejects_other_tracks_at_any_speed() {
    let loose = HaitsmaMatchConfig::default().with_max_ber(1.0);
    let matcher = HaitsmaMatcher::new(HaitsmaMatchConfig::default());
    assert_others_rejected(&matcher, &HaitsmaMatcher::new(loose), |p| &p.haitsma);
}

/// The two ways to change a clip do what they say, on a 440 Hz tone.
#[test]
fn speed_moves_the_pitch_and_tempo_does_not() {
    let tone: Vec<f32> = (0..32_000)
        .map(|i| (i as f32 * 440.0 / 16_000.0 * std::f32::consts::TAU).sin())
        .collect();
    let seconds_and_pitch = |samples: &[f32]| {
        let seconds = samples.len() as f64 / 16_000.0;
        let rises = samples.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0);
        (seconds, rises.count() as f64 / seconds)
    };
    for rate in [0.95, 0.98, 1.02, 1.05] {
        let (seconds, pitch) = seconds_and_pitch(&change_speed(&tone, 16_000, rate, 16_000));
        assert!((seconds * rate - 2.0).abs() < 0.01, "{rate}: {seconds} s");
        assert!((pitch / rate - 440.0).abs() < 2.0, "{rate}: {pitch} Hz");

        // The last piece that does not fill up is dropped, up to 0.1 s.
        let (seconds, pitch) = seconds_and_pitch(&change_tempo(&tone, 16_000, rate));
        assert!((seconds * rate - 1.95).abs() < 0.06, "{rate}: {seconds} s");
        assert!((pitch - 440.0).abs() < 2.0, "{rate}: {pitch} Hz");
    }
}
