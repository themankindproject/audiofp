#![no_main]

//! Fuzz the matching layer with structurally-malformed fingerprints.
//!
//! `WangHash` / `PanakoHash` / `HaitsmaFingerprint` have public fields and
//! derive `bytemuck::Pod`, so any bit pattern is constructible in safe
//! Rust and reachable verbatim from `from_bytes`
//! (mmap / flat-file / FFI persistence). In particular `PanakoHash`
//! documents `t_anchor < t_c`, but nothing enforces it — an
//! unguarded `t_c - t_anchor` used to panic under overflow checks and
//! silently wrap in release.
//!
//! The contract this target pins: **no input may panic or abort** the
//! matchers or the 1:N indexes, whatever the settings. Degenerate inputs may
//! legitimately return `MatchResult::NONE` or a bogus-but-total score; they must
//! not crash. An index must also agree with itself: the best of its matches is
//! the one `query` returns, and a removed reference is not found.
//!
//! Hashes and times of 32 random bits never meet, so most of them are cut down
//! to a few values, and the references are made of pieces of the query.

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;

use audiofp::classical::{
    HaitsmaFingerprint, PanakoFingerprint, PanakoHash, WangFingerprint, WangHash,
};
use audiofp::matching::{
    HaitsmaIndex, HaitsmaMatchConfig, HaitsmaMatcher, MatchResult, Matcher, PanakoIndex,
    PanakoMatchConfig, PanakoMatcher, WangIndex, WangMatchConfig, WangMatcher,
};

#[derive(Arbitrary, Debug)]
struct Input {
    /// Bits kept of each hash and of each time: see [`keep`].
    hash_bits: u8,
    time_bits: u8,
    /// What is added to every time: that of a live stream.
    late: u8,
    rate: u8,
    limits: [u8; 8],
    /// Where the pieces of the query that make up the references are cut.
    cuts: [u8; 4],
    words: Vec<u32>,
}

/// The low bits of `word`: six or more, and all of them for one `bits` in 8.
fn keep(word: u32, bits: u8) -> u32 {
    match bits % 8 {
        0 => word,
        n => word & ((1 << (4 + 2 * n)) - 1),
    }
}

/// A limit for a score, a rate or a ratio, sensible or not.
fn limit(code: u8) -> f32 {
    match code % 16 {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        3 => f32::MAX,
        4 => -1.0,
        5..=9 => 0.0,
        n => f32::from(n - 9) * 0.1,
    }
}

fn count(code: u8) -> u32 {
    match code % 8 {
        0 => u32::MAX,
        1 => 1 << 20,
        2..=5 => u32::from(code % 8) - 2,
        _ => u32::from(code),
    }
}

/// Pieces of `all`, from each of the `cuts` on, and all of it.
fn references<T: Clone>(all: &[T], cuts: [u8; 4]) -> Vec<Vec<T>> {
    let start = |cut: u8| all.len() * usize::from(cut) / 256;
    let mut refs: Vec<Vec<T>> = cuts.iter().map(|&cut| all[start(cut)..].to_vec()).collect();
    refs.push(all.to_vec());
    refs
}

/// `best` and `ranked` come from one index and one query.
fn check(best: Option<(usize, MatchResult)>, ranked: &[(usize, MatchResult)]) {
    assert_eq!(best.map(|(id, _)| id), ranked.first().map(|(id, _)| *id));
    assert!(
        ranked
            .iter()
            .all(|(_, r)| r.is_match && (0.0..=1.0).contains(&r.score))
    );
    assert!(ranked.is_sorted_by(|(_, a), (_, b)| a.score >= b.score));
}

fuzz_target!(|data: &[u8]| {
    let Ok(input) = Unstructured::new(data).arbitrary::<Input>() else {
        return;
    };
    // The matchers must soft-fail on rates that are not finite, not positive or
    // not the same.
    let rate = |expected: f32| match input.rate % 16 {
        1 => 0.0,
        2 => f32::NAN,
        3 => -expected,
        4 => f32::MIN_POSITIVE,
        _ => expected,
    };
    let late = [0, 0, 0, 1 << 24, u32::MAX - 70_000][usize::from(input.late % 5)];
    let time = |word: u32| keep(word, input.time_bits).saturating_add(late);
    let hash = |word: u32| keep(word, input.hash_bits);
    let [a, b, c, d, e, f, g, h] = input.limits;

    // Wang.
    let hashes: Vec<WangHash> = (input.words.chunks_exact(2))
        .map(|w| WangHash {
            hash: hash(w[0]),
            t_anchor: time(w[1]),
        })
        .collect();
    let fingerprint = |hashes| WangFingerprint {
        hashes,
        frames_per_sec: rate(62.5),
    };
    let refs: Vec<_> = references(&hashes, input.cuts)
        .into_iter()
        .map(fingerprint)
        .collect();
    let query = fingerprint(hashes);
    let cfg = WangMatchConfig::default()
        .with_offset_tolerance_frames(count(a))
        .with_min_votes(count(b))
        .with_min_score(limit(c))
        .with_min_prominence(limit(d))
        .with_max_postings_per_hash(count(e))
        .with_min_moments(count(f));
    for cfg in [WangMatchConfig::default(), cfg] {
        let matcher = WangMatcher::new(cfg.clone());
        for r in &refs {
            let found = matcher.match_one(&query, r);
            let _ = matcher.calibrated_score(&found);
            let _ = matcher.match_one(r, &query);
        }
        let _ = audiofp::matching::match_ranked(&matcher, &query, &refs);
        let _ = audiofp::matching::match_best(&matcher, &query, &refs);
        let mut index = WangIndex::build(&refs, cfg.max_postings_per_hash);
        check(
            index.query(&query, &cfg),
            &index.query_top_k(&query, &cfg, 9),
        );
        let id = index.insert(&query, cfg.max_postings_per_hash);
        assert!(index.remove(id) && index.remove(1));
        let left = index.query_top_k(&query, &cfg, 9);
        assert!(left.iter().all(|(found, _)| *found != id && *found != 1));
    }

    // Panako.
    let hashes: Vec<PanakoHash> = (input.words.chunks_exact(3))
        .map(|w| PanakoHash {
            hash: hash(w[0]),
            t_anchor: time(w[1]),
            // Mostly a little later, and now and then anywhere.
            t_c: if w[2] % 8 == 0 {
                w[2]
            } else {
                time(w[1]).saturating_add(w[2] % 200)
            },
        })
        .collect();
    let fingerprint = |hashes| PanakoFingerprint {
        hashes,
        frames_per_sec: rate(62.5),
    };
    let refs: Vec<_> = references(&hashes, input.cuts)
        .into_iter()
        .map(fingerprint)
        .collect();
    let query = fingerprint(hashes);
    let cfg = PanakoMatchConfig::default()
        .with_offset_tolerance_frames(count(a))
        .with_min_votes(count(b))
        .with_min_score(limit(c))
        .with_min_prominence(limit(d))
        .with_max_postings_per_hash(count(e))
        .with_min_moments(count(f))
        .with_scale_bins(count(g))
        .with_scale_min(limit(h))
        .with_scale_max(limit(h) + limit(g));
    for cfg in [PanakoMatchConfig::default(), cfg] {
        let matcher = PanakoMatcher::new(cfg.clone());
        for r in &refs {
            let found = matcher.match_one(&query, r);
            let _ = matcher.calibrated_score(&found);
            let _ = matcher.match_one(r, &query);
        }
        let mut index = PanakoIndex::build(&refs, cfg.max_postings_per_hash);
        check(
            index.query(&query, &cfg),
            &index.query_top_k(&query, &cfg, 9),
        );
        let id = index.insert(&query, cfg.max_postings_per_hash);
        assert!(index.remove(id) && index.remove(1));
        let left = index.query_top_k(&query, &cfg, 9);
        assert!(left.iter().all(|(found, _)| *found != id && *found != 1));
    }
    // A malformed fingerprint survives serialization, or fails cleanly.
    let _ = PanakoFingerprint::from_bytes(&query.to_bytes());

    // Haitsma. Repeated twice, a few words are enough for the lookup table.
    let mut frames: Vec<u32> = input.words.iter().map(|&w| hash(w)).collect();
    frames.extend_from_within(..);
    let fingerprint = |frames| HaitsmaFingerprint {
        frames,
        frames_per_sec: rate(78.125),
    };
    let refs: Vec<_> = references(&frames, input.cuts)
        .into_iter()
        .map(fingerprint)
        .collect();
    let query = fingerprint(frames);
    let cfg = HaitsmaMatchConfig::default()
        .with_max_ber(limit(c))
        .with_min_significance(limit(d))
        .with_min_overlap_frames(count(a))
        .with_use_lut(b % 2 == 0)
        .with_probe_bit_flips(if input.words.len() < 200 { e % 4 } else { 0 });
    for cfg in [HaitsmaMatchConfig::default(), cfg] {
        let matcher = HaitsmaMatcher::new(cfg.clone());
        for r in &refs {
            let found = matcher.match_one(&query, r);
            let _ = matcher.calibrated_score(&found);
            let _ = matcher.match_one(r, &query);
        }
        let mut index = HaitsmaIndex::build(&refs, count(f));
        check(
            index.query(&query, &cfg),
            &index.query_top_k(&query, &cfg, 9),
        );
        let id = index.insert(&query, count(f));
        assert!(index.remove(id) && index.remove(1));
        let left = index.query_top_k(&query, &cfg, 9);
        assert!(left.iter().all(|(found, _)| *found != id && *found != 1));
    }
});
