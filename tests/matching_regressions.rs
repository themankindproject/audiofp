//! Audit regressions for matching correctness (F02–F05, F25).

use audiofp::classical::{
    HaitsmaFingerprint, PanakoFingerprint, PanakoHash, WangFingerprint, WangHash,
};
use audiofp::matching::{
    HaitsmaIndex, HaitsmaMatchConfig, Matcher, PanakoIndex, PanakoMatchConfig, PanakoMatcher,
    WangIndex, WangMatchConfig, WangMatcher, match_ranked, match_result_compare_desc,
};

fn wang_fp(anchors: &[(u32, u32)]) -> WangFingerprint {
    WangFingerprint {
        hashes: anchors
            .iter()
            .map(|&(hash, t)| WangHash { hash, t_anchor: t })
            .collect(),
        frames_per_sec: 62.5,
    }
}

#[test]
fn f02_wang_repeated_excerpt_matches_first_connected_plateau() {
    let q = wang_fp(&(0..8).map(|i| (i, i * 10)).collect::<Vec<_>>());
    let mut r = q.clone();
    r.hashes.extend(q.hashes.iter().map(|h| WangHash {
        hash: h.hash,
        t_anchor: h.t_anchor + 1000,
    }));

    let matcher = WangMatcher::default();
    let direct = matcher.match_one(&q, &r);
    assert!(direct.is_match, "direct matcher must find repeated excerpt");
    assert_eq!(direct.votes, 8);
    assert_eq!(
        direct.offset.frames, 0,
        "first connected plateau wins on ties"
    );

    let indexed = WangIndex::build(&[r], 100)
        .query(&q, &WangMatchConfig::default())
        .map(|(_, m)| m);
    assert_eq!(indexed, Some(direct));
}

#[test]
fn f03_wang_index_jitter_between_occupied_bins() {
    let q = wang_fp(&(0..6).map(|i| (i, 100 + i * 100)).collect::<Vec<_>>());
    let r = WangFingerprint {
        hashes: q
            .hashes
            .iter()
            .enumerate()
            .map(|(i, h)| WangHash {
                hash: h.hash,
                t_anchor: h.t_anchor + if i < 3 { 0 } else { 2 },
            })
            .collect(),
        frames_per_sec: 62.5,
    };

    let matcher = WangMatcher::default();
    let direct = matcher.match_one(&q, &r);
    assert!(direct.is_match, "direct matcher must consolidate jitter");
    assert_eq!(direct.votes, 6);
    assert_eq!(direct.offset.frames, 1);

    let indexed = WangIndex::build(&[r], 100)
        .query(&q, &WangMatchConfig::default())
        .map(|(_, m)| m);
    assert_eq!(indexed, Some(direct));
}

#[test]
fn f04_panako_adjacent_scale_neighbors_not_skipped() {
    let mut q = PanakoFingerprint {
        hashes: Vec::new(),
        frames_per_sec: 62.5,
    };
    let mut r = q.clone();
    // (reference anchor, reference span, how many). The first and the last
    // agree on the anchor and are one scale bin apart; the two between them
    // are 100 frames away.
    let shapes = [
        (125u32, 125u32, 3usize),
        (225, 125, 1),
        (225, 225, 1),
        (125, 225, 3),
    ];
    for (ra, span, n) in shapes {
        for _ in 0..n {
            let hash = q.hashes.len() as u32;
            q.hashes.push(PanakoHash {
                hash,
                t_anchor: 100,
                t_c: 200,
            });
            r.hashes.push(PanakoHash {
                hash,
                t_anchor: ra,
                t_c: ra + span,
            });
        }
    }

    let cfg = PanakoMatchConfig::default()
        .with_scale_min(1.0)
        .with_scale_max(3.0)
        .with_scale_bins(2)
        .with_min_votes(5)
        .with_min_score(0.01)
        .with_min_moments(1)
        .with_min_prominence(0.0);
    let matcher = PanakoMatcher::new(cfg.clone());
    let with_blockers = matcher.match_one(&q, &r);
    assert!(
        with_blockers.is_match,
        "distant blockers must not hide neighboring evidence"
    );
    assert_eq!(with_blockers.votes, 6);

    q.hashes.retain(|h| h.hash != 3 && h.hash != 4);
    r.hashes.retain(|h| h.hash != 3 && h.hash != 4);

    let direct = matcher.match_one(&q, &r);
    assert!(direct.is_match);
    assert_eq!(direct.votes, 6);
    let indexed = PanakoIndex::build(&[r.clone()], 100)
        .query(&q, &cfg)
        .map(|(_, m)| m);
    assert_eq!(indexed, Some(direct));
}

/// Every hash three times.
fn repetitive_wang() -> WangFingerprint {
    wang_fp(&(0..24).map(|i| (i % 8, i * 40)).collect::<Vec<_>>())
}

/// The limit on postings counts within one reference. A hash above it is left
/// out however the reference got into the index, and one that many references
/// share is not.
#[test]
fn f05_stop_hashes_are_left_out_by_build_and_insert_alike() {
    let w = repetitive_wang();
    let p = PanakoFingerprint {
        hashes: (0..24)
            .map(|i| PanakoHash {
                hash: i % 8,
                t_anchor: i * 40,
                t_c: i * 40 + 30,
            })
            .collect(),
        frames_per_sec: 62.5,
    };
    let h = HaitsmaFingerprint {
        frames: (0..900u32)
            .map(|i| (i % 300 + 1).wrapping_mul(2_654_435_761))
            .collect(),
        frames_per_sec: 78.125,
    };

    for (limit, found) in [(2, None), (3, Some(0))] {
        let mut wi = WangIndex::build(&[], limit);
        let mut pi = PanakoIndex::build(&[], limit);
        let mut hi = HaitsmaIndex::build(&[], limit);
        for _ in 0..4 {
            wi.insert(&w, limit);
            pi.insert(&p, limit);
            hi.insert(&h, limit);
        }
        for index in [WangIndex::build(&vec![w.clone(); 4], limit), wi] {
            let hit = index.query(&w, &WangMatchConfig::default());
            assert_eq!(hit.map(|(id, _)| id), found, "Wang, limit {limit}");
        }
        for index in [PanakoIndex::build(&vec![p.clone(); 4], limit), pi] {
            let hit = index.query(&p, &PanakoMatchConfig::default());
            assert_eq!(hit.map(|(id, _)| id), found, "Panako, limit {limit}");
        }
        for index in [HaitsmaIndex::build(&vec![h.clone(); 4], limit), hi] {
            let hit = index.query(&h, &HaitsmaMatchConfig::default());
            assert_eq!(hit.map(|(id, _)| id), found, "Haitsma, limit {limit}");
        }
    }
}

#[test]
fn f05_stop_hash_remove_and_reinsert_stays_suppressed() {
    let w = repetitive_wang();
    let cfg = WangMatchConfig::default();
    let mut index = WangIndex::build(&[], 2);
    for _ in 0..3 {
        index.insert(&w, 2);
    }
    assert!(index.query(&w, &cfg).is_none());
    assert!(index.remove(0));
    assert!(index.remove(1));
    let id = index.insert(&w, 2);
    assert_eq!(id, 1);
    assert!(index.query(&w, &cfg).is_none());
}

/// A recording that is in the catalog many times over is found all the same,
/// whether the query reads all its postings or, having too many, only some.
#[test]
fn f05_other_references_do_not_hide_one() {
    let cfg = WangMatchConfig::default();
    for (n_hashes, reads_all) in [(8, true), (100, false)] {
        let w = wang_fp(&(0..n_hashes).map(|i| (i, i * 40)).collect::<Vec<_>>());
        let mut index = WangIndex::build(std::slice::from_ref(&w), 2);
        let alone = index.query(&w, &cfg);
        assert!(alone.is_some());
        for _ in 0..500 {
            index.insert(&w, 2);
        }
        let among_others = index.query(&w, &cfg);
        assert_eq!(among_others.map(|(id, m)| (id, m.score)), Some((0, 1.0)));
        assert_eq!(among_others == alone, reads_all);
        for id in 1..=500 {
            assert!(index.remove(id));
        }
        assert_eq!(index.len(), n_hashes as usize);
        assert_eq!(index.query(&w, &cfg), alone);
    }
}

#[test]
fn f25_nan_scores_rank_without_panic() {
    use audiofp::matching::{MatchResult, TimeOffset};

    let finite = MatchResult {
        is_match: true,
        score: 0.5,
        prominence: 1.0,
        votes: 1,
        offset: TimeOffset::ZERO,
        time_scale: 1.0,
    };
    let nan_score = MatchResult {
        score: f32::NAN,
        prominence: 1.0,
        ..finite
    };
    let nan_prom = MatchResult {
        score: 0.9,
        prominence: f32::NAN,
        ..finite
    };

    let mut ranked = [
        (0, nan_score),
        (1, finite),
        (2, nan_prom),
        (
            3,
            MatchResult {
                score: 0.8,
                prominence: 2.0,
                ..finite
            },
        ),
    ];
    ranked.sort_by(|a, b| match_result_compare_desc(&a.1, &b.1));
    assert_eq!(ranked[0].0, 2, "highest finite score first");
    assert_eq!(ranked[1].0, 3);
    assert_eq!(ranked[2].0, 1);
    assert!(ranked[3].1.score.is_nan());
}

struct NanMatcher;

impl Matcher for NanMatcher {
    type Fingerprint = WangFingerprint;
    type Config = WangMatchConfig;

    fn new(cfg: Self::Config) -> Self {
        let _ = cfg;
        Self
    }

    fn config(&self) -> &Self::Config {
        panic!("not used in this test")
    }

    fn match_one(
        &self,
        _query: &Self::Fingerprint,
        reference: &Self::Fingerprint,
    ) -> audiofp::matching::MatchResult {
        audiofp::matching::MatchResult {
            is_match: true,
            score: f32::NAN,
            prominence: reference.hashes.len() as f32,
            votes: 1,
            offset: audiofp::matching::TimeOffset::ZERO,
            time_scale: 1.0,
        }
    }
}

#[test]
fn f25_match_ranked_survives_custom_nan_matcher() {
    let cfg = WangMatchConfig::default();
    let matcher = NanMatcher::new(cfg);
    let q = wang_fp(&[(0, 10), (1, 20), (2, 30)]);
    let refs = vec![
        wang_fp(&[(0, 10)]),
        wang_fp(&[(0, 10), (1, 20)]),
        wang_fp(&[(0, 10), (1, 20), (2, 30), (3, 40)]),
    ];
    let ranked = match_ranked(&matcher, &q, &refs);
    assert_eq!(ranked.len(), 3);
}
