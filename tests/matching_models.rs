//! The matchers against models of themselves: the rules of each, written down as
//! plainly as possible, without the tables, lanes and shortcuts of the real ones.
//! Every field of every result must agree, over random fingerprints with
//! repeated, unsorted and malformed hashes and over unusual settings.

use std::collections::BTreeMap;

use audiofp::classical::{
    HaitsmaFingerprint, PanakoFingerprint, PanakoHash, WangFingerprint, WangHash,
};
use audiofp::matching::{
    HaitsmaMatchConfig, HaitsmaMatcher, MatchResult, Matcher, PanakoIndex, PanakoMatchConfig,
    PanakoMatcher, TimeOffset, WangIndex, WangMatchConfig, WangMatcher,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u32) as usize]
    }
}

/// The distinct moments of 16 frames, by whichever of two divisions of time, half
/// a moment apart, finds fewer.
fn moments(frames: &[u32]) -> u32 {
    let count = |shift: u32| {
        let mut moments: Vec<u32> = frames.iter().map(|f| (f + shift) / 16).collect();
        moments.sort_unstable();
        moments.dedup();
        moments.len() as u32
    };
    count(0).min(count(8))
}

/// The entries of each key, without the keys that have more than `most`.
fn postings<T>(entries: impl Iterator<Item = (u32, T)>, most: u32) -> BTreeMap<u32, Vec<T>> {
    let mut map: BTreeMap<u32, Vec<T>> = BTreeMap::new();
    for (key, entry) in entries {
        map.entry(key).or_default().push(entry);
    }
    map.retain(|_, entries| entries.len() as u64 <= u64::from(most));
    map
}

/// Whether an index reads all that `q` finds in `refs`. It reads 2^14 postings,
/// and 32 for each hash of the query, whatever else there is.
fn within_budget(q: &[u32], refs: &[Vec<u32>], most: u32) -> bool {
    let read = refs.iter().map(|keys| {
        let found = postings(keys.iter().map(|&key| (key, ())), most);
        let lists = q.iter().filter_map(|key| found.get(key));
        lists.map(Vec::len).sum::<usize>()
    });
    read.sum::<usize>() <= (32 * q.len()).max(1 << 14)
}

/// The `k` best matches, with the number of their reference.
fn ranked(results: impl Iterator<Item = MatchResult>, k: usize) -> Vec<(usize, MatchResult)> {
    let mut found: Vec<(usize, MatchResult)> =
        results.enumerate().filter(|(_, r)| r.is_match).collect();
    found.sort_by(|(_, a), (_, b)| {
        let score = b.score.total_cmp(&a.score);
        score.then(b.prominence.total_cmp(&a.prominence))
    });
    found.truncate(k);
    found
}

/// A catalog with `r` in it, some of `r`, and `r` once more.
fn catalog_of<H: Copy>(rng: &mut Rng, r: &[H]) -> Vec<Vec<H>> {
    let mut refs = Vec::new();
    for _ in 0..1 + rng.below(4) {
        let keep = rng.pick(&[1, 1, 2, 5]);
        refs.push(r.iter().copied().filter(|_| rng.one_in(keep)).collect());
    }
    refs
}

/// The offset with the most votes; the one nearest the mean of those that tie,
/// and the lower of two as near.
fn mode<'a>(votes: impl Iterator<Item = (&'a i64, &'a u32)>) -> i64 {
    let votes: Vec<(i64, u32)> = votes.map(|(&offset, &n)| (offset, n)).collect();
    let most = votes.iter().map(|vote| vote.1).max().unwrap();
    let tied = votes.iter().filter(|vote| vote.1 == most);
    let (sum, n) = tied.fold((0, 0), |(sum, n), vote| (sum + vote.0, n + 1));
    sum.div_euclid(n) + i64::from(2 * sum.rem_euclid(n) > n)
}

fn share(part: usize, whole: usize) -> f32 {
    (part as f32 / whole as f32).clamp(0.0, 1.0)
}

fn wang_model(cfg: &WangMatchConfig, q: &WangFingerprint, r: &WangFingerprint) -> MatchResult {
    let found = postings(
        r.hashes.iter().map(|h| (h.hash, h.t_anchor)),
        cfg.max_postings_per_hash,
    );
    if q.hashes.is_empty() || found.is_empty() {
        return MatchResult::NONE;
    }
    let tol = i64::from(cfg.offset_tolerance_frames);
    let anchors = |h: &WangHash| found.get(&h.hash).into_iter().flatten().copied();
    let mut votes: BTreeMap<i64, u32> = BTreeMap::new();
    for h in &q.hashes {
        for t in anchors(h) {
            *votes
                .entry(i64::from(t) - i64::from(h.t_anchor))
                .or_default() += 1;
        }
    }

    let first = -i64::from(q.hashes.iter().map(|h| h.t_anchor).max().unwrap());
    let last = i64::from(r.hashes.iter().map(|h| h.t_anchor).max().unwrap());
    let around: Vec<u32> = (first..=last)
        .map(|offset| votes.range(offset - tol..=offset + tol).map(|v| v.1).sum())
        .collect();
    let peak = *around.iter().max().unwrap();
    if peak == 0 || peak < cfg.min_votes {
        return MatchResult::NONE;
    }
    let start = around.iter().position(|&n| n == peak).unwrap();
    let end = start + around[start..].iter().take_while(|&&n| n == peak).count() - 1;
    let centre = (start + end) as i64 / 2 + first;
    let offset = if tol == 0 {
        centre
    } else {
        mode(votes.range(start as i64 + first - tol..=end as i64 + first + tol))
    };

    let others = around.iter().map(|&n| u64::from(n)).sum::<u64>() - u64::from(peak);
    let mean = others as f32 / (around.len() - 1).max(1) as f32;
    let prominence = peak as f32 / (mean + 1.0);
    let agreeing: Vec<u32> = q
        .hashes
        .iter()
        .filter(|h| {
            anchors(h).any(|t| (i64::from(t) - i64::from(h.t_anchor) - centre).abs() <= tol)
        })
        .map(|h| h.t_anchor)
        .collect();
    let score = share(agreeing.len(), q.hashes.len());
    if prominence < cfg.min_prominence
        || score < cfg.min_score
        || moments(&agreeing) < cfg.min_moments
    {
        return MatchResult::NONE;
    }
    MatchResult {
        is_match: true,
        score,
        votes: peak,
        prominence,
        offset: TimeOffset::from_frames(offset, r.frames_per_sec),
        time_scale: 1.0,
    }
}

fn panako_model(
    cfg: &PanakoMatchConfig,
    q: &PanakoFingerprint,
    r: &PanakoFingerprint,
) -> MatchResult {
    let found = postings(
        r.hashes.iter().map(|h| (h.hash, (h.t_anchor, h.t_c))),
        cfg.max_postings_per_hash,
    );
    if q.hashes.is_empty() || found.is_empty() {
        return MatchResult::NONE;
    }
    let (least, most) = (f64::from(cfg.scale_min), f64::from(cfg.scale_max));
    let per_bin = (most - least) / f64::from(cfg.scale_bins);
    let tol = i64::from(cfg.offset_tolerance_frames);

    // The query is cut into windows of at most 640 frames, and its hits vote for
    // a window, a scale and where the middle of the window lies.
    let anchors = || q.hashes.iter().map(|h| i64::from(h.t_anchor));
    let (start, end) = (anchors().min().unwrap(), anchors().max().unwrap());
    let windows = (end - start + 1 + 639) / 640;
    let length = (end - start + windows) / windows;
    let middle = |window: i64| start + window * length + length / 2;
    let mut cells: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut hits: Vec<(usize, i64, i64)> = Vec::new();
    for (i, h) in q.hashes.iter().enumerate() {
        let at = i64::from(h.t_anchor);
        for &(anchor, far) in found.get(&h.hash).into_iter().flatten() {
            let (q_span, r_span) = (i64::from(h.t_c) - at, i64::from(far) - i64::from(anchor));
            let scale = r_span as f64 / q_span as f64;
            let slack = per_bin * 0.5;
            if q_span <= 0 || r_span <= 0 || !(least - slack..=most + slack).contains(&scale) {
                continue;
            }
            let window = (at - start) / length;
            let last = f64::from(cfg.scale_bins - 1);
            let bin = ((scale - least) * (1.0 / per_bin)).clamp(0.0, last) as i64;
            let offset = f64::from(anchor) - scale * (at - middle(window)) as f64;
            *cells
                .entry((window, bin, offset.round_ties_even() as i64))
                .or_default() += 1;
            hits.push((i, at, i64::from(anchor)));
        }
    }

    // The cell with the most votes in its neighbourhood.
    let mut peak = (0, (0, 0, 0));
    for &(window, bin, offset) in cells.keys() {
        let rows = (bin - 1..=bin + 1).map(|bin| {
            let row = cells.range((window, bin, offset - tol)..=(window, bin, offset + tol));
            row.map(|cell| cell.1).sum::<u32>()
        });
        let votes = rows.sum();
        if votes > peak.0 {
            peak = (votes, (window, bin, offset));
        }
    }
    let (votes, (window, bin, offset)) = peak;
    if votes == 0 || votes < cfg.min_votes {
        return MatchResult::NONE;
    }
    let mut by_offset: BTreeMap<i64, u32> = BTreeMap::new();
    for (cell, n) in &cells {
        if cell.0 == window && (cell.1 - bin).abs() <= 1 && (cell.2 - offset).abs() <= tol {
            *by_offset.entry(cell.2).or_default() += n;
        }
    }

    // A line through the hits near the peak, by least squares.
    let (x_peak, y_peak) = (middle(window) as f64, mode(by_offset.iter()) as f64);
    let (mut scale, mut offset) = (least + (bin as f64 + 0.5) * per_bin, 0.0);
    let points: Vec<(f64, f64)> = hits
        .iter()
        .map(|&(_, x, y)| (x as f64 - x_peak, y as f64 - y_peak))
        .collect();
    let on_line = tol as f64 + 1.0;
    for further in [4.0, 1.0, 0.0] {
        let near = points
            .iter()
            .filter(|(x, y)| (y - (scale * x + offset)).abs() <= on_line + further);
        let [mut n, mut sx, mut sy, mut sxx, mut sxy] = [0.0; 5];
        for (x, y) in near {
            n += 1.0;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        let spread = n * sxx - sx * sx;
        let fitted = (n * sxy - sx * sy) / spread;
        if n < 3.0 || spread <= 0.0 || fitted <= least - per_bin || fitted >= most + per_bin {
            break;
        }
        (scale, offset) = (fitted, (sy - fitted * sx) / n);
    }

    let above: Vec<f64> = points
        .iter()
        .map(|(x, y)| y - (scale * x + offset))
        .collect();
    let on: Vec<_> = hits
        .iter()
        .zip(&above)
        .filter(|(_, above)| above.abs() <= on_line)
        .collect();
    let votes = on.len() as u32;
    let mut hashes: Vec<usize> = on.iter().map(|(hit, _)| hit.0).collect();
    hashes.dedup();
    let lowest = above.iter().fold(0.0, |a: f64, &b| a.min(b));
    let highest = above.iter().fold(0.0, |a: f64, &b| a.max(b));
    let width = 2.0 * on_line + 1.0;
    let background =
        (points.len() as f64 - f64::from(votes)) * width / (highest - lowest + 1.0).max(width);
    let prominence = (f64::from(votes) / (background + 1.0)) as f32;
    let score = share(hashes.len(), q.hashes.len());
    let frames: Vec<u32> = on.iter().map(|(hit, _)| hit.1 as u32).collect();
    if votes == 0
        || votes < cfg.min_votes
        || score < cfg.min_score
        || prominence < cfg.min_prominence
        || moments(&frames) < cfg.min_moments
    {
        return MatchResult::NONE;
    }
    let at_zero = (y_peak + offset - scale * x_peak).round() as i64;
    MatchResult {
        is_match: true,
        score,
        votes,
        prominence,
        offset: TimeOffset::from_frames(at_zero, r.frames_per_sec),
        time_scale: (1.0 / scale).clamp(0.5, 2.0) as f32,
    }
}

/// At least four different frames and four bits that vary, unless it is short.
fn informative(frames: &[u32]) -> bool {
    let mut distinct = frames.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let all = frames.iter().fold(u32::MAX, |all, frame| all & frame);
    let any = frames.iter().fold(0, |any, frame| any | frame);
    frames.len() < 32 || (distinct.len() >= 4 && (all ^ any).count_ones() >= 4)
}

fn haitsma_model(cfg: &HaitsmaMatchConfig, q: &[u32], r: &[u32]) -> MatchResult {
    if q.is_empty() || r.is_empty() || !informative(q) || !informative(r) {
        return MatchResult::NONE;
    }
    // Every offset, or those at which a frame of the query, with some of its bits
    // flipped, is in the reference.
    let mut offsets: Vec<i64> = Vec::new();
    if cfg.use_lut && r.len() > 512 {
        for (i, frame) in q.iter().enumerate() {
            let mut flips = vec![0];
            if cfg.probe_bit_flips >= 1 {
                flips.extend((0..32).map(|bit| 1_u32 << bit));
            }
            if cfg.probe_bit_flips >= 2 {
                flips.extend((0..32).flat_map(|a| (a + 1..32).map(move |b| 1_u32 << a | 1 << b)));
            }
            for flip in flips {
                let same = r
                    .iter()
                    .enumerate()
                    .filter(|(_, other)| **other == frame ^ flip);
                offsets.extend(same.map(|(j, _)| j as i64 - i as i64));
            }
        }
    } else {
        offsets.extend(1 - q.len() as i64..r.len() as i64);
    }

    // Significance, error rate, offset, frames compared and frames left out.
    let mut best: Option<(f64, f64, i64, usize, usize)> = None;
    for offset in offsets {
        let q = &q[(-offset).max(0) as usize..];
        let r = &r[offset.max(0) as usize..];
        let n = q.len().min(r.len());
        let (q, r) = (&q[..n], &r[..n]);
        let silent = q.iter().zip(r).filter(|&(&q, &r)| q == 0 && r == 0).count();
        let overlap = n - silent;
        if overlap == 0 || overlap < cfg.min_overlap_frames as usize {
            continue;
        }
        let wrong: u32 = q.iter().zip(r).map(|(q, r)| (q ^ r).count_ones()).sum();
        let bits = overlap as f64 * 32.0;
        let ber = f64::from(wrong) / bits;
        let significance = (0.5 - ber) / (1.5 / bits.sqrt());
        if best.is_none_or(|best| significance > best.0) && informative(q) && informative(r) {
            best = Some((significance, ber, offset, overlap, silent));
        }
    }
    let Some((significance, ber, offset, overlap, silent)) = best else {
        return MatchResult::NONE;
    };
    let possible = (q.len().min(r.len()) - silent).max(1);
    let score = 0.5 + (0.5 - ber) * (overlap as f64 / possible as f64).sqrt();
    MatchResult {
        is_match: ber as f32 <= cfg.max_ber && significance as f32 >= cfg.min_significance,
        score: (score as f32).clamp(0.0, 1.0),
        votes: overlap as u32,
        prominence: (significance as f32).max(0.0),
        offset: TimeOffset::from_frames(offset, 78.125),
        time_scale: 1.0,
    }
}

#[test]
fn wang_matches_as_its_model_does() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut matches = 0;
    for case in 0..4_000 {
        let keys = rng.pick(&[3, 20, 200, 5_000]);
        let (r_len, q_len) = (
            rng.pick(&[1, 40, 600, 6_000]),
            rng.pick(&[1, 40, 600, 3_000]),
        );
        let mut r: Vec<(u32, u32)> = (0..rng.below(400))
            .map(|_| (rng.below(r_len), rng.below(keys)))
            .collect();
        let shift = rng.below(500);
        let mut q: Vec<(u32, u32)> = Vec::new();
        for &(t, key) in &r {
            if rng.one_in(4) {
                q.push(((t + shift + rng.below(4)).saturating_sub(2), key));
            }
        }
        q.extend((0..rng.below(60)).map(|_| (rng.below(q_len), rng.below(keys))));
        if rng.one_in(2) {
            r.sort_unstable();
            q.sort_unstable();
        }
        let fingerprint = |hashes: Vec<(u32, u32)>| WangFingerprint {
            hashes: hashes
                .into_iter()
                .map(|(t_anchor, hash)| WangHash { hash, t_anchor })
                .collect(),
            frames_per_sec: 62.5,
        };
        let (q, r) = (fingerprint(q), fingerprint(r));
        let cfg = WangMatchConfig::default()
            .with_offset_tolerance_frames(rng.pick(&[0, 1, 1, 1, 2, 5, 1_000]))
            .with_min_votes(rng.pick(&[0, 1, 5, 5, 20]))
            .with_min_score(rng.pick(&[0.0, 0.05, 0.05, 0.5]))
            .with_min_prominence(rng.pick(&[0.0, 1.0, 5.0, 5.0]))
            .with_max_postings_per_hash(rng.pick(&[0, 1, 5, 100, 100, u32::MAX]))
            .with_min_moments(rng.pick(&[0, 1, 2, 2, 5]));
        let want = wang_model(&cfg, &q, &r);
        let got = WangMatcher::new(cfg.clone()).match_one(&q, &r);
        assert_eq!(got, want, "case {case}, {cfg:?}");
        // An index of several references finds what matching with each does.
        let most = cfg.max_postings_per_hash;
        let refs: Vec<WangFingerprint> = (catalog_of(&mut rng, &r.hashes).into_iter())
            .map(|hashes| WangFingerprint { hashes, ..r })
            .collect();
        let keys = |fp: &WangFingerprint| fp.hashes.iter().map(|h| h.hash).collect::<Vec<_>>();
        if within_budget(&keys(&q), &refs.iter().map(keys).collect::<Vec<_>>(), most) {
            let k = rng.pick(&[1, 1, 2, 9]);
            let want = ranked(refs.iter().map(|r| wang_model(&cfg, &q, r)), k);
            let found = WangIndex::build(&refs, most).query_top_k(&q, &cfg, k);
            assert_eq!(found, want, "index, case {case}, {cfg:?}");
        }
        matches += u32::from(want.is_match);
    }
    assert!(matches > 1_000, "only {matches} matches");
}

#[test]
fn panako_matches_as_its_model_does() {
    let mut rng = Rng(0x0FED_CBA9_8765_4321);
    let mut matches = 0;
    for case in 0..4_000 {
        let keys = rng.pick(&[3, 20, 200, 5_000, 5_000]);
        let r_len = rng.pick(&[1, 40, 600, 6_000, 6_000]);
        let triplet = |rng: &mut Rng| {
            let (at, span) = (rng.below(r_len), rng.below(150));
            // Now and then one that ends before it starts.
            let far = if rng.one_in(30) {
                at.saturating_sub(span)
            } else {
                at + span
            };
            (at, far, rng.below(keys))
        };
        let mut r: Vec<(u32, u32, u32)> = (0..rng.below(300)).map(|_| triplet(&mut rng)).collect();
        r.sort_unstable();
        let speed = rng.pick(&[1.0, 1.0, 0.8, 0.9, 0.97, 1.03, 1.1, 1.25, 1.4]);
        let (shift, keep) = (f64::from(rng.below(300)), rng.pick(&[1, 2, 4]));
        let mut q: Vec<(u32, u32, u32)> = Vec::new();
        for &(at, far, key) in &r {
            if rng.one_in(keep) {
                let mut played = |frame: u32| {
                    let frame = (f64::from(frame) * speed + shift).round() as u32;
                    (frame + rng.below(3)).saturating_sub(1)
                };
                q.push((played(at), played(far), key));
            }
        }
        q.extend((0..rng.below(60)).map(|_| triplet(&mut rng)));
        if !rng.one_in(3) {
            q.sort_unstable();
        }
        let fingerprint = |hashes: Vec<(u32, u32, u32)>| PanakoFingerprint {
            hashes: hashes
                .into_iter()
                .map(|(t_anchor, t_c, hash)| PanakoHash {
                    hash,
                    t_anchor,
                    t_c,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let (q, r) = (fingerprint(q), fingerprint(r));
        let cfg = PanakoMatchConfig::default()
            .with_offset_tolerance_frames(rng.pick(&[0, 1, 1, 1, 2, 5, 50]))
            .with_min_votes(rng.pick(&[0, 1, 3, 5, 5, 20]))
            .with_min_score(rng.pick(&[0.0, 0.05, 0.05, 0.5]))
            .with_min_prominence(rng.pick(&[0.0, 1.0, 5.0, 5.0]))
            .with_max_postings_per_hash(rng.pick(&[0, 1, 5, 100, 100, u32::MAX]))
            .with_min_moments(rng.pick(&[0, 1, 2, 2, 5]))
            .with_scale_bins(rng.pick(&[1, 2, 24, 24, 24, 200]));
        let want = panako_model(&cfg, &q, &r);
        let got = PanakoMatcher::new(cfg.clone()).match_one(&q, &r);
        assert_eq!(got, want, "case {case}, {cfg:?}");
        // An index of several references finds what matching with each does.
        let most = cfg.max_postings_per_hash;
        let refs: Vec<PanakoFingerprint> = (catalog_of(&mut rng, &r.hashes).into_iter())
            .map(|hashes| PanakoFingerprint { hashes, ..r })
            .collect();
        let keys = |fp: &PanakoFingerprint| fp.hashes.iter().map(|h| h.hash).collect::<Vec<_>>();
        if within_budget(&keys(&q), &refs.iter().map(keys).collect::<Vec<_>>(), most) {
            let k = rng.pick(&[1, 1, 2, 9]);
            let want = ranked(refs.iter().map(|r| panako_model(&cfg, &q, r)), k);
            let found = PanakoIndex::build(&refs, most).query_top_k(&q, &cfg, k);
            assert_eq!(found, want, "index, case {case}, {cfg:?}");
        }
        matches += u32::from(want.is_match);
    }
    assert!(matches > 1_000, "only {matches} matches");
}

#[test]
fn haitsma_matches_as_its_model_does() {
    let mut rng = Rng(0x5EED_0FF5_E7B1_7E55);
    let mut matches = 0;
    for case in 0..300 {
        let (r_len, q_len) = (
            rng.pick(&[1, 40, 300, 513, 700, 1_200]),
            rng.pick(&[1, 31, 32, 260, 600]),
        );
        let few: Vec<u32> = (0..rng.pick(&[1, 3, 6, 40])).map(|_| rng.next()).collect();
        // Runs of new frames, and of silence, a tone or a few frames that repeat.
        let kind = rng.below(5);
        let frames = |rng: &mut Rng, len: u32| {
            let mut frames: Vec<u32> = Vec::new();
            while frames.len() < len as usize {
                let special = rng.one_in(4);
                frames.extend((0..=rng.below(120)).map(|_| match kind {
                    2 if special => 0,
                    3 => rng.pick(&few),
                    4 if special => few[0],
                    _ => rng.next(),
                }));
            }
            frames.truncate(len as usize);
            frames
        };
        let (r, mut q) = (frames(&mut rng, r_len), frames(&mut rng, q_len));
        if rng.one_in(2) {
            let (from, percent) = (rng.below(r_len) as usize, rng.pick(&[0, 10, 25, 40]));
            for (frame, &original) in q.iter_mut().zip(&r[from..]) {
                let wrong = (0..32).filter(|_| rng.below(100) < percent && original != 0);
                *frame = wrong.fold(original, |frame, bit| frame ^ 1 << bit);
            }
        }
        let cfg = HaitsmaMatchConfig::default()
            .with_min_overlap_frames(rng.pick(&[0, 1, 20, 256, 256]))
            .with_use_lut(rng.one_in(2))
            .with_probe_bit_flips(rng.pick(&[0, 0, 1, 2]))
            .with_max_ber(rng.pick(&[0.0, 0.2, 0.4, 0.4, 1.0]))
            .with_min_significance(rng.pick(&[0.0, 6.0, 6.0]));
        let want = haitsma_model(&cfg, &q, &r);
        let fingerprint = |frames| HaitsmaFingerprint {
            frames,
            frames_per_sec: 78.125,
        };
        let got = HaitsmaMatcher::new(cfg.clone()).match_one(&fingerprint(q), &fingerprint(r));
        assert_eq!(got, want, "case {case}, {cfg:?}");
        matches += u32::from(want.is_match);
    }
    assert!(matches > 40, "only {matches} matches");
}
