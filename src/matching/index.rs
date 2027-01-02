//! 1:N matching functions and optional transient in-memory indexes.
//!
//! All functions operate on `&[Fingerprint]` slices. The optional
//! `WangIndex`/`HaitsmaIndex`/`PanakoIndex` are matching
//! *accelerators* that hold a combined inverted index in RAM for the
//! lifetime of the struct. They are never serialised, never persisted,
//! and carry no file handles.
//!
//! # Parallel / large 1:N
//!
//! [`match_best`] and [`match_ranked`] are sequential pairwise loops.
//! With the `rayon` feature, [`par_match_best`] and [`par_match_ranked`]
//! evaluate every reference in parallel and return **deterministically
//! identical** results to their sequential counterparts (ties resolve to
//! the lowest reference id; ranking order is preserved). The `rayon`
//! feature also parallelises batch *fingerprinting*
//! (`fingerprint_batch_parallel`). For very large catalogs, prefer the
//! in-memory index types ([`WangIndex`], [`HaitsmaIndex`],
//! [`PanakoIndex`]) which amortise one inverted-index build across many
//! queries.

use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::matching::catalog::{Catalog, Lists, Posting, store_at};
use crate::matching::consolidate::{Crowding, MAX_VOTES_PER_QUERY, MomentCount, votes_needed};
use crate::matching::panako_align::{Aligner, Hit};
use crate::matching::{MatchResult, Matcher};

/// Postings a query of `n_hashes` hashes may read, given how many for each of
/// them on average.
///
/// On a large catalog this bounds the time a query takes. The lists read are the
/// shortest, so what is left out are the hashes most references share and that
/// say least. A query of few hashes takes little time either way, and may read
/// more for each: a recording that is in the catalog hundreds of times has only
/// such hashes.
fn budget(n_hashes: usize, per_hash: usize) -> usize {
    const ALWAYS: usize = 1 << 14;
    n_hashes
        .saturating_mul(per_hash)
        .clamp(ALWAYS, MAX_VOTES_PER_QUERY)
}

/// About how many keys `n_hashes` landmark hashes have. Half of them in a small
/// catalog, and ever fewer as it grows: one in nine at 4,000 tracks. Past a
/// million hashes the table is left to grow on its own.
fn landmark_keys(n_hashes: usize) -> usize {
    (n_hashes / 2).min(1 << 19)
}

/// [`budget`] for Wang and for Panako, whose hashes take fewer values. Simulated
/// with 143 recordings, that costs no recall among 4 000 one-minute tracks but
/// two points in heavy noise, and among 14 000 up to four points for Wang and
/// six for Panako.
const WANG_POSTINGS_PER_HASH: usize = 64;
const PANAKO_POSTINGS_PER_HASH: usize = 32;

/// The postings a query reads, in the order of its hashes.
enum Postings<'a, P> {
    /// Each with the index of its hash in the query.
    Flat(Vec<(u32, P)>),
    /// Those of one hash after the other.
    Lists(Vec<(u32, &'a [P])>),
}

impl<'a, P: Posting> Postings<'a, P> {
    /// Up to this many are copied. Most lists are short, and then the end of
    /// each is guessed wrong every time the lists are read.
    const MAX_FLAT: usize = 1 << 14;

    /// Adds how many there are of each reference to `table`.
    fn count(lists: Vec<(u32, &'a [P])>, table: &mut [u32]) -> Self {
        let n = lists.iter().map(|(_, list)| list.len()).sum();
        let mut count = |posting: P| table[posting.ref_id() as usize] += 1;
        if n > Self::MAX_FLAT {
            for (_, list) in &lists {
                list.iter().for_each(|&posting| count(posting));
            }
            return Self::Lists(lists);
        }
        let mut flat = Vec::with_capacity(n);
        for (query, list) in lists {
            flat.extend(list.iter().map(|&posting| {
                count(posting);
                (query, posting)
            }));
        }
        Self::Flat(flat)
    }

    fn len(&self) -> usize {
        match self {
            Self::Flat(flat) => flat.len(),
            Self::Lists(lists) => lists.iter().map(|(_, list)| list.len()).sum(),
        }
    }

    #[inline(always)]
    fn for_each(&self, mut f: impl FnMut(u32, P)) {
        match self {
            Self::Flat(flat) => flat.iter().for_each(|&(query, posting)| f(query, posting)),
            Self::Lists(lists) => {
                for &(query, list) in lists {
                    list.iter().for_each(|&posting| f(query, posting));
                }
            }
        }
    }
}

/// The references a query has enough hits in, most first and then by id.
///
/// On a large catalog most references have a few hits by chance. Counting first
/// means that those are never written down, and that nothing has to be sorted.
struct Candidates {
    refs: Vec<Candidate>,
    /// How many of them [`gather`](Self::gather) has returned.
    done: usize,
    /// Scratch, one entry for each reference of the catalog.
    table: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    ref_id: u32,
    /// Where its hits start among those gathered with it.
    start: u32,
    len: u32,
}

impl Candidate {
    fn hits<'a, H>(&self, gathered: &'a mut [H]) -> &'a mut [H] {
        &mut gathered[self.start as usize..][..self.len as usize]
    }

    /// Whether the reference, and so any after it, scores too low for `top`: a
    /// score is at most the hits per query hash.
    fn is_beaten(&self, top: &Top, n_keys: usize) -> bool {
        let at_most = crate::matching::clamp_score(self.len as f32 / n_keys.max(1) as f32);
        top.kth().is_some_and(|worst| at_most < worst.score)
    }
}

impl Candidates {
    /// The references with at least `needed` of the postings in `lists`, and
    /// those postings.
    fn count<P: Posting>(
        lists: Vec<(u32, &[P])>,
        n_refs: usize,
        needed: u32,
    ) -> (Self, Postings<'_, P>) {
        let mut table = alloc::vec![0_u32; n_refs];
        let postings = Postings::count(lists, &mut table);
        let needed = needed.max(1);
        let mut refs: Vec<Candidate> = (0..)
            .zip(&table)
            .filter(|&(_, &len)| len >= needed)
            .map(|(ref_id, &len)| Candidate {
                ref_id,
                start: 0,
                len,
            })
            .collect();
        refs.sort_unstable_by_key(|c| (Reverse(c.len), c.ref_id));
        let candidates = Self {
            refs,
            done: 0,
            table,
        };
        (candidates, postings)
    }

    /// The next candidates to score, none once all others are beaten. Replaces
    /// `hits` by what `hit` makes of their postings, in the same order.
    ///
    /// If only the best match is wanted and one reference stands out, it comes
    /// alone: it nearly always is the match and beats the others, which then need
    /// not be gathered.
    fn gather<P: Posting, H: Clone + Default>(
        &mut self,
        postings: &Postings<'_, P>,
        top: &Top,
        n_keys: usize,
        hits: &mut Vec<H>,
        hit: impl Fn(u32, P) -> H,
    ) -> &[Candidate] {
        hits.clear();
        let left = &mut self.refs[self.done..];
        let stands_out = match left {
            [first, second, ..] => self.done == 0 && top.k == 1 && first.len / 2 >= second.len,
            _ => false,
        };
        let n = if stands_out {
            1
        } else {
            left.iter()
                .take_while(|c| !c.is_beaten(top, n_keys))
                .count()
        };
        self.done += n;
        let batch = &mut left[..n];

        if let [only] = batch {
            if postings.len() / 8 > only.len as usize {
                postings.for_each(|query, posting| {
                    if posting.ref_id() == only.ref_id {
                        hits.push(hit(query, posting));
                    }
                });
            } else {
                // So many are its own that a branch would be guessed wrong too
                // often. The next hit takes the place of one that is not, and
                // there is room for one after the last.
                hits.resize(only.len as usize + 1, H::default());
                let mut end = 0;
                postings.for_each(|query, posting| {
                    hits[end] = hit(query, posting);
                    end += usize::from(posting.ref_id() == only.ref_id);
                });
                hits.truncate(end);
            }
        } else if !batch.is_empty() {
            // Where the next hit of each reference goes.
            const NOWHERE: u32 = u32::MAX;
            self.table.fill(NOWHERE);
            let mut end = 0;
            for candidate in &mut *batch {
                candidate.start = end;
                self.table[candidate.ref_id as usize] = end;
                end += candidate.len;
            }
            hits.resize(end as usize, H::default());
            postings.for_each(|query, posting| {
                let next = &mut self.table[posting.ref_id() as usize];
                if *next != NOWHERE {
                    hits[*next as usize] = hit(query, posting);
                    *next += 1;
                }
            });
        }
        batch
    }
}

/// Find the single best-matching reference.
///
/// Returns `Some((index, result))` if any reference clears its
/// decision threshold, or `None` if no reference matched.
///
/// Scans every reference and keeps the highest-ranked `is_match` result
/// (by [`match_result_compare_desc`](crate::matching::match_result_compare_desc)
/// — score desc, then prominence desc; a tie keeps the incumbent, i.e.
/// the lowest reference id, because the scan is ascending). There is
/// **no** early exit on a perfect score: a later reference can also score
/// `1.0` with a higher prominence, so terminating early would return a
/// different answer than [`match_ranked`] /
/// [`par_match_best`](https://docs.rs/audiofp/latest/audiofp/matching/fn.par_match_best.html)
/// (requires `rayon`). For the full ranking of every reference use
/// [`match_ranked`]; for large
/// catalogs prefer the index types.
///
/// # Performance
///
/// `O(N × match_one_cost)` — every reference is scored independently.
#[must_use]
pub fn match_best<M: Matcher>(
    matcher: &M,
    query: &M::Fingerprint,
    refs: &[M::Fingerprint],
) -> Option<(usize, MatchResult)> {
    let mut top = Top::new(1);
    for (i, r) in refs.iter().enumerate() {
        let result = matcher.match_one(query, r);
        if result.is_match {
            top.offer(i, result);
        }
    }
    top.best()
}

/// Score every reference and return all results sorted by descending
/// score (ties broken by descending prominence).
///
/// Empty reference list → empty result. Unmatched references appear
/// with `is_match == false` — the caller can inspect their scores.
///
/// For large 1:N catalogs, use the in-memory index types
/// ([`WangIndex`], [`HaitsmaIndex`], [`PanakoIndex`]) which amortise
/// the inverted-index build across queries. Pairwise [`match_ranked`]
/// always evaluates every reference.
#[must_use]
pub fn match_ranked<M: Matcher>(
    matcher: &M,
    query: &M::Fingerprint,
    refs: &[M::Fingerprint],
) -> Vec<(usize, MatchResult)> {
    let mut results: Vec<(usize, MatchResult)> = refs
        .iter()
        .enumerate()
        .map(|(i, r)| (i, matcher.match_one(query, r)))
        .collect();
    results.sort_by(|a, b| crate::matching::match_result_compare_desc(&a.1, &b.1));
    results
}

/// Rayon-parallel [`match_best`] (requires the `rayon` feature, audit
/// C5).
///
/// Every reference is scored in parallel, then the best match is picked
/// deterministically: higher score, then higher prominence, then the
/// lowest reference id — identical to the sequential scan (which keeps
/// the first-encountered winner on ties, i.e. the lowest id, since it
/// iterates ascending). Like the sequential scan, this evaluates every
/// reference (no perfect-score early exit), so the two are
/// element-for-element equivalent.
///
/// # Panics
///
/// Panics if the rayon thread pool panics while scoring references.
#[cfg(feature = "rayon")]
#[must_use]
pub fn par_match_best<M>(
    matcher: &M,
    query: &M::Fingerprint,
    refs: &[M::Fingerprint],
) -> Option<(usize, MatchResult)>
where
    M: Matcher + Sync,
    M::Fingerprint: Sync,
{
    use rayon::prelude::*;

    refs.par_iter()
        .enumerate()
        .map(|(i, r)| (i, matcher.match_one(query, r)))
        .filter(|(_, res)| res.is_match)
        .min_by(|(ia, a), (ib, b)| {
            crate::matching::match_result_compare_desc(a, b).then_with(|| ia.cmp(ib))
        })
}

/// Rayon-parallel [`match_ranked`] (requires the `rayon` feature, audit
/// C5).
///
/// Every reference is scored in parallel and the results are returned
/// sorted by descending score (ties broken by descending prominence).
/// `rayon`'s ordered collect preserves the reference order, and the
/// stable sort keeps ties in reference order, so the output is
/// element-for-element identical to the sequential [`match_ranked`].
///
/// # Panics
///
/// Panics if the rayon thread pool panics while scoring references.
#[cfg(feature = "rayon")]
#[must_use]
pub fn par_match_ranked<M>(
    matcher: &M,
    query: &M::Fingerprint,
    refs: &[M::Fingerprint],
) -> Vec<(usize, MatchResult)>
where
    M: Matcher + Sync,
    M::Fingerprint: Sync,
{
    use rayon::prelude::*;

    let mut results: Vec<(usize, MatchResult)> = refs
        .par_iter()
        .enumerate()
        .map(|(i, r)| (i, matcher.match_one(query, r)))
        .collect();
    results.sort_by(|a, b| crate::matching::match_result_compare_desc(&a.1, &b.1));
    results
}

/// The highest-ranked results offered so far, best first, at most `k`.
///
/// Ranking is [`match_result_compare_desc`](crate::matching::match_result_compare_desc)
/// — score desc, then prominence desc — and a tie goes to the lowest
/// reference id, whatever order the results are offered in. A perfect score
/// does **not** end the scan: a later reference
/// can share `score == 1.0` with a higher prominence and must win. That is
/// what makes `match_best`, `match_ranked`, `par_match_best` and the indexes
/// agree on the order.
struct Top {
    k: usize,
    ranked: Vec<(usize, MatchResult)>,
}

impl Top {
    fn new(k: usize) -> Self {
        Self {
            k,
            ranked: Vec::new(),
        }
    }

    fn offer(&mut self, ref_id: usize, result: MatchResult) {
        let place = self.ranked.partition_point(|(kept_id, kept)| {
            crate::matching::match_result_compare_desc(&result, kept).then(ref_id.cmp(kept_id))
                != core::cmp::Ordering::Less
        });
        if place < self.k {
            self.ranked.truncate(self.k - 1);
            self.ranked.insert(place, (ref_id, result));
        }
    }

    /// The result the next one has to beat, once there are `k`.
    fn kth(&self) -> Option<&MatchResult> {
        (self.ranked.len() == self.k)
            .then(|| self.ranked.last())
            .flatten()
            .map(|(_, result)| result)
    }

    fn best(self) -> Option<(usize, MatchResult)> {
        self.ranked.into_iter().next()
    }
}

/// The largest anchor frame of a Wang fingerprint, 0 if it has no hashes.
fn max_anchor(fp: &crate::classical::WangFingerprint) -> u32 {
    fp.hashes.iter().map(|h| h.t_anchor).max().unwrap_or(0)
}

/// `(key, posting)` for every frame of Haitsma reference `rid`.
fn frame_postings(rid: u32, frames: &[u32]) -> impl Iterator<Item = (u32, (u32, u32))> + '_ {
    (0..)
        .zip(frames)
        .map(move |(pos, &frame)| (frame, (rid, pos)))
}

/// An in-memory inverted index over several Wang fingerprints.
///
/// This is a matching **accelerator** — it combines many references into
/// one `hash → Vec<(ref_id, t_anchor)>` map so the per-query cost of
/// 1:N lookups is paid once. It is dropped with its owning scope and is
/// never serialised.
///
/// # Performance
///
/// - **Build cost:** `O(Σ hashes)` — one HashMap insertion per hash.
/// - **Query cost:** `O(Q × avg_postings + C)` where `Q` = query hash
///   count, `avg_postings` = mean posting list length, `C` = candidate
///   references that received any vote (scored individually).
/// - **Memory:** a hash with one posting — the large majority on real
///   catalogs — takes one table slot, 15 to 30 bytes depending on the
///   table's load. Longer posting lists share one allocation, at 8 bytes
///   per posting plus the slack of their block.
///
/// For catalogs above ~10 000 tracks, raise `min_votes` / `min_score`
/// pre-filters or shard the index.
pub struct WangIndex {
    /// Inverted index, hash → `(ref_id, t_anchor)`, and the reference ids.
    catalog: Catalog<(u32, u32)>,
    /// Largest `t_anchor` per reference, stored so `query` can reproduce
    /// [`WangMatcher`](super::WangMatcher)'s dense offset-histogram span
    /// (`[-q_max, +r_max]`) when computing prominence. Without it the index
    /// would normalise over the observed vote span only and disagree with
    /// the 1:1 matcher on `is_match`.
    r_max: Vec<u32>,
}

impl core::fmt::Debug for WangIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WangIndex")
            .field("references", &self.catalog.fps.len())
            .field("live_count", &self.catalog.live_count())
            .field("unique_hashes", &self.catalog.postings.len())
            .finish_non_exhaustive()
    }
}

impl WangIndex {
    /// Build an index from a slice of Wang fingerprints.
    ///
    /// The same as inserting them one after the other into an empty index.
    /// `max_postings_per_hash` is explained at [`insert`](Self::insert).
    ///
    /// # Panics
    ///
    /// Panics if `refs.len()` exceeds 2^31.
    #[must_use]
    pub fn build(refs: &[crate::classical::WangFingerprint], max_postings_per_hash: u32) -> Self {
        let mut index = Self {
            catalog: Catalog::with_capacity(
                refs.len(),
                landmark_keys(refs.iter().map(|r| r.hashes.len()).sum()),
            ),
            r_max: Vec::with_capacity(refs.len()),
        };
        for fp in refs {
            index.push(fp, max_postings_per_hash);
        }
        index.catalog.trim();
        index
    }

    /// Append one fingerprint to the catalog, returning its stable `ref_id`.
    ///
    /// A hash that occurs more than `max_postings_per_hash` times in `fp` is
    /// left out, as [`WangMatcher`](super::WangMatcher) does with the limit of
    /// the same name: it comes from silence, a steady tone or a loop. The
    /// limit counts within this fingerprint only, so a hash that many
    /// *references* share stays searchable however large the catalog grows.
    /// (Up to 0.4 the limit counted across the catalog, and recall fell as it
    /// grew.)
    ///
    /// Reuses the most-recently-vacated id when [`WangIndex::remove`] has
    /// freed one (documented LIFO reuse); otherwise appends. Ids of live
    /// references never change, so in-flight query results stay valid.
    ///
    /// # Performance
    ///
    /// `O(H)` for `H` hashes: one map lookup each.
    ///
    /// # Panics
    ///
    /// Panics if the catalog already holds 2^31 references (same
    /// bound [`WangIndex::build`] enforces).
    pub fn insert(
        &mut self,
        fp: &crate::classical::WangFingerprint,
        max_postings_per_hash: u32,
    ) -> usize {
        self.catalog.reserve(fp.hashes.len());
        self.push(fp, max_postings_per_hash)
    }

    /// [`insert`](Self::insert) without making room first.
    fn push(
        &mut self,
        fp: &crate::classical::WangFingerprint,
        max_postings_per_hash: u32,
    ) -> usize {
        let ref_id = self.catalog.insert(
            fp.frames_per_sec,
            |rid| fp.hashes.iter().map(move |h| (h.hash, (rid, h.t_anchor))),
            max_postings_per_hash,
        );
        store_at(&mut self.r_max, ref_id, max_anchor(fp));
        ref_id
    }

    /// Erase all postings for `ref_id`. Returns `false` if the id is
    /// out of range or already vacant (no-op).
    ///
    /// The id is tombstoned — never implicitly reused except by a later
    /// [`WangIndex::insert`], which documents LIFO reuse — so ids of live
    /// references never shift under concurrent readers of query results.
    /// Removal is physical (postings are deleted from every list, not just
    /// flagged), so `query` needs no liveness guard and its throughput is
    /// bit-identical before and after removes.
    ///
    /// # Performance
    ///
    /// One pass over the whole map: the index does not keep a list of each
    /// reference's hashes, which would cost it 4 bytes for every one. Erase many
    /// references with one [`remove_many`](Self::remove_many). Keys the removal
    /// empties are dropped from the map (see [`WangIndex::len`]).
    pub fn remove(&mut self, ref_id: usize) -> bool {
        self.remove_many(&[ref_id]) == 1
    }

    /// Erase many references at once. Returns the number of ids actually
    /// erased (out-of-range / already-vacant ids are skipped).
    ///
    /// One pass over the map however many ids there are. Vacated ids are stacked
    /// largest first, so the SMALLEST erased id is reused first by a later
    /// `insert` (documented; use single `remove` for strict LIFO).
    pub fn remove_many(&mut self, ref_ids: &[usize]) -> usize {
        let dead = self.catalog.vacate(ref_ids);
        for &rid in &dead {
            self.r_max[rid as usize] = 0;
        }
        self.catalog.erase_vacated(&dead);
        dead.len()
    }

    /// Append many fingerprints, returning their stable `ref_id`s in order.
    ///
    /// A loop of `insert` re-reserves map capacity per fingerprint and grows
    /// the table repeatedly; this reserves once for the whole batch
    /// (`Σ hashes / 2`) and then runs the same single-lookup push loop per
    /// fingerprint, so bulk ingest (the #119 parallel-extract → serial-ingest
    /// workflow) pays table growth once. Per-fingerprint semantics —
    /// stop-hash parity, slot reuse, id stability — are identical to
    /// [`WangIndex::insert`].
    pub fn insert_many(
        &mut self,
        fps: &[crate::classical::WangFingerprint],
        max_postings_per_hash: u32,
    ) -> Vec<usize> {
        self.catalog
            .reserve(fps.iter().map(|f| f.hashes.len()).sum());
        let mut ids = Vec::with_capacity(fps.len());
        for fp in fps {
            ids.push(self.push(fp, max_postings_per_hash));
        }
        ids
    }

    /// Live reference count (excludes ids erased by [`WangIndex::remove`]).
    /// O(1) — maintained incrementally.
    ///
    /// Note [`WangIndex::len`] keeps its historical meaning (unique hash key
    /// count); use this for the catalog track count.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.catalog.live_count()
    }

    /// Estimated P(same recording | evidence) for a [`WangIndex::query`]
    /// result: same map as [`WangMatcher::calibrated_score`](super::WangMatcher::calibrated_score).
    ///
    /// The index computes prominence on a sparse per-reference tally while
    /// the matcher uses a dense consolidated histogram, so the two paths
    /// can differ marginally on `is_match` near the boundary (documented
    /// at `query`) — the calibrated value of an index-only result carries
    /// that selection bias. Raw fields untouched.
    #[must_use]
    pub fn calibrated_score(&self, r: &super::MatchResult) -> f32 {
        super::calibration::calibrated_wang(r)
    }

    /// Measured heap footprint in bytes: map slots (capacity × key and posting
    /// size + slot overhead) + the shared block of longer posting lists +
    /// `fps` / `r_max` / `live` / `vacant` storage.
    /// O(map size) — call rarely (capacity planning, shard-split decisions),
    /// not per query.
    ///
    /// The hash table is sized from its real layout, so the estimate tracks
    /// the heap to within allocator
    /// rounding on `std`; the `no_std` `BTreeMap` term is coarser. Use for
    /// alerting and sharding, not billing.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        self.catalog.heap_bytes() + self.r_max.capacity() * size_of::<u32>()
    }

    /// Query the index, returning the single best-matching reference.
    ///
    /// Votes are tallied **per reference** (offset `δ = t_ref − t_query`,
    /// matching [`WangMatcher`](super::WangMatcher)), then each candidate
    /// reference is scored independently and the best match that clears
    /// the thresholds is returned as `(ref_id, result)`.
    ///
    /// The result is that of
    /// [`WangMatcher::match_one`](super::WangMatcher::match_one), unless the
    /// hashes of the query have more than 64 postings each on average (and
    /// 16 384 in all). Then the most common of them are left out, and score and
    /// votes count the others. For exact 1:1 scores use [`match_ranked`].
    #[must_use]
    pub fn query(
        &self,
        query: &crate::classical::WangFingerprint,
        cfg: &crate::matching::WangMatchConfig,
    ) -> Option<(usize, MatchResult)> {
        self.query_top_k(query, cfg, 1).into_iter().next()
    }

    /// The `k` highest-ranked references that match, best first.
    ///
    /// The first is what [`query`](Self::query) returns, at the same cost;
    /// the second tells how clear that answer is. Each reference appears at
    /// most once, ranked by score, then prominence, then lowest id. Fewer
    /// than `k` come back when fewer clear the thresholds.
    #[must_use]
    pub fn query_top_k(
        &self,
        query: &crate::classical::WangFingerprint,
        cfg: &crate::matching::WangMatchConfig,
        k: usize,
    ) -> Vec<(usize, MatchResult)> {
        use crate::matching::{TimeOffset, clamp_score};

        if k == 0 || query.hashes.is_empty() || self.is_empty() {
            return Vec::new();
        }

        let Lists { lists, n_keys } = self.catalog.lists(
            query.hashes.iter().map(|h| h.hash),
            budget(query.hashes.len(), WANG_POSTINGS_PER_HASH),
        );
        let needed = votes_needed(cfg.min_votes, cfg.min_score, n_keys);
        let tol = cfg.offset_tolerance_frames as i64;
        // Each vote is an offset and the query hash it comes from.
        let vote = |query_hash, (_, t_ref): (u32, u32)| {
            let t_query = query.hashes[query_hash as usize].t_anchor;
            (i64::from(t_ref) - i64::from(t_query), query_hash)
        };
        let (mut candidates, postings) = Candidates::count(lists, self.catalog.fps.len(), needed);
        let mut gathered: Vec<(i64, u32)> = Vec::new();
        let mut crowding = Crowding::default();

        let q_len = n_keys.max(1) as f32;
        let mut top = Top::new(k);

        // Loop-invariant: the query's largest anchor frame. The prominence
        // below reproduces `WangMatcher`'s dense `[-q_max, +r_max]` span, so
        // this depends only on the query — it used to be recomputed inside
        // the per-candidate loop (an O(Q) scan per candidate).
        let q_max = query.hashes.iter().map(|h| h.t_anchor).max().unwrap_or(0);

        // Reusable scratch for the per-candidate scoring steps (audit §4.2
        // #8): `clear()` retains capacity, so after the first few candidates
        // these stop allocating entirely.
        let mut bin_vec: Vec<(i64, u32)> = Vec::new();
        let mut contrib_indices: Vec<u32> = Vec::new();

        // Most votes first, so that a clear winner ends the search early. Which
        // of two equal results wins is `Top`'s business and does not depend on
        // the order.
        loop {
            let batch = candidates.gather(&postings, &top, n_keys, &mut gathered, vote);
            if batch.is_empty() {
                break;
            }
            for candidate in batch {
                if candidate.is_beaten(&top, n_keys) {
                    break;
                }
                let ref_id = candidate.ref_id;
                let votes = candidate.hits(&mut gathered);
                if !crowding.reaches(needed, tol, votes.iter().map(|&(offset, _)| offset)) {
                    continue;
                }
                // Unstable: nothing below depends on the order within an offset.
                votes.sort_unstable_by_key(|&(offset, _)| offset);
                let votes = &*votes;
                // `matching/mod.rs` documents that a frame-rate mismatch returns
                // `MatchResult::NONE` in all builds. The index stores per-reference
                // rates, so enforce the same rule per candidate — otherwise the
                // `offset.ms` below is converted with the reference rate while the
                // query claims a different one.
                let fps = self
                    .catalog
                    .fps
                    .get(ref_id as usize)
                    .copied()
                    .unwrap_or(62.5);
                if !crate::matching::frames_per_sec_compatible(query.frames_per_sec, fps) {
                    continue;
                }
                // Raw per-offset bin counts (sparse), in offset order — a
                // run-length pass over the δ-sorted votes, so every downstream
                // step (peak search, prominence, plateau selection) is
                // independent of hasher state (audit 67-1).
                bin_vec.clear();
                for &(d, _) in votes {
                    match bin_vec.last_mut() {
                        Some((last, n)) if *last == d => *n += 1,
                        _ => bin_vec.push((d, 1)),
                    }
                }

                // Box-consolidate over every integer centre in the dense span
                // `[-q_max, +r_max]`, including unoccupied offsets (audit F03).
                let r_max = self.r_max.get(ref_id as usize).copied().unwrap_or(0);
                let dmin = -(q_max as i64);
                let dmax = r_max as i64;
                let (peak_votes, peak_off, mode_off, dense_total) =
                    super::consolidate::sparse_wang_box_peak(&bin_vec, tol, dmin, dmax);

                if peak_votes < cfg.min_votes {
                    continue;
                }

                // Dense-range prominence within the sparse index's full span:
                // background mean divides by the full `[-q_max, +r_max]` width,
                // not just occupied-bin centres. Unlike the dense matcher, the
                // sparse index need not truncate spans beyond 10M bins. Retaining
                // those matches preserves the historical long-span index behavior.
                let dense_bins = (q_max as u64 + r_max as u64 + 1) as f32;
                let sum_rest: u64 = dense_total - peak_votes as u64;
                let mean_rest = sum_rest as f32 / (dense_bins - 1.0).max(1.0);
                let prominence = peak_votes as f32 / (mean_rest + 1.0);
                if super::below_threshold(prominence, cfg.min_prominence) {
                    continue;
                }

                // Contrib count: distinct query-hash indices near peak — the
                // δ-sorted votes within `peak_off ± tol` are one contiguous run.
                let lo = votes.partition_point(|&(d, _)| d < peak_off - tol);
                let hi = votes.partition_point(|&(d, _)| d <= peak_off + tol);
                contrib_indices.clear();
                contrib_indices.extend(votes[lo..hi].iter().map(|&(_, qi)| qi));
                contrib_indices.sort_unstable();
                contrib_indices.dedup();
                let score = clamp_score(contrib_indices.len() as f32 / q_len);
                if super::below_threshold(score, cfg.min_score) {
                    continue;
                }
                let anchors = contrib_indices
                    .iter()
                    .map(|&qi| query.hashes[qi as usize].t_anchor);
                let mut moments = MomentCount::default();
                anchors.clone().for_each(|frame| moments.add(frame));
                if !moments.cover(cfg.min_moments, || anchors.collect()) {
                    continue;
                }

                // fps was fetched and compatibility-checked above; the 62.5
                // fallback is defensive only.
                let result = MatchResult {
                    is_match: true,
                    score,
                    votes: peak_votes,
                    prominence,
                    offset: TimeOffset::from_frames(mode_off, fps),
                    time_scale: 1.0,
                };

                top.offer(ref_id as usize, result);
            }
        }

        top.ranked
    }

    /// Return the number of unique hash keys in the index.
    ///
    /// This is **key-space**, not catalog size: the number of hashes with at
    /// least one live posting (keys [`WangIndex::remove`] empties are dropped).
    /// Use [`WangIndex::live_count`] for the number of references.
    #[must_use]
    pub fn len(&self) -> usize {
        self.catalog.postings.len()
    }

    /// Return `true` if the index holds **no hash keys at all**.
    ///
    /// Key-space, like [`WangIndex::len`]. A catalog whose references all
    /// had their hashes stop-listed is non-empty yet has no keys; to test
    /// whether any reference is enrolled, use [`WangIndex::is_empty_catalog`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.catalog.postings.is_empty()
    }

    /// Return `true` if the catalog holds no live references.
    ///
    /// This is the "no tracks enrolled" test; unlike
    /// [`WangIndex::is_empty`] it tracks removals.
    #[must_use]
    pub fn is_empty_catalog(&self) -> bool {
        self.catalog.live_count() == 0
    }
}

/// An in-memory inverted index over several Haitsma fingerprints.
///
/// Uses the same sub-fingerprint LUT strategy as
/// [`HaitsmaMatcher`](super::HaitsmaMatcher): build `u32 → Vec<(ref_id,
/// frame_pos)>` per frame, probe each query frame to discover candidate
/// alignments, then verify the best per-reference BER.
///
/// # Performance
///
/// - **Build:** `O(Σ frames)` — one LUT insertion per frame across all refs.
/// - **Query:** `O(Q + C × overlap)` where `Q` = query frames probed,
///   `C` = candidate refs with LUT hits, `overlap` = BER verification
///   window.
/// - **Memory:** `4 bytes × total_frames` for the per-reference frame
///   clones (BER verification) plus the LUT. Frames are mostly distinct,
///   so the LUT holds close to one hash-table slot per frame, 15 to 30
///   bytes each depending on the table's load.
///   [`HaitsmaIndex::estimated_bytes`] reports the real figure.
///
/// # Scoring note
///
/// Only **exact** sub-fingerprint matches are probed (no bit-flip
/// neighbours). This is faster than the `probe_bit_flips` option on
/// [`HaitsmaMatcher`](super::HaitsmaMatcher) but may miss weaker matches.
/// A verified alignment scores as it does there. Frames of digital silence are
/// not probed: two stretches of it line up at many offsets and say nothing.
pub struct HaitsmaIndex {
    /// Inverted index, 32-bit sub-fingerprint → `(ref_id, frame_pos)`, and
    /// the reference ids.
    catalog: Catalog<(u32, u32)>,
    /// Per-reference frames for BER verification; empty once removed.
    frames: Vec<Vec<u32>>,
}

impl core::fmt::Debug for HaitsmaIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HaitsmaIndex")
            .field("references", &self.catalog.fps.len())
            .field("live_count", &self.catalog.live_count())
            .field("unique_hashes", &self.catalog.postings.len())
            .finish_non_exhaustive()
    }
}

impl HaitsmaIndex {
    /// Build from a slice of Haitsma fingerprints.
    ///
    /// The same as inserting them one after the other into an empty index.
    /// `max_postings_per_hash` is explained at [`insert`](Self::insert).
    ///
    /// # Panics
    ///
    /// Panics if `refs.len()` exceeds 2^31.
    #[must_use]
    pub fn build(
        refs: &[crate::classical::HaitsmaFingerprint],
        max_postings_per_hash: u32,
    ) -> Self {
        let mut index = Self {
            // Nearly every frame is one of its own.
            catalog: Catalog::with_capacity(
                refs.len(),
                refs.iter().map(|r| r.frames.len()).sum::<usize>() / 2,
            ),
            frames: Vec::with_capacity(refs.len()),
        };
        for fp in refs {
            index.push(fp, max_postings_per_hash);
        }
        index.catalog.trim();
        index
    }

    /// Append one fingerprint to the catalog, returning its stable `ref_id`.
    ///
    /// A sub-fingerprint that occurs more than `max_postings_per_hash` times
    /// in `fp` (silence, DC, a steady tone) cannot start an alignment; the
    /// limit counts within this fingerprint only, as in [`WangIndex::insert`].
    /// It still counts in the bit error rate of an alignment found through
    /// other frames.
    ///
    /// The reference's full frame vector is cloned for BER verification;
    /// on vacated-slot reuse the old vector is replaced, freeing the previous
    /// allocation. Ids of live references never change.
    ///
    /// # Performance
    ///
    /// `O(F log F)` for `F` frames: a sort to count them and one LUT lookup
    /// each.
    ///
    /// # Panics
    ///
    /// Panics if the catalog already holds 2^31 references (same
    /// bound [`HaitsmaIndex::build`] enforces).
    pub fn insert(
        &mut self,
        fp: &crate::classical::HaitsmaFingerprint,
        max_postings_per_hash: u32,
    ) -> usize {
        self.catalog.reserve(fp.frames.len());
        self.push(fp, max_postings_per_hash)
    }

    /// [`insert`](Self::insert) without making room first.
    fn push(
        &mut self,
        fp: &crate::classical::HaitsmaFingerprint,
        max_postings_per_hash: u32,
    ) -> usize {
        let ref_id = self.catalog.insert(
            fp.frames_per_sec,
            |rid| frame_postings(rid, &fp.frames),
            max_postings_per_hash,
        );
        store_at(&mut self.frames, ref_id, fp.frames.clone());
        ref_id
    }

    /// Erase all postings for `ref_id`. Returns `false` if the id is
    /// out of range or already vacant (no-op).
    ///
    /// Removal is physical: postings are deleted from every LUT list **and**
    /// the reference's frame vector is freed immediately (replaced with an
    /// empty `Vec`), so the per-ref frame clone (`4 bytes × frames`) is
    /// returned on erase.
    /// `query` needs no liveness guard; throughput is bit-identical before
    /// and after removes. Ids of live references never shift.
    ///
    /// # Performance
    ///
    /// `O(F log F)` for a reference of `F` frames: its postings can only
    /// live under its own frame values (the LUT key *is* the frame), which
    /// the index already keeps for BER verification, so only those lists
    /// are visited, each once — not the whole LUT. Keys the removal empties
    /// are dropped (see [`HaitsmaIndex::len`]).
    pub fn remove(&mut self, ref_id: usize) -> bool {
        self.remove_many(&[ref_id]) == 1
    }

    /// Erase many references (plus their frame vectors). Returns the number
    /// of ids actually erased. Each reference's postings are found through
    /// its own frames, as in [`HaitsmaIndex::remove`], so the cost is the
    /// erased references' frame count, not the LUT size. Vacated ids are
    /// stacked largest first (smallest reused first — documented).
    pub fn remove_many(&mut self, ref_ids: &[usize]) -> usize {
        let dead = self.catalog.vacate(ref_ids);
        self.catalog.erase_vacated_keys(&dead, &mut self.frames);
        dead.len()
    }

    /// Append many fingerprints, returning their stable `ref_id`s in order.
    /// Reserves LUT capacity once for the whole batch; per-fingerprint
    /// semantics identical to [`HaitsmaIndex::insert`].
    pub fn insert_many(
        &mut self,
        fps: &[crate::classical::HaitsmaFingerprint],
        max_postings_per_hash: u32,
    ) -> Vec<usize> {
        self.catalog
            .reserve(fps.iter().map(|f| f.frames.len()).sum());
        let mut ids = Vec::with_capacity(fps.len());
        for fp in fps {
            ids.push(self.push(fp, max_postings_per_hash));
        }
        ids
    }

    /// Live reference count (excludes ids erased by [`HaitsmaIndex::remove`]).
    /// O(1) — maintained incrementally.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.catalog.live_count()
    }

    /// Estimated P(same recording | evidence) for a
    /// [`HaitsmaIndex::query`] result: same map as
    /// [`HaitsmaMatcher::calibrated_score`](super::HaitsmaMatcher::calibrated_score).
    ///
    /// Raw fields untouched.
    #[must_use]
    pub fn calibrated_score(&self, r: &super::MatchResult) -> f32 {
        super::calibration::calibrated_haitsma(r)
    }

    /// Measured heap footprint in bytes: map slots + the shared block of
    /// longer posting lists + per-reference frame vectors (capacity × 4
    /// bytes) + `fps` / `live` / `vacant` storage. O(map size) — call
    /// rarely, not per query. Tracks the heap to within
    /// allocator rounding on `std` (see [`WangIndex::estimated_bytes`]); for
    /// alerting and sharding, not billing.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let frames: usize = self.frames.iter().map(Vec::capacity).sum();
        self.catalog.heap_bytes()
            + self.frames.capacity() * size_of::<Vec<u32>>()
            + frames * size_of::<u32>()
    }

    /// Query the index, returning the best-matching `(ref_id, result)`.
    ///
    /// For each query frame, probes the LUT to gather candidate
    /// `(ref_id, delta)` pairs. Each candidate reference is then verified
    /// with the exact-BER path at up to the 8 most-hit candidate offsets
    /// (a repeated motif can concentrate hits at a wrong offset while the
    /// true alignment has the better BER). At most 4 096 references are
    /// verified, those with the most hits at one offset.
    ///
    /// Only exact sub-fingerprint matches are probed (no bit-flips in
    /// the index path — use [`match_ranked`] with explicit
    /// `probe_bit_flips` when recall under codec distortion matters).
    #[must_use]
    pub fn query(
        &self,
        query: &crate::classical::HaitsmaFingerprint,
        cfg: &crate::matching::HaitsmaMatchConfig,
    ) -> Option<(usize, MatchResult)> {
        self.query_top_k(query, cfg, 1).into_iter().next()
    }

    /// The `k` highest-ranked references that match, best first.
    ///
    /// The first is what [`query`](Self::query) returns, at the same cost;
    /// the second tells how clear that answer is. Each reference appears at
    /// most once, ranked by score, then prominence, then lowest id. Fewer
    /// than `k` come back when fewer clear the thresholds.
    #[must_use]
    pub fn query_top_k(
        &self,
        query: &crate::classical::HaitsmaFingerprint,
        cfg: &crate::matching::HaitsmaMatchConfig,
        k: usize,
    ) -> Vec<(usize, MatchResult)> {
        use super::haitsma::{BestAlignment, informative_frames, overlap_at};

        let q_frames = &query.frames;
        let q_len = q_frames.len();
        // A silent / constant / short-period query is not evidence of
        // identity (see `HaitsmaMatcher`); stop before probing the LUT.
        if k == 0 || q_len == 0 || self.is_empty() || !informative_frames(q_frames) {
            return Vec::new();
        }

        let min_overlap = cfg.min_overlap_frames as usize;

        // 1. Gather candidate `(ref_id, delta, hits)` entries from LUT
        //    probes as one flat list (capped like the other index queries),
        //    one hit each, then sort and merge: equal `(ref_id, delta)`
        //    pairs collapse in place into one entry carrying their hit
        //    count, and each reference's candidates become one contiguous
        //    group. This replaces a `(ref, delta) → hits` map plus a
        //    `ref → Vec` map (one allocation per candidate reference).
        type Candidate = (u32, i64, u32);
        let mut candidates: Vec<Candidate> = Vec::with_capacity(q_len);
        let found = self
            .catalog
            .lists(q_frames.iter().copied(), MAX_VOTES_PER_QUERY);
        for (q_pos, list) in found.lists {
            // Silence on both sides is no evidence (see `BestAlignment`), and two
            // silent stretches line up at a hundred offsets, which would crowd out
            // the alignments worth verifying.
            if q_frames[q_pos as usize] == 0 {
                continue;
            }
            for &(ref_id, r_pos) in list {
                let delta = i64::from(r_pos) - i64::from(q_pos);
                let overlap = overlap_at(q_len, self.frames[ref_id as usize].len(), delta);
                if overlap >= min_overlap {
                    candidates.push((ref_id, delta, 1));
                }
            }
        }

        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_unstable();
        candidates.dedup_by(|hit, kept| {
            let same = (hit.0, hit.1) == (kept.0, kept.1);
            if same {
                kept.2 += hit.2;
            }
            same
        });

        // 2. For each candidate reference, verify up to
        //    `MAX_DELTAS_PER_REF` best-hit alignments with exact BER and
        //    keep the best rate.
        //
        //    Verifying only the single most-hit delta biased the score:
        //    a repeated motif can concentrate LUT hits at a wrong offset
        //    while the true alignment (fewer bit-exact frames under
        //    codec noise) has a far better BER. Verification order is
        //    (hits desc, |δ| asc, δ asc) so it is independent of hash
        //    state.
        const MAX_DELTAS_PER_REF: usize = 8;

        // The reference with the most hits at one offset is the likeliest
        // match, so it is verified first: the rate it reaches is the limit
        // the others are abandoned at. The order changes only the work, not
        // the result, because `Top` breaks ties by id and the limit below
        // always lets a tie through.
        let mut groups: Vec<(u32, &[Candidate])> = candidates
            .chunk_by(|a, b| a.0 == b.0)
            .map(|group| (group.iter().map(|c| c.2).max().unwrap_or(0), group))
            .collect();
        groups.sort_unstable_by_key(|&(hits, group)| (core::cmp::Reverse(hits), group[0].0));

        // Without a match every candidate is verified, and on a large catalog
        // most share a single frame with the query by chance. One true match
        // in 14 shares no more than that either (measured on 143 recordings at
        // ten seconds), so they cannot be skipped outright; but past this many
        // references the ones with the fewest hits are.
        const MAX_VERIFIED: usize = 4096;
        groups.truncate(MAX_VERIFIED);

        let mut top = Top::new(k);
        // An alignment is of use only if it is a match and scores no lower
        // than the `k`-th best reference so far, so verification starts from
        // those limits instead of from nothing. Results are compared as `f32`;
        // the slack is several times that rounding, and `Top` decides.
        const SLACK: f64 = 1e-6;
        let max_ber = f64::from(cfg.max_ber) * (1.0 + SLACK);
        let mut deltas: Vec<(i64, u32)> = Vec::new();

        for (_, group) in groups {
            let ref_id = group[0].0 as usize;
            let r_frames = &self.frames[ref_id];
            // The matcher contract (matching/mod.rs) requires both
            // fingerprints to share a frame rate; a mismatch is no match.
            let ref_fps = self.catalog.fps[ref_id];
            if !crate::matching::frames_per_sec_compatible(query.frames_per_sec, ref_fps) {
                continue;
            }
            // Same low-information screen `HaitsmaMatcher` applies to the
            // whole reference: a silent / constant / short-period reference
            // aligns with itself everywhere, so a near-zero BER against it
            // is not evidence. (Overlap-level screening below skips runs
            // shorter than 32 frames, so a short query used to "match" such
            // a reference with score 1.0.) The scan stops after a few
            // frames on real audio.
            if !informative_frames(r_frames) {
                continue;
            }
            deltas.clear();
            deltas.extend(group.iter().map(|&(_, delta, n)| (delta, n)));
            let order = |&(d1, h1): &(i64, u32), &(d2, h2): &(i64, u32)| {
                h2.cmp(&h1)
                    .then_with(|| d1.abs().cmp(&d2.abs()))
                    .then_with(|| d1.cmp(&d2))
            };
            if deltas.len() > MAX_DELTAS_PER_REF {
                deltas.select_nth_unstable_by(MAX_DELTAS_PER_REF, order);
                deltas.truncate(MAX_DELTAS_PER_REF);
            }
            deltas.sort_unstable_by(order);

            let least = f64::from(cfg.min_significance);
            let least = least - least.abs() * SLACK;
            let mut alignment = BestAlignment::above(q_frames, r_frames, least, max_ber);
            if let Some(worst) = top.kth() {
                alignment.require_score(worst.score, (q_len, r_frames.len()));
            }
            for &(delta, _hits) in &deltas {
                alignment.consider(q_frames, r_frames, delta, min_overlap);
            }
            if !alignment.found() {
                continue;
            }
            let result = alignment.result((q_len, r_frames.len()), ref_fps, cfg);
            if result.is_match {
                top.offer(ref_id, result);
            }
        }

        top.ranked
    }

    /// Return the number of unique sub-fingerprints (LUT keys) in the
    /// index.
    ///
    /// Key-space, not catalog size: sub-fingerprints with at least one live
    /// posting (keys [`HaitsmaIndex::remove`] empties are dropped). Use
    /// [`HaitsmaIndex::live_count`] for the reference count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.catalog.postings.len()
    }

    /// Return `true` if the index holds **no LUT keys at all**.
    ///
    /// Key-space, like [`HaitsmaIndex::len`]; use
    /// [`HaitsmaIndex::is_empty_catalog`] for the liveness test.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.catalog.postings.is_empty()
    }

    /// Return `true` if the catalog holds no live references.
    #[must_use]
    pub fn is_empty_catalog(&self) -> bool {
        self.catalog.live_count() == 0
    }
}

/// An in-memory inverted index over several Panako fingerprints.
///
/// Uses the same 2-D Hough accumulator strategy as
/// [`PanakoMatcher`](super::PanakoMatcher) but across the combined
/// reference set for efficient 1:N lookups.
///
/// # Performance
///
/// - **Build:** `O(Σ hashes)` — one map insertion per triplet hash.
/// - **Query:** `O(Q × avg_postings + C)` where `C` = candidate refs
///   that received votes, each scored via Hough peak extraction.
/// - **Memory:** as [`WangIndex`], with 12-byte postings: 20 to 39 bytes
///   for a hash that occurs once.
///
/// A reference is scored exactly as [`PanakoMatcher`](super::PanakoMatcher)
/// scores it, by the same code.
pub struct PanakoIndex {
    /// Inverted index, hash → `(ref_id, t_anchor, t_c)`, and the reference
    /// ids.
    catalog: Catalog<(u32, u32, u32)>,
}

impl core::fmt::Debug for PanakoIndex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PanakoIndex")
            .field("references", &self.catalog.fps.len())
            .field("live_count", &self.catalog.live_count())
            .field("unique_hashes", &self.catalog.postings.len())
            .finish_non_exhaustive()
    }
}

impl PanakoIndex {
    /// Build from a slice of Panako fingerprints.
    ///
    /// The same as inserting them one after the other into an empty index.
    /// `max_postings_per_hash` is explained at [`WangIndex::insert`].
    ///
    /// # Panics
    ///
    /// Panics if `refs.len()` exceeds 2^31.
    #[must_use]
    pub fn build(refs: &[crate::classical::PanakoFingerprint], max_postings_per_hash: u32) -> Self {
        let mut index = Self {
            catalog: Catalog::with_capacity(
                refs.len(),
                landmark_keys(refs.iter().map(|r| r.hashes.len()).sum()),
            ),
        };
        for fp in refs {
            index.push(fp, max_postings_per_hash);
        }
        index.catalog.trim();
        index
    }

    /// Append one fingerprint to the catalog, returning its stable `ref_id`.
    ///
    /// `max_postings_per_hash`, the reuse of ids and the cost are as in
    /// [`WangIndex::insert`]. Ids of live references never change.
    ///
    /// # Panics
    ///
    /// Panics if the catalog already holds 2^31 references (same
    /// bound [`PanakoIndex::build`] enforces).
    pub fn insert(
        &mut self,
        fp: &crate::classical::PanakoFingerprint,
        max_postings_per_hash: u32,
    ) -> usize {
        self.catalog.reserve(fp.hashes.len());
        self.push(fp, max_postings_per_hash)
    }

    /// [`insert`](Self::insert) without making room first.
    fn push(
        &mut self,
        fp: &crate::classical::PanakoFingerprint,
        max_postings_per_hash: u32,
    ) -> usize {
        self.catalog.insert(
            fp.frames_per_sec,
            |rid| {
                fp.hashes
                    .iter()
                    .map(move |h| (h.hash, (rid, h.t_anchor, h.t_c)))
            },
            max_postings_per_hash,
        )
    }

    /// Erase all postings for `ref_id`. Returns `false` if the id is
    /// out of range or already vacant (no-op).
    ///
    /// Removal is physical (postings are deleted from every list, not just
    /// flagged), so `query` needs no liveness guard and its throughput is
    /// bit-identical before and after removes. Ids of live references never
    /// shift.
    ///
    /// # Performance
    ///
    /// As [`WangIndex::remove`]: one pass over the map.
    pub fn remove(&mut self, ref_id: usize) -> bool {
        self.remove_many(&[ref_id]) == 1
    }

    /// Erase many references at once. Returns the number of ids actually
    /// erased. See [`WangIndex::remove_many`] for the cost and the order in
    /// which ids are reused.
    pub fn remove_many(&mut self, ref_ids: &[usize]) -> usize {
        let dead = self.catalog.vacate(ref_ids);
        self.catalog.erase_vacated(&dead);
        dead.len()
    }

    /// Append many fingerprints, returning their stable `ref_id`s in order.
    /// Reserves map capacity once for the whole batch; per-fingerprint
    /// semantics identical to [`PanakoIndex::insert`].
    pub fn insert_many(
        &mut self,
        fps: &[crate::classical::PanakoFingerprint],
        max_postings_per_hash: u32,
    ) -> Vec<usize> {
        self.catalog
            .reserve(fps.iter().map(|f| f.hashes.len()).sum());
        let mut ids = Vec::with_capacity(fps.len());
        for fp in fps {
            ids.push(self.push(fp, max_postings_per_hash));
        }
        ids
    }

    /// Live reference count (excludes ids erased by [`PanakoIndex::remove`]).
    /// O(1) — maintained incrementally.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.catalog.live_count()
    }

    /// Estimated P(same recording | evidence) for a [`PanakoIndex::query`]
    /// result: same map as [`PanakoMatcher::calibrated_score`](super::PanakoMatcher::calibrated_score).
    /// Raw fields untouched.
    #[must_use]
    pub fn calibrated_score(&self, r: &super::MatchResult) -> f32 {
        super::calibration::calibrated_panako(r)
    }

    /// Measured heap footprint in bytes: map slots + the shared block of
    /// longer posting lists + `fps` / `live` / `vacant` storage. O(map size) — call
    /// rarely, not per query. Tracks the heap to within
    /// allocator rounding on `std` (see [`WangIndex::estimated_bytes`]); for
    /// alerting and sharding, not billing.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        self.catalog.heap_bytes()
    }

    /// Query the index, returning the best-matching `(ref_id, result)`.
    ///
    /// Uses a per-reference 2-D Hough accumulator (scale × offset)
    /// across the shared inverted index. Vote tallies are per-reference;
    /// the best reference that clears thresholds wins.
    ///
    /// The result is that of
    /// [`PanakoMatcher::match_one`](super::PanakoMatcher), unless the hashes of
    /// the query have more than 32 postings each on average (and 16 384 in all).
    /// Then the most common of them are left out, and score and votes count the
    /// others.
    #[must_use]
    pub fn query(
        &self,
        query: &crate::classical::PanakoFingerprint,
        cfg: &crate::matching::PanakoMatchConfig,
    ) -> Option<(usize, MatchResult)> {
        self.query_top_k(query, cfg, 1).into_iter().next()
    }

    /// The `k` highest-ranked references that match, best first.
    ///
    /// The first is what [`query`](Self::query) returns, at the same cost;
    /// the second tells how clear that answer is. Each reference appears at
    /// most once, ranked by score, then prominence, then lowest id. Fewer
    /// than `k` come back when fewer clear the thresholds.
    #[must_use]
    pub fn query_top_k(
        &self,
        query: &crate::classical::PanakoFingerprint,
        cfg: &crate::matching::PanakoMatchConfig,
        k: usize,
    ) -> Vec<(usize, MatchResult)> {
        // Normalize (clone) so a degenerate scale grid can't poison the
        // Hough accumulator with 0/∞/NaN bin widths — same treatment as
        // `PanakoMatcher::new`.
        let cfg = super::panako::normalize_config(cfg.clone());

        if k == 0 || query.hashes.is_empty() || self.is_empty() {
            return Vec::new();
        }

        let Lists { lists, n_keys } = self.catalog.lists(
            query.hashes.iter().map(|h| h.hash),
            budget(query.hashes.len(), PANAKO_POSTINGS_PER_HASH),
        );
        let needed = votes_needed(cfg.min_votes, cfg.min_score, n_keys);
        let hit = |query, (_, t_anchor, t_c): (u32, u32, u32)| Hit {
            query,
            reference: (t_anchor, t_c),
        };
        let (mut candidates, postings) = Candidates::count(lists, self.catalog.fps.len(), needed);
        let mut gathered: Vec<Hit> = Vec::new();

        let mut aligner = Aligner::new(&query.hashes, &cfg);
        let mut top = Top::new(k);
        // As in `WangIndex::query_top_k`.
        loop {
            let batch = candidates.gather(&postings, &top, n_keys, &mut gathered, hit);
            if batch.is_empty() {
                break;
            }
            for candidate in batch {
                if candidate.is_beaten(&top, n_keys) {
                    break;
                }
                // Frame-rate mismatch → no match, as in every matcher
                // (`matching/mod.rs`).
                let fps = self.catalog.fps[candidate.ref_id as usize];
                if !crate::matching::frames_per_sec_compatible(query.frames_per_sec, fps) {
                    continue;
                }
                let to_beat = top.kth().map_or(0.0, |worst| worst.score);
                let hits = candidate.hits(&mut gathered);
                if let Some(result) = aligner.align(hits, n_keys, fps, to_beat) {
                    top.offer(candidate.ref_id as usize, result);
                }
            }
        }

        top.ranked
    }

    /// Return the number of unique hash keys in the index.
    ///
    /// This is **key-space**, not catalog size: the number of hashes with at
    /// least one live posting (keys [`PanakoIndex::remove`] empties are dropped).
    /// Use [`PanakoIndex::live_count`] for the number of references.
    #[must_use]
    pub fn len(&self) -> usize {
        self.catalog.postings.len()
    }

    /// Return `true` if the index holds **no hash keys at all**.
    ///
    /// Key-space, like [`PanakoIndex::len`]. A catalog whose references all
    /// had their hashes stop-listed is non-empty yet has no keys; to test
    /// whether any reference is enrolled, use [`PanakoIndex::is_empty_catalog`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.catalog.postings.is_empty()
    }

    /// Return `true` if the catalog holds no live references.
    ///
    /// This is the "no tracks enrolled" test; unlike
    /// [`PanakoIndex::is_empty`] it tracks removals.
    #[must_use]
    pub fn is_empty_catalog(&self) -> bool {
        self.catalog.live_count() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, WangFingerprint};
    use crate::matching::{HaitsmaMatchConfig, PanakoMatchConfig, WangMatchConfig, WangMatcher};
    use alloc::vec;

    // --- match_best / match_ranked ---

    // ── Rayon parallel matching (audit C5) ──
    //
    // par_match_best / par_match_ranked must produce results identical
    // to their sequential counterparts, including deterministic tie
    // resolution (lowest ref id) and preserved ranking order.

    #[cfg(feature = "rayon")]
    #[test]
    fn par_match_ranked_equals_sequential() {
        let cfg = WangMatchConfig {
            min_votes: 0,
            min_score: -1.0,
            min_prominence: -1.0,
            ..Default::default()
        };
        let matcher = WangMatcher::new(cfg);
        let query = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        // Distinct scores per ref: each ref shares more anchors with the
        // query as the offset grows.
        let refs: Vec<WangFingerprint> = (0..64u32)
            .map(|i| {
                let mut anchors: Vec<u32> = (0..(8u32 + i % 9)).map(|k| 10 + k * 10).collect();
                anchors.extend((1000..1000 + i * 13).map(|t| t % 5000));
                mk(&anchors, 1)
            })
            .collect();

        let seq = match_ranked(&matcher, &query, &refs);
        let par = par_match_ranked(&matcher, &query, &refs);
        assert_eq!(par, seq, "parallel ranking must match sequential exactly");
        assert_eq!(par.len(), refs.len());
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn par_match_best_equals_sequential() {
        let cfg = WangMatchConfig {
            min_votes: 0,
            min_score: -1.0,
            min_prominence: -1.0,
            ..Default::default()
        };
        let matcher = WangMatcher::new(cfg);
        let query = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let refs: Vec<WangFingerprint> = (0..64u32)
            .map(|i| {
                let mut anchors: Vec<u32> = (0..(8u32 + i % 9)).map(|k| 10 + k * 10).collect();
                anchors.extend((1000..1000 + i * 13).map(|t| t % 5000));
                mk(&anchors, 1)
            })
            .collect();

        let seq = match_best(&matcher, &query, &refs);
        let par = par_match_best(&matcher, &query, &refs);
        assert_eq!(par, seq, "parallel best must match sequential exactly");
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn par_match_best_tie_resolves_to_lowest_ref_id() {
        let cfg = WangMatchConfig {
            min_votes: 0,
            min_score: -1.0,
            min_prominence: -1.0,
            ..Default::default()
        };
        let matcher = WangMatcher::new(cfg);
        let fp = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let refs = alloc::vec![fp.clone(), fp.clone(), fp.clone()];
        for _ in 0..8 {
            let (id, res) =
                par_match_best(&matcher, &fp, &refs).expect("identical references must match");
            assert_eq!(id, 0, "perfect-score tie must resolve to ref 0");
            assert!(res.is_match);
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn par_match_empty_and_no_match() {
        let cfg = WangMatchConfig::default();
        let matcher = WangMatcher::new(cfg);
        let fp = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        assert!(par_match_best(&matcher, &fp, &[]).is_none());
        assert!(par_match_ranked(&matcher, &fp, &[]).is_empty());

        // No reference matches (unrelated hashes) → best is None and
        // ranked returns only non-matches.
        let unrelated = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 9_000);
        let refs = alloc::vec![mk(&[10, 20, 30, 40, 50, 60, 70, 80], 5_000)];
        assert!(par_match_best(&matcher, &unrelated, &refs).is_none());
        assert_eq!(par_match_ranked(&matcher, &unrelated, &refs).len(), 1);
    }

    #[test]
    fn match_ranked_empty_refs() {
        let cfg = WangMatchConfig {
            min_votes: 0,
            ..Default::default()
        };
        let m = WangMatcher::new(cfg);
        let fp = WangFingerprint {
            hashes: alloc::vec![],
            frames_per_sec: 62.5,
        };
        let results = match_ranked(&m, &fp, &[]);
        assert!(results.is_empty());
    }

    #[test]
    fn match_ranked_returns_all() {
        let cfg = WangMatchConfig {
            min_votes: 0,
            min_score: -1.0,
            min_prominence: -1.0,
            ..Default::default()
        };
        let m = WangMatcher::new(cfg);
        let fp = WangFingerprint {
            hashes: alloc::vec![],
            frames_per_sec: 62.5,
        };
        let refs = alloc::vec![fp.clone(), fp.clone(), fp.clone()];
        let results = match_ranked(&m, &fp, &refs);
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn match_best_returns_is_match() {
        let cfg = WangMatchConfig {
            min_votes: 0,
            min_score: -1.0,
            min_prominence: -1.0,
            ..Default::default()
        };
        let m = WangMatcher::new(cfg);
        let fp = WangFingerprint {
            hashes: alloc::vec![],
            frames_per_sec: 62.5,
        };
        let refs = alloc::vec![fp.clone()];
        assert!(match_best(&m, &fp, &refs).is_none());
    }

    #[test]
    fn match_ranked_is_sorted_by_score() {
        let cfg = WangMatchConfig::default();
        let m = WangMatcher::new(cfg);

        // Build 50 synthetic refs + query.
        let query = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let refs: Vec<WangFingerprint> = (0..50u32)
            .map(|i| mk(&[10, 20, 30, 40, 50, 60, 70, 80], i + 1))
            .collect();

        let results = match_ranked(&m, &query, &refs);
        assert_eq!(results.len(), 50);
        // Results must be sorted descending by score.
        for w in results.windows(2) {
            let (_, a) = &w[0];
            let (_, b) = &w[1];
            assert!(
                a.score >= b.score || (a.score - b.score).abs() < 1e-6,
                "not sorted: {} (score {}) before {} (score {})",
                w[0].0,
                a.score,
                w[1].0,
                b.score
            );
        }
    }

    /// Build a synthetic Wang fingerprint helper.
    fn mk(anchors: &[u32], hash_offset: u32) -> WangFingerprint {
        use crate::classical::WangHash;
        WangFingerprint {
            hashes: anchors
                .iter()
                .enumerate()
                .map(|(i, &t)| WangHash {
                    hash: (i as u32).wrapping_add(hash_offset),
                    t_anchor: t,
                })
                .collect(),
            frames_per_sec: 62.5,
        }
    }

    // --- WangIndex ---

    #[test]
    fn wang_index_returns_correct_ref_id() {
        let r0 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let r1 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 1_000);
        let r2 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 2_000);
        let refs = alloc::vec![r0, r1, r2.clone()];
        let index = WangIndex::build(&refs, 100);
        let cfg = WangMatchConfig::default();

        let (id, res) = index
            .query(&r2, &cfg)
            .expect("query identical to reference 2 must match");
        assert_eq!(id, 2, "must identify reference 2");
        assert!(res.is_match);
        assert_eq!(res.offset.frames, 0);
    }

    #[test]
    fn wang_index_recovers_offset_and_ref_id() {
        let r0 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let r1 = mk(&[60, 70, 80, 90, 100, 110, 120, 130], 1_000);
        let refs = alloc::vec![r0, r1];
        let index = WangIndex::build(&refs, 100);
        let cfg = WangMatchConfig::default();

        let query = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 1_000);
        let (id, res) = index.query(&query, &cfg).expect("must match reference 1");
        assert_eq!(id, 1);
        assert_eq!(res.offset.frames, 50);
    }

    #[test]
    fn wang_index_no_match_for_unrelated_query() {
        let r0 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let refs = alloc::vec![r0];
        let index = WangIndex::build(&refs, 100);
        let cfg = WangMatchConfig::default();
        let query = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 9_000);
        assert!(index.query(&query, &cfg).is_none());
    }

    #[test]
    fn wang_index_len_and_empty() {
        let refs = alloc::vec![mk(&[10, 20, 30], 0)];
        let index = WangIndex::build(&refs, 100);
        assert!(!index.is_empty());
        assert_eq!(index.len(), 3); // 3 unique hashes (by anchor idx)
    }

    // --- HaitsmaIndex ---

    fn mk_haitsma_fp(frames: &[u32], fps: f32) -> HaitsmaFingerprint {
        HaitsmaFingerprint {
            frames: frames.to_vec(),
            frames_per_sec: fps,
        }
    }

    #[test]
    fn haitsma_index_rejects_silent_and_repeated_queries() {
        // A posting limit far above the frame count keeps the stop-hash
        // pruning from hiding the problem: only the guard can reject these.
        let real: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B1) ^ 0x1234_5678)
            .collect();
        let cases: Vec<(&str, Vec<u32>)> = vec![
            ("silence", vec![0; 400]),
            ("all ones", vec![u32::MAX; 400]),
            ("alternating", (0..400).map(|i| i as u32 % 2).collect()),
            (
                "period 3",
                (0..400)
                    .map(|i| [0xAAAA_AAAA_u32, 0x5555_5555, 0][i % 3])
                    .collect(),
            ),
        ];
        let cfg = HaitsmaMatchConfig::default();
        for (name, frames) in cases {
            let degenerate = mk_haitsma_fp(&frames, 78.125);
            // Catalogue holds the degenerate clip itself AND a real clip.
            let index =
                HaitsmaIndex::build(&[degenerate.clone(), mk_haitsma_fp(&real, 78.125)], 10_000);
            assert!(
                index.query(&degenerate, &cfg).is_none(),
                "{name}: degenerate query must not match"
            );
        }
    }

    #[test]
    fn haitsma_index_still_finds_real_content_beside_a_silent_reference() {
        let real: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B1) ^ 0x1234_5678)
            .collect();
        let silent = mk_haitsma_fp(&vec![0; 600], 78.125);
        let index = HaitsmaIndex::build(&[silent, mk_haitsma_fp(&real, 78.125)], 10_000);
        let query = mk_haitsma_fp(&real[100..500], 78.125);
        let (id, r) = index
            .query(&query, &HaitsmaMatchConfig::default())
            .expect("real excerpt must match");
        assert_eq!(id, 1);
        assert!(r.is_match);
        assert_eq!(r.offset.frames, 100);
        assert_eq!(r.score, 1.0);
    }

    #[test]
    fn haitsma_index_self_match() {
        let ref_frames: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(0x01010101))
            .collect();
        let fp = mk_haitsma_fp(&ref_frames, 78.125);
        let refs = alloc::vec![fp.clone()];
        let index = HaitsmaIndex::build(&refs, 100);
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };

        let (id, res) = index.query(&fp, &cfg).expect("self-match must succeed");
        assert_eq!(id, 0);
        assert!(res.is_match);
        assert_eq!(res.offset.frames, 0);
        assert!((res.score - 1.0).abs() < 0.001, "score={}", res.score);
    }

    #[test]
    fn haitsma_index_identifies_correct_ref() {
        let r0: Vec<u32> = (0..600).map(|i| (i as u32).wrapping_mul(7919)).collect();
        let r1: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761))
            .collect();
        let r2: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(1_030_301))
            .collect();

        let refs = alloc::vec![
            mk_haitsma_fp(&r0, 78.125),
            mk_haitsma_fp(&r1, 78.125),
            mk_haitsma_fp(&r2, 78.125),
        ];
        let index = HaitsmaIndex::build(&refs, 100);
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };

        let (id, _res) = index.query(&refs[1], &cfg).expect("must find reference 1");
        assert_eq!(id, 1);
    }

    #[test]
    fn haitsma_index_no_match_unrelated() {
        // Use large, well-separated constants so the two sets share
        // no coincidental 32-bit frame values.
        let r0: Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(7919).wrapping_add(0xA000_0000))
            .collect();
        let refs = alloc::vec![mk_haitsma_fp(&r0, 78.125)];
        let index = HaitsmaIndex::build(&refs, 100);
        let cfg = HaitsmaMatchConfig::default();

        let unrelated: Vec<u32> = (0..600)
            .map(|i| {
                (i as u32)
                    .wrapping_mul(0xDEAD_BEEF)
                    .wrapping_add(0x5000_0000)
            })
            .collect();
        let q = mk_haitsma_fp(&unrelated, 78.125);
        assert!(
            index.query(&q, &cfg).is_none(),
            "unrelated query must not match"
        );
    }

    #[test]
    fn haitsma_index_offset_recovery() {
        let ref_frames: Vec<u32> = (0..800).map(|i| (i as u32).wrapping_mul(7919)).collect();
        // Query = reference frames 100..500
        let query_frames: Vec<u32> = ref_frames[100..500].to_vec();
        let refs = alloc::vec![mk_haitsma_fp(&ref_frames, 78.125)];
        let index = HaitsmaIndex::build(&refs, 100);
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 200,
            ..Default::default()
        };

        let (_id, res) = index
            .query(&mk_haitsma_fp(&query_frames, 78.125), &cfg)
            .expect("must find offset sub-sequence");
        assert_eq!(
            res.offset.frames, 100,
            "offset must be +100, got {}",
            res.offset.frames
        );
    }

    #[test]
    fn haitsma_index_empty_refs_returns_none() {
        let index = HaitsmaIndex::build(&[], 100);
        let cfg = HaitsmaMatchConfig::default();
        let q = mk_haitsma_fp(&[1, 2, 3, 4, 5], 78.125);
        assert!(index.query(&q, &cfg).is_none());
        assert!(index.is_empty());
    }

    #[test]
    fn haitsma_index_stop_hash_prune() {
        // The limit is per reference: a frame that repeats within one is left
        // out, a frame that two references share is not.
        let shared = 0xABCD_EF01u32;
        let r0 = mk_haitsma_fp(&[shared, 0x1111_1111, 0x2222_2222], 78.125);
        let r1 = mk_haitsma_fp(&[shared, 0x3333_3333, 0x4444_4444], 78.125);
        let r2 = mk_haitsma_fp(&[0x5555_5555, 0x5555_5555, 0x6666_6666], 78.125);
        let index = HaitsmaIndex::build(&[r0, r1, r2], 1);
        assert_eq!(index.len(), 6);
    }

    // --- PanakoIndex ---

    fn mk_panako_fp(triples: &[(u32, u32, u32)], hash_offset: u32) -> PanakoFingerprint {
        use crate::classical::PanakoHash;
        PanakoFingerprint {
            hashes: triples
                .iter()
                .enumerate()
                .map(|(i, &(ta, _, tc))| PanakoHash {
                    hash: (i as u32).wrapping_add(hash_offset),
                    t_anchor: ta,
                    t_c: tc,
                })
                .collect(),
            frames_per_sec: 62.5,
        }
    }

    #[test]
    fn panako_index_self_match() {
        let fp = mk_panako_fp(
            &[
                (10, 20, 30),
                (50, 60, 70),
                (90, 100, 110),
                (130, 140, 150),
                (170, 180, 190),
                (210, 220, 230),
                (250, 260, 270),
                (290, 300, 310),
            ],
            0,
        );
        let refs = alloc::vec![fp.clone()];
        let index = PanakoIndex::build(&refs, 100);
        let cfg = PanakoMatchConfig::default();

        let (id, res) = index.query(&fp, &cfg).expect("self-match must succeed");
        assert_eq!(id, 0);
        assert!(res.is_match);
        assert_eq!(res.offset.frames, 0);
        assert!(
            (res.time_scale - 1.0).abs() < 0.1,
            "self-match time_scale must be ~1.0, got {}",
            res.time_scale
        );
    }

    #[test]
    fn panako_index_recovers_offset() {
        let r = mk_panako_fp(
            &[
                (150, 155, 165),
                (190, 195, 205),
                (230, 235, 245),
                (270, 275, 285),
                (310, 315, 325),
                (350, 355, 365),
                (390, 395, 405),
                (430, 435, 445),
            ],
            0,
        );
        let q = mk_panako_fp(
            &[
                (100, 105, 115),
                (140, 145, 155),
                (180, 185, 195),
                (220, 225, 235),
                (260, 265, 275),
                (300, 305, 315),
                (340, 345, 355),
                (380, 385, 395),
            ],
            0,
        );
        let refs = alloc::vec![r];
        let index = PanakoIndex::build(&refs, 100);
        let cfg = PanakoMatchConfig {
            ..Default::default()
        };
        let (id, res) = index.query(&q, &cfg).expect("offset match must succeed");
        assert_eq!(id, 0);
        assert_eq!(
            res.offset.frames, 50,
            "offset must be +50, got {}",
            res.offset.frames
        );
        assert!(
            (res.time_scale - 1.0).abs() < 0.1,
            "constant-tempo time_scale must be ~1.0, got {}",
            res.time_scale
        );
    }

    #[test]
    fn panako_index_recovers_scale() {
        // Query timestamps compressed by 0.9 → internal s ≈ 1.111,
        // public time_scale ≈ 0.90.
        let normal = mk_panako_fp(
            &[
                (100, 120, 150),
                (200, 220, 250),
                (300, 320, 350),
                (400, 420, 450),
                (500, 520, 550),
                (600, 620, 650),
                (700, 720, 750),
                (800, 820, 850),
            ],
            0,
        );
        let fast = mk_panako_fp(
            &[
                (90, 108, 135),
                (180, 198, 225),
                (270, 288, 315),
                (360, 378, 405),
                (450, 468, 495),
                (540, 558, 585),
                (630, 648, 675),
                (720, 738, 765),
            ],
            0,
        );
        let refs = alloc::vec![normal];
        let index = PanakoIndex::build(&refs, 100);
        let cfg = PanakoMatchConfig {
            scale_min: 0.85,
            scale_max: 1.20,
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        };
        let (id, res) = index
            .query(&fast, &cfg)
            .expect("tempo-stretched query must match");
        assert_eq!(id, 0);
        assert!(
            (res.time_scale - 0.9).abs() < 0.08,
            "expected time_scale ~0.90, got {}",
            res.time_scale
        );
    }

    #[test]
    fn panako_index_identifies_correct_ref() {
        // Use enough triples to satisfy min_votes=5.
        let triples: Vec<(u32, u32, u32)> = (0..10u32)
            .map(|i| (i * 40 + 10, i * 40 + 20, i * 40 + 30))
            .collect();
        let r0 = mk_panako_fp(&triples, 0);
        let r1 = mk_panako_fp(&triples, 1_000);
        let refs = alloc::vec![r0.clone(), r1.clone()];
        let index = PanakoIndex::build(&refs, 100);
        let cfg = PanakoMatchConfig {
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        };

        let (id, _res) = index.query(&r1, &cfg).expect("must find reference 1");
        assert_eq!(id, 1);
    }

    #[test]
    fn panako_index_no_match_unrelated() {
        let r0 = mk_panako_fp(&[(10, 20, 30), (50, 60, 70)], 0);
        let refs = alloc::vec![r0];
        let index = PanakoIndex::build(&refs, 100);
        let cfg = PanakoMatchConfig::default();
        let q = mk_panako_fp(&[(10, 20, 30), (50, 60, 70)], 9_000);
        assert!(index.query(&q, &cfg).is_none());
    }

    // ── Mutable catalog: insert / remove / live_count / estimated_bytes ──
    //
    // Parity contract: build(all) ≡ build(prefix) + insert(rest) on query
    // outputs (append-only histories). Removal is physical, slot reuse is
    // LIFO, live_count is O(1), estimated_bytes is a documented
    // approximation.

    #[test]
    fn wang_insert_matches_build_parity() {
        let refs: Vec<WangFingerprint> = (0..8u32)
            .map(|i| mk(&[10, 20, 30, 40, 50, 60, 70, 80], i * 1_000))
            .collect();
        let full = WangIndex::build(&refs, 100);
        let mut inc = WangIndex::build(&refs[..3], 100);
        for fp in &refs[3..] {
            inc.insert(fp, 100);
        }
        assert_eq!(inc.live_count(), 8);
        let cfg = WangMatchConfig::default();
        for (qi, q) in refs.iter().enumerate() {
            assert_eq!(
                full.query(q, &cfg),
                inc.query(q, &cfg),
                "query {qi} must agree between build and build+insert"
            );
        }
    }

    #[test]
    fn wang_insert_returns_stable_ids() {
        let mut index = WangIndex::build(&[], 100);
        let a = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let b = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 1_000);
        assert_eq!(index.insert(&a, 100), 0);
        assert_eq!(index.insert(&b, 100), 1);
        assert_eq!(index.live_count(), 2);
        let cfg = WangMatchConfig::default();
        let (id, res) = index.query(&b, &cfg).expect("inserted ref must match");
        assert_eq!(id, 1);
        assert!(res.is_match);
    }

    #[test]
    fn wang_remove_erases_and_reports() {
        let r0 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let r1 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 1_000);
        let mut index = WangIndex::build(&[r0.clone(), r1.clone()], 100);
        let cfg = WangMatchConfig::default();
        assert!(index.remove(0));
        assert!(!index.remove(0), "double remove is a no-op");
        assert!(!index.remove(99), "out-of-range remove is a no-op");
        assert_eq!(index.live_count(), 1);
        // Erased ref no longer matches; survivor is unaffected.
        assert!(index.query(&r0, &cfg).is_none());
        let (id, res) = index.query(&r1, &cfg).expect("survivor must match");
        assert_eq!(id, 1);
        assert!(res.is_match);
    }

    #[test]
    fn wang_insert_reuses_vacated_slot_lifo() {
        let r0 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let r1 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 1_000);
        let r2 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 2_000);
        let mut index = WangIndex::build(&[r0, r1.clone(), r2.clone()], 100);
        assert!(index.remove(2));
        assert!(index.remove(0));
        // LIFO: most-recently-vacated (0) is reused first.
        let r3 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 3_000);
        assert_eq!(index.insert(&r3, 100), 0);
        let r4 = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 4_000);
        assert_eq!(index.insert(&r4, 100), 2);
        assert_eq!(index.live_count(), 3);
        let cfg = WangMatchConfig::default();
        let (id, _) = index.query(&r3, &cfg).expect("reused slot must match");
        assert_eq!(id, 0);
    }

    #[test]
    fn wang_estimated_bytes_grows_with_catalog() {
        let empty = WangIndex::build(&[], 100);
        assert_eq!(empty.live_count(), 0);
        let refs: Vec<WangFingerprint> = (0..4u32)
            .map(|i| mk(&[10, 20, 30, 40, 50, 60, 70, 80], i * 1_000))
            .collect();
        let full = WangIndex::build(&refs, 100);
        assert!(
            full.estimated_bytes() > empty.estimated_bytes(),
            "footprint must grow with catalog"
        );
        // Lower bound sanity: at least 8 bytes per posting + fps/live bits.
        let postings: usize = refs.iter().map(|r| r.hashes.len()).sum();
        assert!(
            full.estimated_bytes() >= postings * 8,
            "estimate {} must cover {} postings × 8 bytes",
            full.estimated_bytes(),
            postings
        );
    }

    /// Enroll/erase churn with one live track at a time must not grow the
    /// key space: `remove` used to keep every emptied key, so 200 cycles
    /// left ~400k keys (~31 MB) behind a single 2 000-frame reference.
    #[test]
    fn churn_does_not_grow_the_key_space() {
        let mk_h = |seed: u32| {
            mk_haitsma_fp(
                &(0..2_000)
                    .map(|i| (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed))
                    .collect::<Vec<_>>(),
                78.125,
            )
        };
        let mut h = HaitsmaIndex::build(&[mk_h(0)], 100);
        let mut w = WangIndex::build(&[mk(&(0..2_000).collect::<Vec<_>>(), 0)], 100);
        let mut p = PanakoIndex::build(&[mk_panako_fp(&[(0, 1, 2); 500], 0)], 100);
        for cycle in 1..=200_u32 {
            let id = h.insert(&mk_h(cycle * 7_919), 100);
            assert!(h.remove(id));
            let id = w.insert(&mk(&(0..2_000).collect::<Vec<_>>(), cycle * 10_000), 100);
            assert!(w.remove(id));
            let id = p.insert(&mk_panako_fp(&[(0, 1, 2); 500], cycle * 1_000), 100);
            assert!(p.remove(id));
        }
        assert_eq!(h.len(), 2_000);
        assert_eq!(w.len(), 2_000);
        assert_eq!(p.len(), 500);
        assert!(h.remove_many(&[0]) == 1 && h.is_empty());
        assert!(w.remove_many(&[0]) == 1 && w.is_empty());
        assert!(p.remove_many(&[0]) == 1 && p.is_empty());
    }

    /// The index must reject a reference the 1:1 matcher rejects as
    /// uninformative: 1 000 identical frames against a 20-frame identical
    /// query used to match with score 1.0 and prominence 100.
    #[test]
    fn haitsma_index_rejects_an_uninformative_reference() {
        let reference = mk_haitsma_fp(&[0xDEAD_BEEF; 1_000], 78.125);
        let query = mk_haitsma_fp(&[0xDEAD_BEEF; 20], 78.125);
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 16,
            ..Default::default()
        };
        let matcher = crate::matching::HaitsmaMatcher::new(cfg.clone());
        assert!(!matcher.match_one(&query, &reference).is_match);
        let index = HaitsmaIndex::build(&[reference], 10_000);
        assert_eq!(index.query(&query, &cfg), None);
    }

    /// `HaitsmaIndex::remove` finds a reference's postings through its own
    /// frames rather than scanning the LUT; the result must equal a build
    /// that never contained it, including for a reference that shares
    /// frame values with a survivor.
    #[test]
    fn haitsma_remove_matches_build_without_the_reference() {
        let mk_h = |seed: u32| {
            mk_haitsma_fp(
                &(0..600)
                    .map(|i| (i as u32).wrapping_mul(seed))
                    .collect::<Vec<_>>(),
                78.125,
            )
        };
        let refs: Vec<HaitsmaFingerprint> = [7919, 2_654_435_761, 7919, 40503].map(mk_h).to_vec();
        let mut removed = HaitsmaIndex::build(&refs, 100);
        assert!(removed.remove(1));
        assert_eq!(removed.remove_many(&[2, 2, 9]), 1);
        let survivors = [refs[0].clone(), refs[3].clone()];
        let rebuilt = HaitsmaIndex::build(&survivors, 100);
        assert_eq!(removed.len(), rebuilt.len());
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };
        for (q, want_id) in [(&refs[0], 0), (&refs[3], 3)] {
            let got = removed.query(q, &cfg).expect("survivor must match");
            let want = rebuilt.query(q, &cfg).expect("survivor must match");
            assert_eq!(got.0, want_id);
            assert_eq!(got.1, want.1);
        }
        assert!(removed.query(&refs[1], &cfg).is_none());
    }

    #[test]
    fn haitsma_insert_matches_build_parity() {
        let mk_h = |seed: u32| {
            mk_haitsma_fp(
                &(0..600)
                    .map(|i| (i as u32).wrapping_mul(seed))
                    .collect::<Vec<_>>(),
                78.125,
            )
        };
        let refs: Vec<HaitsmaFingerprint> =
            [7919, 2_654_435_761, 1_030_301, 40503].map(mk_h).to_vec();
        let full = HaitsmaIndex::build(&refs, 100);
        let mut inc = HaitsmaIndex::build(&refs[..1], 100);
        for fp in &refs[1..] {
            inc.insert(fp, 100);
        }
        assert_eq!(inc.live_count(), 4);
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };
        for (qi, q) in refs.iter().enumerate() {
            assert_eq!(
                full.query(q, &cfg),
                inc.query(q, &cfg),
                "query {qi} must agree between build and build+insert"
            );
        }
    }

    #[test]
    fn haitsma_remove_frees_frames_and_reports() {
        let r0 = mk_haitsma_fp(
            &(0..600)
                .map(|i| (i as u32).wrapping_mul(7919))
                .collect::<Vec<_>>(),
            78.125,
        );
        let r1 = mk_haitsma_fp(
            &(0..600)
                .map(|i| (i as u32).wrapping_mul(2_654_435_761))
                .collect::<Vec<_>>(),
            78.125,
        );
        let mut index = HaitsmaIndex::build(&[r0.clone(), r1.clone()], 100);
        let before = index.estimated_bytes();
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };
        assert!(index.remove(0));
        assert!(!index.remove(0));
        assert_eq!(index.live_count(), 1);
        // Frame memory for the erased ref is freed: estimate must shrink by
        // at least the 600×4-byte frame vector, modulo small bookkeeping
        // growth (the `vacant` push can add one allocation quantum).
        assert!(
            index.estimated_bytes() + 600 * 4 <= before + 256,
            "remove must free the frame vector"
        );
        let (id, res) = index.query(&r1, &cfg).expect("survivor must match");
        assert_eq!(id, 1);
        assert!(res.is_match);
    }

    #[test]
    fn haitsma_insert_reuses_vacated_slot() {
        let mk_h = |seed: u32| {
            mk_haitsma_fp(
                &(0..600)
                    .map(|i| (i as u32).wrapping_mul(seed))
                    .collect::<Vec<_>>(),
                78.125,
            )
        };
        let mut index = HaitsmaIndex::build(&[mk_h(7919)], 100);
        assert!(index.remove(0));
        let id = index.insert(&mk_h(2_654_435_761), 100);
        assert_eq!(id, 0, "vacated slot must be reused");
        assert_eq!(index.live_count(), 1);
    }

    #[test]
    fn panako_insert_matches_build_parity() {
        let triples: Vec<(u32, u32, u32)> = (0..10u32)
            .map(|i| (i * 40 + 10, i * 40 + 20, i * 40 + 30))
            .collect();
        let refs = alloc::vec![
            mk_panako_fp(&triples, 0),
            mk_panako_fp(&triples, 1_000),
            mk_panako_fp(&triples, 2_000),
        ];
        let full = PanakoIndex::build(&refs, 100);
        let mut inc = PanakoIndex::build(&refs[..1], 100);
        for fp in &refs[1..] {
            inc.insert(fp, 100);
        }
        assert_eq!(inc.live_count(), 3);
        let cfg = PanakoMatchConfig {
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        };
        for (qi, q) in refs.iter().enumerate() {
            assert_eq!(
                full.query(q, &cfg),
                inc.query(q, &cfg),
                "query {qi} must agree between build and build+insert"
            );
        }
    }

    #[test]
    fn panako_remove_and_slot_reuse() {
        let triples: Vec<(u32, u32, u32)> = (0..10u32)
            .map(|i| (i * 40 + 10, i * 40 + 20, i * 40 + 30))
            .collect();
        let r0 = mk_panako_fp(&triples, 0);
        let r1 = mk_panako_fp(&triples, 1_000);
        let mut index = PanakoIndex::build(&[r0, r1.clone()], 100);
        let cfg = PanakoMatchConfig {
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        };
        assert!(index.remove(0));
        assert_eq!(index.live_count(), 1);
        let (id, res) = index.query(&r1, &cfg).expect("survivor must match");
        assert_eq!(id, 1);
        assert!(res.is_match);
        let r2 = mk_panako_fp(&triples, 2_000);
        assert_eq!(index.insert(&r2, 100), 0, "vacated slot must be reused");
        assert_eq!(index.live_count(), 2);
        assert!(index.estimated_bytes() > 0);
    }

    // ── Batch APIs: insert_many / remove_many ──

    #[test]
    fn wang_insert_many_matches_looped_insert() {
        let refs: Vec<WangFingerprint> = (0..6u32)
            .map(|i| mk(&[10, 20, 30, 40, 50, 60, 70, 80], i * 1_000))
            .collect();
        let mut a = WangIndex::build(&refs[..2], 100);
        let mut b = WangIndex::build(&refs[..2], 100);
        let ids_a: Vec<usize> = refs[2..].iter().map(|fp| a.insert(fp, 100)).collect();
        let ids_b = b.insert_many(&refs[2..], 100);
        assert_eq!(ids_a, ids_b);
        assert_eq!(ids_b, vec![2, 3, 4, 5]);
        let cfg = WangMatchConfig::default();
        for q in &refs {
            assert_eq!(a.query(q, &cfg), b.query(q, &cfg));
        }
    }

    #[test]
    fn wang_remove_many_matches_looped_remove() {
        let refs: Vec<WangFingerprint> = (0..6u32)
            .map(|i| mk(&[10, 20, 30, 40, 50, 60, 70, 80], i * 1_000))
            .collect();
        let mut a = WangIndex::build(&refs, 100);
        let mut b = WangIndex::build(&refs, 100);
        for id in [1, 3, 4] {
            assert!(a.remove(id));
        }
        assert_eq!(b.remove_many(&[1, 3, 4]), 3);
        // Duplicates + dead + out-of-range ids are skipped and counted once.
        assert_eq!(b.remove_many(&[1, 3, 9, 99]), 0);
        assert_eq!(a.live_count(), b.live_count());
        assert_eq!(a.live_count(), 3);
        let cfg = WangMatchConfig::default();
        for q in &refs {
            assert_eq!(a.query(q, &cfg), b.query(q, &cfg));
        }
        // Survivor ids are stable across both paths.
        let (id, res) = b.query(&refs[5], &cfg).expect("survivor must match");
        assert_eq!(id, 5);
        assert!(res.is_match);
    }

    #[test]
    fn haitsma_batch_apis_agree_with_looped() {
        let mk_h = |seed: u32| {
            mk_haitsma_fp(
                &(0..600)
                    .map(|i| (i as u32).wrapping_mul(seed))
                    .collect::<Vec<_>>(),
                78.125,
            )
        };
        let refs: Vec<HaitsmaFingerprint> =
            [7919, 2_654_435_761, 1_030_301, 40503].map(mk_h).to_vec();
        let mut a = HaitsmaIndex::build(&refs[..1], 100);
        let ids = a.insert_many(&refs[1..], 100);
        assert_eq!(ids, vec![1, 2, 3]);
        assert_eq!(a.live_count(), 4);
        assert_eq!(a.remove_many(&[0, 2, 2, 99]), 2);
        assert_eq!(a.live_count(), 2);
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };
        let (id, res) = a.query(&refs[1], &cfg).expect("survivor must match");
        assert_eq!(id, 1);
        assert!(res.is_match);
    }

    #[test]
    fn panako_batch_apis_agree_with_looped() {
        let triples: Vec<(u32, u32, u32)> = (0..10u32)
            .map(|i| (i * 40 + 10, i * 40 + 20, i * 40 + 30))
            .collect();
        let refs = alloc::vec![
            mk_panako_fp(&triples, 0),
            mk_panako_fp(&triples, 1_000),
            mk_panako_fp(&triples, 2_000),
        ];
        let mut a = PanakoIndex::build(&refs[..1], 100);
        let ids = a.insert_many(&refs[1..], 100);
        assert_eq!(ids, vec![1, 2]);
        assert_eq!(a.remove_many(&[0]), 1);
        assert_eq!(a.live_count(), 2);
        let cfg = PanakoMatchConfig {
            min_votes: 3,
            min_prominence: 1.0,
            min_score: 0.05,
            ..Default::default()
        };
        let (id, res) = a.query(&refs[2], &cfg).expect("survivor must match");
        assert_eq!(id, 2);
        assert!(res.is_match);
    }

    // ── Deterministic candidate ordering (ascending ref id) ──
    //
    // Two identical references both score perfectly; the query must
    // always return ref 0, not whichever reference the hasher's
    // iteration order happens to visit first.

    #[test]
    fn wang_index_tie_resolves_to_lowest_ref_id() {
        let fp = mk(&[10, 20, 30, 40, 50, 60, 70, 80], 0);
        let refs = alloc::vec![fp.clone(), fp.clone()];
        let index = WangIndex::build(&refs, 100);
        for _ in 0..8 {
            let (id, res) = index.query(&fp, &WangMatchConfig::default()).unwrap();
            assert_eq!(id, 0);
            assert!(res.is_match);
            assert!((res.score - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn haitsma_index_tie_resolves_to_lowest_ref_id() {
        let frames: alloc::vec::Vec<u32> = (0..600)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761))
            .collect();
        let fp = mk_haitsma_fp(&frames, 78.125);
        let refs = alloc::vec![fp.clone(), fp.clone()];
        let index = HaitsmaIndex::build(&refs, 1_000);
        for _ in 0..8 {
            let (id, res) = index.query(&fp, &HaitsmaMatchConfig::default()).unwrap();
            assert_eq!(id, 0);
            assert!(res.is_match);
        }
    }

    #[test]
    fn panako_index_tie_resolves_to_lowest_ref_id() {
        let fp = mk_panako_fp(
            &[
                (10, 15, 20),
                (30, 35, 40),
                (50, 55, 60),
                (70, 75, 80),
                (90, 95, 100),
                (110, 115, 120),
            ],
            0,
        );
        let refs = alloc::vec![fp.clone(), fp.clone()];
        let index = PanakoIndex::build(&refs, 100);
        for _ in 0..8 {
            let (id, res) = index.query(&fp, &PanakoMatchConfig::default()).unwrap();
            assert_eq!(id, 0);
            assert!(res.is_match);
        }
    }

    // ── WangIndex prominence parity with the dense matcher ──
    //
    // A peak with a wide, sparse background must score the same
    // *acceptance* in the index as in `WangMatcher`. Pre-fix, the index
    // divided the background by occupied bins only, understating
    // prominence and rejecting matches the 1:1 matcher accepts.

    #[test]
    fn wang_index_prominence_parity_with_matcher_on_sparse_background() {
        use crate::classical::WangHash;

        // Reference: 8 aligned anchors at t≈1000, two decoys at t=2500
        // and t=600.
        let mut ref_hashes = alloc::vec![
            WangHash {
                hash: 200,
                t_anchor: 2_500,
            },
            WangHash {
                hash: 201,
                t_anchor: 600,
            },
        ];
        for i in 0..8_u32 {
            ref_hashes.push(WangHash {
                hash: 100 + i,
                t_anchor: 1_000 + i * 10,
            });
        }
        let reference = WangFingerprint {
            hashes: ref_hashes,
            frames_per_sec: 62.5,
        };

        // Query: the same 8 anchors at δ=+100, plus the two decoy
        // matches at δ=+2_500 and δ=−1_800 — a deliberately wide,
        // sparse offset spread.
        let mut q_hashes = alloc::vec![
            WangHash {
                hash: 200,
                t_anchor: 0,
            },
            WangHash {
                hash: 201,
                t_anchor: 2_400,
            },
        ];
        for i in 0..8_u32 {
            q_hashes.push(WangHash {
                hash: 100 + i,
                t_anchor: 900 + i * 10,
            });
        }
        let query = WangFingerprint {
            hashes: q_hashes,
            frames_per_sec: 62.5,
        };

        let matcher = WangMatcher::new(WangMatchConfig::default());
        let m = matcher.match_one(&query, &reference);
        assert!(m.is_match, "dense matcher accepts the wide-sparse case");

        let index = WangIndex::build(&[reference], 100);
        let (id, r) = index
            .query(&query, &WangMatchConfig::default())
            .expect("index must accept what the dense matcher accepts");
        assert_eq!(id, 0);
        assert!(r.is_match);
        // Both paths report the same winning offset.
        assert_eq!(r.offset.frames, m.offset.frames);
    }

    // ── HaitsmaIndex top-k delta verification ──
    //
    // A repeated motif concentrates exact LUT hits at a WRONG offset;
    // the true alignment has fewer exact frames but far better BER.
    // Pre-fix, only the most-hit delta was verified → no match.

    /// `query_top_k` must rank as `match_ranked` does, whatever order the
    /// results come in: best first, the lowest id first among equals.
    #[test]
    fn top_keeps_what_a_stable_sort_puts_first() {
        let result = |score: f32, prominence: f32| MatchResult {
            is_match: true,
            score,
            prominence,
            ..MatchResult::NONE
        };
        let offered: Vec<(usize, MatchResult)> = [
            (0.5, 2.0),
            (1.0, 3.0),
            (0.5, 2.0),
            (1.0, 9.0),
            (0.2, 50.0),
            (1.0, 9.0),
            (0.5, 7.0),
        ]
        .into_iter()
        .map(|(score, prominence)| result(score, prominence))
        .enumerate()
        .collect();
        let mut sorted = offered.clone();
        sorted.sort_by(|a, b| crate::matching::match_result_compare_desc(&a.1, &b.1));
        for k in 1..=offered.len() + 1 {
            let mut top = Top::new(k);
            for (id, result) in &offered {
                top.offer(*id, *result);
            }
            assert_eq!(top.ranked, sorted[..k.min(sorted.len())], "k {k}");
        }
    }

    #[test]
    fn landmark_indexes_rank_every_match() {
        // Reference `r` shares the first `40 - 6 * r` landmarks of the query.
        let times: Vec<u32> = (0..40).map(|i| 10 + i * 7).collect();
        let wang_refs: Vec<WangFingerprint> = (0..5).map(|r| mk(&times[..40 - 6 * r], 0)).collect();
        let triples: Vec<(u32, u32, u32)> = times.iter().map(|&t| (t, t + 4, t + 10)).collect();
        let panako_refs: Vec<PanakoFingerprint> = (0..5)
            .map(|r| mk_panako_fp(&triples[..40 - 6 * r], 0))
            .collect();
        let wang = WangIndex::build(&wang_refs, 1_000);
        let panako = PanakoIndex::build(&panako_refs, 1_000);
        let (wang_cfg, panako_cfg) = (WangMatchConfig::default(), PanakoMatchConfig::default());
        for k in [0, 1, 3, 9] {
            let w = wang.query_top_k(&wang_refs[0], &wang_cfg, k);
            let p = panako.query_top_k(&panako_refs[0], &panako_cfg, k);
            let ids = |hits: &[(usize, MatchResult)]| hits.iter().map(|h| h.0).collect::<Vec<_>>();
            assert_eq!(ids(&w), (0..k.min(5)).collect::<Vec<_>>());
            assert_eq!(ids(&p), (0..k.min(5)).collect::<Vec<_>>());
            if k > 0 {
                assert_eq!(w.first(), wang.query(&wang_refs[0], &wang_cfg).as_ref());
                assert_eq!(
                    p.first(),
                    panako.query(&panako_refs[0], &panako_cfg).as_ref()
                );
            }
        }
    }

    /// The limit carried from one reference to the next only saves work: the
    /// ranking is the one found by scoring every reference on its own.
    #[test]
    fn haitsma_index_limit_does_not_change_the_result() {
        let mut state = 0x9E37_79B9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let base: Vec<u32> = (0..900).map(|_| next()).collect();
        let (mut matched, mut missed) = (0, 0);
        for round in 0..60u32 {
            // Copies of one recording with a different share of flipped bits,
            // some shifted, some exact twins, among unrelated ones.
            let refs: Vec<HaitsmaFingerprint> = (0..8u32)
                .map(|r| {
                    let from = ((round + r) % 5) as usize * 40;
                    let noise = (round * 7 + r * 3) % 12;
                    let frames: Vec<u32> = base[from..]
                        .iter()
                        .enumerate()
                        .map(|(i, &frame)| match r {
                            7 => next(),
                            _ if i as u32 % 12 < noise => frame ^ (next() & next()),
                            _ => frame,
                        })
                        .collect();
                    mk_haitsma_fp(&frames, 78.125)
                })
                .collect();
            let query = mk_haitsma_fp(&base[200..200 + 300 + (round as usize % 4) * 100], 78.125);
            let index = HaitsmaIndex::build(&refs, u32::MAX);
            for max_ber in [0.0, 0.05, 0.125, 0.35, 1.0] {
                let cfg = crate::matching::HaitsmaMatchConfig {
                    max_ber,
                    ..Default::default()
                };
                let mut want: Vec<(usize, MatchResult)> = Vec::new();
                for (id, one) in refs.iter().enumerate() {
                    let alone = HaitsmaIndex::build(core::slice::from_ref(one), u32::MAX);
                    let unlimited = crate::matching::HaitsmaMatchConfig {
                        max_ber: 1.0,
                        ..Default::default()
                    };
                    if let Some((_, mut result)) = alone.query(&query, &unlimited)
                        && 1.0 - result.score <= max_ber
                    {
                        result.is_match = true;
                        want.push((id, result));
                    }
                }
                want.sort_by(|a, b| crate::matching::match_result_compare_desc(&a.1, &b.1));
                for k in [0, 1, 2, 3, 20] {
                    assert_eq!(
                        index.query_top_k(&query, &cfg, k),
                        want[..k.min(want.len())],
                        "round {round}, max_ber {max_ber}, k {k}"
                    );
                }
                let got = index.query(&query, &cfg);
                assert_eq!(got.as_ref(), want.first());
                if got.is_some() {
                    matched += 1;
                } else {
                    missed += 1;
                }
            }
        }
        assert!(
            matched > 50 && missed > 10,
            "{matched} matched, {missed} missed"
        );
    }

    /// Of references that all match without an error the one with the longest
    /// overlap comes first; only a real tie is a matter of ids.
    #[test]
    fn haitsma_index_prefers_the_longer_of_two_perfect_overlaps() {
        use crate::matching::XorShift;

        let mut rng = XorShift(0x5EED_1D3A);
        let recording: Vec<u32> = (0..2_000).map(|_| rng.next()).collect();
        let query = mk_haitsma_fp(&recording[..1_500], 78.125);
        // Bit-exact copies of growing length: every one has a rate of zero,
        // and the later the id, the more hits, and the more significant.
        let mut refs: Vec<HaitsmaFingerprint> = [400, 700, 1_100, 1_500]
            .map(|len| mk_haitsma_fp(&recording[..len], 78.125))
            .into();
        let index = HaitsmaIndex::build(&refs, u32::MAX);
        let cfg = HaitsmaMatchConfig::default();
        let ids = |index: &HaitsmaIndex, k| -> Vec<usize> {
            let top = index.query_top_k(&query, &cfg, k);
            assert!(top.iter().all(|(_, r)| r.score == 1.0));
            top.into_iter().map(|(id, _)| id).collect()
        };
        assert_eq!(ids(&index, 1), [3]);
        assert_eq!(ids(&index, 2), [3, 2]);
        assert_eq!(ids(&index, 9), [3, 2, 1, 0]);

        // Equal references tie.
        refs = [recording[..700].to_vec(), recording[..700].to_vec()]
            .map(|frames| mk_haitsma_fp(&frames, 78.125))
            .into();
        let index = HaitsmaIndex::build(&refs, u32::MAX);
        assert_eq!(ids(&index, 1), [0]);
        assert_eq!(ids(&index, 9), [0, 1]);
    }

    #[test]
    fn haitsma_index_verifies_beyond_the_most_hit_delta() {
        use crate::matching::XorShift;

        let mut rng = XorShift(0x1D3A_5EED);
        let r: alloc::vec::Vec<u32> = (0..900).map(|_| rng.next() | 1).collect();

        // Query: 50-frame exact motif at δ=+100 (high LUT hits, BER≈0.44
        // over the 450-frame overlap → rejected), plus a 400-frame
        // window at δ=+400 lightly flipped (few exact frames, low BER
        // → the true match: Q[50+j] = flip(R[450+j]) ⇒ δ = 400).
        let mut q: alloc::vec::Vec<u32> = r[100..150].to_vec();
        for (j, &src) in r[450..850].iter().enumerate() {
            // Keep exactly three bit-exact frames so the LUT discovers
            // δ=+400; flip a handful of bits everywhere else.
            let exact = j == 0 || j == 100 || j == 200;
            let mut v = src;
            if !exact {
                // One flipped bit per frame: ~3% BER in the window, so
                // the total over the 450-frame overlap is ≈ (50·0.5 +
                // 400·0.03)/450 ≈ 0.08 — well under the decoy's ≈0.44.
                v ^= 1 << (rng.next() % 32);
            }
            q.push(v);
        }
        assert_eq!(q.len(), 450);

        let query = mk_haitsma_fp(&q, 78.125);
        let reference = mk_haitsma_fp(&r, 78.125);
        let index = HaitsmaIndex::build(&[reference], 1_000);

        let (id, res) = index
            .query(&query, &HaitsmaMatchConfig::default())
            .expect("true alignment (δ=400, low BER) must be found beyond the top-hit δ=100");
        assert_eq!(id, 0);
        assert!(res.is_match);
        assert_eq!(res.offset.frames, 400);
        // Score reflects the lightly-flipped window (BER ≈ 0.08),
        // not the ≈0.44-BER decoy overlap (which would score ≈ 0.56).
        assert!(
            res.score > 0.85,
            "score {} should reflect the low-BER alignment",
            res.score
        );
    }

    // ── Vote capping under flooded input ──
    //
    // `query` gathers votes into one flat list capped at
    // `MAX_VOTES_PER_QUERY` (audit 67-6, §4.1 #6), so a hostile catalog
    // cannot make a single query allocate without bound. The cap must not
    // change which reference wins, and results must stay deterministic.

    /// A query whose hashes all collide with every reference must still
    /// return a deterministic winner and not panic.
    ///
    /// Every reference is built from the same hash list, so the vote list is
    /// maximally dense (one vote per reference per query hash) and every
    /// candidate ties on raw votes. The tie-break must land on the lowest
    /// reference id, exactly as it does without flooding.
    #[test]
    fn wang_index_query_is_deterministic_under_hash_flooding() {
        use crate::classical::WangHash;

        // 64 references that all share the same 256 hashes → every candidate
        // accumulates 256 votes, a total of 16_384 votes in the flat list.
        let shared: Vec<WangHash> = (0..256_u32)
            .map(|i| WangHash {
                hash: i,
                t_anchor: i * 4,
            })
            .collect();
        let fp = WangFingerprint {
            hashes: shared.clone(),
            frames_per_sec: 62.5,
        };
        let refs: Vec<WangFingerprint> = (0..64).map(|_| fp.clone()).collect();
        let index = WangIndex::build(&refs, 1_000_000);

        let cfg = WangMatchConfig::default();
        let first = index.query(&fp, &cfg);
        assert!(
            first.is_some(),
            "a self-match among identical refs must match"
        );
        let (ref_id, res) = first.expect("checked Some");
        assert_eq!(
            ref_id, 0,
            "all refs tie, so the lowest id must win (got {ref_id})"
        );
        assert!(res.is_match);

        // Repeated queries must agree exactly (no hasher-order dependence).
        for run in 0..8 {
            let again = index.query(&fp, &cfg).expect("repeat query matches");
            assert_eq!(again.0, ref_id, "ref_id changed on run {run}");
            assert_eq!(
                again.1.score, res.score,
                "score changed on run {run} under flooding"
            );
            assert_eq!(again.1.offset.frames, res.offset.frames);
        }
    }

    // ── Frame-rate contract on the index paths ──
    //
    // `matching::mod` documents that a mismatched `frames_per_sec`
    // returns `MatchResult::NONE` in all builds. The matchers enforce it;
    // the indexes must too, or they return a match the 1:1 path rejects
    // (and convert `offset.ms` with the wrong rate).

    #[test]
    fn index_query_rejects_frame_rate_mismatch() {
        use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, PanakoHash, WangHash};

        // Wang
        let wang = WangFingerprint {
            hashes: (0..8_u32)
                .map(|i| WangHash {
                    hash: i,
                    t_anchor: 10 + i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let wang_q = WangFingerprint {
            hashes: wang.hashes.clone(),
            frames_per_sec: 31.25,
        };
        let widx = WangIndex::build(core::slice::from_ref(&wang), 100);
        assert!(
            widx.query(&wang_q, &WangMatchConfig::default()).is_none(),
            "WangIndex must reject an fps mismatch"
        );

        // Haitsma
        let haitsma = HaitsmaFingerprint {
            frames: (0..200_u32)
                .map(|i| i.wrapping_mul(2_654_435_761))
                .collect(),
            frames_per_sec: 78.125,
        };
        let haitsma_q = HaitsmaFingerprint {
            frames: haitsma.frames.clone(),
            frames_per_sec: 39.0625,
        };
        let hidx = HaitsmaIndex::build(&[haitsma], 1_000);
        assert!(
            hidx.query(&haitsma_q, &HaitsmaMatchConfig::default())
                .is_none(),
            "HaitsmaIndex must reject an fps mismatch"
        );

        // Panako
        let panako = PanakoFingerprint {
            hashes: (0..10_u32)
                .map(|i| PanakoHash {
                    hash: 500 + i,
                    t_anchor: 100 + i * 10,
                    t_c: 110 + i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let panako_q = PanakoFingerprint {
            hashes: panako.hashes.clone(),
            frames_per_sec: 31.25,
        };
        let pidx = PanakoIndex::build(&[panako], 100);
        assert!(
            pidx.query(&panako_q, &PanakoMatchConfig::default())
                .is_none(),
            "PanakoIndex must reject an fps mismatch"
        );
    }

    /// `match_best`, `match_ranked`, and (with `rayon`) `par_match_best`
    /// must agree on a score-1.0 tie broken by prominence. The old
    /// perfect-score early exit in `match_best` returned the first 1.0 hit
    /// while `par_match_best` returned the higher-prominence one.
    #[test]
    fn match_best_agrees_with_ranked_on_perfect_score_ties() {
        use crate::classical::WangHash;

        let query = WangFingerprint {
            hashes: (0..8_u32)
                .map(|i| WangHash {
                    hash: i,
                    t_anchor: i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        // ref0: exact copy plus 99 scattered decoys (lower prominence).
        let mut ref0_hashes: alloc::vec::Vec<WangHash> = query.hashes.clone();
        for i in 0..99_u32 {
            ref0_hashes.push(WangHash {
                hash: 1_000 + i,
                t_anchor: 5_000 + i * 37,
            });
        }
        let ref0 = WangFingerprint {
            hashes: ref0_hashes,
            frames_per_sec: 62.5,
        };
        // ref1: exact copy only (higher prominence).
        let ref1 = WangFingerprint {
            hashes: query.hashes.clone(),
            frames_per_sec: 62.5,
        };

        let matcher = WangMatcher::new(WangMatchConfig::default());
        let ranked = match_ranked(&matcher, &query, &[ref0.clone(), ref1.clone()]);
        let best = match_best(&matcher, &query, &[ref0, ref1]).expect("a reference matches");
        assert_eq!(
            best.0, ranked[0].0,
            "match_best must return the same winner as match_ranked"
        );
        assert_eq!(best.1, ranked[0].1);
    }

    /// `is_empty_catalog()` tracks removals; key-space `is_empty()` follows
    /// once removal drops the emptied keys.
    #[test]
    fn is_empty_catalog_tracks_removals() {
        use crate::classical::WangHash;

        let fp = WangFingerprint {
            hashes: (0..8_u32)
                .map(|i| WangHash {
                    hash: i,
                    t_anchor: i * 10,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let mut idx = WangIndex::build(&[fp], 100);
        assert!(!idx.is_empty_catalog());
        assert!(idx.remove(0));
        assert_eq!(idx.live_count(), 0);
        assert!(idx.is_empty_catalog());
        // Removal drops the keys it empties, so the key space empties too.
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
    }

    #[test]
    fn candidates_are_the_references_with_enough_hits_most_first() {
        // (reference, time) under the keys of query hashes 4, 6 and 9.
        let lists: [(u32, &[(u32, u32)]); 3] = [
            (4, &[(0, 10), (2, 11), (2, 12), (5, 13)]),
            (6, &[(2, 14), (3, 15), (3, 16)]),
            (9, &[(5, 17), (3, 18), (0, 19)]),
        ];
        let gather = |needed, top: &Top| {
            let (mut candidates, postings) = Candidates::count(lists.to_vec(), 7, needed);
            let mut batches = Vec::new();
            loop {
                let mut hits = Vec::new();
                let batch =
                    candidates.gather(&postings, top, 3, &mut hits, |query, p| (query, p.1));
                if batch.is_empty() {
                    return batches;
                }
                let with_hits = batch
                    .iter()
                    .map(|c| (c.ref_id, c.hits(&mut hits).to_vec()))
                    .collect::<Vec<_>>();
                batches.push(with_hits);
            }
        };
        let found = |needed| gather(needed, &Top::new(5)).concat();
        let two = (2, vec![(4, 11), (4, 12), (6, 14)]);
        let three = (3, vec![(6, 15), (6, 16), (9, 18)]);
        assert_eq!(found(3), [two.clone(), three.clone()]);
        let pairs = [(0, vec![(4, 10), (9, 19)]), (5, vec![(4, 13), (9, 17)])];
        let all = [two, three, pairs[0].clone(), pairs[1].clone()];
        assert_eq!(found(2), all);
        assert_eq!(found(0), all);
        assert!(found(4).is_empty());

        // None of them has twice as many as the next, so they come together.
        assert_eq!(gather(0, &Top::new(1)).len(), 1);
        // Two hits for three query hashes cannot beat a score of 0.7.
        let mut top = Top::new(1);
        let score = 0.7;
        top.offer(
            6,
            MatchResult {
                score,
                ..MatchResult::NONE
            },
        );
        assert_eq!(gather(0, &top).concat(), all[..2]);
    }

    #[test]
    fn a_reference_that_stands_out_comes_alone() {
        let list: [(u32, u32); 7] = [(1, 0), (3, 1), (1, 2), (1, 3), (0, 4), (1, 5), (3, 6)];
        // With `n` more, spread over 50 other references.
        let many = |n: u32| {
            let more = (7..7 + n).map(|t| (4 + t % 50, t));
            list.into_iter().chain(more).collect::<Vec<(u32, u32)>>()
        };
        let sizes = |k, list: &[(u32, u32)]| {
            let (mut candidates, postings) = Candidates::count(vec![(8, list)], 54, 1);
            let is_flat = matches!(postings, Postings::Flat(_));
            assert_eq!(is_flat, list.len() <= Postings::<(u32, u32)>::MAX_FLAT);
            let (mut sizes, mut hits) = (Vec::new(), Vec::new());
            loop {
                let top = Top::new(k);
                let batch = candidates.gather(&postings, &top, 1, &mut hits, |_, p| p);
                if batch.is_empty() {
                    return sizes;
                }
                sizes.push(batch.len());
                for candidate in batch {
                    let hits = candidate.hits(&mut hits);
                    assert!(hits.iter().all(|p| p.0 == candidate.ref_id) && hits.is_sorted());
                    assert_eq!(hits.len(), candidate.len as usize);
                }
            }
        };
        assert_eq!(sizes(1, &list), [1, 2]);
        assert_eq!(sizes(2, &list), [3]);

        // Too many to be copied, and few of them its own.
        let mut long = many(20_000);
        long.extend((0..900).map(|t| (1, 30_000 + t)));
        assert_eq!(sizes(1, &long), [1, 52]);
    }

    /// References are passed over once they cannot make it into the first
    /// `k`. That must only save work: the ranking is the one found by asking
    /// about every reference on its own.
    #[test]
    fn landmark_index_limit_does_not_change_the_result() {
        use crate::classical::{PanakoHash, WangHash};

        fn ranked<I>(
            alone: impl Iterator<Item = I>,
            query: impl Fn(&I) -> Option<(usize, MatchResult)>,
        ) -> Vec<(usize, MatchResult)> {
            let mut all: Vec<_> = (0..)
                .zip(alone)
                .filter_map(|(id, index)| query(&index).map(|(_, result)| (id, result)))
                .collect();
            all.sort_by(|a, b| crate::matching::match_result_compare_desc(&a.1, &b.1));
            all
        }

        let mut x: u32 = 0xC0FFEE;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut matched = 0;
        for round in 0..40 {
            // Hashes from a small range, so that references share many by
            // chance; some hold a part of the query, of twice the same size
            // now and then.
            let query: Vec<(u32, u32)> = (0..150).map(|i| (next() % 400, i * 4)).collect();
            let refs: Vec<Vec<(u32, u32)>> = (0..14)
                .map(|r| {
                    let part = [0, 0, 20, 45, 45, 80, 120][r % 7] + round % 9;
                    let shared = query.iter().filter(|_| next() % 150 < part);
                    let mut all: Vec<_> = shared.map(|&(h, t)| (h, t + 90)).collect();
                    all.extend((0..200).map(|_| (next() % 400, next() % 900)));
                    all.sort_by_key(|&(h, t)| (t, h));
                    all
                })
                .collect();
            let wang = |of: &[(u32, u32)]| WangFingerprint {
                hashes: of
                    .iter()
                    .map(|&(hash, t_anchor)| WangHash { hash, t_anchor })
                    .collect(),
                frames_per_sec: 62.5,
            };
            let panako = |of: &[(u32, u32)]| PanakoFingerprint {
                hashes: of
                    .iter()
                    .map(|&(hash, t_anchor)| PanakoHash {
                        hash,
                        t_anchor,
                        t_c: t_anchor + 10 + hash % 50,
                    })
                    .collect(),
                frames_per_sec: 62.5,
            };
            let wang_refs: Vec<_> = refs.iter().map(|r| wang(r)).collect();
            let panako_refs: Vec<_> = refs.iter().map(|r| panako(r)).collect();
            let (wang_query, panako_query) = (wang(&query), panako(&query));
            let (wang_cfg, panako_cfg) = (WangMatchConfig::default(), PanakoMatchConfig::default());
            let wang_all = ranked(
                wang_refs.chunks(1).map(|r| WangIndex::build(r, u32::MAX)),
                |index| index.query(&wang_query, &wang_cfg),
            );
            let panako_all = ranked(
                panako_refs
                    .chunks(1)
                    .map(|r| PanakoIndex::build(r, u32::MAX)),
                |index| index.query(&panako_query, &panako_cfg),
            );
            matched += wang_all.len().min(panako_all.len());
            let wang_index = WangIndex::build(&wang_refs, u32::MAX);
            let panako_index = PanakoIndex::build(&panako_refs, u32::MAX);
            for k in [1, 2, 3, 20] {
                assert_eq!(
                    wang_index.query_top_k(&wang_query, &wang_cfg, k),
                    wang_all[..k.min(wang_all.len())],
                    "Wang, round {round}, k {k}"
                );
                assert_eq!(
                    panako_index.query_top_k(&panako_query, &panako_cfg, k),
                    panako_all[..k.min(panako_all.len())],
                    "Panako, round {round}, k {k}"
                );
            }
        }
        assert!(matched > 150, "{matched}");
    }

    /// A reference's result depends only on its own votes, so references
    /// that stay under `min_votes` — which the queries never look at — must leave the answer exactly as it was without them.
    #[test]
    fn references_below_min_votes_do_not_change_the_result() {
        use crate::classical::{PanakoHash, WangHash};

        let wang_cfg = WangMatchConfig::default();
        let panako_cfg = PanakoMatchConfig::default();
        assert_eq!((wang_cfg.min_votes, panako_cfg.min_votes), (5, 5));

        let wang_truth = mk(&(0..40).map(|i| 10 + i * 7).collect::<Vec<_>>(), 0);
        let panako_truth = mk_panako_fp(
            &(0..40)
                .map(|i| (10 + i * 9, 14 + i * 9, 20 + i * 9))
                .collect::<Vec<_>>(),
            0,
        );
        let mut wang = WangIndex::build(core::slice::from_ref(&wang_truth), 1_000);
        let mut panako = PanakoIndex::build(core::slice::from_ref(&panako_truth), 1_000);
        let wang_alone = wang.query(&wang_truth, &wang_cfg).expect("self-match");
        let panako_alone = panako
            .query(&panako_truth, &panako_cfg)
            .expect("self-match");

        // 300 references sharing four of the query's 40 hashes each: one
        // vote short of the threshold, at scattered times.
        for n in 0..300_u32 {
            let shared = (0..4_u32).map(|k| ((n + k * 9) % 40, n * 3 + k));
            wang.insert(
                &WangFingerprint {
                    hashes: shared
                        .clone()
                        .map(|(hash, t_anchor)| WangHash { hash, t_anchor })
                        .collect(),
                    frames_per_sec: 62.5,
                },
                1_000,
            );
            panako.insert(
                &PanakoFingerprint {
                    hashes: shared
                        .map(|(hash, t_anchor)| PanakoHash {
                            hash,
                            t_anchor,
                            t_c: t_anchor + 10,
                        })
                        .collect(),
                    frames_per_sec: 62.5,
                },
                1_000,
            );
        }
        assert_eq!(wang.query(&wang_truth, &wang_cfg), Some(wang_alone));
        assert_eq!(panako.query(&panako_truth, &panako_cfg), Some(panako_alone));
    }

    /// Two silent stretches line up at a hundred offsets with more hits than a
    /// noisy true alignment has. They used to take all the places for offsets to
    /// verify, and a clip with a second of silence in front was not found.
    #[test]
    fn haitsma_index_looks_past_shared_silence() {
        let mut rng = crate::matching::XorShift(0x0051_1E7C);
        let mut refs: Vec<HaitsmaFingerprint> = (0..20)
            .map(|_| {
                let music = (0..3_000).map(|_| rng.next() | 1);
                mk_haitsma_fp(
                    &core::iter::repeat_n(0, 60).chain(music).collect::<Vec<_>>(),
                    78.125,
                )
            })
            .collect();
        // One frame in twenty survives, the others have one wrong bit.
        let noisy = refs[7].frames[1_000..1_700].iter().enumerate();
        let noisy = noisy.map(|(i, &f)| if i % 20 == 0 { f } else { f ^ 2 << (i % 31) });
        let clip: Vec<u32> = core::iter::repeat_n(0, 60).chain(noisy).collect();
        let index = HaitsmaIndex::build(&refs, 100);
        let query = mk_haitsma_fp(&clip, 78.125);
        let cfg = HaitsmaMatchConfig::default();
        let (id, result) = index.query(&query, &cfg).expect("the clip is in track 7");
        assert_eq!((id, result.offset.frames), (7, 940));
        let matcher = crate::matching::HaitsmaMatcher::new(cfg);
        assert_eq!(result, matcher.match_one(&query, &refs.swap_remove(7)));
    }

    /// A query of `n` frames, and references that share frames with it at chosen
    /// offsets and are noise everywhere else.
    struct Planted {
        rng: crate::matching::XorShift,
        query: Vec<u32>,
    }

    impl Planted {
        fn new(n: usize) -> Self {
            let mut rng = crate::matching::XorShift(0x91A7_7ED5);
            let query = (0..n).map(|_| rng.next() | 1).collect();
            Self { rng, query }
        }

        fn noise(&mut self, n: usize) -> Vec<u32> {
            (0..n).map(|_| self.rng.next() & !1).collect()
        }

        /// Put the query into `reference` at `offset`, with one wrong bit in all
        /// frames but `exact` of them.
        fn plant(&self, reference: &mut [u32], offset: usize, exact: usize) {
            for (i, &frame) in self.query.iter().enumerate() {
                let wrong = if i % 8 == 0 && i / 8 < exact { 0 } else { 2 };
                reference[offset + i] = frame ^ wrong;
            }
        }

        fn query(&self) -> HaitsmaFingerprint {
            mk_haitsma_fp(&self.query, 78.125)
        }
    }

    fn short_overlaps() -> HaitsmaMatchConfig {
        HaitsmaMatchConfig::default().with_min_overlap_frames(40)
    }

    /// References are verified in the order of their hits, up to 4,096 of them.
    #[test]
    fn haitsma_index_verifies_the_references_with_most_hits() {
        let mut planted = Planted::new(64);
        // Each has one frame of the query, and the last two as well.
        let mut refs: Vec<Vec<u32>> = (0..4_200).map(|_| planted.noise(64)).collect();
        for (i, r) in refs.iter_mut().enumerate() {
            r[i % 64] = planted.query[i % 64];
        }
        let fingerprints = |refs: &[Vec<u32>]| -> Vec<HaitsmaFingerprint> {
            refs.iter().map(|r| mk_haitsma_fp(r, 78.125)).collect()
        };
        let cfg = short_overlaps();
        planted.plant(&mut refs[4_198], 0, 2);
        let index = HaitsmaIndex::build(&fingerprints(&refs), 100);
        let found = index.query(&planted.query(), &cfg).map(|(id, _)| id);
        assert_eq!(found, Some(4_198), "more hits than 4,198 others");

        // With as few hits as the others it is still among the first 4,096.
        planted.plant(&mut refs[4_000], 0, 1);
        refs[4_198] = planted.noise(64);
        let index = HaitsmaIndex::build(&fingerprints(&refs), 100);
        let found = index.query(&planted.query(), &cfg).map(|(id, _)| id);
        assert_eq!(found, Some(4_000), "as many hits as the others");
    }

    /// Of one reference the eight offsets with the most hits are verified; of
    /// those that have as many, the ones closest to zero.
    #[test]
    fn haitsma_index_verifies_eight_offsets_of_a_reference() {
        let mut planted = Planted::new(64);
        for (decoys, hits, found) in [(7, 3, true), (8, 3, false), (20, 1, true)] {
            let mut reference = planted.noise(3_000);
            planted.plant(&mut reference, 5, 1);
            for decoy in 1..=decoys {
                for hit in 0..hits {
                    reference[100 * decoy + 20 + hit] = planted.query[20 + hit];
                }
            }
            let index = HaitsmaIndex::build(&[mk_haitsma_fp(&reference, 78.125)], 100);
            let result = index.query(&planted.query(), &short_overlaps());
            let offset = result.map(|(_, r)| r.offset.frames);
            let want = found.then_some(5);
            assert_eq!(offset, want, "{decoys} decoys with {hits} hits");
        }
    }

    /// Offsets with too short an overlap do not take the places of others.
    #[test]
    fn haitsma_index_leaves_out_short_overlaps() {
        let mut planted = Planted::new(64);
        let mut reference = planted.noise(200);
        planted.plant(&mut reference, 100, 1);
        // The last frames of the query at the start of the reference, in ten ways.
        for i in 0..10 {
            reference[2 * i] = planted.query[63 - i];
            reference[2 * i + 1] = planted.query[62 - i];
        }
        let index = HaitsmaIndex::build(&[mk_haitsma_fp(&reference, 78.125)], 100);
        let result = index.query(&planted.query(), &short_overlaps());
        assert_eq!(result.map(|(_, r)| r.offset.frames), Some(100));
    }

    /// How many postings a query may read depends on how many hashes it has.
    #[test]
    fn landmark_indexes_read_enough_for_a_common_recording() {
        use crate::classical::{PanakoHash, WangHash};

        let wang = WangFingerprint {
            hashes: (0..1_000)
                .map(|i| WangHash {
                    hash: i,
                    t_anchor: i,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let index = WangIndex::build(&alloc::vec![wang.clone(); 60], 100);
        let found = index.query_top_k(&wang, &WangMatchConfig::default(), 100);
        assert_eq!(found.len(), 60);
        assert!(found.iter().all(|(_, r)| r.votes == 1_000));

        let panako = PanakoFingerprint {
            hashes: (0..1_000)
                .map(|i| PanakoHash {
                    hash: i,
                    t_anchor: i,
                    t_c: i + 50,
                })
                .collect(),
            frames_per_sec: 62.5,
        };
        let index = PanakoIndex::build(&alloc::vec![panako.clone(); 30], 100);
        let found = index.query_top_k(&panako, &PanakoMatchConfig::default(), 100);
        assert_eq!(found.len(), 30);
        assert!(found.iter().all(|(_, r)| r.votes == 1_000));
    }

    /// As documented: the smallest of the ids removed together is the first to
    /// be used again.
    #[test]
    fn ids_removed_together_are_used_again_in_order() {
        let fp = mk_haitsma_fp(&Planted::new(300).query, 78.125);
        let mut index = HaitsmaIndex::build(&alloc::vec![fp.clone(); 6], 100);
        assert_eq!(index.remove_many(&[4, 1, 3]), 3);
        let ids: Vec<usize> = (0..4).map(|_| index.insert(&fp, 100)).collect();
        assert_eq!(ids, [1, 3, 4, 6]);
    }

    /// Limits that let everything through must not overflow the bit count.
    #[test]
    fn haitsma_index_takes_any_limits() {
        let mut rng = crate::matching::XorShift(0x0BAD_CAFE);
        let frames: Vec<u32> = (0..600).map(|_| rng.next()).collect();
        let noisy: Vec<u32> = frames.iter().map(|f| f ^ (rng.next() & 1)).collect();
        let index = HaitsmaIndex::build(&[mk_haitsma_fp(&frames, 78.125)], 100);
        for (max_ber, min_significance) in [
            (f32::INFINITY, f32::NEG_INFINITY),
            (f32::MAX, f32::MIN),
            (1e18, -1e18),
        ] {
            let cfg = HaitsmaMatchConfig {
                max_ber,
                min_significance,
                ..Default::default()
            };
            let found = index.query(&mk_haitsma_fp(&noisy, 78.125), &cfg);
            assert_eq!(found.map(|(_, r)| r.offset.frames), Some(0));
        }
    }

    /// A removed reference that repeats frame values has each of its keys
    /// visited once; the result must still equal a build that never held
    /// it, including for the keys it shares with a survivor.
    #[test]
    fn haitsma_remove_handles_references_that_repeat_frames() {
        let real = |seed: u32| {
            mk_haitsma_fp(
                &(0..600)
                    .map(|i| (i as u32).wrapping_mul(seed))
                    .collect::<Vec<_>>(),
                78.125,
            )
        };
        // An 8-frame loop whose values are also the first 8 frames of
        // `real(7919)`.
        let looped = mk_haitsma_fp(
            &(0..600).map(|i| (i % 8) as u32 * 7919).collect::<Vec<_>>(),
            78.125,
        );
        let refs = [real(7919), looped.clone(), real(40503), looped];
        let mut removed = HaitsmaIndex::build(&refs, 100_000);
        assert!(removed.remove(1));
        assert_eq!(removed.remove_many(&[3, 3]), 1);

        let rebuilt = HaitsmaIndex::build(&[refs[0].clone(), refs[2].clone()], 100_000);
        assert_eq!(removed.len(), rebuilt.len());
        let cfg = HaitsmaMatchConfig {
            min_overlap_frames: 256,
            ..Default::default()
        };
        for (query, removed_id, rebuilt_id) in [(&refs[0], 0, 0), (&refs[2], 2, 1)] {
            let got = removed.query(query, &cfg).expect("survivor must match");
            let want = rebuilt.query(query, &cfg).expect("survivor must match");
            assert_eq!((got.0, want.0), (removed_id, rebuilt_id));
            assert_eq!(got.1, want.1);
        }
    }

    /// Enrolling and then erasing one pathological reference — 100 000
    /// identical frames — used to leave the index about 2.5 MB heavier for
    /// good: 400 KB of over-limit scratch (one entry per posting past the
    /// stop-hash limit) and the table slots reserved for frames that all
    /// turned out to be one key.
    #[test]
    fn a_removed_reference_gives_its_memory_back() {
        let real = mk_haitsma_fp(
            &(0..600)
                .map(|i| (i as u32).wrapping_mul(7919))
                .collect::<Vec<_>>(),
            78.125,
        );
        let mut index = HaitsmaIndex::build(&[real], 100);
        let before = index.estimated_bytes();
        let id = index.insert(&mk_haitsma_fp(&[0xDEAD_BEEF; 100_000], 78.125), 100);
        assert!(index.remove(id));
        let after = index.estimated_bytes();
        assert!(
            after <= before + 64 * 1024,
            "footprint went from {before} to {after} bytes"
        );
    }

    /// Purging most of a catalog must shrink it: the tables used to stay at
    /// their peak size however few keys were left.
    #[test]
    fn purging_most_of_a_catalog_shrinks_it() {
        use crate::classical::{PanakoHash, WangHash};

        const REFS: u32 = 200;
        const HASHES: u32 = 500;
        let key = |r: u32, i: u32| (r * HASHES + i).wrapping_mul(2_654_435_761);
        let wang_refs: Vec<WangFingerprint> = (0..REFS)
            .map(|r| WangFingerprint {
                hashes: (0..HASHES)
                    .map(|i| WangHash {
                        hash: key(r, i),
                        t_anchor: i,
                    })
                    .collect(),
                frames_per_sec: 62.5,
            })
            .collect();
        let panako_refs: Vec<PanakoFingerprint> = (0..REFS)
            .map(|r| PanakoFingerprint {
                hashes: (0..HASHES)
                    .map(|i| PanakoHash {
                        hash: key(r, i),
                        t_anchor: i,
                        t_c: i + 10,
                    })
                    .collect(),
                frames_per_sec: 62.5,
            })
            .collect();
        let haitsma_refs: Vec<HaitsmaFingerprint> = (0..REFS)
            .map(|r| mk_haitsma_fp(&(0..HASHES).map(|i| key(r, i)).collect::<Vec<_>>(), 78.125))
            .collect();
        let mut wang = WangIndex::build(&wang_refs, 100);
        let mut panako = PanakoIndex::build(&panako_refs, 100);
        let mut haitsma = HaitsmaIndex::build(&haitsma_refs, 100);
        let before = [
            wang.estimated_bytes(),
            panako.estimated_bytes(),
            haitsma.estimated_bytes(),
        ];

        let purged: Vec<usize> = (0..REFS as usize).filter(|id| id % 10 != 0).collect();
        assert_eq!(wang.remove_many(&purged), purged.len());
        assert_eq!(panako.remove_many(&purged), purged.len());
        assert_eq!(haitsma.remove_many(&purged), purged.len());
        let after = [
            wang.estimated_bytes(),
            panako.estimated_bytes(),
            haitsma.estimated_bytes(),
        ];
        for (kind, (before, after)) in ["wang", "panako", "haitsma"]
            .into_iter()
            .zip(before.into_iter().zip(after))
        {
            assert!(
                after * 2 < before,
                "{kind}: {before} bytes before the purge, {after} after"
            );
        }

        // The survivors are still found.
        let cfg = WangMatchConfig::default();
        assert_eq!(
            wang.query(&wang_refs[190], &cfg).map(|hit| hit.0),
            Some(190)
        );
        assert_eq!(wang.query(&wang_refs[191], &cfg), None);
    }
}
