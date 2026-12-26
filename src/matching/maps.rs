//! Fast map aliases and sorted-posting helpers for matching hot paths.
//!
//! With the `std` feature, use the standard `HashMap` with
//! `foldhash::fast::RandomState` for O(1) expected lookups with much
//! faster hashing than SipHash on integer keys. The hasher is seeded at run
//! time, so builds are reproducible and results never depend on iteration
//! order. Without `std`, fall back to [`alloc::collections::BTreeMap`]
//! so the matching module stays `no_std + alloc` capable.
//!
//! [`SortedPostings`] provides an alternative to `HashMap<u32, Vec<u32>>`
//! for the inverted-index step: flat sorted arrays with a slot table in
//! front. Eliminates per-unique-hash allocations and improves cache
//! locality (contiguous memory vs pointer-chasing hash nodes).

extern crate alloc;

#[cfg(feature = "std")]
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, foldhash::fast::RandomState>;

#[cfg(not(feature = "std"))]
pub(crate) use alloc::collections::BTreeMap as HashMap;

/// Set alias matching [`HashMap`]: foldhash-backed under `std`, `BTreeSet`
/// otherwise.
#[cfg(feature = "std")]
pub(crate) type HashSet<K> = std::collections::HashSet<K, foldhash::fast::RandomState>;

#[cfg(not(feature = "std"))]
pub(crate) use alloc::collections::BTreeSet as HashSet;

/// Create an empty set.
#[cfg(feature = "std")]
#[inline]
pub(crate) fn hashset_new<K: core::hash::Hash + Eq>() -> HashSet<K> {
    HashSet::with_hasher(foldhash::fast::RandomState::default())
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn hashset_new<K: Ord>() -> HashSet<K> {
    HashSet::new()
}

/// Create a map with pre-allocated capacity (HashMap) or just empty (BTreeMap).
#[cfg(feature = "std")]
#[inline]
pub(crate) fn hashmap_with_capacity<K: core::hash::Hash + Eq, V>(cap: usize) -> HashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, foldhash::fast::RandomState::default())
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn hashmap_with_capacity<K: Ord, V>(_cap: usize) -> HashMap<K, V> {
    HashMap::new()
}

use alloc::vec::Vec;

/// Spreads `key` over all 32 bits, for slots taken from the top ones. The
/// multiplier is odd, so distinct keys stay distinct.
#[inline]
fn mix(key: u32) -> u32 {
    key.wrapping_mul(0x9E37_79B1)
}

/// One-bit-per-slot membership filter over `u32` keys.
///
/// [`KeyFilter::may_contain`] is `true` for every key the filter was built
/// from, and for a small share of the others (about one in
/// `slots_per_key`). It is used to skip work an exact lookup would only
/// have found pointless: the reference entries no query key can hit, the
/// probes no reference frame can answer.
#[derive(Clone, Debug)]
pub(crate) struct KeyFilter {
    words: Vec<u64>,
    /// `32 − log2(slots)`: a slot is the top bits of a multiplicative hash
    /// of the key.
    shift: u32,
}

impl KeyFilter {
    /// Build a filter with `slots_per_key` slots per key, rounded up to a
    /// power of two between 64 and 2^24 slots (2 MiB).
    pub(crate) fn new(keys: impl ExactSizeIterator<Item = u32>, slots_per_key: usize) -> Self {
        Self::of_mixed(keys.map(mix), slots_per_key)
    }

    /// [`new`](Self::new) for keys that went through [`mix`].
    fn of_mixed(keys: impl ExactSizeIterator<Item = u32>, slots_per_key: usize) -> Self {
        let slots = keys
            .len()
            .saturating_mul(slots_per_key)
            .clamp(64, 1 << 24)
            .next_power_of_two();
        let mut filter = Self {
            words: alloc::vec![0; slots / 64],
            shift: 32 - slots.trailing_zeros(),
        };
        for key in keys {
            let slot = (key >> filter.shift) as usize;
            filter.words[slot / 64] |= 1 << (slot % 64);
        }
        filter
    }

    /// `false` only if `key` is not one of the keys the filter was built
    /// from.
    #[inline]
    pub(crate) fn may_contain(&self, key: u32) -> bool {
        self.may_contain_mixed(mix(key))
    }

    #[inline]
    fn may_contain_mixed(&self, key: u32) -> bool {
        let slot = (key >> self.shift) as usize;
        self.words[slot / 64] & (1 << (slot % 64)) != 0
    }
}

/// A sorted inverted index over one reference's `(hash, posting)` pairs. A
/// posting is `t_anchor` for Wang and `(t_anchor, t_c)` for Panako.
///
/// Replaces `HashMap<hash, Vec<posting>>` with flat arrays ordered by the
/// mixed hash (see [`mix`]). The top bits of a mixed hash pick a slot, and
/// `slots` says which hashes are in it, about one. Hashes crafted to share a
/// slot are still found by binary search.
#[derive(Clone, Debug)]
pub(crate) struct SortedPostings<P> {
    /// Unique mixed hashes in ascending order.
    hashes: Vec<u32>,
    /// Answers most lookups of an absent hash with one predictable branch.
    filter: KeyFilter,
    /// The hashes of slot `s` are `hashes[slots[s]..slots[s + 1]]`.
    slots: Vec<u32>,
    /// `32 − log2(number of slots)`.
    shift: u32,
    /// `starts[i]` is the first index into `postings` for `hashes[i]`.
    /// `starts[i+1]` is one-past-last (so `starts.len() == hashes.len() + 1`).
    starts: Vec<u32>,
    /// Postings, grouped by hash.
    postings: Vec<P>,
}

impl SortedPostings<u32> {
    /// Build from a flat slice of `(hash, t_anchor)` pairs.
    ///
    /// Drops entries where the hash appears in more than `max_postings`
    /// positions (stop-hash removal). Returns `None` if nothing remains.
    #[cfg(test)]
    pub(crate) fn build(pairs: &[(u32, u32)], max_postings: u32) -> Option<Self> {
        let pairs = pairs.iter().map(|&(hash, t)| (mix(hash), t)).collect();
        Self::from_pairs(pairs, max_postings, |slot| slot.sort_unstable())
    }

    /// Build from [`WangHash`] anchors without an intermediate projection
    /// buffer in the caller (audit perf #6).
    ///
    /// With `wanted`, only hashes the filter may contain are indexed. A
    /// kept hash keeps every one of its postings, so its stop-hash count —
    /// and with it every lookup of a wanted hash — is the same as in the
    /// full index.
    pub(crate) fn build_from_wang(
        hashes: &[crate::classical::WangHash],
        max_postings: u32,
        wanted: Option<&KeyFilter>,
    ) -> Option<Self> {
        let pairs = wanted_pairs(hashes, |h| (h.hash, h.t_anchor), wanted);
        // By anchor within a hash.
        Self::from_pairs(pairs, max_postings, |slot| slot.sort_unstable())
    }
}

impl SortedPostings<(u32, u32)> {
    /// Build from [`PanakoHash`](crate::classical::PanakoHash)es, with
    /// `wanted` as in [`build_from_wang`](SortedPostings::build_from_wang).
    ///
    /// The postings of a hash stay in the order of the fingerprint, which
    /// fixes the order RANSAC samples them in.
    pub(crate) fn build_from_panako(
        hashes: &[crate::classical::PanakoHash],
        max_postings: u32,
        wanted: Option<&KeyFilter>,
    ) -> Option<Self> {
        let pairs = wanted_pairs(hashes, |h| (h.hash, (h.t_anchor, h.t_c)), wanted);
        // Stable: see above.
        Self::from_pairs(pairs, max_postings, |slot| {
            slot.sort_by_key(|&(hash, _)| hash)
        })
    }
}

/// `pair` of every hash whose key `wanted` may contain, or of all of them,
/// with the hash mixed.
fn wanted_pairs<H, P>(
    hashes: &[H],
    pair: impl Fn(&H) -> (u32, P),
    wanted: Option<&KeyFilter>,
) -> Vec<(u32, P)> {
    let mixed = |(hash, posting)| (mix(hash), posting);
    match wanted {
        None => hashes.iter().map(pair).map(mixed).collect(),
        Some(wanted) => hashes
            .iter()
            .map(pair)
            .filter(|&(hash, _)| wanted.may_contain(hash))
            .map(mixed)
            .collect(),
    }
}

impl<P: Copy> SortedPostings<P> {
    /// Build from `(mixed hash, posting)` pairs. `sort_slot` gets the pairs
    /// of one slot, in the order they came in, and sorts them by hash. A hash
    /// with more than `max_postings` of them is left out; `None` if that
    /// leaves nothing.
    fn from_pairs(
        mut pairs: Vec<(u32, P)>,
        max_postings: u32,
        sort_slot: impl Fn(&mut [(u32, P)]),
    ) -> Option<Self> {
        /// Up to this many pairs are sorted directly.
        const FEW: usize = 32;

        if pairs.is_empty() {
            return None;
        }
        let n_slots = pairs.len().clamp(16, 1 << 24).next_power_of_two();
        let shift = 32 - n_slots.trailing_zeros();
        let slot = |hash: u32| (hash >> shift) as usize;

        let mut slots = alloc::vec![0u32; n_slots + 1];
        let sorted = if pairs.len() <= FEW {
            // Sorted by hash is sorted by slot too.
            sort_slot(&mut pairs);
            pairs
        } else {
            // A counting sort by slot, then the few pairs of each by hash.
            for &(hash, _) in &pairs {
                slots[slot(hash) + 1] += 1;
            }
            for s in 0..n_slots {
                slots[s + 1] += slots[s];
            }
            let mut sorted = pairs.clone();
            for &pair in &pairs {
                let next = &mut slots[slot(pair.0)];
                sorted[*next as usize] = pair;
                *next += 1;
            }
            slots.fill(0);
            for of_slot in sorted.chunk_by_mut(|a, b| slot(a.0) == slot(b.0)) {
                if of_slot.len() > 1 {
                    sort_slot(of_slot);
                }
            }
            sorted
        };

        // One run per hash; a run longer than `max_postings` is a stop-hash.
        let kept_runs = || {
            sorted
                .chunk_by(|a, b| a.0 == b.0)
                .filter(|run| run.len() as u64 <= u64::from(max_postings))
        };
        // Counted first so the three arrays are allocated once, exactly.
        let (n_hashes, n_postings) = kept_runs().fold((0, 0), |(hashes, postings), run| {
            (hashes + 1, postings + run.len())
        });
        if n_hashes == 0 {
            return None;
        }

        let mut hashes = Vec::with_capacity(n_hashes);
        let mut starts = Vec::with_capacity(n_hashes + 1);
        let mut postings = Vec::with_capacity(n_postings);
        for run in kept_runs() {
            hashes.push(run[0].0);
            starts.push(postings.len() as u32);
            postings.extend(run.iter().map(|&(_, posting)| posting));
        }
        starts.push(postings.len() as u32); // sentinel

        for &hash in &hashes {
            slots[slot(hash) + 1] += 1;
        }
        for s in 0..n_slots {
            slots[s + 1] += slots[s];
        }

        Some(Self {
            filter: KeyFilter::of_mixed(hashes.iter().copied(), 16),
            hashes,
            slots,
            shift,
            starts,
            postings,
        })
    }

    /// The postings of `hash`, or an empty slice if it has none. Wang's are
    /// in ascending order.
    #[inline]
    pub(crate) fn get(&self, hash: u32) -> &[P] {
        &self.postings[self.range(hash)]
    }

    /// Where the postings of `hash` are in [`all`](Self::all).
    #[inline]
    pub(crate) fn range(&self, hash: u32) -> core::ops::Range<usize> {
        let hash = mix(hash);
        if !self.filter.may_contain_mixed(hash) {
            return 0..0;
        }
        let slot = (hash >> self.shift) as usize;
        let first = self.slots[slot] as usize;
        match self.hashes[first..self.slots[slot + 1] as usize].binary_search(&hash) {
            Ok(i) => self.starts[first + i] as usize..self.starts[first + i + 1] as usize,
            Err(_) => 0..0,
        }
    }

    /// Every posting, grouped by hash.
    #[inline]
    pub(crate) fn all(&self) -> &[P] {
        &self.postings
    }

    /// Total number of postings.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.postings.len()
    }

    /// Number of unique hashes in the index.
    #[inline]
    pub(crate) fn num_hashes(&self) -> usize {
        self.hashes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_filter_never_misses_and_passes_few_others() {
        let mut x: u32 = 0x1234_5678;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for n in [0_usize, 1, 5, 1_000, 50_000] {
            let keys: Vec<u32> = (0..n).map(|_| next()).collect();
            let filter = KeyFilter::new(keys.iter().copied(), 16);
            assert!(keys.iter().all(|&key| filter.may_contain(key)), "n = {n}");
            let strangers = (0..20_000).filter(|_| filter.may_contain(next())).count();
            assert!(
                strangers < 20_000 / 8,
                "n = {n}: {strangers} of 20000 passed"
            );
        }
    }

    /// Indexing only the hashes a query carries must answer every lookup of
    /// those hashes exactly as the full index does, stop-hashes included.
    #[test]
    fn filtered_build_answers_wanted_lookups_like_the_full_one() {
        use crate::classical::WangHash;

        let mut x: u32 = 0x9E37_79B9;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for max_postings in [0_u32, 1, 3, u32::MAX] {
            let reference: Vec<WangHash> = (0..2_000)
                .map(|_| WangHash {
                    hash: next() % 600,
                    t_anchor: next() % 5_000,
                })
                .collect();
            let wanted_keys: Vec<u32> = (0..40).map(|_| next() % 700).collect();
            let wanted = KeyFilter::new(wanted_keys.iter().copied(), 16);

            let full = SortedPostings::build_from_wang(&reference, max_postings, None);
            let filtered = SortedPostings::build_from_wang(&reference, max_postings, Some(&wanted));
            let get = |index: &Option<SortedPostings<u32>>, hash| {
                index.as_ref().map_or(Vec::new(), |i| i.get(hash).to_vec())
            };
            for &key in &wanted_keys {
                assert_eq!(get(&filtered, key), get(&full, key), "hash {key}");
            }
            if let (Some(full), Some(filtered)) = (&full, &filtered) {
                assert!(filtered.len() <= full.len());
            }
        }
    }

    #[test]
    fn build_allocates_each_array_exactly() {
        let pairs: Vec<(u32, u32)> = (0..500_u32).map(|i| (i % 50, i)).collect();
        let sp = SortedPostings::build(&pairs, 100).unwrap();
        assert_eq!(sp.hashes.capacity(), 50);
        assert_eq!(sp.starts.capacity(), 51);
        assert_eq!(sp.postings.capacity(), 500);
    }

    /// Hashes that all fall in one slot are told apart, and Panako's postings
    /// keep the order of the fingerprint.
    #[test]
    fn colliding_hashes_keep_their_postings_in_order() {
        use crate::classical::PanakoHash;

        let colliding: Vec<u32> = (0..u32::MAX)
            .filter(|&hash| mix(hash) >> 20 == 0)
            .take(40)
            .collect();
        let reference: Vec<PanakoHash> = (0..200_u32)
            .map(|i| PanakoHash {
                hash: colliding[(i * 7 % 40) as usize],
                t_anchor: 1_000 - i,
                t_b: 1_001,
                t_c: 1_002 + i,
            })
            .collect();
        let index = SortedPostings::build_from_panako(&reference, 100, None).unwrap();
        assert_eq!(index.num_hashes(), 40);
        for &hash in &colliding {
            let expected: Vec<(u32, u32)> = reference
                .iter()
                .filter(|h| h.hash == hash)
                .map(|h| (h.t_anchor, h.t_c))
                .collect();
            assert_eq!(index.get(hash), expected);
        }
    }

    #[test]
    fn empty_input() {
        assert!(SortedPostings::build(&[], 100).is_none());
    }

    #[test]
    fn single_hash() {
        let sp = SortedPostings::build(&[(42, 10)], 100).unwrap();
        assert_eq!(sp.get(42), &[10]);
        assert!(sp.get(99).is_empty());
    }

    #[test]
    fn multiple_anchors_same_hash_sorted() {
        let sp = SortedPostings::build(&[(7, 100), (7, 200), (7, 50)], 100).unwrap();
        assert_eq!(sp.get(7), &[50, 100, 200]);
    }

    #[test]
    fn multiple_hashes() {
        let sp =
            SortedPostings::build(&[(1, 10), (2, 20), (1, 30), (3, 40), (2, 50)], 100).unwrap();
        assert_eq!(sp.get(1), &[10, 30]);
        assert_eq!(sp.get(2), &[20, 50]);
        assert_eq!(sp.get(3), &[40]);
        assert!(sp.get(99).is_empty());
    }

    #[test]
    fn stop_hash_filtered() {
        let sp = SortedPostings::build(&[(0, 1), (0, 2), (0, 3), (1, 10)], 2).unwrap();
        assert!(sp.get(0).is_empty());
        assert_eq!(sp.get(1), &[10]);
    }

    #[test]
    fn all_stop_hashes() {
        assert!(SortedPostings::build(&[(0, 1), (0, 2), (0, 3)], 2).is_none());
    }

    #[test]
    fn large_input() {
        let mut pairs = Vec::new();
        for hash in 0..1000u32 {
            for t in 0..5u32 {
                pairs.push((hash, t * 10));
            }
        }
        let sp = SortedPostings::build(&pairs, 10).unwrap();
        for hash in 0..1000 {
            assert_eq!(sp.get(hash).len(), 5);
        }
    }

    #[test]
    fn deterministic_order() {
        let sp1 = SortedPostings::build(&[(3, 30), (1, 10), (2, 20)], 100).unwrap();
        let sp2 = SortedPostings::build(&[(2, 20), (3, 30), (1, 10)], 100).unwrap();
        assert_eq!(sp1.get(1), sp2.get(1));
        assert_eq!(sp1.get(2), sp2.get(2));
        assert_eq!(sp1.get(3), sp2.get(3));
    }

    #[test]
    fn build_is_single_alloc_per_vector() {
        // Verify that for n pairs the index has exactly 3 vectors + 1 index.
        let pairs: Vec<(u32, u32)> = (0..500u32).map(|i| (i % 50, i)).collect();
        let sp = SortedPostings::build(&pairs, 100).unwrap();
        assert_eq!(sp.hashes.len(), 50); // 50 unique hashes
        assert_eq!(sp.len(), 500);
    }

    #[test]
    fn build_matches_naive_reference_on_random_input() {
        // Regression test for the in-place-sort build path: compare
        // against a naive BTreeMap grouping (the obvious reference
        // semantics) across randomized inputs, duplicate hashes,
        // duplicate pairs, and several stop-hash thresholds.
        let mut x: u32 = 0x9E37_79B9;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };

        for max_postings in [0u32, 1, 2, 3, 10, u32::MAX] {
            for n in [1usize, 2, 7, 64, 1000] {
                let pairs: Vec<(u32, u32)> = (0..n)
                    .map(|_| {
                        // Small hash space forces collisions and runs.
                        (next() % 20, next() % 500)
                    })
                    .collect();

                // Naive reference: group by hash, sort anchors, drop
                // stop-hashes.
                let mut groups: alloc::collections::BTreeMap<u32, Vec<u32>> =
                    alloc::collections::BTreeMap::new();
                for &(h, t) in &pairs {
                    groups.entry(h).or_default().push(t);
                }
                let expected: Vec<(u32, Vec<u32>)> = groups
                    .into_iter()
                    .filter(|(_, v)| v.len() as u32 <= max_postings)
                    .map(|(h, mut v)| {
                        v.sort_unstable();
                        (h, v)
                    })
                    .collect();

                let sp = SortedPostings::build(&pairs, max_postings);
                if expected.is_empty() {
                    assert!(sp.is_none(), "n={n} max_postings={max_postings}");
                    continue;
                }
                let sp = sp.expect("non-empty reference must build");
                assert_eq!(
                    sp.num_hashes(),
                    expected.len(),
                    "n={n} max_postings={max_postings}"
                );
                for (h, anchors) in &expected {
                    assert_eq!(
                        sp.get(*h),
                        anchors.as_slice(),
                        "hash={h} n={n} max_postings={max_postings}"
                    );
                }
            }
        }
    }
}
