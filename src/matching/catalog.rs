//! The storage the three 1:N indexes share: a compact inverted index and
//! the reference-id bookkeeping around it.

use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use super::maps::{HashMap, HashSet, hashmap_with_capacity, hashset_new};

/// One occurrence of a key in a reference, led by the reference id.
///
/// Reference ids stay below `u32::MAX` (the indexes refuse to grow past
/// that), so in a [`PostingMap`] slot a posting with that id is free to mean
/// something else: that its second word is the number of a block of postings.
pub(super) trait Posting: Copy {
    /// The first two words; the reference id is the first.
    fn words(self) -> (u32, u32);
    fn from_words(first: u32, second: u32) -> Self;

    #[inline]
    fn ref_id(self) -> u32 {
        self.words().0
    }

    /// The slot value that stands for block `block`.
    #[inline]
    fn in_block(block: u32) -> Self {
        Self::from_words(u32::MAX, block)
    }

    /// The block a slot value stands for, if it does.
    #[inline]
    fn block(self) -> Option<u32> {
        let (first, second) = self.words();
        (first == u32::MAX).then_some(second)
    }
}

/// Wang and Haitsma: `(ref_id, frame)`.
impl Posting for (u32, u32) {
    #[inline]
    fn words(self) -> (u32, u32) {
        self
    }
    #[inline]
    fn from_words(first: u32, second: u32) -> Self {
        (first, second)
    }
}

/// Panako: `(ref_id, t_anchor, t_c)`.
impl Posting for (u32, u32, u32) {
    #[inline]
    fn words(self) -> (u32, u32) {
        (self.0, self.1)
    }
    #[inline]
    fn from_words(first: u32, second: u32) -> Self {
        (first, second, 0)
    }
}

/// Entries in the smallest block, and the unit block numbers count in.
const UNIT: usize = 4;

/// The posting lists too long for a slot, all in one allocation.
///
/// A list lives in a block of `UNIT << class` entries. The first entry is a
/// header, `(length, class)`, so a lookup reads the header and the postings
/// together. A list that outgrows its block moves to one twice the size, and
/// the old block waits in the free list of its class, chained through the
/// headers.
#[derive(Clone, Debug)]
struct Blocks<P> {
    entries: Vec<P>,
    /// First free block of each class, [`NO_BLOCK`] if there is none.
    free: [u32; 32],
    /// Entries in free blocks.
    n_free: usize,
}

const NO_BLOCK: u32 = u32::MAX;

impl<P: Posting> Blocks<P> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            free: [NO_BLOCK; 32],
            n_free: 0,
        }
    }

    /// Index of the header of `block`.
    #[inline]
    fn start(block: u32) -> usize {
        block as usize * UNIT
    }

    #[inline]
    fn list(&self, block: u32) -> &[P] {
        let start = Self::start(block);
        let len = self.entries[start].words().0 as usize;
        &self.entries[start + 1..][..len]
    }

    /// An empty block of `class`.
    fn take(&mut self, class: u32) -> u32 {
        let size = UNIT << class;
        let block = self.free[class as usize];
        if block != NO_BLOCK {
            let header = &mut self.entries[Self::start(block)];
            self.free[class as usize] = header.words().0;
            *header = P::from_words(0, class);
            self.n_free -= size;
            return block;
        }
        let start = self.entries.len();
        if self.entries.capacity() - start < size {
            // A quarter more at a time: doubling could leave half of the
            // largest allocation of the index unused.
            self.entries.reserve_exact(size.max(start / 4));
        }
        self.entries.resize(start + size, P::from_words(0, 0));
        self.entries[start] = P::from_words(0, class);
        u32::try_from(start / UNIT)
            .ok()
            .filter(|&block| block != NO_BLOCK)
            .expect("an index holds at most 2^34 shared postings; shard the catalog")
    }

    fn release(&mut self, block: u32) {
        let header = &mut self.entries[Self::start(block)];
        let class = header.words().1;
        *header = P::from_words(self.free[class as usize], class);
        self.free[class as usize] = block;
        self.n_free += UNIT << class;
    }

    /// Append to the list in `block`; returns the block it is in now and its
    /// length.
    #[inline]
    fn push(&mut self, mut block: u32, posting: P) -> (u32, usize) {
        let (len, class) = self.entries[Self::start(block)].words();
        if len as usize == (UNIT << class) - 1 {
            block = self.move_list(block, class + 1);
        }
        let start = Self::start(block);
        let class = self.entries[start].words().1;
        self.entries[start] = P::from_words(len + 1, class);
        self.entries[start + 1 + len as usize] = posting;
        (block, len as usize + 1)
    }

    /// Move the list in `block` to a block of `class`, which must hold it.
    fn move_list(&mut self, block: u32, class: u32) -> u32 {
        let to = self.take(class);
        let (from, start) = (Self::start(block), Self::start(to));
        let len = self.entries[from].words().0;
        self.entries
            .copy_within(from + 1..from + 1 + len as usize, start + 1);
        self.entries[start] = P::from_words(len, class);
        self.release(block);
        to
    }

    /// Delete the postings of `block` that `dead` selects, keeping the order
    /// of the others, and return how many are left. Read-only until the first
    /// one, because removing one reference touches few lists.
    fn erase(&mut self, block: u32, dead: &impl Fn(P) -> bool) -> usize {
        let list = self.list(block);
        let len = list.len();
        let Some(first) = list.iter().position(|&p| dead(p)) else {
            return len;
        };
        let start = Self::start(block);
        let mut kept = first;
        for i in first + 1..len {
            let posting = self.entries[start + 1 + i];
            if !dead(posting) {
                self.entries[start + 1 + kept] = posting;
                kept += 1;
            }
        }
        let class = self.entries[start].words().1;
        self.entries[start] = P::from_words(kept as u32, class);
        kept
    }
}

/// Key → postings, in insertion order per key.
///
/// Most keys of a real catalog (82 % for Wang, 85 % for Panako, measured on
/// 300 references) have exactly one posting. That posting is the slot's
/// value, so such a key costs its slot and nothing else: 12 bytes for Wang
/// and Haitsma, 16 for Panako, plus the table's one control byte. A key with
/// more keeps them in a block, and its slot holds the block's number.
#[derive(Clone, Debug)]
pub(super) struct PostingMap<P> {
    slots: HashMap<u32, P>,
    blocks: Blocks<P>,
}

impl<P: Posting> PostingMap<P> {
    fn with_capacity(keys: usize) -> Self {
        Self {
            slots: hashmap_with_capacity(keys),
            blocks: Blocks::new(),
        }
    }

    /// Make room for `keys` more keys (nothing to do for the `no_std`
    /// `BTreeMap`).
    fn reserve(&mut self, keys: usize) {
        #[cfg(feature = "std")]
        self.slots.reserve(keys);
        #[cfg(not(feature = "std"))]
        let _ = keys;
    }

    /// Number of keys.
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The postings of `key`, oldest first; empty if there are none.
    #[inline]
    pub(super) fn get(&self, key: u32) -> &[P] {
        match self.slots.get(&key) {
            None => &[],
            Some(slot) => match slot.block() {
                None => core::slice::from_ref(slot),
                Some(block) => self.blocks.list(block),
            },
        }
    }

    /// Append a posting to `key` and return how many it then has.
    #[inline]
    fn push(&mut self, key: u32, posting: P) -> usize {
        debug_assert!(
            posting.block().is_none(),
            "reference id u32::MAX is reserved"
        );
        let mut is_new = false;
        let slot = self.slots.entry(key).or_insert_with(|| {
            is_new = true;
            posting
        });
        if is_new {
            return 1;
        }
        let block = slot.block().unwrap_or_else(|| {
            let block = self.blocks.take(0);
            self.blocks.push(block, *slot).0
        });
        let (block, len) = self.blocks.push(block, posting);
        *slot = P::in_block(block);
        len
    }

    /// Drop `key` and its postings.
    fn remove(&mut self, key: u32) {
        if let Some(block) = self.slots.remove(&key).and_then(P::block) {
            self.blocks.release(block);
        }
    }

    /// Drop every key with more than `limit` postings and return them.
    fn remove_longer_than(&mut self, limit: u32) -> HashSet<u32> {
        let Self { slots, blocks } = self;
        let mut removed = hashset_new();
        slots.retain(|&key, slot| {
            let block = slot.block();
            let len = block.map_or(1, |block| blocks.list(block).len());
            let keep = len <= limit as usize;
            if !keep {
                removed.insert(key);
                if let Some(block) = block {
                    blocks.release(block);
                }
            }
            keep
        });
        removed
    }

    /// Delete every posting `dead` selects, and the keys that leaves without
    /// any. Visits each slot once and never rehashes.
    fn erase(&mut self, dead: impl Fn(P) -> bool) {
        let Self { slots, blocks } = self;
        slots.retain(|_, slot| keep_survivors(slot, blocks, &dead));
    }

    /// [`erase`](Self::erase) for the postings of one key.
    fn erase_key(&mut self, key: u32, dead: impl Fn(P) -> bool) {
        if let Some(slot) = self.slots.get_mut(&key)
            && !keep_survivors(slot, &mut self.blocks, &dead)
        {
            self.slots.remove(&key);
        }
    }

    /// Give back memory once removals leave the slot table under a quarter
    /// full, or most of the block entries free.
    ///
    /// Either visits every entry, so it waits for that much slack, and the
    /// table keeps room for the entry count to double before it grows again.
    /// The `no_std` `BTreeMap` fallback frees nodes as it goes.
    fn shrink_if_sparse(&mut self) {
        #[cfg(feature = "std")]
        if self.slots.len() < self.slots.capacity() / 4 {
            self.slots.shrink_to(self.slots.len() * 2);
        }
        if self.blocks.n_free > self.blocks.entries.len() / 2 {
            self.pack_blocks();
        }
    }

    /// Copy the blocks in use to a new allocation of exactly their size.
    fn pack_blocks(&mut self) {
        let old = core::mem::replace(&mut self.blocks, Blocks::new());
        let entries = &mut self.blocks.entries;
        entries.reserve_exact(old.entries.len() - old.n_free);
        for slot in self.slots.values_mut() {
            if let Some(block) = slot.block() {
                let start = Blocks::<P>::start(block);
                let class = old.entries[start].words().1;
                *slot = P::in_block((entries.len() / UNIT) as u32);
                entries.extend_from_slice(&old.entries[start..][..UNIT << class]);
            }
        }
    }

    /// Heap bytes held.
    fn heap_bytes(&self) -> usize {
        #[cfg(feature = "std")]
        let slots = table_bytes::<(u32, P)>(self.slots.capacity());
        #[cfg(not(feature = "std"))]
        let slots = self.slots.len() * (size_of::<(u32, P)>() + BTREEMAP_NODE_OVERHEAD);
        slots + self.blocks.entries.capacity() * size_of::<P>()
    }
}

/// Delete the postings of `slot` that `dead` selects. `false` if none are
/// left, and the slot is to be dropped.
///
/// A list gives its block back as it shrinks: a single survivor moves into
/// the slot, and a list that fits a smaller block moves to one. A catalog
/// purge would otherwise keep every surviving list at its peak size.
#[inline]
fn keep_survivors<P: Posting>(
    slot: &mut P,
    blocks: &mut Blocks<P>,
    dead: &impl Fn(P) -> bool,
) -> bool {
    let Some(block) = slot.block() else {
        return !dead(*slot);
    };
    let before = blocks.list(block).len();
    let left = blocks.erase(block, dead);
    if left == before {
        return true;
    }
    if left <= 1 {
        if let [only] = *blocks.list(block) {
            *slot = only;
        }
        blocks.release(block);
        return left == 1;
    }
    let fits = ((left + 1).div_ceil(UNIT))
        .next_power_of_two()
        .trailing_zeros();
    if fits < blocks.entries[Blocks::<P>::start(block)].words().1 {
        *slot = P::in_block(blocks.move_list(block, fits));
    }
    true
}

/// Approximate per-node overhead (bytes) of the `no_std` `BTreeMap`
/// fallback, per entry. Used only for the `estimated_bytes` diagnostics.
#[cfg(not(feature = "std"))]
const BTREEMAP_NODE_OVERHEAD: usize = 48;

/// Heap bytes of a SwissTable of `T` with the given `capacity()`.
///
/// The capacity is 7/8 of a power-of-two bucket count, and each bucket holds
/// one `T` plus one control byte, with one SIMD group of trailing control
/// bytes. Reconstructing that layout matches the allocation the table really
/// makes.
#[cfg(feature = "std")]
fn table_bytes<T>(capacity: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let buckets = (capacity * 8 / 7).next_power_of_two();
    buckets * (size_of::<T>() + 1) + 16
}

/// The inverted index of a catalog and which references are in it.
#[derive(Clone, Debug)]
pub(super) struct Catalog<P> {
    pub(super) postings: PostingMap<P>,
    /// Frame rate of each reference, for offset conversion; NaN once removed.
    pub(super) fps: Vec<f32>,
    /// Liveness bit parallel to `fps`. Bookkeeping for `live_count` and slot
    /// reuse: removal is physical, so a query needs no guard.
    live: Vec<bool>,
    /// LIFO stack of removed ids, reused by `insert` so enroll/erase churn
    /// does not grow the id space.
    vacant: Vec<u32>,
    /// Number of set bits in `live`.
    live_count: usize,
    /// Keys dropped for having more postings than the limit. They stay
    /// suppressed for the lifetime of the index, **including after the
    /// references that pushed them over the limit are removed**: a later
    /// reference carrying such a key is not matched on it. A lower limit on a
    /// later insert stops only the keys that insert touches, and a higher one
    /// does not bring stopped keys back.
    stopped: HashSet<u32>,
}

impl<P: Posting> Catalog<P> {
    /// A catalog of the references `fps` describes, with `postings` (about
    /// `n_postings` of them) in reference order.
    ///
    /// # Panics
    ///
    /// Panics if there are more than `u32::MAX` references.
    pub(super) fn build(
        fps: Vec<f32>,
        n_postings: usize,
        postings: impl Iterator<Item = (u32, P)>,
        limit: u32,
    ) -> Self {
        assert!(
            fps.len() <= u32::MAX as usize,
            "reference count exceeds u32::MAX"
        );
        let mut map = PostingMap::with_capacity(n_postings / 2);
        for (key, posting) in postings {
            map.push(key, posting);
        }
        let stopped = map.remove_longer_than(limit);
        if map.blocks.n_free > map.blocks.entries.len() / 8 {
            map.pack_blocks();
        } else {
            map.blocks.entries.shrink_to_fit();
        }
        Self {
            postings: map,
            live: vec![true; fps.len()],
            live_count: fps.len(),
            fps,
            vacant: Vec::new(),
            stopped,
        }
    }

    /// Make room for the keys of `n_postings` more postings: about half of
    /// them are new, the guess `build` makes too.
    pub(super) fn reserve(&mut self, n_postings: usize) {
        self.postings.reserve(n_postings / 2);
    }

    /// Append a reference and return its id: the most recently vacated one,
    /// or the next new one. `postings` gives its `n_postings` entries for
    /// the id it is handed.
    ///
    /// Stopped keys are skipped, and a key is stopped the moment a push takes
    /// it over `limit`. Under a fixed limit every existing list satisfies it
    /// and lists grow one posting at a time, so this leaves the same map as
    /// pruning after the last push, without ever holding more than
    /// `limit + 1` postings of a key.
    ///
    /// # Panics
    ///
    /// Panics if the catalog already holds `u32::MAX` live references.
    pub(super) fn insert<I: Iterator<Item = (u32, P)>>(
        &mut self,
        fps: f32,
        n_postings: usize,
        postings: impl FnOnce(u32) -> I,
        limit: u32,
    ) -> usize {
        let rid = self.vacant.pop().unwrap_or_else(|| {
            assert!(
                self.fps.len() < u32::MAX as usize,
                "reference count exceeds u32::MAX"
            );
            self.fps.len() as u32
        });
        self.reserve(n_postings);
        for (key, posting) in postings(rid) {
            if self.stopped.contains(&key) {
                continue;
            }
            if self.postings.push(key, posting) > limit as usize {
                self.postings.remove(key);
                self.stopped.insert(key);
            }
        }
        let id = rid as usize;
        store_at(&mut self.fps, id, fps);
        store_at(&mut self.live, id, true);
        self.live_count += 1;
        id
    }

    /// The live ids among `ref_ids`, sorted and without repeats, marked as
    /// removed. Their postings are still there: follow with
    /// [`erase_vacated`](Self::erase_vacated) or
    /// [`erase_vacated_keys`](Self::erase_vacated_keys).
    ///
    /// The largest id is stacked first, so a later `insert` reuses the
    /// smallest one first.
    pub(super) fn vacate(&mut self, ref_ids: &[usize]) -> Vec<u32> {
        let mut dead: Vec<u32> = ref_ids
            .iter()
            .filter(|&&id| self.live.get(id).copied().unwrap_or(false))
            .map(|&id| id as u32)
            .collect();
        dead.sort_unstable();
        dead.dedup();
        for &rid in &dead {
            self.live[rid as usize] = false;
            self.fps[rid as usize] = f32::NAN;
        }
        self.vacant.extend(dead.iter().rev());
        self.live_count -= dead.len();
        dead
    }

    /// Delete the postings of references that are not live, in one pass over
    /// the map. Removal is physical, so those are exactly the ones just
    /// vacated.
    ///
    /// Dropping emptied keys is what keeps enroll/erase churn from growing
    /// the map without bound.
    pub(super) fn erase_vacated(&mut self) {
        let live = &self.live;
        self.postings.erase(|p| !live[p.ref_id() as usize]);
        self.postings.shrink_if_sparse();
    }

    /// [`erase_vacated`](Self::erase_vacated) when all their postings are
    /// known to be under `keys`: visits those lists only.
    ///
    /// Each distinct key is visited once. Without the deduplication a
    /// reference that repeats a key would re-scan its whole list per repeat.
    pub(super) fn erase_vacated_keys(&mut self, mut keys: Vec<u32>) {
        keys.sort_unstable();
        keys.dedup();
        let live = &self.live;
        for key in keys {
            self.postings.erase_key(key, |p| !live[p.ref_id() as usize]);
        }
        self.postings.shrink_if_sparse();
    }

    /// Number of live references.
    pub(super) fn live_count(&self) -> usize {
        self.live_count
    }

    /// Heap bytes held.
    pub(super) fn heap_bytes(&self) -> usize {
        #[cfg(feature = "std")]
        let stopped = table_bytes::<u32>(self.stopped.capacity());
        #[cfg(not(feature = "std"))]
        let stopped = self.stopped.len() * (size_of::<u32>() + BTREEMAP_NODE_OVERHEAD);
        self.postings.heap_bytes()
            + stopped
            + self.fps.capacity() * size_of::<f32>()
            + self.live.capacity() * size_of::<bool>()
            + self.vacant.capacity() * size_of::<u32>()
    }
}

/// Store the value of reference `id` in a per-reference column: over the old
/// one of a reused id, at the end for a new one.
pub(super) fn store_at<T>(column: &mut Vec<T>, id: usize, value: T) {
    if id < column.len() {
        column[id] = value;
    } else {
        debug_assert_eq!(id, column.len(), "a new id must equal the catalog length");
        column.push(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;

    // The point of the layout: a slot is the key and one posting.
    const _: () = assert!(size_of::<(u32, (u32, u32))>() == 12);
    const _: () = assert!(size_of::<(u32, (u32, u32, u32))>() == 16);

    /// Every entry belongs to exactly one block, held by one slot or free.
    fn check_blocks<P: Posting>(map: &PostingMap<P>) {
        let blocks = &map.blocks;
        let mut owner = vec![0; blocks.entries.len()];
        let mut claim = |block: u32| {
            let start = Blocks::<P>::start(block);
            let class = blocks.entries[start].words().1;
            owner[start..start + (UNIT << class)]
                .iter_mut()
                .for_each(|n| *n += 1);
            UNIT << class
        };
        for block in map.slots.values().filter_map(|slot| slot.block()) {
            let size = claim(block);
            let len = blocks.list(block).len();
            assert!(len >= 2 && len < size, "{len} in {size}");
        }
        let mut n_free = 0;
        for &first in &blocks.free {
            let mut block = first;
            while block != NO_BLOCK {
                n_free += claim(block);
                block = blocks.entries[Blocks::<P>::start(block)].words().0;
            }
        }
        assert_eq!(n_free, blocks.n_free);
        assert!(owner.iter().all(|&n| n == 1), "{owner:?}");
    }

    /// The map must behave exactly like a map of `Vec`s under any mix of
    /// pushes and removals: order, contents, which keys exist.
    #[test]
    fn behaves_like_a_map_of_vecs() {
        let mut x: u32 = 0xA11CE;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for _ in 0..150 {
            let mut map: PostingMap<(u32, u32)> = PostingMap::with_capacity(0);
            let mut plain: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
            for _ in 0..next() % 400 {
                match next() % 24 {
                    0 if next() % 4 == 0 => {
                        let gone = next() % 5;
                        map.erase(|p| p.0 == gone);
                        plain.values_mut().for_each(|v| v.retain(|p| p.0 != gone));
                        map.shrink_if_sparse();
                    }
                    1 | 2 => {
                        let (key, gone) = (next() % 12, next() % 5);
                        map.erase_key(key, |p| p.0 == gone);
                        if let Some(v) = plain.get_mut(&key) {
                            v.retain(|p| p.0 != gone);
                        }
                    }
                    3 => {
                        let key = next() % 12;
                        map.remove(key);
                        plain.remove(&key);
                    }
                    4 => {
                        let limit = 4 + next() % 40;
                        let removed = map.remove_longer_than(limit);
                        let long: Vec<u32> = plain
                            .iter()
                            .filter(|(_, v)| v.len() > limit as usize)
                            .map(|(&key, _)| key)
                            .collect();
                        assert_eq!(removed.len(), long.len());
                        for key in long {
                            assert!(removed.contains(&key));
                            plain.remove(&key);
                        }
                    }
                    _ => {
                        let (key, posting) = (next() % 12, (next() % 5, next()));
                        let list = plain.entry(key).or_default();
                        list.push(posting);
                        assert_eq!(map.push(key, posting), list.len());
                    }
                }
                plain.retain(|_, v| !v.is_empty());
                assert_eq!(map.len(), plain.len());
                assert_eq!(map.is_empty(), plain.is_empty());
                for key in 0..12 {
                    let want = plain.get(&key).map_or(&[][..], Vec::as_slice);
                    assert_eq!(map.get(key), want, "key {key}");
                }
                check_blocks(&map);
            }
        }
    }

    #[test]
    fn a_purge_gives_block_memory_back() {
        let mut map: PostingMap<(u32, u32)> = PostingMap::with_capacity(0);
        for key in 0..1_000 {
            for r in 0..10 {
                map.push(key, (r, key));
            }
        }
        let full = map.heap_bytes();
        // Three of ten survive: every list moves to a smaller block.
        map.erase(|p| p.0 >= 3);
        map.shrink_if_sparse();
        assert_eq!(map.get(7), &[(0, 7), (1, 7), (2, 7)]);
        let trimmed = map.heap_bytes();
        assert!(trimmed < full * 2 / 3, "{trimmed} of {full}");
        // One survives: it moves into the slot and the lists go.
        map.erase(|p| p.0 != 2);
        map.shrink_if_sparse();
        assert_eq!(map.get(7), &[(2, 7)]);
        assert!(map.blocks.entries.is_empty());
        map.erase(|_| true);
        assert!(map.is_empty());
    }
}
