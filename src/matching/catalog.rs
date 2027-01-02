//! The storage the three 1:N indexes share: a compact inverted index and
//! the reference-id bookkeeping around it.

use alloc::vec::Vec;
use core::mem::size_of;

use super::maps::{HashMap, hashmap_with_capacity};

/// One occurrence of a key in a reference, led by the reference id.
///
/// Reference ids stay below [`MAX_REFS`], so in a [`PostingMap`] slot a first
/// word with the top bit set is free to mean something else: that the slot
/// stands for a list. The other bits are its length, and the second word says
/// where it is.
pub(super) trait Posting: Copy {
    /// The first two words; the reference id is the first.
    fn words(self) -> (u32, u32);
    fn from_words(first: u32, second: u32) -> Self;

    #[inline]
    fn ref_id(self) -> u32 {
        self.words().0
    }

    /// The slot value that stands for `list`.
    #[inline]
    fn in_list(list: List) -> Self {
        debug_assert!(list.len < IS_LIST, "a list holds at most 2^31 postings");
        Self::from_words(IS_LIST | list.len, list.block)
    }

    /// The list a slot value stands for, if it does.
    #[inline]
    fn list(self) -> Option<List> {
        let (first, block) = self.words();
        (first & IS_LIST != 0).then_some(List {
            block,
            len: first & !IS_LIST,
        })
    }
}

/// How many references an index can hold.
pub(super) const MAX_REFS: usize = 1 << 31;
const IS_LIST: u32 = 1 << 31;

/// Postings in [`Blocks`]: the block they are in, and how many.
#[derive(Clone, Copy, Debug)]
pub(super) struct List {
    block: u32,
    len: u32,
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
const UNIT: usize = 2;

/// The posting lists too long for a slot, all in one allocation.
///
/// A list lives in a block of the smallest [size](Self::size) that holds it, so
/// its length says how large its block is and nothing else is stored. A list
/// that outgrows its block moves to one of the next size, and the old block
/// waits in the free list of its class, chained through the first entries.
#[derive(Clone, Debug)]
struct Blocks<P> {
    entries: Vec<P>,
    /// First free block of each class, [`NO_BLOCK`] if there is none.
    free: [u32; 64],
    /// Entries in free blocks.
    n_free: usize,
}

const NO_BLOCK: u32 = u32::MAX;

/// The class of the block a list of `len` postings lives in. The sizes are 2, 4,
/// 6, 8, 12, 16, 24 and so on: a power of two or one and a half of one.
#[inline]
fn class_of(len: u32) -> u32 {
    if len <= 4 {
        return u32::from(len > 2);
    }
    let log2 = (len - 1).ilog2();
    2 * log2 - 2 + u32::from(len > 3 << (log2 - 1))
}

impl<P: Posting> Blocks<P> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            free: [NO_BLOCK; 64],
            n_free: 0,
        }
    }

    /// Entries in a block of `class`.
    #[inline]
    fn size(class: u32) -> usize {
        match class {
            0 | 1 => 2 << class,
            _ if class.is_multiple_of(2) => 3 << (class / 2),
            _ => 4 << (class / 2),
        }
    }

    /// Index of the first entry of `block`.
    #[inline]
    fn start(block: u32) -> usize {
        block as usize * UNIT
    }

    #[inline]
    fn get(&self, list: List) -> &[P] {
        &self.entries[Self::start(list.block)..][..list.len as usize]
    }

    /// A block of `class`, its contents left over from whatever was there.
    fn take(&mut self, class: u32) -> u32 {
        let size = Self::size(class);
        let block = self.free[class as usize];
        if block != NO_BLOCK {
            self.free[class as usize] = self.entries[Self::start(block)].words().0;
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
        u32::try_from(start / UNIT)
            .ok()
            .filter(|&block| block != NO_BLOCK)
            .expect("an index holds at most 2^33 shared postings; shard the catalog")
    }

    fn release(&mut self, block: u32, class: u32) {
        self.entries[Self::start(block)] = P::from_words(self.free[class as usize], 0);
        self.free[class as usize] = block;
        self.n_free += Self::size(class);
    }

    /// A list of the two postings.
    fn pair(&mut self, first: P, second: P) -> List {
        let block = self.take(0);
        let start = Self::start(block);
        self.entries[start] = first;
        self.entries[start + 1] = second;
        List { block, len: 2 }
    }

    #[inline]
    fn push(&mut self, mut list: List, posting: P) -> List {
        let class = class_of(list.len + 1);
        if class != class_of(list.len) {
            list = self.move_list(list, class);
        }
        self.entries[Self::start(list.block) + list.len as usize] = posting;
        list.len += 1;
        list
    }

    /// Move `list` from the block its length asks for to one of `class`.
    fn move_list(&mut self, list: List, class: u32) -> List {
        let block = self.take(class);
        let from = Self::start(list.block);
        self.entries
            .copy_within(from..from + list.len as usize, Self::start(block));
        self.release(list.block, class_of(list.len));
        List { block, ..list }
    }

    /// Delete the postings of `list` that `dead` selects, keeping the order of
    /// the others, and return how many are left. They stay in the block they are
    /// in. Read-only until the first dead one, because removing one reference
    /// touches few lists.
    fn erase(&mut self, list: List, dead: &impl Fn(P) -> bool) -> u32 {
        let start = Self::start(list.block);
        let postings = &mut self.entries[start..][..list.len as usize];
        let Some(first) = postings.iter().position(|&p| dead(p)) else {
            return list.len;
        };
        let mut kept = first;
        for i in first + 1..postings.len() {
            if !dead(postings[i]) {
                postings[kept] = postings[i];
                kept += 1;
            }
        }
        kept as u32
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
    /// What `slots` has room for when it is empty. Its own `capacity()` leaves
    /// out the slots that removals spoiled, which can be most of them.
    #[cfg(feature = "std")]
    room: usize,
    blocks: Blocks<P>,
}

impl<P: Posting> PostingMap<P> {
    fn with_capacity(keys: usize) -> Self {
        let slots = hashmap_with_capacity(keys);
        Self {
            #[cfg(feature = "std")]
            room: slots.capacity(),
            slots,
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

    /// Take note that the slot table may have grown.
    fn grown(&mut self) {
        #[cfg(feature = "std")]
        {
            self.room = self.room.max(self.slots.capacity());
        }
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
            Some(slot) => match slot.list() {
                None => core::slice::from_ref(slot),
                Some(list) => self.blocks.get(list),
            },
        }
    }

    /// Append a posting to `key` and return how many it then has.
    #[inline]
    fn push(&mut self, key: u32, posting: P) -> usize {
        debug_assert!(posting.list().is_none(), "reference id out of range");
        let mut is_new = false;
        let slot = self.slots.entry(key).or_insert_with(|| {
            is_new = true;
            posting
        });
        if is_new {
            return 1;
        }
        let list = match slot.list() {
            Some(list) => self.blocks.push(list, posting),
            None => self.blocks.pair(*slot, posting),
        };
        *slot = P::in_list(list);
        list.len as usize
    }

    /// Delete every posting `dead` selects, and the keys that leaves without
    /// any. Visits each slot once and never rehashes.
    ///
    /// The slots come in no order, so going to the list of each would wait for
    /// memory most of the time. All lists are read from front to back first, and
    /// then only those with something dead near them are gone to. `dead` is also
    /// asked about what is left in free blocks, where the answer does not matter.
    fn erase(&mut self, dead: impl Fn(P) -> bool) {
        const NEAR: usize = 8;
        let Self { slots, blocks, .. } = self;
        let any_dead = |some: &[P]| some.iter().fold(false, |any, &p| any | dead(p));
        let near: Vec<bool> = blocks.entries.chunks(NEAR).map(any_dead).collect();
        slots.retain(|_, slot| {
            if let Some(list) = slot.list() {
                let first = Blocks::<P>::start(list.block);
                let last = first + list.len as usize - 1;
                if !near[first / NEAR..=last / NEAR].contains(&true) {
                    return true;
                }
            }
            keep_survivors(slot, blocks, &dead)
        });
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
        if self.slots.len() < self.room / 4 {
            self.slots.shrink_to(self.slots.len() * 2);
            self.room = self.slots.capacity();
        }
        if self.blocks.n_free > self.blocks.entries.len() / 2 {
            self.pack_blocks();
        }
    }

    /// Close the gaps the free blocks leave, and give back what that saves.
    ///
    /// The slots and the entries are read from front to back, and where a block
    /// goes follows from how much is in use before it. Going from slot to list
    /// would wait for memory at each.
    fn pack_blocks(&mut self) {
        const WORD: usize = 64;
        let Blocks {
            entries,
            free,
            n_free,
        } = &mut self.blocks;
        let n_units = entries.len() / UNIT;
        // One bit for each unit in use, and how many there are before the word.
        // A few free blocks are quicker to look up than all slots.
        let few_free = *n_free < self.slots.len() / 8;
        let all = if few_free { u64::MAX } else { 0 };
        let mut words = alloc::vec![(all, 0_u32); n_units.div_ceil(WORD)];
        let mut flip = |block: u32, class: u32| {
            let first = block as usize;
            for unit in first..first + Blocks::<P>::size(class) / UNIT {
                words[unit / WORD].0 ^= 1 << (unit % WORD);
            }
        };
        if few_free {
            for (class, &first) in (0..).zip(free.iter()) {
                let mut block = first;
                while block != NO_BLOCK {
                    flip(block, class);
                    block = entries[Blocks::<P>::start(block)].words().0;
                }
            }
        } else {
            for list in self.slots.values().filter_map(|slot| slot.list()) {
                flip(list.block, class_of(list.len));
            }
        }

        let mut end = 0;
        for (word, (used, before)) in words.iter_mut().enumerate() {
            let units = word * WORD..n_units.min((word + 1) * WORD);
            *before = end as u32;
            if *used == u64::MAX {
                entries.copy_within(units.start * UNIT..units.end * UNIT, end * UNIT);
                end += units.len();
                continue;
            }
            for unit in units.filter(|unit| *used >> (unit % WORD) & 1 != 0) {
                entries.copy_within(unit * UNIT..(unit + 1) * UNIT, end * UNIT);
                end += 1;
            }
        }
        entries.truncate(end * UNIT);
        entries.shrink_to_fit();
        *free = [NO_BLOCK; 64];
        *n_free = 0;

        for slot in self.slots.values_mut() {
            if let Some(List { block, len }) = slot.list() {
                let (used, before) = words[block as usize / WORD];
                let before_in_word = used & ((1 << (block as usize % WORD)) - 1);
                let block = before + before_in_word.count_ones();
                *slot = P::in_list(List { block, len });
            }
        }
    }

    /// Heap bytes held.
    fn heap_bytes(&self) -> usize {
        #[cfg(feature = "std")]
        let slots = table_bytes::<(u32, P)>(self.room);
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
    let Some(list) = slot.list() else {
        return !dead(*slot);
    };
    let left = blocks.erase(list, dead);
    if left == list.len {
        return true;
    }
    let class = class_of(list.len);
    if left <= 1 {
        *slot = blocks.entries[Blocks::<P>::start(list.block)];
        blocks.release(list.block, class);
        return left == 1;
    }
    let mut shorter = List { len: left, ..list };
    let fits = class_of(left);
    if fits != class {
        let block = blocks.take(fits);
        let from = Blocks::<P>::start(list.block);
        blocks
            .entries
            .copy_within(from..from + left as usize, Blocks::<P>::start(block));
        blocks.release(list.block, class);
        shorter.block = block;
    }
    *slot = P::in_list(shorter);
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
}

impl<P: Posting> Catalog<P> {
    /// An empty catalog with room for `n_refs` references that have `n_keys`
    /// different keys between them. The table for the keys never gets smaller
    /// while they stay, so better say too few than too many.
    pub(super) fn with_capacity(n_refs: usize, n_keys: usize) -> Self {
        Self {
            postings: PostingMap::with_capacity(n_keys),
            fps: Vec::with_capacity(n_refs),
            live: Vec::with_capacity(n_refs),
            vacant: Vec::new(),
            live_count: 0,
        }
    }

    /// Give back what growing left over, once every reference is in.
    pub(super) fn trim(&mut self) {
        // Free entries worth the time it takes to close the gaps.
        const MANY: usize = 1 << 16;
        let blocks = &mut self.postings.blocks;
        if blocks.n_free > MANY.min(blocks.entries.len() / 8) {
            self.postings.pack_blocks();
        } else {
            blocks.entries.shrink_to_fit();
        }
    }

    /// Make room for the keys of `n_postings` more postings: about half of
    /// them are new, the guess `build` makes too.
    pub(super) fn reserve(&mut self, n_postings: usize) {
        self.postings.reserve(n_postings / 2);
    }

    /// Append a reference and return its id, the most recently vacated one or
    /// the next new one. `postings` gives its entries for the id it is handed;
    /// [`reserve`](Self::reserve) room for them first, once for many.
    ///
    /// A key that occurs more than `limit` times in the reference is left
    /// out. The count is over this reference alone, so what is stored does not
    /// depend on the rest of the catalog or on the order things were added in.
    ///
    /// # Panics
    ///
    /// Panics if the catalog already holds [`MAX_REFS`] references.
    pub(super) fn insert<I: Iterator<Item = (u32, P)>>(
        &mut self,
        fps: f32,
        postings: impl FnOnce(u32) -> I,
        limit: u32,
    ) -> usize {
        let rid = self.vacant.pop().unwrap_or_else(|| {
            assert!(self.fps.len() < MAX_REFS, "reference count exceeds 2^31");
            self.fps.len() as u32
        });
        // The postings of this reference are the last of every list, so it has
        // more than `limit` under a key when the one that many places before
        // the last is its own. That is so for the first time when the one
        // before that is not.
        let mut too_many = Vec::new();
        let limit = limit as usize;
        for (key, posting) in postings(rid) {
            let len = self.postings.push(key, posting);
            if len > limit {
                let list = self.postings.get(key);
                let is_own = |back: usize| list[len - 1 - back].ref_id() == rid;
                if is_own(limit) && (len == limit + 1 || !is_own(limit + 1)) {
                    too_many.push(key);
                }
            }
        }
        self.postings.grown();
        for key in too_many {
            self.postings.erase_key(key, |p| p.ref_id() == rid);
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
    pub(super) fn erase_vacated(&mut self, dead: &[u32]) {
        let live = &self.live;
        match dead {
            [] => return,
            // Worth a loop of its own: it need not look anything up.
            [only] => self.postings.erase(|p| p.ref_id() == *only),
            _ => self
                .postings
                .erase(|p| live.get(p.ref_id() as usize) == Some(&false)),
        }
        self.postings.shrink_if_sparse();
    }

    /// [`erase_vacated`](Self::erase_vacated) when `keys` holds what each
    /// reference has postings under, which loses the entries of `dead`: visits
    /// those lists only, unless there are so many that one pass over the map is
    /// cheaper.
    pub(super) fn erase_vacated_keys(&mut self, dead: &[u32], keys: &mut [Vec<u32>]) {
        let mut theirs = Vec::new();
        for &rid in dead {
            theirs.extend_from_slice(&core::mem::take(&mut keys[rid as usize]));
        }
        if theirs.len() > self.postings.len() / 4 {
            self.erase_vacated(dead);
            return;
        }
        theirs.sort_unstable();
        theirs.dedup();
        let live = &self.live;
        for key in theirs {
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
        self.postings.heap_bytes()
            + self.fps.capacity() * size_of::<f32>()
            + self.live.capacity() * size_of::<bool>()
            + self.vacant.capacity() * size_of::<u32>()
    }
}

/// Longer lists than this are never read when a query is over its budget.
const MAX_LENGTH: usize = 1 << 16;

/// The posting lists a query reads, and how many of its keys that covers.
pub(super) struct Lists<'a, P> {
    /// `(index of the key in the query, its postings)` in query order, without
    /// the empty ones.
    pub(super) lists: Vec<(u32, &'a [P])>,
    /// Keys looked up, found or not. Less than the query has only if its lists
    /// were too long in total.
    pub(super) n_keys: usize,
}

impl<P: Posting> Catalog<P> {
    /// Look up `keys`. If they have more than `budget` postings altogether,
    /// the longest lists are left out until the rest fits.
    ///
    /// On a large catalog that keeps the time and memory of a query bounded,
    /// and drops the keys that say least: a key half the references share
    /// hardly tells them apart.
    pub(super) fn lists(
        &self,
        keys: impl ExactSizeIterator<Item = u32>,
        budget: usize,
    ) -> Lists<'_, P> {
        let mut n_keys = keys.len();
        let mut lists: Vec<(u32, &[P])> = Vec::with_capacity(n_keys);
        let found = (0..).zip(keys.map(|key| self.postings.get(key)));
        lists.extend(found.filter(|(_, list)| !list.is_empty()));
        // In `u64`: a query that repeats a common key passes 2^32 on 32-bit targets.
        let total: u64 = lists.iter().map(|(_, list)| list.len() as u64).sum();
        if total > budget as u64 {
            // Postings in the lists of each length. Longer ones than this has
            // room for do not fit.
            let mut of_length = alloc::vec![0_u64; budget.min(MAX_LENGTH) + 1];
            for (_, list) in &lists {
                if let Some(n) = of_length.get_mut(list.len()) {
                    *n += list.len() as u64;
                }
            }
            // All lists shorter than `cut` fit, and the first few as long.
            let mut left = budget;
            let mut cut = 0;
            while let Some(&n) = of_length.get(cut)
                && n <= left as u64
            {
                left -= n as usize;
                cut += 1;
            }
            let all = lists.len();
            lists.retain(|(_, list)| {
                let at_cut = list.len() == cut && list.len() <= left;
                left -= if at_cut { cut } else { 0 };
                list.len() < cut || at_cut
            });
            n_keys -= all - lists.len();
        }
        Lists { lists, n_keys }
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
    use alloc::vec;

    // The point of the layout: a slot is the key and one posting.
    const _: () = assert!(size_of::<(u32, (u32, u32))>() == 12);
    const _: () = assert!(size_of::<(u32, (u32, u32, u32))>() == 16);

    /// However the free blocks are found, closing the gaps keeps every list.
    #[test]
    fn packing_keeps_every_list() {
        // Lists that outgrew their blocks leave many free ones behind, next to
        // few other keys or to very many.
        for n_single in [0, 400_000] {
            let mut map = PostingMap::<(u32, u32)>::with_capacity(0);
            for posting in 0..40 {
                for key in (0..500).filter(|key| posting < key % 41) {
                    map.push(key, (key, posting));
                }
            }
            (0..n_single).for_each(|i| assert_eq!(map.push(1_000 + i, (i, 0)), 1));
            let n_free = map.blocks.n_free;
            assert!(n_free > 1_000);
            assert_eq!(n_free < map.slots.len() / 8, n_single > 0);

            let n_entries = map.blocks.entries.len();
            map.pack_blocks();
            check_blocks(&map);
            assert_eq!(map.blocks.n_free, 0);
            assert_eq!(map.blocks.entries.len(), n_entries - n_free);
            for key in 0..500 {
                let expected: Vec<_> = (0..key % 41).map(|posting| (key, posting)).collect();
                assert_eq!(map.get(key), expected, "key {key}");
            }
            (0..n_single).for_each(|i| assert_eq!(map.get(1_000 + i), [(i, 0)]));
        }
    }

    /// Every entry belongs to exactly one block, held by one slot or free.
    fn check_blocks<P: Posting>(map: &PostingMap<P>) {
        let blocks = &map.blocks;
        let mut owner = vec![0; blocks.entries.len()];
        let mut claim = |block: u32, class: u32| {
            let (start, size) = (Blocks::<P>::start(block), Blocks::<P>::size(class));
            owner[start..start + size].iter_mut().for_each(|n| *n += 1);
            size
        };
        for list in map.slots.values().filter_map(|slot| slot.list()) {
            assert!(list.len >= 2);
            claim(list.block, class_of(list.len));
        }
        let mut n_free = 0;
        for (class, &first) in (0..).zip(&blocks.free) {
            let mut block = first;
            while block != NO_BLOCK {
                n_free += claim(block, class);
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

    /// A list lives in the smallest block that holds it, and a block of every
    /// class starts at a whole unit.
    #[test]
    fn block_sizes_grow_by_half_or_a_third() {
        type B = Blocks<(u32, u32)>;
        assert_eq!([0, 1, 2, 3, 4, 5, 6].map(B::size), [2, 4, 6, 8, 12, 16, 24]);
        for len in 2..5_000_u32 {
            let class = class_of(len);
            assert!(B::size(class) >= len as usize, "{len}");
            assert!(class == 0 || B::size(class - 1) < len as usize, "{len}");
            assert_eq!(B::size(class) % UNIT, 0);
        }
        assert!(class_of(IS_LIST - 1) < 64);
    }

    #[test]
    fn a_key_one_reference_repeats_too_often_is_left_out_for_it() {
        for limit in 0..5_u32 {
            let mut catalog: Catalog<(u32, u32)> = Catalog::with_capacity(0, 0);
            // Key 7 one to five times, key 9 always once.
            for times in 1..=5 {
                let keys = core::iter::repeat_n(7, times).chain([9]);
                catalog.insert(62.5, |rid| keys.map(move |key| (key, (rid, 0))), limit);
            }
            let refs = |key| -> Vec<u32> {
                let mut refs: Vec<u32> = catalog.postings.get(key).iter().map(|p| p.0).collect();
                refs.dedup();
                refs
            };
            assert_eq!(refs(7), (0..limit).collect::<Vec<_>>(), "limit {limit}");
            let all = if limit == 0 { 0 } else { 5 };
            assert_eq!(refs(9), (0..all).collect::<Vec<_>>(), "limit {limit}");
            check_blocks(&catalog.postings);
        }
    }

    /// A catalog that is complete has no memory to spare.
    #[test]
    fn a_trimmed_catalog_has_no_gaps() {
        // Lists of up to 40 postings leave many free blocks behind, those of two
        // none.
        for n_refs in [2, 40] {
            let mut catalog: Catalog<(u32, u32)> = Catalog::with_capacity(0, 0);
            for _ in 0..n_refs {
                catalog.insert(62.5, |rid| (0..3_000).map(move |key| (key, (rid, 0))), 100);
            }
            assert_eq!(catalog.postings.blocks.n_free > 0, n_refs > 2);
            catalog.trim();
            let blocks = &catalog.postings.blocks;
            assert_eq!(blocks.n_free, 0);
            assert!(blocks.entries.capacity() < blocks.entries.len() * 21 / 20);
            check_blocks(&catalog.postings);
        }
    }

    #[test]
    fn over_budget_a_query_reads_the_shortest_lists() {
        let mut catalog: Catalog<(u32, u32)> = Catalog::with_capacity(0, 0);
        // Key 1 has eight postings, key 2 has two and key 3 has one.
        for r in 0..8 {
            let keys: &[u32] = match r {
                0 => &[1, 2, 3],
                4 => &[1, 2],
                _ => &[1],
            };
            catalog.insert(
                62.5,
                |rid| keys.iter().map(move |&key| (key, (rid, 0))),
                100,
            );
        }
        let read = |budget| {
            let found = catalog.lists([1, 3, 4, 2].into_iter(), budget);
            let read: Vec<u32> = found.lists.iter().map(|&(i, _)| i).collect();
            (read, found.n_keys)
        };
        assert_eq!(read(11), (vec![0, 1, 3], 4));
        assert_eq!(read(10), (vec![1, 3], 3));
        assert_eq!(read(2), (vec![1], 2));
        assert_eq!(read(0), (vec![], 1));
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
