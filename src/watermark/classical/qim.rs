//! Non-overlapping log-magnitude QIM.
//!
//! Each payload bit owns a fixed set of bins for the whole clip. The
//! detector votes per block: averaging dB across blocks first walks off
//! the lattice. Polarity matches the bakeoff: closer to the bit-1 lattice
//! (half a step) decodes as bit 1.
//!
//! # Detector
//!
//! The embedded format is fixed; what the detector does with the received
//! blocks is not. It
//!
//! - **tracks level.** Bit 0 sits on multiples of 6 dB and bit 1 on odd
//!   multiples of 3 dB, so every marked carrier lies on a 3 dB lattice
//!   whatever the bits are. The circular mean of `exp(2πi·dB/3)` over a
//!   block's carriers is that block's gain modulo 3 dB. Unwrapped across
//!   blocks it follows a constant or slowly moving gain, and a 3 dB shift
//!   that swaps every bit is resolved by trying both polarities against the
//!   CRC. The same statistic is independent of the bits and of the level,
//!   so it also ranks alignments.
//! - **finds the alignment to the sample.** A coarse search in steps of
//!   [`COARSE_STEP`] samples, then 8, then 1, each ranked on at most
//!   [`SCORE_BLOCKS`] evenly spaced blocks; the best few are decoded on every
//!   block.
//! - **skips what the embedder skipped.** A carrier below [`SKIP_MAG`] was
//!   never put on a lattice, so it takes no part in ranking or voting.
//!   Digital silence therefore carries no evidence, and a bit nothing voted
//!   on is an erasure rather than a 1.

use alloc::vec;
use alloc::vec::Vec;

use num_complex::Complex;

use crate::dsp::fft::Fft;
use crate::dsp::lane_fft::{LANES, LaneFft};
use crate::dsp::simd::sqrt_in_place;
use crate::dsp::stft::RealFft;

use super::coding::{hard_bits, unframe_either_polarity};
use super::keying::keyed_bins;
use super::lane_math::{log10_lanes, sincos_lanes};
use super::stft::modulus;
use super::{Detection, N_FFT};

const Q_DB: f32 = 6.0;
const BINS_PER_BIT: usize = 4;
const BIN_LO: usize = 20;
const BIN_HI: usize = 512;
/// Step of the first alignment search, over the whole block of `N_FFT`
/// offsets. Each later stage looks one coarser step to either side of the
/// previous winner.
///
/// The statistic that ranks alignments is sharply peaked. On six real tracks
/// it was 0.6 to 1.0 at the right alignment, 0.15 to 0.4 one sample away,
/// about 0.1 four samples away and the noise floor, about 0.05, from a few
/// dozen. The coarse grid therefore decides which alignments can be found.
/// Steps of 32 rather than 64 halve the misalignment the coarse stage has to
/// see through and cost no more, because the medium stage then needs half
/// the reach: at most 124 alignments scored per clip instead of 116.
const COARSE_STEP: usize = 32;
/// Step of the second stage; the last steps by one sample.
const MEDIUM_STEP: usize = 8;
/// Best coarse alignments that are refined and decoded. Each decode is two
/// CRC trials (the two polarities), so a detection on unmarked audio is a
/// false accept with probability about `2 * CANDIDATES * 2^-32`.
const CANDIDATES: usize = 3;
/// Statistic from which an alignment may be decoded before the search is
/// complete, if [`Search::is_clear`] finds no trace of a second one.
const CLEAR_MARK: f64 = 0.6;
/// Blocks an alignment hypothesis is ranked on. The final decode uses all.
const SCORE_BLOCKS: usize = 24;
/// Blocks on each side averaged into one block's level estimate.
const GAIN_SMOOTH: usize = 4;
/// A carrier below this magnitude was left alone by the embedder (see the
/// `mag < 1e-6` test in [`embed`]), so it carries no mark.
const SKIP_MAG: f32 = 1e-6;
/// A block whose samples all stay below this cannot hold a carrier at
/// [`SKIP_MAG`]: no bin of an `N_FFT`-point transform exceeds `N_FFT` times
/// the peak sample.
const LIVE_PEAK: f32 = SKIP_MAG / N_FFT as f32;
/// Every marked carrier lies on a lattice of this period.
const LATTICE_DB: f64 = 3.0;
/// Least `|sum|² / count` of a phasor for its level to be believed. Carriers
/// that lie on no lattice exceed it once in `e^9` blocks.
const LEVEL_EVIDENCE: f64 = 9.0;

/// Blocks (about 4.1 s) from which clean PCM16 audio decoded 30 times in 30
/// on ten real tracks; shorter clips decoded 27 to 29 times in 30. See
/// [`usable_min_samples`].
const USABLE_BLOCKS: usize = 32;

/// Clip length this algorithm can be expected to decode from: [`USABLE_BLOCKS`]
/// whole blocks plus one block of slack for the alignment search.
pub(crate) const fn usable_min_samples() -> usize {
    (USABLE_BLOCKS + 1) * N_FFT
}

/// True when `n_bits` can each take [`BINS_PER_BIT`] bins inside the carrier band.
pub(crate) fn fits(n_bits: usize) -> bool {
    n_bits.saturating_mul(BINS_PER_BIT) <= BIN_HI - BIN_LO
}

pub(crate) fn embed(samples: &[f32], bits: &[u8], key: &[u8]) -> Vec<f32> {
    let n_bits = bits.len().max(1);
    let order = qim_bins(key, n_bits);
    let (fwd, inv) = (Fft::forward(N_FFT), Fft::inverse(N_FFT));
    let mut time = vec![Complex::new(0.0, 0.0); N_FFT];
    let mut spec = time.clone();
    let mut lattice = LatticeMagnitudes::new();
    let scale = 1.0 / N_FFT as f32;
    // Samples past the last whole block stay as they are.
    let mut y = samples.to_vec();
    for block in y.chunks_exact_mut(N_FFT) {
        for (cell, &s) in time.iter_mut().zip(&*block) {
            *cell = Complex::new(s, 0.0);
        }
        fwd.process(&time, &mut spec);
        for (b, &bit) in bits.iter().enumerate() {
            for k in 0..BINS_PER_BIT {
                let idx = b + k * n_bits;
                if idx >= order.len() {
                    break;
                }
                let bin = order[idx];
                let mag = modulus(spec[bin]);
                if mag < 1e-6 {
                    continue;
                }
                let new_mag = lattice.nearest(20.0 * libm::log10f(mag), bit == 1);
                // Quantising within +-Q_DB/2 of a magnitude >= 1e-6 stays >= 7e-7.
                debug_assert!(
                    new_mag >= 1e-7,
                    "quantised magnitude underflowed: {new_mag}"
                );
                scale_herm(&mut spec, bin, new_mag / mag);
            }
        }
        inv.process(&spec, &mut time);
        for (s, cell) in block.iter_mut().zip(&time) {
            *s = cell.re * scale;
        }
    }
    y
}

/// Linear magnitudes of the lattice points carriers are moved to.
///
/// A carrier goes to `10^(dB / 20)` for the lattice point nearest its
/// level. A clip's carriers share a few dozen such points, so each power is
/// taken the first time its point comes up and kept, instead of once for
/// each of the 384 carriers of every block.
struct LatticeMagnitudes {
    /// `[bit][step - MIN_STEP]`, NaN until first asked for.
    known: [[f32; Self::STEPS]; 2],
}

impl LatticeMagnitudes {
    /// Lowest lattice step kept. With [`Self::STEPS`] of them the table
    /// spans -144 dB to +147 dB, far beyond what audio reaches. A level
    /// outside it is computed each time.
    const MIN_STEP: f32 = -24.0;
    const STEPS: usize = 49;

    fn new() -> Self {
        Self {
            known: [[f32::NAN; Self::STEPS]; 2],
        }
    }

    /// Magnitude of the lattice point for a 1 or a 0 bit that is nearest
    /// `db`: `10^(quantize_db(db, target, Q_DB) / 20)`, to the bit.
    fn nearest(&mut self, db: f32, bit_is_one: bool) -> f32 {
        let target = if bit_is_one { Q_DB * 0.5 } else { 0.0 };
        // The quantised level depends on `db` only through its step.
        let magnitude = || libm::powf(10.0, quantize_db(db, target, Q_DB) / 20.0);
        let slot = lattice_step(db, target, Q_DB) - Self::MIN_STEP;
        // False for a NaN or infinite level too, which is then not kept.
        if !(0.0..Self::STEPS as f32).contains(&slot) {
            return magnitude();
        }
        let known = &mut self.known[usize::from(bit_is_one)][slot as usize];
        if known.is_nan() {
            *known = magnitude();
        }
        *known
    }
}

/// Detect a payload: find the alignment, track the level, vote, check the CRC.
///
/// `score` is the mean absolute lattice vote of the best alignment after
/// level compensation, and `sync_offset` that alignment in samples. Both are
/// zero when the clip is all digital silence or no ranked block had a carrier
/// above the skip floor: there is nothing to vote on.
pub(crate) fn detect(samples: &[f32], payload_len: usize, n_bits: usize, key: &[u8]) -> Detection {
    let order = qim_bins(key, n_bits);
    if n_bits == 0 || order.len() < n_bits * BINS_PER_BIT || samples.len() < N_FFT {
        return Detection::none();
    }
    let mut search = Search::new(samples, &order);
    if !search.live.iter().any(|&live| live) {
        // Nothing but digital silence: no carrier can reach the skip floor.
        return Detection::none();
    }

    // A marked file that was never trimmed starts on the block grid. Offset
    // 0 is then the best alignment by far, so it is worth one decode before
    // the search, which costs the same however long the clip is.
    if search.is_clear(0)
        && let Some(found) = search.payload_at(0, payload_len, n_bits)
    {
        return found;
    }

    let mut ranked: Vec<(f64, usize)> = Vec::new();
    for offset in (0..N_FFT).step_by(COARSE_STEP) {
        let score = search.score(offset);
        if score.is_finite() {
            ranked.push((score, offset));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.truncate(CANDIDATES);
    // A zero score means every ranked block was without a usable carrier.
    if ranked.first().is_none_or(|&(score, _)| score <= 0.0) {
        return Detection::none();
    }

    let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(ranked.len());
    for &(_, coarse) in &ranked {
        let (score, offset) = search.refine(coarse);
        if search.is_clear(offset)
            && let Some(found) = search.payload_at(offset, payload_len, n_bits)
        {
            return found;
        }
        if candidates.iter().all(|&(_, seen)| seen != offset) {
            candidates.push((score, offset));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut detection = Detection::none();
    for (rank, &(_, offset)) in candidates.iter().enumerate() {
        let found = search.detection(offset, payload_len, n_bits);
        if found.payload.is_some() {
            return found;
        }
        if rank == 0 {
            detection = found;
        }
    }
    detection
}

/// Marker for a carrier below [`SKIP_MAG`]: no evidence, not a vote.
const SKIPPED: f32 = f32::NAN;

/// The carrier bins' log-magnitudes, one block at a time.
struct Carriers<'a> {
    order: &'a [usize],
    // Detect consumes magnitudes of a real block only, so it uses the
    // crate's real-input FFT (half-length complex FFT + twiddle pass)
    // rather than a full complex transform: the classical fingerprinters
    // already run on this backend, and it is the target-independent one.
    fft: RealFft,
    time: Vec<f32>,
    spec: Vec<Complex<f32>>,
    /// The same transform on eight blocks at once, and the powers it gives.
    lanes: LaneFft,
    powers: Vec<f32>,
}

impl<'a> Carriers<'a> {
    fn new(order: &'a [usize]) -> Self {
        let fft = RealFft::new(N_FFT);
        Self {
            order,
            // Blocks are not windowed; a window of ones multiplies exactly.
            lanes: LaneFft::new(&fft, &[1.0; N_FFT]),
            powers: vec![0.0; LANES * order.len()],
            fft,
            time: vec![0.0; N_FFT],
            spec: vec![Complex::new(0.0, 0.0); N_FFT / 2 + 1],
        }
    }

    /// dB of every carrier in the block at `pos`, [`SKIPPED`] where the
    /// embedder would have left the bin alone. `out` has one slot per carrier.
    fn block_db(&mut self, samples: &[f32], pos: usize, out: &mut [f32]) {
        self.time.copy_from_slice(&samples[pos..pos + N_FFT]);
        self.fft.process(&mut self.time, &mut self.spec);
        for (slot, &bin) in out.iter_mut().zip(self.order) {
            *slot = modulus(self.spec[bin]);
        }
        levels_in_place(out);
    }

    /// [`block_db`](Self::block_db) for up to eight blocks, the one starting
    /// at `starts[j]` into row `j` of `out`: the same values to the bit.
    fn blocks_db(&mut self, samples: &[f32], starts: &[usize], out: &mut [f32]) {
        let width = self.order.len();
        if let [pos] = *starts {
            self.block_db(samples, pos, out);
            return;
        }
        let blocks: [&[f32]; LANES] = core::array::from_fn(|j| {
            let pos = starts[j.min(starts.len() - 1)];
            &samples[pos..pos + N_FFT]
        });
        let n = starts.len() * width;
        self.lanes
            .power_at(&blocks[..starts.len()], self.order, &mut self.powers[..n]);
        for (j, &pos) in starts.iter().enumerate() {
            let row = j * width..(j + 1) * width;
            // A power past `f32::MAX` needs the wider arithmetic of `modulus`.
            if self.powers[row.clone()].iter().any(|p| !p.is_finite()) {
                self.block_db(samples, pos, &mut out[row]);
                continue;
            }
            let out = &mut out[row.clone()];
            out.copy_from_slice(&self.powers[row]);
            sqrt_in_place(out);
            levels_in_place(out);
        }
    }
}

/// A carrier's level in dB, [`SKIPPED`] when the embedder left it alone.
#[inline]
fn carrier_db(magnitude: f32) -> f32 {
    if magnitude < SKIP_MAG {
        SKIPPED
    } else {
        20.0 * libm::log10f(magnitude)
    }
}

/// Turn magnitudes into levels: [`carrier_db`] of each, to the bit.
fn levels_in_place(magnitudes: &mut [f32]) {
    let (wide, tail) = magnitudes.as_chunks_mut();
    for lanes in wide {
        // `log10_lanes` takes no infinity or NaN, and what it makes of the
        // zeros and subnormals it is given is replaced here.
        if lanes.iter().fold(true, |all, m| all & m.is_finite()) {
            let logs = log10_lanes(*lanes);
            for (m, log) in lanes.iter_mut().zip(logs) {
                *m = if *m < SKIP_MAG { SKIPPED } else { 20.0 * log };
            }
        } else {
            *lanes = lanes.map(carrier_db);
        }
    }
    for m in tail {
        *m = carrier_db(*m);
    }
}

/// Sum of `exp(2πi·dB/3)` over one block's usable carriers.
#[derive(Clone, Copy, Default)]
struct Phasor {
    re: f64,
    im: f64,
    count: usize,
}

impl Phasor {
    const RAD_PER_DB: f32 = core::f32::consts::TAU / LATTICE_DB as f32;

    fn of(row: &[f32]) -> Self {
        let mut sum = Self::default();
        let (wide, tail) = row.as_chunks();
        for lanes in wide {
            let (sin, cos) = sincos_lanes(lanes.map(|db| db * Self::RAD_PER_DB));
            for ((&db, sin), cos) in lanes.iter().zip(sin).zip(cos) {
                sum.add(db, sin, cos);
            }
        }
        for &db in tail {
            let (sin, cos) = libm::sincosf(db * Self::RAD_PER_DB);
            sum.add(db, sin, cos);
        }
        sum
    }

    /// Add the carrier at `db`, unless it is [`SKIPPED`]. The carriers are
    /// added one after the other: the order fixes the rounding.
    #[inline(always)]
    fn add(&mut self, db: f32, sin: f32, cos: f32) {
        if !db.is_nan() {
            self.re += f64::from(cos);
            self.im += f64::from(sin);
            self.count += 1;
        }
    }

    fn length(self) -> f64 {
        libm::sqrt(self.re * self.re + self.im * self.im)
    }

    /// Whether the carriers agree on a level better than chance explains.
    fn is_clear(self) -> bool {
        self.re * self.re + self.im * self.im > LEVEL_EVIDENCE * self.count as f64
    }
}

/// What one alignment decoded to.
struct Decoded {
    payload: Option<Vec<u8>>,
    /// Mean absolute vote over the bits; 0 when some bit had no evidence.
    mean_vote: f64,
}

/// Alignment search and decoding over one clip.
struct Search<'a> {
    samples: &'a [f32],
    /// Per aligned `N_FFT`-sample segment of the clip: does it hold a sample
    /// big enough for any carrier to reach [`SKIP_MAG`]?
    live: Vec<bool>,
    carriers: Carriers<'a>,
    /// Scratch: carrier dB of up to eight blocks, one row each.
    rows: Vec<f32>,
    /// Scratch: the blocks an alignment is ranked on.
    picked: Vec<usize>,
    /// Alignment score by offset; NaN until evaluated.
    memo: Vec<f64>,
    /// Offsets where no payload decoded, and the mean vote there. The search
    /// comes back to some of them, and each time would read the whole clip.
    missed: Vec<(usize, f64)>,
}

impl<'a> Search<'a> {
    fn new(samples: &'a [f32], order: &'a [usize]) -> Self {
        Self {
            samples,
            live: samples
                .chunks(N_FFT)
                .map(|segment| segment.iter().any(|s| s.abs() >= LIVE_PEAK))
                .collect(),
            carriers: Carriers::new(order),
            rows: vec![0.0; LANES * order.len()],
            picked: Vec::new(),
            memo: vec![f64::NAN; N_FFT],
            missed: Vec::new(),
        }
    }

    /// The detection at `offset`, if a payload decodes there.
    fn payload_at(
        &mut self,
        offset: usize,
        payload_len: usize,
        n_bits: usize,
    ) -> Option<Detection> {
        let found = self.detection(offset, payload_len, n_bits);
        found.payload.is_some().then_some(found)
    }

    /// What decodes at `offset`, with how well the clip lines up there.
    fn detection(&mut self, offset: usize, payload_len: usize, n_bits: usize) -> Detection {
        let missed = self.missed.iter().find(|missed| missed.0 == offset);
        let decoded = if let Some(&(_, mean_vote)) = missed {
            Decoded {
                payload: None,
                mean_vote,
            }
        } else {
            let decoded = self.decode(offset, payload_len, n_bits);
            if decoded.payload.is_none() {
                self.missed.push((offset, decoded.mean_vote));
            }
            decoded
        };
        Detection {
            payload: decoded.payload,
            score: decoded.mean_vote,
            alignment: self.score(offset).clamp(0.0, 1.0),
            sync_offset: offset,
        }
    }

    /// Whether the whole clip lies on the grid at `offset`: the alignment
    /// scores high, and every block it was ranked on lines up better there
    /// than one sample to either side.
    ///
    /// The second condition is what makes stopping here safe. A clip cut
    /// together from two marked ones can score high at both alignments, and
    /// then the complete search has to say which is better; but the blocks of
    /// the other mark do not peak at this one.
    fn is_clear(&mut self, offset: usize) -> bool {
        if self.score(offset) < CLEAR_MARK {
            return false;
        }
        self.pick_blocks(offset);
        let picked = core::mem::take(&mut self.picked);
        let clear = picked.chunks(LANES).all(|picked| {
            let mut starts = [0; LANES];
            for (start, &j) in starts.iter_mut().zip(picked) {
                *start = offset + j * N_FFT;
            }
            let starts = &starts[..picked.len()];
            let last = self.samples.len() - N_FFT;
            let here = self.lengths(starts);
            // At an end of the clip a block has a neighbour on one side only.
            let before = self.lengths(
                &starts
                    .iter()
                    .map(|s| s.saturating_sub(1))
                    .collect::<Vec<_>>(),
            );
            let after = self.lengths(&starts.iter().map(|s| (s + 1).min(last)).collect::<Vec<_>>());
            (0..starts.len()).all(|i| {
                (starts[i] == 0 || here[i] > before[i]) && (starts[i] == last || here[i] > after[i])
            })
        });
        self.picked = picked;
        clear
    }

    /// Mean phasor length per carrier of up to eight blocks.
    fn lengths(&mut self, starts: &[usize]) -> [f64; LANES] {
        let width = self.carriers.order.len();
        self.carriers
            .blocks_db(self.samples, starts, &mut self.rows[..starts.len() * width]);
        let mut lengths = [0.0; LANES];
        for (length, row) in lengths.iter_mut().zip(self.rows.chunks_exact(width)) {
            let phasor = Phasor::of(row);
            *length = phasor.length() / phasor.count.max(1) as f64;
        }
        lengths
    }

    /// Blocks that start at `offset` and fit in the clip.
    fn blocks_at(&self, offset: usize) -> usize {
        (self.samples.len() - offset) / N_FFT
    }

    /// Can block `j` of the grid starting at `offset` hold any carrier? It
    /// straddles segments `j` and `j + 1` of the zero-offset grid.
    fn is_live(&self, offset: usize, j: usize) -> bool {
        self.live[j] || (offset > 0 && self.live[j + 1])
    }

    /// Pick the blocks `offset` is ranked on: evenly spaced ones that can
    /// carry evidence, so a clip that is mostly silence is not scored on its
    /// silence.
    fn pick_blocks(&mut self, offset: usize) {
        self.picked.clear();
        for j in 0..self.blocks_at(offset) {
            if self.is_live(offset, j) {
                self.picked.push(j);
            }
        }
        let live = self.picked.len();
        if live > SCORE_BLOCKS {
            for i in 0..SCORE_BLOCKS {
                self.picked[i] = self.picked[i * live / SCORE_BLOCKS];
            }
            self.picked.truncate(SCORE_BLOCKS);
        }
    }

    /// Alignment statistic: the mean length of the per-block phasors. On
    /// real audio it is 0.6 to 1.0 where the blocks line up with a marked
    /// clip and about 0.05 elsewhere, and it does not depend on the bits or
    /// on the level. `-inf` for an offset with no whole block.
    fn score(&mut self, offset: usize) -> f64 {
        if offset + N_FFT > self.samples.len() {
            return f64::NEG_INFINITY;
        }
        if !self.memo[offset].is_nan() {
            return self.memo[offset];
        }
        self.pick_blocks(offset);
        let (mut length, mut count) = (0.0f64, 0usize);
        let width = self.carriers.order.len();
        let mut starts = [0; LANES];
        for picked in self.picked.chunks(LANES) {
            for (start, &j) in starts.iter_mut().zip(picked) {
                *start = offset + j * N_FFT;
            }
            let rows = &mut self.rows[..picked.len() * width];
            self.carriers
                .blocks_db(self.samples, &starts[..picked.len()], rows);
            for row in rows.chunks_exact(width) {
                let phasor = Phasor::of(row);
                length += phasor.length();
                count += phasor.count;
            }
        }
        let score = if count == 0 {
            0.0
        } else {
            length / count as f64
        };
        self.memo[offset] = score;
        score
    }

    /// Best alignment within a coarse step of `start` in steps of
    /// [`MEDIUM_STEP`], then within a medium step of that in steps of 1.
    /// Offsets wrap: block grids repeat every `N_FFT` samples.
    fn refine(&mut self, start: usize) -> (f64, usize) {
        let mut best = (self.score(start), start);
        for (step, reach) in [
            (MEDIUM_STEP, COARSE_STEP / MEDIUM_STEP - 1),
            (1, MEDIUM_STEP - 1),
        ] {
            let centre = best.1;
            for k in 1..=reach {
                for signed in [k as isize, -(k as isize)] {
                    let offset = (centre as isize + signed * step as isize)
                        .rem_euclid(N_FFT as isize) as usize;
                    let score = self.score(offset);
                    if score > best.0 {
                        best = (score, offset);
                    }
                }
            }
        }
        best
    }

    /// Decode every block at `offset`.
    ///
    /// A block's level is averaged over the [`GAIN_SMOOTH`] blocks on
    /// either side of it, so a block votes once that many later blocks have
    /// been read, and only the carriers of those blocks are kept until
    /// then: [`DECODE_ROWS`] rows whatever the length of the clip.
    fn decode(&mut self, offset: usize, payload_len: usize, n_bits: usize) -> Decoded {
        let width = self.carriers.order.len();
        let blocks = self.blocks_at(offset);
        let mut rows = vec![SKIPPED; DECODE_ROWS * width];
        let row_of = |j: usize| {
            let start = (j % DECODE_ROWS) * width;
            start..start + width
        };
        let mut phasors = Vec::with_capacity(blocks);
        let mut level = LevelTracker::default();
        let mut votes = Votes::new(n_bits);
        for first in (0..blocks).step_by(LANES) {
            let group = first..(first + LANES).min(blocks);
            let mut starts = [0; LANES];
            let mut n_live = 0;
            for j in group.clone().filter(|&j| self.is_live(offset, j)) {
                starts[n_live] = offset + j * N_FFT;
                n_live += 1;
            }
            if n_live > 0 {
                self.carriers
                    .blocks_db(self.samples, &starts[..n_live], &mut self.rows);
            }
            let mut live_rows = self.rows.chunks_exact(width);
            for j in group {
                let row = &mut rows[row_of(j)];
                match self.is_live(offset, j).then(|| live_rows.next()).flatten() {
                    Some(live) => row.copy_from_slice(live),
                    None => row.fill(SKIPPED),
                }
                phasors.push(Phasor::of(row));
                if let Some(ready) = j.checked_sub(GAIN_SMOOTH) {
                    votes.add(&rows[row_of(ready)], level.next(&phasors, ready));
                }
            }
        }
        // The clip ends before these blocks' windows do.
        for ready in blocks.saturating_sub(GAIN_SMOOTH)..blocks {
            votes.add(&rows[row_of(ready)], level.next(&phasors, ready));
        }
        let Some(votes) = votes.mean() else {
            return Decoded {
                payload: None,
                mean_vote: 0.0,
            };
        };
        let mean_vote = votes.iter().map(|v| v.abs()).sum::<f64>() / n_bits as f64;
        let payload =
            hard_bits(&votes).and_then(|bits| unframe_either_polarity(&bits, payload_len));
        Decoded { payload, mean_vote }
    }
}

/// `x` wrapped into `[-1.5, 1.5]`: the distance to the nearest multiple of 3.
fn wrap_lattice(x: f64) -> f64 {
    x - LATTICE_DB * libm::round(x / LATTICE_DB)
}

/// Rows of carrier levels [`Search::decode`] holds: a block's own, and
/// those of the [`GAIN_SMOOTH`] blocks read while it waits for its level.
const DECODE_ROWS: usize = GAIN_SMOOTH + 1;

/// Gain of each block in dB, from the phasors of the blocks around it.
///
/// A phasor gives the gain modulo 3 dB. Starting from the first block with
/// any carriers, each estimate is unwrapped onto the previous one, so a
/// level that drifts by less than 1.5 dB between neighbouring blocks is
/// followed through any number of lattice periods. Blocks without carriers,
/// or whose carriers agree on no level, keep the last one: following those
/// would let a pause that holds only faint noise move the level by a lattice
/// period, and everything after the pause would read inverted.
#[derive(Default)]
struct LevelTracker {
    /// The last level that came from carriers.
    previous: Option<f64>,
}

impl LevelTracker {
    /// Gain of block `j`, and how well its own carriers agree on a level,
    /// from 0 to 1. Blocks are asked for in order, each once
    /// `phasors` holds the [`GAIN_SMOOTH`] blocks after it or the clip's
    /// last block, whichever comes first.
    fn next(&mut self, phasors: &[Phasor], j: usize) -> (f64, f64) {
        let lo = j.saturating_sub(GAIN_SMOOTH);
        let hi = (j + GAIN_SMOOTH + 1).min(phasors.len());
        let window = phasors[lo..hi]
            .iter()
            .fold(Phasor::default(), |sum, p| Phasor {
                re: sum.re + p.re,
                im: sum.im + p.im,
                count: sum.count + p.count,
            });
        let agreement = phasors[j].length() / phasors[j].count.max(1) as f64;
        // A level that moves fast cancels over the window although each block
        // is clear, so one clear block is enough.
        if !window.is_clear() && !phasors[lo..hi].iter().any(|p| p.is_clear()) {
            return (self.previous.unwrap_or(0.0), agreement);
        }
        let modulo = libm::atan2(window.im, window.re) * (LATTICE_DB / core::f64::consts::TAU);
        let unwrapped = self
            .previous
            .map_or(modulo, |p| p + wrap_lattice(modulo - p));
        self.previous = Some(unwrapped);
        (unwrapped, agreement)
    }
}

/// Positive when `db` is nearer the bit-1 lattice than the bit-0 lattice.
fn lattice_vote(db: f64) -> f64 {
    let q = f64::from(Q_DB);
    lattice_dist(db, 0.0, q) - lattice_dist(db, q * 0.5, q)
}

/// Lattice votes per bit, summed over the blocks added so far.
struct Votes {
    sum: Vec<f64>,
    /// Total weight of the blocks in which the bit had a usable carrier.
    weight: Vec<f64>,
}

impl Votes {
    fn new(n_bits: usize) -> Self {
        Self {
            sum: vec![0.0; n_bits],
            weight: vec![0.0; n_bits],
        }
    }

    /// Add one block: `row` holds its carriers' dB and `gain` is its level,
    /// which is removed first. The block votes on each bit with the mean of
    /// that bit's usable carriers, and counts for `agreement`: a block that
    /// fits the lattice no better than chance has next to nothing to say.
    fn add(&mut self, row: &[f32], (gain, agreement): (f64, f64)) {
        let n_bits = self.sum.len();
        for b in 0..n_bits {
            let (mut vote, mut n) = (0.0f64, 0u32);
            for k in 0..BINS_PER_BIT {
                let db = row[b + k * n_bits];
                if !db.is_nan() {
                    vote += lattice_vote(f64::from(db) - gain);
                    n += 1;
                }
            }
            if n > 0 {
                self.sum[b] += agreement * vote / f64::from(n);
                self.weight[b] += agreement;
            }
        }
    }

    /// Mean vote per bit over the blocks that voted on it; `None` when
    /// some bit never had a usable carrier.
    fn mean(self) -> Option<Vec<f64>> {
        self.sum
            .iter()
            .zip(&self.weight)
            .map(|(&s, &w)| (w > 0.0).then(|| s / w))
            .collect()
    }
}

fn qim_bins(key: &[u8], n_bits: usize) -> Vec<usize> {
    keyed_bins(
        key,
        b"qim-block-bins",
        BIN_LO,
        BIN_HI,
        n_bits.saturating_mul(BINS_PER_BIT),
    )
}

fn lattice_dist(db: f64, offset: f64, q: f64) -> f64 {
    let x = (db - offset) / q;
    (x - libm::round(x)).abs()
}

/// Which point of the lattice `target + step * q` is nearest `db`.
fn lattice_step(db: f32, target: f32, q: f32) -> f32 {
    libm::roundf((db - target) / q)
}

fn quantize_db(db: f32, target: f32, q: f32) -> f32 {
    lattice_step(db, target, q) * q + target
}

/// Scale `bin` by `ratio` and mirror it, so the spectrum stays that of a
/// real signal.
fn scale_herm(buf: &mut [Complex<f32>], bin: usize, ratio: f32) {
    let n = buf.len();
    // Callers pass bins in BIN_LO..BIN_HI.
    debug_assert!(
        bin != 0 && bin < n / 2,
        "bin out of range: bin={bin}, n={n}"
    );
    buf[bin] *= ratio;
    buf[n - bin] = buf[bin].conj();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watermark::classical::coding::frame;
    use crate::watermark::classical::testing::{gain_db, noise, through_pcm16};
    use alloc::format;

    const KEY: &[u8] = b"bakeoff-secret-key-0123456789";
    const PAYLOAD: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    const N_BITS: usize = 96;

    /// `blocks` blocks of marked seeded noise, through PCM16.
    fn marked(blocks: usize) -> Vec<f32> {
        through_pcm16(&embed(&noise(blocks * N_FFT), &frame(&PAYLOAD), KEY))
    }

    fn detected(samples: &[f32]) -> Detection {
        detect(samples, PAYLOAD.len(), N_BITS, KEY)
    }

    fn assert_payload(detection: &Detection, what: &str) {
        assert_eq!(detection.payload.as_deref(), Some(&PAYLOAD[..]), "{what}");
    }

    /// The level of every block of a clip whose phasors are all known.
    fn level_track(phasors: &[Phasor]) -> Vec<f64> {
        let mut level = LevelTracker::default();
        (0..phasors.len())
            .map(|j| level.next(phasors, j).0)
            .collect()
    }

    /// The mean votes of a clip held as one `(blocks, width)` matrix of
    /// carrier levels, row-major.
    fn block_votes(
        db: &[f32],
        width: usize,
        n_bits: usize,
        level: &[(f64, f64)],
    ) -> Option<Vec<f64>> {
        let mut votes = Votes::new(n_bits);
        for (row, &gain) in db.chunks_exact(width).zip(level) {
            votes.add(row, gain);
        }
        votes.mean()
    }

    /// Decoding with every block's carriers in memory at once, as it was
    /// before blocks were read as they vote.
    fn decode_from_the_whole_matrix(samples: &[f32], offset: usize) -> (Option<Vec<u8>>, f64) {
        let order = qim_bins(KEY, N_BITS);
        let width = order.len();
        let mut search = Search::new(samples, &order);
        let blocks = search.blocks_at(offset);
        let mut db = vec![SKIPPED; blocks * width];
        let mut phasors = Vec::with_capacity(blocks);
        for (j, row) in db.chunks_exact_mut(width).enumerate() {
            if search.is_live(offset, j) {
                search.carriers.block_db(samples, offset + j * N_FFT, row);
            }
            phasors.push(Phasor::of(row));
        }
        let mut tracker = LevelTracker::default();
        let level: Vec<(f64, f64)> = (0..blocks).map(|j| tracker.next(&phasors, j)).collect();
        let Some(votes) = block_votes(&db, width, N_BITS, &level) else {
            return (None, 0.0);
        };
        let mean_vote = votes.iter().map(|v| v.abs()).sum::<f64>() / N_BITS as f64;
        let payload =
            hard_bits(&votes).and_then(|bits| unframe_either_polarity(&bits, PAYLOAD.len()));
        (payload, mean_vote)
    }

    #[test]
    fn decoding_block_by_block_matches_the_whole_matrix_bit_for_bit() {
        // A level that drifts, and a stretch of digital silence, so the
        // tracker unwraps and carries its level across blocks with none.
        let mut clip = marked(40);
        for (i, s) in clip.iter_mut().enumerate() {
            // 0 dB rising to +4 dB, more than a lattice period.
            *s *= libm::powf(10.0, 4.0 * (i as f32 / (40 * N_FFT) as f32) / 20.0);
        }
        clip[11 * N_FFT..14 * N_FFT].fill(0.0);
        let order = qim_bins(KEY, N_BITS);
        // Fewer blocks than a level window, exactly one, and many.
        for blocks in [1, 2, 4, 5, 6, 9, 10, 23, 40] {
            for offset in [0, 1, 777] {
                let samples = &clip[..blocks * N_FFT];
                if offset + N_FFT > samples.len() {
                    continue;
                }
                let (payload, mean_vote) = decode_from_the_whole_matrix(samples, offset);
                let found = Search::new(samples, &order).decode(offset, PAYLOAD.len(), N_BITS);
                assert_eq!(found.payload, payload, "{blocks} blocks at {offset}");
                assert_eq!(
                    found.mean_vote.to_bits(),
                    mean_vote.to_bits(),
                    "{blocks} blocks at {offset}"
                );
            }
        }
        // The aligned, long clips do carry the payload.
        let found = Search::new(&clip, &order).decode(0, PAYLOAD.len(), N_BITS);
        assert_eq!(found.payload.as_deref(), Some(&PAYLOAD[..]));
    }

    #[test]
    fn kept_lattice_magnitudes_are_the_directly_computed_ones_bit_for_bit() {
        let mut lattice = LatticeMagnitudes::new();
        let direct = |db: f32, bit_is_one: bool| {
            let target = if bit_is_one { Q_DB * 0.5 } else { 0.0 };
            libm::powf(10.0, quantize_db(db, target, Q_DB) / 20.0)
        };
        // Levels on a fine grid across and well beyond the kept range, the
        // edges of that range, and levels that are not numbers. Each is
        // asked for twice: once computed, once from the table.
        let mut levels: Vec<f32> = (-4000..=4000).map(|i| i as f32 * 0.0537).collect();
        levels.extend([-147.0, -146.99, -144.0, -141.0, 144.0, 146.99, 147.0, 150.0]);
        levels.extend([
            1e30,
            -1e30,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        for _ in 0..2 {
            for &db in &levels {
                for bit_is_one in [false, true] {
                    assert_eq!(
                        lattice.nearest(db, bit_is_one).to_bits(),
                        direct(db, bit_is_one).to_bits(),
                        "{db} dB, bit {bit_is_one}"
                    );
                }
            }
        }
        // The grid filled the whole table.
        assert!(lattice.known.iter().flatten().all(|known| !known.is_nan()));
    }

    /// The detector runs on [`RealFft`]; the embedder (and the bakeoff
    /// reference) uses a full complex FFT. Pin that both backends produce
    /// the same magnitudes in the carrier band, so the substitution cannot
    /// move a lattice vote.
    #[test]
    fn real_fft_matches_complex_fft_in_carrier_band() {
        let fwd = Fft::forward(N_FFT);
        let mut rfft = RealFft::new(N_FFT);
        let mut worst = 0.0f64;
        let mut x = 0x1234_5678u32;
        for _ in 0..8 {
            let mut time = vec![0.0f32; N_FFT];
            for t in &mut time {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *t = (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            }

            let input: Vec<Complex<f32>> = time.iter().map(|&s| Complex::new(s, 0.0)).collect();
            let mut complex = input.clone();
            fwd.process(&input, &mut complex);

            let mut real_time = time.clone();
            let mut real = vec![Complex::new(0.0, 0.0); N_FFT / 2 + 1];
            rfft.process(&mut real_time, &mut real);

            for bin in BIN_LO..BIN_HI.min(N_FFT / 2) {
                let a = modulus(complex[bin]);
                let b = modulus(real[bin]);
                worst = worst.max(f64::from((a - b).abs() / a.max(1e-30)));
            }
        }
        // Measured worst gap across eight frames: 4.8e-6 relative
        // (≈ 40 f32 ulps, −106 dB) — five orders below the 6 dB lattice
        // step, so a vote cannot move.
        assert!(worst < 1e-5, "real/complex magnitude gap {worst:.3e}");
    }

    fn phasor_at(gain: f64, count: usize) -> Phasor {
        let angle = core::f64::consts::TAU * gain / LATTICE_DB;
        Phasor {
            re: count as f64 * libm::cos(angle),
            im: count as f64 * libm::sin(angle),
            count,
        }
    }

    /// Levels and phasors as they were computed one carrier at a time.
    #[test]
    fn lanes_give_each_carrier_the_level_and_phase_it_had_alone() {
        let mut x = 0x2545_F491u32;
        // Whole rows, tails, and values `log10_lanes` cannot take: nothing,
        // subnormals, both sides of the floor, and overflowed bins.
        let odd = [
            0.0,
            1e-40,
            SKIP_MAG.next_down(),
            SKIP_MAG,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        for round in 0..400usize {
            let magnitudes: Vec<f32> = (0..[384, 192, 13, 7][round % 4])
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    match round % 3 {
                        0 => f32::from_bits(x % f32::INFINITY.to_bits()),
                        1 if x % 40 < 8 => odd[(x % 40) as usize],
                        2 if x % 40 < 5 => odd[(x % 40) as usize],
                        _ => libm::powf(10.0, (x % 100_000) as f32 / 14_000.0 - 4.0),
                    }
                })
                .collect();
            let mut levels = magnitudes.clone();
            levels_in_place(&mut levels);
            let mut want = Phasor::default();
            for (&magnitude, &level) in magnitudes.iter().zip(&levels) {
                let alone = carrier_db(magnitude);
                assert!(
                    level.to_bits() == alone.to_bits() || (level.is_nan() && alone.is_nan()),
                    "{magnitude:e}: {level} dB, alone {alone} dB"
                );
                if !alone.is_nan() {
                    let (sin, cos) = libm::sincosf(alone * Phasor::RAD_PER_DB);
                    want.re += f64::from(cos);
                    want.im += f64::from(sin);
                    want.count += 1;
                }
            }
            let got = Phasor::of(&levels);
            assert_eq!(got.count, want.count, "round {round}");
            for (got, want) in [(got.re, want.re), (got.im, want.im)] {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "round {round}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn wrap_lattice_folds_into_half_a_period() {
        for (x, want) in [
            (0.0, 0.0),
            (1.4, 1.4),
            (1.6, -1.4),
            (-1.6, 1.4),
            (7.5, -1.5),
        ] {
            assert!((wrap_lattice(x) - want).abs() < 1e-12, "{x}");
        }
    }

    #[test]
    fn level_track_holds_a_constant_gain_modulo_the_lattice() {
        for gain in [-7.5, -3.0, -1.4, 0.0, 0.7, 1.4, 3.0, 7.5, 9.9] {
            let level = level_track(&vec![phasor_at(gain, 384); 30]);
            for (j, &l) in level.iter().enumerate() {
                assert!(
                    wrap_lattice(l - gain).abs() < 1e-9,
                    "gain {gain} block {j}: {l}"
                );
                assert!(
                    (l - level[0]).abs() < 1e-9,
                    "gain {gain} drifted at block {j}"
                );
            }
        }
    }

    #[test]
    fn level_track_unwraps_a_drifting_gain_across_lattice_periods() {
        // 0 to 12 dB over 60 blocks: four lattice periods, 0.2 dB per block.
        let phasors: Vec<Phasor> = (0..60).map(|j| phasor_at(0.2 * j as f64, 384)).collect();
        let level = level_track(&phasors);
        // Away from the ends, where the smoothing window is symmetric, the
        // track is the ramp itself, not the ramp folded into 3 dB.
        for j in 5..55 {
            assert!((level[j + 1] - level[j] - 0.2).abs() < 1e-9, "block {j}");
        }
        assert!(level[54] - level[5] > 9.7);
    }

    #[test]
    fn level_track_holds_its_value_through_blocks_without_carriers() {
        let mut phasors = vec![Phasor::default(); 12];
        phasors.extend(vec![phasor_at(2.0, 384); 12]);
        phasors.extend(vec![Phasor::default(); 40]);
        let level = level_track(&phasors);
        // Blocks whose whole smoothing window is empty have nothing to say:
        // zero before the first block with carriers, then the last level.
        assert!(level[..8].iter().all(|&l| l == 0.0));
        assert!(wrap_lattice(level[16] - 2.0).abs() < 1e-9);
        assert!(level[28..].iter().all(|&l| l == level[27]));
    }

    #[test]
    fn carriers_below_the_embedder_floor_are_skipped() {
        let order = qim_bins(KEY, N_BITS);
        let mut carriers = Carriers::new(&order);
        let mut row = vec![0.0f32; order.len()];
        carriers.block_db(&vec![0.0; N_FFT], 0, &mut row);
        assert!(row.iter().all(|d| d.is_nan()));
        carriers.block_db(&vec![1e-9; N_FFT], 0, &mut row);
        assert!(row.iter().all(|d| d.is_nan()));
        carriers.block_db(&noise(N_FFT), 0, &mut row);
        assert!(row.iter().all(|d| d.is_finite()));
        assert_eq!(Phasor::of(&row).count, order.len());
    }

    #[test]
    fn votes_follow_the_lattice_and_the_level() {
        // Bit 0 on multiples of 6 dB, bit 1 on odd multiples of 3.
        assert!(lattice_vote(-60.0) < -0.49 && lattice_vote(-63.0) > 0.49);
        assert!(lattice_vote(-61.0) < 0.0 && lattice_vote(-62.0) > 0.0);
        assert_eq!(lattice_vote(-61.5), 0.0);
        // A block at +3 dB reads every bit inverted unless its level is
        // removed. Two bits, four carriers each, laid out as `b + k * n_bits`.
        let (bit0, bit1) = (-60.0f32 + 3.0, -63.0f32 + 3.0);
        let row = [bit0, bit1, bit0, bit1, bit0, bit1, bit0, bit1];
        let raw = block_votes(&row, 8, 2, &[(0.0, 1.0)]).unwrap();
        assert!(raw[0] > 0.0 && raw[1] < 0.0, "{raw:?}");
        let tracked = block_votes(&row, 8, 2, &[(3.0, 1.0)]).unwrap();
        assert!(tracked[0] < 0.0 && tracked[1] > 0.0, "{tracked:?}");
    }

    #[test]
    fn a_bit_nothing_voted_on_is_an_erasure() {
        // Bit 1's four carriers were all below the floor in every block.
        let n_bits = 2;
        let mut db = vec![SKIPPED; 2 * 4 * n_bits];
        for row in db.chunks_exact_mut(4 * n_bits) {
            for k in 0..4 {
                row[k * n_bits] = -60.0;
            }
        }
        assert_eq!(
            block_votes(&db, 4 * n_bits, n_bits, &[(0.0, 1.0), (0.0, 1.0)]),
            None
        );
        db.iter_mut().for_each(|d| *d = SKIPPED);
        assert_eq!(
            block_votes(&db, 4 * n_bits, n_bits, &[(0.0, 1.0), (0.0, 1.0)]),
            None
        );
    }

    #[test]
    fn alignment_statistic_is_sharp_and_blind_to_bits_and_level() {
        let clip = marked(10);
        let order = qim_bins(KEY, N_BITS);
        let mut search = Search::new(&clip, &order);
        let aligned = search.score(0);
        assert!(aligned > 0.9, "{aligned}");
        // White noise is the forgiving host: every bin is strong, so even a
        // misalignment of a few samples keeps some coherence.
        for off in [16, 32, 500, 1023] {
            let off_score = search.score(off);
            assert!(off_score < 0.3, "offset {off}: {off_score}");
        }
        for db in [-7.5, 3.0, 9.0] {
            let louder = gain_db(&clip, db);
            let mut search = Search::new(&louder, &order);
            assert!((search.score(0) - aligned).abs() < 0.02, "{db} dB");
        }
        // An offset that leaves no whole block has no score.
        let short = &clip[..N_FFT + 100];
        let mut search = Search::new(short, &order);
        assert!(search.score(100).is_finite());
        assert_eq!(search.score(101), f64::NEG_INFINITY);
    }

    #[test]
    fn detects_through_level_changes_including_the_ones_that_swap_every_bit() {
        let clip = marked(12);
        for db in [-7.5, -3.0, 3.0, 6.0206, 9.0] {
            let detection = detected(&gain_db(&clip, db));
            assert_payload(&detection, &format!("{db} dB"));
            assert_eq!(detection.sync_offset, 0, "{db} dB");
        }
    }

    #[test]
    fn follows_a_level_that_moves_through_several_lattice_periods() {
        let clip = marked(24);
        let last = (clip.len() - 1) as f32;
        let ramp: Vec<f32> = clip
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                // -3 dB to +6 dB across the clip: three lattice periods.
                let db = -3.0 + 9.0 * i as f32 / last;
                s * libm::powf(10.0, db / 20.0)
            })
            .collect();
        assert_payload(&detected(&through_pcm16(&ramp)), "gain ramp");
    }

    #[test]
    fn blocks_read_together_match_blocks_read_alone_bit_for_bit() {
        let order = qim_bins(KEY, N_BITS);
        let mut carriers = Carriers::new(&order);
        let mut clip = marked(10);
        // One block too loud for `f32` powers, one below the skip floor.
        clip[3 * N_FFT..4 * N_FFT]
            .iter_mut()
            .for_each(|s| *s *= 1e20);
        clip[5 * N_FFT..6 * N_FFT].fill(1e-12);
        let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for count in 1..=LANES {
            let starts: Vec<usize> = (0..count).map(|j| j * N_FFT + 13 * j).collect();
            let mut together = vec![0.0; count * order.len()];
            carriers.blocks_db(&clip, &starts, &mut together);
            for (&pos, row) in starts.iter().zip(together.chunks_exact(order.len())) {
                let mut alone = vec![0.0; order.len()];
                carriers.block_db(&clip, pos, &mut alone);
                assert_eq!(bits(row), bits(&alone), "{count} blocks, at {pos}");
            }
        }
    }

    #[test]
    fn only_a_clip_on_the_block_grid_skips_the_search() {
        let clip = marked(12);
        let order = qim_bins(KEY, N_BITS);
        assert!(Search::new(&clip, &order).is_clear(0));
        for trim in [1usize, 17, 1024, 2047] {
            assert!(
                !Search::new(&clip[trim..], &order).is_clear(0),
                "lead trim {trim}"
            );
        }
        let unmarked = noise(12 * N_FFT);
        assert!(!Search::new(&unmarked, &order).is_clear(0));
        // The short cut gives what decoding the best alignment gives.
        let found = detected(&clip);
        let mut search = Search::new(&clip, &order);
        assert_eq!(search.refine(0).1, 0);
        let decoded = search.decode(0, PAYLOAD.len(), N_BITS);
        assert_eq!(found.payload, decoded.payload);
        assert_eq!(found.score.to_bits(), decoded.mean_vote.to_bits());
    }

    #[test]
    fn finds_the_alignment_to_the_sample() {
        let clip = marked(12);
        for trim in [1usize, 17, 100, 2049] {
            let detection = detected(&clip[trim..]);
            assert_payload(&detection, &format!("lead trim {trim}"));
            // Blocks start at `-trim` modulo the block length.
            assert_eq!(
                detection.sync_offset,
                (N_FFT - trim % N_FFT) % N_FFT,
                "lead trim {trim}"
            );
        }
    }

    #[test]
    fn decodes_a_burst_surrounded_by_digital_silence() {
        // 90% silence: the mark survives only in the middle tenth.
        let clip = marked(30);
        let mut quiet = vec![0.0f32; clip.len()];
        quiet[13 * N_FFT..16 * N_FFT].copy_from_slice(&clip[13 * N_FFT..16 * N_FFT]);
        assert_payload(&detected(&quiet), "90% silence");

        // A burst in minutes of silence: ranking on evenly spaced blocks of
        // the whole clip would never meet it.
        let mut sparse = vec![0.0f32; 400 * N_FFT];
        sparse[250 * N_FFT + 17..256 * N_FFT + 17].copy_from_slice(&clip[..6 * N_FFT]);
        let detection = detected(&sparse);
        assert_payload(&detection, "6 blocks in 400");
        // Delayed by 17 samples, so the block grid starts there.
        assert_eq!(detection.sync_offset, 17);
    }

    /// A pause that holds the last-bit noise of 16-bit audio puts its carriers
    /// at random levels. Following those moved the level by a lattice period
    /// about every other time, and the rest of the clip read inverted.
    #[test]
    fn a_pause_of_faint_noise_does_not_move_the_level() {
        for pause in 20..40 {
            let mut host = noise(20 * N_FFT);
            host.extend(noise(pause * N_FFT).iter().map(|s| s * 5.0 * 1.6e-5));
            host.extend(noise(20 * N_FFT));
            let clip = through_pcm16(&embed(&host, &frame(&PAYLOAD), KEY));
            assert_payload(&detected(&clip), &format!("pause of {pause} blocks"));
        }
    }

    /// A miss tells about the alignment that came closest, and no offset is
    /// decoded twice on the way there.
    #[test]
    fn a_miss_reports_the_best_alignment() {
        for (key, trim) in [(&b"another-key-A"[..], 0), (b"another-key-B", 777)] {
            let clip = &marked(12)[trim..];
            let order = qim_bins(key, N_BITS);
            let found = detect(clip, PAYLOAD.len(), N_BITS, key);
            assert!(found.payload.is_none());
            let mut search = Search::new(clip, &order);
            for offset in (0..N_FFT).step_by(COARSE_STEP) {
                let score = search.score(offset);
                assert!(score <= found.alignment, "{offset}: {score}");
            }
            let first = search.detection(found.sync_offset, PAYLOAD.len(), N_BITS);
            let again = search.detection(found.sync_offset, PAYLOAD.len(), N_BITS);
            assert_eq!(search.missed, [(found.sync_offset, found.score)]);
            for detection in [first, again] {
                assert_eq!(detection.score, found.score);
                assert_eq!(detection.alignment, found.alignment);
            }
        }
    }

    #[test]
    fn mostly_silent_input_costs_only_its_live_blocks() {
        let clip = marked(8);
        let order = qim_bins(KEY, N_BITS);
        let mut sparse = vec![0.0f32; 100 * N_FFT];
        sparse[40 * N_FFT..48 * N_FFT].copy_from_slice(&clip);
        let search = Search::new(&sparse, &order);
        assert_eq!(search.live.iter().filter(|&&live| live).count(), 8);
        assert!(!search.is_live(0, 3) && search.is_live(0, 40));
        // Off the grid a block straddles two segments.
        assert!(search.is_live(5, 39) && search.is_live(5, 47) && !search.is_live(5, 48));
    }

    #[test]
    fn evidence_free_clips_return_no_payload_and_no_score() {
        for clip in [
            vec![0.0f32; 4 * N_FFT],
            vec![1e-9; 4 * N_FFT],
            vec![0.25; 4 * N_FFT],
        ] {
            let detection = detected(&clip);
            assert!(detection.payload.is_none());
            assert_eq!(detection.score, 0.0);
        }
    }

    #[test]
    fn score_is_the_mean_absolute_vote_and_larger_for_a_marked_clip() {
        let clip = marked(12);
        let marked_score = detected(&clip).score;
        assert!(marked_score > 0.2, "{marked_score}");
        let other_key = detect(&clip, PAYLOAD.len(), N_BITS, b"another-key-A");
        assert!(other_key.payload.is_none());
        assert!(other_key.score < marked_score / 2.0, "{}", other_key.score);
    }
}
