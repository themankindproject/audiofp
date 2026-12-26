//! Streaming search for the local maxima of a spectrogram, one row at a time.
//!
//! The engine under [`PeakPicker`](super::peaks::PeakPicker) and the
//! streaming fingerprinters. A cell is a peak when no cell of the
//! `(2·kt + 1) × (2·kf + 1)` box around it is louder; ties all count.
//!
//! Few cells are peaks, so instead of computing the maximum of every box this
//! keeps the horizontal maxima of the last `kt` rows and follows candidates
//! only. A cell that is the loudest of its own row's window is compared with
//! the maxima of the `kt` rows above it, at its bin. What survives waits for
//! `kt` more rows, and any of them can still beat it. No two waiting
//! candidates are in each other's box unless they tie, so about
//! `n_bins / (kf + 1)` of them wait at any time.

use alloc::vec::Vec;

use wide::f32x8;

use super::peaks::{Peak, has_nan, hmax_padded};
use super::simd::{load8, log2_lanes};

/// How the cells of a spectrogram relate to the magnitudes of its peaks.
pub(crate) trait Scale: Copy {
    /// Two cells further apart than this, relatively, have magnitudes in the
    /// same strict order.
    const MARGIN: f32;

    /// The cells as they are compared.
    fn cells(self, row: f32x8) -> f32x8;

    /// Whether [`cells`](Self::cells) of `row` are free of NaNs.
    fn nan_free(self, row: &[f32]) -> bool;

    /// The magnitude of a cell. Must not decrease as the cell grows.
    fn magnitude(self, cell: f32) -> f32;

    /// A cell below this has no magnitude above `magnitude`.
    fn least_cell(self, magnitude: f32) -> f32;
}

/// Cells that are magnitudes already. A NaN is never a peak and never beats
/// one.
#[derive(Clone, Copy)]
pub(crate) struct Plain;

impl Scale for Plain {
    const MARGIN: f32 = 0.0;

    #[inline(always)]
    fn cells(self, row: f32x8) -> f32x8 {
        row
    }

    #[inline(always)]
    fn nan_free(self, row: &[f32]) -> bool {
        !has_nan(row)
    }

    #[inline(always)]
    fn magnitude(self, cell: f32) -> f32 {
        cell
    }

    fn least_cell(self, magnitude: f32) -> f32 {
        magnitude
    }
}

/// Power cells whose peaks are reported in dB:
/// `factor · log2(max(cell, floor))`, as
/// [`db_into_split`](super::simd::db_into_split) computes it on its vector path.
///
/// That function never decreases from one `f32` to the next (checked for all
/// of them from 1e-14 up; [`log2_lanes`] gives the same bits on every target),
/// so the louder of two powers never has the smaller dB value, and powers can
/// be compared instead of converted. Only a tie needs the conversion: powers a
/// few units in the last place apart can share a dB value.
#[derive(Clone, Copy)]
pub(crate) struct PowerDb {
    pub(crate) floor: f32,
    pub(crate) factor: f32,
}

impl Scale for PowerDb {
    /// Ten times what the largest rounding error, 5.3e-5 dB, asks for.
    const MARGIN: f32 = 1.0 / 4096.0;

    #[inline(always)]
    fn cells(self, row: f32x8) -> f32x8 {
        row.max(f32x8::splat(self.floor))
    }

    #[inline(always)]
    fn nan_free(self, _row: &[f32]) -> bool {
        true
    }

    #[inline]
    fn magnitude(self, cell: f32) -> f32 {
        let db = f32x8::splat(self.factor) * log2_lanes(f32x8::splat(cell));
        db.to_array()[0]
    }

    fn least_cell(self, magnitude: f32) -> f32 {
        let exact = libm::exp2(f64::from(magnitude) / f64::from(self.factor));
        (exact * 0.999) as f32
    }
}

/// Whether a cell of value `other` is louder than one of value `cell`.
#[inline(always)]
fn beats<S: Scale>(scale: S, other: f32, cell: f32) -> bool {
    other > cell
        && (S::MARGIN == 0.0
            || other > cell * (1.0 + S::MARGIN)
            || scale.magnitude(other) > scale.magnitude(cell))
}

/// A peak so far, waiting for the rows after it.
#[derive(Clone, Copy)]
struct Candidate {
    peak: Peak,
    cell: f32,
}

impl Candidate {
    fn new(t: usize, f: usize, mag: f32, cell: f32) -> Self {
        let peak = Peak {
            t_frame: t as u32,
            f_bin: f as u16,
            _pad: 0,
            mag,
        };
        Self { peak, cell }
    }
}

/// State of one pass over a spectrogram (see the module docs).
pub(crate) struct PeakScan {
    kt: usize,
    kf: usize,
    n_bins: usize,
    /// Horizontal maxima of the newest row and the `kt` before it, a ring of
    /// rows: row `t` is at `t % (kt + 1)`.
    maxima: Vec<f32>,
    /// The row being worked on, with `kf` cells of `-inf` at either end.
    padded: Vec<f32>,
    /// In `(t_frame, f_bin)` order.
    waiting: Vec<Candidate>,
    /// Rows pushed so far. Overflows after 2^32 of them (a debug panic, a wrap
    /// in release).
    n_rows: u32,
}

impl PeakScan {
    /// A scan for boxes of `(2·kt + 1) × (2·kf + 1)` cells. Call
    /// [`begin`](Self::begin) before the first row.
    pub(crate) fn new(kt: usize, kf: usize) -> Self {
        Self {
            kt,
            kf,
            n_bins: 0,
            maxima: Vec::new(),
            padded: Vec::new(),
            waiting: Vec::new(),
            n_rows: 0,
        }
    }

    /// Start over, with rows of `n_bins` cells. Nothing later allocates,
    /// unless plateaus make more candidates than there can be otherwise.
    pub(crate) fn begin(&mut self, n_bins: usize) {
        self.n_bins = n_bins;
        self.maxima.resize((self.kt + 1) * n_bins, 0.0);
        self.padded.resize(n_bins + 2 * self.kf, 0.0);
        self.waiting.clear();
        self.waiting.reserve(n_bins / (self.kf + 1) + 1);
        self.n_rows = 0;
    }

    /// Rows pushed since [`begin`](Self::begin).
    pub(crate) fn n_rows(&self) -> u32 {
        self.n_rows
    }

    /// Candidates waiting for later rows.
    #[cfg(test)]
    pub(crate) fn n_waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Take the next row and `emit` the peaks it completes: those of the row
    /// `kt` before it, in bin order. A peak must be louder than `min`.
    pub(crate) fn push<S: Scale>(
        &mut self,
        scale: S,
        row: &[f32],
        min: f32,
        mut emit: impl FnMut(Peak),
    ) {
        let t = self.take_row(scale, row);
        self.settle(t, |max, waiting| beats(scale, max, waiting.cell), &mut emit);

        let Self {
            kt,
            n_bins,
            maxima,
            waiting,
            ..
        } = self;
        let least = scale.least_cell(min);
        let mut check = |f: usize, cell: f32| {
            let mut above = rows_back(t, *kt).map(|row| maxima[row * *n_bins + f]);
            if above.any(|max| beats(scale, max, cell)) {
                return;
            }
            let mag = scale.magnitude(cell);
            if mag > min {
                waiting.push(Candidate::new(t, f, mag, cell));
            }
        };
        // Most cells are far below the maximum of their own row or of the one
        // before, and eight at a time are ruled out here. (Row 0 has none
        // before it and is compared with itself twice, as every row is when
        // `kt` is 0.)
        let own = &maxima[t % (*kt + 1) * *n_bins..][..*n_bins];
        let before = &maxima[t.saturating_sub(1) % (*kt + 1) * *n_bins..][..*n_bins];
        let whole = row.len() - row.len() % 8;
        for at in (0..whole).step_by(8) {
            let cells = scale.cells(load8(row, at));
            // `>` is false for a NaN on either side: a window of NaNs alone
            // beats nothing.
            let limit = cells * f32x8::splat(1.0 + S::MARGIN);
            let beaten = load8(own, at).simd_gt(limit) | load8(before, at).simd_gt(limit);
            let mut bits = (!beaten & cells.simd_ge(f32x8::splat(least))).to_bitmask();
            let cells = cells.to_array();
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                check(at + lane, cells[lane]);
                bits &= bits - 1;
            }
        }
        for (f, &value) in row.iter().enumerate().skip(whole) {
            let cell = one_cell(scale, value);
            if cell >= least {
                check(f, cell);
            }
        }
        if *kt == 0 {
            self.finish(emit);
        }
    }

    /// [`push`](Self::push) for the last row of a spectrogram, given as
    /// magnitudes. No row may follow it.
    ///
    /// For the offline extractors, which take the dB values of the last few
    /// cells of all from another `log2` than the rest (see
    /// [`db_into_split`](super::simd::db_into_split)). Powers do not order
    /// those among the others.
    pub(crate) fn push_last<S: Scale>(
        &mut self,
        scale: S,
        magnitudes: &[f32],
        min: f32,
        mut emit: impl FnMut(Peak),
    ) {
        let t = self.take_row(Plain, magnitudes);
        self.settle(t, |max, waiting| max > waiting.peak.mag, &mut emit);
        for (f, &mag) in magnitudes.iter().enumerate() {
            let mut rows = rows_back(t, self.kt).map(|row| self.maxima[row * self.n_bins + f]);
            let own = rows.next().is_some_and(|max| max > mag);
            if mag > min && !own && !rows.any(|max| scale.magnitude(max) > mag) {
                self.waiting.push(Candidate::new(t, f, mag, mag));
            }
        }
    }

    /// Emit the peaks still waiting for rows, at the end of a spectrogram or
    /// at a pause in it. Rows pushed after a pause are compared with those
    /// before it as if there had been none.
    pub(crate) fn finish(&mut self, mut emit: impl FnMut(Peak)) {
        for waiting in self.waiting.drain(..) {
            emit(waiting.peak);
        }
    }

    /// Write the horizontal maxima of the next row and return its index.
    #[inline(always)]
    fn take_row<S: Scale>(&mut self, scale: S, row: &[f32]) -> usize {
        debug_assert_eq!(row.len(), self.n_bins);
        let t = self.n_rows as usize;
        self.n_rows += 1;
        let (left, rest) = self.padded.split_at_mut(self.kf);
        let (cells, right) = rest.split_at_mut(self.n_bins);
        left.fill(f32::NEG_INFINITY);
        right.fill(f32::NEG_INFINITY);
        let (cells, cells_tail) = cells.as_chunks_mut::<8>();
        let (values, values_tail) = row.as_chunks::<8>();
        for (cells, &values) in cells.iter_mut().zip(values) {
            *cells = scale.cells(f32x8::from(values)).to_array();
        }
        for (cell, &value) in cells_tail.iter_mut().zip(values_tail) {
            *cell = one_cell(scale, value);
        }
        let out = &mut self.maxima[t % (self.kt + 1) * self.n_bins..][..self.n_bins];
        if scale.nan_free(row) {
            hmax_padded::<true>(self.kf, &mut self.padded, out);
        } else {
            hmax_padded::<false>(self.kf, &mut self.padded, out);
        }
        t
    }

    /// Drop the candidates that a cell of the new row `t` beats, and emit
    /// those that have now seen `kt` rows.
    #[inline(always)]
    fn settle(
        &mut self,
        t: usize,
        beaten: impl Fn(f32, &Candidate) -> bool,
        emit: &mut impl FnMut(Peak),
    ) {
        let kt = self.kt;
        let maxima = &self.maxima[t % (kt + 1) * self.n_bins..][..self.n_bins];
        self.waiting.retain(|waiting| {
            if beaten(maxima[usize::from(waiting.peak.f_bin)], waiting) {
                return false;
            }
            let ripe = t - waiting.peak.t_frame as usize >= kt;
            if ripe {
                emit(waiting.peak);
            }
            !ripe
        });
    }
}

/// The ring rows that hold row `t` and the up to `kt` before it, newest first.
#[inline(always)]
fn rows_back(t: usize, kt: usize) -> impl Iterator<Item = usize> {
    let newest = t % (kt + 1);
    (0..=newest)
        .rev()
        .chain((newest + 1..=kt).rev())
        .take(t.min(kt) + 1)
}

#[inline(always)]
fn one_cell<S: Scale>(scale: S, value: f32) -> f32 {
    scale.cells(f32x8::splat(value)).to_array()[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::DB_LOG2_FACTOR;
    use crate::dsp::simd::db_into;

    const SCALE: PowerDb = PowerDb {
        floor: 1e-12,
        factor: DB_LOG2_FACTOR,
    };

    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        }
    }

    /// Powers that are hard to order: a few levels, each blurred by some units
    /// in the last place, so that neighbours differ, tie, or tie in dB only.
    /// Now and then silence, a value under the floor, an overflow or a NaN.
    fn powers(seed: u32, len: usize, levels: u32) -> Vec<f32> {
        let mut next = rng(seed);
        (0..len)
            .map(|_| match next() % 61 {
                0 => 0.0,
                1 => 1e-20,
                2 if seed.is_multiple_of(3) => f32::INFINITY,
                3 if seed.is_multiple_of(3) => f32::NAN,
                _ => {
                    let level = libm::exp2f((next() % levels) as f32 * 3.7 - 20.0);
                    f32::from_bits(level.to_bits() + next() % 12)
                }
            })
            .collect()
    }

    /// Every peak of `spec` in `(t, f)` order, by looking at every box.
    fn brute_force(spec: &[f32], n_bins: usize, kt: usize, kf: usize, min: f32) -> Vec<Peak> {
        let n_rows = spec.len() / n_bins;
        let mut peaks = Vec::new();
        for t in 0..n_rows {
            for f in 0..n_bins {
                let mag = spec[t * n_bins + f];
                let louder = (t.saturating_sub(kt)..=(t + kt).min(n_rows - 1)).any(|row| {
                    let cells = &spec[row * n_bins..][..n_bins];
                    cells[f.saturating_sub(kf)..=(f + kf).min(n_bins - 1)]
                        .iter()
                        .any(|&other| other > mag)
                });
                if mag > min && !louder {
                    peaks.push(Candidate::new(t, f, mag, mag).peak);
                }
            }
        }
        peaks
    }

    const SHAPES: [(usize, usize, usize, usize); 8] = [
        (40, 33, 3, 2),
        (25, 64, 15, 15),
        (60, 40, 15, 15),
        (12, 7, 2, 9),
        (9, 20, 0, 3),
        (30, 17, 4, 0),
        (1, 50, 5, 5),
        (3, 1, 1, 1),
    ];

    #[test]
    fn power_peaks_equal_brute_force_on_the_db_spectrogram() {
        let mut total = 0;
        for seed in 0..24 {
            for (n_rows, n_bins, kt, kf) in SHAPES {
                // The cells `db_into` converts on its scalar path must lie in
                // the last row, as they do for the 513 bins of the extractors.
                if n_rows * n_bins % 8 > n_bins {
                    continue;
                }
                let power = powers(seed + 1, n_rows * n_bins, 1 + seed % 9);
                // One conversion of the whole buffer, as it was first done.
                let mut db = power.clone();
                db_into(&mut db, SCALE.floor, SCALE.factor);
                for min in [f32::NEG_INFINITY, -120.0, -31.0, 5.0, f32::NAN] {
                    let mut scan = PeakScan::new(kt, kf);
                    let mut got = Vec::new();
                    // Twice, to see that nothing is left of the first pass.
                    for _ in 0..2 {
                        got.clear();
                        scan.begin(n_bins);
                        let last = (n_rows - 1) * n_bins;
                        for row in power[..last].chunks_exact(n_bins) {
                            scan.push(SCALE, row, min, |peak| got.push(peak));
                        }
                        scan.push_last(SCALE, &db[last..], min, |peak| got.push(peak));
                        scan.finish(|peak| got.push(peak));
                    }
                    let want = brute_force(&db, n_bins, kt, kf, min);
                    assert_eq!(
                        got, want,
                        "seed {seed}, {n_rows}x{n_bins}, {kt}, {kf}, {min}"
                    );
                    total += want.len();
                }
            }
        }
        assert!(total > 10_000, "only {total} peaks compared");
    }

    #[test]
    fn plain_peaks_equal_brute_force() {
        for seed in 0..24 {
            for (n_rows, n_bins, kt, kf) in SHAPES {
                let spec: Vec<f32> = powers(seed + 1, n_rows * n_bins, 1 + seed % 9)
                    .iter()
                    .map(|v| v - 0.01)
                    .collect();
                for min in [f32::NEG_INFINITY, 0.0, f32::NAN] {
                    let mut scan = PeakScan::new(kt, kf);
                    scan.begin(n_bins);
                    let mut got = Vec::new();
                    for row in spec.chunks_exact(n_bins) {
                        scan.push(Plain, row, min, |peak| got.push(peak));
                    }
                    scan.finish(|peak| got.push(peak));
                    let want = brute_force(&spec, n_bins, kt, kf, min);
                    assert_eq!(
                        got, want,
                        "seed {seed}, {n_rows}x{n_bins}, {kt}, {kf}, {min}"
                    );
                }
            }
        }
    }

    /// `finish` in the middle of a stream emits what waits, once, as if the
    /// stream ended there; later rows are compared with all rows before them.
    #[test]
    fn a_pause_neither_repeats_nor_forgets_rows() {
        let (n_rows, n_bins, kt, kf) = (40, 33, 4, 3);
        let spec = powers(5, n_rows * n_bins, 6);
        for pause in 1..n_rows {
            let mut scan = PeakScan::new(kt, kf);
            scan.begin(n_bins);
            let mut got = Vec::new();
            let (head, tail) = spec.split_at(pause * n_bins);
            for row in head.chunks_exact(n_bins) {
                scan.push(Plain, row, 0.0, |peak| got.push(peak));
            }
            scan.finish(|peak| got.push(peak));
            scan.finish(|_| panic!("nothing waits any more"));
            for row in tail.chunks_exact(n_bins) {
                scan.push(Plain, row, 0.0, |peak| got.push(peak));
            }
            scan.finish(|peak| got.push(peak));
            let mut want = brute_force(head, n_bins, kt, kf, 0.0);
            let whole = brute_force(&spec, n_bins, kt, kf, 0.0);
            want.extend(whole.iter().filter(|peak| peak.t_frame as usize >= pause));
            assert_eq!(got, want, "pause after {pause} rows");
        }
    }

    /// Without ties two waiting candidates are never in each other's box, so
    /// the room reserved for them is enough.
    #[test]
    fn candidates_stay_few_without_ties() {
        let (n_bins, k) = (513, 15);
        let mut next = rng(77);
        let mut scan = PeakScan::new(k, k);
        scan.begin(n_bins);
        let reserved = scan.waiting.capacity();
        for _ in 0..400 {
            let row: Vec<f32> = (0..n_bins).map(|_| (next() >> 8) as f32).collect();
            scan.push(Plain, &row, 0.0, |_| {});
            assert!(scan.n_waiting() <= n_bins.div_ceil(k + 1));
        }
        assert_eq!(scan.waiting.capacity(), reserved);
    }

    /// The property [`PowerDb`] rests on, at two million places: the dB value
    /// never decreases from one `f32` to the next, and grows across the
    /// margin. (All of them were checked once, on x86-64.)
    #[test]
    fn db_values_never_decrease() {
        let mut next = rng(0xDB);
        let (lowest, highest) = (1e-14_f32.to_bits(), f32::INFINITY.to_bits());
        for _ in 0..250_000 {
            let from = lowest + next() % (highest - lowest - 8);
            let cells: [f32; 8] = core::array::from_fn(|i| f32::from_bits(from + i as u32));
            let db = f32x8::splat(SCALE.factor) * log2_lanes(f32x8::from(cells));
            let first = cells[0];
            assert!(db.to_array().is_sorted(), "from {first:e}");
            assert_eq!(db.to_array()[0], SCALE.magnitude(first));
            let above = first * (1.0 + PowerDb::MARGIN);
            assert!(SCALE.magnitude(above) > SCALE.magnitude(first), "{first:e}");
        }
    }

    #[test]
    fn least_cell_is_below_every_cell_that_counts() {
        let mut next = rng(9);
        for _ in 0..20_000 {
            let cell = libm::exp2f((next() % 160_000) as f32 / 1000.0 - 39.0);
            let magnitude = SCALE.magnitude(cell);
            assert!(SCALE.least_cell(magnitude) < cell, "{cell:e}");
            assert!(SCALE.least_cell(magnitude) > cell * 0.99, "{cell:e}");
        }
        assert_eq!(SCALE.least_cell(f32::NEG_INFINITY), 0.0);
        assert!(SCALE.least_cell(f32::NAN).is_nan());
        assert_eq!(SCALE.magnitude(f32::INFINITY), f32::INFINITY);
    }
}
