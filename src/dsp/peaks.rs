//! 2-D peak picking on a magnitude spectrogram.
//!
//! [`PeakPicker`] finds local maxima inside a `(2·neighborhood_t+1) ×
//! (2·neighborhood_f+1)` box around each cell, filters by magnitude floor,
//! and applies a per-second target count so dense regions don't dominate.
//!
//! The maximum over frequency uses doubling over a padded row:
//! `log2(window)` contiguous SIMD max passes. Over time, only the few cells
//! that lead their own row are followed, and compared with the row maxima
//! before and after them. Results are identical to a brute-force window max,
//! and only `O(neighborhood_t · n_bins)` scratch is held.

use alloc::collections::BinaryHeap;
#[cfg(test)]
use alloc::collections::VecDeque;
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use super::peak_scan::{PeakScan, Plain, PowerDb};

/// One peak emitted by [`PeakPicker`].
///
/// `repr(C)` with no implicit padding (12 bytes), so the struct is
/// `bytemuck::Pod` and can be stored directly in mmap'd files or shipped over
/// a C ABI.
///
/// `t_frame` and `f_bin` name the loudest cell. The peak itself lies between
/// cells: a parabola through the cell and its two neighbours along each axis
/// says where, and [`frame_position`](Self::frame_position) and
/// [`bin_position`](Self::bin_position) add that fraction.
///
/// **Units of [`Peak::mag`]** depend entirely on what the upstream STFT
/// feeds into the picker — `PeakPicker` is a pure algorithm with no
/// opinion on units. Concretely, `audiofp`'s built-in extractors pass:
///
/// - **dB** (`10·log10(power)`): [`Wang`](crate::classical::Wang) and
///   [`Panako`](crate::classical::Panako) — their pickers threshold
///   against `min_anchor_mag_db`.
/// - **Raw band-difference sign bits** packed as a `u32`: not stored
///   here. [`Haitsma`](crate::classical::Haitsma) emits frames
///   directly, not `Peak`s.
///
/// Callers wiring up a custom front-end should document the units
/// alongside the picker config and apply any conversion (e.g. dB →
/// linear) before thresholding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Peak {
    /// STFT frame index of the peak.
    pub t_frame: u32,
    /// FFT bin index of the peak.
    pub f_bin: u16,
    /// How far the peak lies above the centre of `f_bin`, in 1/256 bin
    /// (-128 to 127). 0 when unknown.
    pub f_frac: i8,
    /// How far the peak lies after the centre of `t_frame`, in 1/256 frame
    /// (-128 to 127). 0 when unknown: the first and the last row of a
    /// spectrogram have only one neighbour.
    pub t_frac: i8,
    /// Magnitude at the peak. See the [struct docs](Peak) for unit
    /// conventions used by the in-tree extractors.
    pub mag: f32,
}

impl Peak {
    /// Frequency of the peak in bins, with the fraction.
    #[must_use]
    pub fn bin_position(&self) -> f32 {
        f32::from(self.f_bin) + f32::from(self.f_frac) / 256.0
    }

    /// Time of the peak in frames, with the fraction.
    #[must_use]
    pub fn frame_position(&self) -> f64 {
        f64::from(self.t_frame) + f64::from(self.t_frac) / 256.0
    }
}

/// Configuration for [`PeakPicker`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PeakPickerConfig {
    /// Half-width of the neighbourhood along the time axis. The full
    /// window is `2 * neighborhood_t + 1` frames. Anything from the number of
    /// frames up means the whole spectrogram.
    pub neighborhood_t: usize,
    /// Half-width of the neighbourhood along the frequency axis. Anything from
    /// the number of bins up means all of them.
    pub neighborhood_f: usize,
    /// Floor on log-magnitude (dB): cells below this are never
    /// candidates. `audiofp`'s in-tree extractors (Wang, Panako) feed
    /// `pick` a dB spectrogram and pass their `min_anchor_mag_db`
    /// config here.
    pub min_magnitude_db: f32,
    /// Optional additional floor on **linear** magnitude, for callers
    /// that feed `pick` a raw (pre-log) spectrogram. When `Some(lin)`,
    /// cells must exceed both this linear floor and `min_magnitude_db`.
    /// `None` (default) disables the linear floor.
    pub min_magnitude_linear: Option<f32>,
    /// Per-second cap on emitted peaks. Set to `0` to disable.
    pub target_per_sec: usize,
}

impl Default for PeakPickerConfig {
    fn default() -> Self {
        Self {
            neighborhood_t: 7,
            neighborhood_f: 7,
            // A dB floor, matching `WangConfig`/`PanakoConfig`'s
            // `min_anchor_mag_db`. It must not be a small *linear* value:
            // for the dB spectrograms the in-tree extractors feed `pick`,
            // any positive threshold sits above the entire signal and
            // silently returns zero peaks.
            min_magnitude_db: -50.0,
            min_magnitude_linear: None,
            target_per_sec: 30,
        }
    }
}

crate::setters::impl_setters!(PeakPickerConfig {
    with_neighborhood_t => neighborhood_t: usize,
    with_neighborhood_f => neighborhood_f: usize,
    with_min_magnitude_db => min_magnitude_db: f32,
    with_min_magnitude_linear => min_magnitude_linear: Option<f32>,
    with_target_per_sec => target_per_sec: usize,
});

/// 2-D peak picker.
///
/// # Example
///
/// ```
/// use audiofp::dsp::peaks::{PeakPicker, PeakPickerConfig};
///
/// // 8 frames × 8 bins, single peak at (3, 4).
/// let mut spec = vec![0.0_f32; 64];
/// spec[3 * 8 + 4] = 1.0;
///
/// let cfg = PeakPickerConfig::default()
///     .with_neighborhood_t(1)
///     .with_neighborhood_f(1)
///     .with_min_magnitude_db(f32::NEG_INFINITY)
///     .with_min_magnitude_linear(Some(0.1))
///     .with_target_per_sec(0); // disable adaptive thresholding
/// let mut picker = PeakPicker::new(cfg);
/// let peaks = picker.pick(&spec, 8, 8, 100.0);
/// assert_eq!(peaks.len(), 1);
/// assert_eq!((peaks[0].t_frame, peaks[0].f_bin), (3, 4));
/// ```
pub struct PeakPicker {
    cfg: PeakPickerConfig,
    scan: PeakScan,
    chosen: Selection,
}

/// The peaks kept so far, at most `target` per one-second bucket.
#[derive(Default)]
struct Selection {
    /// Per-second cap, `None` when there is none.
    target: Option<usize>,
    /// Bucket width in frames.
    bucket_rate: f32,
    /// With a cap this holds only the survivors of *finished* buckets.
    peaks: Vec<Peak>,
    /// Best `target` peaks of the one-second bucket in progress, worst on
    /// top. Peaks arrive in `(t_frame, f_bin)` order, so buckets are
    /// contiguous and only one is ever open.
    bucket_heap: BinaryHeap<BucketPeak>,
    /// Bucket the heap currently belongs to.
    bucket_id: Option<u32>,
}

impl core::fmt::Debug for PeakPicker {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PeakPicker")
            .field("config", &self.cfg)
            .field("rows_pushed", &self.scan.n_rows())
            .field("bucket_id", &self.chosen.bucket_id)
            .finish_non_exhaustive()
    }
}

/// Heap entry ordered **worst first**: lowest magnitude on top, and among
/// equal magnitudes the *latest* `(t_frame, f_bin)`. This is exactly the
/// reverse of the order [`adaptive_per_second`] sorts by (magnitude
/// descending, position ascending — a total order, since positions are
/// unique), so keeping the `K` smallest entries keeps the same `K` peaks.
#[derive(Copy, Clone, Debug)]
struct BucketPeak(Peak);

impl PartialEq for BucketPeak {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == core::cmp::Ordering::Equal
    }
}

impl Eq for BucketPeak {}

impl PartialOrd for BucketPeak {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BucketPeak {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        // Magnitudes of peaks are never NaN (they are above the floor), so
        // `partial_cmp` is total here; the fallback mirrors
        // `adaptive_per_second`.
        other
            .0
            .mag
            .partial_cmp(&self.0.mag)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| (self.0.t_frame, self.0.f_bin).cmp(&(other.0.t_frame, other.0.f_bin)))
    }
}

impl PeakPicker {
    /// Build a picker with the given config.
    #[must_use]
    pub fn new(cfg: PeakPickerConfig) -> Self {
        Self {
            scan: PeakScan::new(cfg.neighborhood_t, cfg.neighborhood_f),
            cfg,
            chosen: Selection::default(),
        }
    }

    /// Borrow the configuration.
    #[must_use]
    pub fn config(&self) -> &PeakPickerConfig {
        &self.cfg
    }

    /// Pick peaks from a row-major `(n_frames, n_bins)` magnitude spectrogram.
    ///
    /// `frames_per_sec` is used only for the per-second adaptive threshold.
    /// Output is sorted by `(t_frame, f_bin)`.
    ///
    /// # Panics
    ///
    /// Panics if `spec.len() != n_frames * n_bins`, or if `n_bins` is more
    /// than 65 536: [`Peak::f_bin`] is a `u16`. `n_bins` is `n_fft / 2 + 1`,
    /// so this bounds `n_fft` at 131 070, far above any sane analysis window
    /// (the built-in fingerprinters use 1 024 and 2 048).
    ///
    /// # Note
    ///
    /// This method takes `&mut self` to re-use scratch buffers across calls.
    /// If you previously held a `PeakPicker` behind `&self`, store it as
    /// `Mutex<PeakPicker>` or use one picker per producing thread.
    pub fn pick(
        &mut self,
        spec: &[f32],
        n_frames: usize,
        n_bins: usize,
        frames_per_sec: f32,
    ) -> Vec<Peak> {
        if n_frames == 0 || n_bins == 0 {
            return Vec::new();
        }
        assert_eq!(
            Some(spec.len()),
            n_frames.checked_mul(n_bins),
            "spec length mismatch"
        );
        self.begin(n_frames, n_bins, frames_per_sec);
        // A cell must exceed both floors, and exceeds none that is a NaN.
        let min = match self.cfg.min_magnitude_linear {
            Some(linear) if linear.is_nan() || linear > self.cfg.min_magnitude_db => linear,
            _ => self.cfg.min_magnitude_db,
        };
        for row in spec.chunks_exact(n_bins) {
            self.scan
                .push(Plain, row, min, |peak| self.chosen.accept(peak));
        }
        self.scan
            .finish(Plain, min, |peak| self.chosen.accept(peak));
        self.chosen.finish()
    }

    /// Start a row-streaming pick over an `(n_frames, n_bins)` spectrogram.
    /// Feed all but the last of `n_frames` rows with
    /// [`push_power`](Self::push_power) and that one with
    /// [`finish_power`](Self::finish_power).
    ///
    /// Holds `O((neighborhood_t + 1) · n_bins)` floats of scratch instead of
    /// the whole spectrogram, so front-ends can compute rows on the fly.
    pub(crate) fn begin(&mut self, n_frames: usize, n_bins: usize, frames_per_sec: f32) {
        // A larger bin index would wrap.
        assert!(
            n_bins <= u16::MAX as usize + 1,
            "n_bins {n_bins} exceeds u16 range of Peak::f_bin"
        );
        // A box need not reach past the spectrogram, and the memory is for the
        // box: what the caller asks for could be more than there is.
        self.scan.set_box(
            self.cfg.neighborhood_t.min(n_frames.saturating_sub(1)),
            self.cfg.neighborhood_f.min(n_bins.saturating_sub(1)),
        );
        self.scan.begin(n_bins);
        let target_per_sec = self.cfg.target_per_sec;
        // Upper bound on candidate peaks (fps × target/s), doubled as
        // headroom, floored at 64 so the reserve is non-trivial even when
        // the per-second cap is disabled.
        //
        // `frames_per_sec` is caller-supplied, so guard the arithmetic:
        // `ceil() as usize` saturates for huge/non-finite values and the
        // multiply then overflows (debug panic) or reserves gigabytes
        // (release abort). Bounding the frame term by `n_frames` is safe —
        // it is only a capacity hint, and no candidate can exceed it. The
        // hint is also bounded by the actual spectrogram cell count, so
        // absurd `target_per_sec` / `frames_per_sec` cannot reserve gigabytes.
        let cell_count = n_frames.saturating_mul(n_bins);
        let upper = if frames_per_sec.is_finite() && frames_per_sec > 0.0 {
            let frames_per_sec = (libm::ceilf(frames_per_sec) as usize).min(n_frames);
            frames_per_sec
                .saturating_mul(target_per_sec)
                .saturating_mul(2)
                .max(64)
                .min(cell_count.max(64))
        } else {
            64
        };
        // `finish` moves the peaks out of `self` (the caller owns them), so
        // their capacity is not retained across passes and this reserve runs
        // once per pass. That is amortised over the whole spectrogram.
        let mut peaks = core::mem::take(&mut self.chosen.peaks);
        peaks.clear();
        peaks.reserve(upper);
        self.chosen.start(target_per_sec, frames_per_sec, peaks);
    }

    /// Feed the next row, as power, of a spectrogram whose peaks are picked
    /// in dB. `min_magnitude_linear` does not apply.
    pub(crate) fn push_power<const FRACTIONS: bool>(
        &mut self,
        scale: PowerDb<FRACTIONS>,
        row: &[f32],
    ) {
        self.scan
            .push(scale, row, self.cfg.min_magnitude_db, |peak| {
                self.chosen.accept(peak);
            });
    }

    /// Take the last row, as power and converted to dB, and return the peaks,
    /// sorted by `(t_frame, f_bin)`.
    pub(crate) fn finish_power<const FRACTIONS: bool>(
        &mut self,
        scale: PowerDb<FRACTIONS>,
        row: &[f32],
        db: &[f32],
    ) -> Vec<Peak> {
        self.scan
            .finish_with(scale, row, db, self.cfg.min_magnitude_db, |peak| {
                self.chosen.accept(peak);
            });
        self.chosen.finish()
    }
}

impl Selection {
    fn start(&mut self, target_per_sec: usize, bucket_rate: f32, peaks: Vec<Peak>) {
        self.target = (target_per_sec > 0 && bucket_rate > 0.0).then_some(target_per_sec);
        self.bucket_rate = bucket_rate;
        self.peaks = peaks;
        self.bucket_heap.clear();
        self.bucket_id = None;
    }

    /// Offer one peak to its one-second bucket, keeping the best `target` by
    /// (magnitude desc, position asc). A dense row (every cell of a flat
    /// plateau is a peak) thus never accumulates across the whole clip.
    #[inline]
    fn accept(&mut self, peak: Peak) {
        let Some(target) = self.target else {
            self.peaks.push(peak);
            return;
        };
        let bucket = second_of(peak.t_frame, self.bucket_rate);
        if self.bucket_id != Some(bucket) {
            // Peaks arrive in increasing t_frame, and the bucket map is
            // monotone in t_frame, so a finished bucket never reopens.
            debug_assert!(self.bucket_id.is_none_or(|b| bucket > b));
            self.flush_bucket();
            self.bucket_id = Some(bucket);
        }
        let entry = BucketPeak(peak);
        if self.bucket_heap.len() < target {
            self.bucket_heap.push(entry);
        } else if self.bucket_heap.peek().is_some_and(|worst| entry < *worst) {
            self.bucket_heap.pop();
            self.bucket_heap.push(entry);
        }
    }

    /// Move the open bucket's survivors into `peaks` (unordered — `finish`
    /// sorts by position).
    fn flush_bucket(&mut self) {
        self.peaks
            .extend(self.bucket_heap.drain().map(|entry| entry.0));
    }

    fn finish(&mut self) -> Vec<Peak> {
        // The last bucket is still open.
        self.flush_bucket();
        self.bucket_id = None;
        self.peaks.sort_unstable_by_key(|p| (p.t_frame, p.f_bin));
        core::mem::take(&mut self.peaks)
    }
}

/// The one-second bucket that row `t_frame` falls into.
///
/// In `f64`, which is exact for every `u32` at the rate of the landmark
/// extractors. In `f32` frames past 2²⁴ share buckets that are not theirs: 73
/// hours into a stream the peaks per second began to thin out.
#[inline]
pub(crate) fn second_of(t_frame: u32, frames_per_sec: f32) -> u32 {
    (f64::from(t_frame) / f64::from(frames_per_sec)) as u32
}

/// Clear and zero-resize a scratch vector (no allocation once warm).
#[inline]
fn resize_scratch(v: &mut Vec<f32>, len: usize) {
    v.clear();
    v.resize(len, 0.0);
}

/// Whether the plain SIMD max equals the NaN-aware one whenever neither
/// operand is a NaN. True on the vector back-ends `wide` compiles to
/// (SSE, NEON, WASM SIMD), where both reduce to the same instruction
/// result for ordered operands — signed zeros included. `wide`'s scalar
/// fallback picks between `+0.0` and `-0.0` differently in the two, so
/// there the NaN-aware max is kept and nothing changes.
const PLAIN_MAX_IS_EXACT: bool = cfg!(any(
    target_feature = "sse",
    target_feature = "simd128",
    all(target_feature = "neon", target_arch = "aarch64"),
));

/// Lane-wise max for the rolling-max passes: a NaN never wins.
///
/// With `NAN_FREE` the caller guarantees that neither operand holds a NaN,
/// and the plain SIMD max is used instead — the same result in a fifth of
/// the instructions on x86, where the NaN-aware form is a max, an unordered
/// compare and a three-instruction blend.
#[inline(always)]
fn lane_max<const NAN_FREE: bool>(a: wide::f32x8, b: wide::f32x8) -> wide::f32x8 {
    if NAN_FREE && PLAIN_MAX_IS_EXACT {
        a.fast_max(b)
    } else {
        a.max(b)
    }
}

/// Whether `row` holds a NaN anywhere.
#[inline]
pub(super) fn has_nan(row: &[f32]) -> bool {
    let (chunks, tail) = row.as_chunks::<8>();
    let mut unordered = wide::f32x8::ZERO;
    for &chunk in chunks {
        let v = wide::f32x8::from(chunk);
        unordered |= v.simd_ne(v);
    }
    unordered.any() || tail.iter().any(|v| v.is_nan())
}

/// Make every NaN in `cells` a quiet one. On ARM the larger of a number and a
/// signalling NaN is a NaN, not the number.
#[cold]
pub(super) fn quiet_nans(cells: &mut [f32]) {
    for cell in cells {
        if cell.is_nan() {
            *cell = f32::NAN;
        }
    }
}

/// `buf[i] = max(buf[i], buf[i + d])` for `i in 0..m`, in place.
///
/// Ascending order keeps every read at an index that is not yet
/// written, and each 8-wide chunk loads both operands before storing, so
/// the in-place update equals the out-of-place one. Requires
/// `m + d <= buf.len()`.
#[inline]
fn max_shift_in_place<const NAN_FREE: bool>(buf: &mut [f32], d: usize, m: usize) {
    // As cells, the two ranges can be walked side by side without an index
    // that would have to be checked.
    let cells = Cell::from_mut(buf).as_slice_of_cells();
    let (own, ahead) = (&cells[..m], &cells[d..][..m]);
    let (own_chunks, own_tail) = own.as_chunks::<8>();
    let (ahead_chunks, ahead_tail) = ahead.as_chunks::<8>();
    let load = |chunk: &[Cell<f32>; 8]| wide::f32x8::from(chunk.each_ref().map(Cell::get));
    for (own, ahead) in own_chunks.iter().zip(ahead_chunks) {
        let max = lane_max::<NAN_FREE>(load(own), load(ahead)).to_array();
        for (cell, max) in own.iter().zip(max) {
            cell.set(max);
        }
    }
    for (own, ahead) in own_tail.iter().zip(ahead_tail) {
        own.set(own.get().max(ahead.get()));
    }
}

/// `out[i] = max(a[i], b[i])`.
#[inline]
fn max_pair_into<const NAN_FREE: bool>(a: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert!(a.len() == out.len() && b.len() == out.len());
    let n = out.len();
    let (a, b) = (&a[..n], &b[..n]);
    let (out_chunks, out_tail) = out.as_chunks_mut::<8>();
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    for ((o, &x), &y) in out_chunks.iter_mut().zip(a_chunks).zip(b_chunks) {
        *o = lane_max::<NAN_FREE>(wide::f32x8::from(x), wide::f32x8::from(y)).to_array();
    }
    for ((o, &x), &y) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *o = x.max(y);
    }
}

/// `acc[i] = max(acc[i], x[i])`.
#[inline]
fn max_assign<const NAN_FREE: bool>(acc: &mut [f32], x: &[f32]) {
    debug_assert_eq!(acc.len(), x.len());
    let x = &x[..acc.len()];
    let (acc_chunks, acc_tail) = acc.as_chunks_mut::<8>();
    let (x_chunks, x_tail) = x.as_chunks::<8>();
    for (a, &b) in acc_chunks.iter_mut().zip(x_chunks) {
        *a = lane_max::<NAN_FREE>(wide::f32x8::from(*a), wide::f32x8::from(b)).to_array();
    }
    for (a, &b) in acc_tail.iter_mut().zip(x_tail) {
        *a = a.max(b);
    }
}

/// Horizontal sliding max: `out[i] = max(row[max(0, i-k) ..= min(n-1, i+k)])`.
///
/// Same contract (and bit-identical values) as [`rolling_max_1d`]: the
/// window is clamped at both edges, maxima are exact, and a NaN never
/// wins (`f32::max` / `f32x8::max` semantics; an all-NaN window yields
/// NaN).
///
/// Uses doubling on a padded copy: after `log2(p)` in-place passes
/// (`p` = largest power of two `≤ 2k+1`) `pad[j]` holds the max of
/// `pad[j .. j+p]`, and two overlapping `p`-windows cover each
/// `(2k+1)`-window. For Wang/Panako (`k = 15`) that is 5 vector max
/// passes per row instead of 30, and every pass is contiguous SIMD.
///
/// Returns whether `row` was free of NaNs. Such a row — every row of a
/// real spectrogram — takes the plain-max path (see [`lane_max`]) with
/// `-inf` padding; a row holding a NaN takes the NaN-aware path with NaN
/// padding. Either padding reproduces the edge clamp exactly because it
/// never wins, and the two paths agree on every NaN-free row.
///
/// `pad` must have length `row.len() + 2k`.
fn hmax_row(row: &[f32], k: usize, pad: &mut [f32], out: &mut [f32]) -> bool {
    let nan_free = !has_nan(row);
    if nan_free {
        hmax_row_with::<true>(row, k, pad, out);
    } else {
        hmax_row_with::<false>(row, k, pad, out);
    }
    nan_free
}

#[inline]
fn hmax_row_with<const NAN_FREE: bool>(row: &[f32], k: usize, pad: &mut [f32], out: &mut [f32]) {
    let n = row.len();
    debug_assert_eq!(out.len(), n);
    debug_assert_eq!(pad.len(), n + 2 * k);
    if k == 0 || n == 0 {
        out.copy_from_slice(row);
        if !NAN_FREE {
            quiet_nans(out);
        }
        return;
    }
    let edge = if NAN_FREE {
        f32::NEG_INFINITY
    } else {
        f32::NAN
    };
    pad[..k].fill(edge);
    pad[k..k + n].copy_from_slice(row);
    pad[k + n..].fill(edge);
    if !NAN_FREE {
        quiet_nans(pad);
    }
    hmax_padded::<NAN_FREE>(k, pad, out);
}

/// The max passes of [`hmax_row`], on a row already in `pad` between `k`
/// cells of padding on either side.
#[inline]
pub(super) fn hmax_padded<const NAN_FREE: bool>(k: usize, pad: &mut [f32], out: &mut [f32]) {
    let n = out.len();
    let w = 2 * k + 1;
    let p = 1usize << (usize::BITS - 1 - w.leading_zeros());
    let len = pad.len();
    let mut d = 1;
    while d < p {
        // After this pass `pad[j] = max(pad[j .. j + 2d])` for every
        // `j <= len - 2d` — every index the final combine reads.
        max_shift_in_place::<NAN_FREE>(pad, d, len + 1 - 2 * d);
        d *= 2;
    }
    let s = w - p;
    max_pair_into::<NAN_FREE>(&pad[..n], &pad[s..s + n], out);
}

/// Streaming vertical sliding max over rows (van Herk / Gil-Werman).
///
/// Rows are grouped into blocks of `w`; a window `[s, s + w)` spans the
/// suffix of one block and the prefix of the next, so its max is
/// `max(suffix[s], prefix[s + w - 1])` — about three vector max ops per
/// row regardless of `w`. One block of rows is held, so memory is
/// `O(w · n_bins)` independent of the spectrogram length.
#[derive(Default)]
struct VertMax {
    /// Window length in rows (`2·kt + 1`).
    w: usize,
    n_bins: usize,
    /// `w` row slots shared by two blocks. While the open block is at slot
    /// `j`, slots `[0, j]` hold its rows and slots `(j, w)` still hold the
    /// suffix maxima of the previous block — exactly the ones a window
    /// ending in the open block can reach. A new row overwrites a suffix
    /// that no later window needs.
    rows: Vec<f32>,
    /// Running prefix max of the open block.
    g: Vec<f32>,
    /// Rows committed so far (padding included).
    pos: usize,
    /// No committed row has held a NaN, so the plain max is exact (see
    /// [`lane_max`]). Cleared for good by the first row that does.
    nan_free: bool,
}

impl VertMax {
    fn reset(&mut self, w: usize, n_bins: usize) {
        self.w = w;
        self.n_bins = n_bins;
        resize_scratch(&mut self.rows, w * n_bins);
        resize_scratch(&mut self.g, n_bins);
        self.pos = 0;
        self.nan_free = true;
    }

    /// Slot the next row must be written into before [`commit`](Self::commit).
    #[inline]
    fn next_slot(&mut self) -> &mut [f32] {
        let j = self.pos % self.w;
        &mut self.rows[j * self.n_bins..(j + 1) * self.n_bins]
    }

    /// Commit the row in [`next_slot`](Self::next_slot); `row_nan_free`
    /// says whether it is known to hold no NaN. When `out` is `Some`,
    /// write the max over rows `[max(0, pos + 1 - w), pos]` into it (the
    /// window ending at this row, clamped at the stream start).
    #[inline]
    fn commit(&mut self, row_nan_free: bool, out: Option<&mut [f32]>) {
        self.nan_free &= row_nan_free;
        if self.nan_free {
            self.commit_with::<true>(out);
        } else {
            self.commit_with::<false>(out);
        }
    }

    #[inline]
    fn commit_with<const NAN_FREE: bool>(&mut self, out: Option<&mut [f32]>) {
        let w = self.w;
        let nb = self.n_bins;
        let j = self.pos % w;
        let row = &self.rows[j * nb..(j + 1) * nb];
        if j == 0 {
            self.g.copy_from_slice(row);
        } else {
            max_assign::<NAN_FREE>(&mut self.g, row);
        }
        if let Some(out) = out {
            if j == w - 1 || self.pos < w {
                // The window lies inside this block: its prefix max.
                out.copy_from_slice(&self.g);
            } else {
                // Suffix of the previous block from `j + 1`, plus this
                // block's prefix through `j`.
                max_pair_into::<NAN_FREE>(&self.rows[(j + 1) * nb..(j + 2) * nb], &self.g, out);
            }
        }
        if j == w - 1 {
            // Block complete: turn it into suffix maxima for the next block.
            for i in (0..w - 1).rev() {
                let (lo, hi) = self.rows.split_at_mut((i + 1) * nb);
                max_assign::<NAN_FREE>(&mut lo[i * nb..], &hi[..nb]);
            }
        }
        self.pos += 1;
    }

    /// Max over rows `[a, pos - 1]` (a window ending at the last committed
    /// row, at most `w` rows long) without changing any state — used to
    /// drain right-clamped tail windows at end of stream while leaving the
    /// stream resumable.
    fn max_since(&self, a: usize, out: &mut [f32]) {
        if self.nan_free {
            self.max_since_with::<true>(a, out);
        } else {
            self.max_since_with::<false>(a, out);
        }
    }

    #[inline]
    fn max_since_with<const NAN_FREE: bool>(&self, a: usize, out: &mut [f32]) {
        let w = self.w;
        let nb = self.n_bins;
        debug_assert!(self.pos > 0 && a < self.pos && self.pos - a <= w);
        let last = self.pos - 1;
        let j_last = last % w;
        let row = |i: usize| i * nb..(i + 1) * nb;
        if a / w == last / w {
            if j_last == w - 1 {
                // The block was just finalised into suffix maxima.
                out.copy_from_slice(&self.rows[row(a % w)]);
            } else {
                // Raw rows of the open block.
                out.copy_from_slice(&self.rows[row(a % w)]);
                for i in a % w + 1..=j_last {
                    max_assign::<NAN_FREE>(out, &self.rows[row(i)]);
                }
            }
        } else {
            // `a` is in the previous (finalised) block and the open block
            // holds rows through `j_last` (a window of at most `w` rows
            // cannot span a finalised current block plus an earlier one),
            // so slot `a % w > j_last` still holds that block's suffix.
            debug_assert!(j_last < w - 1 && a % w > j_last);
            max_pair_into::<NAN_FREE>(&self.rows[row(a % w)], &self.g, out);
        }
    }
}

/// Keep the top `target` peaks per one-second bucket (by magnitude).
///
/// Reference implementation. [`PeakPicker`] now applies the same selection
/// incrementally (`Selection::accept`) so it never holds more than one
/// bucket of candidates; the tests pin the two against each other.
#[cfg(test)]
fn adaptive_per_second(mut peaks: Vec<Peak>, frames_per_sec: f32, target: usize) -> Vec<Peak> {
    // Sort by (bucket asc, mag desc, position asc) so we can stream-select
    // per bucket. The `(t_frame, f_bin)` tiebreak is unique per peak, making
    // this a total order: equal-magnitude peaks resolve identically here and
    // in `StreamCore::finalize_bucket`, so both keep the same top-K.
    peaks.sort_unstable_by(|a, b| {
        let ba = second_of(a.t_frame, frames_per_sec);
        let bb = second_of(b.t_frame, frames_per_sec);
        ba.cmp(&bb)
            .then_with(|| {
                b.mag
                    .partial_cmp(&a.mag)
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .then_with(|| (a.t_frame, a.f_bin).cmp(&(b.t_frame, b.f_bin)))
    });

    // In-place compaction after the bucket sort — same kept set, one buffer.
    let mut write = 0usize;
    let mut current_bucket = u32::MAX;
    let mut count = 0usize;
    for read in 0..peaks.len() {
        let bucket = second_of(peaks[read].t_frame, frames_per_sec);
        if bucket != current_bucket {
            current_bucket = bucket;
            count = 0;
        }
        if count < target {
            if write != read {
                peaks[write] = peaks[read];
            }
            write += 1;
            count += 1;
        }
    }
    peaks.truncate(write);
    peaks
}

/// 2-D rolling max by rows, then by columns: the reference the tests compare
/// the incremental detector with.
#[cfg(test)]
fn rolling_max_2d(
    input: &[f32],
    n_rows: usize,
    n_cols: usize,
    kt: usize,
    kf: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(input.len(), n_rows * n_cols);
    debug_assert_eq!(output.len(), n_rows * n_cols);

    let mut temp = vec![0.0_f32; n_rows * n_cols];
    let mut dq: VecDeque<usize> = VecDeque::new();
    for r in 0..n_rows {
        let row_in = &input[r * n_cols..(r + 1) * n_cols];
        let row_out = &mut temp[r * n_cols..(r + 1) * n_cols];
        rolling_max_1d(row_in, kf, row_out, &mut dq);
    }

    let mut col_in = vec![0.0_f32; n_rows];
    let mut col_out = vec![0.0_f32; n_rows];
    for c in 0..n_cols {
        for r in 0..n_rows {
            col_in[r] = temp[r * n_cols + c];
        }
        rolling_max_1d(&col_in, kt, &mut col_out, &mut dq);
        for r in 0..n_rows {
            output[r * n_cols + c] = col_out[r];
        }
    }
}

/// Lemire monotonic-deque sliding max with a half-window of `k`.
///
/// `output[i] = max(input[max(0, i-k) ..= min(n-1, i+k)])` for each `i`.
/// Total work is amortised O(n) — every index is pushed and popped at
/// most once.
///
/// The reference for the vectorised [`hmax_row`].
#[cfg(test)]
fn rolling_max_1d(input: &[f32], k: usize, output: &mut [f32], dq: &mut VecDeque<usize>) {
    let n = input.len();
    debug_assert_eq!(output.len(), n);
    if n == 0 {
        return;
    }

    // Pooled scratch: cleared (capacity retained) so the hot path does
    // not allocate after warmup.
    dq.clear();

    // Forward pass: as we add input[j], settle output[j - k] when j >= k.
    for j in 0..n {
        while let Some(&back) = dq.back() {
            // Evict the back while the new value is at least as large
            // under `f32::max` semantics — identical to `<=` for finite
            // inputs, but a NaN never wins (plain `<=` is false for every
            // NaN comparison, which let a NaN reach the front and be
            // returned).
            if f32::max(input[back], input[j]) == input[j] {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(j);

        if j >= k {
            let i = j - k;
            let lower = i.saturating_sub(k);
            while let Some(&front) = dq.front() {
                if front < lower {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&front) = dq.front() {
                output[i] = input[front];
            }
        }
    }

    // Tail pass: positions that didn't settle in the forward loop because
    // `j + k` would have exceeded the input length.
    let start = n.saturating_sub(k);
    for (i, slot) in output.iter_mut().enumerate().skip(start) {
        let lower = i.saturating_sub(k);
        while let Some(&front) = dq.front() {
            if front < lower {
                dq.pop_front();
            } else {
                break;
            }
        }
        if let Some(&front) = dq.front() {
            *slot = input[front];
        }
    }
}

/// Incremental 2-D rolling-max for streaming peak detection.
///
/// Computes the horizontal rolling-max once per row and streams it through
/// a van Herk / Gil-Werman vertical max, so the 2-D max for each ripe row
/// costs a few vector passes over `n_bins` regardless of the window size.
/// All state is allocated at construction; `push_row` and `flush` never
/// allocate.
///
/// Useful as a building block for any pipeline that needs to pick peaks
/// from a streaming spectrogram (tempo, onset, beat tracking, etc.).
/// Construct with [`IncrementalPeakDetector::new`], feed each new
/// spectrogram row into [`push_row`](IncrementalPeakDetector::push_row),
/// and consume the per-ripe-row 2-D max from `out_max`.
pub struct IncrementalPeakDetector {
    kt: usize,
    kf: usize,
    n_bins: usize,
    // Number of rows pushed so far. Overflows after 2^32 rows (a debug
    // panic, a wrap in release); long-running streams call `reset()`.
    n_pushed: u32,
    // Absolute index of the last row whose 2-D max was emitted, via
    // either `push_row` or `flush`. Rows at or below it are never
    // re-emitted — this is what makes `flush` idempotent and
    // `push`-after-`flush` duplicate-free. -1 = nothing emitted yet.
    last_emitted: i64,
    // Streaming vertical max over the horizontal-max rows.
    vert: VertMax,
    // NaN-padded horizontal scratch (`n_bins + 2·kf`).
    hpad: Vec<f32>,
}

impl core::fmt::Debug for IncrementalPeakDetector {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IncrementalPeakDetector")
            .field("kt", &self.kt)
            .field("kf", &self.kf)
            .field("n_bins", &self.n_bins)
            .field("n_pushed", &self.n_pushed)
            .finish_non_exhaustive()
    }
}

impl IncrementalPeakDetector {
    /// Build a detector for a spectrogram of width `n_bins` and a
    /// `(2·kt+1) × (2·kf+1)` neighbourhood. Allocates all internal
    /// state up front so `push_row` performs zero allocations on the
    /// hot path: `(2·kt + 1) · n_bins` values and a few rows more.
    #[must_use]
    pub fn new(kt: usize, kf: usize, n_bins: usize) -> Self {
        // A wider neighbourhood holds no other bins.
        let kf = kf.min(n_bins.saturating_sub(1));
        let mut vert = VertMax::default();
        vert.reset(2 * kt + 1, n_bins);
        Self {
            kt,
            kf,
            n_bins,
            n_pushed: 0,
            last_emitted: -1,
            vert,
            hpad: alloc::vec![0.0_f32; n_bins + 2 * kf],
        }
    }

    /// Push a new spectrogram row. Returns `Some(abs_ripe_frame)` when the
    /// center row of the vertical window becomes ripe, writing its 2-D
    /// rolling-max into `out_max`. Returns `None` while filling the initial
    /// window.
    ///
    /// # Panics
    ///
    /// Panics if `row` or `out_max` does not hold `n_bins` values.
    pub fn push_row(&mut self, row: &[f32], out_max: &mut [f32]) -> Option<u32> {
        assert_eq!(row.len(), self.n_bins, "row length mismatch");
        assert_eq!(out_max.len(), self.n_bins, "out_max length mismatch");

        let abs = self.n_pushed;
        self.n_pushed += 1;

        // 1. Horizontal rolling-max of the new row, written straight into
        //    the vertical engine's slot for this row.
        let nan_free = hmax_row(row, self.kf, &mut self.hpad, self.vert.next_slot());

        // 2. A row is ripe once its forward context (`kt` rows) has been
        //    pushed; skip rows an earlier `flush` already emitted —
        //    re-emitting would duplicate peaks downstream.
        let kt = self.kt as u32;
        let ripe_abs = abs
            .checked_sub(kt)
            .filter(|&r| r as i64 > self.last_emitted);

        // 3. Commit to the vertical engine. For a ripe row the window
        //    [ripe_abs - kt, ripe_abs + kt] = [abs - 2·kt, abs] (clamped at
        //    the stream start) is exactly the window ending at `abs`.
        match ripe_abs {
            Some(ripe_abs) => {
                self.vert.commit(nan_free, Some(out_max));
                self.last_emitted = ripe_abs as i64;
                Some(ripe_abs)
            }
            None => {
                self.vert.commit(nan_free, None);
                None
            }
        }
    }

    /// Flush remaining rows that haven't become ripe during normal push.
    /// These are the tail rows whose forward context extends past end-of-stream.
    /// Calls `emit_fn(abs_frame, max_slice)` for each.
    ///
    /// Idempotent: rows already emitted (by earlier `push_row` calls or a
    /// prior `flush`) are never emitted again. A second `flush` with no
    /// intervening `push_row` calls emits nothing.
    ///
    /// # Panics
    ///
    /// Panics if there is a row to emit and `out_max` does not hold `n_bins`
    /// values.
    pub fn flush(&mut self, out_max: &mut [f32], mut emit_fn: impl FnMut(u32, &[f32])) {
        if self.n_pushed == 0 {
            return;
        }
        // The last ripe frame emitted by push was at abs = n_pushed - 1 - kt
        // (if n_pushed > kt). The remaining un-emitted frames are
        // [last_ripe + 1, n_pushed - 1], i.e. the last `min(kt, n_pushed-1)` frames.
        // But if n_pushed <= kt, then NO frames were emitted by push at all,
        // so we need to emit all of [0, n_pushed-1]. Rows at or below
        // `last_emitted` were already drained by a prior flush and are
        // skipped (idempotency / push-after-flush correctness).
        let first_flush = self
            .n_pushed
            .saturating_sub(self.kt as u32)
            .max((self.last_emitted + 1).max(0) as u32);
        let last_flush = self.n_pushed - 1;

        // After this drain every row [0, n_pushed-1] has been emitted
        // (earlier rows via push_row, the tail via flush), so advance the
        // cursor unconditionally — even when the range below is empty.
        self.last_emitted = self.n_pushed as i64 - 1;

        // Tail windows are right-clamped at the last pushed row:
        //   window = [ripe_abs.saturating_sub(kt), n_pushed - 1]
        // (ripe_abs + kt >= n_pushed - 1 for every flush frame). They are
        // read without mutating the engine, so a later `push_row`
        // continues the same stream.
        for ripe_abs in first_flush..=last_flush {
            let start = ripe_abs.saturating_sub(self.kt as u32) as usize;
            self.vert.max_since(start, out_max);
            emit_fn(ripe_abs, out_max);
        }
    }

    /// Reset all internal state. The detector behaves as if freshly
    /// constructed: no rows pushed, no ripe frames emitted. Call between
    /// independent input streams sharing one detector instance so stale
    /// data from a previous stream doesn't bleed into the first emitted
    /// row.
    pub fn reset(&mut self) {
        self.n_pushed = 0;
        self.last_emitted = -1;
        self.vert.reset(2 * self.kt + 1, self.n_bins);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_max_1d(input: &[f32], k: usize) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|i| {
                let lo = i.saturating_sub(k);
                let hi = (i + k).min(n - 1);
                input[lo..=hi]
                    .iter()
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .collect()
    }

    #[test]
    fn rolling_max_1d_matches_naive() {
        let inputs: &[&[f32]] = &[
            &[1.0, 2.0, 3.0, 2.0, 1.0],
            &[5.0, 1.0, 2.0, 4.0, 3.0],
            &[3.0, 3.0, 3.0, 3.0],
            &[1.0],
            &[],
        ];
        let mut dq: VecDeque<usize> = VecDeque::new();
        for &input in inputs {
            for k in 0..=4 {
                let mut got = vec![0.0; input.len()];
                rolling_max_1d(input, k, &mut got, &mut dq);
                let want = naive_max_1d(input, k);
                assert_eq!(got, want, "input={input:?}, k={k}");
            }
        }
    }

    #[test]
    fn rolling_max_1d_matches_naive_on_random_lengths() {
        let mut x: u32 = 0x31FA0;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut dq: VecDeque<usize> = VecDeque::new();
        for _ in 0..200 {
            let n = (next() % 2500 + 1) as usize;
            let input: Vec<f32> = (0..n).map(|_| (next() % 1000) as f32 / 10.0).collect();
            let mut got = vec![0.0; n];
            rolling_max_1d(&input, 15, &mut got, &mut dq);
            assert_eq!(got, naive_max_1d(&input, 15), "random n={n}");
        }
    }

    /// Plain `<=` eviction let a NaN reach the front of the deque and be
    /// returned.
    #[test]
    fn nan_never_wins_in_the_rolling_max() {
        let mut input = vec![1.0_f32; 64];
        input[32] = f32::NAN;
        let mut dq: VecDeque<usize> = VecDeque::new();
        for k in [1, 14, 15] {
            let mut got = vec![0.0; input.len()];
            rolling_max_1d(&input, k, &mut got, &mut dq);
            assert_eq!(got, vec![1.0; input.len()], "k={k}");
        }
    }

    #[test]
    fn single_peak_in_flat_zero_field() {
        let n_frames = 16;
        let n_bins = 16;
        let mut spec = vec![0.0_f32; n_frames * n_bins];
        spec[5 * n_bins + 7] = 0.9;

        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 2,
            neighborhood_f: 2,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: Some(0.1),
            target_per_sec: 0,
        });
        let peaks = picker.pick(&spec, n_frames, n_bins, 100.0);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].t_frame, 5);
        assert_eq!(peaks[0].f_bin, 7);
        assert!((peaks[0].mag - 0.9).abs() < 1e-6);
    }

    #[test]
    fn min_magnitude_filters_low_energy() {
        let mut spec = vec![0.0_f32; 64];
        spec[10] = 0.05; // below floor
        spec[20] = 0.5; // above
        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 1,
            neighborhood_f: 1,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: Some(0.1),
            target_per_sec: 0,
        });
        let peaks = picker.pick(&spec, 8, 8, 100.0);
        assert_eq!(peaks.len(), 1);
    }

    #[test]
    fn output_is_sorted_by_t_then_f() {
        // 4 isolated peaks in a 32x16 grid.
        let n_frames = 32;
        let n_bins = 16;
        let mut spec = vec![0.0_f32; n_frames * n_bins];
        spec[10 * n_bins + 8] = 1.0;
        spec[5 * n_bins + 12] = 0.7;
        spec[20 * n_bins + 4] = 0.5;
        spec[5 * n_bins + 2] = 0.4;

        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 1,
            neighborhood_f: 1,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: Some(0.1),
            target_per_sec: 0,
        });
        let peaks = picker.pick(&spec, n_frames, n_bins, 100.0);
        assert_eq!(peaks.len(), 4);
        for w in peaks.windows(2) {
            assert!((w[0].t_frame, w[0].f_bin) <= (w[1].t_frame, w[1].f_bin));
        }
    }

    #[test]
    fn adaptive_per_second_caps_count() {
        // 10 well-separated peaks at frames 5, 10, …, 50 (column 4),
        // magnitudes 1..=10. neighborhood_t=2 keeps them all alive as
        // local maxima.
        let n_frames = 100;
        let n_bins = 8;
        let mut spec = vec![0.0_f32; n_frames * n_bins];
        for (i, t) in (5..=50).step_by(5).enumerate() {
            spec[t * n_bins + 4] = (i as f32) + 1.0;
        }

        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 2,
            neighborhood_f: 2,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: Some(0.1),
            target_per_sec: 3,
        });

        // frames_per_sec=1.0 → bucket = t_frame, so every peak gets its own
        // bucket and the cap has no effect.
        let peaks_loose = picker.pick(&spec, n_frames, n_bins, 1.0);
        assert_eq!(peaks_loose.len(), 10);

        // frames_per_sec=100.0 → bucket = t/100 = 0 for all peaks (t≤50),
        // so all 10 fight over a single bucket and we keep the top 3.
        let peaks_tight = picker.pick(&spec, n_frames, n_bins, 100.0);
        assert_eq!(peaks_tight.len(), 3);
        let mut mags: Vec<f32> = peaks_tight.iter().map(|p| p.mag).collect();
        mags.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(mags, vec![8.0, 9.0, 10.0]);
    }

    #[test]
    fn adaptive_per_second_breaks_exact_mag_ties_by_position() {
        // All peaks share one bucket and the SAME magnitude, exceeding the
        // cap. The `(t_frame, f_bin)` tiebreak must make selection a total
        // order so the kept set is deterministic — and identical to what
        // `StreamCore::finalize_bucket` keeps. Without the tiebreak,
        // `sort_unstable` could retain a different subset.
        let peaks: Vec<Peak> = (0..6)
            .map(|f| Peak {
                t_frame: 1,
                f_bin: f,
                f_frac: 0,
                t_frac: 0,
                mag: 5.0, // exact tie
            })
            .collect();

        let kept = adaptive_per_second(peaks, 100.0, 3);
        let mut got: Vec<u16> = kept.iter().map(|p| p.f_bin).collect();
        got.sort_unstable();
        // Lowest-position peaks win the tie (mag desc, then (t, f) asc).
        assert_eq!(got, vec![0, 1, 2]);
    }

    #[test]
    fn empty_input_returns_empty() {
        let mut picker = PeakPicker::new(PeakPickerConfig::default());
        assert!(picker.pick(&[], 0, 0, 62.5).is_empty());
    }

    #[test]
    fn plateaus_emit_every_equal_cell_as_a_local_max() {
        // A 3×3 plateau of value 1.0 surrounded by zeros. Every cell in
        // the plateau is `>=` the rolling max within its neighbourhood,
        // so all 9 are picked.
        let n_frames = 9;
        let n_bins = 9;
        let mut spec = vec![0.0_f32; n_frames * n_bins];
        for t in 3..6 {
            for f in 3..6 {
                spec[t * n_bins + f] = 1.0;
            }
        }
        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 1,
            neighborhood_f: 1,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: Some(0.1),
            target_per_sec: 0,
        });
        let peaks = picker.pick(&spec, n_frames, n_bins, 100.0);
        assert_eq!(peaks.len(), 9);
    }

    #[test]
    fn boundary_peak_at_corner_is_picked() {
        let mut spec = vec![0.0_f32; 16 * 16];
        spec[0] = 1.0;
        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 3,
            neighborhood_f: 3,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: Some(0.1),
            target_per_sec: 0,
        });
        let peaks = picker.pick(&spec, 16, 16, 100.0);
        assert!(peaks.iter().any(|p| (p.t_frame, p.f_bin) == (0, 0)));
    }

    #[test]
    fn the_default_config_is_the_documented_one() {
        let cfg = PeakPickerConfig::default();
        assert_eq!((cfg.neighborhood_t, cfg.neighborhood_f), (7, 7));
        assert_eq!(cfg.min_magnitude_db, -50.0);
        assert_eq!(cfg.min_magnitude_linear, None);
        assert_eq!(cfg.target_per_sec, 30);
    }

    fn all_peaks(neighborhood_t: usize, neighborhood_f: usize) -> PeakPicker {
        PeakPicker::new(PeakPickerConfig {
            neighborhood_t,
            neighborhood_f,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: None,
            target_per_sec: 0,
        })
    }

    /// Sizes past the spectrogram used to overflow, or to take memory for rows
    /// and bins that are not there.
    #[test]
    fn a_neighbourhood_larger_than_the_spectrogram_is_all_of_it() {
        let mut x = 7_u32;
        let spec: Vec<f32> = (0..20 * 16)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as f32
            })
            .collect();
        for (t, f) in [(3, usize::MAX), (usize::MAX, 3), (usize::MAX, usize::MAX)] {
            let want = all_peaks(t.min(19), f.min(15)).pick(&spec, 20, 16, 50.0);
            assert!(!want.is_empty());
            for half in [1, 2, 3] {
                let (t, f) = (t.div_ceil(half).max(3), f.div_ceil(half).max(3));
                let (t, f) = (if t < 9 { 3 } else { t }, if f < 9 { 3 } else { f });
                assert_eq!(all_peaks(t, f).pick(&spec, 20, 16, 50.0), want);
            }
        }
        assert_eq!(
            all_peaks(usize::MAX, usize::MAX)
                .pick(&[1.0], 1, 1, 50.0)
                .len(),
            1
        );

        let mut wide = IncrementalPeakDetector::new(1, usize::MAX, 4);
        let mut max = [0.0; 4];
        assert_eq!(wide.push_row(&[1.0, 4.0, 2.0, 3.0], &mut max), None);
        assert_eq!(wide.push_row(&[0.0; 4], &mut max), Some(0));
        assert_eq!(max, [4.0; 4]);
    }

    #[test]
    #[should_panic(expected = "exceeds u16 range")]
    fn a_bin_index_that_does_not_fit_a_peak_panics() {
        all_peaks(1, 1).pick(&vec![0.0; 65_537], 1, 65_537, 50.0);
    }

    #[test]
    fn the_last_bin_that_fits_a_peak_is_reported() {
        let mut spec = vec![0.0; 65_536];
        spec[65_535] = 1.0;
        let peaks = all_peaks(1, 65_535).pick(&spec, 1, 65_536, 50.0);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].f_bin, 65_535);
    }

    #[test]
    fn a_nan_floor_lets_no_peak_through() {
        let mut picker = all_peaks(1, 1);
        picker.cfg.min_magnitude_linear = Some(f32::NAN);
        assert!(picker.pick(&[0.0, 1.0, 0.0], 1, 3, 50.0).is_empty());
    }

    /// On ARM the larger of a number and a signalling NaN is a NaN, which then
    /// beat nothing.
    #[test]
    fn a_signalling_nan_hides_no_louder_cell() {
        let nan = f32::from_bits(0x7FA0_0001);
        let mut row = vec![0.0; 24];
        row[..3].copy_from_slice(&[5.0, nan, 3.0]);
        let mut picker = all_peaks(0, 2);
        picker.cfg.min_magnitude_db = 0.5;
        let peaks = picker.pick(&row, 1, 24, 50.0);
        let found: Vec<(u16, f32)> = peaks.iter().map(|p| (p.f_bin, p.mag)).collect();
        assert_eq!(found, [(0, 5.0)]);

        for kf in [0, 2] {
            let mut detector = IncrementalPeakDetector::new(1, kf, 24);
            let mut max = vec![0.0; 24];
            detector.push_row(&row, &mut max);
            detector.push_row(&[0.0; 24], &mut max);
            assert_eq!(max[0], 5.0);
            assert_eq!(max[2], if kf == 0 { 3.0 } else { 5.0 });
            assert!(!max[1].is_nan());
        }
    }

    #[test]
    fn second_of_is_exact_for_every_frame() {
        let mut t = 0_u32;
        while let Some(next) = t.checked_add(1 + t / 50_000) {
            for t in [t, t / 125 * 125, (t / 125 * 125).saturating_sub(1)] {
                assert_eq!(u64::from(second_of(t, 62.5)), u64::from(t) * 2 / 125, "{t}");
            }
            t = next;
        }
        assert_eq!(second_of(u32::MAX, 62.5), 68_719_476);
    }

    #[test]
    fn rolling_max_2d_matches_naive_brute_force() {
        // 8×8 input with deterministic xorshift values; verify against
        // the obvious O(N·M·K²) reference.
        let n_rows = 8;
        let n_cols = 8;
        let mut input = vec![0.0_f32; n_rows * n_cols];
        let mut x: u32 = 1;
        for v in input.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (x % 100) as f32;
        }

        let kt = 2;
        let kf = 2;
        let mut got = vec![0.0_f32; input.len()];
        rolling_max_2d(&input, n_rows, n_cols, kt, kf, &mut got);

        for r in 0..n_rows {
            for c in 0..n_cols {
                let r_lo = r.saturating_sub(kt);
                let r_hi = (r + kt).min(n_rows - 1);
                let c_lo = c.saturating_sub(kf);
                let c_hi = (c + kf).min(n_cols - 1);
                let mut want = f32::NEG_INFINITY;
                for rr in r_lo..=r_hi {
                    for cc in c_lo..=c_hi {
                        want = want.max(input[rr * n_cols + cc]);
                    }
                }
                assert_eq!(got[r * n_cols + c], want, "cell ({r}, {c})");
            }
        }
    }

    #[test]
    fn incremental_matches_rolling_max_2d() {
        let n_rows = 12;
        let n_cols = 10;
        let mut input = vec![0.0_f32; n_rows * n_cols];
        let mut x: u32 = 42;
        for v in input.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (x % 200) as f32;
        }

        for kt in [1, 2, 3, 5] {
            for kf in [1, 2, 3] {
                let mut reference = vec![0.0_f32; n_rows * n_cols];
                rolling_max_2d(&input, n_rows, n_cols, kt, kf, &mut reference);

                let mut det = IncrementalPeakDetector::new(kt, kf, n_cols);
                let mut out_max = vec![0.0_f32; n_cols];
                let mut got_rows: Vec<(u32, Vec<f32>)> = Vec::new();

                for r in 0..n_rows {
                    let row = &input[r * n_cols..(r + 1) * n_cols];
                    if let Some(ripe_abs) = det.push_row(row, &mut out_max) {
                        got_rows.push((ripe_abs, out_max.clone()));
                    }
                }
                det.flush(&mut out_max, |abs, max_row| {
                    got_rows.push((abs, max_row.to_vec()));
                });

                assert_eq!(
                    got_rows.len(),
                    n_rows,
                    "kt={kt}, kf={kf}: expected {n_rows} output rows, got {}",
                    got_rows.len()
                );

                for (abs, row_max) in &got_rows {
                    let r = *abs as usize;
                    let ref_row = &reference[r * n_cols..(r + 1) * n_cols];
                    assert_eq!(
                        row_max.as_slice(),
                        ref_row,
                        "kt={kt}, kf={kf}, row={r} mismatch"
                    );
                }
            }
        }
    }

    // Direct unit tests for `IncrementalPeakDetector`.
    //
    // These pin the contract of the post-226e0f2 failable reads in
    // `push_row` and `flush`. The reads are guarded by `if let Some`,
    // so a future bug that leaves a read site unwritten would
    // silently leave `out_max` at 0.0 (the pre-zeroed default) instead
    // of panicking. The tests below exercise the invariant directly:
    // the detector's per-row output must equal the brute-force 2-D
    // rolling max for every (kt, kf, n_bins) combination, and the
    // stream of ripe rows must be contiguous (kt, kt+1, …, n_pushed-1)
    // with no duplicates between `push_row` and `flush`.

    #[test]
    fn incremental_returns_none_until_window_fills_then_some() {
        // For kt=2, the first 2 pushes return None (vertical window not
        // full), the 3rd push emits the first ripe row (abs=0), the 4th
        // emits abs=1, and so on.
        let kt = 2;
        let mut det = IncrementalPeakDetector::new(kt, 1, 4);
        let mut out_max = vec![0.0_f32; 4];
        let row = vec![1.0_f32; 4];

        assert!(det.push_row(&row, &mut out_max).is_none());
        assert!(det.push_row(&row, &mut out_max).is_none());
        for expected_ripe in 0u32..5 {
            let ripe = det
                .push_row(&row, &mut out_max)
                .expect("ripe row should be available after kt pushes");
            assert_eq!(ripe, expected_ripe);
        }
    }

    #[test]
    fn incremental_matches_naive_for_random_input() {
        // Random spectrogram, single (kt, kf) config: every per-row
        // output (push and flush) must equal the brute-force 2-D max.
        // This is the focused regression for the 226e0f2 refactor: if
        // the `if let Some(&(_, v))` branch is ever hit on a real push,
        // this test fails because the 0.0 fallback diverges from the
        // reference.
        let n_rows = 10;
        let n_cols = 6;
        let kt = 2;
        let kf = 2;

        let mut input = vec![0.0_f32; n_rows * n_cols];
        let mut x: u32 = 7;
        for v in input.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (x % 100) as f32;
        }

        let mut reference = vec![0.0_f32; n_rows * n_cols];
        rolling_max_2d(&input, n_rows, n_cols, kt, kf, &mut reference);

        let mut det = IncrementalPeakDetector::new(kt, kf, n_cols);
        let mut out_max = vec![0.0_f32; n_cols];
        let mut got: Vec<(u32, Vec<f32>)> = Vec::new();

        for r in 0..n_rows {
            let row = &input[r * n_cols..(r + 1) * n_cols];
            if let Some(ripe_abs) = det.push_row(row, &mut out_max) {
                got.push((ripe_abs, out_max.clone()));
            }
        }
        det.flush(&mut out_max, |abs, max_row| {
            got.push((abs, max_row.to_vec()));
        });

        // No duplicates between push and flush; contiguous kt..n_rows-1.
        assert_eq!(got.len(), n_rows);
        for (expected, (abs, _)) in got.iter().enumerate() {
            assert_eq!(*abs as usize, expected);
        }
        for (abs, row_max) in &got {
            let r = *abs as usize;
            let ref_row = &reference[r * n_cols..(r + 1) * n_cols];
            assert_eq!(row_max.as_slice(), ref_row, "row {r} mismatch");
        }
    }

    // ── Idempotency / push-after-flush contract ──
    //
    // `flush` must be idempotent and `push_row` after a `flush` must
    // not re-emit rows the flush already drained (the
    // `StreamingFingerprinter::flush` lifecycle contract in `fp.rs`).
    // These tests pin the `last_emitted` cursor: without it, a second
    // flush re-detects the tail rows and a push after flush re-ripens
    // them, duplicating every downstream peak/hash.

    #[test]
    fn flush_is_idempotent() {
        let kt = 2;
        let mut det = IncrementalPeakDetector::new(kt, 1, 4);
        let mut out = vec![0.0_f32; 4];
        let row = vec![1.0_f32; 4];
        for _ in 0..6 {
            let _ = det.push_row(&row, &mut out);
        }
        let mut first: Vec<u32> = Vec::new();
        det.flush(&mut out, |abs, _| first.push(abs));
        assert!(!first.is_empty());
        let mut second: Vec<u32> = Vec::new();
        det.flush(&mut out, |abs, _| second.push(abs));
        assert!(
            second.is_empty(),
            "second flush re-emitted rows {second:?} (first flush emitted {first:?})"
        );
    }

    #[test]
    fn push_after_flush_never_reemits_rows() {
        let kt = 3;
        let n_first = 5usize;
        let n_more = kt + 2;
        let mut det = IncrementalPeakDetector::new(kt, 1, 2);
        let mut out = vec![0.0_f32; 2];
        let row = vec![1.0_f32, 2.0];
        let mut emitted: Vec<u32> = Vec::new();

        for _ in 0..n_first {
            if let Some(r) = det.push_row(&row, &mut out) {
                emitted.push(r);
            }
        }
        det.flush(&mut out, |abs, _| emitted.push(abs));

        // Continue the same stream after the flush.
        for _ in 0..n_more {
            if let Some(r) = det.push_row(&row, &mut out) {
                emitted.push(r);
            }
        }
        det.flush(&mut out, |abs, _| emitted.push(abs));

        let total = n_first + n_more;
        let mut sorted = emitted.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            emitted.len(),
            "rows emitted more than once: {emitted:?}"
        );
        let want: Vec<u32> = (0..total as u32).collect();
        assert_eq!(sorted, want, "full session must cover rows 0..{total} once");
    }

    #[test]
    fn vertical_nan_never_surfaces_in_incremental_path() {
        let kt = 1;
        let kf = 0;
        let mut det = IncrementalPeakDetector::new(kt, kf, 4);
        let mut out = vec![0.0_f32; 4];
        let rows = [
            vec![1.0, 0.0, 0.0, 0.0],
            vec![f32::NAN, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        for row in rows {
            let _ = det.push_row(&row, &mut out);
        }
        let mut flushed: Vec<[f32; 4]> = Vec::new();
        det.flush(&mut out, |_, max_row| {
            let pinned = [max_row[0], max_row[1], max_row[2], max_row[3]];
            assert!(pinned.iter().all(|v| !v.is_nan()));
            flushed.push(pinned);
        });
        assert_eq!(flushed.len(), 1);
        // Row 2's vertical max: NaN in row 1 never wins over the zeros.
        assert_eq!(flushed[0], [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn vertical_all_nan_row_yields_zeros() {
        let kt = 1;
        let kf = 0;
        let mut det = IncrementalPeakDetector::new(kt, kf, 3);
        let mut out = vec![0.0_f32; 3];
        let rows = [
            vec![2.0, 2.0, 2.0],
            vec![f32::NAN, f32::NAN, f32::NAN],
            vec![1.0, 1.0, 1.0],
        ];
        for row in rows {
            let _ = det.push_row(&row, &mut out);
        }
        let mut flushed: Vec<[f32; 3]> = Vec::new();
        det.flush(&mut out, |_, max_row| {
            flushed.push([max_row[0], max_row[1], max_row[2]]);
        });
        assert_eq!(flushed.len(), 1);
        // All-NaN row 1 never wins; row 2's vertical max is row 2 itself.
        assert_eq!(flushed[0], [1.0, 1.0, 1.0]);
    }

    #[test]
    fn peak_picker_huge_target_per_sec_does_not_panic_on_one_cell() {
        let spec = vec![1.0_f32];
        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 0,
            neighborhood_f: 0,
            min_magnitude_db: f32::NEG_INFINITY,
            min_magnitude_linear: None,
            target_per_sec: usize::MAX,
        });
        // Finite fps=1 with a one-cell spectrogram: old code reserved
        // `usize::MAX` candidates; the cell-count cap must keep this O(1).
        let peaks = picker.pick(&spec, 1, 1, 1.0);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].t_frame, 0);
        assert_eq!(peaks[0].f_bin, 0);
    }

    #[test]
    fn reset_clears_emission_cursor() {
        let kt = 2;
        let mut det = IncrementalPeakDetector::new(kt, 1, 3);
        let mut out = vec![0.0_f32; 3];
        let row = vec![1.0_f32; 3];
        for _ in 0..5 {
            let _ = det.push_row(&row, &mut out);
        }
        let mut n = 0;
        det.flush(&mut out, |_, _| n += 1);
        assert!(n > 0);

        // After reset the same session must emit again (fresh stream).
        det.reset();
        let mut re_emitted = 0usize;
        for _ in 0..5 {
            if det.push_row(&row, &mut out).is_some() {
                re_emitted += 1;
            }
        }
        det.flush(&mut out, |_, _| re_emitted += 1);
        assert_eq!(re_emitted, 5, "reset must restart the emission cursor");
    }

    /// xorshift32 in `[lo, lo + span)`; every 97th value is NaN.
    fn noisy_values(seed: u32, n: usize, lo: f32, span: u32) -> Vec<f32> {
        let mut x = seed.max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                if x.is_multiple_of(97) {
                    f32::NAN
                } else {
                    lo + (x % span) as f32
                }
            })
            .collect()
    }

    /// The pre-streaming `pick`: full 2-D max via `rolling_max_2d`, then a
    /// scalar candidate scan. Kept as the oracle for the streaming picker.
    fn legacy_pick(
        cfg: &PeakPickerConfig,
        spec: &[f32],
        nf: usize,
        nb: usize,
        fps: f32,
    ) -> Vec<Peak> {
        let mut max = vec![0.0_f32; spec.len()];
        rolling_max_2d(
            spec,
            nf,
            nb,
            cfg.neighborhood_t,
            cfg.neighborhood_f,
            &mut max,
        );
        let mut out = Vec::new();
        for t in 0..nf {
            for f in 0..nb {
                let v = spec[t * nb + f];
                let above =
                    v > cfg.min_magnitude_db && cfg.min_magnitude_linear.is_none_or(|l| v > l);
                if above && v >= max[t * nb + f] {
                    out.push(Peak {
                        t_frame: t as u32,
                        f_bin: f as u16,
                        f_frac: 0,
                        t_frac: 0,
                        mag: v,
                    });
                }
            }
        }
        if cfg.target_per_sec > 0 && fps > 0.0 && !out.is_empty() {
            out = adaptive_per_second(out, fps, cfg.target_per_sec);
        }
        out.sort_unstable_by_key(|p| (p.t_frame, p.f_bin));
        out
    }

    /// `peaks` without the fractions, which the oracles do not know. (Those
    /// are tested in `peak_scan`.)
    fn whole_cells(mut peaks: Vec<Peak>) -> Vec<Peak> {
        for peak in &mut peaks {
            (peak.f_frac, peak.t_frac) = (0, 0);
        }
        peaks
    }

    /// Values drawn from a handful of levels, so exact magnitude ties and
    /// flat plateaus (every cell a candidate) are the norm, not the exception.
    fn tied_values(seed: u32, n: usize, levels: u32) -> Vec<f32> {
        let mut x = seed.max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                -40.0 + (x % levels) as f32 * 3.0
            })
            .collect()
    }

    /// The bounded per-bucket selection must equal the old "collect every
    /// candidate, then `adaptive_per_second`" result bit for bit — including
    /// plateaus, exact magnitude ties, fractional and degenerate frame rates.
    #[test]
    fn bounded_selection_equals_collect_then_cap_oracle() {
        let mut x: u32 = 0xB0B5;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let rates = [
            100.0_f32,
            62.5,
            78.125,
            10.0,
            7.3,
            1.0,
            0.3,
            1e9,
            0.0,
            -5.0,
            f32::NAN,
            f32::INFINITY,
        ];
        for case in 0..600 {
            let nf = (next() % 90 + 1) as usize;
            let nb = (next() % 40 + 1) as usize;
            let fps = rates[case % rates.len()];
            let cfg = PeakPickerConfig {
                neighborhood_t: (next() % 4) as usize,
                neighborhood_f: (next() % 4) as usize,
                min_magnitude_db: -55.0,
                min_magnitude_linear: if case % 5 == 0 { Some(-37.0) } else { None },
                target_per_sec: [1, 2, 3, 5, 30, 1000][case % 6],
            };
            // 1-3 levels => huge plateaus; 7 levels => ordinary ties.
            let spec = tied_values(next(), nf * nb, [1, 2, 3, 7][case % 4]);
            let mut picker = PeakPicker::new(cfg.clone());
            // Twice with the same picker: pass 2 must not see pass 1's bucket.
            for pass in 0..2 {
                let got = whole_cells(picker.pick(&spec, nf, nb, fps));
                let want = legacy_pick(&cfg, &spec, nf, nb, fps);
                assert_eq!(
                    got, want,
                    "case {case} pass {pass}: {nf}x{nb} fps={fps} {cfg:?}"
                );
            }
        }
    }

    /// Reusing one picker across passes with different frame rates must not
    /// leak the previous pass's open bucket into the next.
    #[test]
    fn picker_reuse_across_frame_rates_matches_fresh_picker() {
        let cfg = PeakPickerConfig {
            neighborhood_t: 1,
            neighborhood_f: 1,
            min_magnitude_db: -55.0,
            min_magnitude_linear: None,
            target_per_sec: 2,
        };
        let spec = tied_values(11, 50 * 16, 3);
        let mut reused = PeakPicker::new(cfg.clone());
        for fps in [10.0_f32, 3.0, 0.0, 25.0, 10.0] {
            let want = PeakPicker::new(cfg.clone()).pick(&spec, 50, 16, fps);
            assert_eq!(reused.pick(&spec, 50, 16, fps), want, "fps={fps}");
        }
    }

    /// A flat plateau makes every cell a candidate. The old code held all of
    /// them until the end of the pass; the picker must now hold at most one
    /// row, one bucket's worth, and the survivors of finished buckets.
    #[test]
    fn dense_plateau_keeps_only_bounded_bucket_candidates() {
        let (k, n_bins, n_frames, fps) = (3usize, 64usize, 1_000usize, 100.0_f32);
        let mut picker = PeakPicker::new(PeakPickerConfig {
            neighborhood_t: 0,
            neighborhood_f: 0,
            min_magnitude_db: 0.0,
            min_magnitude_linear: None,
            target_per_sec: k,
        });
        let row = [1.0_f32; 64];
        picker.begin(n_frames, n_bins, fps);
        for t in 0..n_frames {
            picker.scan.push(Plain, &row, 0.0, |peak| {
                picker.chosen.accept(peak);
            });
            let finished_buckets = t / 100 + 1;
            assert!(picker.chosen.peaks.len() <= finished_buckets * k, "t={t}");
            assert!(picker.chosen.bucket_heap.len() <= k, "t={t}");
        }
        picker.scan.finish(Plain, 0.0, |peak| {
            picker.chosen.accept(peak);
        });
        let peaks = picker.chosen.finish();
        assert_eq!(peaks.len(), 10 * k);
        // All magnitudes tie, so the position tie-break keeps the first K
        // cells of each second.
        for (bucket, kept) in peaks.chunks(k).enumerate() {
            assert!(kept.iter().all(|p| p.t_frame == (bucket * 100) as u32));
            assert_eq!(kept.iter().map(|p| p.f_bin).collect::<Vec<_>>(), [0, 1, 2]);
        }
        // Cross-check against the reference selection on the same input.
        let cfg = PeakPickerConfig {
            neighborhood_t: 0,
            neighborhood_f: 0,
            min_magnitude_db: 0.0,
            min_magnitude_linear: None,
            target_per_sec: k,
        };
        let spec = vec![1.0_f32; n_frames * n_bins];
        assert_eq!(peaks, legacy_pick(&cfg, &spec, n_frames, n_bins, fps));
    }

    /// Same-magnitude peaks that straddle a bucket boundary belong to their
    /// own bucket; selection must not carry over or drop across it.
    #[test]
    fn bucket_boundaries_are_respected() {
        // fps = 4 => frames 0..3 are bucket 0, 4..7 bucket 1.
        let cfg = PeakPickerConfig {
            neighborhood_t: 0,
            neighborhood_f: 0,
            min_magnitude_db: 0.0,
            min_magnitude_linear: None,
            target_per_sec: 2,
        };
        let spec = vec![1.0_f32; 8 * 5];
        let got = PeakPicker::new(cfg.clone()).pick(&spec, 8, 5, 4.0);
        assert_eq!(got, legacy_pick(&cfg, &spec, 8, 5, 4.0));
        let positions: Vec<(u32, u16)> = got.iter().map(|p| (p.t_frame, p.f_bin)).collect();
        assert_eq!(positions, [(0, 0), (0, 1), (4, 0), (4, 1)]);
    }

    #[test]
    fn hmax_row_matches_rolling_max_1d_bit_for_bit() {
        let mut dq = VecDeque::new();
        for n in [1usize, 2, 7, 8, 9, 30, 31, 32, 63, 64, 65, 513] {
            let row = noisy_values(n as u32 * 31 + 5, n, -60.0, 40);
            for k in [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 40] {
                let mut want = vec![0.0; n];
                rolling_max_1d(&row, k, &mut want, &mut dq);
                let mut pad = vec![0.0; n + 2 * k];
                let mut got = vec![0.0; n];
                hmax_row(&row, k, &mut pad, &mut got);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "n={n} k={k}");
            }
        }
    }

    /// NaN-free values that stress the max itself: both signed zeros,
    /// both infinities, and plenty of exact ties.
    fn tricky_finite_values(seed: u32, n: usize) -> Vec<f32> {
        let mut x = seed.max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                match x % 11 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f32::NEG_INFINITY,
                    3 => f32::INFINITY,
                    _ => (x % 7) as f32 - 3.0,
                }
            })
            .collect()
    }

    /// The plain-max path must be indistinguishable from the NaN-aware one
    /// on rows without NaNs — down to the sign of a zero — because which
    /// of the two runs depends only on whether a NaN has been seen.
    #[test]
    fn plain_max_path_matches_nan_aware_path_bit_for_bit() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for n in [1usize, 2, 7, 8, 9, 31, 32, 33, 64, 65, 513] {
            for k in [0usize, 1, 2, 3, 7, 8, 15, 16, 40] {
                let row = tricky_finite_values(n as u32 * 131 + k as u32, n);
                assert!(!has_nan(&row));
                let mut pad = vec![0.0; n + 2 * k];
                let (mut plain, mut aware) = (vec![0.0; n], vec![0.0; n]);
                hmax_row_with::<true>(&row, k, &mut pad, &mut plain);
                hmax_row_with::<false>(&row, k, &mut pad, &mut aware);
                assert_eq!(bits(&plain), bits(&aware), "hmax n={n} k={k}");
            }
        }

        // Vertical engine: same rows through both flavours, every output row.
        for (w, nb) in [(1usize, 9usize), (2, 8), (3, 17), (7, 33), (31, 70)] {
            let (mut plain, mut aware) = (VertMax::default(), VertMax::default());
            plain.reset(w, nb);
            aware.reset(w, nb);
            let (mut out_p, mut out_a) = (vec![0.0; nb], vec![0.0; nb]);
            for r in 0..5 * w + 3 {
                let row = tricky_finite_values((w * 1000 + r) as u32, nb);
                plain.next_slot().copy_from_slice(&row);
                aware.next_slot().copy_from_slice(&row);
                plain.commit_with::<true>(Some(&mut out_p));
                aware.commit_with::<false>(Some(&mut out_a));
                assert_eq!(bits(&out_p), bits(&out_a), "commit w={w} row {r}");
                for a in (r + 1).saturating_sub(w)..=r {
                    plain.max_since_with::<true>(a, &mut out_p);
                    aware.max_since_with::<false>(a, &mut out_a);
                    assert_eq!(bits(&out_p), bits(&out_a), "max_since w={w} [{a}, {r}]");
                }
            }
        }
    }

    #[test]
    fn has_nan_finds_a_nan_in_any_lane() {
        for n in [0usize, 1, 7, 8, 9, 16, 65] {
            let mut row = vec![1.0_f32; n];
            assert!(!has_nan(&row), "n={n}");
            for i in 0..n {
                row[i] = f32::NAN;
                assert!(has_nan(&row), "n={n} i={i}");
                row[i] = f32::INFINITY;
            }
            assert!(!has_nan(&row), "infinities are not NaN (n={n})");
        }
    }

    /// One buffer serves two blocks (see `VertMax::rows`): scratch per
    /// detector is `w + 1` rows, not `2·w + 1`.
    #[test]
    fn vertical_engine_holds_one_block_of_rows() {
        let det = IncrementalPeakDetector::new(15, 15, 513);
        assert_eq!(det.vert.rows.len(), 31 * 513);
        assert_eq!(det.vert.g.len(), 513);
    }

    #[test]
    fn streaming_pick_matches_full_spectrogram_oracle() {
        let mut x: u32 = 0x5EED;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        // One picker reused across shapes also pins scratch reuse.
        for case in 0..400 {
            let nf = (next() % 70 + 1) as usize;
            let nb = (next() % 60 + 1) as usize;
            let cfg = PeakPickerConfig {
                neighborhood_t: (next() % 18) as usize,
                neighborhood_f: (next() % 18) as usize,
                min_magnitude_db: -55.0,
                min_magnitude_linear: if case % 4 == 0 { Some(-45.0) } else { None },
                target_per_sec: [0, 2, 30][case % 3],
            };
            let spec = noisy_values(next(), nf * nb, -60.0, 30);
            let mut picker = PeakPicker::new(cfg.clone());
            for _ in 0..2 {
                let got = whole_cells(picker.pick(&spec, nf, nb, 10.0));
                assert_eq!(
                    got,
                    legacy_pick(&cfg, &spec, nf, nb, 10.0),
                    "case {case}: {nf}x{nb} {cfg:?}"
                );
            }
        }
    }

    /// Randomized sessions: pushes interleaved with flushes (push-after-
    /// flush continues the stream) and resets, NaN cells included. Every
    /// emitted row must equal the brute-force window max over the rows
    /// pushed so far, with the window right-clamped at the push cursor.
    #[test]
    fn incremental_random_sessions_match_brute_force() {
        let mut x: u32 = 0xF1A5;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for case in 0..150 {
            let kt = (next() % 9) as usize;
            let kf = (next() % 9) as usize;
            let nb = (next() % 40 + 1) as usize;
            let mut det = IncrementalPeakDetector::new(kt, kf, nb);
            let mut out = vec![0.0_f32; nb];
            let mut rows: Vec<Vec<f32>> = Vec::new();
            let mut emitted: Vec<u32> = Vec::new();
            let check = |rows: &[Vec<f32>], r: u32, got: &[f32]| {
                let r = r as usize;
                let hi = (r + kt).min(rows.len() - 1);
                for f in 0..nb {
                    let mut want = f32::NAN;
                    for row in &rows[r.saturating_sub(kt)..=hi] {
                        for &v in &row[f.saturating_sub(kf)..=(f + kf).min(nb - 1)] {
                            want = want.max(v);
                        }
                    }
                    // `==` treats ±0 as equal; NaN only for an all-NaN window.
                    assert!(
                        got[f] == want || (got[f].is_nan() && want.is_nan()),
                        "case {case} kt={kt} kf={kf} row {r} bin {f}: got {} want {want}",
                        got[f]
                    );
                }
            };
            for _ in 0..(next() % 6 + 1) {
                for _ in 0..(next() % 40) {
                    let row = noisy_values(next(), nb, -10.0, 20);
                    rows.push(row);
                    if let Some(r) = det.push_row(rows.last().unwrap(), &mut out) {
                        check(&rows, r, &out);
                        emitted.push(r);
                    }
                }
                match next() % 3 {
                    0 => {}
                    1 => det.flush(&mut out, |r, m| {
                        check(&rows, r, m);
                        emitted.push(r);
                    }),
                    _ => {
                        det.flush(&mut out, |r, m| {
                            check(&rows, r, m);
                            emitted.push(r);
                        });
                        let want: Vec<u32> = (0..rows.len() as u32).collect();
                        assert_eq!(
                            emitted, want,
                            "case {case}: every row exactly once, in order"
                        );
                        det.reset();
                        rows.clear();
                        emitted.clear();
                    }
                }
            }
        }
    }
}
