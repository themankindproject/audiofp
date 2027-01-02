//! Fingerprinter traits.
//!
//! Two traits cover the two ways `audiofp` produces fingerprints:
//!
//! - [`Fingerprinter`] — feed a whole sample buffer and its rate and get
//!   the full output. Suited to enrolment / batch jobs.
//! - [`StreamingFingerprinter`] — push samples as they arrive and receive
//!   fingerprints whenever the algorithm has enough material. Suited to
//!   live capture.
//!
//! Concrete implementations live in the algorithm modules
//! ([`classical::Wang`](crate::classical::Wang), [`classical::Panako`](crate::classical::Panako),
//! [`classical::Haitsma`](crate::classical::Haitsma)).

use alloc::vec::Vec;

use crate::{Result, SampleRate, TimestampMs};

/// Offline (whole-buffer) fingerprinter.
///
/// Implementations are stateful between calls only insofar as they may
/// cache scratch buffers — the fingerprint of `extract(a)` does not depend
/// on any previous call.
///
/// # Example
///
/// ```
/// use audiofp::{Fingerprinter, Result, SampleRate};
///
/// /// A toy fingerprinter that just sums absolute samples.
/// struct Energy;
///
/// impl Fingerprinter for Energy {
///     type Output = f32;
///     type Config = ();
///
///     fn name(&self) -> &'static str { "energy-v0" }
///     fn config(&self) -> &Self::Config { &() }
///     fn required_sample_rate(&self) -> SampleRate { SampleRate::HZ_16000 }
///     fn min_samples(&self) -> usize { 16_000 }
///     fn extract(&mut self, samples: &[f32], _rate: SampleRate) -> Result<Self::Output> {
///         Ok(samples.iter().map(|s| s.abs()).sum())
///     }
/// }
///
/// # fn main() -> Result<()> {
/// let mut fp = Energy;
/// let samples = vec![0.0_f32; 16_000];
/// assert_eq!(fp.extract(&samples, SampleRate::HZ_16000)?, 0.0);
/// # Ok(())
/// # }
/// ```
#[must_use]
pub trait Fingerprinter {
    /// The fingerprint produced by this extractor (e.g. `Vec<WangHash>`).
    type Output;

    /// Per-instance configuration this fingerprinter exposes to callers.
    type Config: Clone + Send + Sync;

    /// Stable identifier for the algorithm and version, e.g. `"wang-v1"`.
    /// Useful when persisting fingerprints alongside the producer name.
    ///
    /// **Versioning contract:** the returned string is guaranteed to be
    /// stable as long as the bytes of the produced hashes are stable.
    /// A change that alters hash bytes (algorithm tweak, parameter bump,
    /// representation change) **must** bump the version suffix
    /// (`wang-v1` → `wang-v2`, etc.) in the same release. Persisted
    /// fingerprints can then be invalidated, migrated, or rejected
    /// based on the producer name without ambiguity.
    fn name(&self) -> &'static str;

    /// Borrow the configuration this instance was built with.
    fn config(&self) -> &Self::Config;

    /// Sample rate the fingerprinter expects its input at. Resampling is
    /// the caller's responsibility.
    fn required_sample_rate(&self) -> SampleRate;

    /// Minimum buffer length, in samples, required to extract anything.
    /// Calls with shorter inputs return [`AfpError::AudioTooShort`].
    ///
    /// [`AfpError::AudioTooShort`]: crate::AfpError::AudioTooShort
    fn min_samples(&self) -> usize;

    /// Compute the fingerprint of `samples` (mono PCM in `[-1.0, 1.0]`)
    /// captured at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`AfpError::AudioTooShort`] when `samples.len()` is below
    /// [`min_samples`](Self::min_samples), [`AfpError::UnsupportedSampleRate`]
    /// when `rate` is not [`required_sample_rate`](Self::required_sample_rate),
    /// [`AfpError::NonFiniteSample`] when the input contains NaN or ±Inf, and
    /// [`AfpError::SampleOutOfRange`] when a magnitude is above 1e16 (full
    /// scale is 1.0).
    /// Implementations may also return [`AfpError::InputTooLarge`] when a
    /// configured cap is exceeded.
    ///
    /// [`AfpError::AudioTooShort`]: crate::AfpError::AudioTooShort
    /// [`AfpError::UnsupportedSampleRate`]: crate::AfpError::UnsupportedSampleRate
    /// [`AfpError::NonFiniteSample`]: crate::AfpError::NonFiniteSample
    /// [`AfpError::SampleOutOfRange`]: crate::AfpError::SampleOutOfRange
    /// [`AfpError::InputTooLarge`]: crate::AfpError::InputTooLarge
    fn extract(&mut self, samples: &[f32], rate: SampleRate) -> Result<Self::Output>;
}

/// Streaming fingerprinter that emits zero-or-more frames per push.
///
/// Implementations must be **non-blocking** and **bounded-allocation**:
/// any buffers needed for sustained operation are allocated at construction,
/// not inside [`StreamingFingerprinter::push`]. This makes them suitable
/// for invocation from realtime audio callbacks (see
/// [`ZeroAllocStreaming`]).
///
/// # Example
///
/// ```
/// use audiofp::{StreamingFingerprinter, TimestampMs};
///
/// struct EveryThird { count: usize }
///
/// impl StreamingFingerprinter for EveryThird {
///     type Frame = u32;
///     fn push(&mut self, samples: &[f32]) -> audiofp::Result<Vec<(TimestampMs, u32)>> {
///         let mut out = Vec::new();
///         for s in samples {
///             self.count += 1;
///             if self.count % 3 == 0 {
///                 out.push((TimestampMs(self.count as u64), s.to_bits()));
///             }
///         }
///         Ok(out)
///     }
///     fn flush(&mut self) -> audiofp::Result<Vec<(TimestampMs, u32)>> { Ok(Vec::new()) }
///     fn latency_ms(&self) -> u32 { 0 }
/// }
///
/// # fn main() -> audiofp::Result<()> {
/// let mut fp = EveryThird { count: 0 };
/// assert_eq!(fp.push(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0])?.len(), 2);
/// # Ok(())
/// # }
/// ```
#[must_use]
pub trait StreamingFingerprinter {
    /// One unit of fingerprint material the stream emits.
    type Frame;

    /// Sample rate, in hertz, the stream expects its input at.
    ///
    /// Callers **must** feed samples at this rate — the streaming API
    /// accepts raw `&[f32]` with no embedded rate tag, so there is no
    /// runtime check. Feeding the wrong rate produces garbage hashes
    /// silently.
    ///
    /// The default implementation returns `0` (unspecified). All built-in
    /// streaming fingerprinters override this with their actual rate.
    fn required_sample_rate(&self) -> u32 {
        0
    }

    /// Feed PCM samples and return any fingerprints that became available
    /// during this push.
    ///
    /// Must not block and must not allocate beyond the per-instance
    /// budget set at construction. Returns `Err` if the stream cannot
    /// process the samples.
    ///
    /// # Edge cases
    ///
    /// - **Empty slice** (`&[]`): returns `Ok(vec![])` immediately (no-op).
    /// - **Partial frames**: internally buffered until enough samples
    ///   accumulate for the next STFT frame.
    ///
    /// # Errors
    ///
    /// The in-crate implementations never fail on valid input.
    /// A configured `max_push_samples` cap truncates the chunk rather than
    /// failing. Samples that are not finite, or above 1e16 in magnitude, are
    /// sanitized to `0.0`; use
    /// [`push_strict`](Self::push_strict) to reject them.
    fn push(&mut self, samples: &[f32]) -> Result<Vec<(TimestampMs, Self::Frame)>>;

    /// Drain any pending fingerprint material at end-of-stream.
    ///
    /// # Lifecycle
    ///
    /// - **Idempotent:** calling `flush` again after all material has been
    ///   drained returns an empty `Vec` (no error, no panic).
    /// - **Push after flush:** calling [`push`](Self::push) after `flush`
    ///   is valid and appends to the stream — the fingerprinter does not
    ///   enter a "finished" state. Call `reset()` on the concrete type
    ///   to start a fresh stream.
    ///
    /// # Not everything offline extraction finds
    ///
    /// [`StreamingWang`](crate::StreamingWang) and
    /// [`StreamingPanako`](crate::StreamingPanako) lose hashes here when the
    /// stream does not end on a whole second: up to a quarter of a short clip.
    /// End such a stream with [`flush_complete`](Self::flush_complete) unless
    /// its output must equal that of earlier releases.
    ///
    /// # Errors
    ///
    /// Same as [`push`](Self::push): the in-crate implementations never fail.
    fn flush(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>>;

    /// Conservative upper bound on emission latency: from the time a
    /// sample enters [`push`] to the time the fingerprint covering it
    /// is returned.
    ///
    /// [`push`]: StreamingFingerprinter::push
    fn latency_ms(&self) -> u32;

    /// Feed PCM samples and invoke `callback` for each fingerprint frame
    /// that became available during this push.
    ///
    /// Zero-allocation variant: the callback receives `(TimestampMs, &Frame)`
    /// by reference, avoiding the `Vec` allocation of [`push`]. Returns the
    /// number of frames emitted.
    ///
    /// **The default implementation is *not* zero-allocation.** It calls
    /// [`push`] (which builds a `Vec`) and iterates the result, so it
    /// inherits the same per-call allocation. Implementors wanting a
    /// genuine zero-allocation hot path must override this method.
    ///
    /// [`push`]: StreamingFingerprinter::push
    ///
    /// # Errors
    ///
    /// Same as [`push`](Self::push).
    fn push_with<F>(&mut self, samples: &[f32], mut callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        let frames = self.push(samples)?;
        let n = frames.len();
        for (t, frame) in frames {
            callback(t, &frame);
        }
        Ok(n)
    }

    /// Drain any pending fingerprint material at end-of-stream, invoking
    /// `callback` for each frame.
    ///
    /// Zero-allocation variant of [`flush`]. Returns the number of frames
    /// emitted.
    ///
    /// **The default implementation is *not* zero-allocation.** It calls
    /// [`flush`] and iterates the result, so it inherits the same per-call
    /// allocation. Implementors wanting a genuine zero-allocation hot
    /// path must override this method.
    ///
    /// [`flush`]: StreamingFingerprinter::flush
    ///
    /// # Errors
    ///
    /// Same as [`flush`](Self::flush).
    fn flush_with<F>(&mut self, mut callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        let frames = self.flush()?;
        let n = frames.len();
        for (t, frame) in frames {
            callback(t, &frame);
        }
        Ok(n)
    }

    /// Drain any pending fingerprint material at end-of-stream, so that the
    /// stream has emitted all that the offline extractor finds in the same
    /// audio. Otherwise like [`flush`](Self::flush), which the default
    /// implementation calls: right for every stream whose `flush` is complete.
    ///
    /// # Errors
    ///
    /// Same as [`flush`](Self::flush).
    fn flush_complete(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        self.flush()
    }

    /// [`flush_complete`](Self::flush_complete), invoking `callback` for each
    /// frame like [`flush_with`](Self::flush_with), which the default
    /// implementation calls. An implementation that overrides one of the two
    /// must override both.
    ///
    /// # Errors
    ///
    /// Same as [`flush`](Self::flush).
    fn flush_complete_with<F>(&mut self, callback: F) -> Result<usize>
    where
        F: FnMut(TimestampMs, &Self::Frame),
    {
        self.flush_with(callback)
    }

    /// Like [`push`](Self::push), but fail fast on samples that `push` would
    /// replace with `0.0`.
    ///
    /// Streaming `push` replaces NaN, ±Inf and magnitudes above 1e16 with
    /// `0.0` (infallible realtime path), while offline `extract` rejects the
    /// same input. This defaulted method closes that gap for callers who want
    /// offline-grade validation on a stream: it pre-scans with the same check
    /// offline uses and returns the same error (index relative to `samples`)
    /// before delegating to [`push`](Self::push).
    ///
    /// The hot path (`push` itself) is untouched. Existing and future impls
    /// get it free — no override needed.
    ///
    /// # Errors
    ///
    /// [`AfpError::NonFiniteSample`](crate::AfpError::NonFiniteSample) when any
    /// sample is NaN or ±Inf,
    /// [`AfpError::SampleOutOfRange`](crate::AfpError::SampleOutOfRange) when
    /// one is above 1e16 in magnitude, plus every error [`push`](Self::push)
    /// can return.
    fn push_strict(&mut self, samples: &[f32]) -> Result<Vec<(TimestampMs, Self::Frame)>> {
        crate::pcm::check_samples(samples)?;
        self.push(samples)
    }
}

/// Marker contract for streaming fingerprinters whose `push_with` /
/// `flush_with` perform **no allocation after warmup**.
///
/// The base [`StreamingFingerprinter`] trait cannot promise this: its
/// `push_with` / `flush_with` defaults allocate exactly like `push` /
/// `flush` (they call them and iterate). This marker separates the impls
/// that overrode both methods with true zero-allocation paths — draining a
/// pre-allocated buffer through the callback — from impls that inherited
/// the allocating defaults.
///
/// Contract for implementors (in-crate and third-party):
/// - Construction may allocate (scratch buffers, spectrogram rings).
/// - The first pushes may grow buffers (`Vec` amortised growth); warm up
///   with representative chunk sizes first.
/// - After warmup, steady-state `push_with` / `flush_with` must not grow,
///   reallocate, or otherwise allocate. `push` / `flush` are exempt (they
///   return an owned `Vec` by contract).
///
/// Generic realtime code (audio callbacks, cpal/JACK shims, mic loops)
/// should bound on this trait instead of [`StreamingFingerprinter`]:
///
/// ```ignore
/// use audiofp::{StreamingFingerprinter, ZeroAllocStreaming};
///
/// fn mic_loop<S: ZeroAllocStreaming>(s: &mut S, chunks: &[Vec<f32>]) {
///     for c in chunks {
///         // Guaranteed allocation-free after warmup — safe on the audio
///         // thread. A plain `StreamingFingerprinter` bound cannot promise
///         // this (the defaults allocate per call).
///         s.push_with(c, |_, _| {}).expect("streaming push failed");
///     }
/// }
/// ```
///
/// In-crate impls: [`StreamingWang`](crate::StreamingWang),
/// [`StreamingPanako`](crate::StreamingPanako), and
/// [`StreamingHaitsma`](crate::StreamingHaitsma) (all drain a pre-allocated
/// `emitted` buffer; pinned by allocation-counting tests). Use these
/// streaming extractors when you need a whole-path zero-allocation contract.
pub trait ZeroAllocStreaming: StreamingFingerprinter {}

/// Fingerprint a batch of audio buffers in parallel using rayon.
///
/// Each item is `(tag, samples, rate)` where `tag` is an opaque label
/// passed through to the result.
///
/// `make_fingerprinter` builds one fingerprinter per unit of work rayon hands
/// to a thread, and it is reused for the items in it. `extract` must
/// therefore not depend on earlier calls, which holds for every fingerprinter
/// in this crate.
///
/// Results are returned in the same order as the input items.
///
/// # Example
///
/// ```
/// use audiofp::{fingerprint_batch_parallel, Fingerprinter, SampleRate};
///
/// struct Sum;
/// impl Fingerprinter for Sum {
///     type Output = f32;
///     type Config = ();
///     fn name(&self) -> &'static str { "sum" }
///     fn config(&self) -> &Self::Config { &() }
///     fn required_sample_rate(&self) -> SampleRate { SampleRate::HZ_8000 }
///     fn min_samples(&self) -> usize { 1 }
///     fn extract(&mut self, samples: &[f32], _rate: SampleRate) -> audiofp::Result<f32> {
///         Ok(samples.iter().sum())
///     }
/// }
///
/// let items = vec![
///     ("a".to_string(), vec![1.0, 2.0, 3.0], SampleRate::HZ_8000),
///     ("b".to_string(), vec![4.0, 5.0, 6.0], SampleRate::HZ_8000),
/// ];
/// let results = fingerprint_batch_parallel(items, || Sum);
/// assert_eq!(results.len(), 2);
/// assert_eq!(results[0].0, "a");
/// assert!(
///     (results[0].1.as_ref().expect("batch item must succeed") - 6.0).abs() < 1e-6
/// );
/// assert_eq!(results[1].0, "b");
/// assert!(
///     (results[1].1.as_ref().expect("batch item must succeed") - 15.0).abs() < 1e-6
/// );
/// ```
#[cfg(feature = "rayon")]
#[must_use]
pub fn fingerprint_batch_parallel<F, T>(
    items: Vec<(T, Vec<f32>, crate::SampleRate)>,
    make_fingerprinter: impl Fn() -> F + Sync,
) -> Vec<(T, Result<F::Output>)>
where
    F: Fingerprinter,
    F::Output: Send,
    T: Send,
{
    use rayon::prelude::*;

    items
        .into_par_iter()
        .map_init(&make_fingerprinter, |fp, (tag, samples, rate)| {
            (tag, fp.extract(&samples, rate))
        })
        .collect()
}

/// Load and fingerprint a batch in parallel, holding only the audio being
/// worked on.
///
/// [`fingerprint_batch_parallel`] takes every buffer up front, so all the
/// audio of the batch is in memory at once. Here `load` runs on the worker
/// that fingerprints the item and its samples are dropped straight after, so
/// at most one buffer per worker thread is alive. An item is whatever `load`
/// needs to find the audio, such as a path or a database key.
///
/// Results come back in the order of `items`, each with its item. An error
/// from `load` becomes that item's result and does not stop the others.
///
/// `make_fingerprinter` builds one fingerprinter per unit of work rayon hands
/// to a thread, and it is reused for the items in it. `extract` must
/// therefore not depend on earlier calls, which holds for every fingerprinter
/// in this crate.
///
/// # Example
///
/// ```
/// use audiofp::classical::Wang;
/// use audiofp::{AfpError, SampleRate, fingerprint_batch_parallel_with};
///
/// // With a codec feature this would be
/// // `|path| Ok((audiofp::io::decode_to_mono_at(path, 8_000)?, SampleRate::HZ_8000))`.
/// let load = |name: &&str| match *name {
///     "missing" => Err(AfpError::Config("no such track".into())),
///     _ => Ok((vec![0.0_f32; 8_000 * 3], SampleRate::HZ_8000)),
/// };
/// let results = fingerprint_batch_parallel_with(vec!["a", "missing", "b"], Wang::default, load);
/// assert_eq!(results[0].0, "a");
/// assert!(results[0].1.is_ok());
/// assert!(results[1].1.is_err());
/// assert!(results[2].1.is_ok());
/// ```
#[cfg(feature = "rayon")]
#[must_use]
pub fn fingerprint_batch_parallel_with<F, T>(
    items: Vec<T>,
    make_fingerprinter: impl Fn() -> F + Sync,
    load: impl Fn(&T) -> Result<(Vec<f32>, crate::SampleRate)> + Sync,
) -> Vec<(T, Result<F::Output>)>
where
    F: Fingerprinter,
    F::Output: Send,
    T: Send,
{
    use rayon::prelude::*;

    items
        .into_par_iter()
        .map_init(&make_fingerprinter, |fp, item| {
            let print = load(&item).and_then(|(samples, rate)| fp.extract(&samples, rate));
            (item, print)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    /// A toy streaming fingerprinter that emits one `u32` frame per
    /// `push` sample. Its `push_with` / `flush_with` are the default
    /// trait methods — these tests pin the default-impl delegation
    /// contract that downstream implementations rely on.
    struct CountByThree {
        count: u32,
        buffered: Vec<u32>,
    }

    impl CountByThree {
        fn new() -> Self {
            Self {
                count: 0,
                buffered: Vec::new(),
            }
        }
    }

    impl StreamingFingerprinter for CountByThree {
        type Frame = u32;

        fn push(&mut self, samples: &[f32]) -> crate::Result<Vec<(TimestampMs, u32)>> {
            let mut out = Vec::new();
            for _ in samples {
                self.count += 1;
                if self.count.is_multiple_of(3) {
                    out.push((TimestampMs(self.count as u64), self.count));
                }
            }
            self.buffered.extend(out.iter().map(|(_, f)| *f));
            Ok(out)
        }

        fn flush(&mut self) -> crate::Result<Vec<(TimestampMs, u32)>> {
            // Pretend there are 2 frames left buffered.
            let pending: Vec<u32> = self.buffered.drain(..).collect();
            Ok(pending
                .into_iter()
                .map(|v| (TimestampMs(v as u64 + 100), v))
                .collect())
        }

        fn latency_ms(&self) -> u32 {
            0
        }
    }

    #[test]
    fn push_with_default_impl_matches_push() {
        let samples = vec![0.0_f32; 10];

        // Collect push() output.
        let mut fp = CountByThree::new();
        let mut a: Vec<(TimestampMs, u32)> = Vec::new();
        a.extend(fp.push(&samples).unwrap());
        a.extend(fp.push(&[]).unwrap());

        // Collect push_with() output (default impl delegates to push).
        let mut fp = CountByThree::new();
        let mut b: Vec<(TimestampMs, u32)> = Vec::new();
        let _ = fp.push_with(&samples, |t, f| b.push((t, *f)));
        let _ = fp.push_with(&[], |t, f| b.push((t, *f)));

        assert_eq!(
            a.len(),
            b.len(),
            "push_with must call back in the same order as push yields"
        );
        assert_eq!(a, b, "push_with must mirror push output exactly");
    }

    #[test]
    fn flush_with_default_impl_matches_flush() {
        let mut fp = CountByThree::new();
        let samples = vec![0.0_f32; 9];
        let _ = fp.push(&samples).unwrap();
        // 3 frames emitted (count=3,6,9), 0 buffered (the toy
        // implementation also keeps its own copy in `buffered`).
        let pending: Vec<_> = fp.flush().unwrap();

        let mut fp = CountByThree::new();
        let _ = fp.push(&samples).unwrap();
        let mut collected = Vec::new();
        let n = fp.flush_with(|t, f| collected.push((t, *f))).unwrap();

        assert_eq!(n, pending.len());
        assert_eq!(collected, pending, "flush_with must mirror flush");
    }

    #[test]
    fn push_strict_rejects_non_finite_with_offline_index() {
        // Same contract as offline `extract` (see
        // `classical::wang::tests::extract_rejects_nan_pcm`): first
        // non-finite index, not sanitized silence.
        let mut samples = vec![0.0_f32; 10];
        samples[7] = f32::NAN;

        let mut fp = CountByThree::new();
        let err = fp.push_strict(&samples).unwrap_err();
        assert!(
            matches!(err, crate::AfpError::NonFiniteSample { index: 7 }),
            "push_strict must report the first non-finite index, got {err:?}"
        );

        // Clean input delegates to push unchanged.
        let mut fp = CountByThree::new();
        let clean = vec![0.0_f32; 9];
        let via_strict = fp.push_strict(&clean).unwrap();
        let mut fp = CountByThree::new();
        let via_push = fp.push(&clean).unwrap();
        assert_eq!(
            via_strict, via_push,
            "push_strict must equal push on clean input"
        );

        // Empty input is a no-op, not an error.
        let mut fp = CountByThree::new();
        assert!(fp.push_strict(&[]).unwrap().is_empty());
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn batch_parallel_produces_same_results_as_sequential() {
        use super::fingerprint_batch_parallel;
        use crate::SampleRate;

        struct Sum;
        impl Fingerprinter for Sum {
            type Output = f32;
            type Config = ();
            fn name(&self) -> &'static str {
                "sum"
            }
            fn config(&self) -> &Self::Config {
                &()
            }
            fn required_sample_rate(&self) -> SampleRate {
                SampleRate::HZ_8000
            }
            fn min_samples(&self) -> usize {
                1
            }
            fn extract(&mut self, samples: &[f32], _rate: SampleRate) -> crate::Result<f32> {
                Ok(samples.iter().sum())
            }
        }

        let items: Vec<(u32, Vec<f32>, SampleRate)> = (0..100)
            .map(|i| (i, vec![i as f32; 10], SampleRate::HZ_8000))
            .collect();

        let mut sequential = Vec::new();
        for (tag, samples, rate) in &items {
            let mut fp = Sum;
            sequential.push((*tag, fp.extract(samples, *rate)));
        }

        let parallel = fingerprint_batch_parallel(items, || Sum);

        assert_eq!(sequential.len(), parallel.len());
        for (s, p) in sequential.iter().zip(parallel.iter()) {
            assert_eq!(s.0, p.0, "tags must match in order");
            assert!((s.1.as_ref().unwrap() - p.1.as_ref().unwrap()).abs() < 1e-6);
        }
    }

    /// Every item keeps its place and its own error, and no more buffers are
    /// alive at once than there are threads.
    #[cfg(feature = "rayon")]
    #[test]
    fn batch_with_loads_one_buffer_per_thread() {
        use super::fingerprint_batch_parallel_with;
        use crate::{AfpError, SampleRate};
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct Sum<'a>(&'a AtomicUsize);
        impl Fingerprinter for Sum<'_> {
            type Output = f32;
            type Config = ();
            fn name(&self) -> &'static str {
                "sum"
            }
            fn config(&self) -> &Self::Config {
                &()
            }
            fn required_sample_rate(&self) -> SampleRate {
                SampleRate::HZ_8000
            }
            fn min_samples(&self) -> usize {
                1
            }
            fn extract(&mut self, samples: &[f32], _rate: SampleRate) -> crate::Result<f32> {
                self.0.fetch_sub(1, Ordering::SeqCst);
                Ok(samples.iter().sum())
            }
        }

        let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let load = |&i: &u32| {
            if i % 7 == 3 {
                return Err(AfpError::Config("no such track".into()));
            }
            let now = alive.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(now, Ordering::SeqCst);
            Ok((vec![i as f32; 10], SampleRate::HZ_8000))
        };
        let results = fingerprint_batch_parallel_with((0..200).collect(), || Sum(&alive), load);

        assert_eq!(results.len(), 200);
        for (want, (item, sum)) in (0..200).zip(&results) {
            assert_eq!(want, *item);
            match sum {
                Ok(sum) => assert_eq!(*sum, want as f32 * 10.0),
                Err(AfpError::Config(_)) => assert_eq!(want % 7, 3),
                Err(e) => panic!("item {want}: {e}"),
            }
        }
        assert_eq!(results.iter().filter(|r| r.1.is_err()).count(), 29);
        assert!((1..=rayon::current_num_threads()).contains(&most.into_inner()));
    }

    #[test]
    fn push_with_reports_emitted_count() {
        let mut fp = CountByThree::new();
        // 9 samples → 3 emitted (count=3,6,9).
        let n = fp.push_with(&[0.0_f32; 9], |_, _| {}).unwrap();
        assert_eq!(n, 3);
        // 2 more samples → 0 emitted (count was 9, not divisible by 3).
        let n = fp.push_with(&[0.0_f32; 2], |_, _| {}).unwrap();
        assert_eq!(n, 0);
    }
}
