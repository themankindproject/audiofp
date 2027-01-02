//! `audiofp` — audio fingerprinting SDK for Rust.
//!
//! `audiofp` extracts compact, codec-tolerant perceptual hashes from audio
//! so you can identify the same recording across re-encoding, modest
//! noise, and (for some algorithms) tempo or pitch changes — the
//! fundamental primitive behind systems like Shazam or AcoustID.
//!
//! The crate is **`no_std + alloc`** when the `std` feature is
//! disabled, and then builds for bare metal too. The file decoder
//! ([`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html), behind
//! `std-*` codec features) lives behind feature flags and requires `std`.
//! Classical keyed watermarking
//! ([`watermark::classical`](https://docs.rs/audiofp/latest/audiofp/watermark/classical/index.html),
//! feature `classical-watermark`) does not require `std`.
//!
//! # Quick tour
//!
//! - **Errors** — [`AfpError`] (`#[non_exhaustive]`) plus the
//!   [`Result`] alias.
//! - **Value types** — [`SampleRate`] (newtype around `NonZeroU32` with
//!   `HZ_*` constants) and [`TimestampMs`] (ordered millisecond
//!   timestamp). Extraction takes `&[f32]` samples plus a
//!   [`SampleRate`] directly (the old `AudioBuffer` wrapper was removed
//!   in 0.4.0; see the migration guide in `CHANGELOG.md`).
//! - **Traits** — [`Fingerprinter`] for whole-buffer extraction,
//!   [`StreamingFingerprinter`] for incremental extraction. Every
//!   algorithm in the crate implements both.
//! - **Classical fingerprinters** — [`classical::Wang`] (Shazam-style
//!   landmark pairs), [`classical::Panako`] (triplets, at any speed),
//!   [`classical::Haitsma`] (Philips robust hash bands), each with a
//!   streaming sibling.
//! - **Matching** — [`matching`] identifies recordings from fingerprints
//!   in memory (`WangMatcher`, `HaitsmaMatcher`, and `PanakoMatcher`, which
//!   finds the speed as well), plus
//!   `WangIndex` / `HaitsmaIndex` / `PanakoIndex` 1:N accelerators.
//! - **DSP primitives** — [`dsp`] exposes STFT, mel filterbank, peak
//!   picker, resampler, and tapered windows for users building their
//!   own pipelines on top of `audiofp`.
//!
//! # Panics in streaming APIs
//!
//! All `StreamingFingerprinter::push` / `flush` implementations are
//! fallible and return `Result`. Classical streaming
//! fingerprinters (Wang / Panako / Haitsma) never error on valid
//! input. Where a configuration can be invalid, the constructor named
//! `new` (e.g. [`ShortTimeFFT::new`]) panics on it, and a `try_new`
//! counterpart returns `Result`. [`classical::Wang`] and
//! [`classical::Panako`] take any: they raise values that make no sense.
//!
//! [`ShortTimeFFT::new`]: crate::dsp::stft::ShortTimeFFT::new
//!
//! # Example
//!
//! Match two Wang fingerprints with the offset-histogram voter:
//!
//! ```
//! extern crate alloc;
//! use audiofp::classical::{WangFingerprint, WangHash};
//! use audiofp::matching::{Matcher, WangMatchConfig, WangMatcher};
//!
//! let fp = WangFingerprint {
//!     hashes: (0..8u32)
//!         .map(|i| WangHash {
//!             hash: i,
//!             // 10 STFT frames apart (frame index in t_anchor).
//!             t_anchor: i * 10,
//!         })
//!         .collect(),
//!     frames_per_sec: 62.5,
//! };
//!
//! let matcher = WangMatcher::new(WangMatchConfig::default());
//! let m = matcher.match_one(&fp, &fp);
//! assert!(m.is_match);
//! assert_eq!(m.offset.frames, 0);
//! ```
//!
//! # Cargo features
//!
//! The default build is `no_std + alloc` with **no codecs**. File decoding
//! (`audiofp::io`) is opt-in per codec; each `std-*` feature pulls the
//! matching [`symphonia`](https://docs.rs/symphonia) decoder:
//!
//! | Feature      | Default | Description                                                       |
//! | ------------ | :-----: | ----------------------------------------------------------------- |
//! | `std`        |         | The codec-free `cache` module (`.afp` fingerprint files) and `IoError`; no Symphonia. Combine with a `std-*` feature for [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html). |
//! | `std-wav`    |         | WAV + raw PCM decoding → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html).                                  |
//! | `std-mp3`    |         | MP3 decoding → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html).                                            |
//! | `std-flac`   |         | FLAC decoding → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html).                                           |
//! | `std-ogg`    |         | Ogg-Vorbis decoding → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html).                                     |
//! | `std-aac`    |         | AAC decoding → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html).                                            |
//! | `std-mp4`    |         | AAC-in-MP4 / ISO-BMFF decoding → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html).                          |
//! | `std-aiff` / `std-mkv` / `std-adpcm` / `std-alac` | | Extended codecs (`std-mkv` reads the container only; add the codec inside) → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html). |
//! | `all-codecs` |         | Every format/codec above at once → [`io`](https://docs.rs/audiofp/latest/audiofp/io/index.html) (the pre-0.4.0 `std`). |
//! | `rayon`      |         | Parallel batch fingerprinting via [`fingerprint_batch_parallel`] (and `fingerprint_batch_parallel_with`, which loads each item on its worker) and parallel 1:N matching via `par_match_best` / `par_match_ranked` (implies `std`). |
//! | `classical-watermark` | | Keyed classical embed and detect ([`watermark::classical`](https://docs.rs/audiofp/latest/audiofp/watermark/classical/index.html)). Does not imply `std`. |
//! | `mimalloc`   |         | Installs `mimalloc::MiMalloc` as the process-wide allocator (implies `std`). |
//!
//! [`fingerprint_batch_parallel`]: https://docs.rs/audiofp/latest/audiofp/fn.fingerprint_batch_parallel.html
//!
//! See [`USAGE.md`](https://github.com/themankindproject/audiofp/blob/main/docs/USAGE.md)
//! for the complete API guide.
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]
// Shows on docs.rs which feature an item needs. That takes a nightly compiler,
// which docs.rs has; it sets the `docsrs` cfg, as do our
// `package.metadata.docs.rs` rustdoc-args.
#![cfg_attr(docsrs, feature(doc_cfg))]

// The `std` feature enables std-only modules but not Symphonia. Codec
// support (and the Symphonia dependency with it) is opt-in via the
// per-codec sub-features (`std-wav`, `std-mp3`, ...) or the `all-codecs`
// feature, which is what gates `audiofp::io`. `std` on its
// own is nonetheless a **valid** configuration: it enables `cache`
// (plain `std::fs`, no Symphonia) and `IoError`, and simply leaves `io`
// absent. Features that imply `std` (`rayon`,
// `mimalloc`) behave the same way. `classical-watermark` is FFT + alloc
// only and does not imply `std`.
//
// (`std` used to be a hard `compile_error!`. That broke feature
// unification: a downstream graph that enabled `audiofp/std` through a
// sibling dependency could not build at all, and it made the codec-free
// `cache` module unreachable.)

extern crate alloc;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "std")]
pub mod cache;
pub mod classical;
pub mod dsp;
#[cfg(any(
    feature = "std-mp3",
    feature = "std-aac",
    feature = "std-flac",
    feature = "std-ogg",
    feature = "std-wav",
    feature = "std-mp4",
    feature = "std-aiff",
    feature = "std-mkv",
    feature = "std-adpcm",
    feature = "std-alac",
    feature = "all-codecs"
))]
pub mod io;
pub mod matching;
/// Convenience re-exports of the most commonly used types. See
/// [`prelude`] for details.
pub mod prelude;
pub mod serial;
#[cfg(feature = "classical-watermark")]
pub mod watermark;

mod error;
mod fp;
mod pcm;
mod setters;
mod types;

#[cfg(feature = "std")]
pub use error::IoError;
pub use error::{AfpError, Result};
pub use fp::{Fingerprinter, StreamingFingerprinter, ZeroAllocStreaming};
pub use serial::FingerprintEnvelope;
pub use types::{SampleRate, TimestampMs};

/// Convenience re-exports of the classical algorithm types at the crate
/// root. The canonical location remains [`classical`]; these are aliases
/// so `use audiofp::Wang;` works directly.
pub use classical::{
    Haitsma, HaitsmaConfig, HaitsmaFingerprint, Panako, PanakoConfig, PanakoFingerprint,
    PanakoHash, StreamingHaitsma, StreamingPanako, StreamingWang, Wang, WangConfig,
    WangFingerprint, WangHash,
};

/// Multi-threaded batch fingerprinting (requires the `rayon` feature).
#[cfg(feature = "rayon")]
pub use fp::{fingerprint_batch_parallel, fingerprint_batch_parallel_with};

/// Crate version string, sourced from `Cargo.toml`.
///
/// Useful when persisting fingerprints alongside the producer version,
/// or when emitting diagnostics that need to identify the SDK build.
///
/// # Example
///
/// ```
/// assert_eq!(audiofp::VERSION, env!("CARGO_PKG_VERSION"));
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// Compile-time assertions: all public types must be Send + Sync so they are
// usable in async contexts and can be shared across threads.
#[cfg(test)]
mod send_sync_assertions {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_types_are_send_sync() {
        // Error type
        assert_send_sync::<AfpError>();

        // Value types
        assert_send_sync::<SampleRate>();
        assert_send_sync::<TimestampMs>();
        assert_send_sync::<matching::TimeOffset>();
        assert_send_sync::<matching::MatchResult>();

        // Hash/fingerprint types
        assert_send_sync::<classical::WangHash>();
        assert_send_sync::<classical::WangFingerprint>();
        assert_send_sync::<classical::PanakoHash>();
        assert_send_sync::<classical::PanakoFingerprint>();
        assert_send_sync::<classical::HaitsmaFingerprint>();

        // Extractors
        assert_send_sync::<classical::Wang>();
        assert_send_sync::<classical::Panako>();
        assert_send_sync::<classical::Haitsma>();

        // Streaming extractors
        assert_send_sync::<classical::StreamingWang>();
        assert_send_sync::<classical::StreamingPanako>();
        assert_send_sync::<classical::StreamingHaitsma>();

        // Matchers
        assert_send_sync::<matching::WangMatcher>();
        assert_send_sync::<matching::HaitsmaMatcher>();
        assert_send_sync::<matching::PanakoMatcher>();

        // Configs
        assert_send_sync::<classical::WangConfig>();
        assert_send_sync::<classical::PanakoConfig>();
        assert_send_sync::<classical::HaitsmaConfig>();
        assert_send_sync::<matching::WangMatchConfig>();
        assert_send_sync::<matching::HaitsmaMatchConfig>();
        assert_send_sync::<matching::PanakoMatchConfig>();

        // Indexes
        assert_send_sync::<matching::WangIndex>();
        assert_send_sync::<matching::HaitsmaIndex>();
        assert_send_sync::<matching::PanakoIndex>();
        assert_send_sync::<matching::WangRefIndex>();
        assert_send_sync::<matching::PanakoRefIndex>();

        // DSP
        assert_send_sync::<dsp::stft::ShortTimeFFT>();
        assert_send_sync::<dsp::stft::StftConfig>();
        assert_send_sync::<dsp::mel::MelFilterBank>();
        assert_send_sync::<dsp::mel::MelScale>();
        assert_send_sync::<dsp::peaks::Peak>();
        assert_send_sync::<dsp::peaks::PeakPicker>();
        assert_send_sync::<dsp::peaks::PeakPickerConfig>();
        assert_send_sync::<dsp::peaks::IncrementalPeakDetector>();
        assert_send_sync::<dsp::resample::SincResampler>();
        assert_send_sync::<dsp::windows::WindowKind>();

        // Serialization
        assert_send_sync::<FingerprintEnvelope>();
    }

    /// Cached files are read on one thread and matched on another.
    #[cfg(feature = "std")]
    #[test]
    fn cache_types_are_send_sync() {
        assert_send_sync::<IoError>();
        assert_send_sync::<cache::CachedFingerprint>();
        assert_send_sync::<cache::CacheLoadLimits>();
        assert_send_sync::<cache::CacheDirIter>();
    }

    /// Keyed classical watermark: shared across threads like every other
    /// public type, so a detector built once can serve a thread pool.
    #[cfg(feature = "classical-watermark")]
    #[test]
    fn classical_watermark_types_are_send_sync() {
        use watermark::classical::{
            Algorithm, ClassicalConfig, ClassicalDetector, ClassicalEmbedder, ClassicalResult,
        };

        assert_send_sync::<Algorithm>();
        assert_send_sync::<ClassicalConfig>();
        assert_send_sync::<ClassicalEmbedder>();
        assert_send_sync::<ClassicalDetector>();
        assert_send_sync::<ClassicalResult>();
    }
}
