//! One-shot audio file decoding via Symphonia.

use std::fs::File;
use std::io::ErrorKind;
use std::path::Path;

use symphonia::core::audio::conv::IntoSample;
use symphonia::core::audio::sample::Sample;
use symphonia::core::audio::{Audio, AudioBuffer, GenericAudioBufferRef};
use symphonia::core::codecs::audio::well_known::CODEC_ID_VORBIS;
use symphonia::core::codecs::audio::{AudioCodecParameters, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::well_known::{FORMAT_ID_FLAC, FORMAT_ID_MP3, FORMAT_ID_OGG};
use symphonia::core::formats::{FormatOptions, FormatReader, Track, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::packet::Packet;
use symphonia::core::units::TimeBase;

use super::MAX_DECODE_CHANNELS;
use crate::dsp::resample::SincResampler;
use crate::io::riff_preflight::preflight_header_from_file;
use crate::io::sinc_stream::SincStream;
use crate::io::vorbis_setup::{MAX_TABLE_BYTES, table_bytes};
use crate::{AfpError, Result};

/// Floor of the ceiling on the mono buffer produced by an upsampling
/// [`decode_to_mono_at_limited`] call when the caller set no
/// `max_samples` (see [`MAX_UNCAPPED_UPSAMPLE_GROWTH`] for the rest).
///
/// `max_samples` bounds the buffer at the *native* rate; a resample to a
/// higher `target_sr` can legally multiply it. The source rate is
/// container-declared (a crafted file may claim 1 Hz) and the resampler
/// is a bulk call outside the cooperative timeout, so without a hard
/// default the byte-only [`DecodeLimits::bytes`] configuration would
/// provide no protection at all. 10 minutes at 48 kHz is far beyond any
/// fingerprinting window.
const DEFAULT_MAX_RESAMPLED_SAMPLES: usize = 48_000 * 60 * 10;

/// Largest growth factor an uncapped resample may apply to the decoded
/// native buffer before [`DEFAULT_MAX_RESAMPLED_SAMPLES`] becomes the
/// binding limit.
///
/// Real upsampling ratios are small (8 kHz → 48 kHz is 6×); a crafted
/// 1 Hz header asks for 48 000×. Bounding the *ratio* keeps the second
/// out while letting a long file go through any ordinary rate change,
/// including every downsample (growth < 1).
const MAX_UNCAPPED_UPSAMPLE_GROWTH: usize = 8;

/// Most samples reserved up front on the strength of a header's declared
/// length: 15 minutes at 48 kHz (165 MB of address space, touched only as
/// samples arrive). Longer files grow from there as usual.
const MAX_PRESIZED_SAMPLES: usize = 48_000 * 60 * 15;

/// Longest silence put in place of one packet that failed to decode, in
/// samples: the largest block any supported codec has (FLAC).
const MAX_PACKET_SILENCE: u64 = 65_536;

/// Samples of silence handed to the resampler at a time.
const SILENCE_BLOCK: usize = 4_096;

/// Most silence put into one file in place of lost audio: 6 minutes at
/// 44.1 kHz. The length of a gap comes from the timestamps of a damaged file,
/// so a few bytes could otherwise ask for any amount of memory.
const MAX_FILE_SILENCE: u64 = 1 << 24;

/// Most samples, over all channels, that a header may declare for one packet.
/// The PCM and ADPCM decoders allocate that many at once. WAV and AIFF have about
/// a thousand per channel.
const MAX_PACKET_SAMPLES: u64 = 1 << 22;

/// Resource limits for untrusted-upload decoding.
///
/// Use **both** caps in production: `max_bytes` rejects oversized files
/// before opening the stream, while `max_samples` bounds decoded mono
/// PCM growth (critical for compressed formats where on-disk size does
/// not bound decoded size).
///
/// For multi-tenant or FFI environments, set [`timeout`](Self::timeout)
/// to prevent adversarial inputs from hanging the decode thread.
///
/// Being `#[non_exhaustive]`, it cannot be built as a struct literal outside
/// this crate. Start from [`bytes`](Self::bytes), [`samples`](Self::samples),
/// [`both`](Self::both) or `default()` and add [`strict`](Self::strict) and
/// [`with_timeout`](Self::with_timeout); the fields can be assigned too.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct DecodeLimits {
    /// Reject when on-disk file size exceeds this many bytes.
    /// `0` disables the byte check.
    pub max_bytes: u64,
    /// Reject when decoded mono PCM would exceed this many samples.
    /// `None` disables the sample check.
    pub max_samples: Option<usize>,
    /// When `true`, any per-packet decode error (corrupt frame, I/O glitch,
    /// a packet reporting no channels or a zero sample rate) becomes a
    /// fatal error instead of being replaced with silence. So does audio missing
    /// from a damaged FLAC or Ogg file, whose failed checksums make the
    /// reader drop a block or page without an error.
    ///
    /// An MP3 is checked against the length in its LAME header, if it has one:
    /// frames that were lost on the way, a file that was cut short, and one that
    /// goes on after that length are errors.
    ///
    /// Some damage still goes unnoticed: a hole in an Ogg file that
    /// is in its last two pages or no longer than 4096 samples, frames missing
    /// from an MP3 without a LAME header or from a raw AAC file, wrong samples in
    /// WAV and AIFF, which have no checksums, and MP3, AAC or ALAC data that is
    /// wrong and still decodes.
    /// Default: `false` (carry on past recoverable errors).
    pub integrity_mode: bool,
    /// Maximum wall-clock time allowed for the entire decode operation.
    /// When set, the decoder checks elapsed time after each packet and
    /// returns [`AfpError::Timeout`] if exceeded. Default: `None` (no
    /// time limit). On Unix it also bounds the wait for a writer when the
    /// path is a FIFO.
    ///
    /// Recommended for Python FFI / multi-tenant services where a hung
    /// decode would block the calling worker indefinitely.
    ///
    /// **Limitation:** the deadline is cooperative — it is only checked
    /// between packets. Time spent inside container probing, a single
    /// packet decode, or the bulk resample of an upsampling
    /// [`decode_to_mono_at_limited`] is not interruptible, so a
    /// pathological stream can still exceed the timeout. For a hard
    /// wall-clock guarantee, run the decode on a watchdog thread.
    ///
    /// [`AfpError::Timeout`]: crate::AfpError::Timeout
    pub timeout: Option<std::time::Duration>,
}

impl DecodeLimits {
    /// Byte-only cap (`max_samples = None`). Prefer [`Self::both`] for
    /// compressed uploads.
    #[must_use]
    pub const fn bytes(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            max_samples: None,
            integrity_mode: false,
            timeout: None,
        }
    }

    /// Sample-only cap (`max_bytes = 0`).
    #[must_use]
    pub const fn samples(max_samples: usize) -> Self {
        Self {
            max_bytes: 0,
            max_samples: Some(max_samples),
            integrity_mode: false,
            timeout: None,
        }
    }

    /// Both on-disk and decoded-PCM caps.
    #[must_use]
    pub const fn both(max_bytes: u64, max_samples: usize) -> Self {
        Self {
            max_bytes,
            max_samples: Some(max_samples),
            integrity_mode: false,
            timeout: None,
        }
    }

    /// Enable integrity mode: any per-packet decode error becomes fatal
    /// instead of being silently skipped.
    ///
    /// # Example
    ///
    /// ```
    /// use audiofp::io::DecodeLimits;
    ///
    /// let limits = DecodeLimits::both(10_000_000, 480_000).strict();
    /// assert!(limits.integrity_mode);
    /// ```
    #[must_use]
    pub const fn strict(mut self) -> Self {
        self.integrity_mode = true;
        self
    }

    /// Set a wall-clock timeout for the decode operation. Returns
    /// [`AfpError::Timeout`] if decoding takes longer than `duration`.
    ///
    /// # Example
    ///
    /// ```
    /// use std::time::Duration;
    /// use audiofp::io::DecodeLimits;
    ///
    /// let limits = DecodeLimits::both(50_000_000, 960_000)
    ///     .with_timeout(Duration::from_secs(30));
    /// assert_eq!(limits.timeout, Some(Duration::from_secs(30)));
    /// ```
    ///
    /// [`AfpError::Timeout`]: crate::AfpError::Timeout
    #[must_use]
    pub const fn with_timeout(mut self, duration: std::time::Duration) -> Self {
        self.timeout = Some(duration);
        self
    }
}

/// Decode an audio file into a mono `f32` buffer at the file's native
/// sample rate.
///
/// Multi-channel files are downmixed to mono by averaging channels per
/// frame. The returned tuple is `(samples, sample_rate_hz)`.
///
/// # Supported formats
///
/// MP3, FLAC, WAV, OGG-Vorbis, AAC-in-MP4, raw PCM — whatever Symphonia's
/// default registries provide with the features enabled in
/// `audiofp`'s `Cargo.toml`. The decoder probes magic bytes too, so
/// extension-less files still work as long as they're a recognised format.
///
/// # Errors
///
/// - [`AfpError::Io`] if the file is missing or a stream-fatal decode error
///   happens. The kind tells them apart: that of the read that failed,
///   `Unsupported` if no reader or codec fits the file, and `InvalidData` if
///   its contents are wrong or not one packet could be decoded. The error
///   behind a failed read is the [`source`](std::error::Error::source) of the
///   `std::io::Error`.
/// - [`AfpError::UnsupportedChannels`] for more than 64 channels.
///
/// A packet that fails to decode does not fail the file. It is replaced with
/// silence of the same length, so the audio after it keeps its place in time.
/// So is audio that a FLAC or Ogg reader dropped for a wrong checksum, as far
/// as the timestamps show it: in an Ogg file they do so one page late, so that
/// the page after the hole comes early and only what follows is in its place.
/// Audio lost at the very start or end is left out, and so are frames that the
/// reader of an MP3 or AAC file skipped.
/// [`decode_to_mono_report`] counts what was lost, and
/// [`DecodeLimits::strict`] turns it into an error.
///
/// # Security
///
/// This function applies **no resource limits**. A compressed
/// decompression bomb (tiny on-disk, expands to gigabytes of PCM) will
/// succeed and may OOM the process. For untrusted uploads use
/// [`decode_to_mono_limited`] with [`DecodeLimits::both`] so both
/// on-disk size and decoded PCM are bounded.
///
/// # Example
///
/// ```no_run
/// use audiofp::io::decode_to_mono;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (samples, sr) = decode_to_mono("song.flac")?;
/// println!("{} samples at {sr} Hz", samples.len());
/// # Ok(()) }
/// ```
pub fn decode_to_mono<P: AsRef<Path>>(path: P) -> Result<(Vec<f32>, u32)> {
    decode_to_mono_limited(path, DecodeLimits::default())
}

/// Decode with explicit on-disk and/or decoded-PCM caps.
///
/// # Errors
///
/// - [`AfpError::InputTooLarge`] if the file exceeds `max_bytes` or
///   decoded mono samples would exceed `max_samples`.
/// - [`AfpError::Io`] for missing/unrecognised/corrupt streams (same as
///   [`decode_to_mono`]).
pub fn decode_to_mono_limited<P: AsRef<Path>>(
    path: P,
    limits: DecodeLimits,
) -> Result<(Vec<f32>, u32)> {
    let stats = &mut DecodeStats::default();
    let decoded = decode_file(path.as_ref(), &limits, None, stats)?;
    Ok((trim_capacity(decoded.samples), decoded.sample_rate))
}

/// Give back the slack the decode buffer's growth left behind.
///
/// The buffer grows by doubling as packets arrive, so it can reach the
/// caller with almost half its capacity unused — 151 MB held for the
/// 106 MB of a ten-minute 44.1 kHz file. A small remainder is not worth
/// a reallocation.
fn trim_capacity(mut samples: Vec<f32>) -> Vec<f32> {
    if samples.capacity() - samples.len() > samples.len() / 8 {
        samples.shrink_to_fit();
    }
    samples
}

/// Decode an audio file and resample it to `target_sr` Hz mono `f32`.
///
/// Pass-through (no resample) when the file already matches `target_sr`.
/// Otherwise resamples via [`SincResampler`] at default quality
/// (65-tap Kaiser-windowed sinc, β = 8.6). Equivalent to calling [`decode_to_mono`]
/// then [`SincResampler::process`] yourself, but in one step.
///
/// # Security
///
/// This function applies **no resource limits** (it delegates to
/// [`decode_to_mono`]). Prefer [`decode_to_mono_at_limited`] for
/// untrusted uploads.
///
/// Upsampling can expand the buffer by `target_sr / source_sr`, and the
/// source rate is container-declared — so the `_limited` variant bounds
/// the *projected* post-resample length even when the caller sets no
/// `max_samples` (see [`DecodeLimits`]).
///
/// # Errors
///
/// Surfaces every error [`decode_to_mono`] can return; resampling itself
/// cannot fail with the built-in [`SincResampler`].
///
/// # Example
///
/// ```no_run
/// use audiofp::io::decode_to_mono_at;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Get audio ready for Wang in one line:
/// let samples = decode_to_mono_at("song.mp3", 8_000)?;
/// # Ok(()) }
/// ```
pub fn decode_to_mono_at<P: AsRef<Path>>(path: P, target_sr: u32) -> Result<Vec<f32>> {
    decode_to_mono_at_limited(path, target_sr, DecodeLimits::default())
}

/// Same as [`decode_to_mono_at`] with full [`DecodeLimits`].
///
/// # Errors
///
/// [`AfpError::Config`] when `target_sr` is zero; otherwise every error
/// [`decode_to_mono_limited`] can return (I/O, unsupported channels or
/// sample rate, decode failure, [`AfpError::InputTooLarge`], and
/// [`AfpError::Timeout`] when a deadline is configured).
pub fn decode_to_mono_at_limited<P: AsRef<Path>>(
    path: P,
    target_sr: u32,
    limits: DecodeLimits,
) -> Result<Vec<f32>> {
    if target_sr == 0 {
        return Err(AfpError::Config("target sample rate must be > 0".into()));
    }
    // A higher native rate is brought down to `target_sr` while decoding, so
    // the usual case (44.1 kHz to a fingerprinter's 5 or 8 kHz) never holds
    // the native-rate track. Its output cannot outgrow the native samples,
    // which `max_samples` has already bounded.
    let stats = &mut DecodeStats::default();
    let Decoded {
        samples,
        sample_rate: sr,
        silence,
    } = decode_file(path.as_ref(), &limits, Some(target_sr), stats)?;
    if sr == target_sr {
        Ok(trim_capacity(samples))
    } else {
        // Upsampling can grow the buffer by `target_sr / sr`. `sr` comes
        // from the container and has no lower bound beyond 1, while
        // `SincResampler::process` is a bulk call that the cooperative
        // `timeout` cannot interrupt — so a tiny hostile file declaring
        // 1 Hz can demand gigabytes and minutes of CPU. Bound the
        // projection *before* resampling regardless of whether the caller
        // set `max_samples`: when they did, that is the cap; when they did
        // not, the output may grow to `MAX_UNCAPPED_UPSAMPLE_GROWTH` × the
        // already-decoded native buffer, or to the fixed default floor if
        // that is larger. So `DecodeLimits::bytes(..)` (byte-only) is not a
        // false sense of security, yet a downsample (which never grows the
        // buffer) or a modest upsample of a long file is never rejected for
        // its length alone.
        let projected = (samples.len() as u64 * target_sr as u64).div_ceil(sr as u64);
        // Silence in place of lost audio does not raise that limit: a file of a
        // hundred bytes can ask for `MAX_FILE_SILENCE`.
        let cap = resample_cap(samples.len() - silence, limits.max_samples);
        if projected > cap as u64 {
            return Err(AfpError::InputTooLarge {
                limit: cap,
                provided: usize::try_from(projected).unwrap_or(usize::MAX),
            });
        }
        let out = SincResampler::new(sr, target_sr).process(&samples);
        // Defensive re-check: projection and actual length must agree;
        // fail rather than silently returning more than allowed.
        if out.len() > cap {
            return Err(AfpError::InputTooLarge {
                limit: cap,
                provided: out.len(),
            });
        }
        Ok(out)
    }
}

/// Ceiling on the resampled output length for a `native_len`-sample decode
/// (see the comment at the call site in [`decode_to_mono_at_limited`]).
fn resample_cap(native_len: usize, max_samples: Option<usize>) -> usize {
    max_samples.unwrap_or_else(|| {
        DEFAULT_MAX_RESAMPLED_SAMPLES.max(native_len.saturating_mul(MAX_UNCAPPED_UPSAMPLE_GROWTH))
    })
}

/// Observability counters for one decode pass. Returned as part of
/// [`DecodeReport`]; see [`decode_to_mono_report`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeStats {
    /// Audio-track packets inspected (other-track packets in multi-track
    /// files are excluded — they are not part of this stream).
    pub packets_total: u64,
    /// Packets skipped without failing the decode: recoverable per-packet
    /// decode failures (`integrity_mode: false`, the default), malformed
    /// 0-channel packets, one for a stream that ends mid-packet (a
    /// truncated file), and the packets missing from a damaged FLAC or Ogg
    /// file, estimated from the length of the hole. For an MP3 also those that
    /// its LAME header declares and the file does not hold, and those after the
    /// length in its header, which are not decoded. If it has no header, that
    /// length is an estimate from the first frames, and the end of a file with a
    /// variable bit rate can be missing. A large count relative to
    /// `packets_total` means the fingerprint was built from partial audio
    /// and may fail to match for that reason — not because the recording
    /// differs. Route on this number (enroll / enroll+flag / quarantine)
    /// instead of guessing.
    pub packets_skipped: u64,
    /// Container re-syncs (`ResetRequired` from the reader or one decoder
    /// reset+retry). Occasional resets are normal on damaged files; a large
    /// count corroborates `packets_skipped`.
    ///
    /// **Chained Ogg is not followed.** A chained stream (concatenated
    /// physical Ogg streams) makes the reader return `ResetRequired` and
    /// switches `track_id` if its parts have serial numbers of their own, as
    /// they should; `audiofp` decodes only the first logical
    /// stream, so the returned audio is silently shorter than the file.
    /// This counter is the only signal — `packets_skipped` stays 0. Split
    /// chained files before decoding if the full duration matters.
    pub resets: u64,
}

/// Decoded audio plus the observability counters for the pass that
/// produced it. See [`decode_to_mono_report`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DecodeReport {
    /// Mono `f32` PCM, same as [`decode_to_mono`] returns.
    pub samples: Vec<f32>,
    /// Native sample rate of the decoded stream.
    pub sample_rate: u32,
    /// Packet/corruption counters for this decode pass.
    pub stats: DecodeStats,
}

/// Opened decode source: media stream + format hint + wall-clock deadline.
/// Factored out of `open_source`'s signature so clippy's `type_complexity`
/// lint stays quiet.
type OpenedSource = (
    MediaSourceStream<'static>,
    Hint,
    Option<(std::time::Instant, std::time::Duration)>,
);

/// Open `path` for Symphonia decoding: byte-cap pre-check, media source,
/// format hint, and wall-clock deadline. Shared by [`decode_to_mono_limited`]
/// and [`decode_to_mono_report`] so the two entry points cannot drift.
fn open_source(path: &Path, limits: &DecodeLimits) -> Result<OpenedSource> {
    // `Instant::now` is the correct choice here: the decode timeout
    // measures wall-clock time from the caller's perspective, so it starts
    // before the header preflight and the probe rather than after them.
    // This is not a testability concern — tests exercise the timeout via
    // `Duration::from_nanos(0)` which fires on the first packet regardless
    // of when the Instant was captured.
    #[expect(
        clippy::disallowed_methods,
        reason = "decode timeout measures wall-clock time from the caller's perspective"
    )]
    let deadline = limits.timeout.map(|d| (std::time::Instant::now(), d));

    let mut file = open_file(path, deadline)?;
    // Byte cap, checked on the opened handle (not a second path lookup) so
    // the size belongs to the file actually decoded. A non-regular file
    // (FIFO, character device) has no meaningful length to check, so it is
    // rejected when a byte cap is requested. The file can still grow after
    // this check; `max_samples` is the hard bound on decoded PCM.
    if limits.max_bytes > 0 {
        let meta = file
            .metadata()
            .map_err(|e| AfpError::io_with_path(path, e))?;
        if !meta.is_file() {
            return Err(AfpError::io_with_path(
                path,
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "max_bytes requires a regular file",
                ),
            ));
        }
        let len = meta.len();
        if len > limits.max_bytes {
            return Err(AfpError::InputTooLarge {
                limit: usize::try_from(limits.max_bytes).unwrap_or(usize::MAX),
                provided: usize::try_from(len).unwrap_or(usize::MAX),
            });
        }
    }
    preflight_header_from_file(&mut file, path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    Ok((mss, hint, deadline))
}

/// Open `path`, giving up at `deadline`.
///
/// Opening a FIFO blocks until another process opens it for writing, inside
/// the operating system, where the deadline checks of the decode loop cannot
/// reach. With a deadline set, a helper thread does the opening and this one
/// waits for it.
#[cfg(unix)]
fn open_file(
    path: &Path,
    deadline: Option<(std::time::Instant, std::time::Duration)>,
) -> Result<File> {
    use std::os::unix::fs::FileTypeExt;

    let failed = |e| AfpError::io_with_path(path, e);
    let is_fifo = || std::fs::metadata(path).is_ok_and(|meta| meta.file_type().is_fifo());
    let Some((start, limit)) = deadline.filter(|_| is_fifo()) else {
        return File::open(path).map_err(failed);
    };

    let (sender, opened) = std::sync::mpsc::channel();
    let fifo = path.to_owned();
    std::thread::Builder::new()
        .name("audiofp-open-fifo".into())
        .spawn(move || {
            // Nobody listens any more once the deadline has passed.
            let _ = sender.send(File::open(fifo));
        })
        .map_err(failed)?;
    if let Ok(file) = opened.recv_timeout(limit.saturating_sub(start.elapsed())) {
        return file.map_err(failed);
    }
    release_fifo(path, &opened);
    Err(timed_out(start.elapsed(), limit))
}

/// Other systems have no path that blocks when it is opened.
#[cfg(not(unix))]
fn open_file(
    path: &Path,
    _deadline: Option<(std::time::Instant, std::time::Duration)>,
) -> Result<File> {
    File::open(path).map_err(|e| AfpError::io_with_path(path, e))
}

/// End the wait of the thread that is opening the FIFO at `path`, by being
/// the writer it waits for. It then drops the file and exits.
///
/// Opening a FIFO for writing without blocking fails with `ENXIO` while it has
/// no reader, which is so until the thread has reached its own `open`; hence
/// the retries. If the FIFO cannot be written to or has been deleted, the
/// thread stays until a writer comes.
#[cfg(unix)]
fn release_fifo(path: &Path, opened: &std::sync::mpsc::Receiver<std::io::Result<File>>) {
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::mpsc::RecvTimeoutError;

    for _ in 0..50 {
        // Kept open until the thread is through: a system may look for the
        // writer once more after waking it.
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path);
        if let Err(e) = &writer
            && e.raw_os_error() != Some(libc::ENXIO)
        {
            return;
        }
        let waited = opened.recv_timeout(std::time::Duration::from_millis(1));
        if !matches!(waited, Err(RecvTimeoutError::Timeout)) {
            return;
        }
    }
}

fn timed_out(elapsed: std::time::Duration, limit: std::time::Duration) -> AfpError {
    AfpError::Timeout {
        elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        limit_ms: u64::try_from(limit.as_millis()).unwrap_or(u64::MAX),
    }
}

/// Average multichannel planes into mono samples, preserving ordinary
/// f32 arithmetic for normal magnitudes and falling back to f64 when a
/// finite f32 sum would overflow before division.
fn downmix_planes_to_mono<S: Sample + IntoSample<f32>>(
    buf: &AudioBuffer<S>,
    n_chans: usize,
    n_frames: usize,
    samples: &mut Vec<f32>,
) {
    samples.reserve(n_frames);
    if n_chans == 1 {
        samples.extend(
            buf.plane(0).expect("mono plane")[..n_frames]
                .iter()
                .map(|&v| v.into_sample()),
        );
        return;
    }
    let overflow_threshold = f32::MAX / n_chans as f32;

    // Fast path: accumulate plane by plane — contiguous reads and one plane
    // lookup per channel instead of one per sample (~10× on the downmix
    // itself, ~13 % on a stereo FLAC decode end to end). The sum runs in the
    // same channel order from the
    // same `0.0` start as the per-frame loop below, then divides the same
    // way, so the output is bit-identical. A packet holding any value that
    // loop routes through f64 (non-finite, or large enough that the f32 sum
    // could overflow) is redone with it instead.
    let start = samples.len();
    samples.resize(start + n_frames, 0.0);
    let mut needs_f64 = false;
    {
        let out = &mut samples[start..];
        for c in 0..n_chans {
            let plane = &buf
                .plane(c)
                .expect("decoded buffer must have plane for each channel")[..n_frames];
            for (acc, &v) in out.iter_mut().zip(plane) {
                let v: f32 = v.into_sample();
                // Same test as the per-frame loop's `!v.is_finite() ||
                // v.abs() > overflow_threshold` (NaN and ±Inf included).
                needs_f64 |= !v.is_finite() || v.abs() > overflow_threshold;
                *acc += v;
            }
        }
        if !needs_f64 {
            let n = n_chans as f32;
            for acc in out.iter_mut() {
                *acc /= n;
            }
            return;
        }
    }
    samples.truncate(start);

    for i in 0..n_frames {
        let mut use_f64 = false;
        let mut sum = 0.0_f32;
        for c in 0..n_chans {
            let v: f32 = buf
                .plane(c)
                .expect("decoded buffer must have plane for each channel")[i]
                .into_sample();
            sum += v;
            if !v.is_finite() || v.abs() > overflow_threshold {
                use_f64 = true;
                break;
            }
        }
        let mono = if use_f64 {
            let mut sum = 0.0_f64;
            for c in 0..n_chans {
                let value: f32 = buf
                    .plane(c)
                    .expect("decoded buffer must have plane for each channel")[i]
                    .into_sample();
                sum += f64::from(value);
            }
            (sum / n_chans as f64) as f32
        } else {
            // Preserve the original sum-then-divide rounding for ordinary PCM.
            sum / n_chans as f32
        };
        samples.push(mono);
    }
}

fn append_decoded_mono(decoded: GenericAudioBufferRef<'_>, samples: &mut Vec<f32>) {
    let n_chans = decoded.spec().channels().count();
    let n_frames = decoded.frames();
    macro_rules! downmix {
        ($buffer:expr) => {
            downmix_planes_to_mono($buffer, n_chans, n_frames, samples)
        };
    }
    match decoded {
        GenericAudioBufferRef::U8(buf) => downmix!(buf),
        GenericAudioBufferRef::U16(buf) => downmix!(buf),
        GenericAudioBufferRef::U24(buf) => downmix!(buf),
        GenericAudioBufferRef::U32(buf) => downmix!(buf),
        GenericAudioBufferRef::S8(buf) => downmix!(buf),
        GenericAudioBufferRef::S16(buf) => downmix!(buf),
        GenericAudioBufferRef::S24(buf) => downmix!(buf),
        GenericAudioBufferRef::S32(buf) => downmix!(buf),
        GenericAudioBufferRef::F32(buf) => downmix!(buf),
        GenericAudioBufferRef::F64(buf) => downmix!(buf),
    }
}

/// `UnsupportedChannels` carries a `u16`; saturate rather than wrap so a
/// layout with more than 65535 channels does not report a small count.
fn channel_count_u16(n: usize) -> u16 {
    u16::try_from(n).unwrap_or(u16::MAX)
}

/// An `Io` error for a decode failure with no underlying OS error, tagged
/// with the file being decoded.
fn decode_failure(
    path: &Path,
    kind: ErrorKind,
    msg: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> AfpError {
    AfpError::io_with_path(path, std::io::Error::new(kind, msg))
}

/// [`decode_failure`] for a file whose contents are wrong.
fn malformed(path: &Path, msg: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> AfpError {
    decode_failure(path, ErrorKind::InvalidData, msg)
}

/// A decode failure that began as an I/O error. It reads like any other
/// ("stage: error") and has that error as its source.
#[derive(Debug)]
struct ReadFailure {
    stage: &'static str,
    source: std::io::Error,
}

impl std::fmt::Display for ReadFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.stage, self.source)
    }
}

impl std::error::Error for ReadFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// [`decode_failure`] for an error Symphonia returned at `stage`. An I/O error
/// keeps its kind and is the source; the rest are Symphonia's own and only
/// reported.
fn symphonia_failure(path: &Path, stage: &'static str, error: SymphoniaError) -> AfpError {
    match error {
        SymphoniaError::IoError(source) => {
            decode_failure(path, source.kind(), ReadFailure { stage, source })
        }
        SymphoniaError::Unsupported(_) => {
            decode_failure(path, ErrorKind::Unsupported, format!("{stage}: {error}"))
        }
        _ => malformed(path, format!("{stage}: {error}")),
    }
}

/// Finds audio that a container reader dropped without an error.
///
/// Symphonia checks the checksum of every FLAC frame and Ogg page, but when
/// one fails it only logs a warning and goes on with the next good one. The
/// decoded audio is then shorter than the file, and everything after the hole
/// is early. What gives the hole away is time: the packets that did arrive do
/// not add up to the length of the stream (FLAC), or their timestamps jump
/// (Ogg). In an MP3 it looks for the next frame header whenever one is wrong, and
/// counts time by the frames it finds, so only the length tells (if the header
/// has it).
struct Holes {
    /// Longest jump of the timestamps that is no hole; `None` for a container
    /// that reports damage itself or has no way to notice it.
    slack: Option<u64>,
    /// Does the header declare the exact length?
    exact_length: bool,
    mp3: bool,
    /// Samples at the end of an MP3 that are to be left out, by its header, and
    /// those that are.
    padding: u64,
    cut: u64,
    /// Where the next packet should start.
    next: Option<i64>,
    /// Samples in all packets, and in the longest one.
    received: u64,
    longest: u64,
    /// Samples the timestamps jumped over.
    jumped: u64,
    /// Packets that did and did not start where the one before them ended.
    steps: u64,
    jumps: u64,
}

impl Holes {
    /// Slack for Ogg. Symphonia misjudges the length of some packets, for
    /// Vorbis next to a change of block size, so timestamps jump by a few
    /// hundred samples in healthy files too. A Vorbis packet decodes to at
    /// most this many, and a page usually holds dozens.
    const OGG_SLACK: u64 = 4_096;

    fn new(format: &dyn FormatReader, track: &Track) -> Self {
        let container = format.format_info().format;
        let mp3 = container == FORMAT_ID_MP3;
        let slack = match container {
            FORMAT_ID_FLAC => Some(0),
            FORMAT_ID_OGG => Some(Self::OGG_SLACK),
            _ => None,
        };
        Self {
            slack,
            // A LAME header, the only one with the encoder delay, also counts
            // the frames. Elsewhere the length can be a guess.
            exact_length: container == FORMAT_ID_FLAC || (mp3 && track.delay.is_some()),
            mp3,
            padding: u64::from(track.padding.unwrap_or(0)),
            cut: 0,
            next: None,
            received: 0,
            longest: 0,
            jumped: 0,
            steps: 0,
            jumps: 0,
        }
    }

    /// Length of `packet` in the recording, without encoder delay and padding.
    ///
    /// `Packet::dur` should be that, but Symphonia 0.6.1 leaves them in for MP3.
    fn recorded(&self, packet: &Packet) -> u64 {
        let length = packet.dur.get();
        if self.mp3 {
            length
                .saturating_sub(packet.trim_start.get())
                .saturating_sub(packet.trim_end.get())
        } else {
            length
        }
    }

    /// Take note of a packet of the decoded track, whether or not it decodes.
    /// Returns how many samples are missing right before it.
    ///
    /// A jump is only taken for a hole if most packets so far followed their
    /// predecessor: some old FLAC encoders number frames so that every
    /// timestamp jumps, and nothing is missing there. If it is the second packet
    /// that jumps, `following` decides, the start of the one after it.
    fn inspect(&mut self, packet: &Packet, following: impl FnOnce() -> Option<i64>) -> u64 {
        let (start, length) = (packet.pts.get(), packet.dur.get());
        let recorded = self.recorded(packet);
        self.received = self.received.saturating_add(recorded);
        self.longest = self.longest.max(length);
        let Some(slack) = self.slack else {
            return 0;
        };
        let next = self.next.unwrap_or(start);
        let end = start.saturating_add_unsigned(length);
        let jump = u64::try_from(start.saturating_sub(next)).unwrap_or(0);
        let mut missing = 0;
        if jump > slack {
            self.jumped = self.jumped.saturating_add(jump);
            let first = self.steps + self.jumps == 0;
            if self.steps > self.jumps || (first && following() == Some(end)) {
                missing = jump;
            }
            self.jumps += 1;
        } else if self.next.is_some() {
            self.steps += 1;
        }
        self.next = Some(end);
        missing
    }

    /// About how many packets the reader dropped, given the length the header
    /// declares.
    ///
    /// The length in a FLAC header is the better witness where there is one:
    /// some old encoders number frames so that timestamps jump for no reason.
    /// The one Symphonia finds for an Ogg file is no help: it is a position,
    /// which a recording cut from a live stream does not start from 0, and
    /// damage near the end hides it.
    fn missing_packets(&self, declared: Option<u64>) -> u64 {
        let samples = match declared {
            Some(declared) if self.exact_length => declared.saturating_sub(self.received),
            _ => self.jumped,
        };
        if self.longest == 0 {
            // Not one packet arrived to measure the hole with.
            return u64::from(samples > 0);
        }
        samples.div_ceil(self.longest)
    }

    /// Take note of what was cut off the end of a packet that did decode.
    fn count_cut(&mut self, packet: &Packet) {
        if self.mp3 {
            let length = packet.dur.get().saturating_sub(packet.trim_start.get());
            let cut = packet.trim_end.get().min(length);
            self.cut = self.cut.saturating_add(cut);
        }
    }

    /// How many packets at the end of an MP3 were left out because of the length
    /// in the header.
    fn packets_cut(&self) -> u64 {
        let cut = self.cut.saturating_sub(self.padding);
        cut.checked_div(self.longest).unwrap_or(0)
    }
}

/// Silence that takes the place of lost audio, so that what follows it stays
/// where it was in time.
struct Silence {
    time_base: Option<TimeBase>,
    /// Samples to put before the next packet that decodes.
    pending: usize,
    /// Samples the file may still be given; 0 if nothing is to be filled in.
    allowance: u64,
    /// Start of the first lost packet that has no length, and how many there are
    /// since the last one that decoded.
    unmeasured: Option<(i64, u64)>,
    /// Samples put in so far.
    filled: usize,
}

impl Silence {
    /// Make up for a packet that was lost, `recorded` of which belongs to the
    /// recording. Matroska gives no length for most codecs; there the next
    /// packet that decodes tells how long it was.
    fn owe_packet(&mut self, packet: &Packet, recorded: u64, rate: u32) {
        if packet.dur.get() == 0 {
            let (_, packets) = self.unmeasured.get_or_insert((packet.pts.get(), 0));
            *packets += 1;
        } else {
            self.owe(recorded, rate, MAX_PACKET_SILENCE);
        }
    }

    /// Measure the lost packets without a length by the start of `packet`, which
    /// decoded.
    fn measure(&mut self, packet: &Packet, rate: u32) {
        if let Some((start, packets)) = self.unmeasured.take() {
            let units = u64::try_from(packet.pts.get().saturating_sub(start)).unwrap_or(0);
            self.owe(units, rate, MAX_PACKET_SILENCE.saturating_mul(packets));
        }
    }

    /// Make up for `units` of the track's time base in audio at `rate`, but
    /// for at most `limit` samples.
    fn owe(&mut self, units: u64, rate: u32, limit: u64) {
        let samples = match self.time_base {
            Some(base) => {
                let numer = u128::from(base.numer.get()) * u128::from(rate);
                let denom = u128::from(base.denom.get());
                let samples = (u128::from(units) * numer + denom / 2) / denom;
                u64::try_from(samples).unwrap_or(u64::MAX)
            }
            None => units,
        };
        let samples = samples.min(limit).min(self.allowance);
        self.allowance -= samples;
        // At most `MAX_FILE_SILENCE` in total, which fits every `usize`.
        self.pending += samples as usize;
    }
}

/// What [`decode_file`] returns.
#[derive(Debug)]
struct Decoded {
    samples: Vec<f32>,
    sample_rate: u32,
    /// How many of the samples, at the native rate, are silence in place of lost
    /// audio.
    silence: usize,
}

/// Reject a track whose headers make the decoder allocate far more than any real
/// one needs. It does so when it is made, before a limit on samples can apply.
fn check_decoder_memory(path: &Path, params: &AudioCodecParameters) -> Result<()> {
    let channels = params.channels.as_ref().map_or(1, |c| c.count()) as u64;
    let packet = params.max_frames_per_packet.unwrap_or(0);
    if packet.saturating_mul(channels) > MAX_PACKET_SAMPLES {
        return Err(malformed(
            path,
            format!("header declares packets of {packet} samples"),
        ));
    }
    if params.codec == CODEC_ID_VORBIS
        && let Some(headers) = &params.extra_data
        && table_bytes(headers) > MAX_TABLE_BYTES
    {
        return Err(malformed(path, "vorbis codebooks are too large"));
    }
    Ok(())
}

/// Open `path` and decode it with `limits`. Shared by every public decode
/// entry point so the open + decode sequence cannot drift.
///
/// Symphonia has assertions and index operations that a crafted file can make
/// fail. A panic becomes an error here, so that one file cannot take down a
/// worker that decodes many.
///
/// Audio at a rate above `down_to` is resampled to it packet by packet; the
/// returned rate is that of the returned samples. Anything else comes back at
/// its native rate.
///
/// `stats` is counted in place, so after an error it holds what was counted
/// up to it.
fn decode_file(
    path: &Path,
    limits: &DecodeLimits,
    down_to: Option<u32>,
    stats: &mut DecodeStats,
) -> Result<Decoded> {
    let (mss, hint, deadline) = open_source(path, limits)?;
    catch_panic(path, || {
        decode_inner_report(path, mss, &hint, limits, deadline, down_to, stats)
    })
}

/// Run `decode`, and return a panic in it as an error about the file at `path`.
fn catch_panic<T>(path: &Path, decode: impl FnOnce() -> Result<T>) -> Result<T> {
    // Nothing that `decode` was working on is used after a panic but the
    // counters, which are plain numbers.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode)).unwrap_or_else(|payload| {
        let reason = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("unknown reason");
        Err(malformed(path, format!("the decoder panicked: {reason}")))
    })
}

/// Decode with full observability: same output as
/// [`decode_to_mono_limited`], plus per-packet corruption counters.
///
/// Accept/reject behaviour is IDENTICAL to [`decode_to_mono_limited`] —
/// this only reports what the lenient path already did silently. In
/// particular, with `integrity_mode: false` (the default) corrupt packets
/// are still skipped, not fatal; the difference is that
/// [`DecodeStats::packets_skipped`] now tells you how many.
///
/// # Errors
///
/// Identical to [`decode_to_mono_limited`]: I/O, unsupported channels or
/// sample rate, decode failure, [`AfpError::InputTooLarge`], and
/// [`AfpError::Timeout`] when a deadline is configured.
///
/// # Example
///
/// ```no_run
/// use audiofp::io::{DecodeLimits, decode_to_mono_report};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let report = decode_to_mono_report("song.mp3", DecodeLimits::default())?;
/// if report.stats.packets_skipped > 0 {
///     eprintln!(
///         "decoded with {} skipped packets — enroll with caution",
///         report.stats.packets_skipped
///     );
/// }
/// # Ok(()) }
/// ```
pub fn decode_to_mono_report<P: AsRef<Path>>(
    path: P,
    limits: DecodeLimits,
) -> Result<DecodeReport> {
    decode_to_mono_report_detailed(path, limits).0
}

/// [`decode_to_mono_report`], with the [`DecodeStats`] returned on failure
/// too, so that a rejected file can still be diagnosed (skipped packets,
/// container resets, truncation).
///
/// The first element is exactly what [`decode_to_mono_report`] returns. On
/// success the second equals the report's `stats`. On failure it holds what was
/// counted before the error, which is nothing if the error came before any
/// packet was read (missing file, unrecognised container, size limit).
///
/// # Example
///
/// ```no_run
/// use audiofp::io::{DecodeLimits, decode_to_mono_report_detailed};
///
/// let (result, stats) =
///     decode_to_mono_report_detailed("song.mp3", DecodeLimits::default().strict());
/// if result.is_err() {
///     eprintln!("rejected after {} of {} packets", stats.packets_skipped, stats.packets_total);
/// }
/// ```
pub fn decode_to_mono_report_detailed<P: AsRef<Path>>(
    path: P,
    limits: DecodeLimits,
) -> (Result<DecodeReport>, DecodeStats) {
    let mut stats = DecodeStats::default();
    let report =
        decode_file(path.as_ref(), &limits, None, &mut stats).map(|decoded| DecodeReport {
            samples: trim_capacity(decoded.samples),
            sample_rate: decoded.sample_rate,
            stats,
        });
    (report, stats)
}

fn decode_inner_report(
    path: &Path,
    mss: MediaSourceStream,
    hint: &Hint,
    limits: &DecodeLimits,
    deadline: Option<(std::time::Instant, std::time::Duration)>,
    down_to: Option<u32>,
    stats: &mut DecodeStats,
) -> Result<Decoded> {
    let &DecodeLimits {
        max_samples,
        integrity_mode,
        ..
    } = limits;
    let mut format: Box<dyn FormatReader> = symphonia::default::get_probe()
        .probe(
            hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| symphonia_failure(path, "probe", e))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| malformed(path, "no audio track"))?
        .clone();
    let track_id = track.id;

    let audio_params = match track.codec_params.as_ref() {
        Some(symphonia::core::codecs::CodecParameters::Audio(params)) => params,
        _ => {
            return Err(malformed(path, "no audio codec params"));
        }
    };

    let sample_rate = audio_params
        .sample_rate
        .ok_or_else(|| malformed(path, "missing sample rate"))?;
    // Reject a zero sample rate: it is never valid audio and would panic
    // the resampler (`SincResampler::new(0, _)`) downstream. Treat it as a
    // malformed container instead of crashing on untrusted input.
    if sample_rate == 0 {
        return Err(malformed(path, "sample rate is zero (malformed container)"));
    }

    // Reject an absurd declared channel count before building the decoder:
    // Symphonia's PCM decoder sizes its packet buffer as
    // `max_frames × channels` at construction, so a header claiming 65535
    // channels (AIFF, Matroska) costs hundreds of MB before a single packet
    // reaches the per-packet check below.
    if let Some(channels) = audio_params.channels.as_ref()
        && channels.count() > MAX_DECODE_CHANNELS
    {
        return Err(AfpError::UnsupportedChannels(channel_count_u16(
            channels.count(),
        )));
    }

    check_decoder_memory(path, audio_params)?;

    let codecs = symphonia::default::get_codecs();
    let decoder_factory = codecs
        .get_audio_decoder(audio_params.codec)
        .ok_or_else(|| decode_failure(path, ErrorKind::Unsupported, "unsupported codec"))?;
    let mut decoder = (decoder_factory.factory)(audio_params, &AudioDecoderOptions::default())
        .map_err(|e| symphonia_failure(path, "make decoder", e))?;

    let mut samples: Vec<f32> = Vec::new();
    // Native-rate samples decoded so far, and when they are being brought
    // down to `down_to`, the resampler with the packet it is fed next.
    let mut decoded_samples = 0_usize;
    let mut resampling: Option<(SincStream, Vec<f32>)> = None;

    let mut holes = Holes::new(format.as_ref(), &track);
    // Strict decoding fails on lost audio, so it has nothing to fill in.
    let mut silence = Silence {
        time_base: track.time_base,
        pending: 0,
        allowance: if integrity_mode { 0 } else { MAX_FILE_SILENCE },
        unmeasured: None,
        filled: 0,
    };
    // What the reader returned ahead of its turn.
    let mut upcoming = None;
    // The first codec feature that is missing.
    let mut unsupported = None;
    let mut truncated_eof = false;
    // The rate the decoded PCM is ACTUALLY at, taken from the decoder's
    // output spec on the first successfully decoded packet. The container
    // header can disagree with the codec (e.g. a patched MP4 `mp4a`
    // sample-entry rate vs the esds/AudioSpecificConfig rate), and
    // `SincResampler` must be driven by the real rate — otherwise the
    // returned buffer is mislabelled and `decode_to_mono_at` can take the
    // `sr == target_sr` pass-through on a false premise.
    let mut decoded_rate: Option<u32> = None;

    loop {
        // Wall-clock deadline: checked at the TOP of the loop so it also
        // covers iterations that `continue` early (non-audio packets,
        // `ResetRequired` resyncs). A multi-track file flooded with video
        // packets, or an Ogg whose pages all report `ResetRequired`, would
        // otherwise spin without the timeout ever firing.
        //
        // This is a *cooperative* deadline — it is only observed between
        // packets, so time spent inside a single `probe()`,
        // `next_packet()`, or `decode()` call (and the upsampling step in
        // `decode_to_mono_at_limited`) is not interruptible. A pathological
        // stream that hangs inside one of those calls can still exceed the
        // timeout; callers needing a hard wall-clock guarantee should run
        // the decode on a watchdog thread.
        if let Some((start, limit)) = deadline {
            let elapsed = start.elapsed();
            if elapsed > limit {
                return Err(timed_out(elapsed, limit));
            }
        }

        let packet = match upcoming.take().unwrap_or_else(|| format.next_packet()) {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                // The container ended mid-packet: the file is truncated. In
                // lenient mode that is audio lost without an error, so count
                // it as a skipped packet; a report on a file missing most of
                // its data used to look perfectly healthy.
                truncated_eof = true;
                stats.packets_skipped += 1;
                break;
            }
            // ResetRequired means the reader re-synced (e.g. after a seek
            // or a corrupt container header); retry the next packet.
            Err(SymphoniaError::ResetRequired) => {
                stats.resets += 1;
                continue;
            }
            Err(e) => {
                return Err(symphonia_failure(path, "next_packet", e));
            }
        };
        // Skip packets from tracks other than the selected default audio
        // track (multi-track files). Not counted: they are not part of
        // this stream, skipped or otherwise.
        if packet.track_id != track_id {
            continue;
        }
        stats.packets_total += 1;
        let rate = decoded_rate.unwrap_or(sample_rate);
        let missing = holes.inspect(&packet, || {
            let next = format.next_packet();
            let start = match &next {
                Ok(Some(next)) if next.track_id == track_id => Some(next.pts.get()),
                _ => None,
            };
            upcoming = Some(next);
            start
        });
        silence.owe(missing, rate, MAX_FILE_SILENCE);
        let recorded = holes.recorded(&packet);

        let decoded: GenericAudioBufferRef = match decoder.decode(&packet) {
            Ok(d) => d,
            // Mid-stream codec-parameter change (e.g. an AAC config
            // update or a track switch inside the container): the decoder
            // must be re-initialised before it can decode further
            // packets. Reset and retry the same packet once; a second
            // failure is fatal.
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                stats.resets += 1;
                match decoder.decode(&packet) {
                    Ok(d) => d,
                    Err(e) => {
                        return Err(symphonia_failure(path, "decode after reset", e));
                    }
                }
            }
            // `Unsupported` is what one wrong bit makes of an AAC packet: it
            // then asks for a feature that the decoder lacks. A file that really
            // needs it has no packet that decodes, which is an error below.
            Err(e @ (SymphoniaError::IoError(_) | SymphoniaError::Unsupported(_))) => {
                if integrity_mode {
                    return Err(symphonia_failure(path, "decode integrity", e));
                }
                stats.packets_skipped += 1;
                silence.owe_packet(&packet, recorded, rate);
                if let SymphoniaError::Unsupported(_) = e {
                    unsupported.get_or_insert(e);
                }
                continue;
            }
            Err(SymphoniaError::DecodeError(e)) => {
                if integrity_mode {
                    return Err(malformed(path, format!("decode integrity: {e}")));
                }
                stats.packets_skipped += 1;
                silence.owe_packet(&packet, recorded, rate);
                continue;
            }
            Err(e) => {
                return Err(symphonia_failure(path, "decode", e));
            }
        };

        // Inspect the decoded channel layout BEFORE allocating the f32
        // conversion buffer. `AudioBuffer::new(spec, capacity)` allocates
        // `capacity * channels` samples and (inside Symphonia) divides by
        // the channel count, so a packet reporting 0 channels would panic
        // and one reporting an absurd count would blow the memory budget by
        // that factor. The old code did both checks only after the
        // allocation.
        let n_chans = decoded.spec().channels().count();
        if n_chans == 0 {
            // Malformed / corrupt packet: fatal under `integrity_mode` like
            // any other per-packet failure, otherwise skipped and counted
            // (see `decode_to_mono_report`).
            if integrity_mode {
                return Err(malformed(
                    path,
                    "decode integrity: packet reports no channels",
                ));
            }
            stats.packets_skipped += 1;
            silence.owe_packet(&packet, recorded, rate);
            continue;
        }
        if n_chans > MAX_DECODE_CHANNELS {
            return Err(AfpError::UnsupportedChannels(channel_count_u16(n_chans)));
        }

        silence.measure(&packet, rate);
        holes.count_cut(&packet);

        // Bound decoded **mono** PCM growth before allocating conversion
        // storage. `max_samples` is documented in mono-frame units; the
        // transient multichannel conversion buffer is sized to the actual
        // packet frame count, not the decoder's reserved capacity.
        if let Some(limit) = max_samples {
            let next = decoded_samples
                .saturating_add(silence.pending)
                .saturating_add(decoded.frames());
            if next > limit {
                return Err(AfpError::InputTooLarge {
                    limit,
                    provided: next,
                });
            }
        }

        // Record the decoder's real output rate (once). A mid-stream rate
        // change is a codec reset we do not model; the first value stands.
        if decoded_rate.is_none() {
            let actual = decoded.spec().rate();
            if actual == 0 {
                if integrity_mode {
                    return Err(malformed(
                        path,
                        "decode integrity: packet reports a zero sample rate",
                    ));
                }
                stats.packets_skipped += 1;
                silence.owe_packet(&packet, recorded, rate);
                continue;
            }
            decoded_rate = Some(actual);
            resampling = down_to
                .filter(|&to| to < actual)
                .map(|to| (SincStream::new(actual, to), Vec::new()));
            // Growing by doubling can hold twice the samples a long file
            // needs. The declared length is only a hint from an untrusted
            // header, so it is capped, and a reservation that fails is left
            // to ordinary growth.
            let declared = track
                .num_frames
                .and_then(|frames| usize::try_from(frames).ok())
                .unwrap_or(0)
                .min(max_samples.unwrap_or(usize::MAX))
                .min(MAX_PRESIZED_SAMPLES);
            let expected = resampling
                .as_ref()
                .map_or(declared, |(stream, _)| stream.output_len(declared));
            let _ = samples.try_reserve_exact(expected);
        }

        // Convert individual samples with Symphonia's own conversion trait.
        // No duplicated capacity-sized or channel-multiplied f32 buffer.
        let gap = core::mem::take(&mut silence.pending);
        silence.filled += gap;
        decoded_samples = decoded_samples
            .saturating_add(gap)
            .saturating_add(decoded.frames());
        match &mut resampling {
            None => {
                samples.resize(samples.len() + gap, 0.0);
                append_decoded_mono(decoded, &mut samples);
            }
            Some((stream, block)) => {
                for start in (0..gap).step_by(SILENCE_BLOCK) {
                    block.clear();
                    block.resize(SILENCE_BLOCK.min(gap - start), 0.0);
                    stream.push(block, &mut samples);
                }
                block.clear();
                append_decoded_mono(decoded, block);
                stream.push(block, &mut samples);
            }
        }
    }

    // A truncated stream is counted already, and falls short of that length.
    let declared = track.num_frames.filter(|_| !truncated_eof);
    let missing = holes.missing_packets(declared);
    let cut = holes.packets_cut();
    stats.packets_skipped = stats
        .packets_skipped
        .saturating_add(missing)
        .saturating_add(cut);

    if integrity_mode {
        if truncated_eof {
            return Err(AfpError::io_with_path(
                path,
                std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated audio stream (unexpected end of container data)",
                ),
            ));
        }
        if stats.resets > 0 {
            return Err(AfpError::io_with_path(
                path,
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "discontinuous container stream ({} resync(s); chained Ogg is not decoded past the first logical stream)",
                        stats.resets
                    ),
                ),
            ));
        }
        if missing > 0 {
            return Err(malformed(
                path,
                format!("decode integrity: about {missing} packet(s) missing from a damaged file"),
            ));
        }
        if cut > 0 && holes.exact_length {
            return Err(malformed(
                path,
                format!(
                    "decode integrity: {cut} packet(s) after the length that the header declares"
                ),
            ));
        }
    }
    if decoded_samples == 0 && stats.packets_skipped > 0 {
        // Returning no samples would only fail later, as audio that is too
        // short to fingerprint.
        if let Some(e) = unsupported {
            return Err(symphonia_failure(path, "decode", e));
        }
        return Err(malformed(
            path,
            format!(
                "no packet could be decoded, {} skipped",
                stats.packets_skipped
            ),
        ));
    }

    // Prefer the decoder's actual output rate over the container-declared
    // one. They normally agree; when they do not (a mislabelled MP4/AAC
    // sample entry, a patched header) the container value would mislabel
    // the PCM and produce a duration and fingerprint pitch/speed error.
    // The real rate is what the samples are at, so it is authoritative.
    let mut sample_rate = decoded_rate.unwrap_or(sample_rate);
    if let (Some((stream, _)), Some(to)) = (resampling, down_to) {
        stream.finish(&mut samples);
        sample_rate = to;
    }
    Ok(Decoded {
        samples,
        sample_rate,
        silence: silence.filled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference downmix: the per-frame loop the plane-wise fast path must
    /// reproduce bit for bit.
    fn downmix_reference(planes: &[Vec<f32>]) -> Vec<f32> {
        let n = planes.len();
        let threshold = f32::MAX / n as f32;
        (0..planes[0].len())
            .map(|i| {
                let values: Vec<f32> = planes.iter().map(|p| p[i]).collect();
                if values.iter().any(|v| !v.is_finite() || v.abs() > threshold) {
                    (values.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64) as f32
                } else {
                    values.iter().fold(0.0_f32, |acc, &v| acc + v) / n as f32
                }
            })
            .collect()
    }

    #[test]
    fn plane_wise_downmix_matches_the_per_frame_reference() {
        use symphonia::core::audio::{AudioMut, AudioSpec, Channels};
        let mut x: u32 = 7;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as i32 as f32) / (i32::MAX as f32)
        };
        let ordinary: Vec<Vec<f32>> = (0..6).map(|_| (0..500).map(|_| next()).collect()).collect();
        let mut signed_zero = ordinary.clone();
        signed_zero[0][0] = -0.0;
        signed_zero[1][0] = -0.0;
        let mut huge = ordinary.clone();
        huge[1][7] = f32::MAX;
        huge[0][9] = f32::NAN;
        for planes in [
            &ordinary[..2],
            &ordinary[..6],
            &signed_zero[..2],
            &huge[..2],
            &huge[..6],
        ] {
            let spec = AudioSpec::new(8000, Channels::Discrete(planes.len() as u16));
            let mut buffer = AudioBuffer::<f32>::new(spec, 1024);
            buffer.resize(planes[0].len(), &vec![0.0; planes.len()]);
            for (c, plane) in planes.iter().enumerate() {
                buffer.plane_mut(c).unwrap().copy_from_slice(plane);
            }
            let mut actual = vec![0.25];
            append_decoded_mono(GenericAudioBufferRef::F32(&buffer), &mut actual);
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(actual[0], 0.25, "prior samples must survive");
            assert_eq!(bits(&actual[1..]), bits(&downmix_reference(planes)));
        }
    }

    #[test]
    fn every_decoded_sample_format_preserves_mono_values_and_frame_count() {
        use symphonia::core::audio::sample::{i24, u24};
        use symphonia::core::audio::{AudioSpec, Channels};
        macro_rules! check {
            ($type:ty, $variant:ident, $value:expr) => {{
                let value: $type = $value;
                let expected: f32 = value.into_sample();
                for channels in [1, 2] {
                    let spec = AudioSpec::new(8000, Channels::Discrete(channels));
                    let mut buffer = AudioBuffer::<$type>::new(spec, 1024);
                    buffer.resize(3, &vec![value; channels as usize]);
                    let mut actual = vec![0.125];
                    append_decoded_mono(GenericAudioBufferRef::$variant(&buffer), &mut actual);
                    assert_eq!(actual.len(), 4, "capacity must not become decoded length");
                    assert_eq!(actual[0], 0.125, "append must preserve prior packets");
                    assert_eq!(&actual[1..], &[expected; 3]);
                }
            }};
        }
        check!(u8, U8, 192);
        check!(u16, U16, 49152);
        check!(u24, U24, u24(12582912));
        check!(u32, U32, 3221225472);
        check!(i8, S8, -64);
        check!(i16, S16, -16384);
        check!(i24, S24, i24(-4194304));
        check!(i32, S32, -1073741824);
        check!(f32, F32, 0.375);
        check!(f64, F64, -0.375);
    }

    /// Resampling while decoding must give what decoding the whole file and
    /// resampling it afterwards does, up or down, to the bit.
    #[cfg(all(feature = "std-wav", feature = "std-mp3", feature = "std-flac"))]
    #[test]
    fn decoding_at_a_rate_equals_resampling_the_decoded_file() {
        let asset = |name: &str| format!("{}/tests/assets/{name}", env!("CARGO_MANIFEST_DIR"));
        for name in ["freak.wav", "galway_stereo.flac", "freak_11025hz.mp3"] {
            let (native, rate) = decode_to_mono(asset(name)).unwrap();
            for target in [5_000, 8_000, 11_025, 16_000] {
                let got = decode_to_mono_at(asset(name), target).unwrap();
                let want = SincResampler::new(rate, target).process(&native);
                assert!(got.len() > 10_000);
                assert!(
                    got.len() == want.len()
                        && got
                            .iter()
                            .zip(&want)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name} at {target} Hz"
                );
            }
            // `max_samples` still counts native-rate samples.
            let limits = |max| DecodeLimits {
                max_samples: Some(max),
                ..DecodeLimits::default()
            };
            assert!(decode_to_mono_at_limited(asset(name), 5_000, limits(native.len())).is_ok());
            assert!(matches!(
                decode_to_mono_at_limited(asset(name), 5_000, limits(native.len() - 1)),
                Err(AfpError::InputTooLarge { limit, .. }) if limit == native.len() - 1
            ));
        }
    }

    /// A path for a temporary file that no other test uses.
    #[cfg(any(
        feature = "std-wav",
        feature = "std-mp3",
        feature = "std-flac",
        feature = "std-ogg"
    ))]
    fn temp_path(ext: &str) -> std::path::PathBuf {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("audiofp-decoder-{}-{n}.{ext}", std::process::id()))
    }

    #[cfg(feature = "std-wav")]
    mod wav_tests {
        use super::*;
        use core::f32::consts::PI;

        /// Write a WAV file of interleaved `samples`.
        fn write_wav<S: hound::Sample>(
            spec: hound::WavSpec,
            samples: impl IntoIterator<Item = S>,
        ) -> std::path::PathBuf {
            let path = temp_path("wav");
            let mut writer = hound::WavWriter::create(&path, spec).unwrap();
            for sample in samples {
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
            path
        }

        fn int_spec(channels: u16, sample_rate: u32, bits_per_sample: u16) -> hound::WavSpec {
            hound::WavSpec {
                channels,
                sample_rate,
                bits_per_sample,
                sample_format: hound::SampleFormat::Int,
            }
        }

        fn float_spec(channels: u16, sample_rate: u32) -> hound::WavSpec {
            hound::WavSpec {
                sample_format: hound::SampleFormat::Float,
                ..int_spec(channels, sample_rate, 32)
            }
        }

        /// `len` frames of a full-scale 440 Hz tone, the same on every channel
        /// so that the downmix changes nothing.
        fn tone(channels: u16, sr: u32, len: usize) -> impl Iterator<Item = f32> {
            (0..len).flat_map(move |i| {
                let s = libm::sinf(2.0 * PI * 440.0 * i as f32 / sr as f32);
                (0..channels).map(move |_| s)
            })
        }

        fn write_test_wav(channels: u16, sr: u32, len: usize) -> std::path::PathBuf {
            let amp = (i16::MAX as f32) * 0.5;
            let samples = tone(channels, sr, len).map(|s| (s * amp) as i16);
            write_wav(int_spec(channels, sr, 16), samples)
        }

        /// A WAV read through a FIFO must decode to what the file itself
        /// decodes to. The header preflight used to rewind its input
        /// unconditionally, which fails on a pipe with "Illegal seek", so
        /// no pipe could be decoded at all.
        #[cfg(unix)]
        #[test]
        fn a_wav_arriving_through_a_fifo_decodes_like_the_file() {
            let wav = write_test_wav(2, 8_000, 20_000);
            let want = decode_to_mono(&wav).unwrap();
            let bytes = std::fs::read(&wav).unwrap();
            std::fs::remove_file(&wav).ok();

            let fifo = wav.with_extension("fifo.wav");
            let made = std::process::Command::new("mkfifo").arg(&fifo).status();
            if !made.is_ok_and(|status| status.success()) {
                // No `mkfifo` on this machine: nothing to test with.
                return;
            }
            let writer = std::thread::spawn({
                let fifo = fifo.clone();
                move || {
                    use std::io::Write;
                    // A decode that fails early closes the pipe under us;
                    // the assertion below reports that, not this thread.
                    if let Ok(mut pipe) = std::fs::OpenOptions::new().write(true).open(&fifo) {
                        let _ = pipe.write_all(&bytes);
                    }
                }
            });
            let got = decode_to_mono(&fifo);
            writer.join().unwrap();
            std::fs::remove_file(&fifo).ok();

            let got = got.expect("a WAV through a pipe must decode");
            assert_eq!(got.1, want.1);
            assert!(got.0 == want.0, "pipe and file decode differ");
        }

        /// A FIFO at a fresh path, or `None` where there is no `mkfifo`.
        #[cfg(unix)]
        fn make_fifo() -> Option<std::path::PathBuf> {
            let fifo = temp_path("fifo.wav");
            let made = std::process::Command::new("mkfifo").arg(&fifo).status();
            made.is_ok_and(|status| status.success()).then_some(fifo)
        }

        #[cfg(unix)]
        #[test]
        fn a_fifo_nobody_writes_to_times_out() {
            use std::os::unix::fs::OpenOptionsExt;

            let Some(fifo) = make_fifo() else { return };
            // Zero gives up before the helper thread has reached its `open`.
            for limit in [0, 60] {
                let limits =
                    DecodeLimits::default().with_timeout(std::time::Duration::from_millis(limit));
                match decode_to_mono_limited(&fifo, limits) {
                    Err(AfpError::Timeout { limit_ms, .. }) => assert_eq!(limit_ms, limit),
                    other => panic!("expected a timeout, got {other:?}"),
                }
                // The helper thread is gone: the FIFO has no reader, so it
                // cannot be opened for writing without blocking.
                let has_reader = || {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .custom_flags(libc::O_NONBLOCK)
                        .open(&fifo)
                        .is_ok()
                };
                let gone = (0..200).any(|_| {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    !has_reader()
                });
                assert!(gone, "a thread still waits on the FIFO");
            }
            std::fs::remove_file(&fifo).ok();
        }

        #[cfg(unix)]
        #[test]
        fn a_fifo_with_a_late_writer_decodes_within_the_deadline() {
            let Some(fifo) = make_fifo() else { return };
            let wav = write_test_wav(1, 8_000, 20_000);
            let want = decode_to_mono(&wav).unwrap();
            let bytes = std::fs::read(&wav).unwrap();
            std::fs::remove_file(&wav).ok();
            let writer = std::thread::spawn({
                let fifo = fifo.clone();
                move || {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    std::fs::write(&fifo, &bytes)
                }
            });
            let limits = DecodeLimits::default().with_timeout(std::time::Duration::from_secs(60));
            let got = decode_to_mono_limited(&fifo, limits).unwrap();
            writer.join().unwrap().unwrap();
            std::fs::remove_file(&fifo).ok();
            assert!(got == want, "pipe and file decode differ");
        }

        /// The reader of a file on a disk that fails part-way through.
        struct FailingDisk {
            file: std::io::Cursor<Vec<u8>>,
            readable: u64,
        }

        impl std::io::Read for FailingDisk {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.file.position() >= self.readable {
                    let kind = std::io::ErrorKind::PermissionDenied;
                    return Err(std::io::Error::new(kind, "the disk said no"));
                }
                self.file.read(buf)
            }
        }

        impl std::io::Seek for FailingDisk {
            fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
                self.file.seek(to)
            }
        }

        impl symphonia::core::io::MediaSource for FailingDisk {
            fn is_seekable(&self) -> bool {
                true
            }

            fn byte_len(&self) -> Option<u64> {
                Some(self.file.get_ref().len() as u64)
            }
        }

        #[test]
        fn a_failed_read_is_the_source_of_the_decode_error() {
            use std::error::Error as _;

            let path = write_test_wav(1, 8_000, 400_000);
            let bytes = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).ok();
            let disk = FailingDisk {
                file: std::io::Cursor::new(bytes),
                readable: 100_000,
            };
            let mss = MediaSourceStream::new(Box::new(disk), Default::default());
            let mut stats = DecodeStats::default();
            let failed = decode_inner_report(
                &path,
                mss,
                &Hint::new(),
                &DecodeLimits::default(),
                None,
                None,
                &mut stats,
            );
            let error = failed.unwrap_err();

            // The kind is that of the read that failed.
            let AfpError::Io(io) = &error else {
                panic!("expected an I/O error, got {error:?}");
            };
            assert_eq!(io.kind, ErrorKind::PermissionDenied);
            assert_eq!(io.source.kind(), ErrorKind::PermissionDenied);
            let text = format!(
                "io error at {}: next_packet: the disk said no",
                path.display()
            );
            assert_eq!(error.to_string(), text);

            // The error that caused it is one step further down.
            let cause = error.source().and_then(|decode| decode.source());
            let cause = cause.and_then(|cause| cause.downcast_ref::<std::io::Error>());
            assert_eq!(
                cause.map(std::io::Error::kind),
                Some(std::io::ErrorKind::PermissionDenied)
            );
            assert!(stats.packets_total > 0, "{stats:?}");
        }

        #[test]
        fn a_file_that_is_not_audio_is_unsupported() {
            use std::error::Error as _;

            let path = temp_path("wav");
            for len in [40, 400, 40_000] {
                let text = b"this is not audio at all, only some text";
                std::fs::write(&path, text.repeat(len / text.len())).unwrap();
                let error = decode_to_mono(&path).unwrap_err();
                let AfpError::Io(io) = &error else {
                    panic!("expected an I/O error, got {error:?}");
                };
                assert_eq!(io.kind, ErrorKind::Unsupported, "{len} bytes: {error}");
                assert!(io.source.source().is_none(), "no read failed: {error}");
            }
            std::fs::remove_file(&path).ok();
        }

        /// The failure path of `decode_to_mono_report` drops the counters;
        /// `_detailed` keeps them.
        #[test]
        fn detailed_report_keeps_the_stats_of_a_rejected_file() {
            let strict = DecodeLimits::default().strict();
            let path = write_test_wav(1, 8_000, 32_000);
            let bytes = std::fs::read(&path).unwrap();
            std::fs::write(&path, &bytes[..bytes.len() / 4]).unwrap();
            let plain = decode_to_mono_report(&path, strict).unwrap_err();
            let (detailed, stats) = decode_to_mono_report_detailed(&path, strict);
            assert_eq!(detailed.unwrap_err().to_string(), plain.to_string());
            assert!(
                stats.packets_total > 0 && stats.packets_skipped > 0,
                "{stats:?}"
            );

            // A file that decodes: the same report, and its own stats beside it.
            let plain = decode_to_mono_report(&path, DecodeLimits::default()).unwrap();
            let (detailed, stats) = decode_to_mono_report_detailed(&path, DecodeLimits::default());
            let detailed = detailed.unwrap();
            std::fs::remove_file(&path).ok();
            assert!(detailed.samples == plain.samples);
            assert_eq!(detailed.sample_rate, plain.sample_rate);
            assert_eq!((detailed.stats, stats), (plain.stats, plain.stats));

            // An error before any packet is read leaves nothing counted.
            let (missing, stats) =
                decode_to_mono_report_detailed("/nonexistent/audiofp.wav", strict);
            assert!(missing.is_err());
            assert_eq!(stats, DecodeStats::default());
        }

        /// The decode buffer grows by doubling; what reaches the caller
        /// must not carry that growth's slack with it.
        #[test]
        fn decoded_samples_arrive_without_growth_slack() {
            let within = |v: &Vec<f32>| v.capacity() <= v.len() + v.len() / 8;

            let wav = write_test_wav(1, 8_000, 100_000);
            let (samples, _) = decode_to_mono(&wav).unwrap();
            assert_eq!(samples.len(), 100_000);
            assert!(within(&samples), "capacity {}", samples.capacity());

            let report = decode_to_mono_report(&wav, DecodeLimits::default()).unwrap();
            assert!(within(&report.samples), "{}", report.samples.capacity());

            // Same rate: the native buffer is returned as is.
            let same_rate = decode_to_mono_at(&wav, 8_000).unwrap();
            assert!(within(&same_rate), "capacity {}", same_rate.capacity());
            std::fs::remove_file(&wav).ok();
        }

        #[test]
        fn open_missing_file_returns_io_error() {
            let res = decode_to_mono("/nonexistent/path/that/does/not/exist.wav");
            match res {
                Err(AfpError::Io(_)) => {}
                other => panic!("expected Io error, got {other:?}"),
            }
        }

        #[test]
        fn round_trip_mono_wav() {
            let path = write_test_wav(1, 8_000, 8_000);
            let result = decode_to_mono(&path);
            std::fs::remove_file(&path).ok();
            let (samples, sr) = result.unwrap();
            assert_eq!(sr, 8_000);
            assert_eq!(samples.len(), 8_000);

            // 16-bit truncation introduces ~3e-5 error; allow a generous bound.
            let expected = libm::sinf(2.0 * PI * 440.0 * 100.0 / 8_000.0) * 0.5;
            assert!(
                (samples[100] - expected).abs() < 0.01,
                "sample[100] = {}, expected ≈ {expected}",
                samples[100]
            );
        }

        #[test]
        fn stereo_wav_downmixes_to_mono() {
            // Both channels are identical so downmix should be the same signal.
            let path = write_test_wav(2, 16_000, 16_000);
            let result = decode_to_mono(&path);
            std::fs::remove_file(&path).ok();
            let (samples, sr) = result.unwrap();
            assert_eq!(sr, 16_000);
            assert_eq!(samples.len(), 16_000);

            let expected = libm::sinf(2.0 * PI * 440.0 * 200.0 / 16_000.0) * 0.5;
            assert!((samples[200] - expected).abs() < 0.01);
        }

        #[test]
        fn decode_to_mono_at_resamples() {
            let path = write_test_wav(1, 16_000, 16_000); // 1 sec @ 16 kHz
            let result = decode_to_mono_at(&path, 8_000);
            std::fs::remove_file(&path).ok();
            let samples = result.unwrap();
            // 16k → 8k means roughly half as many samples.
            assert!(
                (samples.len() as i64 - 8_000).abs() < 16,
                "resampled len = {}",
                samples.len()
            );
        }

        #[test]
        fn decode_to_mono_at_passthrough_when_rates_match() {
            let path = write_test_wav(1, 8_000, 4_000);
            let result = decode_to_mono_at(&path, 8_000);
            std::fs::remove_file(&path).ok();
            let samples = result.unwrap();
            assert_eq!(samples.len(), 4_000);
        }

        #[test]
        fn unknown_extension_still_decodes() {
            // Symphonia probes magic bytes too, so an extensionless file still
            // works as long as it's a recognised format.
            let path = write_test_wav(1, 8_000, 4_000);
            let renamed = path.with_extension("");
            std::fs::rename(&path, &renamed).unwrap();

            let result = decode_to_mono(&renamed);
            std::fs::remove_file(&renamed).ok();

            let (samples, sr) = match result {
                Ok(v) => v,
                Err(e) => panic!("decode without extension failed: {e}"),
            };
            assert_eq!(sr, 8_000);
            assert_eq!(samples.len(), 4_000);
        }

        /// Ensure the public APIs don't hold onto the file handle past
        /// successful decode (otherwise removing the file would fail on
        /// Windows; on Unix it would leak a descriptor).
        #[test]
        fn temp_file_can_be_deleted_after_decode() {
            let path = write_test_wav(1, 8_000, 1_000);
            decode_to_mono(&path).unwrap();
            // Should not error out.
            std::fs::remove_file(&path).unwrap();
        }

        fn write_test_wav_float(channels: u16, sr: u32, len: usize) -> std::path::PathBuf {
            write_wav(
                float_spec(channels, sr),
                tone(channels, sr, len).map(|s| s * 0.5),
            )
        }

        #[test]
        fn float_wav_decodes_with_higher_precision() {
            let path = write_test_wav_float(1, 16_000, 4_000);
            let result = decode_to_mono(&path);
            std::fs::remove_file(&path).ok();
            let (samples, sr) = result.unwrap();
            assert_eq!(sr, 16_000);
            assert_eq!(samples.len(), 4_000);
            // 32-bit float should give near-exact reconstruction.
            let expected = libm::sinf(2.0 * PI * 440.0 * 100.0 / 16_000.0) * 0.5;
            assert!(
                (samples[100] - expected).abs() < 1e-6,
                "sample[100] = {}, expected {expected}",
                samples[100]
            );
        }

        #[test]
        fn high_sample_rate_preserved() {
            let path = write_test_wav(1, 48_000, 4_800);
            let result = decode_to_mono(&path);
            std::fs::remove_file(&path).ok();
            let (samples, sr) = result.unwrap();
            assert_eq!(sr, 48_000);
            assert_eq!(samples.len(), 4_800);
        }

        #[test]
        fn decode_to_mono_at_handles_upsample() {
            let path = write_test_wav(1, 8_000, 4_000);
            let result = decode_to_mono_at(&path, 16_000);
            std::fs::remove_file(&path).ok();
            let samples = result.unwrap();
            // 8k → 16k should give roughly 2× samples.
            assert!(
                (samples.len() as i64 - 8_000).abs() < 16,
                "upsampled len = {}",
                samples.len()
            );
        }

        #[test]
        fn capped_rejects_oversized_file_with_input_too_large() {
            let path = write_test_wav(1, 8_000, 8_000);
            let meta_len = std::fs::metadata(&path).unwrap().len();
            assert!(meta_len > 100, "expected a non-trivial wav, got {meta_len}");
            let err = decode_to_mono_limited(&path, DecodeLimits::bytes(100)).unwrap_err();
            std::fs::remove_file(&path).ok();
            match err {
                AfpError::InputTooLarge { limit, provided } => {
                    assert_eq!(limit, 100);
                    assert_eq!(provided, usize::try_from(meta_len).unwrap());
                }
                other => panic!("expected InputTooLarge, got {other:?}"),
            }
        }

        #[test]
        fn capped_accepts_file_under_byte_limit() {
            let path = write_test_wav(1, 8_000, 1_000);
            let meta_len = std::fs::metadata(&path).unwrap().len();
            let (samples, sr) =
                decode_to_mono_limited(&path, DecodeLimits::bytes(meta_len)).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(sr, 8_000);
            assert_eq!(samples.len(), 1_000);
        }

        #[test]
        fn limited_rejects_when_decoded_samples_exceed_cap() {
            let path = write_test_wav(1, 8_000, 4_000);
            let err = decode_to_mono_limited(&path, DecodeLimits::samples(100)).unwrap_err();
            std::fs::remove_file(&path).ok();
            assert!(
                matches!(err, AfpError::InputTooLarge { limit: 100, .. }),
                "got {err:?}"
            );
        }

        #[test]
        fn limited_both_caps_small_file_ok() {
            let path = write_test_wav(1, 8_000, 500);
            let meta_len = std::fs::metadata(&path).unwrap().len();
            let (samples, sr) =
                decode_to_mono_limited(&path, DecodeLimits::both(meta_len, 500)).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(sr, 8_000);
            assert_eq!(samples.len(), 500);
        }

        // -- integrity mode tests --

        /// Create a WAV file and corrupt some bytes in the data section.
        /// WAV header is 44 bytes for standard PCM; corrupting bytes well
        /// past that ensures we hit the data region, not the header.
        fn write_corrupt_wav(sr: u32, len: usize) -> std::path::PathBuf {
            let path = write_test_wav(1, sr, len);
            // The data of a 16-bit mono WAV starts at byte 44.
            let mut bytes = std::fs::read(&path).unwrap();
            let mid = bytes.len() / 2;
            bytes[mid..].iter_mut().take(64).for_each(|b| *b = 0xFF);
            std::fs::write(&path, &bytes).unwrap();
            path
        }

        #[test]
        fn strict_builder_sets_integrity_mode() {
            let limits = DecodeLimits::default().strict();
            assert!(limits.integrity_mode);

            let limits2 = DecodeLimits::both(1_000_000, 480_000).strict();
            assert!(limits2.integrity_mode);
            assert_eq!(limits2.max_bytes, 1_000_000);
            assert_eq!(limits2.max_samples, Some(480_000));
        }

        /// Raw PCM carries no checksum, so damaged sample bytes are
        /// undetectable: both the lenient and the strict mode decode them as
        /// (garbage) audio of the full length. (These two tests used to accept
        /// every outcome; the per-packet integrity path is exercised with a
        /// damaged MP3 by `integrity_mode_fails_on_a_damaged_mp3`.)
        #[test]
        fn damaged_pcm_bytes_decode_in_both_modes() {
            let path = write_corrupt_wav(8_000, 8_000);
            let lenient = decode_to_mono_report(&path, DecodeLimits::default());
            let strict = decode_to_mono_limited(&path, DecodeLimits::default().strict());
            std::fs::remove_file(&path).ok();
            let lenient = lenient.expect("lenient decode");
            assert_eq!(lenient.samples.len(), 8_000);
            assert_eq!(lenient.stats.packets_skipped, 0);
            assert_eq!(strict.expect("strict decode").0.len(), 8_000);
        }

        /// A `fmt ` chunk with 0 bits per sample cannot initialise the codec,
        /// in either mode.
        #[test]
        fn mangled_format_is_rejected_in_both_modes() {
            let path = write_test_wav(1, 8_000, 8_000);
            let mut bytes = std::fs::read(&path).unwrap();
            // Verify this is a RIFF WAV with "fmt " at offset 12.
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
            // bits_per_sample is at byte 34 in a standard 16-byte fmt chunk.
            bytes[34] = 0;
            bytes[35] = 0;
            std::fs::write(&path, &bytes).unwrap();
            let lenient = decode_to_mono_limited(&path, DecodeLimits::default());
            let strict = decode_to_mono_limited(&path, DecodeLimits::default().strict());
            std::fs::remove_file(&path).ok();
            assert!(lenient.is_err(), "mangled format should fail: {lenient:?}");
            assert!(strict.is_err(), "mangled format should fail: {strict:?}");
        }

        #[test]
        fn timeout_zero_duration_returns_timeout_error() {
            // A zero-duration timeout should fire immediately on the first packet.
            let path = write_test_wav(1, 44100, 44100); // 1s of audio
            let limits = DecodeLimits::default().with_timeout(std::time::Duration::from_nanos(0));
            let result = decode_to_mono_limited(&path, limits);
            std::fs::remove_file(&path).ok();
            match result {
                Err(AfpError::Timeout {
                    elapsed_ms: _,
                    limit_ms,
                }) => {
                    assert_eq!(limit_ms, 0);
                }
                other => panic!("expected Timeout error, got: {other:?}"),
            }
        }

        #[test]
        fn timeout_generous_succeeds() {
            // A generous timeout should not interfere with normal decoding.
            let path = write_test_wav(1, 44100, 44100); // 1s of audio
            let limits = DecodeLimits::default().with_timeout(std::time::Duration::from_secs(60));
            let result = decode_to_mono_limited(&path, limits);
            std::fs::remove_file(&path).ok();
            assert!(result.is_ok(), "generous timeout should not fire");
            let (samples, sr) = result.unwrap();
            assert_eq!(sr, 44100);
            assert!(!samples.is_empty());
        }

        #[test]
        fn with_timeout_builder_sets_field() {
            let limits = DecodeLimits::both(1_000_000, 480_000)
                .with_timeout(std::time::Duration::from_secs(30));
            assert_eq!(limits.timeout, Some(std::time::Duration::from_secs(30)));
            assert_eq!(limits.max_bytes, 1_000_000);
            assert_eq!(limits.max_samples, Some(480_000));
        }

        /// Write a valid mono WAV then zero out the sample-rate field in the
        /// `fmt ` chunk (bytes 24..28 of a canonical PCM WAV). Produces a
        /// container that claims `sample_rate = 0`.
        fn write_zero_rate_wav(len: usize) -> std::path::PathBuf {
            let path = write_test_wav(1, 8_000, len);
            let mut bytes = std::fs::read(&path).unwrap();
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
            assert_eq!(&bytes[12..16], b"fmt ");
            // sample rate is the little-endian u32 at offset 24.
            bytes[24..28].copy_from_slice(&0u32.to_le_bytes());
            std::fs::write(&path, &bytes).unwrap();
            path
        }

        // Regression (A3): a container reporting `sample_rate = 0` used to flow
        // into `decode_to_mono_at` and panic inside `SincResampler::new(0, _)`.
        // It must now surface as an error, never a panic.
        #[test]
        fn zero_sample_rate_returns_error_not_panic() {
            let path = write_zero_rate_wav(1_000);
            // `decode_to_mono_at` is the path that resamples and would have
            // constructed `SincResampler::new(0, target)`.
            let result = std::panic::catch_unwind(|| decode_to_mono_at(&path, 8_000));
            std::fs::remove_file(&path).ok();
            match result {
                Err(_) => panic!("decode_to_mono_at panicked on zero sample rate"),
                Ok(Ok(_)) => panic!("zero sample rate should not decode successfully"),
                Ok(Err(e)) => {
                    // Either the new explicit zero-rate rejection or an earlier
                    // probe/codec rejection is acceptable — the invariant is
                    // "error, not panic".
                    let msg = e.to_string();
                    assert!(
                        msg.contains("sample rate") || matches!(e, AfpError::Io(_)),
                        "unexpected error for zero sample rate: {e:?}"
                    );
                }
            }
        }

        // Regression (A3): the plain (non-resampling) decode path must also
        // reject a zero sample rate instead of returning `(samples, 0)` for
        // callers to divide by.
        #[test]
        fn zero_sample_rate_plain_decode_errors() {
            let path = write_zero_rate_wav(1_000);
            let result = std::panic::catch_unwind(|| decode_to_mono(&path));
            std::fs::remove_file(&path).ok();
            match result {
                Err(_) => panic!("decode_to_mono panicked on zero sample rate"),
                Ok(Ok((_, sr))) => panic!("zero sample rate should not succeed, got sr={sr}"),
                Ok(Err(_)) => {} // expected
            }
        }

        // Regression (H3): `decode_to_mono_at_limited` must enforce
        // `max_samples` against the *projected* post-resample length before
        // allocating the upsampled buffer. A low-rate file upsampled to a much
        // higher target can legally exceed the cap even when the native-rate
        // decode is under it.
        #[test]
        fn resample_limit_enforced_on_projected_length() {
            // 1000 samples at 8 kHz. Native decode is under the cap...
            let path = write_test_wav(1, 8_000, 1_000);
            // ...but upsampling 8k → 48k projects 6000 samples, over the cap.
            let limits = DecodeLimits::samples(1_500);
            let result = decode_to_mono_at_limited(&path, 48_000, limits);
            std::fs::remove_file(&path).ok();
            match result {
                Err(AfpError::InputTooLarge { limit, provided }) => {
                    assert_eq!(limit, 1_500);
                    // Projected = ceil(1000 * 48000 / 8000) = 6000.
                    assert_eq!(provided, 6_000, "should report the projected length");
                }
                other => panic!("expected InputTooLarge with projected length, got {other:?}"),
            }
        }

        // Companion to the above: when the projected length is under the cap,
        // the resample proceeds normally.
        #[test]
        fn resample_limit_allows_when_projected_under_cap() {
            let path = write_test_wav(1, 8_000, 1_000);
            // 8k → 16k projects 2000 samples; cap of 4000 leaves headroom.
            let limits = DecodeLimits::samples(4_000);
            let result = decode_to_mono_at_limited(&path, 16_000, limits);
            std::fs::remove_file(&path).ok();
            let samples = result.expect("projected length under cap should succeed");
            assert!(
                (samples.len() as i64 - 2_000).abs() < 16,
                "resampled len = {}",
                samples.len()
            );
        }

        /// A byte-only cap (`max_samples = None`) must still bound the
        /// post-resample buffer: the source rate is container-declared, so an
        /// upsample can otherwise expand a tiny file without limit.
        #[test]
        fn resample_amplification_bounded_without_max_samples() {
            // 1 Hz declared rate, 1000 samples → 48 kHz projects 48_000_000
            // samples, over the 28.8M hard default cap — and this is the
            // `max_samples = None` path, so nothing else bounds it.
            let path = write_test_wav(1, 1, 1_000);
            let limits = DecodeLimits::bytes(10_000); // byte-only: max_samples None
            let result = decode_to_mono_at_limited(&path, 48_000, limits);
            std::fs::remove_file(&path).ok();
            match result {
                Err(AfpError::InputTooLarge { provided, .. }) => {
                    assert!(
                        provided > 48_000 * 60 * 10,
                        "projected {provided} should exceed the default cap"
                    );
                }
                // The WAV writer may refuse a 1 Hz header on some platforms;
                // an Io/Config error is equally acceptable — the contract
                // under test is "never returns an unbounded buffer".
                Err(AfpError::Io(_)) | Err(AfpError::Config(_)) => {}
                other => panic!("expected a bounded rejection, got {other:?}"),
            }
        }

        /// Without `max_samples`, a long file must survive any ordinary
        /// rate change: a one-hour 8001 Hz → 8000 Hz decode used to fail
        /// against the fixed 10-minute-at-48-kHz ceiling even though a
        /// downsample cannot grow the buffer.
        #[test]
        fn resample_cap_scales_with_the_native_decode() {
            let one_hour_8k = 8_000 * 3_600;
            // Downsample / mild upsample of a long file: the cap tracks the
            // native length, so the projection always fits.
            assert!(resample_cap(one_hour_8k, None) >= one_hour_8k);
            assert!(resample_cap(one_hour_8k, None) >= one_hour_8k * 6);
            // Short files keep the fixed floor.
            assert_eq!(resample_cap(1_000, None), DEFAULT_MAX_RESAMPLED_SAMPLES);
            // A crafted 1 Hz header asks for 48 000× growth and stays bounded.
            assert!(1_000 * 48_000 > resample_cap(1_000, None));
            // An explicit cap always wins.
            assert_eq!(resample_cap(one_hour_8k, Some(1_500)), 1_500);
        }

        // -- DecodeReport observability --

        /// A WAV whose `data` chunk claims more bytes than the file holds:
        /// the lenient decode keeps what is there, and the report says audio
        /// is missing (it used to read `packets_skipped: 0`).
        #[test]
        fn report_flags_a_truncated_file() {
            let path = write_test_wav(1, 8_000, 32_000);
            let bytes = std::fs::read(&path).unwrap();
            std::fs::write(&path, &bytes[..bytes.len() / 4]).unwrap();
            let report = decode_to_mono_report(&path, DecodeLimits::default());
            let strict = decode_to_mono_limited(&path, DecodeLimits::default().strict());
            std::fs::remove_file(&path).ok();
            let report = report.expect("lenient decode keeps the audio that is there");
            assert!(!report.samples.is_empty() && report.samples.len() < 32_000);
            assert!(report.stats.packets_skipped > 0, "{:?}", report.stats);
            assert!(strict.is_err(), "integrity mode rejects a truncated file");
        }

        #[test]
        fn report_matches_limited_on_healthy_file() {
            // On a healthy file the report path must agree byte-for-byte with
            // the plain path, with zero skips and a sane packet count.
            let path = write_test_wav(1, 8_000, 8_000);
            let (plain_samples, plain_sr) =
                decode_to_mono_limited(&path, DecodeLimits::default()).unwrap();
            let report = decode_to_mono_report(&path, DecodeLimits::default()).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(report.samples, plain_samples, "report must not change PCM");
            assert_eq!(report.sample_rate, plain_sr);
            assert!(
                report.stats.packets_total > 0,
                "healthy file must inspect packets"
            );
            assert_eq!(
                report.stats.packets_skipped, 0,
                "healthy file must skip nothing"
            );
        }

        #[test]
        fn stereo_sample_cap_counts_mono_output_frames() {
            let path = write_test_wav(2, 8_000, 16);
            let result = decode_to_mono_limited(&path, DecodeLimits::samples(16));
            std::fs::remove_file(&path).ok();
            let (samples, _) = result.expect("16 stereo frames should yield 16 mono samples");
            assert_eq!(samples.len(), 16);
        }

        #[test]
        fn strict_mode_rejects_truncated_wav_declared_length() {
            let path = write_truncated_wav();
            let limits = DecodeLimits::both(1_000_000, 10_000).strict();
            let err = decode_to_mono_report(&path, limits).unwrap_err();
            std::fs::remove_file(&path).ok();
            match err {
                AfpError::Io(e) => {
                    let msg = e.source.to_string();
                    assert!(
                        e.source.kind() == std::io::ErrorKind::UnexpectedEof
                            || msg.contains("truncated")
                            || msg.contains("chunk length exceeds")
                            || msg.contains("malformed"),
                        "got {e}"
                    );
                }
                other => panic!("expected malformed/truncated Io error, got {other:?}"),
            }
        }

        #[test]
        fn float_max_stereo_downmix_stays_finite() {
            let path = write_float_max_stereo_wav();
            let limits = DecodeLimits::default().strict();
            let report = decode_to_mono_report(&path, limits).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(report.samples.len(), 1);
            assert!(
                report.samples[0].is_finite(),
                "downmix must not overflow to infinity, got {}",
                report.samples[0]
            );
            assert!(
                (report.samples[0] - f32::MAX).abs() < 1.0,
                "expected average near f32::MAX, got {}",
                report.samples[0]
            );
        }

        #[test]
        fn overflow_channel_wav_preflight_rejects_without_panic() {
            let path = write_overflow_channel_wav_header();
            let result = std::panic::catch_unwind(|| {
                decode_to_mono_limited(
                    &path,
                    DecodeLimits::both(10_000, 1)
                        .strict()
                        .with_timeout(std::time::Duration::from_millis(500)),
                )
            });
            std::fs::remove_file(&path).ok();
            match result {
                Err(_) => panic!("65535-channel wav must not panic"),
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    assert!(
                        msg.contains("channels")
                            || msg.contains("unsupported")
                            || matches!(e, AfpError::UnsupportedChannels(_)),
                        "unexpected error: {e:?}"
                    );
                }
                Ok(Ok(_)) => panic!("pathological header should not decode successfully"),
            }
        }

        fn write_truncated_wav() -> std::path::PathBuf {
            let path = write_test_wav(1, 8_000, 1152);
            let mut bytes = std::fs::read(&path).unwrap();
            let declared_data = 8000u32;
            bytes[40..44].copy_from_slice(&declared_data.to_le_bytes());
            let riff_size = (bytes.len() - 8) as u32;
            bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            std::fs::write(&path, &bytes).unwrap();
            path
        }

        fn write_float_max_stereo_wav() -> std::path::PathBuf {
            write_wav(float_spec(2, 8_000), [f32::MAX, f32::MAX])
        }

        fn write_test_wav_bits(
            channels: u16,
            sr: u32,
            len: usize,
            bits: u16,
        ) -> std::path::PathBuf {
            let max = (1_i64 << (bits - 1)) - 1;
            let samples = tone(channels, sr, len).map(|s| (s * max as f32 * 0.5) as i32);
            write_wav(int_spec(channels, sr, bits), samples)
        }

        fn write_physically_truncated_wav() -> std::path::PathBuf {
            let path = write_test_wav(1, 8_000, 2_048);
            let mut bytes = std::fs::read(&path).unwrap();
            bytes.truncate(128);
            std::fs::write(&path, &bytes).unwrap();
            path
        }

        #[test]
        fn decode_to_mono_at_rejects_zero_target_rate() {
            let path = write_test_wav(1, 8_000, 64);
            let err = decode_to_mono_at_limited(&path, 0, DecodeLimits::default()).unwrap_err();
            std::fs::remove_file(&path).ok();
            match err {
                AfpError::Config(msg) => {
                    assert!(msg.contains("target sample rate"), "got {msg}");
                }
                other => panic!("expected Config error for target_sr=0, got {other:?}"),
            }
        }

        #[test]
        fn eight_bit_wav_decodes_to_mono() {
            let path = write_test_wav_bits(1, 8_000, 256, 8);
            let (samples, sr) = decode_to_mono(&path).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(sr, 8_000);
            assert_eq!(samples.len(), 256);
            assert!(samples.iter().all(|s| s.is_finite()));
        }

        #[test]
        fn twenty_four_bit_wav_decodes_to_mono() {
            let path = write_test_wav_bits(1, 16_000, 128, 24);
            let (samples, sr) = decode_to_mono(&path).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(sr, 16_000);
            assert_eq!(samples.len(), 128);
            assert!(samples.iter().all(|s| s.is_finite()));
        }

        #[test]
        fn thirty_two_bit_int_wav_decodes_to_mono() {
            let path = write_test_wav_bits(1, 8_000, 64, 32);
            let (samples, sr) = decode_to_mono(&path).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(sr, 8_000);
            assert_eq!(samples.len(), 64);
            assert!(samples.iter().all(|s| s.is_finite()));
        }

        #[test]
        fn strict_mode_rejects_physically_truncated_stream() {
            let path = write_physically_truncated_wav();
            let limits = DecodeLimits::default().strict();
            let err = decode_to_mono_limited(&path, limits).unwrap_err();
            std::fs::remove_file(&path).ok();
            match err {
                AfpError::Io(e) => {
                    let msg = e.source.to_string();
                    assert!(
                        e.source.kind() == std::io::ErrorKind::UnexpectedEof
                            || msg.contains("truncated")
                            || msg.contains("unexpected end"),
                        "got {e}"
                    );
                }
                other => panic!("expected truncated-stream Io error, got {other:?}"),
            }
        }

        fn write_overflow_channel_wav_header() -> std::path::PathBuf {
            let path = temp_path("wav");
            let bytes: [u8; 44] = [
                b'R', b'I', b'F', b'F', 36, 0, 0, 0, b'W', b'A', b'V', b'E', b'f', b'm', b't',
                b' ', 16, 0, 0, 0, 1, 0, 0xFF, 0xFF, 0x40, 0x1F, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0,
                b'd', b'a', b't', b'a', 0, 0, 0, 0,
            ];
            std::fs::write(&path, bytes).unwrap();
            path
        }
    } // wav_tests

    /// Copy `tests/assets/freak.mp3` to a temp file and damage a window in
    /// the middle of the audio data. MP3 frames past a ID3 header resync
    /// at the next frame sync, so mid-file damage skips frames without
    /// killing the decode. Only used by the `std-mp3`-gated test below.
    #[cfg(feature = "std-mp3")]
    fn write_corrupt_mp3() -> std::path::PathBuf {
        let path = temp_path("mp3");
        let bytes = std::fs::read("tests/assets/freak.mp3").unwrap();
        let mut damaged = bytes.clone();
        // Middle of the file: past ID3/tags, inside audio frames. Fill
        // with pseudo-random garbage (xorshift — deterministic): invalid
        // Huffman data and broken frame syncs make Symphonia report
        // per-packet DecodeErrors, which the lenient path skips; the
        // decoder resyncs at the next valid frame afterwards.
        let mid = bytes.len() / 2;
        let end = core::cmp::min(mid + 4096, bytes.len());
        let mut x: u32 = 0x1234_5678;
        for b in damaged[mid..end].iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x >> 11) as u8;
        }
        std::fs::write(&path, &damaged).unwrap();
        path
    }

    /// Where each frame of an MPEG-1 layer III file begins, and its end. The
    /// first frame is the one with the header.
    #[cfg(feature = "std-mp3")]
    fn mp3_frames(bytes: &[u8]) -> Vec<usize> {
        const KBIT: [usize; 14] = [
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ];
        let tag = bytes.windows(4).position(|w| w == b"Info").unwrap();
        // Four bytes of header and 17 or 32 of side information go before it.
        let mut at = (tag - 40..tag).find(|&i| bytes[i..i + 2] == [0xFF, 0xFB]);
        let mut frames = Vec::new();
        while let Some(start) = at {
            frames.push(start);
            let Some(&[0xFF, 0xFB, rate, _]) = bytes.get(start..start + 4) else {
                break;
            };
            assert_eq!(rate >> 2 & 3, 0, "44.1 kHz");
            let bits = KBIT[usize::from(rate >> 4) - 1] * 1_000;
            at = Some(start + 144 * bits / 44_100 + usize::from(rate >> 1 & 1));
        }
        frames
    }

    /// The first packet of an MP3 is mostly encoder delay, which is not part of
    /// the recording. Silence for all of it made the whole file late.
    #[cfg(feature = "std-mp3")]
    #[test]
    fn a_damaged_mp3_frame_leaves_the_others_in_place() {
        let bytes = std::fs::read(asset("freak.mp3")).unwrap();
        let clean = decode_to_mono(asset("freak.mp3")).unwrap().0;
        let frames = mp3_frames(&bytes);
        for lost in [1, 2, 300] {
            let mut damaged = bytes.clone();
            damaged[frames[lost] + 4..frames[lost + 1]].fill(0xFF);
            let (report, strict) = decode_bytes(&damaged, "mp3");
            assert_eq!(report.stats.packets_skipped, 1, "frame {lost}");
            assert_eq!(report.samples.len(), clean.len(), "frame {lost}");
            // A frame also holds bits of the next ones, and overlaps them.
            let after = (lost + 12) * 1_152;
            let same = report.samples[after..].iter().zip(&clean[after..]);
            let worst = same.fold(0.0_f32, |worst, (a, b)| worst.max((a - b).abs()));
            assert!(worst < 1e-3, "frame {lost}: {worst}");
            assert_integrity_error(strict, "one frame");
        }
    }

    /// The reader of an MP3 goes from one frame header to the next good one
    /// without a word about what lies between. Only the LAME header tells.
    #[cfg(feature = "std-mp3")]
    #[test]
    fn an_mp3_that_does_not_have_the_length_in_its_header_is_reported() {
        let bytes = std::fs::read(asset("freak.mp3")).unwrap();
        let frames = mp3_frames(&bytes);
        let last = frames.len() - 1;
        let check = |bytes: &[u8], skipped: u64, what: &str| {
            let (report, strict) = decode_bytes(bytes, "mp3");
            assert_eq!(report.stats.packets_skipped, skipped, "{what}");
            assert_integrity_error(strict, what);
        };
        let removed =
            |from: usize, to: usize| [&bytes[..frames[from]], &bytes[frames[to]..]].concat();
        check(&removed(100, 101), 1, "a frame is gone");
        check(&removed(100, 120), 20, "twenty frames are gone");
        check(&bytes[..frames[last - 200]], 200, "cut short");
        let twice = [&bytes[..frames[last]], &bytes[frames[1]..]].concat();
        check(&twice, last as u64 - 1, "another file follows");

        // The count of frames follows "Info" and four bytes of flags.
        let mut none = bytes.clone();
        let tag = bytes.windows(4).position(|w| w == b"Info").unwrap();
        none[tag + 8..tag + 12].fill(0);
        let path = temp_path("mp3");
        std::fs::write(&path, &none).unwrap();
        for limits in [DecodeLimits::default(), DecodeLimits::default().strict()] {
            let error = decode_to_mono_limited(&path, limits).unwrap_err();
            assert!(
                matches!(&error, AfpError::Io(io) if io.kind == ErrorKind::InvalidData),
                "{error}"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// One wrong bit can make an AAC packet ask for a feature that the decoder
    /// lacks. That used to fail the whole file, in lenient mode too.
    #[cfg(feature = "std-mp4")]
    #[test]
    fn damaged_aac_packets_are_replaced_with_silence() {
        for name in ["galway.m4a", "freak.m4a"] {
            let bytes = std::fs::read(asset(name)).unwrap();
            let clean = decode_to_mono(asset(name)).unwrap().0;
            let index = bytes.windows(4).position(|w| w == b"moov").unwrap();
            let mut skipped = 0;
            for trial in 0..12 {
                let at = 1_000 + trial * (index - 3_000) / 12;
                let mut damaged = bytes.clone();
                let mut x = trial as u32 + 1;
                for byte in &mut damaged[at..at + 400] {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    *byte = (x >> 11) as u8;
                }
                let (report, strict) = decode_bytes(&damaged, "m4a");
                assert_eq!(report.samples.len(), clean.len(), "{name}, byte {at}");
                assert_eq!(strict.is_err(), report.stats.packets_skipped > 0);
                skipped += report.stats.packets_skipped;
            }
            assert!(skipped > 10, "{name}: {skipped} packets");
        }
    }

    /// The rate of the decoded audio counts, not the one the container gives.
    #[cfg(feature = "std-mp4")]
    #[test]
    fn a_wrong_rate_in_the_container_is_not_believed() {
        let mut bytes = std::fs::read(asset("galway.m4a")).unwrap();
        let entry = bytes.windows(4).position(|w| w == b"mp4a").unwrap();
        // A number of 16.16 bits, after 24 bytes of other fields.
        let rate = &mut bytes[entry + 28..entry + 30];
        assert_eq!(rate, 44_100_u16.to_be_bytes());
        rate.copy_from_slice(&22_050_u16.to_be_bytes());
        let (report, strict) = decode_bytes(&bytes, "m4a");
        assert_eq!(report.sample_rate, 44_100);
        assert_eq!(strict.unwrap().1, 44_100);
    }

    /// 116 bytes of FLAC whose second block claims to begin hours later. The
    /// silence in between is bounded, counts towards `max_samples` before any
    /// of it is made, and does not raise the limit on upsampling.
    #[cfg(feature = "std-flac")]
    #[test]
    fn a_tiny_file_cannot_ask_for_any_amount_of_silence() {
        const JUMP: &str = "664c6143800000220010ffff000000000000003e80f000000000000000000000000000000000\
            00000000fff9600800ff2a0003e8ba23fff96008c480ff620007d0ac7dfff96008c880ff9800\
            f830e8d9fff96008fea08080808080ff85000bb82102fff96008fea08080808480ff2e00f448\
            395e";
        let bytes: Vec<u8> = (0..JUMP.len() / 2)
            .map(|i| u8::from_str_radix(&JUMP[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let path = temp_path("flac");
        std::fs::write(&path, bytes).unwrap();
        let plain = decode_to_mono(&path).unwrap().0;
        let few = decode_to_mono_limited(&path, DecodeLimits::samples(100_000));
        let upsampled = decode_to_mono_at_limited(&path, 8_000, DecodeLimits::bytes(10_000));
        std::fs::remove_file(&path).ok();
        assert!((10_000..=(1 << 24) + 20_000).contains(&plain.len()));
        assert!(
            matches!(few, Err(AfpError::InputTooLarge { limit: 100_000, .. })),
            "{few:?}"
        );
        match upsampled {
            Err(AfpError::InputTooLarge { limit, .. }) => {
                assert_eq!(limit, DEFAULT_MAX_RESAMPLED_SAMPLES);
            }
            other => panic!("{} samples", other.unwrap().len()),
        }
    }

    /// Headers can make the decoder allocate gigabytes before it decodes.
    #[test]
    fn headers_that_ask_for_too_much_memory_are_rejected() {
        use symphonia::core::audio::Channels;
        let path = Path::new("hostile.mov");
        let check = |packet: u64, channels: u16| {
            let mut params = AudioCodecParameters::new();
            params.with_max_frames_per_packet(packet);
            params.with_channels(Channels::Discrete(channels));
            check_decoder_memory(path, &params)
        };
        assert!(check(1_152, 64).is_ok());
        assert!(check(65_535, 8).is_ok());
        for (packet, channels) in [(u64::from(u32::MAX), 1), (100_000_000, 2), (u64::MAX, 64)] {
            let error = check(packet, channels).unwrap_err();
            assert!(
                matches!(&error, AfpError::Io(io) if io.kind == ErrorKind::InvalidData),
                "{error}"
            );
            assert!(error.to_string().contains("hostile.mov"), "{error}");
        }
    }

    /// A panic in the decoder is an error about the file.
    #[test]
    fn a_panic_while_decoding_is_an_error() {
        let path = Path::new("crafted.ogg");
        let index = std::hint::black_box(3);
        let formatted = catch_panic(path, || Ok([1, 2, 3][index]));
        let literal = catch_panic::<()>(path, || panic!("an assertion"));
        for (error, reason) in [
            (formatted.unwrap_err(), "out of bounds"),
            (literal.unwrap_err(), "an assertion"),
        ] {
            let text = error.to_string();
            assert!(text.contains("crafted.ogg"), "{text}");
            assert!(text.contains(reason), "{text}");
            assert!(matches!(error, AfpError::Io(io) if io.kind == ErrorKind::InvalidData));
        }
        assert_eq!(catch_panic(path, || Ok(7)).unwrap(), 7);
    }

    /// Integrity mode turns the per-packet decode errors the lenient path
    /// skips into a failure.
    #[test]
    #[cfg(feature = "std-mp3")]
    fn integrity_mode_fails_on_a_damaged_mp3() {
        let path = write_corrupt_mp3();
        let result = decode_to_mono_limited(&path, DecodeLimits::default().strict());
        std::fs::remove_file(&path).ok();
        match result {
            Err(AfpError::Io(ref e)) if e.source.to_string().contains("decode integrity") => {}
            other => panic!("expected a decode-integrity error, got {other:?}"),
        }
    }

    #[test]
    #[cfg(feature = "std-mp3")]
    fn report_counts_skipped_packets_on_damaged_mp3() {
        let path = write_corrupt_mp3();
        let report = decode_to_mono_report(&path, DecodeLimits::default()).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(
            report.stats.packets_total > 0,
            "damaged file must still inspect packets"
        );
        assert!(
            report.stats.packets_skipped > 0,
            "mid-file MP3 damage must skip frames: {:?}",
            report.stats
        );
        assert!(
            report.stats.packets_skipped < report.stats.packets_total,
            "damage must be partial, not total: {:?}",
            report.stats
        );
        assert!(!report.samples.is_empty(), "partial audio must remain");
    }

    #[cfg(any(
        feature = "std-flac",
        feature = "std-ogg",
        feature = "std-mp3",
        feature = "std-mp4"
    ))]
    fn asset(name: &str) -> String {
        format!("{}/tests/assets/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    /// Decode `bytes` leniently and strictly.
    #[cfg(any(
        feature = "std-flac",
        feature = "std-ogg",
        feature = "std-mp3",
        feature = "std-mp4"
    ))]
    fn decode_bytes(bytes: &[u8], ext: &str) -> (DecodeReport, Result<(Vec<f32>, u32)>) {
        let path = temp_path(ext);
        std::fs::write(&path, bytes).unwrap();
        let report = decode_to_mono_report(&path, DecodeLimits::default());
        let strict = decode_to_mono_limited(&path, DecodeLimits::default().strict());
        std::fs::remove_file(&path).ok();
        (report.unwrap(), strict)
    }

    #[cfg(any(feature = "std-flac", feature = "std-ogg", feature = "std-mp3"))]
    fn assert_integrity_error(strict: Result<(Vec<f32>, u32)>, what: &str) {
        match strict {
            Err(AfpError::Io(ref e)) if e.source.to_string().contains("decode integrity") => {}
            Err(e) => panic!("{what}: expected a decode-integrity error, got {e}"),
            Ok(_) => panic!("{what}: strict mode accepted a damaged file"),
        }
    }

    /// Symphonia drops a FLAC frame whose checksum fails without an error, so
    /// strict mode used to accept the file and the report looked healthy.
    #[cfg(feature = "std-flac")]
    #[test]
    fn a_damaged_flac_frame_is_reported() {
        const BLOCK: usize = 4_608;
        let bytes = std::fs::read(asset("freak.flac")).unwrap();
        let clean = decode_to_mono(asset("freak.flac")).unwrap().0;
        // The first frame follows the last metadata block.
        let mut first = 4;
        loop {
            let last = bytes[first] & 0x80 != 0;
            let len = [0, bytes[first + 1], bytes[first + 2], bytes[first + 3]];
            first += 4 + u32::from_be_bytes(len) as usize;
            if last {
                break;
            }
        }
        // The header of the second frame. Frames are numbered in the fifth byte.
        let header = [&bytes[first..first + 4], &[1]].concat();
        let second = first
            + 5
            + bytes[first + 5..]
                .windows(5)
                .position(|w| w == header)
                .unwrap();
        for at in [
            first + 40,
            second + 40,
            bytes.len() / 2,
            bytes.len() - 3_000,
        ] {
            let mut damaged = bytes.clone();
            damaged[at] ^= 0x5B;
            let (report, strict) = decode_bytes(&damaged, "flac");
            assert_eq!(report.stats.packets_skipped, 1, "byte {at}");
            if at == first + 40 {
                // Nothing comes before the first frame to measure a gap from.
                assert!(report.samples == clean[BLOCK..], "byte {at}");
            } else {
                assert_eq!(assert_silence_for_loss(&report, &clean, &damaged), BLOCK);
            }
            assert_integrity_error(strict, "one byte");
        }
        // Several frames in a row.
        let mut damaged = bytes.clone();
        let mid = bytes.len() / 2;
        damaged[mid..mid + 4_096]
            .iter_mut()
            .for_each(|b| *b ^= 0x5B);
        let (report, strict) = decode_bytes(&damaged, "flac");
        let lost = assert_silence_for_loss(&report, &clean, &damaged);
        assert!(lost > BLOCK);
        assert_eq!(report.stats.packets_skipped, (lost / BLOCK) as u64);
        assert_integrity_error(strict, "4096 bytes");
        // A file whose only frame is lost.
        let short = temp_path("flac");
        std::fs::write(&short, &bytes[..first + 200]).unwrap();
        for limits in [DecodeLimits::default(), DecodeLimits::default().strict()] {
            let (report, stats) = decode_to_mono_report_detailed(&short, limits);
            let error = report.unwrap_err();
            assert!(
                matches!(&error, AfpError::Io(io) if io.kind == ErrorKind::InvalidData),
                "{error}"
            );
            assert_eq!(stats.packets_skipped, 1);
        }
        std::fs::remove_file(&short).ok();
        // A header that declares no length leaves only the timestamps. The
        // total is the low 36 bits of bytes 21..26.
        let mut undeclared = bytes;
        undeclared[21] &= 0xF0;
        undeclared[22..26].fill(0);
        let (report, strict) = decode_bytes(&undeclared, "flac");
        assert_eq!(report.stats.packets_skipped, 0);
        assert!(strict.is_ok());
        undeclared[mid] ^= 0x5B;
        let (report, strict) = decode_bytes(&undeclared, "flac");
        assert_eq!(report.stats.packets_skipped, 1);
        assert_eq!(assert_silence_for_loss(&report, &clean, &undeclared), BLOCK);
        assert_integrity_error(strict, "no declared length");
    }

    /// Check that `report`, decoded from the `damaged` bytes of a FLAC file,
    /// is the `clean` audio with silence where some was lost, at the native
    /// rate and when resampled while decoding. Returns the samples lost.
    #[cfg(feature = "std-flac")]
    fn assert_silence_for_loss(report: &DecodeReport, clean: &[f32], damaged: &[u8]) -> usize {
        assert_eq!(report.samples.len(), clean.len());
        let differ = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
        let start = report.samples.iter().zip(clean).position(differ).unwrap();
        let end = 1 + report.samples.iter().zip(clean).rposition(differ).unwrap();
        // A block ends where the next begins, so look for the edges of the
        // silence instead of trusting where the audio happens to be 0.
        assert!(report.samples[start..end].iter().all(|&s| s == 0.0));

        let path = temp_path("flac");
        std::fs::write(&path, damaged).unwrap();
        let resampled = decode_to_mono_at(&path, 8_000).unwrap();
        // The silence counts towards `max_samples`.
        let limits = DecodeLimits::samples(clean.len() - 1);
        let limited = decode_to_mono_limited(&path, limits);
        std::fs::remove_file(&path).ok();
        assert!(
            resampled == SincResampler::new(report.sample_rate, 8_000).process(&report.samples)
        );
        assert!(matches!(limited, Err(AfpError::InputTooLarge { .. })));
        (end - start).next_multiple_of(4_608)
    }

    /// Audio at 48 kHz behind a 1 kHz clock, one packet at a time.
    #[test]
    fn silence_is_measured_in_samples_and_bounded() {
        let mut silence = Silence {
            time_base: TimeBase::try_new(1, 1_000),
            pending: 0,
            allowance: 10_000,
            unmeasured: None,
            filled: 0,
        };
        silence.owe(20, 48_000, MAX_PACKET_SILENCE);
        assert_eq!(silence.pending, 960);
        silence.owe(3, 44_100, MAX_PACKET_SILENCE); // 132.3 samples
        assert_eq!(silence.pending, 960 + 132);
        silence.owe(u64::MAX, 48_000, 5_000);
        assert_eq!(silence.pending, 960 + 132 + 5_000);
        silence.owe(u64::MAX, u32::MAX, u64::MAX);
        silence.owe(1_000, 48_000, MAX_PACKET_SILENCE);
        assert_eq!(
            silence.pending, 10_000,
            "the allowance is for the whole file"
        );
    }

    /// Matroska tells no length for most packets; the next one that decodes does.
    #[test]
    fn a_lost_packet_without_a_length_is_measured_by_the_next() {
        let mut silence = Silence {
            time_base: TimeBase::try_new(1, 1_000),
            pending: 0,
            allowance: MAX_FILE_SILENCE,
            unmeasured: None,
            filled: 0,
        };
        let packet = |at: i64| Packet::new(0, at.into(), 0_u64.into(), Vec::new());
        silence.measure(&packet(0), 48_000);
        silence.owe_packet(&packet(20), 0, 48_000);
        silence.owe_packet(&packet(40), 0, 48_000);
        assert_eq!(silence.pending, 0);
        silence.measure(&packet(60), 48_000);
        assert_eq!(silence.pending, 40 * 48);
        silence.measure(&packet(80), 48_000);
        assert_eq!(silence.pending, 40 * 48, "nothing was lost since");
        // A timestamp that is wrong asks for no more than packets can hold.
        silence.owe_packet(&packet(100), 0, 48_000);
        silence.measure(&packet(i64::MAX), 48_000);
        assert_eq!(silence.pending, 40 * 48 + 65_536);
        // Nor one that goes back.
        silence.owe_packet(&packet(500), 0, 48_000);
        silence.measure(&packet(-500), 48_000);
        assert_eq!(silence.pending, 40 * 48 + 65_536);
    }

    /// Timestamps that jump at every packet, as some old FLAC encoders write
    /// them, say nothing about missing audio.
    #[test]
    fn timestamps_that_always_jump_are_no_holes() {
        fn holes(slack: u64, starts: &[i64]) -> u64 {
            let mut holes = Holes {
                slack: Some(slack),
                exact_length: true,
                mp3: false,
                padding: 0,
                cut: 0,
                next: None,
                received: 0,
                longest: 0,
                jumped: 0,
                steps: 0,
                jumps: 0,
            };
            let packet = |&at: &i64| Packet::new(0, at.into(), 100_u64.into(), Vec::new());
            (0..starts.len())
                .map(|i| holes.inspect(&packet(&starts[i]), || starts.get(i + 1).copied()))
                .sum()
        }
        assert_eq!(holes(0, &[0, 100, 200, 300]), 0);
        assert_eq!(holes(0, &[0, 100, 200, 500, 600]), 200);
        assert_eq!(holes(0, &[0, 100, 200, 500, 800, 900]), 200 + 200);
        assert_eq!(holes(0, &[0, 4_000, 8_000, 12_000]), 0);
        // The second packet: what comes after it decides.
        assert_eq!(holes(0, &[0, 200, 300, 400]), 100);
        assert_eq!(holes(0, &[0, 200]), 0);
        // Ogg: 4,096 samples can be a wrong estimate, more cannot.
        assert_eq!(holes(Holes::OGG_SLACK, &[0, 100, 200 + 4_096, 4_396]), 0);
        assert_eq!(
            holes(Holes::OGG_SLACK, &[0, 100, 200 + 4_097, 4_397]),
            4_097
        );
    }

    /// The same for an Ogg page, which holds about a second of audio here.
    #[cfg(feature = "std-ogg")]
    #[test]
    fn a_damaged_ogg_page_is_reported() {
        for name in ["freak.ogg", "speech.ogg"] {
            let bytes = std::fs::read(asset(name)).unwrap();
            let (clean, rate) = decode_to_mono(asset(name)).unwrap();
            let pages: Vec<usize> = (0..bytes.len() - 4)
                .filter(|&at| &bytes[at..at + 4] == b"OggS")
                .collect();
            // The headers fill the first pages. Nothing follows the last page
            // to show it is missing, and Symphonia times that one from the
            // page before it, which hides the loss of either.
            let audio = &pages[3..pages.len() - 2];
            assert!(audio.len() >= 3, "{name}: {} pages", pages.len());
            for &page in audio {
                let mut damaged = bytes.clone();
                damaged[page + 1_000] ^= 0x5B;
                let (report, strict) = decode_bytes(&damaged, "ogg");
                let what = format!("{name}, page at {page}: {:?}", report.stats);
                let shift = clean.len().abs_diff(report.samples.len());
                assert!(shift < rate as usize / 50, "{what}: {shift} samples out");
                let silent = |s: &[f32]| s.iter().filter(|&&s| s == 0.0).count();
                let added = silent(&report.samples) - silent(&clean);
                assert!(added > 40_000, "{what}: {added} samples of silence");
                assert!(report.stats.packets_skipped > 10, "{what}");
                assert_integrity_error(strict, &what);
            }
        }
    }

    /// Neither is a chained file, which `resets` reports, nor a recording cut
    /// from a live stream, whose timestamps start late.
    #[cfg(feature = "std-ogg")]
    #[test]
    fn odd_but_whole_ogg_files_are_not_called_damaged() {
        let speech = std::fs::read(asset("speech.ogg")).unwrap();
        let mut chained = speech.clone();
        chained.extend(std::fs::read(asset("freak.ogg")).unwrap());
        let (report, strict) = decode_bytes(&chained, "ogg");
        assert!(report.stats.resets > 0, "{:?}", report.stats);
        assert_eq!(report.stats.packets_skipped, 0);
        let error = strict.unwrap_err().to_string();
        assert!(error.contains("discontinuous"), "{error}");

        let pages: Vec<usize> = (0..speech.len() - 4)
            .filter(|&at| &speech[at..at + 4] == b"OggS")
            .collect();
        let mut cut = speech[..pages[2]].to_vec();
        cut.extend(&speech[pages[4]..]);
        let (report, strict) = decode_bytes(&cut, "ogg");
        assert_eq!(report.stats.packets_skipped, 0);
        assert!(report.samples.len() > 100_000);
        assert!(strict.is_ok(), "{strict:?}");
    }

    /// A file that ends in the middle of a page.
    #[cfg(feature = "std-ogg")]
    #[test]
    fn an_ogg_file_that_was_cut_short_is_reported() {
        let bytes = std::fs::read(asset("speech.ogg")).unwrap();
        let (report, strict) = decode_bytes(&bytes[..bytes.len() * 2 / 3], "ogg");
        assert_eq!(report.stats.packets_skipped, 1);
        assert!(!report.samples.is_empty());
        let error = strict.unwrap_err();
        assert!(
            matches!(&error, AfpError::Io(io) if io.kind == ErrorKind::UnexpectedEof),
            "{error}"
        );
    }

    /// Healthy files must pass strict mode, including the Ogg files whose
    /// timestamps jump a little.
    #[cfg(all(feature = "std-flac", feature = "std-ogg", feature = "std-mp3"))]
    #[test]
    fn healthy_files_have_no_holes() {
        let mut checked = 0;
        for dir in ["", "catalog"] {
            for entry in std::fs::read_dir(asset(dir)).unwrap() {
                let path = entry.unwrap().path();
                if path
                    .extension()
                    .is_some_and(|e| e == "flac" || e == "ogg" || e == "mp3")
                {
                    let report = decode_to_mono_report(&path, DecodeLimits::default().strict());
                    assert_eq!(report.unwrap().stats.packets_skipped, 0, "{path:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 20, "only {checked} files");
    }

    /// A 70-byte AIFF declaring 65535 channels: debug Symphonia panicked
    /// inside `probe` (u16 block-align overflow) and release Symphonia
    /// built a ~300 MB PCM decoder before any packet was checked. Both
    /// public entry points must return an error instead.
    #[test]
    #[cfg(feature = "std-aiff")]
    fn aiff_with_absurd_channel_count_errors_without_panicking() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FORM");
        bytes.extend_from_slice(&0u32.to_be_bytes());
        bytes.extend_from_slice(b"AIFF");
        bytes.extend_from_slice(b"COMM");
        bytes.extend_from_slice(&18u32.to_be_bytes());
        bytes.extend_from_slice(&u16::MAX.to_be_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&16u16.to_be_bytes());
        bytes.extend_from_slice(&[0x40, 0x0B, 0xFA, 0, 0, 0, 0, 0, 0, 0]);
        bytes.extend_from_slice(b"SSND");
        bytes.extend_from_slice(&8u32.to_be_bytes());
        bytes.extend_from_slice(&[0; 8]);
        let form_size = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&form_size.to_be_bytes());
        let path = std::env::temp_dir().join(format!(
            "audiofp-decoder-aiff-65535ch-{}.aiff",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let plain = std::panic::catch_unwind(|| decode_to_mono(&path));
        let report =
            std::panic::catch_unwind(|| decode_to_mono_report(&path, DecodeLimits::default()));
        std::fs::remove_file(&path).ok();
        assert!(matches!(plain, Ok(Err(_))), "decode_to_mono: {plain:?}");
        assert!(
            matches!(report, Ok(Err(_))),
            "decode_to_mono_report: {report:?}"
        );
    }
}
