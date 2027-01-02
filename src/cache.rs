//! File caching for fingerprints (`.afp` files).
//!
//! A `.afp` file is byte-for-byte the v1 serialization blob from
//! [`serial`](crate::serial) — `to_bytes()` written to disk. This module
//! adds only the file I/O: single-file read/write plus a bulk directory
//! scan for the *parallel extract → serial ingest* workflow (issue #119).
//!
//! # Workflow
//!
//! ```rust
//! use audiofp::cache::{CacheableFingerprint, cache_to_file, load_from_cache};
//! use audiofp::classical::Wang;
//! use audiofp::{Fingerprinter, SampleRate};
//!
//! # fn main() -> audiofp::Result<()> {
//! // 1. Parallel extraction (any rayon setup) writes .afp files:
//! let samples = vec![0.0_f32; 8_000 * 3];
//! let mut wang = Wang::default();
//! let fp = wang.extract(&samples, SampleRate::HZ_8000)?;
//!
//! let path = std::env::temp_dir().join("audiofp_doc_cache.afp");
//! cache_to_file(&fp, &path)?;
//!
//! // 2. Serial ingest reads them back:
//! let restored: <Wang as Fingerprinter>::Output =
//!     load_from_cache(&path)?;
//! assert_eq!(restored.hashes, fp.hashes);
//! assert_eq!(restored.frames_per_sec, fp.frames_per_sec);
//! # std::fs::remove_file(&path).ok();
//! # Ok(())
//! # }
//! ```

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, WangFingerprint};
use crate::serial::{ALG_HAITSMA, ALG_PANAKO, ALG_WANG};
use crate::{AfpError, Result};

/// Default cap on the size of a `.afp` file that will be read.
///
/// The v1 blob takes 8 bytes per Wang hash, 12 per Panako hash and 4 per
/// Haitsma frame, so 256 MiB is far beyond any realistic fingerprint (tens of
/// millions of hashes). The cap exists because [`load_from_cache`] and
/// [`load_all_cached`] accept caller-supplied paths — without it a
/// corrupt or adversarial file (including a symlink to `/dev/zero`) makes
/// `fs::read` allocate until the process is killed.
pub const MAX_CACHE_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Fingerprint file extension (without the leading dot).
pub const AFP_EXT: &str = "afp";

/// A fingerprint loaded from an arbitrary `.afp` blob.
///
/// [`load_all_cached`] returns this enum because a
/// cache directory may mix algorithms. It is `#[non_exhaustive]`: a `match`
/// on it needs a `_` arm, for the algorithms of later versions.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum CachedFingerprint {
    /// A `wang-v1` fingerprint.
    Wang(WangFingerprint),
    /// A `panako-v3` fingerprint.
    Panako(PanakoFingerprint),
    /// A `haitsma-v2` fingerprint.
    Haitsma(HaitsmaFingerprint),
}

// The fingerprint structs themselves derive only `Clone, Debug`, so the
// enum can't derive `PartialEq`; compare field-wise instead (same shape
// as the `serial` round-trip tests). No `Eq` because of the `f32` frame
// rate.
impl PartialEq for CachedFingerprint {
    fn eq(&self, other: &Self) -> bool {
        use CachedFingerprint::{Haitsma, Panako, Wang};
        match (self, other) {
            (Wang(a), Wang(b)) => a.hashes == b.hashes && a.frames_per_sec == b.frames_per_sec,
            (Panako(a), Panako(b)) => a.hashes == b.hashes && a.frames_per_sec == b.frames_per_sec,
            (Haitsma(a), Haitsma(b)) => {
                a.frames == b.frames && a.frames_per_sec == b.frames_per_sec
            }
            _ => false,
        }
    }
}

impl CachedFingerprint {
    /// Parse any `.afp` blob, choosing the variant by header algorithm id.
    ///
    /// # Errors
    ///
    /// `AfpError::Deserialize` if the blob's algorithm id is unknown or the
    /// payload fails validation for its declared algorithm.
    pub fn from_blob(bytes: &[u8]) -> Result<Self> {
        // One header parse picks the variant by algorithm id; it also
        // validates magic/version/fps and rejects unknown ids.
        let (alg_id, _) = crate::serial::FingerprintEnvelope::peek_with_id(bytes)?;
        match alg_id {
            ALG_WANG => Ok(Self::Wang(WangFingerprint::from_bytes(bytes)?)),
            ALG_PANAKO => Ok(Self::Panako(PanakoFingerprint::from_bytes(bytes)?)),
            ALG_HAITSMA => Ok(Self::Haitsma(HaitsmaFingerprint::from_bytes(bytes)?)),
            // Unreachable today: `peek_with_id` rejects ids outside the
            // serial table. Defensive against a future id added there but
            // not handled here.
            other => Err(AfpError::Deserialize(format!(
                "unknown algorithm id: {other}"
            ))),
        }
    }

    /// The envelope of the cached fingerprint.
    #[must_use]
    pub fn envelope(&self) -> crate::serial::FingerprintEnvelope {
        match self {
            Self::Wang(fp) => fp.envelope(),
            Self::Panako(fp) => fp.envelope(),
            Self::Haitsma(fp) => fp.envelope(),
        }
    }
}

/// A fingerprint type that can be persisted to a `.afp` file.
pub trait CacheableFingerprint: Sized {
    /// Serialize to the v1 blob (see [`serial`](crate::serial)).
    fn to_cache_bytes(&self) -> Vec<u8>;
    /// Parse from the v1 blob.
    ///
    /// # Errors
    ///
    /// `AfpError::Deserialize` on any blob defect (inherited from
    /// `from_bytes`).
    fn from_cache_bytes(bytes: &[u8]) -> Result<Self>;
}

/// The three classical fingerprints cache as their `serial` v1 blob.
macro_rules! impl_cacheable {
    ($($fingerprint:ty),+ $(,)?) => {$(
        impl CacheableFingerprint for $fingerprint {
            fn to_cache_bytes(&self) -> Vec<u8> {
                self.to_bytes()
            }
            fn from_cache_bytes(bytes: &[u8]) -> Result<Self> {
                Self::from_bytes(bytes)
            }
        }
    )+};
}

impl_cacheable!(WangFingerprint, PanakoFingerprint, HaitsmaFingerprint);

/// Optional aggregate limits for directory cache ingestion.
///
/// Per-file size is always capped by [`MAX_CACHE_FILE_BYTES`]; these
/// options bound how many files and how many total payload bytes a bulk
/// scan may retain in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct CacheLoadLimits {
    /// Stop after this many `.afp` files. `None` means no file-count cap.
    pub max_files: Option<usize>,
    /// Stop after this many bytes of successfully loaded payload. `None`
    /// means no aggregate byte cap.
    pub max_total_bytes: Option<u64>,
}

crate::setters::impl_setters!(CacheLoadLimits {
    with_max_files => max_files: Option<usize>,
    with_max_total_bytes => max_total_bytes: Option<u64>,
});

/// The `InvalidInput` error for a cache path that is not a regular file.
fn not_regular_file(path: &Path, reason: &'static str) -> AfpError {
    AfpError::io_with_path(
        path,
        std::io::Error::new(std::io::ErrorKind::InvalidInput, reason),
    )
}

/// Open a cache file for reading without following symlinks.
///
/// On Unix the open uses `O_NOFOLLOW` and `O_NONBLOCK` so a writable
/// parent directory cannot substitute a FIFO/device between validation
/// and read. On Windows the open uses `FILE_FLAG_OPEN_REPARSE_POINT` so
/// final-component reparse points are not followed and are rejected via
/// file attributes. Parent directories must be trusted on every platform.
/// Other platforms use a `symlink_metadata`
/// guard before a bounded read — callers must place cache files in a
/// **trusted parent directory** they control.
fn open_cache_file_for_read(path: &Path) -> Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        let flags = libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK;
        OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(path)
            .map_err(|e| match e.raw_os_error() {
                // What `O_NOFOLLOW` makes of a link. The system's own words
                // for it are "too many levels of symbolic links".
                Some(libc::ELOOP) => not_regular_file(path, "symbolic links are not followed"),
                _ => AfpError::io_with_path(path, e),
            })
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

        // FILE_FLAG_OPEN_REPARSE_POINT (0x0020_0000): do not follow symlinks.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

        let file = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .map_err(|e| AfpError::io_with_path(path, e))?;
        let attrs = file
            .metadata()
            .map_err(|e| AfpError::io_with_path(path, e))?
            .file_attributes();
        if attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(not_regular_file(path, "not a regular file (reparse point)"));
        }
        Ok(file)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let meta = fs::symlink_metadata(path).map_err(|e| AfpError::io_with_path(path, e))?;
        if meta.file_type().is_symlink() {
            return Err(not_regular_file(path, "not a regular file (symlink)"));
        }
        if !meta.is_file() {
            return Err(not_regular_file(path, "not a regular file"));
        }
        OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| AfpError::io_with_path(path, e))
    }
}

/// Read up to [`MAX_CACHE_FILE_BYTES`] from an already-opened regular file.
///
/// Metadata comes from the opened handle (not a separate path stat), and
/// the read is capped to `MAX + 1` bytes so growth/substitution after
/// open cannot force an unbounded allocation.
fn read_bounded_from_handle(path: &Path, file: &mut File) -> Result<Vec<u8>> {
    read_handle_with_limit(path, file, MAX_CACHE_FILE_BYTES).map_err(|e| e.for_file(path))
}

/// Why a cache file was not read.
#[derive(Debug)]
enum ReadError {
    /// It holds this many bytes, more than the cap. (If it grew while being
    /// read, at least this many.)
    TooLarge(u64),
    Failed(AfpError),
}

impl From<AfpError> for ReadError {
    fn from(error: AfpError) -> Self {
        Self::Failed(error)
    }
}

impl ReadError {
    /// The error for a file at `path` that was read with no other cap than
    /// [`MAX_CACHE_FILE_BYTES`].
    ///
    /// Not `InputTooLarge`: that one names no file, and tells the caller to
    /// raise a limit which is a constant.
    fn for_file(self, path: &Path) -> AfpError {
        match self {
            Self::Failed(error) => error,
            Self::TooLarge(bytes) => AfpError::io_with_path(
                path,
                std::io::Error::new(
                    std::io::ErrorKind::FileTooLarge,
                    format!(
                        "cache file of {bytes} bytes; at most {MAX_CACHE_FILE_BYTES} are supported"
                    ),
                ),
            ),
        }
    }
}

fn read_handle_with_limit(
    path: &Path,
    file: &mut File,
    cap: u64,
) -> core::result::Result<Vec<u8>, ReadError> {
    let meta = file
        .metadata()
        .map_err(|e| AfpError::io_with_path(path, e))?;
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        return Err(not_regular_file(path, "not a regular file (symlink)").into());
    }
    if !file_type.is_file() {
        return Err(not_regular_file(path, "not a regular file").into());
    }
    if meta.len() > cap {
        return Err(ReadError::TooLarge(meta.len()));
    }
    // `len <= cap` here, and `cap` never exceeds `MAX_CACHE_FILE_BYTES`.
    read_limited(path, file, cap, usize::try_from(meta.len()).unwrap_or(0))
}

/// Read `reader` to its end, failing once more than `cap` bytes arrive.
///
/// `expected_len` sizes the buffer up front. `Take` hides a file's length
/// from `read_to_end`, which then grows an empty buffer in doubling steps —
/// around fifteen `read` calls and ten reallocations for a 70 KB `.afp`
/// where two reads and one allocation do. It is only a hint: the bound on
/// what is read stays `cap + 1` bytes.
fn read_limited(
    path: &Path,
    reader: impl Read,
    cap: u64,
    expected_len: usize,
) -> core::result::Result<Vec<u8>, ReadError> {
    let mut limited = reader.take(cap.saturating_add(1));
    let mut bytes = Vec::with_capacity(expected_len);
    limited
        .read_to_end(&mut bytes)
        .map_err(|e| AfpError::io_with_path(path, e))?;
    if bytes.len() as u64 > cap {
        return Err(ReadError::TooLarge(bytes.len() as u64));
    }
    Ok(bytes)
}

/// Read a regular `.afp` file with a size cap and no symlink following.
///
/// Shared by [`load_from_cache`], [`load_all_cached`], and
/// [`iter_cached`]. Rejecting non-regular files (symlinks, FIFOs,
/// devices) matters because entry points take caller-supplied paths: a
/// `*.afp` symlink to `/dev/zero` would otherwise make `fs::read`
/// allocate until the process dies.
fn read_cache_file(path: &Path) -> Result<Vec<u8>> {
    let mut file = open_cache_file_for_read(path)?;
    read_bounded_from_handle(path, &mut file)
}

/// Write a fingerprint to a `.afp` cache file (the v1 blob).
///
/// Parent directories are **not** created (caller's job) — matching the
/// std-lib `fs::write` contract. Overwrites any existing file, through a
/// symbolic link if `path` is one, although [`load_from_cache`] then refuses it.
///
/// The file is written in place. Until that is done, a reader can get a mix of
/// the old and the new fingerprint, and if the disk fills up or the process
/// dies, a truncated file is left in place of the old one. Use
/// [`cache_to_file_atomic`] where either matters.
///
/// # Errors
///
/// - `AfpError::Io` with the path attached on any filesystem failure, or of
///   kind [`FileTooLarge`](std::io::ErrorKind::FileTooLarge) if the file would
///   exceed [`MAX_CACHE_FILE_BYTES`].
/// - `AfpError::Deserialize` if the fingerprint could not be loaded again,
///   because its frame rate is not a positive number.
///
/// After either of the last two, `path` is as it was.
pub fn cache_to_file<T: CacheableFingerprint>(fp: &T, path: &Path) -> Result<()> {
    let bytes = readable_bytes(fp, path)?;
    fs::write(path, bytes).map_err(|e| AfpError::io_with_path(path, e))
}

/// The blob of `fp`, unless loading it again would fail: a file nothing can
/// read must not take the place of a good one.
fn readable_bytes<T: CacheableFingerprint>(fp: &T, path: &Path) -> Result<Vec<u8>> {
    let bytes = fp.to_cache_bytes();
    if bytes.len() as u64 > MAX_CACHE_FILE_BYTES {
        return Err(ReadError::TooLarge(bytes.len() as u64).for_file(path));
    }
    crate::serial::check_whole_file(&bytes).map_err(|e| in_file(path, e))?;
    Ok(bytes)
}

/// Names the file in an error about its contents.
fn in_file(path: &Path, error: AfpError) -> AfpError {
    match error {
        AfpError::Deserialize(msg) => AfpError::Deserialize(format!("{}: {msg}", path.display())),
        other => other,
    }
}

/// RAII guard: removes the temp file on drop unless disarmed after a
/// successful rename.
struct AtomicTempGuard(PathBuf);

impl AtomicTempGuard {
    fn disarm(&mut self) {
        self.0 = PathBuf::new();
    }
}

impl Drop for AtomicTempGuard {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

/// Write a fingerprint atomically: create a uniquely named temporary
/// sibling, write the full v1 blob, then rename into place.
///
/// The final file gets the same permissions [`cache_to_file`] would give
/// it: an existing file's mode is preserved on Unix, and a new file gets
/// the process default.
///
/// On failure the previous file at `path` (if any) is preserved. The
/// temporary file, `.audiofp-<16 hex digits>.tmp`, is removed when possible; a
/// process that is killed leaves it behind, and nothing reads it. Parent
/// directories are **not** created (caller's job), matching
/// [`cache_to_file`]. If `path` is a symbolic link, the file takes the place
/// of the link.
///
/// Durability: the temp file is `fsync`ed before `rename`. Parent-directory
/// `fsync` is **not** performed — on Windows (and some network filesystems)
/// a crash immediately after `rename` can still leave the directory entry
/// invisible until the volume journal replays. Callers needing strict
/// crash safety should fsync the parent directory themselves after this
/// returns `Ok`.
///
/// # Errors
///
/// As for [`cache_to_file`].
pub fn cache_to_file_atomic<T: CacheableFingerprint>(fp: &T, path: &Path) -> Result<()> {
    cache_to_file_atomic_named(fp, path, random_u64)
}

/// A number no other process is likely to draw: the keys of `RandomState`
/// come from the operating system. The process id would not do, since every
/// container has a process 1, and some platforms have none and panic.
fn random_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::hash::RandomState::new().build_hasher().finish()
}

fn cache_to_file_atomic_named<T: CacheableFingerprint>(
    fp: &T,
    path: &Path,
    mut unique: impl FnMut() -> u64,
) -> Result<()> {
    let bytes = readable_bytes(fp, path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    #[cfg(unix)]
    let existing = fs::metadata(path).ok().map(|meta| meta.permissions());

    let mut temp_path = PathBuf::new();
    let mut file = None;
    for _ in 0..8 {
        // Without the name of the target, which may be as long as a name can
        // be already.
        let candidate = parent.join(format!(".audiofp-{:016x}.tmp", unique()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        // Nobody else may open the file before it has the mode of the one it
        // replaces, which may be private.
        #[cfg(unix)]
        if existing.is_some() {
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        }
        match options.open(&candidate) {
            Ok(f) => {
                temp_path = candidate;
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(AfpError::io_with_path(path, e)),
        }
    }
    let mut file = file.ok_or_else(|| {
        AfpError::io_with_path(
            parent,
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "could not allocate a unique temporary cache file name",
            ),
        )
    })?;
    let mut guard = AtomicTempGuard(temp_path.clone());

    // The renamed file should end up with the same mode `cache_to_file`
    // gives it: the existing file's mode when overwriting, else the
    // process default (`0o666` minus umask, which `create_new` already
    // applied). A fixed 0600 here made every atomically written cache
    // unreadable to group / other readers.
    #[cfg(unix)]
    if let Some(existing) = existing
        // File systems without modes give every file the same, and may refuse
        // to change it.
        && file.metadata().ok().map(|meta| meta.permissions()) != Some(existing.clone())
    {
        file.set_permissions(existing)
            .map_err(|e| AfpError::io_with_path(path, e))?;
    }

    file.write_all(&bytes)
        .map_err(|e| AfpError::io_with_path(path, e))?;
    file.sync_all()
        .map_err(|e| AfpError::io_with_path(path, e))?;
    drop(file);

    match fs::rename(&temp_path, path) {
        Ok(()) => {
            guard.disarm();
            Ok(())
        }
        Err(e) => Err(AfpError::io_with_path(path, e)),
    }
}

/// Load a fingerprint from a `.afp` cache file.
///
/// The file must be a regular file no larger than
/// [`MAX_CACHE_FILE_BYTES`]; symlinks are rejected rather than followed.
///
/// # Errors
///
/// - `AfpError::Io` if the file cannot be read, is not a regular file, or
///   exceeds [`MAX_CACHE_FILE_BYTES`] (kind
///   [`FileTooLarge`](std::io::ErrorKind::FileTooLarge)).
/// - `AfpError::Deserialize`, naming the file, if the contents are not a valid
///   v1 blob for `T`, or if more or fewer hashes follow the header than it
///   declares.
pub fn load_from_cache<T: CacheableFingerprint>(path: &Path) -> Result<T> {
    let bytes = read_cache_file(path)?;
    T::from_cache_bytes(&bytes)
        .and_then(|fp| crate::serial::check_whole_file(&bytes).map(|()| fp))
        .map_err(|e| in_file(path, e))
}

/// Load every `*.afp` file in a directory (non-recursive).
///
/// Only **regular files** whose extension is `.afp` are read —
/// subdirectories, symlinks, FIFOs, and other devices are skipped, so a
/// dangling or `/dev/*` symlink cannot abort or hang the scan. Entries
/// are sorted by path for deterministic ingest order. An empty directory
/// yields `Ok(vec![])`.
///
/// Files larger than [`MAX_CACHE_FILE_BYTES`] are rejected ([`AfpError::Io`]
/// of kind [`FileTooLarge`](std::io::ErrorKind::FileTooLarge)).
///
/// **Fails on the first invalid `.afp` file** (error carries the path via
/// [`AfpError::Io`] or a `Deserialize` message naming it) — bulk ingest
/// must not silently drop catalog entries. To skip bad files, use
/// [`iter_cached`], which goes on after an error.
///
/// # Errors
///
/// `AfpError::Io` if the directory or an `.afp` file cannot be read, and
/// `AfpError::Deserialize` if the contents of one are wrong.
pub fn load_all_cached(dir: &Path) -> Result<Vec<(PathBuf, CachedFingerprint)>> {
    load_all_cached_limited(dir, CacheLoadLimits::default())
}

/// Like [`load_all_cached`] with optional aggregate file-count and
/// total-byte caps.
///
/// # Errors
///
/// Same as [`load_all_cached`], plus [`AfpError::InputTooLarge`] when an
/// aggregate limit is exceeded. Its numbers are files for `max_files` and bytes
/// for `max_total_bytes`.
pub fn load_all_cached_limited(
    dir: &Path,
    limits: CacheLoadLimits,
) -> Result<Vec<(PathBuf, CachedFingerprint)>> {
    let files = iter_cached(dir, limits)?;
    // The scan already knows the directory holds more files than allowed.
    // Say so before reading any of them: the limit is there to bound the
    // work, and loading the first `max_files` only to discard them and
    // report the overflow spent all of it.
    if files.excess_files {
        return Err(files.too_many_files());
    }
    let mut out = Vec::with_capacity(files.paths.len());
    for item in files {
        out.push(item?);
    }
    Ok(out)
}

/// Iterator over sorted `.afp` files in `dir` with optional aggregate
/// limits applied as entries are loaded.
///
/// # Errors
///
/// Returns `Err` when the directory cannot be read. Individual load
/// failures are returned as `Item = Err(...)`.
pub fn iter_cached(dir: &Path, limits: CacheLoadLimits) -> Result<CacheDirIter> {
    let entries = fs::read_dir(dir).map_err(|e| AfpError::io_with_path(dir.to_path_buf(), e))?;
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut kept: std::collections::BinaryHeap<PathBuf> = std::collections::BinaryHeap::new();
    let mut afp_count = 0usize;
    for entry in entries {
        let entry = entry.map_err(|e| AfpError::io_with_path(dir.to_path_buf(), e))?;
        let path = entry.path();
        let is_afp = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(AFP_EXT));
        // The name first: asking for the type can fail, for example for a
        // temporary file that is gone by now.
        if !is_afp {
            continue;
        }
        let file_type = entry
            .file_type()
            .map_err(|e| AfpError::io_with_path(&path, e))?;
        if file_type.is_file() {
            afp_count += 1;
            match limits.max_files {
                // Keep the `max_files` smallest paths (a bounded max-heap),
                // so the retained set is the first N in sorted order rather
                // than whichever N `read_dir` happened to return first, and
                // memory stays O(max_files) on huge directories.
                Some(max_files) => {
                    kept.push(path);
                    if kept.len() > max_files {
                        kept.pop();
                    }
                }
                None => paths.push(path),
            }
        }
    }
    if limits.max_files.is_some() {
        paths = kept.into_sorted_vec();
    } else {
        paths.sort();
    }
    let excess_files = limits
        .max_files
        .is_some_and(|max_files| afp_count > max_files);
    Ok(CacheDirIter {
        paths,
        index: 0,
        limits,
        bytes_loaded: 0,
        files_loaded: 0,
        excess_files,
        afp_count,
        done: false,
    })
}

/// Lazy directory scan for `.afp` fingerprints.
pub struct CacheDirIter {
    paths: Vec<PathBuf>,
    index: usize,
    limits: CacheLoadLimits,
    bytes_loaded: u64,
    files_loaded: usize,
    excess_files: bool,
    afp_count: usize,
    /// Set once an aggregate limit has been reported: the scan is over, so
    /// a consumer that skips `Err` items cannot keep loading later files
    /// past the budget.
    done: bool,
}

impl core::fmt::Debug for CacheDirIter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CacheDirIter")
            .field("index", &self.index)
            .field("files_loaded", &self.files_loaded)
            .field("bytes_loaded", &self.bytes_loaded)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl CacheDirIter {
    /// The error for a directory holding more `.afp` files than
    /// `max_files` allows.
    fn too_many_files(&self) -> AfpError {
        AfpError::InputTooLarge {
            limit: self.limits.max_files.unwrap_or(0),
            provided: self.afp_count,
        }
    }

    /// The error for a file of `file_bytes` that does not fit in what is
    /// left of the `max_total` byte budget.
    fn over_byte_budget(&self, max_total: u64, file_bytes: u64) -> AfpError {
        let saturate = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
        AfpError::InputTooLarge {
            limit: saturate(max_total),
            provided: saturate(self.bytes_loaded.saturating_add(file_bytes)),
        }
    }
}

impl Iterator for CacheDirIter {
    type Item = Result<(PathBuf, CachedFingerprint)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let path = match self.paths.get_mut(self.index) {
            Some(path) => {
                self.index += 1;
                // Each path is yielded once; move it out rather than clone.
                core::mem::take(path)
            }
            None => {
                if self.excess_files {
                    self.excess_files = false;
                    self.done = true;
                    return Some(Err(self.too_many_files()));
                }
                return None;
            }
        };
        let remaining = self
            .limits
            .max_total_bytes
            .map(|max_total| (max_total, max_total.saturating_sub(self.bytes_loaded)));
        if let Some((max_total, 0)) = remaining {
            self.done = true;
            return Some(Err(self.over_byte_budget(max_total, 1)));
        }
        // The size check happens on the opened handle, inside the read: a
        // file is rejected before any of its content is read, and the size
        // belongs to the file actually opened (a separate `lstat` by path
        // used to run first, for the same answer).
        let cap = remaining.map_or(MAX_CACHE_FILE_BYTES, |(_, left)| {
            left.min(MAX_CACHE_FILE_BYTES)
        });
        let bytes = match open_cache_file_for_read(&path)
            .map_err(ReadError::from)
            .and_then(|mut file| read_handle_with_limit(&path, &mut file, cap))
        {
            Ok(b) => b,
            Err(e) => {
                // Too large for what is left of the total budget: that is
                // the aggregate limit, and it ends the scan.
                if let (ReadError::TooLarge(bytes), Some((max_total, left))) = (&e, remaining)
                    && *bytes > left
                {
                    self.done = true;
                    return Some(Err(self.over_byte_budget(max_total, *bytes)));
                }
                return Some(Err(e.for_file(&path)));
            }
        };
        let fp = match CachedFingerprint::from_blob(&bytes)
            .and_then(|fp| crate::serial::check_whole_file(&bytes).map(|()| fp))
            .map_err(|e| in_file(&path, e))
        {
            Ok(fp) => fp,
            Err(e) => return Some(Err(e)),
        };
        self.bytes_loaded += bytes.len() as u64;
        self.files_loaded += 1;
        Some(Ok((path, fp)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classical::{WangFingerprint, WangHash};

    /// Unique temp dir per test, cleaned up on drop.
    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "audiofp_cache_test_{tag}_{}_{}_{n}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A directory over `max_files` is refused before any file is read.
    /// The first file here is not a valid `.afp`: loading used to open,
    /// read and parse the first `max_files` entries before the count was
    /// reported, so this returned that file's parse error instead.
    #[test]
    fn too_many_files_is_reported_before_any_file_is_read() {
        let dir = TempDir::new("too_many");
        std::fs::write(dir.0.join("a.afp"), b"not a fingerprint").unwrap();
        for n in 0..3 {
            cache_to_file(&one_hash_fp(n), &dir.0.join(format!("b{n}.afp"))).unwrap();
        }
        let limits = CacheLoadLimits {
            max_files: Some(3),
            max_total_bytes: None,
        };
        let err = load_all_cached_limited(&dir.0, limits).unwrap_err();
        assert!(
            matches!(
                err,
                AfpError::InputTooLarge {
                    limit: 3,
                    provided: 4
                }
            ),
            "{err:?}"
        );
        // The streaming iterator keeps its contract: items first, then the
        // overflow.
        let items: Vec<_> = iter_cached(&dir.0, limits).unwrap().collect();
        assert!(matches!(items[0], Err(AfpError::Deserialize(_))));
        assert!(matches!(
            items.last(),
            Some(Err(AfpError::InputTooLarge { limit: 3, .. }))
        ));
    }

    #[test]
    fn roundtrip_wang_cache_file() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0xDEAD_BEEF,
                t_anchor: 42,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("roundtrip");
        let path = dir.0.join("t.afp");
        cache_to_file(&fp, &path).unwrap();
        let restored: WangFingerprint = load_from_cache(&path).unwrap();
        assert_eq!(restored.hashes, fp.hashes);
        assert_eq!(restored.frames_per_sec, fp.frames_per_sec);
    }

    #[test]
    fn roundtrip_panako_and_haitsma_cache_files() {
        use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, PanakoHash};

        let panako = PanakoFingerprint {
            hashes: vec![PanakoHash {
                hash: 0x1234_5678,
                t_anchor: 10,
                t_c: 20,
            }],
            frames_per_sec: 62.5,
        };
        let haitsma = HaitsmaFingerprint {
            frames: vec![0xAAAA_BBBB, 0x1111_2222],
            frames_per_sec: 78.125,
        };

        let dir = TempDir::new("roundtrip_pa");
        let p_path = dir.0.join("p.afp");
        let h_path = dir.0.join("h.afp");
        cache_to_file(&panako, &p_path).unwrap();
        cache_to_file(&haitsma, &h_path).unwrap();

        let p_restored: PanakoFingerprint = load_from_cache(&p_path).unwrap();
        assert_eq!(p_restored.hashes, panako.hashes);
        assert_eq!(p_restored.frames_per_sec, panako.frames_per_sec);

        let h_restored: HaitsmaFingerprint = load_from_cache(&h_path).unwrap();
        assert_eq!(h_restored.frames, haitsma.frames);
        assert_eq!(h_restored.frames_per_sec, haitsma.frames_per_sec);
    }

    #[test]
    fn load_all_cached_sorts_and_ignores_other_extensions() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("scan");
        cache_to_file(&fp, &dir.0.join("a.afp")).unwrap();
        cache_to_file(&fp, &dir.0.join("c.afp")).unwrap();
        std::fs::write(dir.0.join("notes.txt"), "not a fingerprint").unwrap();
        // Subdirectory with an .afp inside — must be skipped (non-recursive).
        let sub = dir.0.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        cache_to_file(&fp, &sub.join("b.afp")).unwrap();

        let loaded = load_all_cached(&dir.0).unwrap();
        let names: Vec<&str> = loaded
            .iter()
            .map(|(p, _)| p.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(names, ["a.afp", "c.afp"]);
        // Sortedness (not a fixed global order — Windows sorts differently).
        let sorted = {
            let mut v = loaded.clone();
            v.sort_by(|a, b| a.0.cmp(&b.0));
            v
        };
        assert_eq!(loaded, sorted);
        // Every entry is the fingerprint we cached.
        for (_, cached) in &loaded {
            assert_eq!(cached, &CachedFingerprint::Wang(fp.clone()));
        }
    }

    #[test]
    fn load_all_cached_empty_dir_is_ok() {
        let dir = TempDir::new("empty");
        let loaded = load_all_cached(&dir.0).unwrap();
        assert!(loaded.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_afp_files_are_skipped_not_followed() {
        // A `*.afp` symlink could point at /dev/zero (unbounded read) or
        // dangle (would abort the whole scan). Both must be skipped.
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("symlink");
        cache_to_file(&fp, &dir.0.join("real.afp")).unwrap();
        std::os::unix::fs::symlink("/dev/zero", dir.0.join("zero.afp")).unwrap();
        std::os::unix::fs::symlink(dir.0.join("nope"), dir.0.join("dead.afp")).unwrap();

        let loaded = load_all_cached(&dir.0).expect("symlinks must not abort the scan");
        let names: Vec<&str> = loaded
            .iter()
            .map(|(p, _)| p.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(names, ["real.afp"], "only regular files are loaded");
    }

    #[cfg(unix)]
    #[test]
    fn load_from_cache_rejects_a_symlink_pointing_at_a_device() {
        let dir = TempDir::new("symlink_device");
        let link = dir.0.join("zero.afp");
        std::os::unix::fs::symlink("/dev/zero", &link).unwrap();
        let err = load_from_cache::<WangFingerprint>(&link).unwrap_err();
        assert!(
            matches!(err, AfpError::Io(_)),
            "device symlink must be an Io error, got {err:?}"
        );
    }

    #[test]
    fn load_all_cached_missing_dir_is_io_error() {
        let missing = TempDir::new("missing").0.join("does_not_exist");
        let err = load_all_cached(&missing).unwrap_err();
        assert!(err.to_string().contains("does_not_exist"), "got: {err}");
    }

    #[test]
    fn load_all_cached_corrupt_file_fails_with_path_in_error() {
        let fp = WangFingerprint {
            hashes: vec![],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("corrupt");
        cache_to_file(&fp, &dir.0.join("good.afp")).unwrap();
        std::fs::write(dir.0.join("bad.afp"), b"garbage bytes, no magic").unwrap();

        let err = load_all_cached(&dir.0).unwrap_err();
        assert!(
            err.to_string().contains("bad.afp"),
            "error must name the corrupt file: {err}"
        );
    }

    #[test]
    fn load_all_cached_mixed_algorithms() {
        use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, PanakoHash};

        let wang = WangFingerprint {
            hashes: vec![WangHash {
                hash: 9,
                t_anchor: 3,
            }],
            frames_per_sec: 62.5,
        };
        let panako = PanakoFingerprint {
            hashes: vec![PanakoHash {
                hash: 5,
                t_anchor: 1,
                t_c: 3,
            }],
            frames_per_sec: 62.5,
        };
        let haitsma = HaitsmaFingerprint {
            frames: vec![7, 8],
            frames_per_sec: 78.125,
        };

        let dir = TempDir::new("mixed");
        cache_to_file(&wang, &dir.0.join("w.afp")).unwrap();
        cache_to_file(&panako, &dir.0.join("p.afp")).unwrap();
        cache_to_file(&haitsma, &dir.0.join("h.afp")).unwrap();

        let loaded = load_all_cached(&dir.0).unwrap();
        assert_eq!(loaded.len(), 3);
        for (path, cached) in &loaded {
            let name = path.file_name().unwrap().to_str().unwrap();
            match cached {
                CachedFingerprint::Wang(fp) => {
                    assert_eq!(name, "w.afp");
                    assert_eq!(fp.hashes, wang.hashes);
                }
                CachedFingerprint::Panako(fp) => {
                    assert_eq!(name, "p.afp");
                    assert_eq!(fp.hashes, panako.hashes);
                }
                CachedFingerprint::Haitsma(fp) => {
                    assert_eq!(name, "h.afp");
                    assert_eq!(fp.frames, haitsma.frames);
                }
            }
        }
    }

    #[test]
    fn load_from_cache_missing_file_is_io_error_with_path() {
        let dir = TempDir::new("missing_file");
        let missing = dir.0.join("nope.afp");
        let err = load_from_cache::<WangFingerprint>(&missing).unwrap_err();
        assert!(err.to_string().contains("nope.afp"), "got: {err}");
    }

    #[test]
    fn cache_file_bytes_identical_to_to_bytes() {
        // Pins the "no extra wrapper bytes" contract: a .afp file on disk
        // is exactly fp.to_bytes().
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0xFF,
                t_anchor: 7,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("identical");
        let path = dir.0.join("bytes.afp");
        cache_to_file(&fp, &path).unwrap();
        let on_disk = std::fs::read(&path).unwrap();
        assert_eq!(on_disk, fp.to_bytes());
    }

    #[test]
    fn cached_fingerprint_partial_eq_per_variant() {
        use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, PanakoHash};

        let panako = PanakoFingerprint {
            hashes: vec![PanakoHash {
                hash: 5,
                t_anchor: 1,
                t_c: 3,
            }],
            frames_per_sec: 62.5,
        };
        let haitsma = HaitsmaFingerprint {
            frames: vec![7, 8],
            frames_per_sec: 78.125,
        };

        // Same-variant equality (Panako and Haitsma arms)…
        assert_eq!(
            CachedFingerprint::Panako(panako.clone()),
            CachedFingerprint::Panako(panako.clone())
        );
        assert_eq!(
            CachedFingerprint::Haitsma(haitsma.clone()),
            CachedFingerprint::Haitsma(haitsma.clone())
        );
        // …and field-wise inequality inside each variant.
        let panako_other = PanakoFingerprint {
            hashes: vec![PanakoHash {
                hash: 6,
                t_anchor: 1,
                t_c: 3,
            }],
            frames_per_sec: 62.5,
        };
        assert_ne!(
            CachedFingerprint::Panako(panako),
            CachedFingerprint::Panako(panako_other)
        );
        let haitsma_other = HaitsmaFingerprint {
            frames: vec![7, 9],
            frames_per_sec: 78.125,
        };
        assert_ne!(
            CachedFingerprint::Haitsma(haitsma.clone()),
            CachedFingerprint::Haitsma(haitsma_other)
        );
        // Cross-variant inequality (the `_ => false` arm).
        assert_ne!(
            CachedFingerprint::Wang(WangFingerprint {
                hashes: vec![],
                frames_per_sec: 62.5
            }),
            CachedFingerprint::Haitsma(haitsma)
        );
    }

    #[test]
    fn cache_to_file_atomic_roundtrip() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0xABCD,
                t_anchor: 1,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("atomic_ok");
        let path = dir.0.join("atomic.afp");
        cache_to_file_atomic(&fp, &path).unwrap();
        let restored: WangFingerprint = load_from_cache(&path).unwrap();
        assert_eq!(restored.hashes, fp.hashes);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_failure_preserves_existing_cache() {
        use std::os::unix::fs::PermissionsExt;

        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0x11,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("atomic_preserve");
        let path = dir.0.join("keep.afp");
        cache_to_file(&fp, &path).unwrap();
        let before = std::fs::read(&path).unwrap();

        let mut perms = std::fs::metadata(&dir.0).unwrap().permissions();
        perms.set_mode(0o555);
        std::fs::set_permissions(&dir.0, perms).unwrap();

        let fp2 = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0x22,
                t_anchor: 1,
            }],
            frames_per_sec: 62.5,
        };
        assert!(cache_to_file_atomic(&fp2, &path).is_err());
        let after = std::fs::read(&path).unwrap();
        assert_eq!(before, after, "failed atomic write must not truncate cache");
    }

    #[test]
    fn iter_cached_respects_aggregate_limits() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("iter_limits");
        cache_to_file(&fp, &dir.0.join("a.afp")).unwrap();
        cache_to_file(&fp, &dir.0.join("b.afp")).unwrap();

        let limits = CacheLoadLimits {
            max_files: Some(1),
            max_total_bytes: None,
        };
        let mut iter = iter_cached(&dir.0, limits).unwrap();
        assert!(iter.next().unwrap().is_ok());
        match iter.next() {
            Some(Err(AfpError::InputTooLarge {
                limit: 1,
                provided: 2,
            })) => {}
            other => panic!("expected InputTooLarge when more .afp files remain, got {other:?}"),
        }

        let one = load_from_cache::<WangFingerprint>(&dir.0.join("a.afp")).unwrap();
        let bytes_one = one.to_cache_bytes().len() as u64;
        let limits = CacheLoadLimits {
            max_files: None,
            max_total_bytes: Some(bytes_one),
        };
        let err = load_all_cached_limited(&dir.0, limits).unwrap_err();
        assert!(
            matches!(err, AfpError::InputTooLarge { .. }),
            "byte budget exhaustion must error, got {err:?}"
        );
    }

    fn one_hash_fp(n: u32) -> WangFingerprint {
        WangFingerprint {
            hashes: (0..n)
                .map(|i| WangHash {
                    hash: i,
                    t_anchor: i,
                })
                .collect(),
            frames_per_sec: 62.5,
        }
    }

    /// `max_files` must keep the first N paths in sorted order. It used to
    /// keep whichever N `read_dir` returned first and sort only those.
    #[test]
    fn max_files_keeps_the_sorted_prefix() {
        let dir = TempDir::new("max_files_sorted");
        for name in ["h", "c", "f", "a", "g", "b", "e", "d"] {
            cache_to_file(&one_hash_fp(1), &dir.0.join(format!("{name}.afp"))).unwrap();
        }
        let limits = CacheLoadLimits {
            max_files: Some(2),
            max_total_bytes: None,
        };
        let items: Vec<_> = iter_cached(&dir.0, limits).unwrap().collect();
        let names: Vec<_> = items
            .iter()
            .filter_map(|r| r.as_ref().ok())
            .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a.afp", "b.afp"]);
        assert!(matches!(
            items.last(),
            Some(Err(AfpError::InputTooLarge {
                limit: 2,
                provided: 8
            }))
        ));
    }

    /// After the byte budget is reported, the scan is over: a consumer that
    /// skips `Err` items must not go on to load a later, smaller file.
    #[test]
    fn byte_budget_error_ends_the_iteration() {
        let dir = TempDir::new("budget_fused");
        cache_to_file(&one_hash_fp(1), &dir.0.join("a.afp")).unwrap();
        cache_to_file(&one_hash_fp(100), &dir.0.join("b.afp")).unwrap();
        cache_to_file(&one_hash_fp(1), &dir.0.join("c.afp")).unwrap();
        let small = one_hash_fp(1).to_cache_bytes().len() as u64;
        let limits = CacheLoadLimits {
            max_files: None,
            max_total_bytes: Some(small * 2),
        };
        let mut iter = iter_cached(&dir.0, limits).unwrap();
        assert!(iter.next().unwrap().is_ok(), "a.afp fits");
        assert!(
            matches!(iter.next(), Some(Err(AfpError::InputTooLarge { .. }))),
            "b.afp exceeds the remaining budget"
        );
        assert!(iter.next().is_none(), "c.afp must not load past the budget");
    }

    /// The atomic write must not leave the final file 0600: it keeps an
    /// existing file's mode, as `cache_to_file` does.
    #[cfg(unix)]
    #[test]
    fn atomic_write_preserves_the_existing_mode() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("atomic_mode");
        let path = dir.0.join("a.afp");
        cache_to_file(&one_hash_fp(1), &path).unwrap();
        // None of these is what the usual umask gives a new file.
        for mode in [0o600, 0o640, 0o440, 0o666] {
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
            cache_to_file_atomic(&one_hash_fp(2), &path).unwrap();
            let after = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(after, mode, "{after:o} instead of {mode:o}");
            let loaded: WangFingerprint = load_from_cache(&path).unwrap();
            assert_eq!(loaded.hashes.len(), 2);
        }
    }

    /// The old file is replaced, not written over: whoever has it open reads
    /// it to its end.
    #[cfg(unix)]
    #[test]
    fn atomic_write_leaves_an_open_reader_its_file() {
        let dir = TempDir::new("atomic_reader");
        let path = dir.0.join("a.afp");
        cache_to_file(&one_hash_fp(1), &path).unwrap();
        let mut reader = File::open(&path).unwrap();
        cache_to_file_atomic(&one_hash_fp(3), &path).unwrap();
        let mut old = Vec::new();
        reader.read_to_end(&mut old).unwrap();
        assert_eq!(old, one_hash_fp(1).to_bytes());
        assert_eq!(fs::read(&path).unwrap(), one_hash_fp(3).to_bytes());
    }

    /// The temporary name must not depend on the process id, which is 1 in
    /// every container, nor start over with the process: after eight crashes a
    /// file could not be written any more.
    #[test]
    fn temporary_names_do_not_repeat() {
        let names: std::collections::HashSet<u64> = (0..1_000).map(|_| random_u64()).collect();
        assert_eq!(names.len(), 1_000);
    }

    /// A name as long as the file system allows, and one that is not UTF-8,
    /// work for both writers.
    #[cfg(target_os = "linux")]
    #[test]
    fn atomic_write_takes_every_name_that_a_plain_write_takes() {
        use std::os::unix::ffi::OsStringExt;
        let dir = TempDir::new("atomic_names");
        let mut invalid = vec![0xFF_u8; 200];
        invalid.extend_from_slice(b".afp");
        for name in [
            std::ffi::OsString::from(format!("{}.afp", "n".repeat(251))),
            std::ffi::OsString::from_vec(invalid),
        ] {
            let path = dir.0.join(name);
            cache_to_file(&one_hash_fp(1), &path).unwrap();
            cache_to_file_atomic(&one_hash_fp(2), &path).unwrap();
            let loaded: WangFingerprint = load_from_cache(&path).unwrap();
            assert_eq!(loaded.hashes.len(), 2);
        }
    }

    /// Neither writer replaces a good file with one that cannot be loaded.
    #[test]
    fn a_fingerprint_that_cannot_be_loaded_is_not_written() {
        let dir = TempDir::new("unreadable");
        let path = dir.0.join("a.afp");
        cache_to_file(&one_hash_fp(1), &path).unwrap();
        for frames_per_sec in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
            let bad = WangFingerprint {
                frames_per_sec,
                ..one_hash_fp(2)
            };
            for write in [cache_to_file, cache_to_file_atomic] {
                let error = write(&bad, &path).unwrap_err();
                assert!(matches!(error, AfpError::Deserialize(_)), "{error:?}");
                assert!(error.to_string().contains("a.afp"), "{error}");
                assert_eq!(fs::read(&path).unwrap(), one_hash_fp(1).to_bytes());
            }
        }
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1, "a file was left");
    }

    /// A damaged hash count made a file load with the hashes beyond it
    /// missing, and nothing said so.
    #[test]
    fn a_file_with_more_hashes_than_declared_is_rejected() {
        let dir = TempDir::new("short_count");
        let path = dir.0.join("a.afp");
        for count in [0_u32, 1, 9, 11, u32::MAX] {
            let mut bytes = one_hash_fp(10).to_bytes();
            bytes[10..14].copy_from_slice(&count.to_le_bytes());
            fs::write(&path, &bytes).unwrap();
            for error in [
                load_from_cache::<WangFingerprint>(&path).unwrap_err(),
                load_all_cached(&dir.0).unwrap_err(),
            ] {
                assert!(matches!(error, AfpError::Deserialize(_)), "{error:?}");
                assert!(error.to_string().contains("a.afp"), "{error}");
            }
        }
    }

    /// A type of the caller's own may have its own format.
    #[test]
    fn a_foreign_format_is_left_to_its_type() {
        #[derive(Debug)]
        struct Foreign(Vec<u8>);
        impl CacheableFingerprint for Foreign {
            fn to_cache_bytes(&self) -> Vec<u8> {
                self.0.clone()
            }
            fn from_cache_bytes(bytes: &[u8]) -> Result<Self> {
                Ok(Self(bytes.to_vec()))
            }
        }
        let dir = TempDir::new("foreign");
        let path = dir.0.join("a.afp");
        for bytes in [
            &b""[..],
            b"something else entirely",
            b"AUDIOFP\0\x01\xC8 own",
        ] {
            cache_to_file_atomic(&Foreign(bytes.to_vec()), &path).unwrap();
            assert_eq!(load_from_cache::<Foreign>(&path).unwrap().0, bytes);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symbolic_link_is_not_followed() {
        let dir = TempDir::new("link");
        cache_to_file(&one_hash_fp(1), &dir.0.join("real.bin")).unwrap();
        let link = dir.0.join("link.afp");
        std::os::unix::fs::symlink("real.bin", &link).unwrap();
        let error = load_from_cache::<WangFingerprint>(&link).unwrap_err();
        assert!(error.to_string().contains("symbolic link"), "{error}");
        assert!(load_all_cached(&dir.0).unwrap().is_empty());
    }

    /// Opening a FIFO for reading blocks until a writer comes.
    #[cfg(unix)]
    #[test]
    fn a_fifo_is_rejected_without_waiting_for_a_writer() {
        let dir = TempDir::new("fifo");
        let fifo = dir.0.join("pipe.afp");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        if !made.is_ok_and(|status| status.success()) {
            return; // No `mkfifo` on this machine: nothing to test with.
        }
        let (sender, loaded) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(load_from_cache::<WangFingerprint>(&fifo)));
        let result = loaded
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the load waits for a writer");
        assert!(matches!(result, Err(AfpError::Io(_))), "{result:?}");
    }

    #[test]
    fn the_extension_may_be_in_capitals() {
        let dir = TempDir::new("capitals");
        cache_to_file(&one_hash_fp(1), &dir.0.join("A.AFP")).unwrap();
        cache_to_file(&one_hash_fp(1), &dir.0.join("b.afp.tmp")).unwrap();
        assert_eq!(load_all_cached(&dir.0).unwrap().len(), 1);
    }

    #[test]
    fn the_byte_budget_covers_all_files_together() {
        let dir = TempDir::new("budget_sum");
        for name in ["a", "b", "c", "d"] {
            cache_to_file(&one_hash_fp(5), &dir.0.join(format!("{name}.afp"))).unwrap();
        }
        let one = one_hash_fp(5).to_bytes().len() as u64;
        for (budget, fitting) in [(3 * one - 1, 2), (3 * one, 3), (4 * one, 4)] {
            let limits = CacheLoadLimits::default().with_max_total_bytes(Some(budget));
            let items: Vec<_> = iter_cached(&dir.0, limits).unwrap().collect();
            let loaded = items.iter().filter(|item| item.is_ok()).count();
            assert_eq!(loaded, fitting, "budget of {budget} bytes");
            // One error, and nothing after it.
            assert_eq!(items.len(), if fitting == 4 { 4 } else { fitting + 1 });
        }
    }

    #[test]
    fn max_files_zero_on_nonempty_dir_errors() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("max_files_zero");
        cache_to_file(&fp, &dir.0.join("a.afp")).unwrap();

        let limits = CacheLoadLimits {
            max_files: Some(0),
            max_total_bytes: None,
        };
        let mut iter = iter_cached(&dir.0, limits).unwrap();
        match iter.next() {
            Some(Err(AfpError::InputTooLarge {
                limit: 0,
                provided: 1,
            })) => {}
            other => panic!("expected InputTooLarge for max_files=0, got {other:?}"),
        }
    }

    #[test]
    fn max_total_bytes_rejects_before_reading_oversized_file() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("max_bytes");
        cache_to_file(&fp, &dir.0.join("a.afp")).unwrap();
        cache_to_file(&fp, &dir.0.join("b.afp")).unwrap();
        let one_file_bytes = fp.to_cache_bytes().len() as u64;

        let limits = CacheLoadLimits {
            max_files: None,
            max_total_bytes: Some(one_file_bytes),
        };
        let mut iter = iter_cached(&dir.0, limits).unwrap();
        assert!(iter.next().unwrap().is_ok(), "first file fits byte cap");
        match iter.next() {
            Some(Err(AfpError::InputTooLarge { .. })) => {}
            other => panic!("expected InputTooLarge when byte budget exhausted, got {other:?}"),
        }
    }

    #[test]
    fn corrupt_file_errors_and_does_not_fuse_with_limits() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("corrupt_iter");
        cache_to_file(&fp, &dir.0.join("good.afp")).unwrap();
        std::fs::write(dir.0.join("bad.afp"), b"not a fingerprint").unwrap();

        let limits = CacheLoadLimits {
            max_files: Some(10),
            max_total_bytes: None,
        };
        let iter = iter_cached(&dir.0, limits).unwrap();
        let mut saw_good = false;
        let mut saw_bad_err = false;
        for item in iter {
            match item {
                Ok((path, _)) => {
                    assert_eq!(path.file_name().unwrap(), "good.afp");
                    saw_good = true;
                }
                Err(e) => {
                    assert!(
                        e.to_string().contains("bad.afp"),
                        "corrupt file must surface its path: {e}"
                    );
                    saw_bad_err = true;
                }
            }
        }
        assert!(saw_good, "good file must load before corrupt entry fails");
        assert!(saw_bad_err, "corrupt file must fail with path in error");
    }

    #[test]
    fn atomic_create_new_collision_preserves_existing_temp() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0xBB,
                t_anchor: 1,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("atomic_collision");
        let target = dir.0.join("keep.afp");
        let colliding = dir.0.join(format!(".audiofp-{:016x}.tmp", 0));
        std::fs::write(&colliding, b"unrelated stale temp").unwrap();

        let mut n = 0..;
        cache_to_file_atomic_named(&fp, &target, || n.next().unwrap()).unwrap();
        assert_eq!(
            std::fs::read(&colliding).unwrap(),
            b"unrelated stale temp",
            "pre-existing colliding temp path must not be deleted on create_new failure"
        );
        let restored: WangFingerprint = load_from_cache(&target).unwrap();
        assert_eq!(restored.hashes, fp.hashes);
    }

    #[test]
    fn envelope_per_variant() {
        use crate::classical::{HaitsmaFingerprint, PanakoFingerprint, PanakoHash};

        let panako = PanakoFingerprint {
            hashes: vec![PanakoHash {
                hash: 5,
                t_anchor: 1,
                t_c: 3,
            }],
            frames_per_sec: 62.5,
        };
        let haitsma = HaitsmaFingerprint {
            frames: vec![7, 8, 9],
            frames_per_sec: 78.125,
        };

        let p_env = CachedFingerprint::Panako(panako).envelope();
        assert_eq!(p_env.algorithm, "panako-v3");
        assert_eq!(p_env.sample_rate, 8_000);
        assert_eq!(p_env.hash_count, 1);
        assert_eq!(p_env.frames_per_sec, 62.5);

        let h_env = CachedFingerprint::Haitsma(haitsma).envelope();
        assert_eq!(h_env.algorithm, "haitsma-v2");
        assert_eq!(h_env.sample_rate, 5_000);
        assert_eq!(h_env.hash_count, 3);
        assert_eq!(h_env.frames_per_sec, 78.125);
    }

    #[test]
    fn wang_envelope_from_cached_fingerprint() {
        let wang = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0x42,
                t_anchor: 3,
            }],
            frames_per_sec: 62.5,
        };
        let env = CachedFingerprint::Wang(wang).envelope();
        assert_eq!(env.algorithm, "wang-v1");
        assert_eq!(env.sample_rate, 8_000);
        assert_eq!(env.hash_count, 1);
        assert_eq!(env.frames_per_sec, 62.5);
    }

    #[test]
    fn actual_read_rejects_growth_without_trusting_metadata() {
        let path = Path::new("growing.afp");
        let mut source = std::io::Cursor::new(vec![7; 64]);
        let result = read_limited(path, &mut source, 8, 0);
        assert!(matches!(result, Err(ReadError::TooLarge(9))));
        assert_eq!(source.position(), 9, "read only one byte beyond budget");
        let exact = read_limited(path, std::io::Cursor::new(vec![7; 8]), 8, 8).unwrap();
        assert_eq!(exact, vec![7; 8]);
    }

    #[test]
    fn iterator_handles_files_removed_after_enumeration() {
        for budget in [None, Some(1000)] {
            let dir = TempDir::new("removed_after_list");
            let path = dir.0.join("gone.afp");
            std::fs::write(&path, b"placeholder").unwrap();
            let mut iter = iter_cached(
                &dir.0,
                CacheLoadLimits {
                    max_files: None,
                    max_total_bytes: budget,
                },
            )
            .unwrap();
            std::fs::remove_file(&path).unwrap();
            assert!(matches!(iter.next(), Some(Err(AfpError::Io(_)))));
            assert!(iter.next().is_none());
        }
    }

    #[cfg(unix)]
    #[test]
    fn handle_reader_rejects_directories_and_devices() {
        let dir = TempDir::new("non_regular_handle");
        for path in [dir.0.as_path(), Path::new("/dev/null")] {
            let mut file = File::open(path).unwrap();
            let result = read_handle_with_limit(path, &mut file, 32);
            assert!(matches!(result, Err(ReadError::Failed(AfpError::Io(_)))));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn handle_reader_rejects_a_symlink_handle_without_following() {
        use std::os::unix::fs::OpenOptionsExt;
        let dir = TempDir::new("symlink_handle");
        let path = dir.0.join("link.afp");
        std::os::unix::fs::symlink("missing.afp", &path).unwrap();
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH | libc::O_NOFOLLOW)
            .open(&path)
            .unwrap();
        let result = read_handle_with_limit(&path, &mut file, 32);
        assert!(
            matches!(result, Err(ReadError::Failed(AfpError::Io(ref err)))
            if err.source.to_string().contains("symlink"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn load_from_cache_rejects_file_over_max_bytes() {
        let dir = TempDir::new("oversized");
        let path = dir.0.join("huge.afp");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            use std::io::Write;
            f.write_all(b"AUDIOFP\0").unwrap();
            f.set_len(MAX_CACHE_FILE_BYTES + 1).unwrap();
        }
        // The error names the file, also when a directory scan runs into it.
        let limits = CacheLoadLimits::default().with_max_total_bytes(Some(u64::MAX));
        for error in [
            load_from_cache::<WangFingerprint>(&path).unwrap_err(),
            load_all_cached(&dir.0).unwrap_err(),
            load_all_cached_limited(&dir.0, limits).unwrap_err(),
        ] {
            let text = error.to_string();
            assert!(text.contains("huge.afp"), "{text}");
            assert!(
                text.contains(&(MAX_CACHE_FILE_BYTES + 1).to_string()),
                "{text}"
            );
            let AfpError::Io(io) = error else {
                panic!("expected an I/O error, got {text}");
            };
            assert_eq!(io.kind, std::io::ErrorKind::FileTooLarge);
        }
    }

    #[test]
    fn atomic_rename_to_directory_fails_and_drops_temp() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0x99,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("atomic_rename_fail");
        let target = dir.0.join("blocked.afp");
        std::fs::create_dir(&target).unwrap();
        let err = cache_to_file_atomic(&fp, &target).unwrap_err();
        assert!(
            err.to_string().contains("blocked.afp"),
            "rename failure must name the destination: {err}"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&dir.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .filter(|n| n.to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "failed atomic write must remove its temp file, found {leftovers:?}"
        );
    }

    #[test]
    fn atomic_temp_name_exhaustion_returns_error() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 0x77,
                t_anchor: 1,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("temp_exhaust");
        let target = dir.0.join("out.afp");
        for attempt in 0..8u64 {
            let colliding = dir.0.join(format!(".audiofp-{attempt:016x}.tmp"));
            std::fs::write(&colliding, b"occupied").unwrap();
        }
        let err = {
            let mut n = 0..;
            cache_to_file_atomic_named(&fp, &target, || n.next().unwrap()).unwrap_err()
        };
        assert!(
            err.to_string().contains("unique temporary cache file"),
            "expected temp allocation failure, got {err}"
        );
    }

    #[test]
    fn iter_byte_budget_rejects_second_file_from_metadata() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("byte_meta");
        cache_to_file(&fp, &dir.0.join("a.afp")).unwrap();
        cache_to_file(&fp, &dir.0.join("b.afp")).unwrap();
        let one = fp.to_cache_bytes().len() as u64;
        let limits = CacheLoadLimits {
            max_files: None,
            max_total_bytes: Some(one + one / 2),
        };
        let mut iter = iter_cached(&dir.0, limits).unwrap();
        assert!(iter.next().unwrap().is_ok(), "first file must fit");
        match iter.next() {
            Some(Err(AfpError::InputTooLarge { limit, provided })) => {
                assert_eq!(limit, (one + one / 2) as usize);
                assert_eq!(provided, (one + one) as usize);
            }
            other => panic!("expected metadata byte-budget rejection, got {other:?}"),
        }
    }

    #[test]
    fn iter_byte_budget_zero_remaining_after_first_file() {
        let fp = WangFingerprint {
            hashes: vec![WangHash {
                hash: 1,
                t_anchor: 0,
            }],
            frames_per_sec: 62.5,
        };
        let dir = TempDir::new("byte_zero_remain");
        cache_to_file(&fp, &dir.0.join("a.afp")).unwrap();
        cache_to_file(&fp, &dir.0.join("b.afp")).unwrap();
        let one = fp.to_cache_bytes().len() as u64;
        let limits = CacheLoadLimits {
            max_files: None,
            max_total_bytes: Some(one),
        };
        let mut iter = iter_cached(&dir.0, limits).unwrap();
        assert!(iter.next().unwrap().is_ok());
        match iter.next() {
            Some(Err(AfpError::InputTooLarge { limit, provided })) => {
                assert_eq!(limit, one as usize);
                assert_eq!(provided, one as usize + 1);
            }
            other => panic!("expected zero-remaining byte budget error, got {other:?}"),
        }
    }
}
