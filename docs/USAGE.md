# audiofp Usage Guide

> Complete reference for `audiofp` 0.5.0 — the pure-Rust audio fingerprinting SDK.
>
> This guide explains the public API and documents every algorithm at full
> implement-it-by-hand depth (the complete list of items is on
> [docs.rs](https://docs.rs/audiofp)): exact constants, bit layouts, formulas, ordering
> rules, and failure modes. Every runnable snippet in this guide is compiled as
> part of the crate's CI (they live as a compile-checked fixture), so nothing
> here rots silently.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
- [Core API](#core-api)
  - [Fingerprinter trait](#fingerprinter-trait)
  - [StreamingFingerprinter trait](#streamingfingerprinter-trait)
  - [Shared value types](#shared-value-types)
- [Algorithm Reference](#algorithm-reference)
  - [Resource bounds (all classical configs)](#resource-bounds-all-classical-configs)
  - [Shared front-end](#shared-front-end)
  - [Wang (landmark pairs)](#wang-landmark-pairs)
  - [Panako (triplet hashes)](#panako-triplet-hashes)
  - [Haitsma–Kalker (band-power sign bits)](#haitsmakalker-band-power-sign-bits)
- [Matching / Identification](#matching--identification)
  - [MatchResult semantics](#matchresult-semantics)
  - [WangMatcher](#wangmatcher)
  - [Prebuilt index for repeated 1:1 matches](#prebuilt-index-for-repeated-11-matches)
- [HaitsmaMatcher](#haitsmamatcher)
- [PanakoMatcher](#panakomatcher)
  - [Prebuilt index for repeated 1:1 Panako matches](#prebuilt-index-for-repeated-11-panako-matches)
  - [Tuning match thresholds](#tuning-match-thresholds)
- [1:N helpers and in-memory indexes](#1n-helpers-and-in-memory-indexes)
  - [Mutable catalogs](#mutable-catalogs-insert--remove--live_count--estimated_bytes)
- [Parallel 1:N matching (rayon)](#parallel-1n-matching-rayon)
- [Streaming Fingerprinters](#streaming-fingerprinters)
- [Fingerprint Serialization](#fingerprint-serialization)
  - [Cache files (.afp)](#cache-files-afp)
- [Audio File Decoding](#audio-file-decoding)
- [Classical Watermarking (embed + detect)](#classical-watermarking-embed--detect)
- [DSP Primitives](#dsp-primitives)
- [Async and batching](#async-and-batching)
- [Error Handling](#error-handling)
- [Performance Tips](#performance-tips)
- [Feature Flags](#feature-flags)
- [no_std / Embedded](#no_std--embedded)
- [Determinism Guarantees](#determinism-guarantees)
- [Examples](#examples)

---

## Quick Start

Add the dependency. The default build is `no_std + alloc` with **no codecs**;
for file decoding (`audiofp::io`) enable the codecs you need — see
[Feature Flags](#feature-flags):

```toml
[dependencies]
audiofp = { version = "0.5", features = ["std-mp3", "std-wav"] }
```

### Example 1 — fingerprint raw PCM (no codec features needed)

```rust
use audiofp::classical::Wang;
use audiofp::{Fingerprinter, SampleRate};

fn main() {
    let samples = vec![0.0_f32; 8_000 * 3]; // 3 s of silence @ 8 kHz
    let mut wang = Wang::default();
    let fp = wang.extract(&samples, SampleRate::HZ_8000).unwrap();
    println!("{} hashes", fp.hashes.len()); // silence → 0
    assert_eq!(fp.frames_per_sec, 62.5);
}
```

### Example 2 — fingerprint an MP3 and print the first hashes

```rust
use audiofp::classical::Wang;
use audiofp::io::decode_to_mono_at;
use audiofp::{Fingerprinter, SampleRate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Decode any enabled format to mono f32 at Wang's required 8 kHz.
    let samples = decode_to_mono_at("song.mp3", 8_000)?;

    let mut wang = Wang::default();
    let fp = wang.extract(&samples, SampleRate::HZ_8000)?;

    println!("{} hashes at {:.1} frames/s", fp.hashes.len(), fp.frames_per_sec);
    for h in fp.hashes.iter().take(5) {
        // t_anchor is the anchor's STFT frame index (a plain u32).
        println!("  t_anchor={} hash={:08x}", h.t_anchor, h.hash);
    }
    Ok(())
}
```

### Example 3 — identify a clip against a catalog

```rust
use audiofp::classical::Wang;
use audiofp::io::decode_to_mono_at;
use audiofp::matching::{Matcher, WangMatchConfig, WangMatcher};
use audiofp::{Fingerprinter, SampleRate};

fn fingerprint(
    path: &str,
    wang: &mut Wang,
) -> Result<audiofp::classical::WangFingerprint, Box<dyn std::error::Error>> {
    let samples = decode_to_mono_at(path, 8_000)?;
    Ok(wang.extract(&samples, SampleRate::HZ_8000)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut wang = Wang::default();
    let query = fingerprint("clip.wav", &mut wang)?;
    let refs = vec![
        fingerprint("catalog_a.flac", &mut wang)?,
        fingerprint("catalog_b.flac", &mut wang)?,
    ];

    let matcher = WangMatcher::new(WangMatchConfig::default());
    let m = matcher.match_one(&query, &refs[0]);
    if m.is_match {
        // Positive offset ⇒ the query starts later in the reference.
        println!("match: score={:.3} votes={} offset={} ms",
                 m.score, m.votes, m.offset.ms);
    }
    Ok(())
}
```

### Example 4 — the prelude (fewer imports)

```rust
use audiofp::prelude::*; // Wang, configs, hash types, both traits, error types

fn main() {
    let samples = vec![0.0_f32; 16_000];
    let mut wang = Wang::default();
    let fp = wang.extract(&samples, SampleRate::HZ_8000).unwrap();
    let _ = fp.hashes.len();
}
```

The prelude carries the classical fingerprinters (offline + streaming), their
config/hash types, `AfpError`/`Result`, `SampleRate`/`TimestampMs`,
`FingerprintEnvelope`, and both traits. Feature-gated modules (`io`,
`watermark::classical`) are **not** in the prelude — import those from their own modules.

---

## Core Concepts

### What is an audio fingerprint?

A **perceptual hash** of an audio recording — small enough to store and search
at scale, yet stable across re-encoding, modest noise, and (for Panako) another
speed or tempo. Two recordings of the same song share many hashes; two
unrelated recordings do not.

`audiofp` ships three classical fingerprinters and one keyed classical
watermark embedder/detector:

| Algorithm  | Output          | Rate  | Frame rate | Storage / s        | When to use                            |
| ---------- | --------------- | ----- | ---------- | ------------------ | -------------------------------------- |
| `Wang`     | Landmark pairs  | 8 kHz | 62.5 fps   | ~2.4 KB (fan-out 10) | Music ID; "Shazam-style" matching    |
| `Panako`   | Triplet hashes  | 8 kHz | 62.5 fps   | ~1.5 KB (fan-out 5)  | Played faster, slower or at another tempo |
| `Haitsma`  | 32 bits / frame | 5 kHz | 78.125 fps | 312 B               | Compact dense IDs; lowest latency    |
| `QimBlock` / `LogHost` (classical watermark) | payload + CRC-32 | 16 kHz | — | — | Keyed provenance / asset IDs; blind detection |

All three classical fingerprinters:

- accept mono `f32` PCM, nominally in `[-1.0, 1.0]` (values outside are
  fingerprinted as-is; only NaN/Inf are rejected — see
  [Error Handling](#error-handling))
- **require** their native sample rate (wrong rate → `UnsupportedSampleRate`
  from `extract`; resample first — see
  [Audio File Decoding](#audio-file-decoding))
- need at least **2 seconds** of audio (`min_samples()`)
- produce hash structs that are `#[repr(C)]` + `bytemuck::Pod` — castable
  directly to/from bytes for storage, `mmap`, or IPC

### Matching vs persistence

**In-memory matching is in scope** — see
[Matching / Identification](#matching--identification). Use the matchers or
the 1:N indexes instead of naive hash-set overlap.

**Persistence is out of scope** beyond a simple self-describing binary blob
([Fingerprint Serialization](#fingerprint-serialization)) and its `.afp`
file-cache helper ([Cache files](#cache-files-afp)). There is no
on-disk index, RPC wire format, or database adapter. A typical production
pipeline is:

1. `audiofp` → fingerprints per track (enrolment)
2. Your store (RocksDB, SQLite, object store, …) → durable catalog
3. Load references into memory → `WangIndex` / `match_ranked` / your own
   inverted index over the raw Pod hashes

### The one-minute mental model

For Wang/Panako/Haitsma alike, extraction is a fixed pipeline:

```text
PCM f32 @ native rate
   │  Hann-windowed STFT (real FFT, pre-planned, non-centred framing)
   ▼
power spectrogram  (|X|² per bin — the sqrt is skipped algebraically)
   │  10·log10(max(p, floor)) — dB with a floor
   ▼
[ Wang / Panako ]  2-D peak picking → per-second top-K → pairing/triplets → hashes
[ Haitsma ]        33 log-spaced band energies → sign of band-delta change → 32 bits/frame
```

Matching then looks for **agreement**: Wang votes on a constant time offset,
Panako votes on a (time-scale, offset) line, Haitsma minimises a bit error
rate over sliding alignments, relative to chance. Every matcher outputs the same
[`MatchResult`](#matchresult-semantics) shape.

---

## Core API

### `Fingerprinter` trait

Offline (whole-buffer) extraction. Implementors are stateful only insofar as
they reuse scratch buffers — `extract(a)` never depends on a previous call.

```rust,ignore
// Reference definition (see src/fp.rs). Shown for orientation; use the
// real trait via `use audiofp::Fingerprinter;`.
pub trait Fingerprinter {
    type Output;
    type Config: Clone + Send + Sync;

    fn name(&self) -> &'static str;
    fn config(&self) -> &Self::Config;
    fn required_sample_rate(&self) -> SampleRate;
    fn min_samples(&self) -> usize;
    fn extract(&mut self, samples: &[f32], rate: SampleRate) -> Result<Self::Output>;
}
```

`required_sample_rate()` returns a `SampleRate` — compare it directly against
your audio's rate:

```rust
use audiofp::classical::{Haitsma, Panako, Wang};
use audiofp::Fingerprinter;

fn main() {
    assert_eq!(Wang::default().required_sample_rate().hz(), 8_000);
    assert_eq!(Panako::default().required_sample_rate().hz(), 8_000);
    assert_eq!(Haitsma::default().required_sample_rate().hz(), 5_000);

    // Minimum audio length (2 s at each algorithm's native rate):
    assert_eq!(Wang::default().min_samples(), 16_000);
    assert_eq!(Haitsma::default().min_samples(), 10_000);
}
```

Stable algorithm IDs (`name()`) — persist these alongside hashes if you ever
mix algorithm versions in one catalog:

| Type      | `name()`       |
| --------- | -------------- |
| `Wang`    | `"wang-v1"`    |
| `Panako`  | `"panako-v3"`  |
| `Haitsma` | `"haitsma-v2"` |

`extract` runs, in order: a scan that rejects NaN and infinities
(`NonFiniteSample`) and magnitudes above 1e16 (`SampleOutOfRange`), the
`max_input_samples` check (`InputTooLarge`), the sample-rate check
(`UnsupportedSampleRate`), the `min_samples` check (`AudioTooShort`), then the
algorithm itself.

Long files: `extract_with_progress(samples, rate, callback)` (on each
classical fingerprinter) reports `0.0 → 1.0` through the STFT phase
(~70% of the work) — wire it to a progress bar instead of blocking
silently.

### `StreamingFingerprinter` trait

Incremental, low-latency extraction:

```rust,ignore
// Reference definition (see src/fp.rs).
pub trait StreamingFingerprinter {
    type Frame;

    fn required_sample_rate(&self) -> u32;
    fn push(&mut self, samples: &[f32]) -> Result<Vec<(TimestampMs, Self::Frame)>>;
    fn flush(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>>;
    fn flush_complete(&mut self) -> Result<Vec<(TimestampMs, Self::Frame)>>; // provided
    fn latency_ms(&self) -> u32;

    // Provided callback variants (see warning below):
    fn push_with<F>(&mut self, samples: &[f32], callback: F) -> Result<usize>
    where F: FnMut(TimestampMs, &Self::Frame);
    fn flush_with<F>(&mut self, callback: F) -> Result<usize>
    where F: FnMut(TimestampMs, &Self::Frame);
}
```

Notes that matter in practice:

- **All `push`/`flush` implementations are fallible** and return `Result`
  (since 0.4.0). The classical streams (Wang/Panako/Haitsma) never error on
  valid input.
- `push()` is non-blocking and returns only frames whose full lookahead has
  elapsed. `flush()` drains everything still pending — call it at
  end-of-stream.
- **`flush` lifecycle contract** (all implementations):
  - *Idempotent* — a second `flush` after the stream is drained returns an
    empty `Vec`.
  - *Push after flush is valid* — the stream does not enter a "finished"
    state; continuation audio appends. Call `reset()` on the concrete type to
    start a fresh stream.
- There is **no runtime rate check on `push`** — feeding wrong-rate samples
  produces garbage hashes silently. Assert or resample up front.
- `latency_ms()` is a conservative upper bound from sample-in to hash-out.
- `push_with` / `flush_with` invoke `callback(timestamp, &frame)` per emitted
  frame and return the count — no intermediate `Vec` allocation.
  > **Warning — the defaults allocate.** The provided `push_with` /
  > `flush_with` bodies just call `push` / `flush` and iterate, so they
  > allocate exactly like the `Vec`-returning methods. Only impls marked
  > [`ZeroAllocStreaming`](#zeroallocstreaming-guarantee) override both with
  > true allocation-free paths. Generic code that must not allocate (audio
  > callbacks) should bound on that trait, not this one.

- `flush` ends a passage and keeps the stream going; `flush_complete` ends the
  stream. Up to a second of a Wang or Panako stream is undecided when it ends,
  and `flush` decides it as if a whole second were there, which can lose hashes.

> **Bit-exact guarantee.** Feeding the same audio in any chunking pattern
> (including 1-sample-per-push) and ending with `flush_complete` produces the
> identical hash *multiset* as a single `Fingerprinter::extract` over the full
> buffer. With `flush` the last second can differ. This is pinned by
> in-tree tests (`streaming_offline_equivalence`,
> `streaming_chunk_size_invariant`, `streaming_with_one_sample_chunks_…`).

### Shared value types

#### `SampleRate`

Newtype around `NonZeroU32`:

```rust
use audiofp::SampleRate;

fn main() {
    let r = SampleRate::HZ_44100;              // 44_100
    let r = SampleRate::new(32_000).unwrap();  // any non-zero rate
    assert!(SampleRate::new(0).is_none());
    println!("{r:?} runs at {} Hz", r.hz());
}
```

| Constant   | Hz      | Used by                        |
| ---------- | ------- | ------------------------------ |
| `HZ_5000`  | 5 000   | Haitsma                        |
| `HZ_8000`  | 8 000   | Wang, Panako                   |
| `HZ_11025` | 11 025  | quarter-rate audio             |
| `HZ_16000` | 16 000  | classical watermark default    |
| `HZ_22050` | 22 050  | half-rate audio                |
| `HZ_44100` | 44 100  | CD audio                       |
| `HZ_48000` | 48 000  | pro/video audio                |

#### `TimestampMs`

```rust
pub struct TimestampMs(pub u64);
```

Milliseconds since stream start; `u64` gives ≈ 584 million years of headroom.

#### `VERSION`

`audiofp::VERSION` is the compile-time crate version string (e.g.
`"0.5.0"`). Useful for runtime sanity checks when the SDK is vendored.

---

## Algorithm Reference

This section documents each fingerprinter at implement-it-by-hand depth. The
constants below are the exact values used by the in-tree extractors; a
faithful reimplementation following these steps produces byte-identical
hashes.

#### Resource bounds (all classical configs)

Every classical config carries opt-out resource caps so untrusted input
can't OOM the process. Settings that make no sense are raised to the least that
does (`Wang`, `Panako`); a band range that leaves `Haitsma` without bands makes
`Haitsma::new(cfg)` panic and `Haitsma::try_new(cfg)` return `AfpError::Config`:

| Cap | Default | Meaning |
| --- | ------- | ------- |
| `max_input_samples` | 30 min at native rate (14.4M Wang/Panako, 9M Haitsma) | `extract` rejects longer inputs with `InputTooLarge` |
| `max_hashes` (Wang/Panako only) | 500 000 | `extract` returns `InputTooLarge` past this |
| `max_push_samples` | `None` | single `push` larger than this is truncated (excess dropped, no error) |
| `max_pending_anchors` (Wang/Panako streaming) | `None` | anchor backlog cap; oldest-first eviction, `Some(10_000)` recommended for untrusted streams |

### Shared front-end

Wang and Panako share an identical front-end up to (and including) peak
picking:

| Parameter        | Wang          | Panako        | Haitsma       |
| ---------------- | ------------- | ------------- | ------------- |
| Sample rate      | 8 000 Hz      | 8 000 Hz      | 5 000 Hz      |
| `n_fft`          | 1 024         | 1 024         | 2 048         |
| Hop              | 128 (16 ms)   | 128 (16 ms)   | 64 (12.8 ms)  |
| Frame rate       | 62.5 fps      | 62.5 fps      | 78.125 fps    |
| Window           | Hann, periodic (period = `n_fft`) | same | same |
| Framing          | non-centred: frame `i` starts at sample `i·hop`; tail samples short of a full frame are dropped (streaming buffers them) | same | same |
| Bins             | 513 (`n_fft/2 + 1`) | 513     | 1 025         |

Per frame the STFT computes the **power** spectrum `p[k] = Re² + Im²` (the
per-bin `sqrt` is deliberately skipped). dB conversion is

```text
db[k] = 10 · log10( max(p[k], 1e-12) )      (Wang, Panako)
```

i.e. a magnitude floor of `1e-6` squared. (`10·log10(p) ≡ 20·log10(|X|)` —
identical to computing dB from magnitudes, one `sqrt` cheaper.)

Haitsma consumes band energies straight from the power spectrum (no dB step).

#### Peak picking (Wang & Panako)

Peaks are local maxima of the dB spectrogram under a
`(2·15+1) × (2·15+1)` = **31×31** box (15 frames × 15 bins half-width),
found exactly. (The code compares powers, which order the same way, and
converts only the peaks to dB.) A cell `(t, f)` survives iff:

```text
db[t][f] >  -50.0                    (min_anchor_mag_db)
db[t][f] >= rolling_max_31x31(t, f)  (>= so flat plateaus emit every cell)
```

`min_anchor_mag_db` is clamped to `[-119, 0]` and a `NaN` value is replaced
by the default `-50.0`. (The dB spectrogram is floored at −120 dB, so digital
silence sits exactly on that floor; a lower peak floor would let every silent
cell through as a plateau peak, and silence would match silence.) (`f32::clamp` passes `NaN` through, and every
comparison against `NaN` is false, so an unsanitised `NaN` floor dropped
every peak and still returned `Ok` with an empty fingerprint.)

Then a **per-second adaptive cap** keeps only the top `30` peaks
(`peaks_per_sec`) in each 1-second bucket. Bucket index =
`floor(t_frame / 62.5)`. Ranking within a bucket is by magnitude descending,
ties by `(t_frame, f_bin)` ascending — a total order, so the kept set is
deterministic and identical offline vs streaming. The offline picker applies
the cap as peaks are found, so it holds at most one row of candidates, the
current second's best 30, and the survivors of finished seconds — rather than
every cell that clears the floor (a flat plateau makes *every* cell a
candidate). The kept peaks are unchanged.

Both algorithms build their hashes from these peaks alone, so the peaks can be
kept instead of the hashes: at most 30 per second at 12 bytes each, against up
to 300 Wang and 150 Panako hashes. `extract_peaks` returns them and
`fingerprint_peaks` turns them into exactly what `extract` gives, for either
algorithm and any `fan_out`:

```rust
use audiofp::classical::{Panako, Wang};
use audiofp::{Fingerprinter, SampleRate};

fn main() -> audiofp::Result<()> {
    let samples: Vec<f32> = (0..8_000 * 4).map(|i| (i as f32 * 0.3).sin() * 0.5).collect();
    let mut wang = Wang::default();
    // One analysis of the audio, two fingerprints.
    let peaks = wang.extract_peaks(&samples, SampleRate::HZ_8000)?;
    let w = wang.fingerprint_peaks(&peaks)?;
    let p = Panako::default().fingerprint_peaks(&peaks)?;
    assert_eq!(w.hashes, wang.extract(&samples, SampleRate::HZ_8000)?.hashes);
    assert_eq!(p.hashes, Panako::default().extract(&samples, SampleRate::HZ_8000)?.hashes);
    Ok(())
}
```

The two pick the same peaks while their `peaks_per_sec` and
`min_anchor_mag_db` agree, as the defaults do.

### Wang (landmark pairs)

Avery Wang's ISMIR-2003 "industrial-strength" algorithm (the Shazam paper;
the underlying patent family expired 2024-01-07). Anchor peaks are paired
with later target peaks; each pair packs into a 32-bit hash.

**Step-by-step:**

1. Resample to 8 kHz mono (caller's responsibility).
2. STFT per the [shared front-end](#shared-front-end); convert to dB.
3. Pick peaks as above; sort survivors by `(t_frame, f_bin)`.
4. For each anchor `a` (in time order), consider every later peak `b` with
   `1 ≤ Δt ≤ 63` (`target_zone_t`) and `|Δf| ≤ 64` bins (`target_zone_f`).
   Keep the top **10** (`fan_out`) targets ranked by magnitude descending,
   ties by `(t_frame, f_bin)` ascending.
5. Pack each surviving `(a, b)` pair:

```text
f_q(x)  = floor( f_bin · 512 / 513 )        — 513 bins → 9-bit bucket
hash    = (f_q(a) << 23) | (f_q(b) << 14) | clamp(Δt, 1, 16383)

[31..23]  f_q(a)   9 bits   anchor frequency bucket  (0..=511)
[22..14]  f_q(b)   9 bits   target frequency bucket  (0..=511)
[13.. 0]  Δt       14 bits  frames anchor → target   (1..=16383, clamped)
```

6. Output is sorted by `(t_anchor, hash)` — consumers may binary-search or
   merge-join on it.

**Decode** a hash with pure arithmetic:

```rust
fn main() {
    let hash: u32 = 0x1234_5678;
    let f_a = hash >> 23;              // 9 bits
    let f_b = (hash >> 14) & 0x1FF;    // 9 bits
    let dt = hash & 0x3FFF;            // 14 bits
    println!("anchor bucket {f_a}, target bucket {f_b}, Δt {dt} frames");
}
```

**Output sizes:** the default config emits at most 300 hashes/second
(`peaks_per_sec × fan_out`, 2.4 KB/s at 8 bytes per `WangHash`). Rich music
measures 175–230 hashes/s and sparse recordings far fewer. Silence produces
zero hashes.

### Panako (triplet hashes)

After Joren Six's Panako. Each anchor is paired with **two** later peaks, and
the hash stores *ratios* of their frequencies and times. Playing a recording
faster multiplies all its frequencies by one factor and divides all its times by
it, which leaves the ratios alone; changing only the tempo does so too. The
matcher then finds the factor (by default between 0.80 and 1.25).

**Step-by-step:**

1. Resample to 8 kHz mono; STFT + dB + peak picking exactly as Wang
   (same constants, same 31×31 neighbourhood, same 30/s cap).
2. For each anchor `a`, collect later peaks as candidate targets with the
   **strict** zone `1 ≤ Δt < 96` (`target_zone_t`) and `|Δf| < 96`
   (`target_zone_f`). Candidates beyond `2·fan_out = 10` evict the
   weakest-magnitude member (soft cap). This is provably lossless for the
   top-K pair selection that follows: the best `fan_out` pairs by
   `mag(b) + mag(c)` only ever use the `fan_out + 1` strongest candidates.
3. Form candidate triplets `(a, b, c)` with `t_a < t_b < t_c` from the
   surviving targets and keep the top `fan_out = 5` by
   `mag(b) + mag(c)` (ties by position ascending).
4. Interpolate the position of each peak from its neighbours, to 1/256 of a bin
   and of a frame (`Peak::bin_position`, `Peak::frame_position`). At 100 Hz a
   whole bin is more than a semitone.
5. Pack, with `f` in bins and `t` in frames:

```text
ratio(x, y) = clamp( round( 48 · log2(x / y) ), −255, 255 ) + 256      — 9 bits
β           = round( 23 · (t_c − t_b) / (t_c − t_a) )                  — 0..=23
mag_order   = 0 if a is loudest | 1 if b is | 2 if c is
band        = floor( 2 · log2(f_a) ) mod 16        — half octave of the anchor

[31..23]  ratio(f_b, f_a)    9 bits
[22..14]  ratio(f_c, f_b)    9 bits
[13.. 9]  β                  5 bits
[ 8.. 7]  mag_order          2 bits
[ 6.. 3]  band               4 bits
[ 2.. 0]  zero               3 bits
```

6. Output is sorted by `(t_anchor, t_c, hash)`. A `PanakoHash` keeps the frames
   `t_anchor` and `t_c` beside the packed hash: the matcher derives the time
   scale from them.

`band` does depend on the pitch, but coarsely: a change of 5 % moves one anchor
in seven into the next half octave. In return a hash is shared by far fewer
unrelated triplets.

### Haitsma–Kalker (band-power sign bits)

The Philips robust hashing scheme (Haitsma & Kalker, 2002): extremely
compact (32 bits per frame) and extremely cheap to match (popcount).

**Step-by-step:**

1. Resample to **5 kHz** mono. STFT with `n_fft = 2048`, `hop = 64` →
   78.125 fps, 1 025 bins.
2. Build **34 band edges** (defining **33 bands**) logarithmically spaced
   between `fmin = 304.5 Hz` and `fmax = 2030 Hz`:

```text
edge(k) = 304.5 · (2030 / 304.5)^(k / 33),      k = 0..=33
```

   A band is a semitone wide. The paper starts at 300 Hz, where notes tuned to
   A440 lie close to the upper edge of their band, and playing them 2 % faster
   moves them into the next one. From 304.5 Hz they have about as much room
   above as below.

   Each FFT bin is assigned to the band whose edge-interval contains its
   centre frequency; band `b`'s energy `E[n][b]` is the sum of the power
   bins assigned to it. A configuration that leaves a band without bins is an
   error (`Config`).
3. For each frame `n ≥ 1` emit 32 sign bits — band 0 in the **most
   significant bit**:

```text
bit[b] = ( (E[n][b] − E[n][b+1]) − (E[n−1][b] − E[n−1][b+1]) ) > 0,   b = 0..=31
frame  = Σ bit[b] << (31 − b)        // MSB = band 0, LSB = band 31
```

4. Frame 0 has no hash (it needs `n−1`). `frames[i]` therefore corresponds
   to spectrogram frame `i + 1`.

At 78.125 fps and 4 bytes/frame this is 312 B/s — roughly 8× smaller than
Wang. The cost is a weaker notion of "hash identity": matching is per-frame
bit-error rate, so it wants the whole frame sequence, not a hash set.

---

## Matching / Identification

`audiofp::matching` scores a **query** fingerprint against one or more
**references** entirely in memory.

| Matcher          | Fingerprint          | Strategy                                       |
| ---------------- | -------------------- | ---------------------------------------------- |
| `WangMatcher`    | `WangFingerprint`    | Offset-histogram voter (Shazam-style)          |
| `HaitsmaMatcher` | `HaitsmaFingerprint` | Sliding BER (+ optional sub-fingerprint LUT)   |
| `PanakoMatcher`  | `PanakoFingerprint`  | 2-D Hough (scale × offset) + least-squares fit |

All three implement the `Matcher` trait:

```rust,ignore
// Reference definition (src/matching/mod.rs).
pub trait Matcher {
    type Fingerprint;
    type Config;

    fn new(cfg: Self::Config) -> Self;
    fn config(&self) -> &Self::Config;
    fn match_one(&self, query: &Self::Fingerprint, reference: &Self::Fingerprint)
        -> MatchResult;
}
```

`match_one` never panics on any input (including empty fingerprints, NaN
frame rates, or mismatched fingerprints — those soft-fail to
`MatchResult::NONE`).

### MatchResult semantics

```rust,ignore
// Reference definition (src/matching/mod.rs).
pub struct MatchResult {
    pub is_match: bool,        // cleared every configured threshold?
    pub score: f32,            // normalised confidence in [0, 1]
    pub votes: u32,            // raw aligned-evidence count
    pub prominence: f32,       // peak ÷ background — the false-positive guard
    pub offset: TimeOffset,    // query position within the reference
    pub time_scale: f32,       // query_duration / reference_duration
}

pub struct TimeOffset {
    pub frames: i64,           // offset in reference STFT frames (exact)
    pub ms: i64,               // frames × 1000 / frames_per_sec (rounded)
}
```

`TimeOffset::from_frames(frames, frames_per_sec)` stores `frames` exactly.
When `frames_per_sec` is not a finite, positive rate (zero, negative, `NaN`,
infinite) there is no meaningful conversion and `ms` is `0`; previously a zero
rate produced `i64::MAX` and a negative rate a sign-flipped value.
`TimeOffset::try_from_frames` returns `None` instead, for an invalid rate or an
offset that does not fit in `i64` milliseconds. Matchers never hit either case
(a frame-rate mismatch returns `MatchResult::NONE` first); the guard matters
when you build offsets yourself.

Field semantics per matcher — **prominence is not comparable across matcher
types**, do not threshold it with one global constant:

| Matcher | `score` | `votes` | `prominence` | `time_scale` |
| --- | --- | --- | --- | --- |
| Wang | distinct contributing query hashes ÷ query hash count | consolidated peak (±tol window) | `peak / (mean_rest + 1)` on the consolidated offset histogram | `1.0` |
| Haitsma | `0.5 + (0.5 − BER) · √(overlap ÷ possible overlap)`: `1 − BER` when the shorter side is covered whole | aligned frames, without those silent on both sides | how many standard deviations the BER lies below 0.5 | `1.0` |
| Panako | distinct query hashes on the fitted line ÷ query hash count | hits on the line | `votes / (background + 1)`, the background being what a parallel line gets on average | `1 / fitted_scale`, clamped `[0.5, 2.0]` |

`offset.frames` is positive when the query starts **later** in the reference
(reference anchor at a larger frame index); `offset.ms` uses the *reference's*
frame rate.

#### Score helpers

The helpers the matchers share are public, so a custom matcher built on the
same histogram / accumulator can reuse them:

- `clamp_score(s)` clamps into `[0, 1]`; `NaN` maps to `0.0`.
- `compute_prominence(values, peak_idx)` is `peak / (mean_of_rest + 1)` and
  **panics** if `peak_idx >= values.len()`.
- `try_compute_prominence(values, peak_idx)` is the same value as
  `Some(prominence)`, or `None` for an out-of-range index.

```rust
use audiofp::matching::{TimeOffset, clamp_score, try_compute_prominence};

fn main() {
    assert_eq!(clamp_score(f32::NAN), 0.0);
    assert_eq!(clamp_score(1.5), 1.0);

    let histogram = [1u32, 1, 1, 9, 1];
    assert_eq!(try_compute_prominence(&histogram, 3), Some(9.0 / 2.0));
    assert_eq!(try_compute_prominence(&histogram, 5), None);

    assert_eq!(TimeOffset::try_from_frames(100, 62.5).unwrap().ms, 1600);
    assert_eq!(TimeOffset::try_from_frames(100, 0.0), None);
    assert_eq!(TimeOffset::from_frames(100, 0.0).ms, 0);
}
```

### WangMatcher

The canonical Shazam alignment: matching landmark hashes must agree on one
**constant time offset**; random collisions scatter across offsets while a
true match spikes at one.

**Algorithm, step by step (defaults in parentheses):**

1. **Index the reference** — `hash → [t_anchor]`, dropping hashes whose
   posting list exceeds `max_postings_per_hash` (100). Internally a few flat
   arrays with a slot table in front (`SortedPostings`), no per-hash `Vec`s.
2. **Vote** — for each query hash that hits the index, compute
   `δ = t_ref − t_query` and bump a dense histogram bin. The histogram spans
   `[−q_max, r_max]`, capped at 10 000 000 bins (≈4 min × 62.5 fps is ~18 K
   bins; the cap only engages on adversarial fingerprints).
3. **Consolidate** — box-sum each bin over `±offset_tolerance_frames` (1)
   so framing jitter coalesces into one peak. An O(1) sliding window — no
   transient prefix array.
4. **Peak** — take the max consolidated value; on a plateau of equal maxima,
   pick the **middle** bin (deterministic, jitter-unbiased). Require
   `≥ min_votes` (5).
5. **Prominence** — `peak / (mean of other consolidated bins + 1)`; require
   `≥ min_prominence` (5.0). This is the primary false-positive guard: a
   true match is a sharp spike (≫ 10), random collisions are flat (~1).
6. **Score** — count *distinct query hashes* with at least one vote within
   ±tol of the winning offset, divide by the query hash count; require
   `≥ min_score` (0.05).
7. **Moments** — the votes must come from at least `min_moments` (2) different
   quarter seconds of the query. A single drum hit can give dozens of hashes that
   agree by themselves.

```rust
use audiofp::classical::{Wang, WangFingerprint};
use audiofp::matching::{Matcher, WangMatchConfig, WangMatcher};
use audiofp::{Fingerprinter, SampleRate};

fn main() {
    // Build a query that is the reference shifted by 100 frames.
    let mut ref_hashes = Vec::new();
    let mut q_hashes = Vec::new();
    for i in 0..40_u32 {
        let t = 1000 + i * 10;
        ref_hashes.push(audiofp::classical::WangHash { hash: 500 + i, t_anchor: t });
        q_hashes.push(audiofp::classical::WangHash { hash: 500 + i, t_anchor: t - 100 });
    }
    let query = WangFingerprint { hashes: q_hashes, frames_per_sec: 62.5 };
    let reference = WangFingerprint { hashes: ref_hashes, frames_per_sec: 62.5 };

    let m = WangMatcher::new(WangMatchConfig::default()).match_one(&query, &reference);
    assert!(m.is_match);
    assert_eq!(m.offset.frames, 100);
    assert!((m.score - 1.0).abs() < 1e-6);
    let _ = Wang::default(); // trait import stays exercised
    let _ = SampleRate::HZ_8000;
}
```

#### Prebuilt index for repeated 1:1 matches

`matcher.match_one` rebuilds the reference's inverted index on **every
call** (`SortedPostings`, one O(R) pass per match). When the same
reference is matched against many queries (batch 1:1, query loops against a
fixed catalog, streaming identification), build a [`WangRefIndex`] once and
reuse it via [`WangMatcher::match_one_prebuilt`]; the per-query cost drops
to the pure O(Q + range) voting pass. Both entry points agree by
construction — `match_one` is exactly build-then-`match_one_prebuilt`.

```rust
use audiofp::classical::{WangHash, WangFingerprint};
use audiofp::matching::{Matcher, WangMatchConfig, WangMatcher, WangRefIndex};

fn fp(offset: u32) -> WangFingerprint {
    WangFingerprint {
        hashes: (0..40)
            .map(|i| WangHash { hash: 500 + i, t_anchor: 1000 + i * 10 + offset })
            .collect(),
        frames_per_sec: 62.5,
    }
}

fn main() {
    let reference = fp(0);
    let query = fp(100); // the query shifted +100 frames later

    let cfg = WangMatchConfig::default();
    let matcher = WangMatcher::new(cfg.clone());
    let index = WangRefIndex::build(&reference, &cfg).expect("reference has hashes");

    let m = matcher.match_one_prebuilt(&query, &index);
    // offset = t_ref − t_query = 0 − 100 = −100 frames.
    assert_eq!(m.offset.frames, -100);
    // Same result as the plain 1:1 path, without the per-call rebuild.
    assert_eq!(m, matcher.match_one(&query, &reference));
}
```

#### `WangMatchConfig`

```rust,ignore
// Reference definition (src/matching/wang.rs).
#[non_exhaustive]
pub struct WangMatchConfig {
    pub offset_tolerance_frames: u32, // default 1
    pub min_votes: u32,               // default 5
    pub min_score: f32,               // default 0.05
    pub min_prominence: f32,          // default 5.0
    pub max_postings_per_hash: u32,   // default 100
    pub min_moments: u32,             // default 2 (quarter seconds)
}
```

| Field | Raise it when … | Lower it when … |
| --- | --- | --- |
| `offset_tolerance_frames` | sources have unstable framing (analogue capture) | you need precise offsets |
| `min_votes` | large catalogs (false positives cost more) | short queries (< 10 s) |
| `min_score` | near-duplicate detection wants strictness | noisy phone-mic queries |
| `min_prominence` | — | repetitive music (same hook twice) — the second hook is *background* for the first |
| `max_postings_per_hash` | — | references that repeat one hash very often |
| `min_moments` | very short sounds match (one hit, one word) | queries shorter than a second |

The defaults come from 143 recordings; [ROBUSTNESS.md](ROBUSTNESS.md#recognition-on-143-recordings)
has the figures.

### HaitsmaMatcher

Haitsma is a dense per-frame 32-bit code; matching compares the **bit error rate
(BER)** of every alignment with the 0.5 of chance:

```text
BER(δ)          = hamming(query, reference aligned at δ) / (overlap(δ) · 32)
significance(δ) = (0.5 − BER(δ)) / (1.5 / √(overlap(δ) · 32))
```

The significance counts standard deviations: a rate means more the more frames it
is taken over. (Independent bits would make it 0.5 instead of 1.5. Neighbouring
frames are alike, and the paper measured that factor of three.) Frames that are silent on both sides are left out of both.

**Two tiers:**

- **Exact BER** — slide the query over the reference at every offset
  `δ ∈ [−(q_len−1), r_len−1]`, computing Hamming distance via hardware
  `POPCNT` with an early-abort. Runs when the reference has ≤ 512 frames or
  `use_lut = false`.
- **Sub-fingerprint LUT** — for larger references, build
  `frame_u32 → [positions]` over reference frames and probe each query
  frame's exact value (plus optional 1–2 bit-flip neighbours). Haitsma's
  key property: at BER < ~0.35 at least one query frame is bit-exact, so
  the probes discover the true offset(s), which are then verified with the
  exact BER path. `O(Q + candidates·overlap)` instead of `O(Q·R)`.

**Selection.** The alignment with the highest significance wins, and an equally
significant one does not replace it; the exact path goes through δ in ascending
order. Of many short overlaps one usually has a low rate by chance, and it no
longer beats a long overlap with a slightly higher one.

**Low-information guard.** Digital silence, a steady tone or a short repeating
pattern is bit-identical to itself at many alignments, so a BER near zero on
such a region proves nothing — a clip of silence used to match itself (and any
other silence) with `score = 1.0`. A fingerprint, and the region an alignment
covers, must contain at least **4 distinct frames** and **4 bit positions that
vary**; otherwise `match_one` returns `MatchResult::NONE` (and
`HaitsmaIndex::query` returns `None`). Runs shorter than 32 frames are not
screened, so an explicit small `min_overlap_frames` keeps its old behaviour.
This rejects *degenerate* input; it is not a measure of how distinctive a
recording is, and a track that is only partly silent is still compared on its
non-silent part. Because a rejected silent alignment no longer sets the
early-abort bound, the exact path (`use_lut = false`, or references of ≤ 512
frames) does more work on inputs with long silent stretches; the default LUT
path is unaffected.

**Decision:** `is_match = BER ≤ max_ber (0.40) && significance ≥
min_significance (6.0) && overlap ≥ min_overlap_frames (256)`. The significance is
reported as `prominence`. At the default minimum of 256 frames the two agree: a
BER of 0.40 is 6.0 deviations there. With a smaller `min_overlap_frames`,
`min_significance` asks for a lower rate, 0.275 at 50 frames.

#### `HaitsmaMatchConfig`

```rust,ignore
// Reference definition (src/matching/haitsma.rs).
#[non_exhaustive]
pub struct HaitsmaMatchConfig {
    pub max_ber: f32,             // default 0.40
    pub min_significance: f32,    // default 6.0 standard deviations
    pub min_overlap_frames: u32,  // default 256 (~3.3 s at 78.125 fps)
    pub use_lut: bool,            // default true; LUT for refs > 512 frames
    pub probe_bit_flips: u8,      // default 0; 1 = +32 probes, 2 = +528 probes
}
```

> **Recall caveat for the LUT path.** With `probe_bit_flips = 0` the LUT only
> discovers an alignment when at least one query frame is *bit-exactly*
> present in the reference. Under codec noise this can miss a match the
> exhaustive path would find. Raise `probe_bit_flips`, or set `use_lut =
> false`, when matching noisy queries.

```rust
use audiofp::classical::HaitsmaFingerprint;
use audiofp::matching::{HaitsmaMatchConfig, HaitsmaMatcher, Matcher};

fn main() {
    // Deterministic pseudo-random frames.
    let frames: Vec<u32> = (0..600)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761) ^ 0x5555_5555)
        .collect();

    let fp = HaitsmaFingerprint { frames: frames.clone(), frames_per_sec: 78.125 };
    let query = HaitsmaFingerprint { frames, frames_per_sec: 78.125 };

    let m = HaitsmaMatcher::new(HaitsmaMatchConfig::default()).match_one(&query, &fp);
    assert!(m.is_match);           // self-match: BER = 0
    assert_eq!(m.offset.frames, 0);
    assert!((m.score - 1.0).abs() < 1e-6);

    // Exhaustive path on a short reference:
    let cfg = HaitsmaMatchConfig::default().with_use_lut(false);
    let m2 = HaitsmaMatcher::new(cfg).match_one(&query, &fp);
    assert!(m2.is_match);
}
```

### PanakoMatcher

The only matcher that produces a meaningful `time_scale`. Played at another
speed, a recording lines up along `t_ref = s · t_query + b`. The matcher looks for
that line in five steps:

1. **Look up** every query triplet in the reference (posting cap
   `max_postings_per_hash = 100`). Each hit gives an estimate of `s` from its two
   time spans, good to a few percent, and one point the line goes through.
2. **Vote.** The query is cut into windows of about ten seconds. Each hit votes
   for its scale and for the reference frame at the *middle* of its window:

```text
s = (t_c_ref − t_a_ref) / (t_c_query − t_a_query)          — local time scale
b = t_a_ref − s · (t_a_query − middle)                     — predicted frame
```

   An error in `s` moves `b` in proportion to the distance from the middle, so
   it stays within a few frames however long the query is. The default grid has
   24 scale bins over `s ∈ [0.80, 1.25]`: the query may play from 0.80 to 1.25
   times as fast as the reference.
3. **Peak.** The cell with the most votes, counting its neighbours (±1 scale bin,
   ±`offset_tolerance_frames`), must have `min_votes` (5).
4. **Fit.** A least-squares line through the hits near that cell gives `s` far
   more precisely than any one hit, which brings hits further away into reach. A
   few rounds take in the whole query. On real clips `time_scale` is within
   0.4 % of the truth (`tests/speed.rs`).
5. **Decide.** The hits within `offset_tolerance_frames + 1` of the line are the
   `votes`; the distinct query hashes among them, divided by the query's hashes,
   the `score`. It is a match with `min_votes` (5), `min_score` (0.05),
   `min_prominence` (5.0) and hits from `min_moments` (2) different quarter
   seconds of the query.

`PanakoIndex` runs the same code, so it gives the same result.

```rust
use audiofp::classical::{PanakoConfig, PanakoFingerprint, PanakoHash};
use audiofp::matching::{Matcher, PanakoMatchConfig, PanakoMatcher};
use audiofp::{Fingerprinter, SampleRate};

fn main() {
    // Ten reference triplets (spans of exactly 10 frames), query shifted
    // by 7 frames — spans are preserved, so the local scale stays 1.0.
    let mut r = Vec::new();
    let mut q = Vec::new();
    for i in 0..10_u32 {
        let t = 100 + i * 10;
        r.push(PanakoHash { hash: 1_000 + i, t_anchor: t, t_c: t + 10 });
        let tq = t - 7;
        q.push(PanakoHash { hash: 1_000 + i, t_anchor: tq, t_c: tq + 10 });
    }
    let reference = PanakoFingerprint { hashes: r, frames_per_sec: 62.5 };
    let query = PanakoFingerprint { hashes: q, frames_per_sec: 62.5 };

    let m = PanakoMatcher::new(PanakoMatchConfig::default())
        .match_one(&query, &reference);
    assert!(m.is_match);
    assert_eq!(m.offset.frames, 7); // frame-precise
    assert!((m.time_scale - 1.0).abs() < 1e-3);
    let _ = (PanakoConfig::default(), SampleRate::HZ_8000); // imports exercised
}
```

#### `PanakoMatchConfig`

```rust,ignore
// Reference definition (src/matching/panako.rs). Degenerate scale grids
// (scale_bins = 0, inverted or non-finite bounds) are normalized to the
// defaults at construction — in every build mode, not just debug.
#[non_exhaustive]
pub struct PanakoMatchConfig {
    pub scale_min: f32,                // default 0.80 (internal s = ref/query)
    pub scale_max: f32,                // default 1.25
    pub scale_bins: u32,               // default 24 (~2% resolution)
    pub offset_tolerance_frames: u32,  // default 1
    pub min_votes: u32,                // default 5
    pub min_score: f32,                // default 0.05
    pub min_prominence: f32,           // default 5.0
    pub max_postings_per_hash: u32,    // default 100
    pub min_moments: u32,              // default 2 (quarter seconds)
}
```

Widen `scale_min`/`scale_max` to tolerate bigger changes, with `scale_bins` in
proportion (the fingerprints stay as they are); `time_scale` reported to callers is `1/s` clamped to
`[0.5, 2.0]` regardless of the search grid, so genuine large stretches are
visible even when saturated.

#### Prebuilt index for repeated 1:1 Panako matches

Like [`WangRefIndex`], `PanakoRefIndex` builds the reference's inverted
HashMap once so repeated matching against the same reference skips the
per-call O(R) construction:

```rust
use audiofp::classical::{PanakoHash, PanakoFingerprint};
use audiofp::matching::{Matcher, PanakoMatchConfig, PanakoMatcher, PanakoRefIndex};

fn fp(offset: u32) -> PanakoFingerprint {
    PanakoFingerprint {
        hashes: (0..20)
            .map(|i| PanakoHash {
                hash: 500 + i,
                t_anchor: 100 + i * 10 + offset,
                t_c: 110 + i * 10 + offset,
            })
            .collect(),
        frames_per_sec: 62.5,
    }
}

fn main() {
    let reference = fp(0);
    let query = fp(0); // self-match

    let cfg = PanakoMatchConfig::default();
    let matcher = PanakoMatcher::new(cfg.clone());
    let index = PanakoRefIndex::build(&reference, &cfg).expect("reference has hashes");

    let m = matcher.match_one_prebuilt(&query, &index);
    assert!(m.is_match);
    assert!((m.time_scale - 1.0).abs() < 0.1);
    // Same result as the plain 1:1 path, without the per-call rebuild.
    assert_eq!(m, matcher.match_one(&query, &reference));
}
```

### Tuning match thresholds

The shipped defaults (`WangMatchConfig`, `HaitsmaMatchConfig`,
`PanakoMatchConfig`) come from 143 recordings, matched with clips of themselves
and of each other ([ROBUSTNESS.md](ROBUSTNESS.md#recognition-on-143-recordings)).
The test suite checks them on 17 more (`tests/threshold_calibration.rs`): every
same-track cross-codec pair clears them and every cross-track pair fails them,
with score margins ≥ 0.35. Recalibrate on your own catalog when your
audio differs (short clips, phone-mic noise, genre skew) — the
procedure is the same one the test uses:

1. Collect **positive** pairs (same recording, different codec/crop/noise)
   and **negative** pairs (different recordings).
2. Match every pair with the decision thresholds zeroed (accept-all
   config) and record `(score, prominence)`.
3. Take `min_pos` (worst positive) and `max_neg` (best negative) per
   field. Any threshold between them separates your data with zero
   FP/FN; pick the midpoint so both sides keep headroom.
4. If the intervals overlap, the features don't separate your data —
   loosen the query side (longer clips, lower `min_votes`) before
   touching thresholds.

```rust
use audiofp::classical::{WangFingerprint, WangHash};
use audiofp::matching::{Matcher, WangMatchConfig, WangMatcher};

fn fp(hashes: &[(u32, u32)]) -> WangFingerprint {
    WangFingerprint {
        hashes: hashes
            .iter()
            .map(|&(hash, t_anchor)| WangHash { hash, t_anchor })
            .collect(),
        frames_per_sec: 62.5,
    }
}

fn main() {
    // Accept-all config: thresholds zeroed so raw score/prominence is
    // observable instead of gated into is_match.
    let accept_all = WangMatchConfig::default()
        .with_min_votes(1)
        .with_min_score(0.0)
        .with_min_prominence(0.0);
    let probe = WangMatcher::new(accept_all);

    // Two "same recording" variants (shared hashes) and one unrelated track.
    // 10 shared landmarks: enough consolidated votes to clear the default
    // prominence floor (each vote lands in 3 ±tol bins, diluting the peak).
    let a = fp(&[
        (1, 10),
        (2, 20),
        (3, 30),
        (4, 40),
        (5, 50),
        (6, 60),
        (7, 70),
        (8, 80),
        (9, 90),
        (10, 100),
        (11, 110),
        (12, 120),
    ]);
    let b = fp(&[
        (1, 10),
        (2, 20),
        (3, 30),
        (4, 40),
        (5, 50),
        (6, 60),
        (7, 70),
        (8, 80),
        (9, 90),
        (10, 100),
        (13, 130),
        (14, 140),
    ]);
    let other = fp(&[
        (101, 10),
        (102, 20),
        (103, 30),
        (104, 40),
        (105, 50),
        (106, 60),
        (107, 70),
        (108, 80),
        (109, 90),
        (110, 100),
        (111, 110),
        (112, 120),
    ]);

    let pos = probe.match_one(&a, &b); // same track
    let neg = probe.match_one(&a, &other); // different tracks
    println!("positive: score {:.3} prom {:.1}", pos.score, pos.prominence);
    println!("negative: score {:.3} prom {:.1}", neg.score, neg.prominence);

    // Threshold = midpoint of the margin. Here the positive scores 10/12
    // shared hashes and the negative scores 0, so ~0.42 separates them
    // with headroom on both sides.
    let min_score = (pos.score + neg.score) / 2.0;
    assert!((min_score - 0.417).abs() < 0.01);

    let cfg = WangMatchConfig::default().with_min_score(min_score);
    let tuned = WangMatcher::new(cfg);
    assert!(tuned.match_one(&a, &b).is_match);
    assert!(!tuned.match_one(&a, &other).is_match);

    // Raw scores live in per-algorithm units — a Wang 0.4 and a Haitsma
    // 0.72 are not comparable, and hand-rolling normalization per fusion
    // site drifts. `calibrated_score` maps any matcher's result onto one
    // shared probability scale (versioned two-parameter logistics anchored
    // at the corpus gaps; ROC/FPR table and refit recipe in
    // ROBUSTNESS.md "Calibrated confidence"):
    let matcher = WangMatcher::new(WangMatchConfig::default());
    let p_same = matcher.calibrated_score(&tuned.match_one(&a, &b));
    let p_other = matcher.calibrated_score(&tuned.match_one(&a, &other));
    assert!(p_same > p_other);
    println!("calibrated P(same): {p_same:.3} vs {p_other:.3}");
}
```

The same map is available three ways: the inherent method on each
matcher (`WangMatcher` / `PanakoMatcher` /
`HaitsmaMatcher::calibrated_score`), the query-side helpers on
`WangIndex` / `HaitsmaIndex` / `PanakoIndex` (same map as the
corresponding matcher), and the free functions
(`audiofp::matching::calibrated_wang`, `calibrated_panako`,
`calibrated_haitsma`) plus the versioned
constants (`WANG_V2_MID`, `WANG_V2_SLOPE`, …) for fusion code that
doesn't hold a matcher instance.

Which knob to move follows the margin shape: positives scoring low
means the evidence is weak (raise `min_votes` cautiously, or lengthen
queries); negatives scoring high means collisions (raise
`min_prominence` for Wang/Panako, lower `max_ber` for Haitsma). Move
one knob at a time and re-sweep — the margins interact.

### 1:N helpers and in-memory indexes

**Sequential helpers** — each reference scored independently with
`matcher.match_one`:

- `match_best(matcher, query, refs) -> Option<(usize, MatchResult)>` —
  single best `is_match` result. Every reference is scored, in slice order;
  a tie goes to the lowest index.
- `match_ranked(matcher, query, refs) -> Vec<(usize, MatchResult)>` — every
  reference scored, sorted by score descending (ties by prominence
  descending, then index order).

**In-memory indexes** — build once, query many times. Each combines a whole
catalog into one inverted index (hash → posting list) so per-query cost is
paid once instead of per reference:

```rust
use audiofp::classical::{HaitsmaFingerprint, PanakoFingerprint, WangFingerprint};
use audiofp::matching::{
    HaitsmaIndex, HaitsmaMatchConfig, PanakoIndex, PanakoMatchConfig, WangIndex,
    WangMatchConfig,
};

fn main() {
    // --- Wang: hash → [(ref_id, t_anchor)] -----------------------------
    let refs = vec![WangFingerprint {
        hashes: vec![audiofp::classical::WangHash { hash: 7, t_anchor: 100 }],
        frames_per_sec: 62.5,
    }];
    let index = WangIndex::build(&refs, /* max_postings_per_hash */ 100);
    let query = WangFingerprint {
        hashes: vec![audiofp::classical::WangHash { hash: 7, t_anchor: 50 }],
        frames_per_sec: 62.5,
    };
    // query.hash hits ref 0 at δ = +50 frames.
    let hit = index.query(&query, &WangMatchConfig::default());
    let _ = hit; // Some((0, result)) once thresholds are met — see below
    // The three best references, best first.
    let ranked = index.query_top_k(&query, &WangMatchConfig::default(), 3);
    assert_eq!(ranked.first().cloned(), hit);

    // --- Haitsma: frame u32 → [(ref_id, pos)] LUT -----------------------
    let h_refs = vec![HaitsmaFingerprint {
        frames: vec![42, 0xFFFF_FFFF, 7],
        frames_per_sec: 78.125,
    }];
    let _ = HaitsmaIndex::build(&h_refs, 1_000);
    let _ = HaitsmaMatchConfig::default();

    // --- Panako: hash → [(ref_id, t_a, t_c)] ----------------------------
    let p_refs = vec![PanakoFingerprint {
        hashes: vec![audiofp::classical::PanakoHash {
            hash: 9, t_anchor: 10, t_c: 20,
        }],
        frames_per_sec: 62.5,
    }];
    let _ = PanakoIndex::build(&p_refs, 100);
    let _ = PanakoMatchConfig::default();
}
```

Build/query cost and semantics:

| Index | Build | Query | Notes |
| ----- | ----- | ----- | ----- |
| `WangIndex` | `O(Σ hashes)` | `O(Q × postings + C)` | per-reference offset histogram + consolidation, same formulas as the matcher; prominence uses the matcher's dense-range semantics |
| `HaitsmaIndex` | `O(Σ frames)` | `O(Q + C × overlap)` | probes exact frames only (no bit-flips); verifies the 4 096 references with the most hits, up to **8** offsets each |
| `PanakoIndex` | `O(Σ hashes)` | `O(Q × postings + C)` | the matcher's own vote and fit, so the same result as `match_one` |

Guarantees worth knowing:

- **Determinism:** references with the most hits are looked at first, and of two
  that tie in score and prominence the lower id wins. Nothing depends on hash-map
  iteration order.
- **Runner-up:** `query_top_k(&query, &cfg, k)` returns up to `k` matching
  references, best first; `query` is its first entry. Comparing the first two
  scores tells a clear answer from a close call, such as two masters of one
  recording.
- **A growing catalog hides little:** how many references share a hash does not
  decide whether it is stored. A query reads the postings of its least common
  hashes first and stops at a limit, for each of its hashes 64 on average with
  `WangIndex` and 32 with `PanakoIndex`, and 16 384 in any case. Scores count only
  the hashes that were looked up. In a simulation with 143 recordings the limit
  cost nothing among 4 000 one-minute tracks, apart from two points in heavy noise,
  and up to six points among 14 000. Two cases are beyond it: a recording that is
  enrolled about a thousand times or more, all of whose hashes are then common
  (query before you insert, so that it is in the catalog once), and with
  `HaitsmaIndex` a clip that shares a frame or two with more than 4 096 references
  and no more than that with its own.
- **Index vs matcher parity:** until a query meets that limit, `WangIndex` and
  `PanakoIndex` give exactly what `match_one` does; past it, scores and votes
  count fewer hashes. `HaitsmaIndex` scores an alignment as the matcher does but
  looks at fewer of them. The thresholds are the same.
- **Query time** grows with the catalog until the query reaches that limit. For a
  10 s clip, `WangIndex` takes about 0.08 ms and `PanakoIndex` 0.15 ms among 143
  one-minute recordings, and 0.32 and 0.21 ms among 4 000 synthetic tracks of 30 s
  (one core of an i5-1135G7).
- **Memory:** a hash that occurs once costs one table slot, 15–30 bytes for
  Wang and Haitsma and 20–39 for Panako depending on how full the table is.
  Further occurrences cost 8 and 12 bytes each plus the slack of their block.
  Haitsma also keeps 4 bytes per frame. A large catalog can still reach
  gigabytes, so size it from `estimated_bytes()` on a sample and shard before
  it outgrows memory.
- Indexes are transient accelerators: never serialised, no file handles,
  dropped with their owning scope.

#### Mutable catalogs: insert / remove / live_count / estimated_bytes

All three index types are mutable — no rebuild needed when the catalog
changes. `build` is just bulk-load; afterwards:

```rust
use audiofp::classical::{WangFingerprint, WangHash};
use audiofp::matching::{WangIndex, WangMatchConfig};

fn fp(hash_base: u32) -> WangFingerprint {
    WangFingerprint {
        hashes: (0..40)
            .map(|i| WangHash { hash: hash_base + i, t_anchor: 1000 + i * 10 })
            .collect(),
        frames_per_sec: 62.5,
    }
}

fn main() {
    let mut index = WangIndex::build(&[fp(500)], /* max_postings_per_hash */ 100);
    assert_eq!(index.live_count(), 1);

    // Append: returns a stable ref_id (0-based, never reused while live).
    let id = index.insert(&fp(9_500), 100);
    assert_eq!(index.live_count(), 2);

    // Bulk ingest (the parallel-extract → serial-ingest workflow): one
    // table-growth pass instead of one per fingerprint.
    let ids = index.insert_many(&[fp(20_500), fp(30_500)], 100);
    assert_eq!(ids, vec![2, 3]);

    // Erase: physical deletion (postings removed, not flagged), so query
    // throughput is bit-identical before and after removes.
    assert!(index.remove(id));
    assert_eq!(index.live_count(), 3);
    // Batch erase in a single map pass — prefer over looped `remove`.
    assert_eq!(index.remove_many(&ids), 2);
    assert_eq!(index.live_count(), 1);

    // Capacity planning (documented approximation, not billing):
    // posting lists + map slots + fps/live/vacant storage.
    let _bytes: usize = index.estimated_bytes();

    let hit = index.query(&fp(500), &WangMatchConfig::default());
    let _ = hit; // Some((0, result)) once thresholds are met
}
```

Semantics worth knowing:

- **Stable ids.** `insert` returns a `ref_id` that never shifts while
  live, so ids stored in query results stay valid across concurrent
  reads. `remove` tombstones the id; a later `insert` reuses vacated
  slots (LIFO for single `remove`; smallest-first after
  `remove_many`).
- **`remove` returns `false`** on out-of-range or already-vacant ids
  (no-op); `remove_many` returns the count actually erased, skipping
  the rest.
- **`len()` is the unique-hash-key count** (historical meaning) — use
  `live_count()` for the catalog track count.
- `estimated_bytes()` is `O(map size)` — call rarely (capacity
  planning, shard-split decisions), not per query.
- Same stop-hash policy on every path: a hash that **one reference** repeats more
  than `max_postings_per_hash` times is left out for that reference. How many
  references share a hash does not count. (Up to 0.4 it did, and as a catalog
  grew, its tracks lost their common hashes and then their matches.)

### Parallel 1:N matching (rayon)

With the `rayon` feature, [`par_match_best`] and [`par_match_ranked`] score
every reference in parallel and return **result-identical** output to
`match_best` / `match_ranked` (parallel best breaks exact ties by lowest
reference id — same winner as the sequential scan; parallel ranking
preserves the sequential order).

```rust
use audiofp::classical::{WangHash, WangFingerprint};
use audiofp::matching::{
    Matcher, WangMatchConfig, WangMatcher, match_ranked, par_match_best, par_match_ranked,
};

fn fp(hash_base: u32, offset: u32) -> WangFingerprint {
    WangFingerprint {
        hashes: (0..40)
            .map(|i| WangHash { hash: hash_base + i, t_anchor: 1000 + i * 10 + offset })
            .collect(),
        frames_per_sec: 62.5,
    }
}

fn main() {
    // Each reference has a unique hash base — only refs[0] shares hashes with the query.
    let refs: Vec<WangFingerprint> = (0..8).map(|i| fp(500 + i * 1000, 0)).collect();
    let query = fp(500, 0); // exact copy of refs[0]
    let matcher = WangMatcher::new(WangMatchConfig::default());

    let best = par_match_best(&matcher, &query, &refs).expect("ref 0 matches");
    assert_eq!(best.0, 0);

    // Ranking is element-for-element equal to the sequential helpers.
    assert_eq!(
        par_match_ranked(&matcher, &query, &refs),
        match_ranked(&matcher, &query, &refs),
    );
}
```

The `rayon` feature also parallelises batch *fingerprinting* via
`fingerprint_batch_parallel` (see
[Async and batching](#async-and-batching)).

Benchmarks: `cargo bench -p audiofp-benches --bench matching` (Criterion; Wang/Haitsma/Panako
1:1 and a 100-reference `WangIndex`).

---

## Streaming Fingerprinters

Each classical fingerprinter has a streaming sibling:

| Streaming           | `Frame`      | `latency_ms()` | Carry bound                    | `ZeroAllocStreaming` |
| ------------------- | ------------ | -------------- | ------------------------------ | -------------------- |
| `StreamingWang`     | `WangHash`   | 2 384          | `< n_fft + 1 024` samples      | yes |
| `StreamingPanako`   | `PanakoHash` | 2 912          | same                           | yes |
| `StreamingHaitsma`  | `u32`        | 410            | one frame of band energies     | yes |

Each streaming variant exposes `config() -> &XConfig`, `reset()` (clear all
state — start a fresh stream).

### Microphone-style usage

```rust
use audiofp::classical::StreamingWang;
use audiofp::StreamingFingerprinter;

fn main() {
    let mut s = StreamingWang::default();
    let mut all = Vec::new();

    // Synthetic 8 kHz mono chunks — swap for cpal/rodio/decoder frames.
    let chunk = vec![0.0_f32; 128]; // ~16 ms at 8 kHz
    for _ in 0..200 {
        // push returns only hashes whose full lookahead has elapsed.
        for (t, hash) in s.push(&chunk).unwrap() {
            all.push((t, hash));
        }
    }

    // End-of-stream: drain pending material. Idempotent — calling flush
    // again returns an empty Vec.
    all.extend(s.flush().unwrap());
    assert!(s.flush().unwrap().is_empty());

    println!("{} hashes total, {} ms upper-bound latency", all.len(), s.latency_ms());
}
```

### Zero-allocation callback variant

`push_with` / `flush_with` invoke a callback per frame instead of building a
`Vec` — but only impls marked [`ZeroAllocStreaming`](#zeroallocstreaming-guarantee)
do so without allocating (the trait defaults call `push` / `flush` and
iterate). On the marked types this is the allocation-free hot path for
realtime threads:

```rust
use audiofp::classical::StreamingWang;
use audiofp::StreamingFingerprinter;

fn main() {
    let mut s = StreamingWang::default();
    let chunk = vec![0.0_f32; 8_000];

    let mut count = 0usize;
    let n = s
        .push_with(&chunk, |_t, _hash| count += 1)
        .unwrap();
    let m = s
        .flush_with(|_t, _hash| count += 1)
        .unwrap();
    assert_eq!(n + m, count);
    println!("{count} hashes");
}
```

### `ZeroAllocStreaming` guarantee

`audiofp::ZeroAllocStreaming` (also in the prelude) is the bound realtime
code should require. It marks the impls whose `push_with` / `flush_with`
drain pre-allocated buffers and allocate nothing after warmup:

```rust
use audiofp::{StreamingFingerprinter, ZeroAllocStreaming};

fn mic_loop<S: ZeroAllocStreaming>(s: &mut S, chunks: &[Vec<f32>]) {
    for c in chunks {
        // Guaranteed allocation-free after warmup — safe on the audio
        // thread. A plain `StreamingFingerprinter` bound cannot promise
        // this (the defaults allocate per call).
        s.push_with(c, |_, _| {}).unwrap();
    }
}
```

Per-algorithm notes:

- **Wang / Panako** share one `StreamCore` pipeline (incremental peak picker +
  per-second buckets + per-anchor target lists). Warmup covers buffer growth
  plus pooled target/bucket buffers and Panako's pooled triplet heap.
- **Haitsma** is a separate, simpler pipeline (STFT frame → band energies →
  sign bits); warmup covers the carry and pending-frame buffers.

Warmup rule (all three marked types): construction may allocate, and the
first pushes may grow buffers (`Vec` amortised growth). Feed representative
chunk sizes — including one full-backlog `flush_with` — before the realtime
section; steady state after that allocates zero. This is pinned by
`tests/zero_alloc.rs` (thread-local counting allocator: warmup, then 40
pushes + flush asserting zero allocations).

### Why the latency differs

- **Haitsma** needs only the current and previous spectrogram frame →
  bounded by `n_fft / sr`.
- **Wang / Panako** must wait for the peak-picker's ±15-frame lookahead
  *and* one full second of peaks to settle the per-second adaptive
  threshold, *and* the target zone (63 / 96 frames) before an anchor's
  hashes are final. `latency_ms()` is the sum of these and of one FFT frame,
  2 384 ms for Wang and 2 912 ms for Panako with their defaults.

### Push-after-flush: contract and bounds

A mid-stream `flush` is an early end-of-stream signal: it finalises the
current 1-second bucket with whatever peaks it has. Continuation audio
appends cleanly (no duplicate hashes — the stream tracks which rows have
been emitted), but a bucket split across a flush can emit slightly more
anchors than an uninterrupted run would. At the true end of the stream call
`flush_complete`, which alone gives what offline extraction does.

### Bit-exact equivalence (offline vs streaming)

```rust
use audiofp::classical::{StreamingWang, Wang};
use audiofp::{Fingerprinter, SampleRate, StreamingFingerprinter};

fn main() {
    // Any 8 kHz mono buffer ≥ 2 s. This one ends part-way through a second, and
    // has notes that change eight times in one.
    let whole_song: Vec<f32> = (0..18_000u32)
        .map(|i| {
            let note = (i / 1_000).wrapping_mul(2_654_435_761) >> 24;
            let freq = 300.0 + 8.0 * note as f32;
            (std::f32::consts::TAU * freq * i as f32 / 8_000.0).sin() * 0.5
        })
        .collect();

    let offline = Wang::default()
        .extract(&whole_song, SampleRate::HZ_8000)
        .unwrap();

    let mut streaming = StreamingWang::default();
    let mut online = Vec::new();
    for chunk in whole_song.chunks(1024) {
        online.extend(streaming.push(chunk).unwrap().into_iter().map(|(_, h)| h));
    }
    online.extend(streaming.flush_complete().unwrap().into_iter().map(|(_, h)| h));

    let mut a = offline.hashes;
    assert!(!a.is_empty());
    let mut b = online;
    a.sort_unstable_by_key(|h| (h.t_anchor, h.hash));
    b.sort_unstable_by_key(|h| (h.t_anchor, h.hash));
    assert_eq!(a, b); // guaranteed under arbitrary chunking
}
```

### Streaming error semantics

- Classical streams never error. Samples that are NaN or infinite, or beyond
  1e16, are **sanitised to 0.0** on `push` (streaming must not crash an
  audio callback); offline `extract` rejects them with `NonFiniteSample` or
  `SampleOutOfRange` instead. Callers who want offline-grade validation on a
  stream use **`push_strict`**: same fail-fast contract as `extract` —
  pre-scans and returns the same error with the same index instead of zeroing.
  Defaulted trait method, free for every impl; realtime callbacks keep
  using infallible `push`.
- A single `push` larger than `max_push_samples` is **truncated** — excess
  samples are dropped, no error. `Some(0)` is sanitised to `Some(1)` at
  construction.
- `max_pending_anchors` (default unbounded) evicts oldest-first under
  adversarially dense input. Evicted anchors and their hashes are **lost,
  not deferred** — output can shrink below offline extraction with no error
  signal. Recommended for untrusted input: `Some(10_000)`.

---

## Fingerprint Serialization

All three classical fingerprint types round-trip through a compact,
self-describing binary format. Useful for a fingerprint cache, IPC, or
shipping enrolment artifacts to the matcher process.

### Wire format (v1)

```text
offset  size  field
0       8     magic       b"AUDIOFP\0"
8       1     version     1
9       1     alg_id      0 = wang-v1, 3 = panako-v3, 4 = haitsma-v2
10      4     hash_count  u32, little-endian
14      4     fps         f32, little-endian
18      …     payload     bytemuck-cast Pod hash structs, packed
```

The payload is the raw `#[repr(C)]` little-endian representation of each
hash struct (`WangHash` = 8 bytes, `PanakoHash` = 12 bytes, Haitsma frame =
4 bytes). On little-endian hosts deserialisation is a single aligned copy.

Ids 1 and 2 are the `panako-v2` and `haitsma-v1` of releases before 0.5. Their
hashes mean something else, so reading one is an error that names the algorithm;
extract the audio again.

**Validation on read:** wrong magic, unsupported version, algorithm-ID
mismatch, truncated payload (`checked_mul` sizing — no 32-bit wrap), and
non-finite / non-positive `fps` all return `AfpError::Deserialize`. Trailing
bytes after the payload are ignored (forward compatibility).

### Usage

```rust
use audiofp::classical::{Wang, WangFingerprint, WangHash};
use audiofp::{Fingerprinter, SampleRate};

fn main() {
    // A fingerprint with known content (extraction works too, of course).
    let fp = WangFingerprint {
        hashes: vec![
            WangHash { hash: 0xDEAD_BEEF, t_anchor: 42 },
            WangHash { hash: 0xCAFE_BABE, t_anchor: 100 },
        ],
        frames_per_sec: 62.5,
    };

    // Serialize → 18-byte header + 2 × 8-byte hashes.
    let bytes = fp.to_bytes();
    assert_eq!(bytes.len(), 18 + 16);

    // Deserialize (validates magic, version, algorithm, fps, length).
    let restored = WangFingerprint::from_bytes(&bytes).unwrap();
    assert_eq!(fp.hashes, restored.hashes);
    assert_eq!(fp.frames_per_sec, restored.frames_per_sec);

    // Metadata on a parsed fingerprint…
    let env = restored.envelope();
    assert_eq!(env.algorithm, "wang-v1");
    assert_eq!(env.sample_rate, 8_000);
    assert_eq!(env.hash_count, 2);

    // …or straight from raw bytes without touching the payload:
    let peeked = audiofp::FingerprintEnvelope::peek(&bytes).unwrap();
    assert_eq!(peeked.algorithm, "wang-v1");
    assert_eq!(peeked.hash_count, 2);
    assert_eq!(peeked.frames_per_sec, 62.5);
}
```

### `FingerprintEnvelope`

```rust,ignore
// Reference definition (src/serial.rs).
#[non_exhaustive]
pub struct FingerprintEnvelope {
    pub algorithm: &'static str,     // "wang-v1" | "panako-v3" | "haitsma-v2"
    pub crate_version: &'static str, // the READER's audiofp::VERSION (v1 blobs
                                     // do not persist the producer version)
    pub sample_rate: u32,            // algorithm's native rate
    pub frames_per_sec: f32,
    pub hash_count: usize,
}
```

| API | On | Notes |
| --- | --- | --- |
| `to_bytes()` | all three fingerprint types | one allocation, exact size |
| `from_bytes(&[u8])` | all three | validated; `Deserialize` on any defect |
| `envelope()` | all three | metadata of a *parsed* fingerprint |
| `FingerprintEnvelope::peek(&[u8])` | raw bytes | header-only — never touches the payload |

### Cache files (.afp)

A `.afp` file is a v1 blob (above) written to disk — exactly
`fs::write(path, fp.to_bytes())`. `audiofp::cache` (available whenever any
`std`-implying feature is on) wraps the file I/O for the *parallel extract →
serial ingest* workflow: extraction is CPU-bound and runs on rayon; storage
and indexing are single-writer and serial.

```rust
use audiofp::cache::{cache_to_file, load_from_cache};
use audiofp::classical::{Wang, WangFingerprint};
use audiofp::{Fingerprinter, SampleRate};

fn main() -> audiofp::Result<()> {
    let samples = vec![0.0_f32; 8_000 * 3];
    let fp = Wang::default().extract(&samples, SampleRate::HZ_8000)?;
    let path = std::env::temp_dir().join("t.afp");
    cache_to_file(&fp, &path)?;

    let restored: WangFingerprint = load_from_cache(&path)?;
    assert_eq!(restored.hashes, fp.hashes);
    std::fs::remove_file(&path).ok();
    Ok(())
}
```

| API | Notes |
| --- | --- |
| `cache_to_file(&fp, &path)` | any of the 3 classical fingerprints; overwrites in place; parent dirs not created |
| `cache_to_file_atomic(&fp, &path)` | the same through a temporary file and a rename: a reader sees the old file or the new one, and a failed write keeps the old one. Use it where files are read while others are written |
| `load_from_cache::<T>(&path)` | `Io` on read failure, `Deserialize` on a corrupt file; symbolic links and files over `MAX_CACHE_FILE_BYTES` (256 MiB) are refused |
| `load_all_cached(&dir)` | all `*.afp` (non-recursive, path-sorted); `CachedFingerprint` enum per file — mixed-algorithm dirs work; fails on the first bad file (error names it) |
| `load_all_cached_limited(&dir, limits)` | the same with a cap on the number of files and on their total size |
| `iter_cached(&dir, limits)` | one file at a time; goes on after a bad one, so the caller can skip it |

End-to-end demo: `cargo run --example cache_workflow --features rayon -- <dir>`.

---

## Audio File Decoding

Available with any `std-*` codec feature; exposed as `audiofp::io`. The
decoder is symphonia-based: it probes magic bytes (extension-less files
work), picks the default audio track, decodes packet-by-packet, converts to
`f32` (symphonia handles i16/i24/i32/f32 scaling), and downmixes
multi-channel to mono by per-frame averaging.

### `decode_to_mono`

```rust,ignore
pub fn decode_to_mono<P: AsRef<Path>>(path: P) -> Result<(Vec<f32>, u32)>;
```

Returns `(samples, native_sample_rate_hz)`.

### `decode_to_mono_at`

Decode and resample to the target rate in one step (pass-through when the
file already matches). A higher native rate is brought down packet by packet, so
the native-rate track is never held in memory. Internally `dsp::resample::SincResampler` at default
quality (32 half-taps, Kaiser β = 8.6, 256 polyphase steps; cutoff
`min(from, to)/2` to suppress aliasing).

```rust
use audiofp::io::decode_to_mono_at;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = decode_to_mono_at("song.mp3", 8_000)?; // Wang-ready
    println!("{} samples at 8 kHz ({} s)", samples.len(), samples.len() / 8_000);
    Ok(())
}
```

### `decode_to_mono_limited` / `decode_to_mono_at_limited` — OOM & hang protection

```rust,ignore
// Reference definition (src/io/decoder.rs).
#[non_exhaustive]
pub struct DecodeLimits {
    pub max_bytes: u64,              // 0 = unlimited; checked BEFORE opening
    pub max_samples: Option<usize>,  // None = unlimited; bounds returned PCM
    pub integrity_mode: bool,        // true = fail on any corrupt packet
    pub timeout: Option<Duration>,   // wall-clock cap, checked per packet
}

impl DecodeLimits {
    pub const fn bytes(max_bytes: u64) -> Self;
    pub const fn samples(max_samples: usize) -> Self;
    pub const fn both(max_bytes: u64, max_samples: usize) -> Self;
    pub const fn strict(self) -> Self;                    // integrity_mode = true
    pub const fn with_timeout(self, d: Duration) -> Self; // timeout = Some(d)
}
```

Semantics:

- `max_bytes` is checked via `fs::metadata()` **before** opening the stream
  — a malicious 4 GB upload is rejected in < 1 µs.
- `max_samples` bounds the **returned** buffer. In the `_at` variants it is
  enforced at the native rate during decode and re-checked after resampling
  (an upsample can grow the output by the resample ratio; over-limit output
  is an `InputTooLarge` error, not a silent overshoot).
- `timeout` is checked after every packet; exceeding it returns
  `AfpError::Timeout { elapsed_ms, limit_ms }`. On Unix it also bounds the wait
  for a writer when the path is a FIFO.
- A packet that fails to decode is replaced with **silence of the same length**
  (one corrupt block doesn't kill the file, and what follows it stays where it
  was in time). The silence counts towards `max_samples`. With `integrity_mode = true` any such error is
  fatal instead — for forensic/compliance pipelines. A FLAC block or Ogg page
  whose checksum fails counts too, though the reader itself drops it without
  an error. Not every damage shows: see `DecodeLimits::integrity_mode`.
- A mid-stream codec-parameter change (AAC config update, track switch)
  resets the decoder and retries the packet once; only a repeated failure
  is fatal.

```rust
use std::time::Duration;

use audiofp::io::{decode_to_mono_at_limited, decode_to_mono_limited, DecodeLimits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Byte cap only:
    let (samples, sr) =
        decode_to_mono_limited("user_upload.mp3", DecodeLimits::bytes(50 * 1024 * 1024))?;
    println!("{} samples at {sr} Hz", samples.len());

    // Production: byte + PCM caps, wall-clock timeout, strict integrity:
    let limits = DecodeLimits::both(50 * 1024 * 1024, 30 * 60 * 48_000)
        .with_timeout(Duration::from_secs(60))
        .strict();
    let samples = decode_to_mono_at_limited("user_upload.mp3", 8_000, limits)?;
    println!("{} samples at 8 kHz", samples.len());
    Ok(())
}
```

### Supported formats

Whatever symphonia provides for the enabled features:

| Feature      | Format / codec                          | Extensions          |
| ------------ | --------------------------------------- | ------------------- |
| `std-mp3`    | MP3                                     | `.mp3`              |
| `std-aac`    | raw AAC                                 | `.aac`              |
| `std-flac`   | FLAC                                    | `.flac`             |
| `std-ogg`    | Ogg Vorbis                              | `.ogg`, `.oga`      |
| `std-wav`    | WAV / PCM                               | `.wav`              |
| `std-mp4`    | MP4/M4A (isomp4 demuxer **and** AAC)   | `.m4a`, `.mp4`      |
| `std-aiff`   | AIFF (RIFF/AIFF demuxer + PCM)          | `.aiff`, `.aif`     |
| `std-mkv`    | Matroska                                | `.mkv`, `.webm`     |
| `std-adpcm`  | ADPCM                                   | —                   |
| `std-alac`   | ALAC (in MP4/M4A)                       | `.m4a`              |

Where a format has one usual codec the feature pulls both — e.g. `std-mp4`
without the AAC codec could demux M4A but not decode it, and `std-adpcm` comes
with the WAV reader. Matroska can hold anything, so `std-mkv` is the reader
alone: add the feature of the codec inside, such as `std-flac` or `std-ogg`.

### Error handling

| Failure                                     | Error variant              |
| ------------------------------------------- | -------------------------- |
| File not found / unreadable                 | `AfpError::Io(IoError)`    |
| Format or codec not supported               | `AfpError::Io`, kind `Unsupported` |
| Damaged file                                | `AfpError::Io`, kind `InvalidData` |
| One packet fails to decode                  | silence in its place (or `Io` in strict mode) |
| No packet decodes                           | `AfpError::Io`, kind `InvalidData` |
| More than 64 channels                       | `AfpError::UnsupportedChannels` |
| Mid-stream spec change, reset fails         | `AfpError::Io(IoError)`    |
| File exceeds `max_bytes` / `max_samples`    | `AfpError::InputTooLarge`  |
| Wall-clock `timeout` exceeded               | `AfpError::Timeout`        |

A failure that began as a failed read has the `kind` of that read, and the error
itself is one step down the chain, which tells a fault of your own disk from a
bad upload:

```rust
use std::error::Error;

use audiofp::AfpError;
use audiofp::io::decode_to_mono;

/// The I/O error behind a failed decode, if there is one.
fn read_fault(err: &AfpError) -> Option<&std::io::Error> {
    let AfpError::Io(io) = err else { return None };
    io.source.source()?.downcast_ref()
}

fn main() {
    if let Err(err) = decode_to_mono("user_upload.mp3") {
        match read_fault(&err) {
            Some(fault) => println!("could not read it: {:?}", fault.kind()),
            None => println!("rejected: {err}"),
        }
    }
}
```

### `decode_to_mono_report` — corruption counts

Lenient decode discards information: a half-corrupt MP3 that dropped 40% of
its frames fingerprints "successfully" into a partial hash set that then
fails to match — indistinguishable from a genuine non-match. The report
variant returns the same audio with the skip counts attached, so ingest can
policy-route instead of guessing:

```rust,ignore
// Reference definition (src/io/decoder.rs).
#[non_exhaustive]
pub struct DecodeStats {
    pub packets_total: u64,    // audio-track packets inspected
    pub packets_skipped: u64,  // packets lost, with silence in their place
    pub resets: u64,           // container re-syncs (ResetRequired)
}

#[non_exhaustive]
pub struct DecodeReport {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub stats: DecodeStats,
}

pub fn decode_to_mono_report<P: AsRef<Path>>(
    path: P, limits: DecodeLimits,
) -> Result<DecodeReport>;

// The same, with the stats returned even when the file is rejected:
pub fn decode_to_mono_report_detailed<P: AsRef<Path>>(
    path: P, limits: DecodeLimits,
) -> (Result<DecodeReport>, DecodeStats);
```

```rust
use audiofp::io::{decode_to_mono_report, DecodeLimits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let report = decode_to_mono_report("user_upload.mp3", DecodeLimits::default())?;
    let skip_ratio = report.stats.packets_skipped as f64
        / report.stats.packets_total.max(1) as f64;
    if skip_ratio == 0.0 {
        println!("clean: enroll");
    } else if skip_ratio < 0.05 {
        println!("minor damage ({} skipped): enroll + flag", report.stats.packets_skipped);
    } else {
        println!("quarantine for re-upload: {:?}", report.stats);
    }
    Ok(())
}
```

Notes:

- Accept/reject behaviour is **identical** to `decode_to_mono_limited` —
  same bytes out for the same file. The report only observes what the
  lenient path already did silently.
- `packets_total` counts audio-track packets only; other-track packets in
  multi-track files are excluded.
- `integrity_mode = true` (strict) is still the fail-fast option; the report
  is the middle policy between blind leniency and aborting the file.

---

## Classical Watermarking (embed + detect)

Available with the `classical-watermark` feature. A keyed embedder writes a
payload into the signal and a blind detector recovers it with only the key —
no reference copy. FFT + `alloc` only: this feature does **not** imply `std`.

```toml
[dependencies]
audiofp = { version = "0.5", features = ["classical-watermark"] }
```

`Algorithm` selects the measured algorithm (default `QimBlock`):

| `Algorithm` | Domain                                                     | Detector                                                       |
| ----------- | ---------------------------------------------------------- | -------------------------------------------------------------- |
| `QimBlock`  | non-overlapping 2048-point DFT, 6 dB lattice, 4 bins / bit | per-block lattice votes; tracks the level (both polarities tried) and the block alignment to the sample |
| `LogHost`   | overlapped Hann STFT (2048/512), ±3 dB keyed chips         | per-bin host subtraction over ±8 frames, searched over every bit phase |

Mono 16 kHz only (`UnsupportedSampleRate` otherwise; resample first). The
embedded string is `payload bytes ++ CRC-32`; `ClassicalResult::payload` is
`Some` only when that CRC matches, and `detected()` is exactly that condition.
`ClassicalResult::score` is **not** comparable between the two algorithms and
is not a detection threshold. `ClassicalResult::alignment` (0 to 1) says how
clearly the clip lines up with a marked one, measured before any bit is decoded:
require a minimum as well if you scan so many streams that the 2^-32 chance of
an accidental CRC match counts. (That rules out unmarked audio. QIM audio marked
with another key can line up just as well.) Non-finite PCM fails with `NonFiniteSample`,
and a sample beyond 1e30 with `SampleOutOfRange`;
input too short for the framed payload fails with `AudioTooShort`. Time-scale
modification and pitch shift are outside the contract — the measured attack
matrix is in `bakeoff/wm/ISSUE.md`.

**Capacity.** QIM carries at most 11 payload bytes (4 bins per framed bit in
bins 20..512); a longer payload is rejected by `try_new` with `Config`. LogHost
has no bin budget but needs more audio the longer the payload.

**Length.** `embed` and `detect` accept any clip that holds the framed bits
once (2048 samples for QIM; `(8 * payload_len + 31) * 512` for LogHost, 3.04 s
for 8 bytes), but that is not a usable length: LogHost recovered 0 of 30 clean
round trips at 3.04 s. Size inputs with `ClassicalConfig::min_samples()` —
67,584 samples (4.2 s) for QIM, 245,760 (15.4 s) for an 8-byte LogHost payload.
For LogHost payloads of more than about 16 bytes, use twice that length.

**Sound.** Either mark changes the audio measurably: over 37 recordings the
median signal-to-noise ratio was 15.6 dB with QIM and 18.8 dB with LogHost, and
peaks rose by up to 1.5 dB. Leave that much headroom, or clamp the result to
±1.0. Listen to your own material before you rely on a mark being inaudible.

**What the detector will not guess.** A bit with no evidence, or an exact tie,
is an erasure and the result is `payload: None`: digital silence, a constant
offset and audio too quiet for any carrier to reach the embedder's floor never
decode, for any payload length or key. Nor does a spectrum that says the same
thing in every bin, such as a single click in silence: a string of identical
bits is never a payload. The one payload that frames to such a string,
`[0xFF; 4]`, is rejected by `ClassicalEmbedder::try_new` with `Config` instead
of being embedded and never found.

**Limits.** QIM follows a constant gain of any size (including the 3 dB steps
that swap every bit) and one that changes by up to about 2 dB per second, starts
at any sample (`sync_offset` is the sample offset of the first block,
`0..2048`), and tolerates pauses and mostly silent hosts.
It does not follow equalisation or a level that jumps part-way through, and
lossy codecs and noise cost recovery. LogHost is level-invariant but still
misses some clean round trips on real audio, and more of them in a clip cut
anywhere but at a multiple of 512 samples; its detection time grows with the
square of the payload length. These rates were measured on ten
tracks that the detector's parameters were also tuned on (see `CHANGELOG.md`).
`Debug` on the embedder and detector redacts the key and payload.

**What the mark is not.** The CRC-32 catches accidental damage; it does not
authenticate the payload. The key chooses the carrier bins and their order but
does not hide a QIM mark: the lattice is public, so the block grid and nearly
all of the carrier bins can be picked out of one marked clip without the key.
Marks do not stack: a second embed, of another payload or of the same one under
another key, quantises bins the first mark also uses, and the first mark did not
survive in any case measured. Treat the payload as an identifier that survives
ordinary processing, not as a secret or as proof of origin.

### Embed + detect

```rust
use audiofp::SampleRate;
use audiofp::watermark::classical::{ClassicalConfig, ClassicalDetector, ClassicalEmbedder};

fn main() -> Result<(), audiofp::AfpError> {
    let payload = [0xA1u8, 0xB2, 0xC3, 0xD4];
    let key = b"asset-key-42";

    // 8 s of deterministic noise-rich mono audio at the required 16 kHz.
    let mut x = 0x1234_5678u32;
    let samples: Vec<f32> = (0..16_000 * 8)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as i32 as f32 / i32::MAX as f32) * 0.2
        })
        .collect();

    // Embed: the output has the same length as the input.
    let embedder = ClassicalEmbedder::try_new(ClassicalConfig::new(payload.len()), key, &payload)?;
    let marked = embedder.embed(&samples, SampleRate::HZ_16000)?;

    // Detect blindly — the payload comes back `Some` only when the CRC matches.
    let detector = ClassicalDetector::try_new(ClassicalConfig::new(payload.len()), key)?;
    let result = detector.detect(&marked, SampleRate::HZ_16000)?;
    assert!(result.detected());
    assert_eq!(result.payload.as_deref(), Some(payload.as_slice()));
    println!("score {:.3}, sync offset {}", result.score, result.sync_offset);
    Ok(())
}
```

The embedder and detector carry no state across calls and are `Clone`; build
them once and reuse. See [Error Handling](#error-handling) for the `Result`
contract and the crate's conventions.

---

## DSP Primitives

Everything the fingerprinters use internally is public under
`audiofp::dsp::*` — build your own pipelines on the same blocks.

### `dsp::stft` — pre-planned STFT

```rust
use audiofp::dsp::stft::{ShortTimeFFT, StftConfig};
use audiofp::dsp::windows::WindowKind;

fn main() {
    let cfg = StftConfig::new(2048)              // non-zero power of two
        .with_hop(512)                           // 0 < hop <= n_fft
        .with_window(WindowKind::Hann)
        .with_center(true);                      // librosa-style reflect padding
    let mut stft = ShortTimeFFT::new(cfg);

    let samples: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.01).sin()).collect();

    // Flat power spectrogram — single allocation, (n_frames, n_bins) row-major.
    let (power, n_frames, n_bins) = stft.power_flat(&samples);
    assert_eq!(power.len(), n_frames * n_bins);
    assert_eq!(n_bins, 2048 / 2 + 1);

    // Flat magnitude (|X|) spectrogram.
    let (mag, n_frames2, _) = stft.magnitude_flat(&samples);
    assert_eq!(mag.len(), n_frames2 * n_bins);

    // Caller-owned buffer variant of power_flat (reuse across calls):
    let mut buf = Vec::new();
    let (nf, nb) = stft.power_flat_into(&samples, &mut buf);
    assert_eq!(buf.len(), nf * nb);

    // Streaming: one pre-windowed n_fft frame → one power spectrum.
    // Zero allocations per call; reuses internal scratch.
    let frame = vec![0.0_f32; 2048];
    let mut out = vec![0.0_f32; stft.n_bins()];
    stft.process_frame_power(&frame, &mut out).unwrap();
    assert!(out.iter().all(|&p| p == 0.0)); // silence → zero power

    let mut mag_out = vec![0.0_f32; stft.n_bins()];
    stft.process_frame(&frame, &mut mag_out).unwrap();

    let _ = stft.config(); // &StftConfig
}
```

- `StftConfig::new(n_fft)` builds `hop = n_fft/4`, Hann, centred.
- `n_frames(n_samples)`: centred framing gives `1 + n_samples/hop`;
  non-centred gives `1 + (n_samples − n_fft)/hop` (0 when shorter than
  one frame).
- `ShortTimeFFT::new` panics on invalid configs; `try_new` returns
  `Result<Self, AfpError::Config>`.
- Window application, power, and magnitude kernels are 8-lane SIMD
  (`wide::f32x8`) with scalar tails.
- `magnitude()`, which gave one `Vec` for each frame, is gone since 0.5.0; use
  `magnitude_flat`.

### `dsp::mel` — sparse mel filterbank

```rust
use audiofp::dsp::mel::{MelFilterBank, MelScale};

fn main() {
    // 128 mel bands over 0–11 kHz at sr 22 050, n_fft 2048.
    let fb = MelFilterBank::new(128, 2048, 22_050, 0.0, 11_025.0, MelScale::Slaney);
    assert_eq!(fb.n_mels(), 128);
    assert_eq!(fb.n_bins(), 1025);

    // One synthetic magnitude frame (n_bins long).
    let magnitude: Vec<f32> = (0..fb.n_bins()).map(|b| (b % 17) as f32 * 0.01).collect();
    let mut log_mel = vec![0.0_f32; 128];
    fb.log_mel(&magnitude, &mut log_mel);        // log10(M·|X|² + 1e-10)

    // Power-spectrum variant — skips the per-bin square:
    let power: Vec<f32> = magnitude.iter().map(|m| m * m).collect();
    let mut log_mel2 = vec![0.0_f32; 128];
    fb.log_mel_from_power(&power, &mut log_mel2);

    // Dense row-major weight matrix (n_mels × n_bins) for inspection.
    let weights: Vec<f32> = fb.matrix();
    assert_eq!(weights.len(), 128 * 1025);
}
```

- Slaney-normalised triangles (unit area in linear Hz), matching librosa's
  `melspectrogram` defaults; `MelScale::Htk` selects the HTK formula.
- Internally CSR: each band iterates only its ~20–40 non-zero bins.
- Silence floors at `log10(1e-10) = −10.0`.
- `try_new` is the fallible constructor; panicking `new` documents its
  conditions (`n_mels > 0`, even `n_fft ≥ 2`, `0 ≤ fmin < fmax`).

### `dsp::peaks` — 2-D peak picking

```rust
use audiofp::dsp::peaks::{Peak, PeakPicker, PeakPickerConfig};

fn main() {
    // 8 frames × 8 bins with a single peak at (3, 4).
    let mut spec = vec![0.0_f32; 64];
    spec[3 * 8 + 4] = 1.0;

    let cfg = PeakPickerConfig::default()
        .with_neighborhood_t(1)                   // half-width, frames
        .with_neighborhood_f(1)                   // half-width, bins
        .with_min_magnitude_db(f32::NEG_INFINITY) // dB floor (input is dB here)
        .with_min_magnitude_linear(Some(0.1))     // optional linear floor
        .with_target_per_sec(0);                  // 0 disables the per-second cap
    let mut picker = PeakPicker::new(cfg);

    let peaks: Vec<Peak> = picker.pick(&spec, 8, 8, /* frames_per_sec */ 100.0);
    assert_eq!(peaks.len(), 1);
    assert_eq!((peaks[0].t_frame, peaks[0].f_bin), (3, 4));
}
```

- A cell survives iff it clears both magnitude floors **and**
  `v ≥ rolling_max` over the `(2t+1)×(2f+1)` box — `>=` so flat plateaus
  emit every cell (matches streaming semantics).
- `target_per_sec > 0` keeps the top-K peaks per 1-second bucket
  (bucket = `floor(t_frame / frames_per_sec)`), ranked by magnitude
  descending then `(t, f)` ascending — deterministic. The cap is applied
  while rows are processed, so memory is bounded by `neighborhood_t` rows of
  candidates plus `K` per second even on a flat plateau (every cell a candidate); the
  result is identical to capping the complete candidate list.
- Output sorted by `(t_frame, f_bin)`. The picker is `&mut self` and pools
  all scratch — reuse one instance per producing thread or put it behind a
  `Mutex`.
- `IncrementalPeakDetector` (same module) is the streaming equivalent:
  `push_row` per spectrogram row, returns each row's 2-D max as it
  ripens; `flush` drains the tail **idempotently**.

### `dsp::resample` — linear & windowed-sinc

```rust
use audiofp::dsp::resample::{SincQuality, SincResampler, linear};

fn main() {
    let x: Vec<f32> = (0..1_000).map(|i| (i as f32 * 0.05).sin()).collect();

    // Linear: cheap, aliases on downsamples — baseline only.
    let y = linear(&x, 44_100, 8_000);

    // Sinc (default: 32 half-taps, Kaiser β 8.6, 256 polyphase steps).
    let r = SincResampler::new(44_100, 8_000);
    let y2 = r.process(&x);
    let _ = r.quality(); // &SincQuality

    // Higher quality (≈ -120 dB stopband).
    let quality = SincQuality::default()
        .with_half_taps(64)
        .with_kaiser_beta(12.0);
    let hq = SincResampler::with_quality(44_100, 8_000, quality);
    let y3 = hq.process(&x);

    // Hot-loop, allocation-free variant: reuse the output Vec.
    let mut out = Vec::new();
    hq.process_into(&x, &mut out);
    let _ = out.len(); // capacity preserved across chunks
    let _ = y;
    let _ = y3;
}
```

- Output length is `ceil(n_in · to / from)`; out-of-range taps are
  zero-padded; DC gain normalised to 1.
- Cutoff is `min(from, to) / 2` in the input's frame — suppresses aliasing
  on downsamples and images on upsamples.
- `try_new` / `try_with_quality` are the fallible constructors.
- **Do not use `linear` for production downsamples** — the aliasing
  measurably degrades fingerprints.

### `dsp::windows` — periodic windows

```rust
use audiofp::dsp::windows::{make_window, WindowKind};

fn main() {
    let hann = make_window(WindowKind::Hann, 1024);
    assert_eq!(hann.len(), 1024);
    assert!((hann[0] - 0.0).abs() < 1e-6);  // periodic: w[0] = 0, not w[1] = 0
    let _ = make_window(WindowKind::Hamming, 1024);
    let _ = make_window(WindowKind::Blackman, 1024);
}
```

Periodic (period `N`, not `N−1`) — matches librosa /
`scipy.signal.get_window(..., fftbins=True)`.

---

## Async and batching

### Async usage

`audiofp` is synchronous. From `tokio` (or any runtime), offload the
CPU-heavy work onto the blocking pool:

```rust
use audiofp::classical::Wang;
use audiofp::{Fingerprinter, SampleRate};

async fn fingerprint_blocking(
    samples: Vec<f32>,
) -> Result<audiofp::classical::WangFingerprint, audiofp::AfpError> {
    tokio::task::spawn_blocking(move || {
        let mut wang = Wang::default();
        wang.extract(&samples, SampleRate::HZ_8000)
    })
    .await
    .expect("blocking task join")
}
```

Keep extraction off the async executor threads — STFT + peak picking are
CPU-bound and would stall the runtime.

#### Sharing an extractor across tasks

`extract` takes `&mut self`, so a shared fingerprinter needs a lock —
or skip sharing entirely with one extractor per task. Both are safe:
every public type is asserted `Send + Sync` at compile time
(`send_sync_assertions` in `src/lib.rs`), so they can cross task and
thread boundaries:

```rust
use std::sync::{Arc, Mutex};

use audiofp::classical::Wang;
use audiofp::{Fingerprinter, SampleRate};

// One extractor behind a lock: FFT plan and scratch stay warm, tasks
// serialise on the mutex. Fine when extraction is not the bottleneck.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wang = Arc::new(Mutex::new(Wang::default()));
    let w2 = Arc::clone(&wang);
    let samples = vec![0.0_f32; 8_000 * 3];
    let fp = w2.lock().unwrap().extract(&samples, SampleRate::HZ_8000)?;
    assert!(fp.hashes.is_empty()); // silence → no hashes
    Ok(())
}
```

Prefer one extractor per `spawn_blocking` task when throughput matters
— no lock contention, and each task keeps its own warm scratch:

```rust
use audiofp::classical::Wang;
use audiofp::{Fingerprinter, SampleRate};

async fn fingerprint_blocking_each(
    samples: Vec<f32>,
) -> Result<audiofp::classical::WangFingerprint, audiofp::AfpError> {
    tokio::task::spawn_blocking(move || {
        let mut wang = Wang::default(); // fresh plan per task
        wang.extract(&samples, SampleRate::HZ_8000)
    })
    .await
    .expect("blocking task join")
}
```

Rules of thumb: decode (`symphonia` packets + resample) and extract go
on the blocking pool; 1:1 matching is single-digit milliseconds and can
run inline unless you batch it. Streaming `push` follows the same
`&mut self` rule — drive one streamer per source from a single task.

### Batching files

Reuse one fingerprinter across paths — the FFT plan, window, and scratch
buffers stay warm:

```rust
use std::path::PathBuf;

use audiofp::classical::Wang;
use audiofp::io::decode_to_mono_at;
use audiofp::{Fingerprinter, SampleRate};

fn enroll_batch(paths: &[PathBuf]) -> Result<(), Box<dyn std::error::Error>> {
    let mut wang = Wang::default();
    for path in paths {
        let samples = decode_to_mono_at(path, 8_000)?;
        let fp = wang.extract(&samples, SampleRate::HZ_8000)?;
        println!("{} → {} hashes", path.display(), fp.hashes.len());
        // your_store.insert(track_id, &fp.hashes);
    }
    Ok(())
}
```

For process-level parallelism enable the `rayon` feature and use
`audiofp::fingerprint_batch_parallel`, which fingerprints many buffers
across cores. `par_match_best` and `par_match_ranked` do the same for 1:N
matching, though for a large catalog an index is faster still. It takes every buffer up front. For
a directory of files use `fingerprint_batch_parallel_with`, which decodes each
file on the worker that fingerprints it and keeps one buffer per thread:

```rust
use std::path::PathBuf;

use audiofp::classical::Wang;
use audiofp::io::decode_to_mono_at;
use audiofp::{SampleRate, fingerprint_batch_parallel_with};

fn fingerprint_all(paths: Vec<PathBuf>) {
    let load = |path: &PathBuf| Ok((decode_to_mono_at(path, 8_000)?, SampleRate::HZ_8000));
    for (path, result) in fingerprint_batch_parallel_with(paths, Wang::default, load) {
        match result {
            Ok(fp) => println!("{} → {} hashes", path.display(), fp.hashes.len()),
            Err(e) => eprintln!("{}: {e}", path.display()),
        }
    }
}

fn main() {
    fingerprint_all(Vec::new());
}
```

To decouple parallel extraction from single-writer storage/indexing, cache each
result to a `.afp` file ([Cache files](#cache-files-afp)) and ingest the
directory serially.

#### Enrolling a directory: skip corrupt, abort on resource pressure

The batch loop above bails on the first error (`?` inside the loop) —
wrong for a 10k-file ingest where one corrupt upload must not kill the
run. Classify per-file failures instead: **skip** corrupt content,
**abort** on resource signals (the rest of the directory will hit the
same wall):

```rust
use std::path::{Path, PathBuf};

use audiofp::classical::Wang;
use audiofp::io::{DecodeLimits, decode_to_mono_at_limited};
use audiofp::{AfpError, Fingerprinter, SampleRate};

fn enroll_dir(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let limits = DecodeLimits::both(50_000_000, 8_000 * 600).strict();
    let mut wang = Wang::default();
    let (mut ok, mut skipped, mut failed) = (0usize, 0usize, 0usize);

    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    paths.sort();
    for path in &paths {
        let r: Result<(), AfpError> = (|| {
            let samples = decode_to_mono_at_limited(path, 8_000, limits)?;
            let fp = wang.extract(&samples, SampleRate::HZ_8000)?;
            println!("{} → {} hashes", path.display(), fp.hashes.len());
            // your_store.insert(track_id, &fp.hashes);
            Ok(())
        })();
        match r {
            Ok(()) => ok += 1,
            // Corrupt content: log and continue with the next file.
            Err(AfpError::Io(_)) | Err(AfpError::Deserialize(_)) => {
                eprintln!("{}: corrupt, skipping", path.display());
                skipped += 1;
            }
            // Too short / wrong shape for this fingerprinter: data issue,
            // not a crash — skip unless your catalog guarantees otherwise.
            Err(AfpError::AudioTooShort { .. }) | Err(AfpError::NonFiniteSample { .. }) => {
                eprintln!("{}: unusable audio, skipping", path.display());
                skipped += 1;
            }
            // Resource pressure or config error: abort, the rest of the
            // directory will hit the same wall.
            Err(e @ (AfpError::InputTooLarge { .. } | AfpError::Timeout { .. }
                | AfpError::Config(_))) => {
                eprintln!("{}: aborting ingest: {e}", path.display());
                failed += 1;
                break;
            }
            Err(e) => {
                eprintln!("{}: skipping: {e}", path.display());
                skipped += 1;
            }
        }
    }
    println!("enrolled={ok} skipped={skipped} failed={failed}");
    if failed > 0 {
        return Err(format!("ingest aborted after {failed} fatal error(s)").into());
    }
    Ok(())
}
```

Notes:

- `.strict()` makes per-packet decode errors fatal *for that file* so a
  half-decoded buffer never enters your index silently; the loop above
  still continues with the next file.
- `InputTooLarge` carries `{ limit, provided }` — log both when
  aborting so the operator knows which cap to raise.
- `AfpError` is `#[non_exhaustive]`: keep the trailing catch-all arm so
  future variants don't break your enroll loop on upgrade.

---

## Error Handling

All fallible APIs return `Result<T, AfpError>`; `AfpError` is
`#[non_exhaustive]` — always keep a catch-all arm:

```rust,ignore
// Reference definition (src/error.rs) — abridged.
pub enum AfpError {
    AudioTooShort { needed: usize, got: usize },
    UnsupportedSampleRate(u32),
    UnsupportedChannels(u16),
    NonFiniteSample { index: usize },   // first offending sample's index
    SampleOutOfRange { index: usize },  // |sample| > 1e16, watermark: > 1e30
    InputTooLarge { limit: usize, provided: usize },
    Config(String),
    Deserialize(String),
    Timeout { elapsed_ms: u64, limit_ms: u64 },  // std only
    Io(IoError),                                  // std only
}
```

`IoError` carries `path: Option<PathBuf>`, `kind: std::io::ErrorKind`, and
the underlying `std::io::Error` as `source`.

**PCM policy:**

- Offline `extract` and watermark `detect` **reject** NaN/Inf with
  `NonFiniteSample { index }` (first offending index).
- Streaming `push` **sanitises** non-finite samples to `0.0` — an audio
  callback must not die mid-stream.

```rust
use audiofp::classical::Wang;
use audiofp::{AfpError, Fingerprinter, SampleRate};

fn main() {
    let samples = vec![0.0_f32; 8_000];
    let mut wang = Wang::default();

    match wang.extract(&samples, SampleRate::HZ_8000) {
        Ok(fp) => println!("{} hashes", fp.hashes.len()),
        Err(AfpError::AudioTooShort { needed, got }) => {
            eprintln!("need {needed} samples ({:.1} s), got {got}",
                      needed as f32 / 8_000.0);
        }
        Err(AfpError::UnsupportedSampleRate(hz)) => {
            eprintln!("Wang needs 8 kHz, got {hz} — resample first");
        }
        Err(e) => eprintln!("unexpected: {e}"),
    }
}
```

---

## Performance Tips

1. **Reuse the fingerprinter across calls.** `Wang::new` allocates an FFT
   plan, window table, and scratch; recreating per file wastes all of it.
   Same for `Panako`, `Haitsma`, and the peak picker.

2. **Pick the algorithm for the workload.** Wang for music ID; Panako when the
   speed or the tempo may differ, or the clip is noisy; Haitsma for the smallest
   fingerprints and the lowest streaming latency.

3. **Tune `fan_out` / `peaks_per_sec` to your index.** Wang 5–10 is the
   useful range (3 for tight storage, ≥ 15 wastes index space). Halving
   `peaks_per_sec` roughly halves both hashes and recall.

4. **Never use the `linear` resampler in production** — aliasing on
   downsamples degrades fingerprint quality. `SincResampler` default
   quality is the right default.

5. **`mimalloc`** installs `mimalloc::MiMalloc` process-wide when your own
   binary doesn't pick an allocator:

   ```toml
   [dependencies]
   audiofp = { version = "0.5", features = ["mimalloc"] }
   ```

6. **The streaming hot path is incremental and allocation-free** after
   warmup: per-push CPU is proportional to the new samples only.

7. **Build with LTO.** The crate ships `lto = "fat"`, `codegen-units = 1`
   in its release profile; if you consume it as a library, set the same in
   your binary's `[profile.release]` — cross-crate inlining of the DSP
   kernels is worth ~10–15 %.

8. **Consider `target-cpu=native` for a single-machine deployment.** The
   SIMD kernels (`wide::f32x8`) compile to SSE2 by default; compiling for
   the host CPU lets them use AVX2 or AVX-512 and hardware POPCNT.
   Fingerprints are bit-identical either way (the kernels never use FMA
   and fix their reduction order — see
   [Determinism Guarantees](#determinism-guarantees)). Measure before
   adopting — the win is workload-dependent (Haitsma's bit counting benefits
   most).

   ```bash
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   ```

   The crate deliberately does **not** ship this in a `.cargo/config.toml`:
   a binary built with `target-cpu=native` can fault with an illegal
   instruction on a different CPU, so it is unsafe for portable release
   artifacts and container images that may run on heterogeneous hosts.
   Enable it only when the build host and the run host are the same
   microarchitecture.

9. **Batch index mutations.** `insert_many` reserves table capacity once
    for the whole batch; `remove_many` compacts each posting list once.
    A loop of single `insert`/`remove` pays table growth / full-map scans
    per call — fine for ones and twos, wasteful for ingests and purges.

---

## Feature Flags

Default = `[]` (no_std + alloc, no codecs):

| Feature      | Brings in                                                                    |
| ------------ | ---------------------------------------------------------------------------- |
| `std`        | `audiofp::cache` (`.afp` fingerprint files) and `IoError`; no codecs and no Symphonia. Bare `std` is a valid build, but `audiofp::io` only exists with a codec feature, so referring to it without one fails to resolve. |
| `std-mp3`    | MP3 (`symphonia/mp3`)                                                        |
| `std-aac`    | raw AAC (`symphonia/aac`)                                                    |
| `std-flac`   | FLAC (`symphonia/flac`)                                                      |
| `std-ogg`    | Ogg + Vorbis (`symphonia/ogg`, `symphonia/vorbis`)                           |
| `std-wav`    | WAV + PCM (`symphonia/wav`, `symphonia/pcm`)                                 |
| `std-mp4`    | AAC-in-MP4 / ISO-BMFF (`symphonia/isomp4`, `symphonia/aac`)                  |
| `std-aiff`   | AIFF + PCM payloads (`symphonia/aiff`, `symphonia/pcm`)                      |
| `std-mkv`    | Matroska (`symphonia/mkv`)                                                   |
| `std-adpcm`  | ADPCM (`symphonia/adpcm`)                                                    |
| `std-alac`   | ALAC in MP4/M4A (`symphonia/alac`, `symphonia/isomp4`)                       |
| `all-codecs` | every codec feature above — the pre-0.4.0 monolithic `std`                    |
| `rayon`      | parallel batch fingerprinting via `fingerprint_batch_parallel` + parallel 1:N matching via `par_match_best` / `par_match_ranked` (implies std) |
| `classical-watermark` | keyed classical watermark embed + blind detect (`audiofp::watermark::classical`); FFT + `alloc` only — does not imply `std` |
| `mimalloc`   | `mimalloc` as process-wide `#[global_allocator]` (implies `std`)             |

`all-codecs` deliberately excludes the optional subsystems (`rayon`,
`mimalloc`) — enable those explicitly.

```toml
# WAV-only decoding (typical embedded-service case):
audiofp = { version = "0.5", features = ["std-wav"] }

# Everything the pre-0.4.0 `std` feature decoded:
audiofp = { version = "0.5", features = ["all-codecs"] }

# Minimal no_std + alloc build (no io at all):
audiofp = { version = "0.5", default-features = false }

# Keyed classical watermark only (no_std + alloc):
audiofp = { version = "0.5", default-features = false, features = ["classical-watermark"] }
```

---

## no_std / Embedded

The DSP primitives, classical fingerprinters, matching, serialisation, and the
classical watermarker compile under `no_std + alloc`:

```rust
#![no_std]
extern crate alloc;

use audiofp::classical::Wang;
use audiofp::{Fingerprinter, SampleRate};

fn fingerprint_here(samples: &[f32]) -> audiofp::Result<audiofp::classical::WangFingerprint> {
    let mut wang = Wang::default();
    wang.extract(samples, SampleRate::HZ_8000)
}
```

| Module                | no_std status                                                       |
| --------------------- | ------------------------------------------------------------------- |
| `audiofp::dsp` / `classical` / `matching` / `serial` | `no_std + alloc`                                     |
| `audiofp::io`         | requires a `std-*` codec feature or `all-codecs`                    |
| `audiofp::watermark::classical` | `classical-watermark` — FFT + `alloc` only, no `std` requirement |

> **Bare metal.** No dependency of a `--no-default-features` build links
> `std`, and CI compiles the crate for `thumbv7em-none-eabihf`. You supply the
> global allocator. Nothing has been run or timed on such a board yet; a Wang
> extractor keeps about 110 KB of tables and buffers on the heap.

---

## Determinism Guarantees

- **Identical inputs → identical outputs.** Same audio, fingerprinter, and
  config produce bit-identical hashes on every call, every run, every
  supported target. No RNG, no time, no hash-order leakage anywhere in the
  extract path — including streaming under arbitrary chunking.
- **Independent of CPU, OS, and build flags.** The DSP uses only
  correctly rounded float operations in a fixed order: no fused
  multiply-add, horizontal sums in a fixed lane order, math functions from
  `libm` rather than the platform C library, and an FFT of the
  crate's own that takes the same steps on every CPU.
  Verified bit-identical on x86_64 (SSE2 baseline, `x86-64-v3` with FMA
  and AVX2, and AVX-512), aarch64, and 32-bit ARM; CI re-checks x86_64
  with and without FMA, and the hashes on aarch64, on every change. This covers the
  classical fingerprinters, the `dsp` primitives, and the `calibrated_*`
  probabilities.
- **Deterministic matching.** All matchers and indexes break ties by total
  orders (offset, `(t, f)` position, reference id) — never by hash-map
  iteration order. Repeated 1:N queries return the same winner every run.
- **Stable algorithm IDs.** `name()` returns a versioned string
  (`"wang-v1"`); a future change to hash bytes bumps the suffix.
- **Stable hash layouts.** Bit positions in `WangHash::hash`,
  `PanakoHash::hash`, Haitsma frames, and the v1 serialisation format do not
  change in a patch release. A minor release that changes one says so and gives
  the algorithm a new name, as 0.5 did for Panako and Haitsma.
- **Serialisation is self-describing** and validated on read (trailing bytes are
  ignored for forward compatibility). Wang blobs written by 0.4.x remain readable;
  a Panako or Haitsma blob of that age is an error, since its hashes could not
  match today's.

---

## License

MIT. See [LICENSE](../LICENSE).

## Examples

Runnable starters under `examples/`:

| Example            | Features | Command |
| ------------------ | -------- | ------- |
| `enroll_file`      | `std-mp3,std-flac,std-ogg,std-wav,std-mp4` | `cargo run --example enroll_file --features std-mp3,std-flac,std-ogg,std-wav,std-mp4 -- song.flac` |
| `match_two_files`  | `std-mp3,std-flac,std-ogg,std-wav,std-mp4` | `cargo run --example match_two_files --features std-mp3,std-flac,std-ogg,std-wav,std-mp4 -- a.flac b.mp3` |
| `compare_algorithms` | `std-mp3,std-flac,std-ogg,std-wav,std-mp4` | `cargo run --example compare_algorithms --features std-mp3,std-flac,std-ogg,std-wav,std-mp4 -- song.flac` |
| `stream_buffer`    | none | `cargo run --example stream_buffer` |
| `dsp_starter`      | none | `cargo run --example dsp_starter` |
| `cache_workflow`   | `rayon` | `cargo run --example cache_workflow --features rayon -- /tmp/afp-cache` |

## Links

- [Crates.io](https://crates.io/crates/audiofp)
- [Documentation](https://docs.rs/audiofp)
- [Repository](https://github.com/themankindproject/audiofp)
- [Changelog](../CHANGELOG.md)
- [ROBUSTNESS.md](ROBUSTNESS.md) — measured cross-codec/noise margins
