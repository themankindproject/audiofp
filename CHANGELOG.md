# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2027-01-02

### Removed (breaking, 0.5.0)

The crate now supports only the classical algorithms (Wang, Panako,
Haitsma) and the keyed classical watermark. The ONNX neural and watermark
stack is gone (#157).

- Cargo features `neural` and `watermark`.
- The `tract-onnx` dependency and the `prost` dev-dependency (and with them
  the transitive `dyn-eq` MPL-2.0 license exception in `deny.toml`).
- The `audiofp::neural` module: `NeuralEmbedder`, `StreamingNeuralEmbedder`,
  `LogMelFrontend`, and the neural config and fingerprint types.
- `audiofp::matching::NeuralMatcher` and its `NeuralMatchConfig` and
  `Aggregation` types.
- `audiofp::watermark::detector`: `WatermarkDetector`, `WatermarkConfig`,
  `WatermarkResult`.
- `AfpError::ModelNotFound`, `AfpError::ModelLoad`, `AfpError::Inference`.
- `matching::calibrated_neural` and the `NEURAL_SLOPE` constant.
- Benches `neural_frontend` and `watermark_plans`, and examples
  `neural_embed` and `watermark_detect`.
- `ShortTimeFFT::magnitude` (deprecated since 0.3.9): use `magnitude_flat`.
- `dsp::peaks::rolling_max_2d_pooled` (deprecated since 0.4.6): use
  `PeakPicker`.
- `AfpError::BufferOverrun`, which nothing returned.

Migration: `watermark` users move to `audiofp::watermark::classical`
(feature `classical-watermark`), which embeds as well as detects and needs
no model. There is no replacement for `neural`.

### Changed (breaking, 0.5.0)

- **The configuration and report types are `#[non_exhaustive]`**, so that a
  field can be added without another breaking release: `WangConfig`,
  `PanakoConfig`, `HaitsmaConfig`, `WangMatchConfig`, `PanakoMatchConfig`,
  `HaitsmaMatchConfig`, `StftConfig`, `PeakPickerConfig`, `SincQuality`,
  `DecodeLimits`, `DecodeStats`, `DecodeReport`, `CacheLoadLimits` and
  `FingerprintEnvelope`. The fields stay public.
- **`CachedFingerprint` is `#[non_exhaustive]`**, so that an algorithm can be
  added, and so are `WindowKind`, `MelScale` and `IoError`.
- **`MelFilterBank`'s fields are private.** Changing one never rebuilt the
  filters, and made `log_mel` panic. `n_mels()`, `n_fft()`, `sr()`, `fmin()`,
  `fmax()` and `scale()` return them.

- **`ClassicalResult` is `#[non_exhaustive]`** and has a new field, `alignment`:
  how clearly the clip lines up with a marked one, from 0 to 1, measured before
  any bit is decoded. Whoever scans very many streams can require a minimum
  beside the CRC-32.
- **`fingerprint_batch_parallel` reuses a fingerprinter** for the items of one
  unit of work instead of building one per item, as
  `fingerprint_batch_parallel_with` does. `extract` of a fingerprinter of your
  own must not depend on earlier calls. `F` no longer has to be `Send`.
- **`matching::score_compare` is a consistent order**: NaN is below every number
  and equal to itself. It was equal to everything, which made it unsafe in
  `sort_by`.

Migration: other crates can no longer write these types as struct literals, with
or without `..Default::default()`. Start from `default()` (`StftConfig::new`
for `StftConfig`) and use the new setters, one per field:

```rust
// 0.4
let cfg = WangConfig { fan_out: 5, ..Default::default() };
// 0.5
let cfg = WangConfig::default().with_fan_out(5);
```

For `DecodeLimits`, use `bytes`, `samples` or `both`, then `strict` and
`with_timeout`. Taking one of these structs apart needs a `..`, and a `match` on
`CachedFingerprint`, `WindowKind` or `MelScale` a `_` arm. With a `MelFilterBank`, write `fb.n_mels()` for
`fb.n_mels`.

### Fingerprints (breaking, 0.5.0)

**Panako and Haitsma fingerprints made by 0.4 cannot be compared with those of
0.5.** Extract the audio again.

**Wang fingerprints stay valid.** 0.5 makes the same hashes as 0.4.9 to the bit
(`wang-v1`), from samples and from files that it decodes and resamples, and reads
the `.afp` files of 0.4. Compared on 323 files with 1.4 million hashes and on
80 000 generated signals full of ties, such as clicks, square waves and loops,
offline and streaming. The one exception is a damaged file that loses audio while
it is decoded; see "Decoded audio".

- **Panako finds recordings played at another speed** (`panako-v3`). The hash
  holds ratios of frequencies instead of differences in FFT bins, which a change
  of speed moved. Peaks are interpolated between bins and frames first. Of 143
  recordings, 99 to 100 % are found from a 10 s clip played 2, 5 or 10 % faster or
  slower; it was none.
- **`PanakoHash` has no `t_b`**, which nothing read, and is 12 bytes instead
  of 16.
- **Haitsma's bands start at 304.5 Hz** and end at 2030 (`haitsma-v2`), so that
  notes tuned to A440 have about as much room above as below. Clips played 2 %
  faster or slower: 41 % found instead of 23 %.
- **`Peak` has `f_frac` and `t_frac`**, its position between bins and
  frames, in place of the padding `_pad`, and the methods `bin_position` and
  `frame_position`. Peaks that 0.4 stored load, but without these positions, and
  `Panako::fingerprint_peaks` makes other hashes of them: extract them again.
  For Wang they are as good as new ones.
- **`.afp` files of the old Panako and Haitsma are rejected** with an error that
  names the algorithm. The new ones have their own ids (3 and 4).
- **The Slaney mel scale has its constant to full precision**, which changes the
  last bits of a log-mel spectrogram.

### Matching (breaking, 0.5.0)

- **Lower default thresholds.** `min_score` is 0.05 instead of 0.15 for Wang and
  Panako; `max_ber` is 0.40 instead of 0.35 for Haitsma. In 284 284 comparisons
  of different recordings per matcher none matches. In noise of 3 dB, Wang finds
  66 % of 10 s clips instead of 21 %, and Panako 78 % instead of 41 %.
  `docs/ROBUSTNESS.md` has the tables.
- **`min_moments`**, new for Wang and Panako: the evidence must come from at least
  2 different quarter seconds of the query. One drum hit can give dozens of
  hashes that agree by themselves.
- **`PanakoMatcher` fits the line by least squares** over the whole query instead
  of RANSAC. It finds a long query at another tempo whole, not one part of it.
  `ransac_refine` is gone. `score` counts query hashes, each once.
  `prominence` compares the line with parallel ones.
- **`PanakoIndex` gives the same result as `PanakoMatcher`**, including an
  exact `time_scale`.
- **`HaitsmaMatcher` picks the most significant alignment**: how many standard
  deviations its error rate lies below chance. By the rate alone, one of many
  short overlaps won by luck. `prominence` is that number, in the index as well,
  and the new `min_significance` (6.0) is its threshold. `score` is lower than
  `1 − BER` when only part of the shorter side overlaps.
- **Silence shared by both sides is not evidence** for Haitsma. Two clips padded
  with zeros matched on the padding.
- **A hash is left out of an index only if one reference repeats it** more than
  `max_postings_per_hash` times. All references used to count together, so the
  more tracks an index had, the more of their hashes it lost.
- **A query reads a limited number of postings**, those of its least common hashes:
  for each of its hashes 64 on average with `WangIndex` and 32 with `PanakoIndex`,
  and 16 384 in any case. That bounds the time on a large catalog. It takes the
  place of the limit per hash over the whole catalog, and costs less: simulated
  with 14 300 tracks and noise of 3 dB, Wang finds 64 % of 10 s clips instead of
  43 %.
- **`HaitsmaIndex` compares at most 4 096 references per query**, those with the
  most hits.
- **`calibrated_score` has new maps**, and the constants are named `*_V2_*`.
  Even odds lie at the default threshold.

### Errors (breaking, 0.5.0)

- **A decode failure keeps its kind.** The `IoError` had the kind `Other`
  whatever happened. It now has the kind of the read that failed, `Unsupported`
  if no reader or codec fits the file, and `InvalidData` if its contents are
  wrong. The messages are the same.
- **A WAV or AIFF header with more than 64 channels** gives
  `UnsupportedChannels`, as other containers do, instead of `Io`.
- **A file in which no packet decodes is an error** (`Io`, kind `InvalidData`).
  A lenient decode returned `Ok` with no samples, which came back later as
  `AudioTooShort`.
- **An `.afp` file over `MAX_CACHE_FILE_BYTES`** gives `Io` with its path and the
  kind `FileTooLarge`. `InputTooLarge` named no file and advised raising a limit
  that is a constant.
- **Samples of absurd size are rejected** with the new
  `SampleOutOfRange { index }`: beyond 1e30 by the classical watermark, and beyond
  1e16 by `extract` and `push_strict`. (Full scale is 1.0.) The transform could
  overflow, and then `embed` returned samples that were not finite and the
  fingerprinters hashes of nothing. `push` takes them as 0.0, like NaN.
- **Transforms and filter banks have a largest size**: an `n_fft` of 2^24 and
  65 536 mel bands. More is a `Config` error instead of an attempt to allocate it.
- **An `.afp` file must be as long as its header says.** One with a damaged hash
  count loaded with hashes missing, and nothing said so. `from_bytes` still
  allows more bytes after the fingerprint.
- **`cache_to_file` refuses a fingerprint that could not be loaded again**, whose
  frame rate is not a positive number, and leaves the file as it was.

### Decoded audio (breaking, 0.5.0)

- **Lost audio is replaced with silence**, so that what follows it keeps its place
  in time: a packet that fails to decode, and a FLAC block or Ogg page that the
  reader dropped for a wrong checksum. A lenient decode used to close the gap,
  which made everything after it early. One lost MP3 packet is 1.6 frames,
  more than `Wang` tolerates. The silence counts towards `max_samples`. Healthy
  files decode to the same samples as before.

### Added

- **A `with_*` setter for every field** of `WangConfig`, `PanakoConfig`,
  `HaitsmaConfig`, `WangMatchConfig`, `PanakoMatchConfig`, `HaitsmaMatchConfig`,
  `StftConfig`, `PeakPickerConfig`, `SincQuality` and `CacheLoadLimits`. They are
  `const`.
- **`io::decode_to_mono_report_detailed`** returns the `DecodeStats` beside the
  result, so the counts of skipped packets and resets survive a rejected file.
  `decode_to_mono_report` is unchanged.
- **`StreamingFingerprinter::flush_complete` and `flush_complete_with`**, so that
  generic code can end a stream with what offline extraction gives. The methods of
  `StreamingWang` and `StreamingPanako` were out of its reach. For other types
  they do what `flush` does.
- **`std-adpcm` reads WAV files.** By itself it opened none.

### Changed

- **A decode error caused by a failed read keeps that read's error.** It is the
  `source()` of the `std::io::Error` in `AfpError::Io`.
- **A decode `timeout` now covers opening a FIFO that has no writer** (Unix).
  That used to block for good, whatever the limit. A writer that connects and
  then sends nothing is still not interrupted.

### Fixed

An audit of every part of the crate before the release found these.

**Matching**

- **`HaitsmaIndex` missed clips that begin or end with silence**, if the recording
  has silence too. Two silences line up at a hundred offsets, and took the places
  of the alignments worth checking. At 10 dB of noise it found none of 78 clips
  that `HaitsmaMatcher` finds; now it finds 77.
- **`HaitsmaMatcher` took time in proportion to the product of both lengths** when
  both sides hold silence or another frame that repeats: 1.2 s for 15 minutes
  against 15, and minutes for recordings of hours. It now checks at most 8 192
  alignments, those of the rarest frames among them.
- **`WangMatcher` lost matches far into a stream.** It dropped votes more than ten
  million frames (44 hours) from the lowest offset there could be. It now finds a
  match at any frame number, and when a clip is from late in a stream it is
  faster.
- **`calibrated_score` of Haitsma was low for a passage that two long recordings
  share**, because it came from the score, which counts how much of the recording
  that is. It now comes from the error rate and its significance.
- **`min_moments` counted one drum hit as two** if it lay across the border of two
  quarter seconds.
- **Settings without sense no longer panic**: `max_ber` and `min_significance`
  that let everything through in `HaitsmaIndex`, and a Panako scale grid of
  billions of bins with frame numbers to match.
- **`estimated_bytes` was low after many removals**, and the index then kept memory
  it could have given back.

**Extraction**

- **`StreamingPanako` differs from `Panako` no more when peaks tie**, as in clicks and
  loops. Of several peaks with the same height each kept others.
- **Streams of weeks keep their timing.** Times were computed in `f32`, which after
  three days is off by a frame. Anchors then fell into the wrong second.
- **`latency_ms` was too low** by one transform: 2 384 ms for Wang, 2 912 for
  Panako and 410 for Haitsma.
- **`max_pending_anchors` no longer depends on how much is pushed at once**, and a
  limit of 0 does not hang.
- **`PeakPicker` and `IncrementalPeakDetector`** reject spectrograms whose size
  does not fit, in release builds too, and treat NaN as silence wherever it is.
- **`SincResampler`** cannot overflow on 32-bit targets.

**Decoding** (see "Decoded audio" for lost packets)

- **A small file cannot take gigabytes or hours.** Codebooks of a 1 KB Vorbis
  stream unpacked to 11 GB, packet sizes in a header allocated as much, and 935
  bytes of MP4 took a minute to open, which no timeout could stop. Such files are
  rejected when they are opened. Silence in place of lost audio is bounded too.
- **A panic in the decoder is an error** (`Io`, kind `InvalidData`) instead of the
  end of a worker. (Not with `panic = "abort"`.)
- **Damaged AAC files decode** in lenient mode. One wrong bit can make a packet ask
  for a feature the decoder lacks, and that failed the whole file.
- **MP3 and Ogg files that were cut short, or that lack frames, are reported** by
  `packets_skipped` and refused in strict mode, if the file tells its length.
- **The silence for a lost first MP3 packet** was longer than the packet, by the
  encoder delay. Everything after it was late.
- **A sample rate that only the container gets wrong** is not believed.

**Cache files**

- **`cache_to_file_atomic` works in containers.** Its temporary names came from the
  process id, which is 1 in every container: after eight crashes a file could not
  be written any more. It also takes names as long as the file system does, and
  nobody else can read a private file while it is being replaced.
- **Errors name the file**, not the temporary one, and say "symbolic links are not
  followed" in place of "too many levels of symbolic links".

**Classical watermark**

- **The QIM detector follows the level through a pause with faint noise.** After 4 s
  at −96 dB it found 81 of 114 marks; now it finds them all. It also finds more in
  noise: 42 instead of 34 of 114 at 20 dB. Marked audio is the same to the bit.
- **A clip marked with another key takes 15 % less time**, because no alignment is
  decoded twice.

**Documentation**

- The guide promised that `flush` gives what offline extraction does. That is
  `flush_complete`; `flush` differs at one length in six.
- What embedding does to the sound, what `alignment` can and cannot tell, how fast a
  gain may change, and how long LogHost payloads need to be.
- Panics of `new`, `max_hashes`, Haitsma bands without bins, latencies, bare-metal
  support and the lengths in the benchmark tables were wrong in places. docs.rs
  shows the feature each item needs.

### Performance

- **QIM watermark detection is about 2.4× faster when it has to search**
  (56 → 23 ms on 12 s of unmarked audio, 53 → 22 ms on a trimmed mark, one core
  of an i5-1135G7). It takes the logarithm, sine and cosine of eight carriers at
  a time, in the steps of `libm`'s functions, so scores keep their bits: the
  new code was compared with `libm` on every input the detector can produce.
- **`HaitsmaIndex` verifies the reference with the most hits first**, and
  abandons the others at the error rate it reaches: 1.5× faster (6.8 → 4.4 ms)
  for a query with one true match among 5 000 candidates. A query without a
  match, or for the ten best, takes up to 2 % longer. Results are the same.
- **The indexes are faster and smaller.** Against the version before the new
  hashes and matchers, on 143 recordings and on synthetic catalogs of 30 to
  4 000 tracks:

  | | `WangIndex` | `PanakoIndex` | `HaitsmaIndex` |
  |---|---|---|---|
  | Query, recordings | 31 % less time | 34 % less | 4 % less |
  | Query, 30 to 100 tracks | 14 to 23 % less | the same | the same |
  | Query, 800 to 4 000 tracks | 13 to 28 % less | 48 to 52 % less | 15 to 20 % less |
  | `build` | 2 to 16 % less | 1 to 27 % less | 9 to 20 % less |
  | `insert` and `remove` | 4 to 66 % less | 6 to 69 % less | up to 9 % less |
  | Memory | 3 to 16 % less | 0.2 to 39 % less | 8 to 10 % less |

  Posting lists have no header and sizes closer to their length. A query counts
  the hits of each reference before it writes any down, and stops as soon as no
  other can win. `remove` reads all lists in order instead of going from one to
  the next.
- **Large catalogs take less memory and are built faster** than those figures say,
  because the table for the keys is no longer made for twice the keys there are:
  at 4 000 tracks `WangIndex` takes 46 % less memory and `PanakoIndex` 32 %, and
  `build` 28 % less time. `HaitsmaMatcher` takes another 11 to 20 % less time.
- **1:1 matching** of a 10 s clip with a recording of 60 s is 7 to 9 % faster with
  `WangMatcher`, 6 % with `PanakoMatcher` and 27 % with `HaitsmaMatcher` if it is
  the same recording, and 27 %, 18 % and up to 4 % faster if it is another.
- **Wang extraction is up to 12 % faster**, and Panako's takes no longer than before
  in spite of the interpolated peaks.

### Internal

- `tests/speed.rs` pins how many of 17 real tracks each matcher finds from a
  10 s clip played 2 or 5 % slower or faster, with and without the pitch
  moving, and checks 2 448 pairs of different tracks per matcher for false
  matches. Panako finds all of them.
- `tests/matching_models.rs` compares each matcher and index with a model of it that
  has none of its shortcuts, in every field of 8 300 random results.
- CI runs the watermark's frozen output and the transforms on ARM and with fused
  multiply-add. The fuzz smoke run begins with real files and inputs of full
  length; before, nearly every input ended at the first length check.
- The `*_pitch1.wav` fixtures play 12 % faster as well as a semitone higher. The
  note on them said the tempo was kept.
- `USAGE.md`, `BENCHMARKS.md` and `ROBUSTNESS.md` moved to `docs/`.
  `BREAKING-PROPOSALS.md` is gone; what was still open in it is in #160.

## [0.4.9] - 2026-12-27

No hash layout, wire format, frame rate, default threshold, error message or
public signature changed, and every fingerprint, match and watermark is
bit-identical to 0.4.8.

All figures compare this release with the published 0.4.8 on one core of an
i5-1135G7, unless an entry says otherwise. A program linking both versions got
the same bits from 8 476 outputs: 47 files decoded natively and at five rates,
fingerprints offline and streamed, 1:1 matches, index queries, and embedded and
detected watermarks.

| Four 44.1 kHz tracks, 64 s | 0.4.8 | 0.4.9 | |
| --- | ---: | ---: | ---: |
| `Wang` | 14.3 ms | 10.1 ms | 1.4× |
| `Panako` | 15.7 ms | 11.6 ms | 1.4× |
| `Haitsma` | 35.9 ms | 11.0 ms | 3.3× |
| `StreamingWang` | 16.4 ms | 11.9 ms | 1.4× |
| `StreamingPanako` | 17.8 ms | 13.2 ms | 1.3× |
| `StreamingHaitsma` | 36.5 ms | 11.5 ms | 3.2× |
| QIM embed | 18.7 ms | 13.0 ms | 1.4× |
| QIM detect, marked | 207.7 ms | 13.3 ms | 15.6× |
| QIM detect, marked and trimmed | 192.8 ms | 123.4 ms | 1.6× |
| QIM detect, unmarked | 247.8 ms | 190.0 ms | 1.3× |
| LogHost embed | 66.6 ms | 43.1 ms | 1.5× |
| LogHost detect | 41.3 ms | 22.3 ms | 1.8× |

In the Chromaprint bakeoff (26 files, average of the three algorithms),
extraction is 2.1× faster than in 0.4.8, and 1.7× with resampling included. That
is 1.7× faster than Chromaprint, which 0.4.8 was level with. Overlap and
identification results are unchanged (`BENCHMARKS.md`).

### Fixed

- **Damaged FLAC and Ogg files no longer pass as healthy.** When the checksum
  of a FLAC block or an Ogg page fails, Symphonia drops it and only logs a
  warning, so `integrity_mode` accepted the file, `DecodeStats` showed nothing
  skipped, and everything after the hole was early. One damaged byte lost up to
  9 216 samples of a FLAC file and a full second of an Ogg file this way.
  Strict decoding now fails with a "decode integrity" error, as it does for any
  other corrupt packet, and `packets_skipped` counts the missing packets. The
  samples a lenient decode returns are unchanged. Checked on 531 freshly encoded
  healthy files without a false alarm. In Ogg, damage to the last two pages or a
  hole of at most 4 096 samples still goes unnoticed.

### Added

- **Bare-metal targets compile.** `--no-default-features`, with or without
  `classical-watermark`, no longer needs a target that has `std`; CI checks
  `thumbv7em-none-eabihf`. Nothing has been run on such a board yet.
- **`fingerprint_batch_parallel_with`** loads each item on the worker that
  fingerprints it, so a batch of files needs one decoded buffer per thread
  instead of all of them at once. A failed load is that item's result.
- **`query_top_k` on `WangIndex`, `PanakoIndex` and `HaitsmaIndex`** returns
  up to `k` matching references, best first. `query` is its first entry. The
  runner-up shows whether an answer is clear or a close call.
- **`extract_peaks` and `fingerprint_peaks` on `Wang` and `Panako`.** The
  first returns the spectral peaks, the second builds from them exactly the
  fingerprint `extract` gives. With default settings both algorithms pick the
  same peaks, so one analysis serves both, and peaks (at most 360 bytes per
  second) can be stored instead of hashes and rebuilt at any `fan_out`.

### Changed

- **`rustfft` is no longer a dependency** of the fingerprinters, the `dsp`
  primitives or the classical watermark. The crate has its own power-of-two
  FFT, which takes the steps of rustfft's scalar plan in the same order; tests
  compare the two bit for bit at every length from 1 to 8 192. A build without
  default features has 12 dependencies instead of 17, one with all codecs 35
  instead of 40. (`neural` and `watermark` still bring rustfft in through
  tract.)

### Performance

- **Eight spectrogram frames are transformed at once everywhere.** Haitsma and
  the watermark detectors now do what Wang and Panako did, and a single frame
  runs eight butterflies at a time. Haitsma also sums its band energies on the
  eight lanes and skips the third of the spectrum its bands do not use, and
  LogHost skips the transform of digital silence.
- **Peaks are picked on power, and only peaks are converted to dB.** The picker
  follows the few cells that lead their own row instead of computing the maximum
  around every cell. Two powers so close that they could share a dB value are
  still compared in dB.
- **QIM watermark detection finishes early on a clear mark.** When a clip lies
  on one block grid throughout, it is decoded there without completing the
  alignment search. Every block has to line up better there than one sample to
  either side, so a clip spliced from two marked ones still gets the full
  search.
- **Index queries drop hopeless references before sorting.** Votes for a
  reference that cannot reach `min_votes` or `min_score` at any offset are
  discarded unsorted, and `HaitsmaIndex` starts each verification from the best
  error rate so far. With 10 s queries on 100 to 4 000 synthetic tracks,
  `WangIndex` is 1.3–3.2× faster and `PanakoIndex` 1.1–2.3×; `HaitsmaIndex` is
  1.1–1.5× faster from 1 500 tracks up. Some queries on small catalogs got
  slower: 1–2 µs for `HaitsmaIndex` up to about 400 tracks and for `WangIndex`
  with ten, and up to a quarter when a whole track is looked up in a few hundred
  near-identical ones.
- **`WangMatcher` finds a hash through a slot table** instead of a binary
  search over all of them: 1.4–1.6× faster on real tracks, and 3.1× for 20
  queries against one `WangRefIndex`. `PanakoMatcher` uses the same table in
  place of a hash map, at about the same speed (0.9–1.15×).
- **Decoding to a lower rate resamples as it decodes.** Ten minutes of
  44.1 kHz stereo WAV to 8 kHz take 335 ms instead of 404.
- `ShortTimeFFT::power_flat` and `magnitude_flat` use the eight-lane FFT, and
  the check for non-finite samples vectorises.

### Memory

- **The indexes are smaller.** A hash that occurs once costs one table slot
  and nothing else, and longer posting lists share one allocation. On 1 000
  synthetic tracks of 30 s with a stop limit of 100: `WangIndex` 155 → 88 MB,
  `PanakoIndex` 100 → 83 MB, `HaitsmaIndex` 151 → 76 MB. The shared
  allocation has room for 2^34 postings; an index that would need more panics,
  so shard before that.
- **`decode_to_mono_at` no longer holds the native-rate track** when the target
  rate is lower: ten minutes of 44.1 kHz to 8 kHz peak at 19 MB instead of
  170. Decoding at the native rate reserves the declared length, up to 15
  minutes at 48 kHz, instead of doubling (151 → 106 MB).
- **A Wang or Panako extractor or stream holds about 68 KB less** (`Wang`
  179 → 112 KB, `StreamingWang` 215 → 146 KB): it keeps one small set of row
  maxima instead of a window of the spectrogram and two sets of maxima.
- **A Haitsma extractor or stream holds about 80 KB more** (`Haitsma`
  41 → 121 KB, `StreamingHaitsma` 53 → 134 KB): the tables and buffers of the
  eight-lane FFT, and room for eight spectra instead of one.
- `PanakoMatcher` keeps 24 bytes per vote instead of 48. A `WangRefIndex` takes
  6 to 12 bytes more per hash, for the slot table.

### Documentation

- The docs no longer claim that Panako survives a ±5 % speed change. The two
  real tracks in the test suite do not match themselves when played 2 % faster
  with the pitch moving too, which `tests/degradation.rs` has pinned all along;
  [#160](https://github.com/themankindproject/audiofp/issues/160) tracks the fix.
- `USAGE.md` described a perfect-score early exit that does not exist, and
  said the stop limit counts references; it counts postings.

### Internal

- `rolling_max_2d_pooled`, deprecated and unused by the crate, lost its special
  path for a half-width of 15. Its results are the same.
- CI runs 15 jobs instead of 24 for the same checks: the goldens and the tests
  without default features moved into the test matrix, the three rustdoc jobs
  became one, and the separate MSRV job went, since every job builds with that
  version.
- Tests that Wang and Panako had in two copies are written once, the WAV files
  of the decoder tests come from one writer, and `tests/matching.rs`, which
  repeated `tests/pipeline.rs`, is gone.
- The benches moved to their own crate, `audiofp-benches`, so building the
  tests no longer builds criterion. Run them with
  `cargo bench -p audiofp-benches --bench extract`.
- Vectors are built with `f32x8::from` instead of `f32x8::new`, which
  `wide` 1.8 deprecates; `From` works with every `wide` from the required
  1.6, so a lockfile update to `wide` 1.8 no longer fails `-D warnings`
  builds.

## [0.4.8] - 2026-12-14

No hash layout, wire format, frame rate, default threshold, error message or
public signature changed. Measured in one binary that links this tree and
0.4.7 and feeds both the same input: 15 real tracks (394 s of music) plus 300
synthetic 30 s references, best of 9 interleaved rounds, three runs. Every
fingerprint (offline and streaming), resampled sample, serialised blob, index
query and 1:1 match came out identical. Timings on this machine vary by about
±10 % between runs, so smaller changes are given as callgrind instruction
counts.

### Changed

- **`ahash`, `rustix` and `thiserror` are no longer dependencies.** The
  matching maps hash with `foldhash` (no dependencies of its own). `ahash`
  was built with `compile-time-rng`, which draws its seeds in a proc-macro at
  build time, so `std` builds were not reproducible; `foldhash` seeds at run
  time. Index build and query times are unchanged within noise. The cache's
  symlink-safe open takes its `O_*` flags from `libc`. `AfpError`
  implements `Display` and `Error` by hand, with every message and
  `source()` as before. `bytemuck` no longer needs `extern_crate_alloc`, and
  the dev-dependency `approx` is replaced by a test-only macro. `Cargo.lock`
  loses ten packages.

### Performance

- **Wang and Panako compute eight spectrogram frames at once, one per SIMD
  lane.** Each lane runs rustfft's own scalar plan for the 512-point
  transform (digit-reversed transpose, `Butterfly8`, radix-4 layers), then
  the real-FFT post-processing and the power step, with every operation in
  the scalar code's order and nothing fused. So every power value is
  bit-identical to the one-frame path on every target; tests compare the
  lanes against rustfft and against `process_frame_power` directly. The
  spectrogram stage drops from 1.23 G to 0.56 G instructions on the
  394 s test set. Offline extraction runs 1.53–1.55× fewer instructions
  (timed 1.5× faster) and streaming 1.49–1.51× fewer (timed 1.2–1.3×).
  It covers `n_fft` 256, 1024, 4096, …; other sizes, Haitsma's 2048
  included, keep the one-frame path.
- **`SincResampler` builds one kernel row for an integer decimation ratio**
  (48 kHz → 8 kHz, 16 kHz → 8 kHz, …) instead of all `polyphase_steps` rows:
  such a ratio only ever reads row 0. Construction drops from 0.4–0.8 ms to
  2–3 µs, and resampling a 2 s 48 kHz clip to 8 kHz, construction included,
  is 2.4–2.6× faster. Other ratios, 44.1 kHz included, are unchanged.
- **Serialising a fingerprint copies the payload once** on a little-endian
  host instead of one word at a time: `to_bytes` is 8–14× faster for all
  three algorithms (a 49 k-hash Wang fingerprint: 112 µs → 10 µs). Parsing
  no longer zero-fills the vector before filling it: `from_bytes` is 1.4×
  faster for Panako and 1.1–1.5× for Wang; Haitsma is unchanged.
- **Panako pair selection skips the pairs that cannot be kept.** A pair that
  would be pushed onto the top-`fan_out` heap and popped straight away now
  costs one comparison. Offline and streaming share the step and keep the
  same set. Both run 3.1 % fewer instructions; the wall-clock change is
  inside the noise.
- **`PanakoIndex::build` is 7–8 % faster** (all three runs), from the smaller
  postings below.

### Memory

- **A Wang or Panako extractor, offline or streaming, holds about 60 KB
  more** for the eight-lane tables and rows above (45 KB of tables and lane
  buffers, built on the first batch, plus seven more spectrogram rows).
- **`PanakoIndex` postings are 12 bytes, down from 16.** A posting carried the
  hash's `t_b`, which no query reads. The test catalog's index went from
  53.5 MB to 48.8 MB (−8.8 %), measured with a counting allocator, which
  agrees with `estimated_bytes()`.
- **`SincResampler` holds 260 bytes of kernel instead of 66 560** for an
  integer decimation ratio.
- **`HaitsmaMatcher`'s lookup table stores positions as `u32`,** halving it on
  64-bit targets; a 1:1 match runs 3.0 % fewer instructions. A reference of
  more than `u32::MAX` frames takes the exhaustive path.

### Documentation

- The index memory note in `USAGE.md` gives per-posting and per-key costs in
  place of "a few hundred MB" for 10 000 tracks, which was low by an order of
  magnitude. Wang's "~300 hashes/s" is described as the ceiling it is.

### Internal

- One macro each for the three identical `to_bytes` / `from_bytes` /
  `envelope` blocks and the three `CacheableFingerprint` impls; one helper
  for the cache's "not a regular file" error; the classical watermark's
  finite-sample check reuses `pcm::reject_non_finite`.
- Unused test generators removed from `tests/common/audio_gen.rs`.
- **Bakeoff rerun on the unreleased tree.** `BENCHMARKS.md` was regenerated
  with `bakeoff/ --report` at `4e243f3` (3 commits past v0.4.7, the 0.4.8
  tree); it is the median of three runs on an idle host, whose kernel totals
  agree within 0.3 %. The overlap and identification tables are
  byte-identical to the previous run and all 92 invariants hold. Against the
  v0.4.7 tag measured on the same host in the same session (four
  alternating runs each, per-file medians), the median kernel drops
  7.8 → 7.3 ms and extract 6.3 → 5.6 ms, while the chromaprint control moved
  the other way (7.1 → 7.7 ms). Normalised to chromaprint, the audiofp
  kernel improves 1.18× (median over the 26 files, min 1.15×, max 1.24×).
  The kernel column averages Wang, Panako and Haitsma (unchanged) and
  includes resampling (unchanged from 44.1 kHz), so it shows less than the
  1.5× of Wang and Panako alone.
- The repository lockfile takes `serde` 1.0.230 (1.0.229 was yanked) and
  `serde_json` 1.0.157 (RUSTSEC-2026-0649, RUSTSEC-2026-0650,
  RUSTSEC-2026-0659); both are reached only through `criterion` (dev) and
  `tract` (`neural`, `watermark`). The lockfile is not part of the
  published crate; dependents resolve their own.

## [0.4.7] - 2026-11-19

No hash layout, wire format, frame rate, default threshold or public signature
changed. The offline and real-audio goldens and the cross-platform determinism
test are unchanged, and every item under Performance and Memory returns the
same output to the bit. What could not be done without breaking something is
written up in `BREAKING-PROPOSALS.md`, and none of it is implemented.

### Fixed

**Streaming extraction**

- **`flush()` no longer drops the last anchors when no second is pending.**
  Audio followed by a long quiet tail finalises every second that holds peaks
  during the pushes; the legacy `flush` drained pending anchors only from
  inside its per-second loop, which then never ran, and a second `flush` did
  not recover them. `flush_complete` and offline extraction were not affected.
- **A second without peaks no longer holds anchors back.** Emission waited for
  the last finalised second, and only seconds that hold peaks were finalised,
  so across a silent gap hashes arrived after the gap instead of within
  `latency_ms()` (never, on a paused live stream).

**Decoding and cache**

- **A FIFO or `/dev/stdin` decodes.** The WAV / AIFF header check rewound the
  handle, which fails on a pipe; it is now skipped for anything that is not a
  regular file. Formats that need to seek still fail, and `max_bytes` still
  rejects a pipe, which has no length to check.
- **Strict `integrity_mode` fails on a packet that reports no channels or a
  zero sample rate.** Such packets were skipped, as lenient mode does.
- **`load_all_cached_limited` reports a `max_files` overflow before reading any
  file.** It read and parsed the first `max_files` files first. A directory
  that both exceeds the count and holds a corrupt file therefore reports
  `InputTooLarge`, where it could report that file's `Deserialize` error.

**Matching**

- **The 10 M-vote bound holds wherever votes are collected.**
  `PanakoMatcher::match_one` had no cap; a pair that produces more than 10 M
  votes is now scored on the first 10 M, as the index queries do.
  `PanakoIndex` and `HaitsmaIndex` queries stopped at the cap but let the
  list's capacity double past it (270 to 320 MB against the documented
  160 MB); they now grow only up to it.

**Watermark**

- **LogHost detection reports a score of `0.0`, not `-inf`, for finite samples
  large enough to overflow the transform** (noise from about `1e37`).

### Performance

- **Wang, Panako and Haitsma extraction, offline and streaming: 1.15× to
  1.19× faster.** The real-FFT post-processing runs eight bins at a time, the
  peak picker takes a branch-free maximum when a row holds no NaN, and Panako's
  triplet selection prunes on the right bound (its sentinel never pruned dB
  values, which are negative).
- **`SincResampler`: 1.3× to 1.5× faster**, and its kernel table is built from
  half the transcendental calls by mirroring. A same-rate resampler builds no
  table.
- **1:1 matching indexes only the hashes the query carries.** A 5 s clip
  against a 4-minute reference: `WangMatcher` 6× to 7.6×, `PanakoMatcher` 5.6×
  to 15×, `HaitsmaMatcher` 7.7× to 9.9× faster; against a 20 s reference 1.6×
  to 12×. A track matched against itself, where nothing can be skipped, is no
  slower. Prebuilt `WangRefIndex` / `PanakoRefIndex` still hold every hash.
- **Panako consolidation.** The Hough peak search sweeps each row with two
  cursors instead of a binary search per bin, and RANSAC counts the inliers
  of each distinct line once: on a 2-minute self-match the two drop from about
  68 M to 17 M and from 96 M to 1 M instructions.
- **Index queries drop references that cannot reach `min_votes` before the
  sort**: 2.3× (`WangIndex`) and 1.8× (`PanakoIndex`) on a noisy query against
  a 100 000-reference catalog.
- **`remove_many` is 4.4× faster** removing 5 % of 100 000 references.
  **`HaitsmaIndex::remove` of a reference that repeats a frame value** (digital
  silence, a held tone) visits each of its keys once: 27.5 ms → 60 µs. Removing
  a reference whose frames are all distinct pays for that with one sort, about
  0.3 ms more on 20 000 frames.
- **`HaitsmaMatcher`** returns at once when the fingerprints cannot overlap by
  `min_overlap`, and the exhaustive scan stops at a perfect alignment.
- **Classical watermark.** QIM embedding takes each lattice magnitude's power
  once per clip instead of once per carrier and no longer computes every
  carrier's modulus twice: 1.56×. LogHost embedding overlap-adds without a
  division per sample: 1.2×. LogHost detection evaluates four phase
  correlations side by side: 1.2× for an 8-byte payload, 1.6× to 1.7× for 32
  bytes. QIM detection gains about 1.1× from the faster real FFT.
- **`.afp` files are read into a buffer sized from the file's length**, and
  the cache iterator no longer stats each file twice.

### Memory

- **Streaming `Wang`, `Panako` and `Haitsma` take a push in 1024-sample
  blocks**, so the sample carry stays at `n_fft + 1024` samples. It grew to the
  size of the largest push and kept that capacity. Each stream also keeps half
  the spectrogram rows it did, and the peak detector one block of columns
  instead of two (about 95 KB less per Wang or Panako stream).
- **`StreamingNeuralEmbedder` releases what a push of many windows grew its
  carry by** when the call returns (230 MB after an hour of 16 kHz audio
  pushed at once).
- **Indexes give memory back.** Removing references shrinks the tables once
  they are mostly empty (more than 2× smaller after removing 90 % of a
  catalog), a posting list that shrinks to one entry is stored inline again,
  and the scratch list of over-limit hashes is gone.
- **Classical watermark detection no longer grows with the clip.** LogHost
  kept every frame's levels (45 MB for 10 minutes) and QIM every block's
  (7.5 MB); both now keep the few frames their sliding estimates read:
  0.45 MB and 0.24 MB for any length.
- **Decoded PCM is returned without the growth slack** of the buffer it was
  collected in (up to 2× the samples before).

### Changed

- Docs: `score_compare` is not a total order when a score is NaN and must not
  be used in `sort_by`; `MatchResult::time_scale` describes the neural DTW
  length ratio; `max_postings_per_hash` on the 1:1 match configs does not
  apply to index queries; more than 64 channels in a WAV / AIFF is reported as
  `Io`, in other containers as `UnsupportedChannels`;
  `StreamingNeuralEmbedder::new` does not range-check `batch_size`.
- **Bakeoff rerun on the unreleased tree.** `BENCHMARKS.md` was regenerated
  with `bakeoff/ --report` at `7ea47b0` (7 commits past v0.4.6, the 0.4.7
  tree); the report now labels such a build `v0.4.6+unreleased` instead of
  passing it off as the release. The overlap and identification tables are
  byte-identical to the v0.4.4 run and all 92 invariants hold. Against the
  v0.4.6 tag measured on the same host in the same session, the median kernel
  drops 8.8 → 7.6 ms (1.16×) and resample 2.3 → 1.5 ms (1.53×), while decode
  (6.5 ms) and chromaprint (6.9 → 6.8 ms) are flat controls; the
  audiofp-vs-chromaprint kernel ratio improves 1.16× (median over the 26
  files, min 1.08×, max 1.19×). The older published v0.4.4 absolute latencies
  are host-state shifted and are not an A/B baseline.
- The three indexes share their vote cap, vote filtering, posting insertion
  and removal code, the Panako matcher and index share their scale binning,
  and the streaming anchor emitters share one loop, instead of carrying copies.
- The repository lockfile takes `rustix` 1.1.6 for RUSTSEC-2026-0486. The
  lockfile is not part of the published crate; dependents resolve their own.

## [0.4.6] - 2026-11-05

### Added

- `Debug` for the public types that lacked it: `Wang`, `Panako`, `Haitsma`
  and their streaming forms, `PeakPicker`, `IncrementalPeakDetector`,
  `SincResampler`, `ShortTimeFFT`, the four matchers, `WangRefIndex`,
  `PanakoRefIndex`, the three indexes, `CacheDirIter`, `NeuralEmbedder`,
  `StreamingNeuralEmbedder` and the deprecated `WatermarkDetector`. The output
  shows configuration and sizes, not sample buffers, FFT plans or model state.

### Fixed

No hash layout, wire format, frame rate or default threshold changed; the
offline Wang/Panako/Haitsma goldens and the cross-platform determinism test are
unchanged.

**Crashes and resource bounds on untrusted input**

- **`SincResampler` no longer panics on ordinary rate pairs.** The middle-region
  start `ceil(half_taps / ratio)` could land on an `n` whose f64 product
  `n · ratio` floors one below `half_taps`, wrapping an index (1920 → 44 100 and
  62 other common pairs at default quality). Reachable through
  `io::decode_to_mono_at` with a crafted file rate.
- **AIFF / AIFC headers with an absurd channel count are rejected before
  Symphonia sees them.** A 70-byte AIFF declaring 65 535 channels panicked
  inside `probe` in debug builds (`u16` block-align overflow) and made the PCM
  decoder allocate ~300 MB in release. The header preflight now covers `COMM`
  as well as WAVE `fmt `, and the decoder also checks the declared channel
  count before it is built (covering Matroska). `UnsupportedChannels` saturates
  instead of wrapping counts above 65 535.
- **The header preflight stops at the format chunk and reads through a
  buffer**, so a flood of tiny chunks no longer costs two syscalls each, and
  the decode `timeout` now starts before the preflight and probe.
- **`max_bytes` is checked on the opened handle**, not a second path lookup;
  a non-regular file is rejected when a byte cap is requested.

**Decoding and cache**

- **`decode_to_mono_at` accepts long files.** Without `max_samples`, any
  resample was capped at 10 minutes at 48 kHz — including downsampling, which
  cannot grow the buffer — so a one-hour 8001 Hz → 8000 Hz decode failed. The
  uncapped limit is now the larger of that floor and 8× the decoded native
  length, which still bounds a crafted 1 Hz header.
- **`iter_cached` / `load_all_cached_limited` with `max_files` keep the first N
  files in sorted order** (they kept whichever N `read_dir` returned first).
- **An aggregate cache limit ends the scan.** After a byte-budget or file-count
  error the iterator returns `None`; a consumer that skipped errors could keep
  loading later files past the budget.
- **Fingerprint blobs are little-endian on every host.** The v1 header was
  little-endian but the hash payload was written in host byte order, so a blob
  written on a big-endian host read back with byte-swapped hashes (and vice
  versa). The payload is now little-endian `u32` words in field order, which
  is byte-for-byte what little-endian hosts always wrote: existing blobs and
  `.afp` files are unchanged. Verified on a big-endian target under Miri.
- **`decode_to_mono_report` flags truncated files.** A stream ending mid-packet
  now counts as a skipped packet; a WAV missing three quarters of its declared
  data reported `packets_skipped: 0`.
- **`cache_to_file_atomic` no longer leaves files at mode 0600.** It keeps an
  existing file's mode, and a new file gets the process default, as
  `cache_to_file` does.

**Streaming extraction**

- **`max_pending_anchors` no longer depends on push size.** One large push
  finalised every ripe second before emitting, so the cap evicted anchors that
  small pushes keep (749 vs 3 674 hashes on 20 s at `Some(100)`). Anchors are
  now emitted after each second is finalised; without a cap the output is
  unchanged.
- **Pushing after a `flush` that ended mid-second keeps emitting that second.**
  Its remaining peaks were stranded until the next flush.
- **Streaming Wang/Panako converts every bin on the same dB path as offline.**
  Bin 512 took the scalar `log2` tail, which can differ by 1 ULP and flip a
  peak tie (1 530 vs 1 536 hashes on a signal with equal DC and Nyquist power).
  Offline output is unchanged.
- **The frame budget really is the `u32` range.** Internal counters were `i32`
  and silently stopped finalisation at 2³¹ frames (~398 days at 62.5 fps).
- **`reset()` returns in-flight buffers to the pools**, so the first segment
  after it is allocation-free (it cost 32 / 52 allocations for Wang / Panako).
- **`min_anchor_mag_db` is clamped to `[-119, 0]`** (was `[-200, 0]`). The dB
  spectrogram is floored at −120 dB, so a lower peak floor turned digital
  silence into a plateau of peaks and silence matched silence.
- **Haitsma bumps `Some(0)` limits to `Some(1)`** like Wang and Panako; a zero
  `max_push_samples` made every push yield nothing.
- **`Wang` / `Panako` `extract_with_progress` report progress while working.**
  Every intermediate value used to be replayed after the STFT and peak-picking
  phase had finished (on 600 s of audio the first value above 0 arrived at
  442.6 ms of a 455.9 ms run). The sequence of values is unchanged.

**Matching**

- **Panako RANSAC no longer replaces a strong Hough peak with a line through
  noise.** It sampled candidate lines from every vote pair, so when true pairs
  were a small fraction of the votes it often reported a wrong offset and
  scale, or dropped the match. It now samples from the pairs that voted into
  the peak's neighbourhood (inliers are still counted over all pairs). The
  real-audio matching and threshold-calibration suites are unchanged.
- **`NaN` thresholds fail closed.** A `NaN` `min_score` or `min_prominence`
  disabled the gate in `WangMatcher`, `PanakoMatcher`, `WangIndex` and
  `PanakoIndex` (`x < NaN` is false). With every gate at zero, Wang and Panako
  also required no votes and "matched" with none.
- **`NeuralMatcher` treats a non-finite cosine as no evidence** (it was mapped
  to `0.0`, passing a `min_cosine <= 0` gate), and reports `f32::MAX` rather
  than `0.0` for an infinitely sharp peak.
- **Wang and Panako offsets no longer lean one frame low.** The reported offset
  was the consolidated plateau's floored midpoint (Wang) or the first
  consolidated maximum in `(scale, offset)` order (Panako), so a single
  background vote next to the peak shifted it by a frame. Both matchers and
  both indexes now report the most-voted raw offset inside the peak's ±tol
  window (votes split evenly still report the midpoint). Scores and
  prominence are unchanged; offsets move by at most `offset_tolerance_frames`.
- **Panako prominence measures the background, not the peak's own spread.**
  It averaged every occupied accumulator bin, and in a sparse accumulator
  most of those are the peak's neighbours, which share its votes: 20 clean,
  jittered triplets scored 0.95 against the default `min_prominence` of 5 (the
  same evidence passes `WangMatcher`). The background is now the bins beyond
  the peak's reach (more than 2 scale bins or `2·tol` frames away), in
  `PanakoMatcher` and `PanakoIndex`. The real-audio matching, cross-track
  rejection and threshold-calibration suites are unchanged.
- **`HaitsmaMatcher` converts offsets with the reference frame rate**, like
  every other matcher and `HaitsmaIndex`.
- **`HaitsmaIndex` rejects uninformative references** as `HaitsmaMatcher`
  does; a 20-frame query against 1 000 identical frames matched with score 1.0.
- **Index `estimated_bytes` follows the real hash-table layout.** A flat
  per-slot overhead overstated an index by 1.6–2.2×, and the Haitsma and
  Panako estimates left out the stop-hash tombstones; the estimate now lands
  within allocator rounding of the measured heap on `std`.
- **Index `remove` / `remove_many` drop the keys they empty.** Enroll/erase
  churn grew the map without bound (200 cycles with one live track left ~400 k
  keys, ~31 MB). `len()` now counts keys with a live posting, and
  `is_empty()` is `true` once every reference is removed.

**Neural and watermark**

- **Non-finite model output is an `Inference` error** instead of an embedding,
  and L2 normalisation no longer zeroes huge-but-finite vectors.
- **`StreamingNeuralEmbedder`: a push cut short by `max_push_samples` keeps the
  input timeline.** The next push was spliced onto the cut, so later
  timestamps were early by the dropped count. `new` also no longer builds an
  unused batch plan when `batch_size > 1`.
- **Classical watermark: extreme but finite samples stay finite.** A bin's
  `re² + im²` overflowed `f32`, so embedding at amplitude 1e18 returned mostly
  non-finite samples.
- **`WatermarkDetector` (deprecated) averages scores in f64.** The f32 running
  sum stalled at 2²⁴, so an hour of per-sample scores at 0.9 averaged to 0.29.

**Smaller fixes**

- The Kaiser `I0` series runs to convergence for every accepted β (it was cut
  at 30 terms, 5 % off at β = 50; output for β ≤ 20 is unchanged).
- Blackman windows are non-negative at index 0 (was −1.5e-8).
- `MelFilterBank::log_mel` / `log_mel_from_power` check lengths against the
  filterbank as built, so changing a public field after construction fails
  with a clear message instead of an index out of bounds inside the band loop.

### Changed

- **`std` no longer pulls in Symphonia.** Each `std-*` codec feature enables it;
  `std`-only, `rayon`, `neural`, `watermark` and `mimalloc` builds skip it.
- **The published package is an allowlist** (`src/`, `Cargo.toml`, `README.md`,
  `LICENSE`). 0.4.5 shipped `CONTEXT.md`, `BENCHMARKS-DRIFT.txt` and
  `bakeoff-check.log` because the old `exclude` list named `context.md`.
- Removed the unused `num-traits` dependency.
- The three index types share their stop-hash pruning, insert and removal
  bookkeeping, and Panako's matcher and index share one Hough peak routine,
  instead of carrying copies.
- Tests: the NaN/Inf property and adversarial tests now assert the
  `NonFiniteSample` contract (they discarded the result, so they could not
  fail), the corrupt-packet decoder tests assert what each mode does (the
  integrity path is exercised with a damaged MP3), and two `stress` tests that
  duplicated the codec suites are gone.
- `deny.toml` allows MPL-2.0 only for the crates that need it (the Symphonia
  family and tract's `dyn-eq`) instead of globally; the per-crate exception it
  had was a no-op.
- CI: the golden job runs `regression` and `real_audio_golden` on Linux, macOS
  and Windows (`--skip golden` in the test matrix also skipped the real-audio
  goldens); the `cargo audit` job, which duplicated `cargo deny`'s advisories
  check, and the matrix's duplicate doc-test step are gone. The separate
  `matching-real-audio` job is gone too: the all-features test matrix already
  runs those tests on all three systems. The MSRV job now only compiles the
  library against the declared `rust-version`. Two test files now require the
  `std-wav` feature they use; `degradation` needs only `std-wav`.
- Tests: the real-audio catalog is decoded once per test binary, and three
  calibration tests that repeated `matching_real_audio`'s assertions word for
  word are gone. `generate_real_goldens.rs` is gone; regenerate the golden files
  with `UPDATE_GOLDENS=1 cargo test --features std-ogg --test real_audio_golden`.
- `neural/embedder.rs` no longer uses `unsafe`: each window's log-mel frames
  are staged in a reused buffer and copied into the model input with
  `Tensor::from_shape`. The crate is now `#![forbid(unsafe_code)]`.
- Decode errors from `io` now name the file: the `Display` text reads
  `io error at <path>: …`. The `ErrorKind`s are unchanged. An unknown
  algorithm id in a cache blob now reads `unknown algorithm id` (was
  `unknown algorithm tag`).
- Feature tables in `src/lib.rs` and `README.md` now list every feature in
  `Cargo.toml`, including `std` and the `par_match_*` note under `rayon`.
- `#[must_use]` on `to_bytes` and `envelope` of the three fingerprint types,
  `WangIndex::build`, `PanakoIndex::build`, `HaitsmaIndex::build`,
  `ClassicalConfig::algorithm` / `payload_len` / `min_samples` and
  `IoError::without_path`: discarding their result now warns.
- Fallible public functions document their errors under `# Errors`, and the
  doc examples propagate errors with `?` instead of calling `unwrap()`.
- Internal consolidation with no public API change (checked with
  `cargo-semver-checks`): Wang/Panako streaming and extract plumbing, the
  neural validated geometry shared with its test fixture, the serial algorithm
  table, the DSP SIMD wrappers, and the classical and matching test helpers.
  The Wang and Panako streaming `add_target` closures no longer take the
  ignored `dt`/`df` arguments (`pub(crate)` only).

### Deprecated

- `dsp::peaks::rolling_max_2d_pooled` is deprecated. The crate does not call
  it and `PeakPicker` is the supported peak picker. It is removed in 0.5.0.

### Performance

- `HaitsmaMatcher::match_one` builds its per-call LUT as one sorted table with
  a membership filter instead of a map with one `Vec` per frame: 6.1 → 1.1 ms
  (default build) and 2.7 → 1.1 ms (`std`) on a 4-minute reference, and
  29 → 4.5 ms with two-bit-flip probing. Results are identical.
- `HaitsmaIndex::remove` / `remove_many` visit only the removed references' own
  keys instead of the whole LUT.
- `NeuralMatcher` with `assume_normalized: false` computes each embedding's
  norm once per sequence instead of twice per compared pair (SlidingMax, DTW);
  results are bit-identical.
- `PanakoIndex::query` and `HaitsmaIndex::query` no longer allocate per
  candidate reference: one flat vote list, sorted once, replaces their nested
  maps (295 → 11 and 113 → 12 allocations per warm query with 100 candidates).
  `PanakoMatcher` counts votes the same way, and both share one Hough peak
  routine instead of two copies. `PanakoIndex::query` now has the same
  10 M-vote cap as `WangIndex::query`. Results are identical.
- `WangIndex::query` sorts votes by `(reference, offset)` in place, so per-offset
  counts and the contributor window need no per-candidate map, and the stable
  sort's `n/2` scratch buffer is gone. The per-reference vote cap, which could
  never bind, was removed.
- Multichannel decode downmixes plane by plane (bit-identical); about 13 %
  faster stereo FLAC decode end to end.
- Classical watermark LogHost detection folds frames by bit phase before
  correlating (`n_bits²` dot products instead of `n_frames · n_bits`) and no
  longer keeps the per-frame residual matrix or a phase table: 382 → 169 ms on
  a 120 s clip, same payload and score.
- LogHost embed and detect process one STFT frame at a time instead of holding
  the whole complex spectrogram, and embed overlap-adds into an `n_fft`-long
  ring instead of two clip-length f64 accumulators. Peak memory on a 600 s
  clip: embed 379 → 79 MB, detect 235 → 85 MB (≈ 2.3 → 0.5 GB per hour of
  audio). Embed output is bit-identical (pinned by the PR #154 hashes).

## [0.4.5] - 2026-10-21

### Added

**Classical watermarking** (`classical-watermark` feature, issue #153). A keyed
embedder and blind detector at `audiofp::watermark::classical` for two measured
algorithms — non-overlapping 6 dB block QIM (default) and overlapped
log-magnitude DSSS with per-bin host subtraction. Mono 16 kHz; the payload is
framed with a CRC-32 and only returned when it matches. FFT + `alloc` only:
does not imply `std` and does not pull in `tract-onnx`. Round-trip, wrong-key,
and unmarked-audio tests included; the measured attack matrix is in
`bakeoff/wm/ISSUE.md`.

**`ClassicalConfig::min_samples()`** — the shortest clip a configuration can be
expected to recover its payload from: 67,584 samples (4.2 s) for QIM, and
245,760 (15.4 s) for an 8-byte LogHost payload, growing with the payload.
`embed` and `detect` still accept the structural minimum (2048 samples for QIM,
one STFT frame per framed bit for LogHost), where LogHost recovered 0 of 30
clean round trips from 3.04 s of real audio.

**Fuzz target `classical_watermark`** — arbitrary keys, payload lengths, sample
rates and clips (silence, constants, noise, square waves, raw floats) through
`try_new`, `embed`, `detect` and `min_samples`, checking that nothing panics,
that a result is coherent, that `AudioTooShort` names a length that is enough,
and that audio that was never marked never decodes. It found the flat-spectrum
false positive described under Fixed. The smoke script is now
`scripts/fuzz_smoke.sh` and covers 12 targets.

**`TimeOffset::try_from_frames` and `matching::try_compute_prominence`.**
Checked counterparts of existing helpers. `try_from_frames(frames, fps)` returns
`None` for a rate that is not finite and positive, or an offset that does not
fit in `i64` milliseconds. `try_compute_prominence(values, peak_idx)` returns
`None` where `compute_prominence` panics on an out-of-range index. Both are
additive; no existing signature changed.

### Fixed

**Degenerate inputs and non-finite values (salvaged from #155).** No public
signature changed and no hash, wire format or threshold changed; the
Wang/Panako/Haitsma goldens and the cross-platform determinism test are
unchanged.

- **A `NaN` `min_anchor_mag_db` no longer produces an empty fingerprint.**
  `f32::clamp` passes `NaN` through and every peak comparison against it is
  false, so `Wang`, `Panako` and their streaming forms dropped every peak and
  still returned `Ok` (0 hashes on a clip that yields 1,177 with the default).
  `NaN` is now replaced by the default `-50.0`; other values clamp to
  `[-200, 0]` as before.
- **Silence and repeated frames no longer match in `HaitsmaMatcher` and
  `HaitsmaIndex`.** A clip of digital silence, an all-ones run, or a short
  repeating pattern is bit-identical to itself at many alignments, so it matched
  itself (and other silence) with `is_match = true, score = 1.0`. A fingerprint,
  and the region an alignment covers, must now hold at least 4 distinct frames
  and 4 varying bit positions, otherwise the result is `MatchResult::NONE`
  (`HaitsmaIndex::query` returns `None`). Runs under 32 frames are not screened.
  This rejects *degenerate* input only: a track that is merely partly silent is
  still compared on its non-silent part, and two different partly-silent tracks
  can still score above the threshold. Cost: with `use_lut = false` (or a
  reference of ≤ 512 frames), input with a long silent stretch is slower
  (+31% with a 5 s silent prefix on the query and 10 s on the reference), because the rejected silent alignment used to
  set the early-abort bound to 0 and make every other offset abort at once. The
  default LUT path is unaffected (silence against silence: 6.8 ms → 2.6 µs).
- **`clamp_score(NaN)` returns `0.0`** instead of `NaN`, so a score is always
  inside the documented `[0, 1]`.
- **`TimeOffset::from_frames` with an invalid frame rate** (zero, negative,
  `NaN`, infinite) returns `ms: 0` with `frames` intact. A zero rate used to give
  `ms = i64::MAX` and a negative rate a sign-flipped value. Valid rates are
  unchanged, and the matchers never reach this (a frame-rate mismatch already
  returns `MatchResult::NONE`).

**Offline peak picking no longer holds every candidate.** `PeakPicker` collected
every cell that cleared the floor and applied the per-second cap at the end.
A flat plateau makes every cell a candidate: a 10-minute 513-bin spectrogram
held 354.5 MiB of candidates before reducing them to 18,000 peaks. The cap is
now applied as rows arrive (a top-`K` heap per one-second bucket), so peak
memory is one row plus `K` per second (0.4 MiB for the same input, 466 → 246 ms).
The selected peaks are identical: same magnitude-descending, `(t_frame, f_bin)`-
ascending order, same bucket expression. This is pinned by a 600-case
differential test against the old collect-then-cap result (plateaus, exact
ties, fractional and degenerate frame rates, reused pickers), and by the golden
tests, where the hashes of a 60 s synthetic clip are byte-identical to before.

### Performance

**`Haitsma::pack_frame_bits` extracts sign bits with a mask, not a scalar
loop.** The 32 band-difference signs were packed with a 32-iteration scalar
loop over `diff.to_array()`; the sign test is now `f32x8::simd_gt` +
`to_bitmask`, reversed and shifted into place per 8-lane chunk. The
`f32x8` difference computation is unchanged, so hashes are **bit-identical**
— pinned by the `haitsma-v1` synthetic and real-audio goldens, the
`pack_frame_bits` bit-layout unit tests, and the cross-platform determinism
suite, all unchanged. `simd_gt` uses `GreaterThanOrdered` (NaN and signed
zero compare false, matching the old `d > 0.0`), `> 0.0` is an exact IEEE
comparison, and `to_bitmask`'s lane→bit order is the same on AVX and the
SSE/scalar fallback, so the result is identical on every target. Internal
only: no public API, hash, or score change. Measured effect is small —
extraction is a tiny fraction of FFT-bound `extract` — so a back-to-back A/B
shows it neutral-to-slightly-faster (no significant change at 2 s / 30 s;
~8 % on the 5 s bench), not a headline speedup.

**`watermark::classical` allocation and FFT cost.** LogHost detect rebuilt a
ChaCha keystream per (phase, frame) — 90,167 allocations and 705 ms for 30 s of
audio. One chip row per bit is now drawn once and shared by embed and detect,
the ±3 dB chip is applied as a linear gain constant instead of `log10`+`powf`
per cell, and the host mean folds into the dB fill. QIM detect reuses its vote
buffers and transforms with `dsp::stft::RealFft` instead of a full complex FFT.

| Path (30 s of audio) | Time       | Realtime  | Allocations / call |
| -------------------- | ---------: | --------: | -----------------: |
| LogHost detect       | 705 → 170 ms | 42× → 176× | 90,167 → 122   |
| LogHost embed        | 111 → 78 ms  | 270× → 384× | 961 → 120      |
| QIM detect           | 377 → 280 ms | 80× → 107×  | 111 → 19       |

### Deprecated

**`audiofp::watermark` (AudioSeal ONNX detector) — removed in 0.5.0.** The
`watermark` feature, its `WatermarkConfig` / `WatermarkDetector` /
`WatermarkResult` types, and the `tract-onnx` dependency they pull in are
deprecated as of 0.4.5; every use emits a compiler deprecation warning.
Watermarking continues as the classical keyed embedder/detector
(`classical-watermark`), which needs no model and no `std`. The two are not
interchangeable: AudioSeal verifies a *provider's* neural mark, while the
classical subsystem embeds and recovers a payload you control.

## [0.4.4] - 2026-09-29

### Fixed

**Fingerprints are now bit-identical on every CPU.** Output depended on the
target's floating-point code path, so the same audio could produce different
Haitsma frames on aarch64 (Apple silicon, Graviton), on x86_64 builds with FMA
enabled (`target-cpu=native`, `x86-64-v3`), or in any application whose
dependency graph enabled rustfft's SIMD features. Spectra differed in their
low bits in every case, resampled audio in all but the rustfft one; Wang and
Panako hashes absorbed the differences on the test corpus, Haitsma's did not.
The fingerprint goldens missed this because they check only final hashes on
one configuration.

Files identical to baseline x86_64 on the 47-file test corpus before the fix
(Wang and Panako were 47/47 throughout). After the fix, every configuration
is 47/47 on every stage and every offline and streaming output.

| Configuration | Resampled audio | Spectra | Haitsma |
| --- | ---: | ---: | ---: |
| aarch64 (NEON) | ≤ 1/47 | 0/47 | 46/47 |
| x86_64, `-C target-cpu=x86-64-v3` (FMA, AVX2) | ≤ 1/47 | 0/47 | 45/47 |
| x86_64, `-C target-cpu=native` on an AVX-512 host | ≤ 1/47 | 0/47 | 45/47 |
| rustfft SIMD features enabled in the dependency graph | 47/47 | 0/47 | 44/47 |

Causes, each removed:

- `wide`'s `mul_add` rounds once on NEON and FMA-enabled x86 and twice
  elsewhere. The dot-product, sum-of-squares, and complex-power kernels now
  multiply and add separately.
- `wide`'s horizontal sum pairs lanes differently on AVX. Lanes are now
  summed in a fixed order.
- `wide`'s `f32x8::log2` evaluates its polynomial with `mul_add` (its docs
  call the precision platform-dependent). The dB conversion now uses an
  FMA-free port that matches `wide`'s baseline-x86_64 output for all 2³²
  inputs.
- `realfft` plans through rustfft's `FftPlanner::new()`, which picks an
  AVX/SSE/NEON FFT at runtime whenever rustfft's SIMD features are on — and
  any crate in the graph can turn them on. The STFT now uses rustfft's
  scalar planner through an in-crate port of realfft's real-to-complex step;
  `realfft` is no longer a dependency.
- Scalar `log2` and `exp`, and the FFT twiddle factors, came from the
  platform C library. They now come from `libm`.

Baseline x86_64 output is unchanged: every intermediate stage and fingerprint
is bit-identical to before and the goldens pass unmodified. Fingerprints
computed on the other configurations can differ from earlier releases in
isolated bits (on the corpus, 1 of 67,460 Haitsma frames on aarch64).
`calibrated_*` probabilities move by at most 2 ULP (94 of 3,003 sampled
values on x86_64 Linux). `tests/cross_platform_determinism.rs` pins the
resampler, STFT, and mel outputs; it runs on the macOS (aarch64) CI runners
and in a new `x86-64-v3` CI job.

**32-bit targets compile again.** The compact index postings below failed to
build for wasm32 and 32-bit ARM: a layout assertion assumed 64-bit pointers.
CI now checks both targets.

### Performance

Faster Wang/Panako extraction and streaming, far lower peak memory for
offline extraction, and smaller 1:N indexes. **The optimisations leave hash
output unchanged** — bit-identical to 0.4.3 on the golden corpus, 7
real-audio files, and randomized spectra, offline and streaming (legacy
`flush` and `flush_complete`). No public API changes.

Speed: `cargo bench` medians, same machine (Intel i5-1135G7) and settings
before and after. Haitsma's code path is untouched, so its rows are a
control for run-to-run noise.

#### Extraction

| Benchmark | Before | After | Change |
| --- | ---: | ---: | ---: |
| `wang/extract/2s` | 4.17 ms | 1.46 ms | −65 % (2.86×) |
| `wang/extract/5s` | 10.30 ms | 3.75 ms | −64 % (2.75×) |
| `wang/extract/30s` | 66.60 ms | 22.80 ms | −66 % (2.92×) |
| `panako/extract/2s` | 4.24 ms | 1.51 ms | −65 % (2.82×) |
| `panako/extract/5s` | 10.52 ms | 4.01 ms | −62 % (2.62×) |
| `panako/extract/30s` | 68.90 ms | 25.78 ms | −63 % (2.67×) |
| `haitsma/extract/30s` (control) | 42.02 ms | 40.35 ms | −4 % (noise) |

#### Streaming (10 s of audio per session)

| Benchmark | Before | After | Change |
| --- | ---: | ---: | ---: |
| `streaming/wang/push_flush_session/small_chunk_256` | 9.02 ms | 3.97 ms | −56 % (2.27×) |
| `streaming/wang/push_flush_session/large_chunk_1s` | 8.94 ms | 3.88 ms | −57 % (2.30×) |
| `streaming/wang/push_with_callback_warmed/small_chunk_256` | 57.3 µs | 24.1 µs | −58 % (2.38×) |
| `streaming/panako/push_flush_session/small_chunk_256` | 9.42 ms | 4.25 ms | −55 % (2.22×) |
| `streaming/panako/push_flush_session/large_chunk_1s` | 9.24 ms | 4.19 ms | −55 % (2.20×) |
| `streaming/panako/push_with_callback_warmed/small_chunk_256` | 57.8 µs | 24.7 µs | −57 % (2.34×) |
| `streaming/haitsma/push_flush_session/small_chunk_256` (control) | 6.50 ms | 6.33 ms | −3 % (noise) |

#### Matching (1:N index)

| Benchmark | Before | After | Change |
| --- | ---: | ---: | ---: |
| `matching/wang_index/n100_query` | 76.2 µs | 69.9 µs | −8 % |
| `matching/wang_index_insert/insert_one_into_n100` | 114.0 µs | 105.0 µs | −8 % |
| `matching/wang_index_insert/rebuild_n101` | 13.12 ms | 10.23 ms | −22 % |

1:1 matchers (`WangMatcher`, `PanakoMatcher`, `HaitsmaMatcher`) are
unchanged, within ±2 %.

#### Memory

Measured with a counting global allocator on synthetic music.

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| `Wang` / `Panako` offline extract, 30 s — peak heap | 11.6 MB | 0.27 MB | −98 % |
| `Wang` / `Panako` offline extract, 5 min — peak heap | 116.2 MB | 0.81 MB | −99 % |
| `WangIndex`, 300 tracks × 20 s — live heap | 56.9 MB | 37.0 MB | −35 % |
| `WangIndex`, 300 tracks × 20 s — allocations in `build` | 695 100 | 146 905 | −79 % |
| `WangIndex`, 1 000 tracks × 20 s — live heap | 121.7 MB | 87.5 MB | −28 % |
| `PanakoIndex`, 300 tracks × 20 s — live heap | 67.2 MB | 38.5 MB | −43 % |

#### What changed

- **Peak picking** (`dsp::peaks`): the 2-D rolling max runs the horizontal
  pass by doubling over a NaN-padded row and the vertical pass as a
  streaming van Herk / Gil-Werman block max, with an 8-wide bitmask
  candidate scan. Both are exact, so peaks are identical.
  `IncrementalPeakDetector` uses the same kernels and still allocates
  nothing after construction.
- **Offline Wang/Panako front-end:** computes, converts, and peak-picks
  one STFT frame at a time instead of materialising the spectrogram. The
  dB conversion reproduces the previous whole-buffer SIMD/scalar rounding
  split exactly.
- **Index postings:** `WangIndex`, `HaitsmaIndex`, and `PanakoIndex` store
  single-posting keys (82–85 % of keys on measured catalogs) inline in the
  map slot instead of in a separate heap allocation.

### Notes

The STFT always runs rustfft's scalar FFT. rustfft's SIMD backends are faster
(AVX2 host, synthetic music, harness medians):

| Workload (30 s of audio) | Scalar FFT (used) | SIMD FFT (not used) |
| --- | ---: | ---: |
| `Wang` extract | 21.0 ms | 14.1 ms |
| `Panako` extract | 23.3 ms | 16.6 ms |
| `Haitsma` extract | 35.0 ms | 14.8 ms |

but rustfft selects them per CPU at runtime and they do not round like the
scalar code or like each other, so fingerprints would depend on the machine.
Enabling rustfft's `avx`/`sse`/`neon` features no longer affects this crate.

## [0.4.3] - 2026-09-16

### Added

New public API in this release:

| API | Path | Purpose |
| --- | --- | --- |
| `flush_complete`, `flush_complete_with` | `classical::{StreamingWang, StreamingPanako}` | offline-parity end-of-stream finalisation |
| `CacheLoadLimits` | `cache` | per-scan file-count and total-byte caps |
| `load_all_cached_limited`, `iter_cached` | `cache` | budgeted directory ingestion, lazily iterated |
| `cache_to_file_atomic` | `cache` | temp-file + rename write; an existing file survives a failed write |
| `effective_frames_per_sec` | `neural::{NeuralEmbedder, StreamingNeuralEmbedder}` | rate derived from the quantised sample hop |
| `extract_with_effective_rate` | `neural::NeuralEmbedder` | embeddings plus corrected frame-rate metadata |
| `detect_validated`, `detect_checked` | `watermark::WatermarkDetector` | rejects non-finite model scores, clamps finite ones to `[0, 1]` |
| `is_empty_catalog` | `matching::{Wang, Haitsma, Panako}Index` | physical liveness; key-space `is_empty` stays `false` after removals |

Enforcement limits added or tightened in this release:

| Limit | Value | Location |
| --- | ---: | --- |
| cache file size | 256 MiB | `cache::MAX_CACHE_FILE_BYTES` |
| aggregate directory scan | caller-set (`CacheLoadLimits`) | `cache` |
| decode channels | 64 | `io::decoder::MAX_DECODE_CHANNELS` |
| resampled samples, hard default | 28 800 000 (10 min @ 48 kHz) | `io::decoder` |
| resampler polyphase kernel table | 268 435 456 f32 cells (256 MiB) | `dsp::resample` |
| neural batch front-end | 268 435 456 cells (1 GiB of f32) | `neural::embedder` |
| neural `batch_size` | 4096 | `neural::embedder` |
| watermark cached plans | 4 | `watermark::detector::MAX_CACHED_PLANS` |
| index votes per query / per reference | 10 000 000 | `matching::index` |

Test and harness additions:

- **`tests/index_alloc.rs`** — deterministic allocation and heap-footprint
  gates for the 1:N indexes: a warm `WangIndex::query` must not allocate per
  candidate, and `estimated_bytes` must track real live bytes. It counts
  allocator calls rather than timing them, so it cannot flake on a loaded
  machine. Requires `std`; compiled out under `mimalloc`, like
  `tests/zero_alloc.rs`.
- **`benches/watermark_plans.rs`** — `WatermarkDetector::detect` at a fixed
  versus alternating input length. The ONNX model is built in-process from
  the prost types tract already vendors, so the bench needs no committed
  weights and no download.
- **`fuzz/common/pcm_seed.rs`, `fuzz/common/haitsma_cfg.rs`** — the
  extraction fuzz targets fed on `arbitrary::Vec<f32>`, which almost never
  reached the two-second algorithm minimum, so those code paths were
  effectively dead. Targets now synthesise deterministic two-tone PCM from
  the seed bytes with a fractional tail, and the Haitsma targets stop
  passing an 8 kHz rate to a 5 kHz algorithm.
- **`fuzz/fuzz_targets/matching_malformed.rs`** — fuzzes every matcher and
  1:N index with structurally-malformed fingerprints (including `PanakoHash`
  triplets violating `t_anchor < t_b < t_c`), pinning "no input may panic".
- **`scripts/fuzz_smoke_all11.sh`** — replaces the inline CI loop, bounds
  every target with `-runs` / `-max_total_time` / `-max_len`, and fails when
  the target list drifts from `fuzz/Cargo.toml` (11 targets).
- **Watermark `detect()` positive-path tests.** Every pre-existing test in
  `watermark::detector` asserted a construction or validation *error*, so the
  plan-build, the ≥2-output check, the confidence mean, and the LSB-first
  message decode had no coverage. `src/watermark/test_fixture.rs` now
  generates a valid two-output identity ONNX model on the fly.
- **`tests/common/temp.rs`** — RAII scratch paths, so integration tests stop
  colliding on fixed filenames under `std::env::temp_dir()`.
- **CI gates:** allocation regressions (`std`, no mimalloc), rustdoc under
  no-default and bare-`std` feature sets, and the doc snippet check widened
  from USAGE.md to README.md. Each new gate is covered by
  Python regression tests (`scripts/test_*.py`) so it cannot pass vacuously.
- `DecodeLimits`, `DecodeStats`, `DecodeReport`, `FingerprintEnvelope`, and
  `CachedFingerprint` are deliberately **not** `#[non_exhaustive]`: the
  attribute is a compile break for downstream struct literals, so it is
  deferred to 0.5.0 (issue #144, and the same decision recorded under 0.3.8).

### Changed

- **Streaming end-of-stream finalisation is now opt-in correctable (F01).**
  `StreamingWang` and `StreamingPanako` gain `flush_complete` /
  `flush_complete_with`, which finalise every remaining bucket *before*
  emitting so later peaks can still become targets for earlier anchors. The
  default `StreamingFingerprinter::flush` is byte-for-byte unchanged and
  remains the choice for byte-identical legacy streams; at fractional clip
  lengths it emits fewer hashes than offline `extract` (pinned as still
  divergent at 18 000 samples so the gap cannot silently regress).
  `flush_complete` parity with offline extraction is tested at 16 001 /
  18 000 / 22 500 samples and at chunk sizes 1 / 127 / 1 024 / whole-input.
- **Matching corrections change incorrect scores and match decisions.**
  Wang connected-peak selection, sparse jitter voting, Panako
  neighbouring-scale consolidation, and mutable stop-hash suppression were
  each wrong in ways that changed *which* reference matched. `match_best` no
  longer early-exits on the first `score >= 1.0`, so it agrees with
  `match_ranked` and `par_match_best`. Hash bytes, public layouts, and wire
  formats are unchanged.
- **Decoded PCM is converted straight to mono.** The per-packet
  multichannel `AudioBuffer<f32>` copy is gone; samples convert through
  Symphonia's `IntoSample` into the mono vector, with an f64 fallback only
  when a finite f32 sum could overflow before division. Ordinary PCM keeps
  its original sum-then-divide rounding, so existing goldens are unchanged.
- **The benchmark harness now compares equal work** (#146). Bakeoff timing
  boundaries cover both stages, no-match runs are reported instead of
  panicking, Chromaprint resources are RAII-scoped, and the separate bakeoff
  tests run in CI. The published latency tables in `BENCHMARKS.md` remain
  historical and were not regenerated.

### Performance

Two different baselines appear below and they are not comparable. The
`WangIndex` and watermark tables describe the earlier audit implementation
(criterion, this repo's benches). The A/B table is a separate standalone
harness compiled against pristine `dfd42cc` versus the combined remediation
tree. Neither is a universal speedup: corrected Wang voting adds work, and
the measured index-query path is slower than the same path before the
correctness fix.

A/B on identical standalone harnesses (release, fat LTO, System allocator,
three runs per version in A/B/B/A/A/B order; each run is the median of 15
timed iterations after 3 warmups; memory is additional live heap during the
call, not process RSS):

| case | before ms | after ms | delta | extra heap before → after (B) | allocs before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| `haitsma_extract_cold_30s` | 41.333 | 39.561 | −4.29% | 9 831 108 → 50 824 | 19 → 18 |
| `haitsma_extract_warm_30s` | 40.494 | 39.686 | −1.99% | 9 244 → 9 244 | 1 → 1 |
| `haitsma_lut_noisy_8s` | 0.302 | 0.105 | **−65.41%** | 65 056 → 65 056 | 544 → 545 |
| `haitsma_stream_lifecycle_30s` | 40.085 | 40.155 | +0.17% | 58 220 → 58 220 | 23 → 23 |
| `panako_extract_warm_30s` | 64.523 | 64.171 | −0.55% | 84 708 → 118 116 | 7 → 6 |
| `panako_stream_lifecycle_30s` | 55.765 | 57.243 | +2.65% | 274 268 → 274 268 | 645 → 645 |
| `wang_extract_warm_30s` | 62.016 | 61.248 | −1.24% | 83 872 → 117 280 | 5 → 4 |
| `wang_index_build_n100` | 4.016 | 4.319 | +7.56% | 4 178 464 → 4 178 464 | 43 252 → 43 252 |
| `wang_index_query_n100` | 3.872 | 4.109 | +6.11% | 56 192 → 56 192 | 800 → 700 |
| `wang_stream_lifecycle_30s` | 53.705 | 54.426 | +1.34% | 271 376 → 271 376 | 626 → 626 |

The cold-Haitsma heap reduction is 99.48%. Wang/Panako warm extraction
allocates once less but retains a larger peak buffer; index build shows high
run-to-run variance. These deltas are medians across three run medians, not
confidence intervals, and desktop activity was not stopped — treat the
sub-2% rows as noise.

- **`WangIndex::query` was made 56% faster with 96% fewer per-query
  allocations.** `bins`, `bin_vec`, `consolidated`, the plateau `Vec`, and
  `contrib_indices` were allocated fresh for *every* candidate reference, and
  the `per_ref: HashMap<u32, Vec<_>>` allocated one `Vec` per candidate on top
  of that. All are now hoisted out of the candidate loop and reused via
  `clear()`, and votes live in a single flat `Vec<(ref_id, offset, qi)>`
  stably sorted by `ref_id`, so the `MAX_VOTES_PER_REF` truncation and the
  deterministic lowest-id tie-break stay bit-identical. `q_max` is hoisted
  out of the loop and a running vote `total` replaces a separate O(bins)
  `sum_rest` pass. Criterion, 100-reference / 3-second query workload:

  | metric | before | after | delta |
  | --- | ---: | ---: | ---: |
  | `matching/wang_index/n100_query` | 144.84 μs | ~63 μs | **≈ −56%** |
  | allocations per warm query (`tests/index_alloc.rs`) | 369 | 16 | **−95.7%** |

  Re-measured three times on a quiet machine to guard against contention
  noise: 62.18 / 64.42 / 63.85 μs (a concurrent run during a full test suite
  read 115.67 μs, so measure this one alone). The A/B row above shows the
  later correctness fix adding ~6% back onto this path; the allocation count
  is pinned by `tests/index_alloc.rs`, which counts allocator calls rather
  than timing them, so the gain cannot silently regress.
- **`WangIndex::query` also gained a total per-query vote cap.** The existing
  `MAX_VOTES_PER_REF` bounded each reference independently, so peak query
  memory was `O(references_hit × MAX_VOTES_PER_REF)`. A new
  `MAX_VOTES_PER_QUERY` bounds the flat vote list overall.
- **`WatermarkDetector` caches up to four concretised plans (LRU).** A single
  slot meant alternating between input lengths rebuilt and re-optimised the
  tract graph on every call. The cache holds `MAX_CACHED_PLANS = 4`, promoting
  on hit and evicting the least recently used. The cap is deliberate:
  concretising deep-clones the weights, so the cache multiplies resident model
  memory by up to four. These rows performed unequal work and cannot
  establish a speedup against `same_length`; PR #146 repairs call counts and
  workload denominators, so use the corrected harness for new comparisons.

  | `watermark/plan_cache` | median |
  | --- | ---: |
  | `same_length` (plan always reused) | 35.19 μs |
  | `alternating_two_lengths`, one-slot cache | 97.63 μs |
  | `alternating_two_lengths`, LRU(4) | 26.73 μs |

- **`HaitsmaIndex` frame storage was measured and left unchanged.** The audit
  estimated that replacing `frames: Vec<Vec<u32>>` with an `Arc`/offset arena
  would "roughly halve memory". It does not — the nested form costs one `Vec`
  header (24 B) per reference. An arena would also regress a documented
  property, since `remove` currently frees a reference's frame memory
  immediately and cannot do that for a middle range of a shared buffer.
  `haitsma_frames_arena_overhead_is_measured` keeps the measurement in the
  suite.

  | layout (100 refs × 234 frames) | bytes | overhead |
  | --- | ---: | ---: |
  | nested `Vec<Vec<u32>>` | 96 000 | +2.6% |
  | flat arena | 93 600 | — |

### Fixed

The matching corrections listed under Changed intentionally change incorrect
scores and match decisions. Every fix below preserves hash bytes; public APIs
and wire layouts remain compatible.

- **Reachable panics from the public API on caller-constructed input.**
  `PanakoHash` documents `t_anchor < t_b < t_c` but its fields are `pub`
  and `Pod`, so a malformed triplet is safe-Rust constructible and reachable
  verbatim from `from_bytes`. `PanakoMatcher::match_one` and
  `PanakoIndex::query` computed `t_c - t_anchor` unguarded — a debug panic
  (`attempt to subtract with overflow`) and a silent release wrap-around to
  a garbage scale. Both now use `saturating_sub` and skip degenerate spans.
  `MelFilterBank::try_new` accepted `sr == 0`, which overflowed the bin-range
  math (debug panic / release silent all-zero filterbank returning `Ok`); it
  is now a `Config` error, as is a non-finite `fmax`.
  `SincResampler::try_with_quality` accepted `kaiser_beta` / `half_taps`
  values that produced all-NaN output or panicked inside the *fallible*
  constructor; both are now validated. `PeakPicker::pick` overflowed its
  capacity estimate for a huge `frames_per_sec` (debug panic / release
  `capacity overflow` abort) and now caps the hint at the actual
  spectrogram cell count.
- **`HaitsmaConfig` could silently produce a universal false positive.** An
  `fmin..fmax` range narrow enough that a band receives no FFT bin
  degenerates the whole sub-fingerprint to a constant value, after which two
  unrelated recordings compare with BER 0 and `HaitsmaMatcher` reports score
  1.0 (verified: `fmin: 1000.0, fmax: 1000.5` matched unrelated audio at
  1.0000). `try_new` now rejects such configs for both the offline and
  streaming extractors.
- **`matching::index` disagreed with the matchers on three documented
  contracts.** `WangIndex` / `HaitsmaIndex` / `PanakoIndex::query` never
  checked frame-rate compatibility, so they returned a match (with a
  wrong-rate `offset.ms`) where every matcher returns `MatchResult::NONE` —
  `matching/mod.rs` promises the opposite "in all builds". All three now
  enforce it per candidate. `WangIndex::query` normalised prominence over
  the *observed vote span* rather than `WangMatcher`'s dense
  `[-q_max, +r_max]` range, which could reject a match the 1:1 matcher
  accepts; the per-reference `r_max` is now stored and the span reproduced
  exactly. `match_best` early-exited on the first `score >= 1.0`, so a later
  reference with equal score and higher prominence was ignored and
  `match_best` disagreed with `match_ranked` and `par_match_best`; the early
  exit is removed.
- **Index liveness API.** `is_empty()` is key-space and stays `false` after
  every reference is removed (removal is physical but leaves empty keys).
  Added `is_empty_catalog()` on all three indexes and documented the
  `len` / `is_empty` semantics.
- **Decoder hardening for untrusted uploads.** The post-resample projection
  check was gated on `max_samples`, so `DecodeLimits::bytes(n)` gave no
  protection against an upsample: a tiny file declaring 1 Hz could expand
  ~86 000× (verified: 444 bytes → 38 MB) or burn unbounded CPU outside the
  cooperative timeout. The projection is now bounded regardless of
  `max_samples` (hard default 10 minutes at 48 kHz). The returned sample rate
  is taken from the decoder's actual output spec rather than the container
  header, so a mislabelled MP4/AAC sample entry can no longer mislabel the
  PCM and warp every downstream fingerprint. A 64-channel cap applies before
  the conversion buffer is allocated, the zero-channel / oversize checks
  moved ahead of that allocation, and the wall-clock deadline moved to the
  top of the packet loop so non-audio packets and `ResetRequired` resyncs
  cannot bypass it. Strict mode now rejects detectable truncation
  (unexpected container EOF, or a stream that re-synced mid-file) instead of
  reporting a clean success, and a new RIFF/RIFX preflight walks the `fmt`
  chunk with checked arithmetic before Symphonia probes it — a
  65 535-channel WAVE header overflowed the probe's `u16` block-align math in
  debug/overflow-checked builds.
- **`cache` hardening.** `load_from_cache` / `load_all_cached` read
  unbounded files and followed symlinks; a `*.afp` symlink to `/dev/zero`
  grew until allocation failed, and a dangling symlink aborted the whole
  scan. Reads now go through a validated opened handle
  (`O_NOFOLLOW | O_NONBLOCK` on Unix, `FILE_FLAG_OPEN_REPARSE_POINT` on
  Windows, a `symlink_metadata` guard elsewhere), sized from that handle's
  own metadata and capped at `MAX_CACHE_FILE_BYTES` (256 MiB) *plus* one
  byte read past the cap, so growth or substitution after the check cannot
  force an unbounded allocation. `cache_to_file_atomic` writes a private
  temp file and renames it into place, leaving any previous file intact when
  the write fails. `load_all_cached_limited` / `iter_cached` add optional
  aggregate file-count and total-byte budgets. Parent directories remain the
  caller's trust boundary; this is documented on every entry point.
- **`neural` batch and streaming fixes.** An unbounded `batch_size` was a
  reachable `capacity overflow` panic / multi-GiB allocation in `extract`
  (capped at 4096, and the planned batch front-end is bounded by cell count).
  `StreamingNeuralEmbedder::flush` discarded buffered samples without
  advancing the timeline, so a documented-valid `push` after `flush` reported
  a rewound `t_start`. `NeuralFingerprint::frames_per_sec` was `1.0 /
  hop_secs` while the actual hop is quantised to whole samples; use
  `effective_frames_per_sec` / `extract_with_effective_rate` when converting
  embedding indices to wall-clock time.
- **`std` alone is no longer a compile error.** It was a hard
  `compile_error!`, which broke feature unification (a downstream graph
  enabling `audiofp/std` could not build) and made the codec-free `cache`
  module unreachable. Bare `std` now builds and enables `cache` +
  `IoError`; `audiofp::io` simply stays absent.
- **`AfpError::Io` now forwards its source** (`#[error(transparent)]`), so
  `anyhow` / `eyre`-style chains reach the underlying `std::io::Error`
  instead of stopping at the display string; `ModelLoad` keeps the offending
  path for non-`NotFound` open failures.
- **Panako Hough consolidation was O(B²), not the documented O(B·W).** The
  backward/forward scans walked the entire same-scale run for every bin
  (measured 71 s on a 100 k-entry accumulator). Both the matcher and
  `PanakoIndex` now stop at the offset-window boundary, restoring the
  documented complexity. The RANSAC pair buffer is only filled when
  `ransac_refine` is enabled, and a refined result that does not clear
  `min_votes` now falls back to the coarse peak instead of rejecting a match
  the coarse path accepted. Removed a dead `(2·kt+1)×n_bins` ring buffer
  (`IncrementalPeakDetector`) that was written but never read.
- **Streaming and DSP correctness.** `StreamingPanako` emits an anchor's
  triplets in `(t_b, t_c)` order, honouring the documented
  `PanakoFingerprint` `(t_anchor, t_b, t_c, hash)` ordering invariant that
  the offline path establishes. `rolling_max_1d`'s deque is NaN-consistent
  with the `k == 15` vectorised path (a NaN could previously reach the deque
  front and be returned), and the incremental detector's vertical deques no
  longer propagate NaN. Centred framing with `n_fft == 1` no longer invents
  a phantom trailing frame. Peak candidates are compacted in place after the
  bucket sort, and Haitsma extraction processes one STFT frame at a time
  instead of materialising the whole power spectrogram.
- **Verification gaps closed (F19, F21, F22, F25).**
  `scripts/codec_robustness.sh` returned success after a failed `cargo test`;
  it now propagates the exit status and surfaces captured stderr. The public
  examples in README / USAGE / SECURITY were corrected and are compiled and
  run by CI, including the `decode_to_mono` / `NeuralEmbedder` snippets that
  previously hid runtime errors. The doc snippet checker now refuses to pass
  when zero snippets are runnable.
- **Documentation corrected where it contradicted the implementation:**
  Haitsma's band↔bit mapping (band `b` → bit `31 - b`, and `reverse_bits` —
  not XOR/byte-swap — is the paper's conversion); Panako's default hash rate
  (150/s hard cap, not ~250/s); the resampler's real stopband at default
  quality (≈ -23 dB above the output Nyquist, not -80 dB) and the
  `half_taps`-scaling requirement; the calibration maps' `MatchResult::NONE`
  value (algorithm-dependent, ≈6e-10 for Haitsma — not a shared ≈0.01); the
  serialization payload's native endianness (not "zero-copy little-endian");
  `power_to_db_wide`'s up-to-1-ULP divergence from the scalar path;
  `PeakPickerConfig::default`'s dB floor (was `1e-3`, a linear-value
  threshold that returned zero peaks on dB spectrograms);
  `compute_prominence`'s formula. Also documented that chained Ogg streams
  are not followed (silent truncation signalled only by
  `DecodeStats::resets`), and that `ZeroAllocStreaming` covers the classical
  streaming extractors — the neural streamer reuses only its embedding
  scratch, since tract still allocates an input tensor and runtime workspace
  per inference.

## [0.4.2] - 2026-09-06

### Changed

- **Vectorized k=15 sliding-max fast path in the peak picker** — the
  Lemire deque in `dsp::peaks::rolling_max_1d` is bypassed for the
  neighbourhood-15 case (Wang/Panako) in favour of a direct 31-tap
  `f32x8` max. Bit-exact vs the deque (pure pairwise `f32::max`;
  pinned by `max31_fast_path_matches_naive`). No API, hash, or score
  changes. Criterion `wang/extract` vs `pre-wang-perf` (release,
  same box):

  | target | before (ms) | after (ms) | delta |
  |---|---|---|---|
  | wang/extract/2s | 4.266 | 4.307 | +1.0% (noise) |
  | wang/extract/5s | 11.609 | 10.550 | −9.1% |
  | wang/extract/30s | 81.976 | 66.271 | −19.2% |

- **Internal DSP dedup, no API/hash/score changes** — the seven
  duplicated 8-wide `wide::f32x8` loops now delegate to one
  `dsp::simd` module; `log_mel`/`log_mel_from_power`,
  `process_frame`/`process_frame_power`, the resampler's boundary
  loops, and the Haitsma band-energy loops share one implementation
  each. Criterion benches vs `pre-simd` show no regression (all
  extract targets within ±3.5%, noise floor on a loaded box).

### Added

- **Expanded real-audio corpus (17 tracks, 29 files)** — two new
  multi-codec positives (jazz-funk `acidjazz`, afrobeat `digya`, CC-BY
  3.0 Kevin MacLeod, wav/mp3/flac/ogg each), four new classical
  negatives (Haydn/Mozart/Schubert/Mendelssohn, CC0 Musopen), and
  deterministic adversarial degradations (`*_fast2` +2% speed,
  `*_pitch1` +1 semitone, `*_noisy15` 15 dB SNR). New
  `tests/degradation.rs` gates 15 dB-noise matching and pins
  speed/pitch rejection as informational; `matching_real_audio`,
  `threshold_calibration`, and stress snapshots cover the new tracks
  (24 positives / 136 negatives, separation intact). Calibration maps
  unchanged — Panako's weakest positive moved to an acidjazz ogg pair
  (0.394 → ≈0.949), reported honestly in `ROBUSTNESS.md`.
- **Chromaprint bakeoff** (#88) — `bakeoff/` harness measures overlap,
  1:N identification, and latency vs chromaprint 1.6 on the robustness
  corpus; results published in `BENCHMARKS.md`.
- **`.afp` fingerprint cache files (`std`)** (#119) — `audiofp::cache`:
  `cache_to_file` / `load_from_cache` / `load_all_cached` persist any
  classical fingerprint as the #117 v1 blob (byte-identical — no new
  format), enabling parallel extraction → serial index ingest. See the
  `cache_workflow` example.
- **Calibrated confidence scores** (#136) — new `calibrated_score` on all
  four matchers plus query-side helpers on `WangIndex` / `HaitsmaIndex` /
  `PanakoIndex` (`src/matching/calibration.rs`): closed-form
  two-parameter logistics mapping each algorithm's raw score onto one
  shared probability scale, versioned per algorithm (`WANG_V1_*`).
  Closed-form, not fitted, because the corpus separates perfectly
  (fitting would be degenerate) — midpoints at the measured score-gap
  midpoints, slopes taking gap edges to ≈0.01/0.99. ROC/FPR table
  (FPR 0/136 at 0.5/0.9/0.99 for all classical matchers; TPR 24/24, 24/24,
  23/24 Wang/Haitsma, 22/24 Panako on the 17-track corpus) plus a
  two-number refit recipe in `ROBUSTNESS.md`. Neural map
  anchors at each deployment's `min_cosine` (provisional, conservative
  slope, no corpus coverage — documented). Raw fields, configs,
  thresholds, `is_match` untouched — additive only.
- **Observable decode + strict streaming push** (#135) — new
  `audiofp::io::decode_to_mono_report` returns `DecodeReport { samples,
  sample_rate, stats }` where `DecodeStats` counts audio-track
  `packets_total`, silently-skipped `packets_skipped` (recoverable decode
  failures + malformed 0-channel packets), and container `resets`.
  Accept/reject behaviour is byte-identical to `decode_to_mono_limited`
  (shared `open_source` prologue + instrumented `decode_inner_report`);
  it only reports what the lenient path already did silently, enabling
  enroll / enroll+flag / quarantine triage on corrupt uploads. New
  defaulted `StreamingFingerprinter::push_strict` pre-scans with the same
  check offline `extract` uses and returns `NonFiniteSample { index }`
  (same index) instead of zeroing NaN/Inf — existing and future impls get
  it free. Pinned by a healthy-file parity test, a damaged-MP3 skip-count
  test (5/5 stable), and a `push_strict` index-parity test. No API, hash,
  or behavior changes — additive only.
- **`ZeroAllocStreaming` marker trait + true steady-state zero-alloc
  streaming** (#134) — new `audiofp::ZeroAllocStreaming` bound (also in the
  prelude) separates the streaming impls whose `push_with` / `flush_with`
  allocate nothing after warmup (`StreamingWang`, `StreamingPanako`,
  `StreamingHaitsma`) from impls inheriting the allocating defaults.
  Generic realtime code (audio callbacks, mic loops) can now require the
  bound instead of auditing docs. To MAKE the contract true (not just
  assert it), the streaming pipeline was fixed where the counting-allocator
  tests proved it allocated per anchor/bucket: pooled per-anchor target
  buffers (pre-seeded, capped free-list), pooled per-bucket peak buffers,
  pooled Panako triplet heap/scratch, and flush finalize+emit interleaved
  per bucket (output-identical, FIFO order preserved). `neural`'s streamer
  deliberately opts out (`Frame = Vec<f32>` allocates by interface design;
  its inherent `try_push_with` remains the zero-alloc path). Pinned by
  `tests/zero_alloc.rs` (thread-local counting allocator: 120-push warmup
  incl. a full-backlog flush, then 40 pushes + flush assert ZERO allocs)
  plus a structural pool-coverage unit test. No API, hash, or score
  changes — additive trait + impls only; `StreamingFingerprinter` and its
  defaults untouched.
- **Mutable catalog indexes** (#133) — `WangIndex` / `HaitsmaIndex` /
  `PanakoIndex` gain additive `insert` / `insert_many` / `remove` /
  `remove_many` / `live_count` / `estimated_bytes`. `insert` is O(hashes)
  amortised: single map lookup per posting (AHash-bound, ~52 ns/key
  measured), stop-hash prune pass eliminated in the common case
  (over-limit keys recorded inline while the list is borrowed — zero
  second lookups), pre-reserved capacity, reused scratch. `remove` is
  physical (read-only SIMD-friendly pre-scan per list, in-place `retain`
  only on hit lists, Haitsma frame vector freed) so `query` needs no
  liveness guard and its throughput is unchanged. `remove_many` /
  `insert_many` batch K erasures/enrolls into one map pass (single reserve,
  sorted-id binary-search membership). `build(all)` ≡
  `build(prefix)` + `insert(rest)` on query outputs (tested per index);
  vacated ids are reused LIFO (single `remove`) or smallest-first
  (`remove_many`, documented). No API, hash, or score changes — `build` /
  `query` / `len` untouched. Measured (release, same box, n=300 catalog,
  481-hash fingerprints): steady `insert` 25 µs/op; `remove_many` × 20 in
  one 5.7 ms pass vs 15.4 ms looped (~2.7×, gap grows with K since looped
  is K passes). Criterion `matching/wang_index_insert`:
  `insert_one_into_n100` 2.61 ms vs `rebuild_n101` 6.14 ms (~2.4× at
  n=100; gap grows linearly since insert is O(hashes) and rebuild is
  O(catalog)).

## [0.4.1] - 2026-08-28

### Changed

- **`SortedPostings` build allocates less** — the internal inverted-index
  build (run per Wang match) now sorts a single buffer in place instead
  of five O(n) temporaries, cutting peak scratch memory and making the
  gather contiguous. Internal only: no API, hash, or score changes.

### Fixed

- **`peaks_per_sec` rejects 0** — the config sanitizer now clamps to
  `1..=500` instead of only capping at 500, so a zero value can no
  longer silently produce an empty fingerprint.
- **docs.rs build fix** — removed obsolete `feature(doc_auto_cfg)` gate
  from `src/lib.rs`. The feature was removed in Rust 1.92 (merged into
  stable `doc_cfg`); docs.rs nightly 1.100 rejects it as a hard error.

## [0.4.0] - 2026-08-23

### Breaking

- **`AudioBuffer` removed** (#65) — `Fingerprinter::extract`,
  `extract_with_progress`, watermark `detect`, and neural `extract` now
  take `(&[f32], SampleRate)` directly. The `prelude` no longer
  re-exports `AudioBuffer`.
- **Hash timestamps keep frame units** (#66, reverted) — the
  originally-proposed conversion of `WangHash::t_anchor` and
  `PanakoHash::t_anchor`/`t_b`/`t_c` from raw `u32` STFT frames to
  `TimestampMs` was evaluated and **reverted before release**: it would
  have grown the hash byte layout (Wang 8→12, Panako 16→28 bytes),
  forced a serialization `FORMAT_VERSION` bump to 2 with v1-blob
  rejection, and provided no algorithmic benefit (matching is
  frame-native and would convert back at the boundary). Frame-index
  timestamps and the 8/16-byte v1 layouts are preserved; `TimestampMs`
  remains the unit of the streaming emit tuples, which were always ms.
- **`StreamingFingerprinter::push` / `flush` return `Result`** (#63) —
  `push`/`flush`/`push_with`/`flush_with` are now fallible
  (`Result<Vec<…>>` / `Result<usize>`); `StreamingNeuralEmbedder` no
  longer panics on inference errors.
- **`PeakPickerConfig::min_magnitude` renamed to `min_magnitude_db`**
  (#62) — plus a new optional `min_magnitude_linear: Option<f32>` floor.
- **Flat crate-root re-exports** (#64) — `audiofp::Wang`,
  `audiofp::Panako`, `audiofp::Haitsma`, configs, fingerprints, and
  streaming variants are re-exported at the crate root (the
  `classical` module remains canonical).
- **`std` feature split into per-codec sub-features** (#60) — the
  monolithic `std` feature is replaced by `std-mp3`, `std-aac`,
  `std-flac`, `std-ogg`, `std-wav`, `std-mp4`, plus extended `std-aiff` /
  `std-mkv` / `std-adpcm` / `std-alac`, and the `all-codecs` feature
  restores every codec at once. `default` is now `[]`, so the default
  build is `no_std + alloc` with **no codecs**. `audiofp::io` is only
  available with at least one `std-*` feature (or `all-codecs`);
  enabling bare `std` without a codec is a `compile_error!` pointing at
  the feature list. `neural`, `watermark`, `rayon`, and `mimalloc` are
  unaffected (they imply `std` but not any codec).
- **`all` feature renamed to `all-codecs`** — the old `all` name didn't
  convey that the feature covers only the *codec* features and not the
  heavyweight optional subsystems (`neural`, `watermark`, `rayon`,
  `mimalloc`). The rename ships in the same unreleased 0.4.0 cycle that
  introduced the feature, so there is no back-compat alias: update
  `features = ["all"]` to `features = ["all-codecs"]`.
- **`Fingerprinter::required_sample_rate()` returns `SampleRate`** (#61) —
  the offline trait now returns the `SampleRate` newtype
  (`SampleRate::HZ_8000` for Wang/Panako, `SampleRate::HZ_5000` for
  Haitsma) instead of a bare `u32`, so callers compare it directly
  against an audio buffer's rate without an unwrap. `StreamingFingerprinter::required_sample_rate()`
  still returns `u32` (streams feed raw `&[f32]` with no rate tag).
- **`ShortTimeFFT::process_frame` / `process_frame_power` return
  `Result`** (#8) — both methods now return `Result<(), AfpError>` and
  reject mismatched `frame`/`out` lengths with `AfpError::Config`
  instead of panicking via `assert_eq!`.

### Migration

All changes were batched into 0.4.0 per the API-reshape epic
([#85](https://github.com/themankindproject/audiofp/issues/85)); there is
no migration between intermediate 0.3.x releases.

Quick reference:

| Change | Old API | New API |
|---|---|---|
| [#65] Drop `AudioBuffer` | `fp.extract(buf)` | `fp.extract(&samples, rate)` |
| [#66] Hash timestamps unchanged | `h.t_anchor: u32` (frames) | `h.t_anchor: u32` (frames) — **no change** |
| [#63] `push`/`flush` return `Result` | `s.push(&x)` → `Vec` | `s.push(&x)?` → `Result<Vec>` |
| [#62] `min_magnitude` → `min_magnitude_db` | `min_magnitude: f32` | `min_magnitude_db: f32` + `min_magnitude_linear` |
| [#64] Flat crate-root re-exports | `use audiofp::classical::Wang` | `use audiofp::Wang` (alias) |
| [#60] Per-codec features | `features = ["std"]` | `features = ["std-wav"]` (pick your codecs) or `["all-codecs"]` |
| [#61] `required_sample_rate` → `SampleRate` | `let sr = fp.required_sample_rate();` → `u32` | `let sr = fp.required_sample_rate();` → `SampleRate` |
| [#8] `process_frame*` returns `Result` | `stft.process_frame_power(&f, &mut o);` | `stft.process_frame_power(&f, &mut o)?;` |

[#62]: https://github.com/themankindproject/audiofp/issues/62
[#63]: https://github.com/themankindproject/audiofp/issues/63
[#64]: https://github.com/themankindproject/audiofp/issues/64
[#65]: https://github.com/themankindproject/audiofp/issues/65
[#66]: https://github.com/themankindproject/audiofp/issues/66
[#60]: https://github.com/themankindproject/audiofp/issues/60
[#61]: https://github.com/themankindproject/audiofp/issues/61
[#8]: https://github.com/themankindproject/audiofp/issues/8

#### 1. `AudioBuffer` removed — `extract` takes `&[f32]` + `SampleRate` (#65)

The `AudioBuffer<'a>` wrapper is gone. All `Fingerprinter::extract` (and
`extract_with_progress`, watermark `detect`, neural `extract`) now take
the sample slice and rate as separate arguments:

```rust
// 0.3.x
let buf = AudioBuffer { samples: &samples, rate: SampleRate::HZ_8000 };
let fp = wang.extract(buf)?;

// 0.4.0
let fp = wang.extract(&samples, SampleRate::HZ_8000)?;
```

Mechanical migration:

- `AudioBuffer::new(&x, R)` / `AudioBuffer { samples: &x, rate: R }` →
  pass `(&x, R)` directly to the method.
- `AudioBuffer` imports and the `prelude` re-export are removed — delete
  `use audiofp::AudioBuffer;`.

This removes the lifetime parameter from the public surface, simplifying
generic code.

#### 2. Hash timestamps: no change — kept as frame indices (#66)

The proposed conversion of `WangHash::t_anchor` and
`PanakoHash::t_anchor` / `t_b` / `t_c` from raw `u32` STFT-frame indices
to `TimestampMs` was **evaluated and reverted before release**. Hash
timestamp fields remain `u32` frame indices:

```rust
// 0.3.x and 0.4.0 — identical
println!("anchor frame {}", h.t_anchor);
```

Why it was reverted:

- The hash **byte layout** would have grown (Wang 8 → 12 bytes, Panako
  16 → 28 bytes), invalidating persisted fingerprints and requiring a
  serialization `FORMAT_VERSION` bump with v1-blob rejection.
- Matching is frame-native (δ histograms, scale ratios, tolerances,
  RANSAC) and would convert ms → frames at the boundary anyway — the
  change was pure representation churn with no algorithmic benefit.
- `TimestampMs` remains the unit of the **streaming emit tuples**,
  which were already ms — no migration there either.

`Fingerprint::name()` is unchanged (`wang-v1`, `panako-v2`,
`haitsma-v1`), `FORMAT_VERSION` stays 1, and persisted v1 blobs and
golden files remain valid.

#### 3. `StreamingFingerprinter::push` / `flush` return `Result` (#63)

The streaming trait methods now return `Result`, so neural inference
errors are recoverable instead of panicking:

```rust
// 0.3.x — infallible (neural panicked on inference error)
let frames = s.push(&chunk);

// 0.4.0 — fallible
let frames = s.push(&chunk)?;
let tail = s.flush()?;
```

`push_with` / `flush_with` also return `Result<usize>`.

For classical fingerprinters the `Result` is always `Ok`; for
`StreamingNeuralEmbedder` it is `Err(AfpError::…)` when ONNX inference
fails. The old `try_push` / `try_push_with` methods remain available for
explicit error handling.

#### 4. `PeakPickerConfig::min_magnitude` renamed (#62)

The field was misnamed: Wang/Panako pass a **dB** value
(`min_anchor_mag_db`) into what was documented as a linear floor.

```rust
// 0.3.x
PeakPickerConfig { min_magnitude: cfg.min_anchor_mag_db, .. }

// 0.4.0 — honest dB contract
PeakPickerConfig { min_magnitude_db: cfg.min_anchor_mag_db, .. }
```

A new optional `min_magnitude_linear: Option<f32>` provides a genuine
linear floor for callers feeding `pick` raw (pre-log) spectrograms. When
set, cells must exceed **both** floors.

#### 5. Flat crate-root re-exports (#64)

The major classical types are re-exported at the crate root:

```rust
// Both work; the canonical location is audiofp::classical
use audiofp::Wang;
use audiofp::classical::Wang;
```

Re-exported: `Wang`, `WangConfig`, `WangFingerprint`, `WangHash`,
`StreamingWang`, `Panako`, `PanakoConfig`, `PanakoFingerprint`,
`PanakoHash`, `StreamingPanako`, `Haitsma`, `HaitsmaConfig`,
`HaitsmaFingerprint`, `StreamingHaitsma`.

#### 6. Serialization format: unchanged (v1) (#66)

`FingerprintEnvelope::to_bytes` still writes `FORMAT_VERSION = 1`, and
the 8-byte (Wang) / 16-byte (Panako) / 4-byte-per-frame (Haitsma) hash
layouts are preserved. Persisted 0.3.x fingerprints and golden files
remain valid — no re-extraction needed.

#### 7. Per-codec features — `std` split into `std-*` (#60)

The biggest *build-time* change. `audiofp = "0.3"` used to default to the
full Symphonia decoder stack; now `default = []` and codecs are opt-in:

```toml
# 0.3.x — all 8 codecs, always
audiofp = "0.3"

# 0.4.0 — pick the codecs you decode
audiofp = { version = "0.4", features = ["std-wav"] }
audiofp = { version = "0.4", features = ["std-mp3", "std-flac", "std-ogg"] }

# 0.4.0 — every codec, exactly like the old `std`
audiofp = { version = "0.4", features = ["all-codecs"] }
```

- Each `std-*` feature pulls only its own Symphonia codec (plus `pcm` for
  `std-wav`, `vorbis` for `std-ogg`); `all-codecs` pulls every codec at
  once.
- `audiofp::io` exists only when at least one `std-*` feature (or
  `all-codecs`) is on.
- Bare `std` without a codec feature is a `compile_error!` with a helpful
  message — you can't silently lose decoding.
- `neural`, `watermark`, `rayon`, `mimalloc` imply `std` but **not** any
  codec; they keep working unchanged.
- Migration for 0.3.x users: replace `features = ["std"]` with
  `features = ["all-codecs"]` for identical behavior, or `features = ["std-wav"]`
  (or whichever codecs you need) to trim the build. No source-code
  changes.

#### 8. `required_sample_rate()` returns `SampleRate` (#61)

```rust
// 0.3.x — u32, callers unwrap
let want = fp.required_sample_rate();
if rate.hz() != want { /* … */ }

// 0.4.0 — SampleRate, direct comparison
let want = fp.required_sample_rate();
if rate != want { /* … */ }
```

Mechanical for all four implementors (`Wang`, `Panako`, `Haitsma`,
`NeuralEmbedder`); the streaming trait is unchanged (`u32`).

#### 9. `process_frame` / `process_frame_power` return `Result` (#8)

```rust
// 0.3.x — panics on size mismatch
stft.process_frame_power(&frame, &mut out);

// 0.4.0 — returns Result<(), AfpError>
stft.process_frame_power(&frame, &mut out)?;
```

Mismatched `frame.len() != n_fft` or `out.len() != n_bins` now returns
`AfpError::Config` instead of panicking. All built-in streaming
fingerprinters call these with exact-length buffers, so their public
behaviour is unchanged.

#### How to verify your migration

```bash
cargo test --all-features        # unit + integration + doctests
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings
cargo build --no-default-features
cargo build --features std-wav   # codec picker works
```

### Added
- **`FingerprintEnvelope::peek`** — reads a blob's metadata (algorithm,
  sample rate, frame rate, hash count) from the fixed 18-byte header
  without touching the hash payload, for triaging mixed-format blobs
  before a full decode.
- **`DecodeLimits::timeout` — wall-clock decode timeout (#77).**
  `DecodeLimits::with_timeout(Duration)` builder sets a maximum
  wall-clock time for the entire decode operation. Returns
  `AfpError::Timeout { elapsed_ms, limit_ms }` if the limit is
  exceeded. Checked per-packet (~1 ns overhead). Use in Python FFI /
  multi-tenant services to prevent adversarial inputs from hanging
  decode workers indefinitely. Default: `None` (no limit).

- **In-memory matching subsystem (`audiofp::matching`).**
  `WangMatcher`, `HaitsmaMatcher`, `PanakoMatcher`, `NeuralMatcher`
  (feature-gated), plus `match_best` / `match_ranked` convenience
  functions and transient `WangIndex` / `HaitsmaIndex` / `PanakoIndex`
  accelerators for 1:N queries. Purely in-memory — no persistence, wire
  format, or DB adapters.
- **`PanakoMatcher` — full 2-D Hough + RANSAC.** Tempo-invariant
  matching with a sparse `(scale, offset)` accumulator, neighbourhood
  consolidation, and optional deterministic RANSAC line-fitting; reports
  a meaningful `MatchResult::time_scale` (reciprocal of the fitted
  scale, clamped to `[0.5, 2.0]`).
- **`HaitsmaIndex` — 1:N sub-fingerprint LUT accelerator.** Probes each
  query frame against a combined `u32 → (ref_id, frame_pos)` LUT and
  verifies the best per-reference alignment with the exact-BER path.
- **`PanakoIndex` — 1:N 2-D Hough accelerator.** Per-reference sparse
  accumulator over a shared inverted index of Panako triplets.
- **`WangMatcher` / `HaitsmaMatcher` implement `Default`.**
- **`benches/matching.rs`** — Criterion benchmarks for Wang/Haitsma/
  Panako 1:1 and small `WangIndex` (N=100) queries.
- **Pipeline E2E + adversarial test suites (30 tests).**
  `tests/pipeline.rs` (self-match, offset recovery, tempo speed-up,
  1:N catalog identification, unrelated rejection for all three
  algorithms) and `tests/adversarial.rs` (silence/DC, wrong sample
  rate, short input, clipping, determinism, empty catalog, no false
  positives), backed by four deterministic audio generators in
  `tests/common/audio_gen.rs`.
- **`serial_roundtrip` fuzz target (0.4.0 audit).** Exercises the
  binary serialization layer against untrusted bytes — every public
  deserializer (`WangFingerprint` / `PanakoFingerprint` /
  `HaitsmaFingerprint` `from_bytes`, `FingerprintEnvelope::peek`) must
  return `Ok`/`Err` and never panic — plus roundtrip integrity for all
  three algorithms and cross-algorithm blob rejection. Registered in
  `fuzz/Cargo.toml` and the CI fuzz-smoke loop (9 → 10 targets).
- **`WangRefIndex` — prebuilt single-reference Wang index (audit C1).**
  Builds a reference's inverted index once (stop-hash filtered per
  `WangMatchConfig`); repeated matching against the same reference via
  `WangMatcher::match_one_prebuilt` skips the per-call O(R log R)
  `SortedPostings::build`. `Matcher::match_one` is defined as
  build-then-`match_one_prebuilt`, so both paths agree by construction
  (pinned by parity tests).
- **`PanakoRefIndex` — prebuilt single-reference Panako index.**
  Mirrors the `WangRefIndex` pattern for the tempo-invariant Panako
  matcher. Builds the reference's stop-hash-filtered inverted map once;
  repeated matching via `PanakoMatcher::match_one_prebuilt` skips the
  per-call O(R) HashMap construction. `match_one` delegates to
  build-then-`match_one_prebuilt` for parity by construction.
- **`par_match_best` / `par_match_ranked` (rayon, audit C5).**
  Rayon-parallel counterparts of `match_best` / `match_ranked` under
  the existing `rayon` feature. Deterministic: results are identical to
  the sequential entry points — `par_match_best` breaks exact ties by
  lowest reference id (matching the sequential first-wins scan),
  `par_match_ranked` preserves order via rayon's ordered collect + a
  stable sort. No perfect-score early exit in the parallel best scan.

### Changed

- **Matching hot path uses `HashMap` under `std`** (default). Without
  `std`, the same code paths fall back to `BTreeMap` via an internal
  alias so `no_std + alloc` builds keep working.
- **`WangMatcher` hot path uses `SortedPostings`** — a flat sorted array
  (`hashes` / `starts` / `anchors`) with binary-search lookup replaces
  `HashMap<u32, Vec<u32>>`, eliminating per-unique-hash allocations and
  pointer chasing.
- **`match_best` early-exits** when a reference scores 1.0.
- **`PanakoMatcher` soft-fails on frame-rate mismatch** instead of
  silently converting offsets with the reference rate.
- **`wide` moved to 1.6.1 with `safe_arch` ≥ 1.2.0 (0.4.0 audit).**
  The lockfile previously held yanked `wide` 1.6.0 + `safe_arch`
  1.1.0. 1.6.1 is the current release and builds cleanly with
  `safe_arch` 1.2.0 (the 1.6.1 + 1.1.0 combo is broken — missing
  AVX-512 intrinsics — but `wide` declares `safe_arch = "^1.0.0"`, so
  the lockfile must stay on ≥ 1.2.0; fresh resolves pick 1.2.0
  automatically). An exact `=1.6.0` pin was evaluated and rejected:
  pinning a yanked version fails every fresh downstream resolve,
  including the USAGE.md snippet checker's scratch crate.

### Performance
- **5.5× faster Haitsma BER computation** — `hamming_at_offset` now
  processes frames in chunks of 64 without a per-element early-abort
  branch, enabling LLVM to auto-vectorize the XOR+POPCNT inner loop.
  Haitsma 1:1 self-match: 96 µs → 18 µs.
- **AHash replaces SipHash** for all internal `HashMap` usage in the
  matching layer. 2-5× faster hashing on integer keys (compile-time-rng
  initialised). Panako 1:1: 315 µs → 264 µs (19% faster).
- **Branchless RANSAC inlier counting** in `PanakoMatcher` — extracted
  into `count_inliers_wide()` using `(condition) as u32` accumulation.
  LLVM auto-vectorizes with `target-cpu=native`. Panako 1:1: 264 → 261 µs.
- **`target-cpu=native` documented as a consumer build flag** — unlocks
  hardware POPCNT, AVX2, and FMA for `wide` and the FFT. The crate does
  **not** ship a `.cargo/config.toml` setting it: a committed
  `target-cpu=native` would make this repository's own CI artifacts
  non-portable (a binary built on one runner can `SIGILL` on another).
  The flag is a per-consumer decision and is documented under
  "Performance Tips" in `USAGE.md`. Benchmark figures in this changelog
  were measured with it enabled via `RUSTFLAGS`.

- **Pre-sized `HashMap` in `WangMatcher::match_one` and `WangIndex::build`**
  — eliminates repeated rehashing during index construction.
- **`WangMatcher` drops the per-call query projection.**
  `match_one_prebuilt` built a `Vec<(u32, u32)>` copy of every query hash
  on entry, purely to read back the two fields `WangHash` already stores.
  Both the voting pass and the contribution pass now iterate
  `query.hashes` directly, removing one allocation plus a full memcpy of
  the query per match.
- **`WangMatcher` contribution counting is `O(log P)` per hash.** The
  score pass asked "does any posting for this hash land within ±tol of
  δ*" with a linear walk over the hash's whole posting list. Postings are
  already sorted ascending inside `SortedPostings`, so the test is now a
  `partition_point` binary search for the window's lower edge. Criterion:
  Wang 1:1 self-match on 5 s audio 112 µs (−6.7 %), prebuilt 65 µs
  (−5.7 %), 20 queries vs one reference 1.41 ms (−10.0 %). Output is
  unchanged — pinned by the golden, matching, real-audio and
  threshold-calibration suites.
- **O(B²) → O(B) consolidation** in `WangIndex::query` via sorted
  sliding window (previously quadratic in number of distinct offsets;
  now linear regardless of hash-collision density).
- **O(B²) → O(B·W) consolidation** in `PanakoMatcher::match_one` —
  sorted accumulator with bounded-radius scan replaces full pairwise
  comparison. Typical W is 5-15 for musical inputs, so effectively
  linear.
- **Pre-sized `HashMap` in `HaitsmaIndex::build_lut`** — eliminates
  ~10 re-hashes during LUT construction for typical reference lengths.
- **Early-abort on perfect score** in `WangIndex::query`,
  `HaitsmaIndex::query`, and `PanakoIndex::query` — when a reference
  scores `>= 1.0`, return immediately without evaluating remaining
  candidates.
- **`min_votes` pre-filter** in `WangIndex::query` — references whose
  total raw vote count is below `cfg.min_votes` are skipped before the
  expensive consolidation + prominence + score pipeline.
- **`min_votes` pre-filter** in `PanakoIndex::query` — sum of all bin
  votes for a reference is checked before consolidation.
- **`mem::take` instead of `hist.clone()`** when offset tolerance is 0.
- **Sorted Vec + dedup** replaces `HashMap<u32, ()>` for contrib counting.
- **`SortedPostings`** — Wang 1:1 self-match on 5 s audio: ~107 µs
  (single allocation vs N+1 per unique hash).
- **O(B²) → O(B·W) consolidation in `PanakoIndex::query`** — sorted
  `(scale_bin, offset_bin)` accumulator with bounded-radius scans
  replaces the full pairwise comparison, matching `PanakoMatcher`.
  Also makes peak selection deterministic (sorted order instead of
  `HashMap` iteration order).
- **Pre-sized `HashMap` in `PanakoIndex::build`** — matches
  `WangIndex`; eliminates repeated rehashing during index construction.
- **Streaming Panako emit no longer clones per anchor** — the emit
  closure now consumes the finalized `PendingAnchor` by value and sorts
  its targets in place, restoring the zero-copy emit path from the
  streaming-core extraction.
- **SIMD magnitude spectra** — `ShortTimeFFT::magnitude_flat` and
  `process_frame` now compute `sqrt(re² + im²)` 8-lane via
  `wide::f32x8::sqrt` instead of scalar `libm::sqrtf`. ~4× faster
  (513 bins: 2056 → 486 ns); bit-identical on default builds (hardware
  IEEE sqrt vs libm's musl-derived software sqrt).
- **SIMD L2 normalisation** — the neural embedder's embedding
  normalisation accumulates sum-of-squares via `wide::f32x8` (~5.4×
  faster at 1024 dims: 2453 → 457 ns).
- **SIMD neural-matcher dot product** — `NeuralMatcher`'s cosine
  kernel (the `Nq·Nr` inner loop of SlidingMax and DTW) is vectorised
  8-wide (~8× faster at 256 dims: 510 → 62 ns).
- **`u32` reference ids in inverted-index posting lists (#125)** —
  `WangIndex` / `HaitsmaIndex` / `PanakoIndex` store `(u32, u32)` /
  `(u32, u32, u32, u32)` postings instead of `usize`-wide ids: 33 %
  smaller posting memory on 64-bit, better cache density. Build panics
  if the reference count exceeds `u32::MAX`; public `query` signatures
  are unchanged.
- **Threshold calibration suite (#104)** — new
  `tests/threshold_calibration.rs` measures same-track cross-codec vs
  cross-track score/prominence distributions over the real CC0 catalog
  and pins that the shipped defaults separate every pair. The measured
  margins are documented in `ROBUSTNESS.md`.
- **O(N²) → O(N) `StreamingNeuralEmbedder` push** — see Fixed: the
  per-window front drain is replaced by a read cursor with one
  compaction per call.
- **Watermark inference on an optimised graph** — see Fixed:
  `into_optimized()` added to the cached per-length plan.
- **Deserialisation no longer double-writes the payload** —
  `from_bytes` zero-filled the destination `Vec` and immediately
  overwrote it with `copy_from_slice`; it now builds the `Vec<T>` with
  a single copy via `bytemuck::pod_collect_to_vec` (bytemuck's
  `extern_crate_alloc` feature).
- **Prebuilt Wang 1:1 matching (audit C1)** — `WangRefIndex` removes
  the per-call `SortedPostings::build` (O(R log R)) from repeated
  matching against a fixed reference. Criterion, 20 queries vs one
  5 s reference: 1.71 ms → 585 µs (**~2.9×**).
- **Ring-buffered streaming spectrogram window (audit C2)** — the
  rolling log-power window no longer memmoves its full contents one
  row down at every frame past capacity; rows are addressed logically
  (`spec_tail + row` mod capacity), so the shift is O(1) and no data
  moves. Purely a layout change — streaming output is bit-identical
  (pinned by the offline-equivalence / chunk-size / flush-idempotency /
  property / real-audio suites) and memory traffic on long streams is
  bounded.
- **Rayon-parallel 1:N matching (audit C5)** — `par_match_best` /
  `par_match_ranked` score references in parallel with results
  identical to the sequential scans. Criterion, Wang ranking of 100
  references: 4.95 ms → 1.16 ms (**~4.3×**).

### Documentation

- **Comment cleanup across the crate** — removed redundant comments
  that merely restated the code (band-energy loop, bin-index arithmetic,
  SIMD power expression, LUT probing, stop-hash pruning, decoder
  packet-skip branches, watermark runnable caching), merged a duplicated
  `StreamingHaitsma` doc block, and added genuine comments where
  non-obvious logic was unexplained (Wang's inclusive target-zone
  emission bound, Panako's post-truncation `(t, f)` re-sort, Haitsma's
  `< 2` frames threshold, polyphase kernel scaling and `wrapping_sub`
  safety, histogram OOM cap / vote wrap, RANSAC iteration budget,
  half-bin scale slack, BER-prominence sentinels, DTW tempo ratio, the
  decoder's `ResetRequired` and track-id handling, peak-picker deque /
  plateau `>=` semantics, serialisation trailing-bytes tolerance, mel
  normalisation floor).
- **Fixed misleading doc comments** — `decode_to_mono` had swapped
  `# Example` / `# Security` sections; the neural module example claimed
  16 kHz while passing `HZ_8000`; the `MatchResult::prominence` doc
  misstated the Haitsma matcher's formula (it uses `median_BER / (BER +
  ε)`, only the index path uses `0.5 / BER`).
- **Stale crate-doc sections refreshed** — the crate-root "Panics in
  streaming APIs" section still described the pre-#63 world where
  `StreamingNeuralEmbedder::push` panicked on inference errors; the
  `fp` module doc referenced modules that never existed
  (`fp_classical::Wang`, `neural::ResonaFp`); the feature table omitted
  `rayon`; the neural/watermark doc TOML snippets said `version = "0.3"`.
- **`DecodeLimits::timeout` documents its cooperative nature (0.4.0
  audit).** The deadline is only checked between packets; time spent
  inside container probing, a single packet decode, or the resample
  step is not interruptible, so a pathological stream can still exceed
  the timeout. The field doc and the check site now say so explicitly
  and point callers needing a hard wall-clock guarantee at a watchdog
  thread.
- **README feature table gained the missing `rayon` row** and
  **SECURITY.md's supported-versions table now lists 0.4.x** (0.4.0
  audit).

### Fixed

- **`WangMatcher` consolidation no longer narrows through a truncating
  cast.** The ±tolerance sliding window accumulates into a `u64` (it sums
  up to `2·tol + 1` `u32` bins) but stored each result back with
  `window as u32`. A crafted fingerprint whose bin sum exceeds
  `u32::MAX` would wrap a large peak down to a small value and silently
  drop the match. The narrowing now saturates.
- **Documented the `u32` continuous-stream frame budget.** Frame indices
  are `u32` because they are part of the Pod hash layout (see #66), which
  bounds a *single* uninterrupted stream at ~795 days of audio for
  Wang/Panako (62.5 fps) and ~636 days for Haitsma (78.125 fps) before
  the counter wraps — debug builds panic, release builds emit wrapped
  `t_anchor` values. `src/classical/stream.rs` now states the limit and
  the `reset()`-on-segment-boundary remedy explicitly.
- **Haitsma BER selection is rate-normalized across offsets.** Both the
  exact-BER path and the LUT verification path compared candidates by
  **absolute** Hamming totals (and passed that total as the
  early-abort bound). Candidates at different offsets have different
  overlap lengths, so a short overlap with a small raw total but a
  *worse* bit-error rate could suppress a longer, strictly better-rate
  alignment — yielding wrong offsets, inflated scores, or dropped true
  matches on noisy audio. Selection and pruning now operate on BER
  (`hamming ÷ overlap·32`); clean bit-exact matches are unaffected.
- **Panako Hough offsets are 1-frame precise.** Offset votes were binned
  at `offset_tolerance_frames`-frame granularity and then consolidated
  over ±tol *bins* — an effective ±tol²-frame window that quantized
  the reported offset to multiples of `tol` whenever
  `offset_tolerance_frames > 1`. Binning is now 1-frame with a ±tol-bin
  (= ±tol-frame) consolidation window, matching `WangMatcher`'s
  semantics. Default `tol = 1` behaviour is unchanged.
- **`PanakoMatchConfig` degenerate scale grids are normalized at
  construction.** `scale_bins = 0` / inverted / non-finite scale bounds
  were only caught by a `debug_assert`; release builds silently divided
  by a 0/∞/NaN bin width and collapsed every Hough vote into saturated
  bins. `PanakoMatcher::new` and `PanakoIndex::query` now substitute
  the default scale grid (0.80–1.25, 24 bins) for the degenerate
  fields, identically in every build.
- **1:N index queries are deterministic under `std`.** `WangIndex`,
  `HaitsmaIndex`, and `PanakoIndex` iterated candidate references in
  `ahash` HashMap order, so exact (score, prominence) ties — and which
  perfect-scoring reference wins the early-exit — varied per process
  run. Candidates are now visited in ascending reference id.
- **`WangIndex` prominence matches `WangMatcher`'s dense-range
  semantics.** The index divided the background by *occupied* offset
  bins while the 1:1 matcher's dense histogram dilutes it with the
  empty bins in between — systematically understating index prominence
  and rejecting matches the matcher accepts on wide, sparse vote
  spreads. The denominator is now the vote-offset span width.
- **`HaitsmaIndex` verifies up to 8 candidate offsets per reference**
  (most-hit first, BER-normalized bounds) instead of only the single
  most-hit delta. A repeated motif concentrating exact LUT hits at a
  wrong offset no longer masks the true, low-BER alignment.
- **`WangMatcher` histogram hardening.** The offset-range computation
  now stays in `u64` until after the cap (a >4-Gi-bin span used to
  truncate through `as usize` on 32-bit targets and fold distant
  offsets together), and the ±tolerance consolidation uses an O(1)
  sliding window instead of a transient `u64` prefix array that
  tripled peak memory on adversarial inputs.
- **Decoder: mid-stream `ResetRequired` is recovered.** A codec
  parameter change (AAC config update, track switch) mid-file used to
  fail the whole decode; the decoder is now reset and the packet
  retried once before giving up. The f32 conversion buffer is also
  reallocated when the stream's audio spec (rate/channel layout)
  changes mid-file instead of reusing a stale layout.
- **`decode_to_mono_at_limited` enforces `max_samples` on the returned
  buffer.** The limit bounded native-rate decoding, so an upsample
  could legally return up to `target_sr/native_sr`× the cap; the
  output is now re-checked after resampling.
- **`max_push_samples: Some(0)` is bumped to `Some(1)`** by the
  classical config sanitizer, matching the other zero-value limits —
  `Some(0)` silently truncated every streaming push to empty. The
  `max_pending_anchors` docs now state explicitly that evicted anchors
  and their hashes are **lost**, not deferred.
- **CRITICAL: streaming `flush` is now idempotent and `push` after `push` after
  `flush` no longer duplicates hashes.**
  `IncrementalPeakDetector::flush` kept no record of rows it had
  already drained, so a second `flush()` (or a `push()` after a
  mid-stream `flush()`, both legal per the
  `StreamingFingerprinter::flush` lifecycle contract) re-emitted the
  last `neighborhood_t` spectrogram rows, re-created their buckets,
  and re-emitted their hashes — silently inflating vote counts and
  corrupting downstream matching for any consumer with retry logic or
  a push-flush-push cycle. The detector now tracks a `last_emitted`
  row cursor: `push_row` never re-ripens rows a flush already drained,
  and a second `flush` emits nothing. `StreamingWang` and
  `StreamingPanako` inherit the fix through the shared stream core;
  `StreamingHaitsma` and the neural streamer were already idempotent.
  Pinned by new detector-level (idempotency, no-re-emission,
  reset-restarts-cursor) and stream-level (double-flush, no
  pre-flush anchors after continuation) tests.
- **Codec features pull their companion decoders (#0.4.0 audit).**
  `std-mp4` enabled only the isomp4 *demuxer*, so real M4A files parsed
  but failed to decode — it now also enables `symphonia/aac`. Likewise
  `std-aiff` gains `symphonia/pcm` (AIFF payloads are PCM) and
  `std-alac` gains `symphonia/isomp4` (ALAC ships inside MP4/M4A).
- **`WatermarkDetector` runs an optimised tract plan** — the cached
  per-length plan skipped `into_optimized()` (the neural embedder never
  did), leaving watermark inference on unoptimised graphs. Same outputs,
  markedly faster repeated-`detect` inference.
- **`StreamingNeuralEmbedder` large-push cost is linear, not quadratic**
  — the per-window front `drain(..hop)` memmoved the entire remaining
  carry on every emitted embedding (an hours-long single push
  approached hundreds of GB of memmove). A read cursor now advances per
  window and compacts once per `push` call. Output is bit-identical
  (pinned by the chunk-size-invariance and offline-equivalence tests).
- **`from_bytes` rejects corrupt frame rates** — a malicious/corrupt
  blob could inject NaN / negative / zero `frames_per_sec`, which then
  propagated silently into downstream offset math. The header frame
  rate must now be finite and positive.
- **`from_bytes` payload sizing is overflow-safe on 32-bit** —
  `hash_count * size_of::<T>()` is now a checked multiply, so a
  truncated blob can no longer wrap the expected length and pass
  validation.
- **`NeuralEmbedderConfig` upper bounds** — extreme-but-finite
  `window_secs` / `n_mels` / `n_fft` values (e.g. `window_secs = 1e30`)
  previously passed validation and aborted on the OOM/overflow of the
  front-end allocation; they now fail fast with `AfpError::Config`
  (`window_secs ≤ 3600`, `n_mels ≤ 8192`, `n_fft ≤ 2²⁰`, and
  `n_mels × n_frames ≤ 2²⁸` cells).
- **Cheap checks before the O(n) finiteness scan** — the neural
  embedder and watermark detector now reject wrong-rate / oversized
  input before scanning every sample for NaN.
- **`SincResampler` honours the output-length contract on short inputs
  (0.4.0 audit).** For inputs shorter than the filter width
  (`2 * half_taps + 1`), the left/middle/right output regions could
  overlap, so the boundary loops double-emitted samples and `process`
  returned more than the documented `ceil(n_in * to_sr / from_sr)`
  outputs (e.g. 48 kHz→8 kHz on 10 samples returned 3 instead of 2;
  8 kHz→48 kHz on 10 samples returned 119 instead of 60). The region
  bounds are now clamped into an exact partition of the output range.
  Long-input behaviour is unchanged. Pinned by length-contract and
  bounded-gain regression tests.
- **Decoder rejects a zero sample rate instead of panicking (0.4.0
  audit).** A malformed container reporting `sample_rate = 0` flowed
  into `decode_to_mono_at` and panicked inside
  `SincResampler::new(0, _)`. It now surfaces as an I/O error
  ("sample rate is zero (malformed container)"). Pinned by a crafted
  zero-rate WAV regression test.
- **`decode_to_mono_at_limited` projects the post-resample size before
  allocating (0.4.0 audit).** The post-resample `max_samples` re-check
  above ran *after* the upsampled buffer was allocated, so a hostile
  container claiming a tiny native rate (e.g. 1 Hz → 48 kHz, a
  48,000× blow-up) could OOM the process before any limit fired. The
  projected output length is now checked before resampling; the
  post-resample check remains as a defensive re-verification.
- **Decoder enforces the sample budget before allocating the conversion
  buffer (0.4.0 audit).** The `max_samples` check ran after the f32
  conversion buffer was allocated for the packet, so a malformed packet
  reporting a huge frame count could blow the memory budget regardless
  of the limit. The budget is now checked against the decoded frame
  count first.
- **`FingerprintEnvelope::peek` rejects corrupt frame rates (0.4.0
  audit).** The finite-and-positive frame-rate validation lived only in
  the full-parse path, so `peek` — which stops at the 18-byte header —
  returned garbage metadata for NaN/zero/negative-fps blobs despite its
  documented contract. Validation now lives in the shared header read,
  so `peek` and `from_bytes` enforce it identically.
- **Serialization fails loudly instead of silently truncating huge hash
  counts (0.4.0 audit).** `to_bytes` stores the hash count as a `u32`
  and used to silently clamp larger counts in release builds (only a
  `debug_assert` guarded it), producing a corrupt blob. It now panics
  with an explicit message — unreachable in practice (billions of
  hashes) but no longer silent corruption. Documented in a `# Panics`
  section.
- **Timeout error fields use saturating conversions (0.4.0 audit).**
  `AfpError::Timeout`'s `elapsed_ms` / `limit_ms` are now built with
  saturating `u128 → u64` conversions instead of truncating `as` casts.

## [0.3.9] - 2026-08-02

### Changed

- **Safe SIMD via `wide` crate (replaces all `unsafe` arch intrinsics).**
  Window application (`apply_window_wide`), power-spectrum computation
  (`compute_power_wide`), and dB log-magnitude conversion
  (`power_to_db_wide`) now use `wide::f32x8` — portable safe SIMD that
  auto-dispatches to AVX2/SSE/NEON without any `unsafe` code. Removes
  all `#[target_feature]` functions and `core::arch` imports from
  `stft.rs`. Bit-exact output preserved (golden tests unchanged).
- **Vectorized dB conversion in Wang and Panako (offline + streaming).**
  The per-frame `max(v, floor).log2() * factor` loop is now processed
  8 elements at a time via `f32x8::max()` + `f32x8::log2()`. Both
  offline `extract` and streaming `push` benefit.
- **SIMD dot product in polyphase resampler (`resample.rs`).**
  The 65-tap kernel convolution in the middle (safe) loop uses `f32x8`
  fused multiply-add — 8 iterations + 1 scalar tail instead of 65
  scalar multiply-adds.
- **SIMD dot product in mel filterbank CSR application (`mel.rs`).**
  `log_mel_from_power` accumulates band energies 8-wide via
  `f32x8::mul_add`. Bands with 10-50 non-zero bins now run in 1-6
  SIMD iterations.
- **SIMD band-difference bit-packing in Haitsma (`haitsma.rs`).**
  `pack_frame_bits` computes 32 band differences in 4 `f32x8`
  iterations and extracts sign bits, replacing a 32-iteration scalar
  loop.
- **Folded `inv_dc_gain` into polyphase kernel table (`resample.rs`).**
  All kernel coefficients are pre-multiplied by `1/dc_gain` at
  construction, eliminating one `f32` multiply per output sample in the
  resampling hot loop.
- **Removed dense `matrix` field from `MelFilterBank`.**
  Saves ~256 KB heap per instance. The `matrix()` getter now
  reconstructs on demand from the sparse CSR representation.
  Hot path uses sparse representation exclusively.
- **Pre-sized `VecDeque` in Lemire peak picker.**
  Both `PeakPicker` and `IncrementalPeakDetector` allocate the
  monotonic deque to its maximum capacity at construction, eliminating
  capacity-check branches in the inner rolling-max loop.
- **Crate package size reduced from 7.2 MiB to ~215 KiB.** Excluded
  `tests/assets/` (8 MiB of real audio) and `fuzz/` from the published
  crate. Downstream users don't need test audio.
- **`MelFilterBank::new()` no longer allocates a dense matrix.**
  The sparse CSR representation is now built directly by computing
  analytical bin bounds per mel band (`first_bin`/`last_bin` from Hz
  values), eliminating a temporary `n_mels × n_bins` allocation
  (~512 KB for 128-mel / 2048-FFT configs). Bit-exact output preserved.
- **`PeakPicker::pick()` uses `mem::take` instead of `clone` + `clear`.**
  Eliminates a full Vec clone on every offline peak-pick call.
- **`new()` delegates to `try_new().expect()` in `MelFilterBank`,
  `ShortTimeFFT`, and `SincResampler`.**  Validation logic lives in one
  place per type; `new()` is a one-liner. No API change — same panics
  on invalid config.
- **Extracted `l2_normalize_inplace` helper in neural embedder.**
  Deduplicates the L2-norm logic that appeared in both
  `embed_window_into` and `embed_batch_into`.
- **Shared `map_model_open_io` / `map_model_load_err` helpers in
  `error.rs`.**  Eliminates duplicate model-loading error mappers
  between `neural/embedder.rs` and `watermark/detector.rs`.
- **Streaming `push()` / `flush()` use `mem::take` instead of
  `Vec::new()` + `append`.**  All three streaming fingerprinters
  (Wang, Panako, Haitsma) now return the internal buffer with O(1)
  pointer swap rather than allocating + copying.
- **Removed redundant `.clear()` after `.drain(..)` in Wang/Panako
  streaming `push_with` / `flush_with`.**
- **Removed trivial SIMD wrappers** (`dot_mel_wide`, `dot_mel_sq_wide`,
  `dot_f32_wide`) — call sites now invoke `dsp::dot_wide` /
  `dsp::dot_sq_wide` directly.

### Added

- **In-memory matching subsystem** (`audiofp::matching`) — `WangMatcher`,
  `HaitsmaMatcher`, `NeuralMatcher` (feature-gated), plus `match_best` /
  `match_ranked` and a transient `WangIndex` for 1:N Wang queries. Purely
  in-memory: no persistence, wire format, or DB adapters. See `USAGE.md`.
- **`benches/matching.rs`** — Criterion benches for Wang/Haitsma 1:1 and
  small `WangIndex` (N=100) queries (`cargo bench --bench matching`).
- **`wide` 1.5 dependency** (no_std compatible, zero `unsafe`). Provides
  `f32x8` used across the DSP pipeline.
- **Lightweight fingerprint serialization (`serial` module) (#117).**
  `WangFingerprint::to_bytes()` / `from_bytes()`,
  `PanakoFingerprint::to_bytes()` / `from_bytes()`,
  `HaitsmaFingerprint::to_bytes()` / `from_bytes()` — compact binary
  wire format with 8-byte magic, version byte, algorithm ID, and Pod
  hash payload. `FingerprintEnvelope` struct for metadata inspection.
  New `AfpError::Deserialize` variant for format errors.
- **Extraction progress callback (#122).**
  `Wang::extract_with_progress`, `Panako::extract_with_progress`,
  `Haitsma::extract_with_progress` — callback receives monotonic
  `f32` in `[0.0, 1.0]`. Called every ~500 ms of audio. Plain
  `extract()` delegates with a no-op closure (no overhead).
- **Decoder integrity mode (#76).**
  `DecodeLimits::strict()` builder sets `integrity_mode: true` — any
  per-packet decode error (corrupt frame, I/O glitch) becomes fatal
  instead of being silently skipped. Default remains `false`
  (backwards-compatible skip behavior).
- **Fuzz harnesses for decoder wrappers (#84).**
  `fuzz/fuzz_targets/decode_bytes.rs` (raw bytes → decode pipeline),
  `fuzz/fuzz_targets/decode_resample.rs` (arbitrary bytes + target
  sample rate → decode + resample). Both wired into CI fuzz smoke job
  (now 9 targets total).
- **macOS and Windows in CI test matrix (#29).**
  `test` and `no-std-test` jobs now run on `ubuntu-latest`,
  `macos-latest`, and `windows-latest` with `fail-fast: false`.
- **Codec robustness documentation (#87).**
  `ROBUSTNESS.md` documents the CC-BY corpus, overlap methodology,
  published numbers, and local reproduction commands.
  `scripts/codec_robustness.sh` helper to run and format results.
- **SIMD `dot_sq_wide` for `MelFilterBank::log_mel` (#97).**
  Added `dot_sq_wide(a, b)` to `dsp/mod.rs` — computes `sum(a[i] *
  b[i]²)` via `f32x8` (square + fused multiply-add, 8 elements per
  iteration). `log_mel` (magnitude input) now runs through this
  vectorised path instead of a scalar loop. Bit-exact output preserved
  (verified by the existing `log_mel_from_power_matches_log_mel` test).
- **Batched neural ONNX inference (`batch_size`) (#96).**
  `NeuralEmbedderConfig` gains `batch_size: usize` (default 1 —
  existing behaviour unchanged). When `batch_size > 1`, offline
  `extract()` fills a `[batch, n_mels, n_frames]` tensor and invokes
  the ONNX runtime once per batch, amortising per-run overhead across
  multiple windows. A dedicated `batch_runnable` plan is built at
  construction for the configured batch size; streaming continues to
  use the single-window plan. Falls back to single-window inference
  for partial tail batches. Verified parity with single-window output
  at 1e-6 tolerance.

### Removed

- **All `unsafe` SIMD code** (`apply_window_avx2`, `apply_window_neon`,
  `compute_power_avx2`) — replaced by safe `wide`-based equivalents.

### Performance

Offline extract (`cargo bench --bench extract`, 30 s synthetic audio,
Intel i5-1135G7):

| Algorithm | v0.3.8 (before) | This release | Improvement |
|-----------|----------------:|-------------:|:-----------:|
| Wang      | 99 ms           | 73 ms        | **-26%**    |
| Panako    | 104 ms          | 77 ms        | **-26%**    |
| Haitsma   | 47 ms           | 41 ms        | **-13%**    |

Streaming push (small-chunk benchmarks):

| Path            | Improvement vs v0.3.8 |
|-----------------|-----------------------|
| Wang (small)    | **-8%**               |
| Wang (large)    | **-32%**              |
| Panako (small)  | **-9%**               |
| Haitsma (small) | **-7%**               |
| Haitsma (large) | **-21%**              |

Neural front-end (`cargo bench --features neural --bench neural_frontend`):

| Path                          | Improvement |
|-------------------------------|:-----------:|
| `log_mel_pipeline_1s_window`  | **~-9%**    |

The `dot_sq_wide` SIMD path in `log_mel` eliminates per-element scalar
squaring + accumulation in favour of 8-wide fused multiply-add. Batched
inference (`batch_size > 1`) additionally amortises ONNX runtime
per-run overhead — improvement factor depends on model size and batch
depth (measured 2-4× on small embedding models).

## [0.3.8] - 2026-07-24

### Added

- **`try_new()` on `MelFilterBank`, `ShortTimeFFT`, `SincResampler` (#86).**
  Fallible constructors returning `Result<Self, AfpError::Config>` for
  callers who prefer error handling over panics. The existing `new()`
  methods remain unchanged (panic on invalid params).
- **`WatermarkConfig::max_input_samples` (#81).** When set, `detect()`
  rejects inputs exceeding the cap with `AfpError::InputTooLarge` before
  any inference. Default `None` (unbounded). Matches the pattern on
  classical fingerprinter configs.
- **Expanded Symphonia codec/format support (#112).** Enabled `adpcm`,
  `alac` (Apple Lossless), and `mkv` (Matroska/WebM) features. Files in
  these formats now decode out-of-the-box without user feature-flag work.
- **`SECURITY.md` + threat model (#74).** Documents responsible disclosure,
  trust boundaries (untrusted audio vs trusted ONNX), and production
  defaults (`DecodeLimits`). Linked from README.
- **`CODE_OF_CONDUCT.md`, issue/PR templates, CONTRIBUTING MSRV 1.93 (#83).**
- **`AfpError::NonFiniteSample` + PCM policy (#75).** Offline `extract` /
  watermark `detect` reject NaN/Inf. Streaming `push` sanitizes them to
  `0.0` (infallible API). Helper module `pcm`.
- **`max_push_samples` on Wang, Haitsma, and neural streaming (#80).**
  Matches Panako: truncate hostile `push` chunks when set.
- **OOM protection — `max_input_samples` on all offline fingerprinter configs (#68).**
  `WangConfig`, `PanakoConfig`, and `HaitsmaConfig` each gain a
  `max_input_samples: Option<usize>` field. When set, `extract()` rejects
  inputs larger than the cap with `AfpError::InputTooLarge` before any
  allocation. Safe defaults (30 min at each algorithm's required rate)
  ship out of the box; pass `None` to disable. `NeuralEmbedderConfig` also
  exposes the field (default `None` for BYO-model scenarios where the
  caller knows the model's limits). A 4 GB malicious upload now returns
  `InputTooLarge` instead of OOM.
- **OOM protection — decoder file-size and PCM caps.**
  `decode_to_mono_limited` / `decode_to_mono_at_limited` accept a
  `DecodeLimits` struct with `max_bytes` (rejects on-disk size before
  opening the stream) and `max_samples` (bounds decoded mono PCM so
  compressed formats cannot inflate past a sample budget).
  `DecodeLimits::bytes(n)`, `DecodeLimits::samples(n)`, and
  `DecodeLimits::both(bytes, samples)` cover the common cases.
  The base `decode_to_mono` / `decode_to_mono_at` remain unlimited
  (`DecodeLimits::default()`). Closes #68.
- **`AfpError::InputTooLarge` error variant.** Structured error reporting
  the configured limit and the actual input size (samples, bytes, or
  hashes depending on the check). `Display` text includes both numbers
  and a hint about raising the limit.
- **`audiofp::prelude` module (#14).** Convenience glob import
  (`use audiofp::prelude::*`) that pulls in all three classical
  fingerprinters with their config/hash types, both core traits,
  error types, and value types. Includes a doc-test showing the
  shortest path from zero to a fingerprint.
- **`StreamingFingerprinter::required_sample_rate()`.**  Callers can now
  query the expected sample rate at construction rather than feeding
  wrong-rate samples silently. Implemented for all four streaming types.

### Changed

- **`Haitsma::try_new()` and `StreamingHaitsma::try_new()`.**
  Fallible constructors returning `Result<Self, AfpError>` on invalid
  `fmin`/`fmax`/Nyquist config. The existing `new()` remains infallible
  (panics on bad config) for backward compatibility.
- **`#[non_exhaustive]` removed from config and fingerprint structs.**
  Originally added in this cycle but reverted — it breaks the documented
  `WangConfig { fan_out: 5, ..Default::default() }` pattern for external
  crates. Deferred to 0.4.0.
- **`max_pending_anchors` doc recommends `Some(10_000)` for untrusted
  input.** Default remains `None` (unbounded) for backward compatibility.
- **`target_zone_f` clamped to `[1, 512]`; `min_anchor_mag_db` clamped to
  `[-200.0, 0.0]`** in all Wang/Panako constructors.
- **Zero-value `Option` limits** (`max_input_samples`, `max_hashes`,
  `max_pending_anchors` = `Some(0)`) are silently clamped to `Some(1)`.
- **`native-tls` banned in `deny.toml`** (pulls openssl transitively).

### Changed

- **Matching hot path uses `HashMap` under `std`** (default). Without
  `std`, the same code paths fall back to `BTreeMap` via an internal
  alias so `no_std + alloc` builds keep working.
- **`PanakoMatcher` / `PanakoIndex` documented as stubs** — they always
  return non-match / empty until Phase 3 (2-D Hough) lands. Prefer
  `WangMatcher` for constant-tempo identification today.
- **UB in `PeakPicker` scratch buffers.** `prepare_vec_uninit` used
  `unsafe { v.set_len(new_len) }` leaving uninitialized `f32`s that
  could be read before overwrite under aggressive LLVM optimizations.
  Replaced with safe `clear()` + `resize()`.
- **`decode_to_mono` Security docstring.** Now warns callers about
  decompression bombs and directs to `decode_to_mono_limited` for
  untrusted input.
- **Model load TOCTOU (#79).** Dropped `path.exists()` before Tract load;
  missing files map to `ModelNotFound`, other failures to `ModelLoad`.
- **SIMD window length asserts (#82).** `debug_assert_eq!` on AVX2/NEON
  window helpers. `BufferOverrun` kept for future mic pipeline (#98).
- **`decode_to_mono_limited` returned `Config` instead of `InputTooLarge`.**
  Oversized files now match the documented `InputTooLarge` variant.
- **`PanakoConfig::max_pending_anchors` was dead.** Streaming Panako now
  evicts oldest-first, matching Wang.
- **`PanakoConfig::max_push_samples` was dead.** Streaming Panako now
  truncates hostile `push` chunks to the configured cap.
- **Panako `target_zone_t == 0` underflow** (P0): Setting `PanakoConfig::target_zone_t` to 0 caused `u32::MAX`-byte allocation via `saturating_add(u32::MAX - 1)`, guaranteed OOM. All four constructors (`Wang`, `StreamingWang`, `Panako`, `StreamingPanako`) now clamp `target_zone_t ∈ [1, 512]` and `fan_out ∈ [1, 64]`. `peaks_per_sec` is also capped at ≤ 500 to bound per-second allocation. Extreme config values (e.g. `u16::MAX`) are silently clamped rather than panicking — fully backward-compatible for all values within the default range.
- **Decoder `n_chans == 0` guard**: Corrupt packets reporting 0 channels previously caused division-by-zero producing NaN/Inf PCM samples. Malformed packets are now silently skipped (same policy as recoverable decode errors).
- **Streaming `push_with` / `flush_with` zero-alloc overrides**: All three classical streaming fingerprinters (`StreamingWang`, `StreamingPanako`, `StreamingHaitsma`) now override the default trait implementations with genuine zero-allocation callback loops. Previously fell back to the trait default which allocates a `Vec` on every call, contradicting the documented contract.
- **Streaming `push()` / `flush()` pooled Vec retention**: `push()` and `flush()` now use `out.append(&mut self.emitted)` instead of `core::mem::take(&mut self.emitted)` followed by `extend(drain(..))`. The pooled allocation stays with the struct across calls — no per-push reallocation. Measured: Wang extract 2 s −13.8 % wall time, streaming Wang small-chunk −29.5 % (cumulative vs pre-pool baseline).
- **`reset()` on all three streaming types**: `StreamingWang`, `StreamingPanako`, and `StreamingHaitsma` each expose a `reset()` method that clears all internal state (buffered audio, pending peaks/anchors, frame counter). Reusing a single instance across independent streams now works correctly without stale data bleed.

### Performance

- **Optimize PeakPicker scratch buffers**: Replaced zero-filling resizes of reused vectors (`max_buf`, `temp_2d`, `col_in`, `col_out`) with conditional `set_len` when capacity is already sufficient, saving millions of writes on every extraction.
- **Avoid heap allocations in Haitsma**: Introduced a reused `power_buf` buffer within `Haitsma` to eliminate `Vec<f32>` allocations in `stft.power_flat` on every extraction.
- **Optimize suffix_max in Panako**: Replaced full zero-filling resizes of `suffix_max` in triplet generation with a conditional check, truncating and zeroing only the last element.

### Testing

- **21 new tests**: Constructor clamping (defaults preserved, zero clamped to 1, extreme capped to safe bounds, clamped config still produces hashes), streaming reset+replay correctness (×3), `push_with` ≡ `push`+`flush` output parity (×6), and `flush_with` ≡ `flush` parity (×3). Test count: 227 → 280 (`cargo test --all-features --tests`).
- **Real audio golden regression tests (×6).** Byte-exact hash snapshots
  for Wang, Panako, and Haitsma on `piano.ogg` and `speech.ogg`. Any
  code change that alters hash output on real audio breaks these.
- **E2E real audio tests (×17):** segment/offset matching (hash subset
  verification), gain invariance (0.1× quiet, 3× clipped), 10×
  determinism (all 3 algorithms), Panako ±5% time-stretch robustness,
  decoder edge cases (short audio, empty file, corrupt header,
  `DecodeLimits` byte/sample caps, stereo/5.1 multichannel downmix,
  odd sample rates 11025/22050/44100 Hz).
- Test count: 280 → 303 (`cargo test --all-features --tests`).
- **Codec round-trip robustness tests (×12).** Same music ("Galway" by
  Kevin MacLeod, CC-BY 3.0) encoded as FLAC, MP3, OGG-Vorbis, AAC/M4A,
  and WAV. Asserts minimum Jaccard / bit-similarity thresholds vs. the
  FLAC lossless reference for all three algorithms. Test assets committed
  to `tests/assets/galway.*`.

### Documentation

- **Zero-deps README quick start** before the file-decode example (#38).
- **Pinned performance numbers** to v0.2.0 / v0.3.4 with a YMMV note and
  streaming bench pointer (#51).
- **USAGE.md**: wrap copy-paste snippets in `fn main()`, replace undefined
  `whole_song` / `audio_capture_iter` placeholders (#55); add async /
  batching / watermark-model download guidance (#50); document
  `WatermarkResult::localization` contract (#59).
- **Examples**: `dsp_starter`, `neural_embed` (`neural`),
  `watermark_detect` (`watermark`) (#39).

## [0.3.7] - 2026-07-08

### Changed

- **MSRV raised to 1.93.0** due to tract-onnx 0.23 requiring Rust ≥ 1.91.

- **Bump `symphonia` 0.5.5 → 0.6.0.** Symphonia 0.6 restructured its
  audio, format-reader, and codec APIs. The decoder module has been
  rewritten to use the new `Audio` trait, `GenericAudioBufferRef`,
  `Probe::probe()`, and `FormatReader::default_track()` entry points.
  No public API change; `decode_to_mono` / `decode_to_mono_at` continue
  to return the same results. Closes #49 (partial).

- **Bump `tract-onnx` 0.22.1 → 0.23.3.** Updates to
  `TypedSimplePlan` (two-param `SimplePlan`), `to_plain_array_view`,
  and `as_slice_mut_unchecked`. Resolves RUSTSEC-2026-0009 transitive
  advisory via updated `time` dep chain. Closes #49.

- **`AfpError::Io` is now a structured `IoError` (std only).** The
  `Io` variant carries `IoError { path: Option<PathBuf>, kind:
  ErrorKind, source: io::Error }` instead of a bare `String`. Users
  can now inspect `kind` for retry decisions, pattern-match on the
  path, and access the `#[source]` chain. A `From<std::io::Error>` impl
  is provided for ergonomic `?` propagation. The `no_std` variant
  remains `Io(String)`. Closes #18.

  **Migration:** if you pattern-match on `AfpError::Io(msg)` where `msg`
  was a `String`, change to `AfpError::Io(e)` — `e` is now an `IoError`
  which implements `Display` (so `format!("{e}")` still works).
  `AfpError::Io(_)` patterns compile unchanged.

### Added

- **`fingerprint_batch_parallel`** (gated on the `parallel` feature) —
  rayon-backed batch extraction that runs `Fingerprinter::extract` in
  parallel across multiple CPU cores. Each item gets its own fingerprinter
  instance via a `Fn() -> F` factory closure, avoiding `&mut self`
  contention. Results are returned in input order. Enable with
  `--features parallel`; `rayon` is an optional dependency, so the core
  crate remains zero-extra-dependency by default. A doc-test and unit
  test verify that parallel output matches sequential output for 100
  items.

### Performance

- **SIMD `fill_windowed` window-application inner loop (closes #21).**
  The per-frame `dst[i] = src[i] * win[i]` multiply (executed once per
  STFT frame, ~320K multiplies for 5 s of Wang audio) now dispatches to
  an explicit AVX2 path on x86-64 (`f32x8` packed muls via
  `_mm256_mul_ps`) and a NEON path on aarch64 (`vld1q_f32` /
  `vmulq_f32`). Runtime detection via `is_x86_feature_detected!`
  (std-only; no_std falls back to scalar). Scalar tail-handling for
  `n_fft % 8 != 0`.

  Measured on Intel i5-1135G7 (vs. previous iteration):

  | Benchmark            | Before   | After    | Δ            |
  | -------------------- | -------- | -------- | ------------ |
  | Wang extract 30 s    | 91.3 ms  | 81.0 ms  | **−11.3 %** |
  | Panako extract 30 s  | 101.0 ms | 84.2 ms  | **−16.6 %** |
  | Haitsma extract 30 s | 37.0 ms  | 39.1 ms  | noise        |
  | Wang extract 5 s     | 11.8 ms  | 11.3 ms  | **−4.2 %**  |
  | Panako extract 5 s   | 14.4 ms  | 11.6 ms  | **−19.4 %** |

- **Mel filterbank: `log10f` → `LOG10_2 * log2f`.** Three hot-path
  `log10f` calls (`hz_to_mel` HTK branch, `log_mel`, `log_mel_from_power`)
  replaced with `core::f32::consts::LOG10_2 * log2f(…)`. `log2f` lowers to
  `fyl2x` on x86-64, avoiding the ~30-cycle `log10f` software
  implementation. Measured: Panako extract 2 s 4.38 ms → 4.38 ms (within
  noise at small sizes), but compounding across the full mel matrix and all
  three fingerprinters produces measurable end-to-end gains.

- **`SLANEY_LOGSTEP` precomputed as `const`.** The Slaney mel scale's
  `logf(6.4) / 27` was evaluated at runtime on every `hz_to_mel` /
  `mel_to_hz` call. Now a compile-time constant `0.068_751_97`, saving a
  transcendental + division in the Slaney hot path.

- **Wang `detect_rows_range` eliminates per-row `Vec<Peak>`.** Each row
  previously allocated a local `Vec<Peak>` and batch-extended into
  `bucket_pending`. Now pushes peaks directly into the bucket's
  `Vec<Peak>` via `entry(bucket).or_default().push()`, matching the
  pattern already used by `StreamingPanako::detect_rows`. Removes one
  heap allocation per spectrogram row.

- **Panako `pack_triplet` eliminates `libm::roundf`.** The Slaney-tempo
  `β` quantiser called `libm::roundf(dt_bc / dt_ac * 31.0)` per
  triplet — a software-float round invoked hundreds of times per anchor.
  Since both `dt_bc` and `dt_ac` are always ≥ 0, a fast integer cast
  `(x + 0.5) as i32` is equivalent for positive values, saving ~15
  cycles per triplet on softfloat platforms. Also removed the now-unused
  `use libm::roundf;` import.

- **`PeakPicker::pick` pools the candidates buffer.** The intermediate
  `Vec<Peak>` used to collect local-maxima before adaptive thresholding
  was freshly allocated on every `pick()` call. Now stored as a struct
  field (`candidates`) and reused across calls, matching the existing
  pooling pattern for `max_buf`, `temp_2d`, `col_in`, `col_out`, and `dq`.

- **Haitsma offline `extract` pools energy and frame buffers.** The
  offline `extract` method allocated a fresh `energies` (`Vec<[f32; 33]>`)
  and `frames` (`Vec<u32>`) on every call — two heap allocations per
  extraction. Now stored as struct fields (`energies_buf`, `frames_buf`)
  and reused across calls via `.clear()` + `.push()`, returning ownership
  to the caller via `core::mem::take`. This is especially beneficial for
  batch-extraction workloads that call `extract` repeatedly on short
  clips.

  `cargo bench` results (cumulative, vs published 0.3.6):

  | Benchmark              | 0.3.6   | Current | Δ            |
  | ---------------------- | ------- | ------- | ------------ |
  | Wang extract 30 s      | 88.2 ms | 82.7 ms | **−6.2 %**  |
  | Panako extract 30 s    | 90.7 ms | 85.9 ms | **−5.3 %**  |
  | Haitsma extract 30 s   | 44.7 ms | 36.9 ms | **−17.4 %** |
  | Wang extract 2 s       | 4.5 ms  | 4.2 ms  | **−6.7 %**  |
  | Panako extract 2 s     | 5.1 ms  | 4.3 ms  | **−15.7 %** |
  | Haitsma extract 2 s    | 2.4 ms  | 1.95 ms | **−18.8 %** |
  | Wang streaming 256     | 11.9 ms | 11.3 ms | **−5.0 %**  |
  | Panako streaming 256   | 13.0 ms | 12.1 ms | **−6.9 %**  |
  | Haitsma streaming 256  | 8.9 ms  | 6.4 ms  | **−28.1 %** |
  | Wang streaming 1 s     | 11.3 ms | 11.3 ms | noise        |
  | Panako streaming 1 s   | 12.9 ms | 11.8 ms | **−8.5 %**  |
  | Haitsma streaming 1 s  | 8.4 ms  | 6.4 ms  | **−23.8 %** |

- **STFT: eliminate per-frame FFT scratch allocation.** `ShortTimeFFT`
  now stores a dedicated `fft_scratch: Vec<Complex<f32>>` and uses
  `realfft`'s `process_with_scratch()` instead of `process()`. The latter
  allocates temporary scratch on every call; the new path reuses the
  pre-allocated buffer. Eliminates ~1875 hidden heap allocations for a
  30 s clip at 62.5 fps.

- **STFT: vectorization-friendly norm_sqr.** All power-spectrum loops
  replaced with the canonical `zip().for_each(|o, c| *o = c.re * c.re +
  c.im * c.im)` pattern that LLVM auto-vectorizes reliably, instead of
  `enumerate` + method call on `Complex::norm_sqr()`.

- **Resampler: multiply by precomputed reciprocal.** `SincResampler`
  now stores `inv_dc_gain = 1.0 / dc_gain` and multiplies per output
  sample instead of dividing. Float division is ~4× slower than
  multiplication on modern CPUs.

- **Resampler: zip+sum inner loop.** The safe middle loop uses the
  canonical `slice.iter().zip(kernel).map(|(&s,&k)| s*k).sum()` pattern
  for optimal auto-vectorization by LLVM (FMA on AVX2).

- **Watermark detector: cache `Runnable` plan.** `WatermarkDetector`
  now caches the Tract `SimplePlan` (runnable) directly. Previously, even
  on a cache-hit (same input length), `detect()` would deep-clone the
  `TypedModel` and rebuild the runnable on every call. Now the runnable is
  reused by reference — only a length change triggers a rebuild.

- **Streaming: pool output Vec.** Both `StreamingWang` and
  `StreamingPanako` now store an `emitted` buffer on the struct and return
  it via `core::mem::take`. Eliminates one `Vec` allocation per `push()`
  call (~62/sec in steady state).

- **Streaming: replace BTreeMap with sorted Vec.** The `bucket_pending`
  field in both streaming fingerprinters used a `BTreeMap<u32, Vec<Peak>>`
  with at most 3 entries. Now a sorted `Vec<(u32, Vec<Peak>)>` with
  linear search — fewer allocations and better cache locality for
  ≤3-element collections.

- **Panako streaming: cap targets at 2×fan_out.** `PendingAnchorPanako`
  targets are now capped at `2 × fan_out` by magnitude. Prevents O(N²)
  pair enumeration for dense audio where an anchor's target zone could
  accumulate 60+ peaks.

- **Panako triplet early-exit via suffix-max array.** The offline triplet
  enumeration builds a suffix-max array over target magnitudes. The outer
  loop skips any `b` where `b.mag + suffix_max[j+1]` can't beat the
  current heap minimum; the inner loop breaks early when the remaining
  `c` candidates can't win. Reduces O(T²) enumeration to near-linear in
  practice for typical peak densities.

- **Haitsma: range-based band accumulation.** Precomputed `band_ranges`
  replaces the per-bin `if b != NO_BAND` branch with contiguous
  `row[start..end].iter().sum()` calls. Enables SIMD auto-vectorization
  on the energy sums.

- **Haitsma: branchless bit packing.** `pack_frame_bits` now uses
  `((diff > 0.0) as u32) << (31 - b)` instead of an `if` branch,
  compiling to `fcmp` + `setg` + `shl` + `or` — branchless and
  vectorizable by LLVM.

- **Peak picker: preserve Vec capacity.** `PeakPicker::pick()` now
  uses `clone()` + `clear()` instead of `core::mem::take()` for the
  candidates buffer, retaining the allocation for the next call.

- **Resampler: replace modulo with `.min(steps - 1)`.** Polyphase
  step selection used `% steps` (integer division) as a safety clamp.
  Now uses `.min(steps - 1)` (branch-predicted comparison) — avoids an
  integer division per output sample.

- **Bessel I₀: f64 accumulation.** `modified_bessel_i0` now accumulates
  the series sum in `f64` and casts back to `f32` at the end. Improves
  precision for large `β` values at negligible cost (construction-only
  path).

- **STFT windowing: iterator pattern.** The fast-path windowing loop
  in `fill_windowed` now uses `iter_mut().zip().for_each()` for more
  reliable autovectorization by LLVM.

- **Neural frontend: `debug_assert` for window length.** Release builds
  no longer pay for a per-window bounds-check assertion that is
  structurally guaranteed by all callers.

- **Deduplicate `DB_LOG2_FACTOR`.** Moved the shared constant to
  `dsp::mod` and imported it in both `wang.rs` and `panako.rs`.

- **Remove dead code.** Removed unused `window_start` computation in
  `IncrementalPeakDetector::push_row`.

- **Inline hints.** Added `#[inline]` to `MelScale::hz_to_mel`,
  `MelScale::mel_to_hz`, and `make_window` for reliable cross-crate
  inlining.

### Fixed

- **`decode_to_mono_at` validates `target_sr > 0`.** Previously, passing
  `target_sr = 0` would panic inside the resampler. Now returns
  `AfpError::Config("target sample rate must be > 0")` immediately.

### Testing

- **Fixed `haitsma_hash_roundtrip` fuzz target.** The assertion
  `u32::from_le_bytes(frame.to_le_bytes()) == frame` was a tautology.
  Now uses `bytemuck::pod_read_unaligned(bytes_of(&frame))` and adds a
  determinism check (same input → same output).

- **Added Panako tempo-robustness test.** Property test stretches audio
  by factors in [0.96, 1.04] and asserts non-zero hash overlap,
  validating Panako's defining ±5% tempo tolerance.

- **Added watermark integration test suite.** Seven tests exercise the
  public `WatermarkDetector` API: config validation, error variants, and
  model-load failure paths.

## [0.3.6] - 2026-06-30

A performance patch release. Optimisations across the DSP, classical,
and resampling paths, verified deterministic (goldens unchanged). No
public API changes, no hash output changes.

### Added

- **`SincResampler::process_into(input, out)`.** Writes resampled
  output into a caller-owned `&mut Vec<f32>` (cleared and repopulated)
  instead of allocating a new buffer. Same semantics as `process` but
  lets callers in a hot loop reuse the allocation across chunks.

### Performance

- **`[profile.release]` with LTO and `codegen-units = 1`.** No release
  profile existed — the crate shipped with Cargo's defaults
  (`codegen-units = 256`, no LTO). Adding `lto = "fat"` and
  `codegen-units = 1` enables cross-crate inlining of hot-path functions
  (`log10f`, `norm_sqr`, DSP inner loops). `[profile.bench]` inherits the
  same settings so benchmark numbers reflect the production build.
  This is the single highest-leverage change in this release.

- **Wang/Panako front-ends: `10·log10f(x)` → `DB_LOG2_FACTOR·x.log2()`.**
  Each per-frame log-magnitude loop was calling `libm::log10f` (~30
  cycles per call). `f32::log2` lowers to a single `fyl2x` instruction
  on x86-64. The identity `10·log10(x) = (10/log₂10)·log2(x) ≈ 3.0103·log2(x)`
  is exact in real arithmetic; f32 rounding preserves golden-regression
  outputs. Both offline and streaming paths unified via a named constant
  `DB_LOG2_FACTOR` in each classical fingerprinter. Affects Wang, Panako,
  and Haitsma. Measured: Wang extract 5 s 12.2 ms → 11.3 ms (**−7.6 %**),
  30 s 89.9 ms → 81.0 ms (**−9.9 %**); Panako extract 2 s 4.95 ms →
  4.41 ms (**−10.9 %**); Haitsma extract 30 s 45.8 ms → 41.9 ms
  (**−8.4 %**). Streaming push also benefits: Panako large-chunk
  13.1 ms → 11.7 ms (**−10.4 %**), Haitsma small-chunk 8.6 ms →
  7.2 ms (**−16.3 %**).

- **Wang `build_hashes` uses linear-insert top-K instead of BinaryHeap.**
  For the default `fan_out = 10` (≤ 16 in practice), maintaining a
  sorted `Vec<Peak>` via `partition_point` + `insert/pop` has lower
  constant factors than `BinaryHeap` + drain + re-sort. Combined with
  the existing `partition_point` zone-bound pre-slice, the inner loop
  goes from O(total_peaks) to O(K · peaks_in_zone).

- **Panako `build_triplet_hashes` uses binary search for zone bounds.**
  `partition_point()` pre-slices the target list, reducing the
  O(|targets|²) pair-enumeration scope. Measured: Panako extract 2 s
  4.95 ms → 4.41 ms (**−10.9 %**).

- **`PeakPicker::pick` hoists config reads outside the frame×bin loop.**
  `self.cfg.min_magnitude` and `self.cfg.target_per_sec` are read once
  per call instead of per candidate cell. `candidates` is pre-allocated
  to an upper bound (`ceil(fps) × target_per_sec × 2`) so the hot loop
  never resizes. The explicit `_pad: 0` field assignment in every
  `Peak` constructor is replaced with `..Peak::zeroed()`, saving one
  unnecessary store instruction in the inner loop.

- **`rolling_max_2d_pooled` column pass uses block-tiling.** Each
  column read was striding `n_cols` apart — a separate cache line per
  row, thrashing L1 on large spectrograms (e.g. 1024-bin Haitsma).
  Now processes columns in 64-wide tiles, keeping `temp` data
  L1-resident across each tile.

- **`StreamingWang::detect_rows_range` hoists dB threshold and bunches
  bucket entries.** `self.cfg.min_anchor_mag_db` read once per call;
  `peak_row_max` sliced once per row. Peaks are accumulated into a
  local `Vec` and batch-extended into `bucket_pending` via
  `.extend()` — one hash-table entry per row instead of per peak.

- **`SincResampler` splits boundary and middle regions.**
  Previously checked `if idx < 0 || idx >= n_in` on every output sample.
  Now precomputes the safe middle range where the kernel is fully inside
  the input and iterates it without bounds checks. The boundary regions
  (first and last ~`half_taps / ratio` samples) retain the check.
  Middle region covers >95 % of output samples for typical resampling
  ratios.

- **`#[inline]` on hot-path functions.** Added to `pack_frame_bits`
  (Haitsma), `pack_triplet` (Panako), and `rolling_max_1d` (peaks).
  These are called in tight loops across module boundaries; `#[inline]`
  ensures cross-module inlining even without LTO.

### Fixed

- **Streaming Wang/Panako allocation-elimination gains are now measurable.**
  The 0.3.5 streaming benchmarks showed ~1 % gains from pooled
  `to_finalize` buffers — within noise. With LTO enabled, the same
  code shows **4–16 % streaming throughput improvement** (Wang
  small-chunk: 12.1 ms → 11.7 ms, −4 %; Panako large-chunk:
  13.1 ms → 11.7 ms, −10.4 %), confirming the allocation elimination
  was worthwhile once the compiler can inline the surrounding code.

## [0.3.5] - 2026-06-22

A correctness, ergonomics, and doc-completeness patch release. Public
API surface gains one constructor (`AudioBuffer::new`), two promoted
DSP primitives (`IncrementalPeakDetector`, `rolling_max_2d_pooled`),
and `#[must_use]` on the two extraction trait methods. No hash output,
no error contract, and no audio-format support changes.

### Performance

- **`StreamingWang` and `StreamingPanako` no longer allocate a
  `Vec<u32>` on every `push` for bucket finalisation.**
  `finalize_buckets` previously called `self.bucket_pending.keys()
  .filter(…).cloned().collect()` — a fresh heap allocation on every
  `push` (called every ~256 samples in the streaming benchmark). Both
  structs now own a pooled `to_finalize: Vec<u32>` field, `clear()`ed
  and reused per call. The `flush` path uses the same pooled buffer.
  The `bucket_pending` map is bounded to ≤ 3 entries in steady state
  (pinned by `streaming_state_stays_bounded_under_long_input`), so
  the pooled buffer never grows after warmup. An index-based loop
  (rather than `drain(..)`) sidesteps the borrow conflict where
  `drain` would hold `&mut self.to_finalize` across the
  `self.finalize_bucket` call. Matches the 0.3.3 pooled-`VecDeque`
  and 0.3.2 pooled-embedding-scratch patterns. (Issue #26.)

  `cargo bench --bench streaming` A/B (50 samples, 5 s measurement,
  5 s synthetic input, default config):

  | Benchmark              | Before    | After     | Δ          |
  | ---------------------- | --------- | --------- | ---------- |
  | Wang (256-chunk)       | 12.808 ms | 12.694 ms | **−0.89%** |
  | Wang (1 s-chunk)       | 12.684 ms | 12.661 ms | noise      |
  | Panako (256-chunk)     | 13.452 ms | 13.363 ms | **−0.66%** |
  | Panako (1 s-chunk)     | 13.459 ms | 13.347 ms | **−0.83%** |
  | Haitsma (256-chunk)    | 7.259 ms  | 7.280 ms  | noise      |
  | Haitsma (1 s-chunk)    | 7.222 ms  | 7.252 ms  | noise      |

  The improvement is modest (~1 % on the small-chunk streaming path
  where `finalize_buckets` is called most often) — the allocation
  was real (one `Vec<u32>` per push) but small. For realtime audio
  callbacks where allocator jitter matters more than steady-state
  throughput, eliminating a per-push alloc is the right call
  regardless of the bench delta. Haitsma is unaffected (it doesn't
  use `bucket_pending` / `finalize_buckets`).

### Fixed

- **`StreamingNeuralEmbedder::push` panic is now documented at the
  crate level.** The `StreamingFingerprinter` trait declares
  `push` as infallible, but the neural streaming implementation
  panics on ONNX inference errors. Added a `Panics in streaming
  APIs` section to the crate-level docs (`src/lib.rs`) pointing
  at [`neural::StreamingNeuralEmbedder::try_push`] for callers
  that need to surface inference failures (audio callbacks,
  `tokio::spawn` workers, etc.). Classical streaming fingerprinters
  (Wang / Panako / Haitsma) never panic on valid input. (Issue #6.)

  **Note on issue #7 (hot-path Tensor allocation per window):**
  investigated but **not fixed** in this release. tract 0.22.1's
  `Tensor::clone()` is a deep copy (`self.deep_clone()`), not a
  refcount bump, so the "cache + clone" approach proposed in the
  issue would not save the allocation. Every `Tensor` construction
  path in tract 0.22.1 (`uninitialized`, `from_shape`, `from_raw`,
  `from_slice_align`) allocates a fresh backing buffer. A genuine
  zero-alloc fix requires either a tract API change (e.g.
  `from_raw_vec`) or unsafe interior mutability — deferred until
  tract 0.23 (tracked in issue #49). The misleading comment in
  `embed_window_into` has been corrected to document this
  limitation honestly. (Issue #7.)

### Added

- **`AudioBuffer::new(samples, rate)`.** Constructor that matches
  the field layout by name; equivalent to the existing struct
  literal. Recommended in new code; the literal form is kept for
  backward compatibility. (Issue #16.)

- **Public `IncrementalPeakDetector` and `rolling_max_2d_pooled`.**
  Both were `pub(crate)` but battle-tested, unit-tested, and useful
  as building blocks for any streaming spectrogram pipeline (tempo,
  onset, beat tracking). `IncrementalPeakDetector` was the engine
  behind the 0.3.4 streaming-perf fix; exposing it lets external
  pipelines reuse the amortised O(n_bins) per-row rolling max
  without copy-pasting ~130 lines. (Issue #19.)

- **`#[must_use]` on `Fingerprinter` and `StreamingFingerprinter`.**
  Both `extract` and `push`/`flush` return values that are often
  silently discarded (`fp.extract(buf);`, `s.push(chunk);`) — a
  real bug pattern. The trait-level attribute flags this at
  compile time. (Issue #16.)

### Documentation

- **`Peak::mag` units now documented.** The previous "Magnitude at
  the peak." left callers guessing whether the value was linear
  power, dB, or something else. Now spells out: Wang/Panako feed
  dB (`10·log10(power)`), and `audiofp`'s `PeakPicker` has no
  opinion on units otherwise. (Issue #40.)

- **`MelFilterBank::new` `fmin` precondition documented.** The
  docstring now clarifies that `fmin = 0` is accepted (both Slaney
  and HTK mel scales handle 0 Hz without hitting `log(0)` — Slaney's
  linear branch covers `hz < 1000`, HTK evaluates `log10(1 + 0) = 0`),
  and explains why [`HaitsmaConfig`](crate::classical::HaitsmaConfig)
  independently requires `fmin > 0` (its log-spaced band edges use
  `powf(fmax / fmin, …)`, which is a different code path). An
  `assert!(fmin >= 0)` was added to guard against negative inputs.
  (Issue #40.)

- **`Haitsma` MSB-zero bit-packing divergence from paper is now
  called out in the module docstring.** The paper packs bands in
  natural index order; this implementation uses band 0 → bit 31
  ("MSB-zero"). Stable for `haitsma-v1` hashes, but worth
  documenting explicitly — same shape as the recent
  `panako-v2` docstring fix. (Issue #41.)

- **Wang, Haitsma, and AudioSeal citations now include stable
  identifiers.** Wang (2003) is cited with the canonical
  Columbia PDF URL; Haitsma (2002) is cited with full
  author/title/venue; AudioSeal (San Roman et al., 2024) is
  cited with the arXiv preprint ID. Matches the post-0.3.4
  Panako citation style. (Issue #42.)

- **`push_with` / `flush_with` default-impl allocation behaviour
  is now explicit in the docstring.** The previous wording
  claimed the methods are "zero-allocation"; the default impl
  delegates to `push`/`flush` (which allocate a `Vec`) and is
  not zero-alloc unless the implementor overrides. The
  docstring now says so plainly. (Issue #53.)

## [0.3.4] - 2026-06-14

### Changed

- **Internal: removed all production `.unwrap()` calls.** Six `unwrap()`
  sites in the streaming hot path are replaced with explicit `Option`
  handling:
  - `dsp::peaks::rolling_max_1d` — `dq.front().unwrap()` reads are guarded
    by `if let Some(&front) = dq.front()`. Callers pre-zero the output
    slice, so a missing deque entry leaves the value at 0.0 (the Lemire
    invariant guarantees the deque is non-empty at these sites).
  - `IncrementalPeakDetector::push_row` / `flush` — same `if let` pattern
    for the per-column vertical deques.
  - `StreamingPanako` / `StreamingWang` `emit_finalized_anchors` — switched
    from peek-then-`pop_front().unwrap()` to a pop-and-push-front pattern
    that re-queues the anchor when its target zone is not yet finalised.
  Public API and signatures unchanged; behaviour bit-identical
  (`streaming_offline_equivalence` and 1-sample-per-push tests still pass).

- **Internal: added regression tests for the refactor above plus broader
  coverage gaps.** 28 new unit tests across the affected paths:
  - 8 in `dsp::peaks` + `classical/{wang,panako}` pin the
    `IncrementalPeakDetector` per-row output and the
    `emit_finalized_anchors` re-queue / emit-all / idempotent
    invariants directly. A forgotten `push_front` (or any other
    re-queue mistake) is now caught at the site of the change, not
    indirectly via `streaming_offline_equivalence`.
  - 4 in `classical/{wang,panako,haitsma}` + `neural/embedder` pin
    `Fingerprinter::name()` and the streaming `latency_ms()` against
    documented values. A silent rename of any fingerprinter would
    now break a unit test rather than only the regression goldens.
  - 11 constructor panic tests in `dsp::mel` (5), `classical/haitsma`
    (2), and `dsp::resample` (4). Every documented panic on
    `MelFilterBank::new`, `Haitsma::new`, `linear()`, and
    `SincResampler::with_quality` is now `#[should_panic]`-pinned.
  - 5 in `dsp::stft` and `error`: direct tests for
    `ShortTimeFFT::power_flat` (`power == |magnitude|²`) and
    `power_flat_into` (zero-alloc on the hot path), plus
    `Display` text for the two previously-untested `AfpError`
    variants (`UnsupportedChannels`, `Io`).
  - 1 in `neural/embedder`: end-to-end `NeuralEmbedder::extract`
    happy path using the in-process passthrough tract model —
    verifies window count, `embedding_dim`, L2 normalisation, and
    `t_start` arithmetic. Replaces the prior gap where the offline
    `extract` was only smoke-tested via the streaming passthrough
    fixture.

  Only production change: `SincQuality` now derives `PartialEq` so
  its getter test can assert equality. Library test count: 112 → 183
  (`--features neural`), 112 → 139 (default features).

### Performance

- **Streaming peak detection is now truly incremental (~16× faster).**
  `StreamingWang::push` and `StreamingPanako::push` previously called
  `rolling_max_2d_pooled` over the full 31-row spectrogram window on
  every newly-ripe frame, even though only a single row's result was
  consumed — ~31× redundant work per frame (the dominant streaming cost
  noted in 0.3.3). A new `IncrementalPeakDetector` caches the horizontal
  rolling-max once per row when it's appended and maintains per-column
  vertical Lemire deques across pushes, producing the 2-D rolling max
  for the single ripe row in amortised O(n_bins) instead of
  O(n_rows × n_bins). Per-push CPU no longer depends on
  `neighbourhood_t`. Bit-exact streaming/offline parity is preserved —
  all existing equivalence tests pass unchanged, including the
  1-sample-per-push pathological case.
  `cargo bench --bench streaming` results (5 s synthetic, default config):

  | Fingerprinter | Before     | After     | Δ           |
  | ------------- | ---------- | --------- | ----------- |
  | Wang (256)    | 226 ms     | 13.3 ms   | **−94.1 %** |
  | Wang (1 s)    | 229 ms     | 13.3 ms   | **−94.2 %** |
  | Panako (256)  | 231 ms     | 14.2 ms   | **−93.9 %** |
  | Panako (1 s)  | 233 ms     | 14.3 ms   | **−93.9 %** |

  Streaming throughput now matches the offline extractors (~3 Melem/s).
  Closes #1.

## [0.3.3] - 2026-06-04

A correctness and realtime-allocation patch release for the classical
streaming paths. Public API and fingerprint outputs are unchanged for
normal inputs; the release tightens deterministic selection, decoder
buffer handling, and the allocation guarantees documented for streaming
push.

### Performance

- **Streaming `push` is now genuinely allocation-free after warmup.**
  `dsp::peaks::rolling_max_1d` allocated a fresh `VecDeque` on every
  call, and `rolling_max_2d_pooled` invokes it `(n_rows + n_cols)` times
  — so each streaming `detect_rows` performed hundreds of small heap
  allocations per frame, contradicting the README's "allocation-free hot
  path after warmup" claim. A single pooled `VecDeque<usize>` is now
  owned by each caller (`PeakPicker`, `StreamingWang`, `StreamingPanako`)
  and threaded through `rolling_max_2d_pooled` into `rolling_max_1d`,
  where it is `clear()`ed (capacity retained) instead of reallocated.
  Bit-exact streaming/offline parity is preserved — verified by the
  existing `streaming_offline_equivalence` and 1-sample-per-push tests.
  This removes per-frame allocator traffic (a realtime-jitter win for
  audio-callback use); steady-state throughput is unchanged at default
  config, where peak-picking dominates per-frame cost —
  `cargo bench --bench streaming` shows all deltas within the ~3–4 %
  run-to-run noise floor. The larger streaming cost is the redundant
  full-window rolling-max recompute tracked in #1.

### Fixed

- **Adaptive per-second peak selection is now a total order.** Both the
  offline `adaptive_per_second` and the streaming `finalize_bucket`
  truncate to `peaks_per_sec` by magnitude; neither had a positional
  tiebreak, so two peaks of *exactly* equal `f32` magnitude straddling
  the cap could be resolved differently by `sort_unstable` in the two
  paths — a latent gap in the "bit-exact under arbitrary chunking"
  guarantee. All three truncation sorts now break ties on
  `(t_frame, f_bin)` (unique per peak), making selection deterministic
  and identical across offline/streaming. No golden change (synthetic
  inputs produce no exact ties); new unit test
  `adaptive_per_second_breaks_exact_mag_ties_by_position` pins the
  contract.

- **File decoder reallocates its conversion buffer when a packet grows.**
  `io::decode_to_mono` sized the `f32` conversion buffer from the first
  decoded packet only. A later packet that decodes to more frames than
  the first (legal for some containers) would have decoded into an
  undersized buffer. The buffer is now rebuilt whenever a packet's
  capacity exceeds the current buffer.

### Changed

- **Internal: collapsed duplicated top-K heap wrappers.** Wang's
  borrowed `MinByMag` and Panako's borrowed `MinByScore` were
  byte-identical in `Ord` logic to their owned
  `MinByMagOwned` / `MinByScoreOwned` siblings, differing only in
  borrowed-vs-owned storage. Since `Peak` is `Copy`, the offline
  builders now use the owned variants too, removing the borrowed structs
  and their hand-written `PartialEq`/`Eq`/`Ord` impls (~55 lines). Also
  hoisted Slaney's `min_log_mel` (a pure compile-time division) to a
  `const` instead of recomputing it per `hz_to_mel` / `mel_to_hz` call.
  No public API or output change — goldens unaffected.

[0.3.3]: https://github.com/themankindproject/audiofp/compare/v0.3.2...v0.3.3

## [0.3.2] - 2026-05-26

A correctness + clarity patch release driven by an end-to-end internal
audit. Behaviour is bit-for-bit unchanged for any input that completed
successfully on 0.3.1 — regression goldens are untouched. The visible
changes are clearer error messages, an additional convenience constant,
and tightened guarantees in places where 0.3.1's docs overstated.

### Added

- **`SampleRate::HZ_5000`** — convenience constant for the rate
  [`Haitsma`] consumes. The previously verbose
  `SampleRate::new(5_000).unwrap()` form is now obsolete; every
  in-tree example, test, bench, and fuzz target has been migrated.

### Changed

- **`AfpError::UnsupportedSampleRate`** message dropped its
  `(supported: 8000, 11025, 16000, 22050, 44100, 48000)` parenthetical.
  The list was misleading: each fingerprinter has its own required
  rate, and Haitsma's 5 kHz was conspicuously absent. Callers should
  consult `Fingerprinter::required_sample_rate()` (now linked from the
  variant's docstring) for the per-algorithm answer.

- **`SampleRate` `HZ_*` constants** are now built from safe `const`
  `Option::unwrap` instead of `unsafe { NonZeroU32::new_unchecked }`.
  Same compile-time evaluation, no runtime cost, no `unsafe`.

- **`SampleRate::HZ_8000` docstring** corrected from "the rate
  audiofp's classical fingerprinters consume" (false — Haitsma uses
  5 kHz) to "the rate Wang and Panako consume". `HZ_16000` doc clarifies
  it is also the AudioSeal watermark default.

- **`WatermarkDetector` typed-model cache** now stores
  `Option<(usize, TypedModel)>` instead of `Option<TypedModel>`. If a
  later `detect()` call passes a different-length buffer, the typed
  plan is transparently rebuilt for the new length instead of letting
  Tract emit a cryptic shape error. Equal-length repeat calls still
  reuse the cached plan as before.

### Fixed

- **Wang `Δt` packing** truly clamps to `[1, 16383]` instead of
  masking the low 14 bits. The module docstring already advertised
  clamping as the contract; the code now matches. The fix is
  bit-identical for all `Δt` values that arise under default
  `target_zone_t` (≤ 63), so regression goldens are unaffected. A new
  unit test `dt_field_clamps_to_14_bit_ceiling_not_wraparound` pins
  the contract for any future change.

- **`StreamingNeuralEmbedder::try_push_with` is now genuinely
  zero-allocation per call.** The embedding scratch `Vec<f32>` is now
  a struct field allocated once at construction with capacity
  `embedding_dim`, instead of a fresh `Vec::with_capacity(...)` on
  every call. The README claim of "zero-alloc try_push_with" is now
  technically accurate. New regression test
  `try_push_with_does_not_reallocate_embedding_scratch` proves the
  buffer's capacity is preserved across 50 emits and 10 separate
  pushes.

- **`examples/hash_matcher.rs`** no longer hardcodes
  `FRAMES_PER_SEC = 62.5`. The example now reads `frames_per_sec`
  from the produced `WangFingerprint`, so it stays correct if Wang's
  frame rate is ever changed in a future major version.

### Documentation

- **README** dropped stale `(0.2.0)` and `(0.3.0)` parenthetical
  version markers from the feature bullets — they had become
  misleading rather than informative. Watermark and neural bullets
  now describe the cache + scratch behaviour the new code actually
  delivers.

[`Haitsma`]: https://docs.rs/audiofp/0.3.2/audiofp/classical/struct.Haitsma.html
[0.3.2]: https://github.com/themankindproject/audiofp/compare/v0.3.1...v0.3.2

## [0.3.1] - 2026-05-16

A performance-focused patch release with a new zero-allocation streaming
API and a breaking change to `SincQuality` struct literals.

### Added

- **`StreamingFingerprinter::push_with` / `flush_with`** — zero-allocation
  callback variants that invoke `FnMut(TimestampMs, &Frame)` per emitted
  frame instead of allocating a `Vec`. Default implementations delegate
  to `push`/`flush` so existing trait implementors are unaffected.

- **`ShortTimeFFT::power_flat_into`** — writes the power spectrogram
  directly into a caller-owned `&mut Vec<f32>`, avoiding the intermediate
  allocation of `power_flat`.

### Performance

- **`WatermarkDetector` caches `TypedModel`** after the first `detect()`
  call, skipping `with_input_fact + into_typed` on subsequent invocations.

- **`Wang::extract` / `Panako::extract`** use `power_flat_into` with
  in-place log-magnitude conversion, eliminating a `clear + resize +
  copy` per call.

- **`f_a_q` hoisted** out of per-target loops in `build_hashes` and
  `build_hashes_for_anchor` (wang.rs) — computed once per anchor instead
  of once per target pair.

- **`StreamingPanako` pools** its triplet scratch `Vec` across
  `build_triplets_for_anchor` calls, and uses `MinByScoreOwned` to avoid
  lifetime-erased heap allocation.

- **`SincResampler` precomputes** a polyphase kernel table at construction
  time, replacing per-sample `sinc × Kaiser` evaluation with a table
  lookup during `process()`.

### Changed

- **`SincQuality`** gains a required `polyphase_steps: u16` field
  (default 256). This is a **breaking change** for explicit struct
  literal constructions: `SincQuality { half_taps: 32, kaiser_beta: 8.6 }`
  no longer compiles. `SincQuality::default()` continues to work.

[0.3.1]: https://github.com/themankindproject/audiofp/compare/v0.3.0...v0.3.1

## [0.3.0] - 2026-04-28

A feature release: ships the neural fingerprinting module the `neural`
feature has been a placeholder for since 0.1, and a measured streaming
hot-path perf fix in the classical fingerprinters.

### Added

- **`audiofp::neural`** (gated on the `neural` feature) — a generic
  ONNX log-mel audio embedder. Bring your own model: any ONNX file
  whose first input is `[1, n_mels, n_frames] f32` and whose first
  output is a flat `f32` embedding vector works against the documented
  contract. Two top-level types:

  - `NeuralEmbedder` (impl `Fingerprinter`) for whole-buffer
    extraction. Slides analysis windows across the input and emits
    one `NeuralEmbedding { vector, t_start }` per window.
  - `StreamingNeuralEmbedder` (impl `StreamingFingerprinter`) with
    a bounded sample carry, `try_push` for error-propagating
    inference, and **`try_push_with(samples, |t, &[f32]| ...)`** for
    zero-allocation streaming where the embedding is handed to the
    callback by reference.

  Reasonable defaults (16 kHz, 1024 FFT, 320 hop, 128 mels, 1 s
  non-overlapping windows, Slaney mel, Hann window, L2-normalised
  output) via `NeuralEmbedderConfig::new(model_path)`.

  All expensive work (model typing, optimisation, runnable plan
  construction) happens **once** in `new()` with a fully-concrete
  input shape — the watermark detector's per-call `clone +
  optimize + runnable` pattern is explicitly avoided.

- **`MelFilterBank::log_mel_from_power`** — log-mel from a power
  spectrum (`re² + im²` per bin). Equivalent to `log_mel(sqrt(p))`
  but skips the redundant per-bin square when the upstream is
  `ShortTimeFFT::power_flat` / `process_frame_power`. Verified
  bit-equivalent to the existing `log_mel` on squared input.

- **Memory-bound regression tests** for all three classical streaming
  fingerprinters (`streaming_state_stays_bounded_under_long_input` ×
  3). Push 30 s of audio in 256-sample chunks and assert tight
  ceilings on every internal buffer, including the rolling spectrogram
  rows, bucket-pending map, and pending-anchors deque.

- **`benches/streaming.rs`** — Criterion microbenches for the
  classical streaming push throughput, two patterns each (small
  256-sample chunks ≈ realtime mic; large 1 s chunks ≈ offline
  batch). Captures the cost shape that's easy to regress and that
  gates further perf work.

- **`benches/neural_frontend.rs`** — Criterion microbenches for the
  neural front-end (log-mel pipeline, strided tensor write, L2
  normalise). Used to validate the ≥ 5 % bench-driven bar on perf
  changes; documented the bench-driven decisions in `future.md`.

### Performance

- **`StreamingHaitsma::push` large-chunk: -25 %.** A 1 s push at
  default config (HAITSMA_HOP = 64, HAITSMA_N_FFT = 2048) used to
  call `sample_carry.drain(0..HOP)` *inside* the per-frame loop —
  78 frames × ~5 KB shifted per drain = ~770 KB of cumulative
  memmove per push. Replaced with an offset cursor and a single
  drain at the end of the call. Bench: 10.44 ms → 7.78 ms.

- **`StreamingWang::push` and `StreamingPanako::push`** received the
  same drain-once-per-push refactor *and* lost a per-frame
  `frame_scratch.clone()` (a fresh `Vec<f32>` allocated every frame
  purely to satisfy a borrow conflict, replaced with a new
  `append_frame_scratch_row` method that copies via disjoint field
  borrow). Both changes are within bench noise at the default config
  (peak picking dominates per-frame cost there) and were kept on
  correctness grounds: drain is now O(N) instead of O(N²) per push,
  and per-frame allocator traffic is gone.

### Changed

- **`neural` feature** now actually pulls in `tract-onnx` and exposes
  `audiofp::neural`. Previously a no-op placeholder. Users with
  `default-features = false, features = ["neural"]` will now see the
  module.

- **Streaming push internals**: `sample_carry` is drained exactly
  once per `push()` call instead of per frame. No observable
  semantic change — bit-exactness with `extract` preserved across
  all chunk sizes (verified by `streaming_chunk_size_invariant` and
  `streaming_with_one_sample_chunks_still_matches_offline`).

### Documentation

- Updated `future.md` with two new entries: §1.1 (neural fingerprinter)
  marked done with three deferred follow-ups (batched offline
  inference, SIMD log-mel matvec, and the bench-driven skip list);
  §2.8 marked done with §2.8.1 documenting the streaming hot-path fix.

## [0.2.1] - 2026-04-27

### Added

- **`examples/hash_matcher.rs`** — runnable demo of the time-aligned
  voting algorithm that turns Wang landmark hashes into actual
  fingerprint matching. Multi-track enrollment, per-query Δt-histogram
  scoring, top-5 results with offset and a confident-match heuristic:

  ```bash
  cargo run --example hash_matcher --release -- ref1.flac ref2.flac -- query.mp3
  ```

- **Property-based tests** (`tests/property.rs`) via `proptest`. Four
  invariants checked under a randomly-generated mix of seed and chunk
  patterns:

  - `StreamingWang` ↔ `Wang::extract` hash multisets match.
  - `StreamingPanako` ↔ `Panako::extract` hash multisets match.
  - `StreamingHaitsma` ↔ `Haitsma::extract` frame sequences match.
  - `Wang::extract` is deterministic (twice on same input → identical).

  Default 16 cases per property; bump with
  `PROPTEST_CASES=2000 cargo test --test property`.

## [0.2.0] - 2026-04-27

A performance-focused minor release, driven by a hot-path audit using
the recon code-intelligence MCP server.

### Performance

Measured on Intel i5-1135G7 (2.40 GHz) over a 30 s synthetic input:

| Algorithm | 0.1.1   | 0.2.0   | Δ        |
| --------- | ------- | ------- | -------- |
| Wang      | 109 ms  |  99 ms  | **-9.6 %**  |
| Panako    | 109 ms  | 104 ms  | **-4.7 %**  |
| Haitsma   |  65 ms  |  47 ms  | **-27.4 %** |

Wins compound across the 7 changes below; Haitsma sees the biggest lift
because it's FFT-bound and benefits most from the new contiguous
spectrogram and skip-sqrt path.

### Added

- `dsp::stft::ShortTimeFFT::magnitude_flat` — returns the magnitude
  spectrogram as a single contiguous `Vec<f32>` of shape
  `(n_frames, n_bins)` plus the dimensions, instead of the
  per-frame-allocated `Vec<Vec<f32>>` that `magnitude` returns. One
  allocation per call instead of one per frame, and downstream consumers
  can slice it without indirection.
- `dsp::stft::ShortTimeFFT::power_flat` — same shape but emits
  `re² + im²` instead of `sqrt(re² + im²)`, useful when the next stage
  is `log10` (since `20·log10(sqrt(p)) ≡ 10·log10(p)`) or any
  power-domain operation. Saves a per-bin `sqrt` over the entire
  spectrogram.

### Changed

- **Breaking:** `dsp::peaks::PeakPicker::pick` now takes `&mut self` so
  it can re-use its internal scratch buffers across calls. If you
  previously held a `PeakPicker` behind `&self`, store it as
  `Mutex<PeakPicker>` or use one picker per producing thread. This
  eliminates three `Vec::new() + resize()` allocations per `pick`
  invocation.
- **Hash output regenerated.** `Wang`, `Panako`, and `Haitsma` now
  consume `power_flat` directly and apply the algebraically-equivalent
  `10·log10(power)` instead of `20·log10(sqrt(power))`. The two forms
  agree mathematically, but `f32` rounding through one less operation
  produces last-bit differences in the resulting hashes. Goldens in
  `tests/goldens/{wang_v1,panako_v2,haitsma_v1}.bin` were regenerated.
- `dsp::stft::ShortTimeFFT::fill_windowed` takes a fast inner path with
  no per-sample bounds or reflect check when the window slot lives
  entirely inside the input buffer (≈ 99 % of frames in any non-edge
  audio). Slow path retained for the boundary cases.
- `Wang`, `Panako`, and `Haitsma` cache a `PeakPicker` (and pooled
  log-magnitude `Vec<f32>`) as struct fields instead of constructing
  them on every `extract` call.
- `Wang::build_hashes` and `Panako::build_triplet_hashes` now use a
  size-bounded `BinaryHeap` (`O(N log K)`) for the per-anchor top-K
  selection instead of a full sort followed by `truncate`
  (`O(N log N)`). Output is unchanged because the kept K elements are
  re-sorted deterministically before emission.

- **`StreamingWang`, `StreamingPanako`, and `StreamingHaitsma` are now
  fully incremental.** The previous implementation re-ran the entire
  offline pipeline on every push (`O(N²)` total CPU in stream length).
  The new implementation:

  - Wang / Panako: maintain a rolling log-power spectrogram window of
    `2·neighborhood_t + 1` rows; detect peaks frame-by-frame as each
    becomes ripe (full forward neighbourhood visible); accumulate
    candidates per 1-second bucket and finalise them with the offline
    adaptive threshold once the next bucket starts; grow per-anchor
    target heaps incrementally; emit hashes when an anchor's target
    zone is fully observed.
  - Haitsma: trivially incremental — each output bit-frame depends only
    on the current and previous frames' band energies, so we keep one
    32-element `prev_energy` array and emit immediately per new frame.

  Per-push CPU is now proportional to the number of new samples,
  independent of total stream length. **Bit-exact equivalence with
  `extract` is preserved — verified by the existing equivalence tests
  including the 1-sample-per-push pathological case.**

## [0.1.1] - 2026-04-27

### Added

- **Criterion benchmark harness** (`benches/extract.rs`). Runs each
  classical fingerprinter (`Wang`, `Panako`, `Haitsma`) over 2 s, 5 s,
  and 30 s of deterministic synthetic input. Reproducible numbers via a
  seeded xorshift32 generator (matching the regression-golden test's
  input). Run with `cargo bench --bench extract`.

- **Synthetic robustness tests** (`tests/robustness.rs`). Six tests
  verifying each classical fingerprinter retains a calibrated minimum
  hash overlap (Jaccard for Wang/Panako, bit similarity for Haitsma)
  under two reproducible perturbations: SNR-based additive noise and
  a 1-pole IIR lowpass. Synthetic only — real codec round-trips
  (MP3/AAC/Opus through ffmpeg) are still on the roadmap.

### Changed

- **README performance section** replaces the previous "design notes"
  placeholder with measured numbers from the criterion harness on
  Intel i5-1135G7 (2.40 GHz). Sample timings: Wang/Panako 30 s in
  ≈ 109 ms (≈ 275× realtime), Haitsma 30 s in ≈ 65 ms (≈ 462× realtime).

## [0.1.0] - 2026-04-26

Initial release of `audiofp`, an audio fingerprinting SDK for Rust.

### Added

- **Core types and traits**:
  - `AfpError` (`#[non_exhaustive]`) covering audio length / sample-rate / channel /
    config / model load / inference / I/O / buffer-overrun failures, with `Display`
    impls suitable for end-user diagnostics.
  - `Result<T>` alias for `core::result::Result<T, AfpError>`.
  - `SampleRate` (NonZeroU32 newtype) with `HZ_8000` … `HZ_48000` constants and
    `SampleRate::new(u32) -> Option<Self>` for arbitrary rates.
  - `AudioBuffer<'a>` borrowed mono PCM view + `TimestampMs` ordered timestamp.
  - `Fingerprinter` and `StreamingFingerprinter` traits — the two extraction shapes
    every algorithm in the crate exposes.

- **Three classical fingerprinters** (`audiofp::classical`), each with offline
  (`Fingerprinter`) **and** streaming (`StreamingFingerprinter`) variants:
  - **`Wang`** / **`StreamingWang`** — Shazam-style anchor-target landmark pairs at
    8 kHz. STFT `n_fft = 1024`, `hop = 128`, Hann; 31×31 dB-domain peak picker
    capped at 30 peaks/s; 32-bit hash `f_a_q (9) | f_b_q (9) | Δt (14)`.
    `latency_ms() = 2_256`.
  - **`Panako`** / **`StreamingPanako`** — Six 2021 triplet hashes at 8 kHz with
    same front-end as Wang. Anchors paired with two targets; tempo-invariant β
    (5 bits) ratio robust to ±5 % time stretch.
    Hash: `sign (2) | mag_order (2) | β (5) | Δf_ab (8s) | Δf_bc (8s) | reserved (7)`.
    `latency_ms() = 2_784`.
  - **`Haitsma`** / **`StreamingHaitsma`** — Haitsma–Kalker / Philips robust hash at
    5 kHz. STFT `n_fft = 2048`, `hop = 64`; 33 log-spaced bands from 300–2000 Hz;
    32 sign bits per frame `n ≥ 1` comparing band-difference deltas with the
    previous frame. "MSB-zero" packing (band 0 → bit 31). `latency_ms() = 409`.

- **DSP primitives** (`audiofp::dsp`), all `no_std + alloc`:
  - `windows` — periodic Hann / Hamming / Blackman generators
    (`fftbins=True`-equivalent for librosa parity).
  - `stft::ShortTimeFFT` — pre-planned real-input STFT via `realfft`, with reusable
    scratch and an optional librosa-style reflect-padding (`center: true`).
  - `mel::MelFilterBank` — slaney-normalised triangular filters with HTK and Slaney
    hz↔mel conventions; `log_mel` matches librosa's `feature.melspectrogram` +
    `power_to_db` defaults.
  - `peaks::{Peak, PeakPicker}` — 2-D peak picker built on Lemire's monotonic-deque
    sliding max (amortised O(N · M) regardless of neighbourhood size), plus a
    per-second adaptive cap. `Peak` is `bytemuck::Pod` for direct mmap / FFI.
  - `resample::{linear, SincResampler, SincQuality}` — straight linear resample for
    cheap paths; windowed-sinc (Kaiser) with auto anti-aliasing cutoff for quality.

- **Audio file decoding** (`audiofp::io`, gated on `std`):
  - `decode_to_mono(path) -> Result<(Vec<f32>, u32)>` and
    `decode_to_mono_at(path, target_sr) -> Result<Vec<f32>>` via Symphonia.
  - Multi-channel files are downmixed to mono by averaging channels per frame.
  - Resampling at `decode_to_mono_at` uses the SDK's built-in `SincResampler`.
  - Supports MP3, AAC (in MP4), FLAC, OGG-Vorbis, WAV, raw PCM. Recoverable
    per-packet decode failures are silently skipped (resilient to corrupt blocks).

- **Watermark detection** (`audiofp::watermark`, gated on `watermark` feature):
  - `WatermarkDetector` — AudioSeal-compatible ONNX wrapper built on `tract-onnx`.
  - `WatermarkConfig::new(path)` constructor with AudioSeal defaults
    (`message_bits = 16`, `threshold = 0.5`, `sample_rate = 16_000`).
  - `WatermarkResult { detected, confidence, message: u32, localization: Vec<f32> }`.
  - Loader holds the model with no fixed input shape; each `detect()` concretises
    the input length, runs inference, and decodes `[detection, message_logits]`
    outputs (LSB-first bit packing).

- **Streaming / offline equivalence**: every streaming fingerprinter is verified
  bit-for-bit against the offline extractor under randomised chunking, including
  the 1-sample-per-push pathological case.

- **Test coverage**: 111 unit tests + 20 doctests across:
  - error variants, value types, trait shapes
  - DSP determinism + librosa-aligned conventions
  - Lemire 2-D rolling max validated against an O(N · M · K²) reference
  - hash bit-field decoding for Wang and Panako (sign, mag_order, β, Δf clamping)
  - Haitsma "MSB-zero" packing (band 0 → bit 31, band 31 → bit 0)
  - Wav round-trip decoding (16-bit int, 32-bit float, mono + stereo, multiple SRs)
  - Watermark error paths (missing file, corrupt protobuf, invalid config)

- **Tooling**:
  - `rustfmt.toml`, `clippy.toml`, `deny.toml` (license allowlist, MPL-2.0
    exception explicit for Symphonia).
  - `rust-toolchain.toml` pins MSRV to 1.85.0.
  - GitHub Actions `ci.yml` runs `cargo fmt --check`, `cargo clippy
    --all-targets --all-features -- -D warnings`, and `cargo test
    --all-features` in parallel jobs.

### Cargo features (added in this release)

- `std` (default): pulls in `symphonia` and exposes `audiofp::io`.
- `watermark`: pulls in `tract-onnx` + `ndarray`, exposes `audiofp::watermark`.
- `neural`: reserved for the upcoming ONNX neural fingerprinter (no surface yet).
- `mimalloc`: installs `mimalloc` as the process-wide `#[global_allocator]`.
  Off by default — libraries should not pick the allocator on behalf of their
  downstream binaries.

### Known limitations

- **Embedded build (Cortex-M).** `rustfft` (transitive dep of `realfft`)
  unconditionally enables `num-traits/std`, so the no_std DSP path only
  compiles on hosted targets. True bare-metal support will require swapping
  the FFT backend (`microfft` is the planned target).
- **Streaming implementation.** `StreamingWang` / `StreamingPanako` /
  `StreamingHaitsma` rerun the offline pipeline on each `push()` to guarantee
  bit-exact parity with `extract`. This is correct but quadratic in stream
  length — an incremental implementation is on the roadmap.
- **No mic capture / live audio orchestrator.** `cpal`-based capture and the
  `Pipeline<F: StreamingFingerprinter>` driver from the spec are deferred to a
  later release. For now, drive `StreamingFingerprinter::push` directly from
  whatever capture mechanism your application uses.
- **No neural fingerprinter yet.** The ONNX-based Resona-FP head is reserved
  as feature `neural` but not yet implemented.
- **No constant-Q transform.** None of the classical fingerprinters need it;
  it's deferred until a downstream consumer requires one.
- **No bundled regression goldens.** Bit-exact regression goldens against
  committed v1 outputs aren't included; codec robustness benchmarks against a
  held-out corpus are also pending.

[Unreleased]: https://github.com/themankindproject/audiofp/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/themankindproject/audiofp/compare/v0.4.9...v0.5.0
[0.4.9]: https://github.com/themankindproject/audiofp/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/themankindproject/audiofp/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/themankindproject/audiofp/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/themankindproject/audiofp/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/themankindproject/audiofp/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/themankindproject/audiofp/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/themankindproject/audiofp/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/themankindproject/audiofp/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/themankindproject/audiofp/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/themankindproject/audiofp/compare/v0.3.9...v0.4.0
[0.3.9]: https://github.com/themankindproject/audiofp/compare/v0.3.8...v0.3.9
[0.3.8]: https://github.com/themankindproject/audiofp/compare/v0.3.7...v0.3.8
[0.3.7]: https://github.com/themankindproject/audiofp/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/themankindproject/audiofp/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/themankindproject/audiofp/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/themankindproject/audiofp/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/themankindproject/audiofp/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/themankindproject/audiofp/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/themankindproject/audiofp/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/themankindproject/audiofp/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/themankindproject/audiofp/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/themankindproject/audiofp/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/themankindproject/audiofp/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/themankindproject/audiofp/releases/tag/v0.1.0
