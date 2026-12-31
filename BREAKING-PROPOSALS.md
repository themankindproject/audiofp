# Proposed changes that are not backward compatible

This file lists what the November 2026 review of 0.4.6 found and left alone
because doing it would change a public signature, an error a caller can match
on, a fingerprint, a match result, a detector score, or a project rule.
Everything that could be done without any of that shipped in 0.4.7 and later.
For some entries a compatible way turned up afterwards; they stay here, marked
as done, so that the numbering holds. Nothing else in this file is implemented.

The December 2026 review added more, tracked in
[#160](https://github.com/themankindproject/audiofp/issues/160):
Panako's tempo behaviour, how the matchers count votes, and API clean-up.

Each entry says what would change for a caller, why it cannot be done
compatibly, and what it would buy. Entries are grouped by what they break
and, within a group, ordered by how much they are worth.

## 1. Fingerprints would change

The hash output of `Wang`, `Panako` and `Haitsma` is pinned to the bit by
`tests/regression.rs`, `tests/real_audio_golden.rs` and
`tests/cross_platform_determinism.rs`. Anything here needs new goldens and
means a catalog built with an older version may not match one built with a
newer one on the affected inputs.

### 1.1 A vectorised FFT

Done without breaking anything: `dsp::fft` takes the steps of rustfft's scalar
plan on eight frames at once, so every value keeps its bits.

### 1.2 Decibels only for peak candidates

Done without breaking anything: the picker compares powers and looks at the dB
values only when two powers are within a few units in the last place, so cells
that tie in dB still count as a plateau.

### 1.3 One dB path for the last cells of an offline extract

- **Now.** Offline `Wang` and `Panako` convert the spectrogram eight cells at
  a time and finish the last `total % 8` cells of the whole buffer (the top
  bins of the final frame) with scalar `libm::log2f`. Streaming converts every
  cell on the 8-lane path. The two can differ by one unit in the last place.
- **Change.** Pad the offline tail so it takes the 8-lane path too.
- **Breaks.** Offline hashes could change for a signal whose top bins tie
  exactly in the final frame. Real audio does not do that; a synthetic
  stationary signal can, and then offline and streaming disagree by a few
  peaks today.
- **Worth.** Removes the last known offline/streaming difference.

### 1.4 Resampler quality

- **Now.** `SincQuality::default()` is 32 input samples either side whatever
  the ratio, so when decimating the filter's transition is wide: 48 kHz to
  16 kHz attenuates just above the new Nyquist by about 23 dB, not the 80 dB
  the Kaiser window suggests. The kernel phase is the fractional position
  truncated to 1/256 of a sample (an error near −55 dB at 4 kHz).
- **Change.** Scale the tap count with the decimation ratio by default, and
  round or interpolate the phase.
- **Breaks.** Every resampled sample changes, so the fingerprint of any file
  that is not already at the extractor's rate changes. The pinned resampler
  hashes change too. `decode_to_mono_at` gets slower in proportion to the
  ratio.
- **Worth.** Less aliasing into the band the fingerprints read. Whether
  recognition improves is not measured.

### 1.5 Haitsma frames from the band alone

- **Now.** Haitsma runs a 2048-point transform per frame and reads 33 bands
  from part of the spectrum.
- **Change.** Compute only the bins the bands use (a decimated or zoom
  transform).
- **Breaks.** Different arithmetic, so band energies move in the last bits
  and frames whose band differences are near zero can flip a bit.
- **Worth.** Unmeasured.

## 2. Match results would change

### 2.1 Gate Haitsma index candidates before verifying

- **Now.** `HaitsmaIndex::query` verifies every reference that shares a
  single exact 32-bit frame with the query, at up to eight offsets. It starts
  with the reference that has the most hits, whose error rate then lets it
  abandon the others early.
- **Change.** Verify only references with at least two hits at one offset, or
  a minimum number of hits overall.
- **Breaks.** Recall. A true match whose bit error rate is above roughly 25 %
  can have a single exact frame in common and would be lost.
- **Worth.** The dominant cost of a query that has no match, on a catalog where
  candidates run to the thousands.

### 2.2 Stop Panako's RANSAC early

- **Now.** 128 candidate lines are always tried. Each distinct line is counted
  once, and only until it can no longer beat the best one, which removed most
  of the cost without changing any result.
- **Change.** Stop once no better line has appeared for a while.
- **Breaks.** Which of two nearly equal lines wins can change, and with it the
  reported offset and time scale in the last digits.
- **Worth.** Little now that repeated lines are counted once.

### 2.3 Discount frames that are silent on both sides in `HaitsmaMatcher`

- **Now.** Two different tracks that are both partly silent (clips padded with
  zeros to the same length, for instance) can match on their silence. Only a
  wholly degenerate region is rejected.
- **Change.** Leave frames that are silent in both fingerprints out of the bit
  error rate.
- **Breaks.** Scores and match decisions for any pair with shared silence.
- **Worth.** Removes a known false-match case.

## 3. Errors a caller can match on would change

### 3.1 A WAV or AIFF with more than 64 channels

- **Now.** `AfpError::Io` of kind `InvalidData`, from the header check. The
  same file as FLAC or Matroska gives `AfpError::UnsupportedChannels`. The
  module docs now describe this as it is.
- **Change.** Return `UnsupportedChannels` from the header check.
- **Breaks.** The variant and the `Display` text for those files.

### 3.2 Decode failures keep their kind

- **Now.** Every decode failure is `AfpError::Io` of kind `Other` with a
  message. A read fault (`PermissionDenied`, `TimedOut`, a failing disk)
  has the same kind as a corrupt or unsupported file. The original error is
  kept as the `source()` of the `std::io::Error`, for callers that look there.
- **Change.** Pass a real I/O error through unchanged; use `InvalidData` for
  corrupt data and `Unsupported` when no format reader fits.
- **Breaks.** `err.kind()` for callers that match on `Other`.
- **Worth.** A service can tell a bad upload from its own disk fault by the
  kind alone.

### 3.3 A lenient decode in which every packet failed

- **Now.** `decode_to_mono` returns `Ok` with no samples, and the failure
  shows up later as `AudioTooShort` from `extract`.
- **Change.** Return an error when no packet decoded and at least one was
  skipped.
- **Breaks.** `Ok(empty)` becomes `Err` for those files.

### 3.4 Oversize `.afp` files

- **Now.** `InputTooLarge` names no file, although `load_all_cached` documents
  that errors identify the offending file, and its message advises raising a
  limit that is a constant.
- **Change.** Carry the path (a new field, or an `Io` wrapper) and drop the
  advice from the message.
- **Breaks.** The variant's shape or its `Display` text.

### 3.5 `StreamingNeuralEmbedder::new` and `batch_size`

No longer needed: the neural embedder is removed
([#157](https://github.com/themankindproject/audiofp/issues/157)).

### 3.6 Samples too large to transform

- **Now.** The classical watermark accepts any finite sample. Samples from
  roughly `1e36` upward overflow the transform: `embed` returns non-finite
  samples, and `detect` reports no payload and a score of 0 (LogHost
  reported `-inf` before this review).
- **Change.** Reject such input with an error.
- **Breaks.** A new error where there was none; it needs a variant or a
  message under `Config`.

### 3.7 `DecodeStats` when decoding fails

Done without breaking anything: `decode_to_mono_report_detailed` returns them
beside the result, and `decode_to_mono_report` stays as it is.

## 4. Detector scores would change

Payloads would not, on anything measured, but `ClassicalResult::score` is a
public number and both changes, as first planned, moved it in about the sixth
digit.

### 4.1 LogHost detection on the real-input FFT

No longer needed: detection now transforms eight frames at once with the same
arithmetic, so scores keep their bits.

### 4.2 QIM alignment search eight carriers at a time

Done without breaking anything: `lane_math` takes the steps of `libm`'s
`log10f` and `sincosf` on eight carriers at once, so scores keep their bits. A
detection that has to search is about 2.4 times faster.

## 5. Public API to remove or tighten (the 0.5.0 batch)

- **`dsp::peaks::rolling_max_2d_pooled`**, deprecated since 0.4.6, and about
  70 lines of helper code that only it and the tests use.
- **`MelFilterBank`'s public fields** made private behind accessors. Done for
  0.5.0.
- **`#[non_exhaustive]` on the configuration structs**, so a field can be
  added later without another breaking release. Done for 0.5.0, for the decode
  and cache types too.
- **`matching::score_compare`** is not a total order when a score is NaN.
  The docs now warn against using it in `sort_by`. Making it total would
  change where NaN sorts.

## 6. Needs a decision on project rules, not on the API

### 6.1 Opening a FIFO that has no writer

Done within the rules: when a `timeout` is set, a helper thread opens the FIFO
and is released once the time is up. That takes neither `unsafe` nor a new
dependency, which clearing `O_NONBLOCK` with `fcntl` would have.

A writer that connects and then sends nothing still blocks the read, whatever
the `timeout`.

### 6.2 Removing a reference from a large Wang or Panako index

- **Now.** `remove` scans the whole table to delete one reference (`remove_many`
  shares that scan across a batch, and this review made it about four times
  faster).
- **Change.** Keep each reference's own key list, as `HaitsmaIndex` does.
- **Breaks.** Nothing in the API, but memory per reference goes up by about
  four bytes per hash. It is listed here because it trades memory every user
  pays for latency only some need.
