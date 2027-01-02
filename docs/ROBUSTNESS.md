# Codec Robustness Methodology

This document describes the test corpus, methodology, and published overlap
numbers used to validate `audiofp`'s fingerprinting algorithms against lossy
codec re-encoding.

## Corpus

| Track | Artist | Duration | License |
|-------|--------|----------|---------|
| **Galway** | Kevin MacLeod | 16 s | CC-BY 3.0 |
| **Furious Freak** | Kevin MacLeod | 16 s | CC-BY 3.0 |

Both tracks are sourced from [incompetech.com](https://incompetech.com) and
redistributed via the [Espressif ESP-ADF audio samples](https://docs.espressif.com/projects/esp-adf/en/latest/design-guide/audio-samples.html).

### How to Obtain

The test assets are checked into `tests/assets/` and ship with the repository.
If you need to regenerate them from scratch:

1. Download the original WAV/FLAC from <https://incompetech.com>
2. Trim to 16 seconds
3. Re-encode using FFmpeg:

```bash
# Lossless references
ffmpeg -i galway.wav -c:a flac galway.flac
ffmpeg -i galway.wav galway.wav  # copy

# Lossy codecs
ffmpeg -i galway.wav -b:a 128k galway.mp3
ffmpeg -i galway.wav -c:a libvorbis -q:a 4 galway.ogg
ffmpeg -i galway.wav -c:a aac -b:a 128k galway.m4a
ffmpeg -i galway.wav -c:a pcm_s16be galway.aiff

# Stereo variant (joint-stereo MP3)
ffmpeg -i galway.wav -ac 2 -b:a 128k galway_stereo.mp3
ffmpeg -i galway.wav -ac 2 -c:a flac galway_stereo.flac

# Sample-rate ladder (Furious Freak)
for sr in 8000 11025 16000 22050 32000 44100; do
  ffmpeg -i freak.wav -ar $sr -b:a 128k freak_${sr}hz.mp3
done
```

### License

All test audio is licensed under **Creative Commons Attribution 3.0** (CC-BY 3.0).
Attribution: "Music by Kevin MacLeod (incompetech.com), licensed under CC-BY 3.0."

Full credits are in [`tests/assets/CREDITS.md`](../tests/assets/CREDITS.md).

## Methodology

### Codec Round-Trip Test

For each algorithm (Wang, Panako, Haitsma):

1. **Reference extraction** — Decode the lossless FLAC and extract fingerprints
   at the algorithm's native sample rate (8 kHz for Wang/Panako, 5 kHz for
   Haitsma).

2. **Lossy extraction** — Decode each lossy variant (MP3 128 kbps, OGG-Vorbis,
   AAC-in-M4A) and extract fingerprints with identical parameters.

3. **Overlap measurement**:
   - **Wang & Panako**: Jaccard similarity of hash sets —
     `|A ∩ B| / |A ∪ B|`
   - **Haitsma**: Per-frame bit similarity —
     `Σ (32 − popcount(frame_a ⊕ frame_b)) / (N × 32)`

4. **Pass criteria**: Each codec must meet a minimum threshold (Wang ≥ 0.25,
   Panako ≥ 0.20, Haitsma ≥ 0.75 for lossy; ≥ 0.95/0.99 for lossless).

### Two-Track Discrimination

5. **Cross-track test** — Extract fingerprints from both Galway and Furious
   Freak (same algorithm, same parameters). The Jaccard overlap between
   different songs must be < 0.05 (random collision floor).

6. **Identification scenario** — Query `galway.mp3` against a "database"
   containing `galway.flac` and `freak.flac`. The correct match must be
   ≥ 5× higher overlap than the incorrect match.

### Additional Robustness Axes

- **Stereo → mono downmix**: Stereo variant vs mono of the same track (≥ 0.25 Jaccard for MP3, ≥ 0.60 for FLAC).
- **Sample-rate ladder**: MP3 files at 8 kHz through 44.1 kHz native rate, all resampled to 8 kHz before fingerprinting. All must produce > 20 hashes.
- **AIFF lossless container**: Must match FLAC at ≥ 0.95 Jaccard.

## Published Numbers

Measured on the Galway corpus (16 s), `audiofp` v0.5.0:

| Codec | Wang (Jaccard) | Panako (Jaccard) | Haitsma (bit-sim) |
|-------|---------------|-----------------|-------------------|
| WAV/FLAC (lossless) | 1.000 | — | 1.000 |
| MP3 128 kbps | 0.40 | 0.49 | 0.93 |
| OGG-Vorbis | 0.36 | 0.49 | 0.90 |
| AAC (M4A) | 0.50 | 0.59 | 0.77 |
| AIFF (lossless) | 1.000 | — | — |
| **Cross-track (different song)** | **0.001** | — | — |

> **Pass thresholds**: Wang ≥ 0.25, Panako ≥ 0.20, Haitsma ≥ 0.75.
> In practice, 5–10 matching hashes suffice for confident identification.

## How to Reproduce

### Quick (run the existing test suite)

```bash
# Run all codec robustness tests
cargo test --test codec_roundtrip --all-features -- --nocapture
cargo test --test codec_extended --all-features -- --nocapture

# Run everything (includes 40 real-audio E2E tests)
cargo test --all-features -- --nocapture 2>&1 | grep -E "(Jaccard|bit-sim|overlap)"
```

### Recognition on 143 recordings

The defaults of the matchers and the maps of `calibrated_score` come from 143
recordings that are not part of the repository, one minute of each. A clip that
starts 20.5 s in is changed and matched against its own recording, with the
default settings. The tables give the percentage found, at the right place
(within 0.6 s). *Speed* moves the pitch along, as on a record; *tempo* keeps it.
Noise is white.

Clips of 10 s, v0.5.0, and in brackets the commit before the new Panako hash,
Haitsma bands, matchers and thresholds:

| Matcher | unchanged | speed ±2 % | ±5 % | ±10 % | tempo ±2 % | ±5 % | noise 10 dB | 3 dB | MP3 |
|---------|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wang | 99 (99) | 0 (0) | 0 (0) | 0 (0) | 88 (1) | 0 (0) | 87 (57) | 66 (21) | 98 (90) |
| Panako | 99 (99) | 100 (0) | 99 (0) | 99 (0) | 99 (87) | 100 (92) | 93 (68) | 78 (41) | 97 (85) |
| Haitsma | 100 (100) | 41 (23) | 0 (0) | 0 (0) | 99 (95) | 33 (3) | 90 (87) | 66 (65) | 99 (99) |

Clips of 5 s:

| Matcher | unchanged | speed ±2 % | ±5 % | ±10 % | tempo ±2 % | ±5 % | noise 10 dB | 3 dB | MP3 |
|---------|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wang | 97 (97) | 0 (0) | 0 (0) | 0 (0) | 92 (44) | 10 (0) | 84 (53) | 64 (25) | 97 (87) |
| Panako | 99 (97) | 98 (0) | 98 (0) | 97 (0) | 96 (85) | 98 (87) | 90 (62) | 70 (36) | 96 (76) |
| Haitsma | 100 (100) | 30 (24) | 0 (0) | 0 (0) | 99 (99) | 98 (94) | 84 (85) | 55 (55) | 99 (99) |

Every clip is also matched against the 142 other recordings: 284 284 comparisons
per matcher and clip length, none of which matches. They come from 143
recordings, so they are not that many independent trials.

### Threshold Calibration

Issue #104 — the defaults must also hold on the real-audio catalog of the
repository (17 tracks, 29 files, same-track cross-codec pairs vs
cross-track pairs). The sweep lives in
[`tests/threshold_calibration.rs`](../tests/threshold_calibration.rs):

```bash
# Print the score/prominence distribution table
cargo test --test threshold_calibration --features all-codecs -- --ignored --nocapture
```

Measured on the catalog (`audiofp` v0.5.0, 17-track corpus):

| Matcher | Positives (n=24) score | Positives prom | Negatives (n=136) score | Negatives prom |
|---------|------------------------|----------------|------------------------|----------------|
| Wang | 0.405 – 1.00 | ≥ 263.5 | 0.000 – 0.002 | ≤ 3.8 |
| Haitsma | 0.888 – 1.00 | ≥ 50.8 | 0.000 – 0.530 | ≤ 2.4 |
| Panako | 0.438 – 1.00 | ≥ 250.1 | 0.000 – 0.002 | ≤ 4.6 |

Every positive pair clears the shipped defaults and every negative pair
fails them (pinned by `*_defaults_separate_all_pairs` in the same file).
Score margins are ≥ 0.35 in all three matchers.

### Speed and tempo changes

[`tests/speed.rs`](../tests/speed.rs) plays a 10 s clip of each of the 17 catalog
tracks slower and faster and matches it against the full track, with the default
settings. *Speed* moves the pitch along, as on a record; *tempo* keeps it. The
table gives how many of the 17 clips are found, at the right place:

| Matcher | unchanged | speed −2 % | +2 % | −5 % | +5 % | tempo −2 % | +2 % | −5 % | +5 % |
|---------|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wang | 17 | 0 | 0 | 0 | 0 | 17 | 17 | 1 | 1 |
| Panako | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 |
| Haitsma | 17 | 11 | 9 | 0 | 0 | 17 | 17 | 9 | 9 |

Panako's hash is made of ratios, of frequencies and of times, which neither kind
of change alters, and its matcher reports the speed to within 0.4 %. Wang and
Haitsma have no tempo model. They find a clip as long as enough of it lines up at
one offset and the pitch stays where it was; Haitsma's bands, a semitone wide,
also stand a small change of pitch.

Every clip is also matched against the 16 other tracks. None of those 2 448
pairs per matcher matches. The highest scores among them are 0.011 (Wang), 0.005
(Panako) and 0.556 (Haitsma), against thresholds of 0.05, 0.05 and 0.60.

```bash
cargo test --features all-codecs --test speed -- --nocapture --test-threads 1
```

### Calibrated confidence (issue #136)

Raw scores live in incompatible units per algorithm (share of landmarks
found, `1 − BER`) and prominence has a different formula per
matcher, so thresholds do not transfer and matchers cannot be fused
without user-invented normalization. `calibrated_score` (one inherent
method per matcher plus query-side helpers on `WangIndex` /
`HaitsmaIndex` / `PanakoIndex`, all in `src/matching/calibration.rs`)
maps each algorithm's score through a closed-form two-parameter logistic
onto one shared probability scale. Raw fields, configs, thresholds, and
`is_match` semantics are untouched.

The maps come from the scores of the 143 recordings above, as clips of 2.2 to
10 s, against themselves and against each other. The highest score between two
different recordings is 0.045 for Wang and 0.035 for Panako, both in clips of
2.2 s (0.016 and 0.024 in clips of 10 s), and 0.57 for Haitsma, in clips of 5 s.

| Matcher | Map | Default threshold | Highest wrong pair maps to |
|---------|-----|---:|---:|
| Wang | σ(200·(score − 0.05)) | 0.05 | 0.27 |
| Panako | σ(200·(score − 0.05)) | 0.05 | 0.05 |
| Haitsma | σ(80·(score − 0.60)) | 0.60 | 0.09 |

Even odds lie at the default threshold. That is deliberately careful: a logistic
regression on the same scores puts them lower, between 0.008 and 0.029 for Wang
and Panako, and makes the maps steeper. But 143 recordings are not every
recording. The constants have a version of their own (`WANG_V2_*`), so a stored
probability can be told from one of another map.

Recalibration recipe (custom catalogs — skewed genres, dense remixes):

1. Re-run the accept-all procedure: `cargo test --test
   threshold_calibration --features all-codecs -- --ignored --nocapture`
   on your catalog (swap in your files for the `CATALOG` table).
2. Read off the score gap: `neg_max` (highest negative score) and
   `pos_min` (lowest positive score).
3. Set `mid = (neg_max + pos_min) / 2` and `k = 2·ln(99) / (pos_min −
   neg_max)` (≈9.19 / gap width) — this maps the gap edges to 0.01/0.99.
4. If the classes overlap (no clean gap), the closed form does not apply —
   fit a real logistic regression on your pair scores instead; the two
   coefficients slot into the same call sites.

### Helper Script

A convenience script is provided at [`scripts/codec_robustness.sh`](../scripts/codec_robustness.sh):

```bash
./scripts/codec_robustness.sh
```

It verifies the corpus is present, runs the codec tests, and formats the
`eprintln!` output into a summary table.

### Full E2E Suite

```bash
# All 40 real-audio tests (codec, sample-rate, stereo, identification)
cargo test --test codec_roundtrip --test codec_extended --test real_audio_e2e --all-features -- --nocapture
```

## Test Files

| File | Test Module | What It Verifies |
|------|-------------|------------------|
| `tests/codec_roundtrip.rs` | `codec_roundtrip` | Wang/Panako/Haitsma vs FLAC reference per codec |
| `tests/codec_extended.rs` | `codec_extended` | AIFF, two-track ID, stereo, sample-rate ladder |
| `tests/real_audio_e2e.rs` | `real_audio_e2e` | Segment matching, gain invariance, determinism, time-stretch, decoder edge cases |
| `tests/speed.rs` | `speed` | Speed and tempo changes of 2 and 5 %, and rejection of other tracks, on the real-audio catalog |
| `tests/robustness.rs` | `robustness` | Synthetic degradation (noise, fade, offset) without real codecs |

## Interpreting Results

- **Jaccard ≥ 0.25 (Wang)**: At least 25% of unique hashes survived lossy
  re-encoding. Given ~1700+ hashes for 16 s, this means 400+ matching hashes —
  far more than the 5–10 needed for identification.

- **Haitsma bit-sim ≥ 0.75**: On average, ≥ 24 of 32 bits per frame are
  identical after re-encoding. With ~1250 frames in 16 s, this gives an
  overwhelming statistical signal.

- **Cross-track < 0.05**: Random hash collisions produce < 0.1% overlap between
  unrelated songs — the "is this the same recording?" question is decidable with
  high confidence.
