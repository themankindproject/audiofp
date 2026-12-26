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

Full credits are in [`tests/assets/CREDITS.md`](tests/assets/CREDITS.md).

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

Measured on the Galway corpus (16 s), `audiofp` v0.3.x:

| Codec | Wang (Jaccard) | Panako (Jaccard) | Haitsma (bit-sim) |
|-------|---------------|-----------------|-------------------|
| WAV/FLAC (lossless) | 1.000 | — | 1.000 |
| MP3 128 kbps | 0.40 | 0.45 | 0.93 |
| OGG-Vorbis | 0.36 | 0.42 | 0.91 |
| AAC (M4A) | 0.50 | 0.54 | 0.77 |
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

# Run everything (includes 44 real-audio E2E tests)
cargo test --all-features -- --nocapture 2>&1 | grep -E "(Jaccard|bit-sim|overlap)"
```

### Threshold Calibration

Issue #104 — matcher threshold defaults are calibrated against the full
real-audio catalog (17 tracks, 29 files, same-track cross-codec pairs vs
cross-track pairs). The sweep lives in
[`tests/threshold_calibration.rs`](tests/threshold_calibration.rs):

```bash
# Print the score/prominence distribution table
cargo test --test threshold_calibration --features all-codecs -- --ignored --nocapture
```

Measured on the catalog (`audiofp` v0.4.1, 17-track corpus):

| Matcher | Positives (n=24) score | Positives prom | Negatives (n=136) score | Negatives prom |
|---------|------------------------|----------------|------------------------|----------------|
| Wang | 0.405 – 1.00 | ≥ 263.5 | 0.000 – 0.001 | ≤ 3.8 |
| Haitsma | 0.888 – 1.00 | ≥ 4.5 | 0.000 – 0.573 | ≤ 1.2 |
| Panako | 0.394 – 1.00 | ≥ 6.9 | 0.000 – 0.003 | ≤ 1.0 |

Every positive pair clears the shipped defaults and every negative pair
fails them (pinned by `*_defaults_separate_all_pairs` in the same file).
Score margins are ≥ 0.35 in all three matchers, so the defaults are not
tuned to the corpus edge — they sit a wide margin from the first FP/FN.

### Speed and tempo changes

[`tests/speed.rs`](tests/speed.rs) plays a 10 s clip of each of the 17 catalog
tracks slower and faster and matches it against the full track, with the default
settings. *Speed* moves the pitch along, as on a record; *tempo* keeps it. The
table gives how many of the 17 clips are found, at the right place:

| Matcher | unchanged | speed −2 % | +2 % | −5 % | +5 % | tempo −2 % | +2 % | −5 % | +5 % |
|---------|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wang | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Panako | 17 | 0 | 0 | 0 | 0 | 16 | 16 | 16 | 15 |
| Haitsma | 17 | 14 | 1 | 0 | 0 | 17 | 17 | 2 | 5 |

Panako copes with another tempo but not with another pitch, because its hash
holds exact frequency differences. Haitsma copes with small changes, and with
slower playback better than faster: its bands are a semitone wide, and in music
tuned to A440 the notes lie nearer to the upper edge of theirs.
[#160](https://github.com/themankindproject/audiofp/issues/160) has the plans
for both.

Every clip is also matched against the 16 other tracks. None of those 2 448
pairs per matcher matches. The highest scores among them are 0.011 (Wang), 0.004
(Panako) and 0.555 (Haitsma), against thresholds of 0.15, 0.15 and 0.65. The
pairs come from 17 recordings, so they are not 2 448 independent trials.

```bash
cargo test --features all-codecs --test speed -- --nocapture --test-threads 1
```

### Calibrated confidence (issue #136)

Raw scores live in incompatible units per algorithm (landmark contrib
ratio, `1 − BER`, cosine) and prominence has a different formula per
matcher, so thresholds do not transfer and matchers cannot be fused
without user-invented normalization. `calibrated_score` (one inherent
method per matcher plus query-side helpers on `WangIndex` /
`HaitsmaIndex` / `PanakoIndex`, all in `src/matching/calibration.rs`)
maps each algorithm's score through a closed-form two-parameter logistic
onto one shared probability scale. Raw fields, configs, thresholds, and
`is_match` semantics are untouched.

Design note — why closed-form, not fitted: the corpus separates perfectly
with wide margins (n=24 positives, n=136 negatives), so fitting logistic
coefficients would be statistically meaningless (perfect separation gives
degenerate infinite weights). Each map instead anchors `mid` at the
measured score-gap midpoint with slope `k` taking the gap edges to
≈0.01/0.99. Two auditable numbers per algorithm, versioned with the
algorithm name (`WANG_V1_*`); a future `wang-v2` must not silently reuse
`v1` calibration.

Measured on the same catalog (`audiofp` v0.4.1, maps in this tree):

| Matcher | Map | FPR @ 0.5 / 0.9 / 0.99 | TPR @ 0.5 / 0.9 / 0.99 |
|---------|-----|------------------------|------------------------|
| Wang (`mid` 0.20, `k` 22) | σ(22·(score − 0.20)) | 0/136 at all three | 24/24, 24/24, 23/24 |
| Haitsma (`mid` 0.73, `k` 29) | σ(29·(score − 0.73)) | 0/136 at all three | 24/24, 24/24, 23/24 |
| Panako (`mid` 0.24, `k` 19) | σ(19·(score − 0.24)) | 0/136 at all three | 24/24, 24/24, 22/24 |
| Neural | σ(20·(score − min_cosine)) | — (no corpus coverage) | — (no corpus coverage) |

The sub-24/24 cells at the 0.99 cutoff are exact arithmetic, not a
measurement gap: the weakest positives sit just under 0.99 by
construction — Wang 0.405 → ≈0.989, Haitsma 0.888 → ≈0.990, Panako's new
0.394 edge (an acidjazz ogg pair from the corpus expansion; the map was
fit when the edge was 0.480) → ≈0.949. Every other positive maps above
its row's cutoff. The maps are unchanged: all 24 positives still score
≥ 0.94 and all 136 negatives ≤ 0.011, so separation is intact — the
corpus grew under fixed constants, and the table reports that honestly
rather than refitting a week after release.

Caveats, stated plainly: the corpus is small (24 positives), so these
tables confirm separation, not a fitted ROC — any threshold between the
gap edges achieves the same perfect split. The neural map is provisional
(no embedding corpus; cosine scales vary by model) with a deliberately
conservative slope; its midpoint anchors at each deployment's own
`min_cosine` so the decision boundary always maps to exactly 0.5.

Recalibration recipe (custom catalogs — skewed genres, dense remixes):

1. Re-run the accept-all procedure: `cargo test --test
   threshold_calibration --features all-codecs -- --ignored --nocapture`
   on your catalog (swap in your files for the `CATALOG` table).
2. Read off the score gap: `neg_max` (highest negative score) and
   `pos_min` (lowest positive score).
3. Set `mid = (neg_max + pos_min) / 2` and `k = 2·ln(99) / (pos_min −
   neg_max)` (≈9.19 / gap width) — this maps the gap edges to 0.01/0.99
   exactly as the shipped constants do.
4. If the classes overlap (no clean gap), the closed form does not apply —
   fit a real logistic regression on your pair scores instead; the two
   coefficients slot into the same call sites.

### Helper Script

A convenience script is provided at [`scripts/codec_robustness.sh`](scripts/codec_robustness.sh):

```bash
./scripts/codec_robustness.sh
```

It verifies the corpus is present, runs the codec tests, and formats the
`eprintln!` output into a summary table.

### Full E2E Suite

```bash
# All 44 real-audio tests (codec, sample-rate, stereo, identification)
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
