//! Bit-exact regression tests against committed v1 hash output.
//!
//! Each test:
//!   1. Generates a deterministic synthetic input (xorshift32 + two tones).
//!   2. Runs the corresponding fingerprinter.
//!   3. Compares its byte representation against `tests/goldens/<algo>.bin`.
//!
//! Each golden file is `<8-byte magic> <bytemuck-cast hash bytes>`. The
//! magic prefix catches `#[repr(C)]` field reordering regressions: a
//! silent swap of `hash` and `t_anchor` in `WangHash` (or analogous
//! fields in `PanakoHash` / the Haitsma `u32` frame) would still
//! produce 4-byte-aligned output but the magic would no longer match
//! the algorithm, so the test fails with a clear message rather than
//! silently accepting a byte-for-byte "match" of garbage.
//!
//! To regenerate the goldens after an *intentional* output change:
//!
//! ```bash
//! UPDATE_GOLDENS=1 cargo test --test regression
//! ```
//!
//! The PR description must justify the regeneration — these files protect
//! against unintentional numeric drift.

mod common;

use std::path::Path;

use audiofp::classical::{Haitsma, Panako, PanakoHash, Wang, WangHash};
use audiofp::{Fingerprinter, SampleRate};

const SECS: f32 = 6.0;
const GOLDEN_DIR: &str = "tests/goldens";

const MAGIC_WANG: &[u8; 8] = b"AFPWANG\0";
const MAGIC_PANAKO: &[u8; 8] = b"AFPPANK\0";
const MAGIC_HAITSMA: &[u8; 8] = b"AFPHAIT\0";

/// The shared two-tone signal (880 + 1320 Hz), [`SECS`] long.
fn synth(seed: u32, sr: u32) -> Vec<f32> {
    common::audio_gen::two_tone(seed, sr, (sr as f32 * SECS) as usize)
}

/// Build a `<magic> <bytes>` golden file payload.
fn with_magic(magic: &[u8; 8], bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(magic.len() + bytes.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(bytes);
    out
}

/// Write a golden file (panicking with a helpful message if we're not
/// in update mode and the file is missing).
fn write_golden(path: &Path, payload: &[u8]) {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(path, payload).unwrap();
    eprintln!(
        "[goldens] wrote {} ({} bytes)",
        path.display(),
        payload.len()
    );
}

/// Read a golden file, validating the per-algorithm magic header.
fn read_golden(path: &Path, magic: &[u8; 8], label: &str) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "golden file {} missing or unreadable: {e}\n\
             Run with UPDATE_GOLDENS=1 cargo test --test regression to (re)generate.",
            path.display(),
        )
    });
    if bytes.len() < magic.len() || &bytes[..magic.len()] != magic {
        panic!(
            "{label} golden {} is missing the {} magic header\n  \
             got: {:?}\n  \
             want: {:?}\n\
             This usually means the file was generated against an older\n\
             version of this test. Re-run with\n  \
             UPDATE_GOLDENS=1 cargo test --test regression",
            path.display(),
            label,
            &bytes[..bytes.len().min(magic.len())],
            magic.as_slice(),
        );
    }
    bytes[magic.len()..].to_vec()
}

/// Friendly error message helper that doesn't dump tens of KB on failure.
fn assert_bytes_equal(actual: &[u8], expected: &[u8], label: &str) {
    if actual == expected {
        return;
    }
    let first_diff = actual
        .iter()
        .zip(expected.iter())
        .position(|(a, b)| a != b)
        .unwrap_or(actual.len().min(expected.len()));
    panic!(
        "{label} hash output drift detected\n  \
         actual:   {} bytes\n  \
         expected: {} bytes\n  \
         first byte mismatch at offset {first_diff}\n\
         If this change is intentional, regenerate with:\n  \
         UPDATE_GOLDENS=1 cargo test --test regression",
        actual.len(),
        expected.len(),
    );
}

#[test]
fn wang_v1_golden() {
    let samples = synth(0xCAFE, 8_000);
    let mut wang = Wang::default();

    let fp = wang.extract(&samples, SampleRate::HZ_8000).unwrap();

    let bytes = bytemuck::cast_slice::<WangHash, u8>(&fp.hashes);
    let path = Path::new(GOLDEN_DIR).join("wang_v1.bin");

    if std::env::var_os("UPDATE_GOLDENS").is_some() {
        write_golden(&path, &with_magic(MAGIC_WANG, bytes));
    }
    let expected = read_golden(&path, MAGIC_WANG, "Wang");
    assert_bytes_equal(bytes, &expected, "Wang");
}

/// Noise of sixteen levels that repeats every few dozen samples: most frames
/// are the same, so powers tie everywhere.
fn repeating_noise(seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    let mut next = |n: u32| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x >> 8) % n
    };
    let period = 32_usize << next(6);
    let len = 16_000 + next(12_000) as usize;
    let quiet = next(8_000) as usize;
    let noise: Vec<f32> = (0..period).map(|_| (next(16) as f32 - 7.5) / 8.0).collect();
    (0..len)
        .map(|i| if i < quiet { 0.0 } else { noise[i % period] })
        .collect()
}

/// Where powers tie, the last bit of a dB value decides, and no recording
/// shows a change in that. These are the hashes of 0.4.9, whose fingerprints
/// have to stay valid. (Each of these signals once got others.)
#[test]
fn wang_hashes_of_tied_powers_are_those_of_0_4_9() {
    for (seed, n_hashes, expected) in [
        (137, 937, 0x5777_2105_3614_e5e9_u64),
        (143, 957, 0xd684_80b9_fd02_a735),
        (195, 778, 0xb3ca_533d_15ef_7d4d),
        (230, 564, 0x2d3a_bdea_5856_ef84),
        (326, 791, 0xd8a6_306b_1c41_ff61),
        (398, 695, 0x73e3_9e37_9b13_ce94),
    ] {
        let samples = repeating_noise(seed);
        let fp = Wang::default()
            .extract(&samples, SampleRate::HZ_8000)
            .unwrap();
        let bytes = fp
            .hashes
            .iter()
            .flat_map(|h| [h.hash, h.t_anchor])
            .flat_map(u32::to_le_bytes);
        let digest = bytes.fold(0xcbf2_9ce4_8422_2325_u64, |digest, byte| {
            (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
        assert_eq!(
            (fp.hashes.len(), digest),
            (n_hashes, expected),
            "seed {seed}"
        );
    }
}

#[test]
fn panako_v3_golden() {
    let samples = synth(0xCAFE, 8_000);
    let mut panako = Panako::default();

    let fp = panako.extract(&samples, SampleRate::HZ_8000).unwrap();

    let bytes = bytemuck::cast_slice::<PanakoHash, u8>(&fp.hashes);
    let path = Path::new(GOLDEN_DIR).join("panako_v3.bin");

    if std::env::var_os("UPDATE_GOLDENS").is_some() {
        write_golden(&path, &with_magic(MAGIC_PANAKO, bytes));
    }
    let expected = read_golden(&path, MAGIC_PANAKO, "Panako");
    assert_bytes_equal(bytes, &expected, "Panako");
}

#[test]
fn haitsma_v2_golden() {
    let samples = synth(0xCAFE, 5_000);
    let mut h = Haitsma::default();
    let fp = h.extract(&samples, SampleRate::HZ_5000).unwrap();

    let bytes = bytemuck::cast_slice::<u32, u8>(&fp.frames);
    let path = Path::new(GOLDEN_DIR).join("haitsma_v2.bin");

    if std::env::var_os("UPDATE_GOLDENS").is_some() {
        write_golden(&path, &with_magic(MAGIC_HAITSMA, bytes));
    }
    let expected = read_golden(&path, MAGIC_HAITSMA, "Haitsma");
    assert_bytes_equal(bytes, &expected, "Haitsma");
}
