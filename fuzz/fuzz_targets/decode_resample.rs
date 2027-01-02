#![no_main]

use std::sync::atomic::{AtomicU64, Ordering};

use libfuzzer_sys::fuzz_target;

static SEQ: AtomicU64 = AtomicU64::new(0);

// The input is the file as it is, so that a real one can be a seed, and then
// three bytes that choose the rate and the mode.
fuzz_target!(|input: &[u8]| {
    let Some((data, &[low, high, strict])) = input.split_last_chunk::<3>() else {
        return;
    };
    if data.len() > 500_000 {
        return;
    }
    let sr = u32::from(u16::from_le_bytes([low, high])).clamp(1_000, 48_000);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let hash = data
        .iter()
        .fold(0u64, |acc, &b| acc.wrapping_mul(31).wrapping_add(b as u64));
    let path = std::env::temp_dir().join(format!(
        "audiofp_fuzz_at_{}_{}_{hash:016x}.bin",
        std::process::id(),
        n
    ));
    if std::fs::write(&path, data).is_ok() {
        let limits = audiofp::io::DecodeLimits::both(500_000, 250_000);
        let limits = if strict & 1 == 1 {
            limits.strict()
        } else {
            limits
        };
        let _ = audiofp::io::decode_to_mono_at_limited(&path, sr, limits);
        let _ = audiofp::io::decode_to_mono_report(&path, limits);
        let _ = std::fs::remove_file(&path);
    }
});
