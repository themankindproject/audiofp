#!/usr/bin/env bash
# Bounded smoke run for every libFuzzer target in fuzz/Cargo.toml.
#
# Usage:
#   ./scripts/fuzz_smoke.sh
#   MAX_RUNS=500 MAX_TOTAL_TIME=15 ./scripts/fuzz_smoke.sh
#
# Exits non-zero when any target fails or when the target list drifts.
#
# libFuzzer starts without a corpus from inputs of a few bytes and makes them
# longer only slowly. A short run then never gets past the first length check or
# magic number, whatever the target. So `-len_control=0` allows the whole
# `MAX_LEN` from the start, and the targets that decode files start from the
# beginnings of real ones.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MAX_RUNS="${MAX_RUNS:-1000}"
MAX_TOTAL_TIME="${MAX_TOTAL_TIME:-30}"
MAX_LEN="${MAX_LEN:-8192}"

# Source of truth is the [[bin]] entries in fuzz/Cargo.toml; the array below
# must match them exactly.
EXPECTED_COUNT="$(grep -c '^\[\[bin\]\]' "$PROJECT_ROOT/fuzz/Cargo.toml")"

TARGETS=(
  streaming_wang_equiv
  streaming_panako_equiv
  streaming_haitsma_equiv
  haitsma_hash_roundtrip
  sinc_resampler
  decode_bytes
  decode_resample
  serial_roundtrip
  matching_malformed
  classical_watermark
)

if [[ "${#TARGETS[@]}" -ne "$EXPECTED_COUNT" ]]; then
  echo "expected $EXPECTED_COUNT fuzz targets, found ${#TARGETS[@]}" >&2
  exit 1
fi

SEEDS="$(mktemp -d)"
trap 'rm -rf "$SEEDS"' EXIT
for format in wav flac mp3 ogg m4a aac aiff; do
  # Half of `MAX_LEN` leaves room to grow.
  head -c "$((MAX_LEN / 2))" "$PROJECT_ROOT/tests/assets/galway.$format" > "$SEEDS/$format"
done

cd "$PROJECT_ROOT/fuzz"

for target in "${TARGETS[@]}"; do
  echo "=== Fuzzing $target (${MAX_RUNS} runs, ${MAX_TOTAL_TIME}s cap) ==="
  corpus=()
  if [[ "$target" == decode_* ]]; then
    # The first directory is the one that new inputs are written to.
    mkdir -p "corpus/$target"
    corpus=("corpus/$target" "$SEEDS")
  fi
  cargo +nightly fuzz run --sanitizer=none "$target" ${corpus[@]+"${corpus[@]}"} -- \
    -max_total_time="$MAX_TOTAL_TIME" \
    -runs="$MAX_RUNS" \
    -max_len="$MAX_LEN" \
    -len_control=0
done

echo "all ${#TARGETS[@]} fuzz targets completed smoke run"
