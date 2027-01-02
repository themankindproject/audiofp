//! How much memory the codebooks of a Vorbis stream take once unpacked.
//!
//! A codebook is a few bytes in the file and can unpack to megabytes: 24 bits
//! declare up to 131 072 entries of up to 32 numbers, and a few more give all of
//! them their code lengths. Symphonia limits one codebook but not all 256
//! together, and unpacks them when it makes the decoder, before a sample is
//! decoded and a limit on samples can apply. A file of a kilobyte took 11 GB.
//!
//! So the headers are read here first, without unpacking anything.

/// Most memory the codebooks of one stream may take, as estimated by
/// [`table_bytes`], which puts those of `libvorbis` at 5 to 6 MB.
pub(super) const MAX_TABLE_BYTES: u64 = 64 << 20;

/// Length of the identification header, which the setup header follows.
const IDENT_LEN: usize = 30;
/// Packet type and signature in front of the setup header.
const SETUP_PREFIX: &[u8; 7] = b"\x05vorbis";
/// Symphonia rejects a codebook with more dimensions or entries.
const MAX_DIMENSIONS: u32 = 32;
const MAX_ENTRIES: u32 = 128 * 1024;
/// Symphonia's code table is made of blocks of up to 256 slots of 12 bytes.
const BLOCK_BYTES: u64 = 256 * 12;

/// Estimate, from above, of the bytes that Symphonia needs for the codebooks
/// in `extra_data`, the headers a container hands to the decoder.
///
/// Headers that are malformed count up to where they go wrong: there the
/// decoder gives up as well.
pub(super) fn table_bytes(extra_data: &[u8]) -> u64 {
    let mut bytes = 0;
    if let Some(setup) = setup_header(extra_data) {
        let _ = add_codebooks(&mut Bits::new(setup), &mut bytes);
    }
    bytes
}

/// The setup header behind its prefix. Containers store the headers one after
/// the other, without the comment header, or all three with their lengths in
/// front ("Xiph lacing", recognised by its first byte).
fn setup_header(extra_data: &[u8]) -> Option<&[u8]> {
    let setup = if extra_data.first() == Some(&2) {
        let mut rest = extra_data[1..].iter();
        let mut skipped = 0_usize;
        for _ in 0..2 {
            loop {
                let &byte = rest.next()?;
                skipped = skipped.checked_add(usize::from(byte))?;
                if byte < 255 {
                    break;
                }
            }
        }
        rest.as_slice().get(skipped..)?
    } else {
        extra_data.get(IDENT_LEN..)?
    };
    setup.strip_prefix(SETUP_PREFIX)
}

/// Add what each codebook takes to `bytes`, until one is malformed (`None`) or
/// the sum is over the limit.
fn add_codebooks(bits: &mut Bits<'_>, bytes: &mut u64) -> Option<()> {
    let books = bits.read(8)? + 1;
    for _ in 0..books {
        if *bytes > MAX_TABLE_BYTES {
            return None;
        }
        if bits.read(24)? != 0x56_4342 {
            return None;
        }
        let dimensions = bits.read(16)?;
        let entries = bits.read(24)?;
        if dimensions == 0 || dimensions > MAX_DIMENSIONS || entries > MAX_ENTRIES {
            return None;
        }
        *bytes += 64 + 5 * u64::from(entries);

        // Codes longer than 8, 16 and 24 bits. Those are found through one,
        // two and three blocks more. A block holds at least two codes, since
        // no code may be left unused, and there is one for each beginning.
        let mut longer_than = [0_u64; 3];
        let mut count = |length: u32, codes: u32| {
            for (counter, limit) in longer_than.iter_mut().zip([8, 16, 24]) {
                if length > limit {
                    *counter += u64::from(codes);
                }
            }
        };
        if bits.read(1)? == 1 {
            // Ordered by length: how many codes each length has.
            let mut length = bits.read(5)? + 1;
            let mut left = entries;
            while left > 0 {
                let codes = bits.read(32 - left.leading_zeros())?;
                count(length, codes);
                left = left.checked_sub(codes)?;
                length += 1;
            }
        } else {
            let sparse = bits.read(1)? == 1;
            for _ in 0..entries {
                if !sparse || bits.read(1)? == 1 {
                    count(bits.read(5)? + 1, 1);
                }
            }
        }
        let blocks = 1 + longer_than
            .iter()
            .zip([1 << 8, 1 << 16, 1 << 24])
            .map(|(&codes, beginnings)| (codes / 2).min(beginnings))
            .sum::<u64>();
        *bytes += blocks * BLOCK_BYTES;

        let lookup = bits.read(4)?;
        if lookup == 0 {
            continue;
        }
        bits.skip(64)?;
        let value_bits = bits.read(4)? + 1;
        bits.skip(1)?;
        let values = match lookup {
            1 => root(entries, dimensions),
            2 => u64::from(entries) * u64::from(dimensions),
            _ => return None,
        };
        bits.skip(values * u64::from(value_bits))?;
        *bytes += u64::from(entries) * u64::from(dimensions) * 4;
    }
    Some(())
}

/// The largest whole number whose `degree`-th power is at most `n`.
fn root(n: u32, degree: u32) -> u64 {
    let n = u64::from(n);
    let (mut low, mut high) = (0, n);
    while low < high {
        let middle = (low + high).div_ceil(2);
        if middle.checked_pow(degree).is_some_and(|power| power <= n) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

/// Reads numbers that are packed from the lowest bit up.
struct Bits<'a> {
    bytes: &'a [u8],
    /// Position in bits.
    at: u64,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn skip(&mut self, bits: u64) -> Option<()> {
        let end = self.at.checked_add(bits)?;
        (end <= self.bytes.len() as u64 * 8).then(|| self.at = end)
    }

    /// At most 32 bits.
    fn read(&mut self, bits: u32) -> Option<u32> {
        let (byte, shift) = ((self.at / 8) as usize, self.at % 8);
        self.skip(u64::from(bits))?;
        let mut window = [0; 8];
        let available = self.bytes.len().saturating_sub(byte).min(8);
        window[..available].copy_from_slice(&self.bytes[byte..byte + available]);
        Some(((u64::from_le_bytes(window) >> shift) & ((1 << bits) - 1)) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs numbers from the lowest bit up.
    #[derive(Default)]
    struct Writer {
        bytes: Vec<u8>,
        used: u32,
    }

    impl Writer {
        fn put(&mut self, value: u32, bits: u32) {
            for i in 0..bits {
                if self.used.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << (self.used % 8);
                self.used += 1;
            }
        }
    }

    /// Headers with `books` codebooks, each of `entries` codes of one length
    /// and `dimensions` numbers per entry, which takes a few bytes.
    fn headers(books: u32, entries: u32, dimensions: u32) -> Vec<u8> {
        let mut bits = Writer::default();
        bits.put(books - 1, 8);
        for _ in 0..books {
            bits.put(0x56_4342, 24);
            bits.put(dimensions, 16);
            bits.put(entries, 24);
            bits.put(1, 1); // ordered by length
            bits.put(entries.ilog2() - 1, 5); // all codes as long as they need to be
            bits.put(entries, entries.ilog2() + 1);
            bits.put(1, 4); // one multiplicand for every dimension
            bits.put(0, 32);
            bits.put(0, 32);
            bits.put(0, 4);
            bits.put(0, 1);
            bits.put(0, root(entries, dimensions) as u32);
        }
        let mut bytes = vec![0; IDENT_LEN];
        bytes[0] = 1;
        bytes.extend(SETUP_PREFIX);
        bytes.extend(bits.bytes);
        bytes
    }

    #[test]
    fn many_large_codebooks_are_over_the_limit() {
        let bomb = headers(8, 1 << 17, 31);
        assert!(bomb.len() < 400, "{} bytes", bomb.len());
        assert!(table_bytes(&bomb) > MAX_TABLE_BYTES);
        // More and larger ones than libvorbis has.
        let usual = headers(40, 1 << 12, 8);
        let bytes = table_bytes(&usual);
        assert!((5_000_000..MAX_TABLE_BYTES).contains(&bytes), "{bytes}");
    }

    /// Matroska and MP4 may keep the three headers with their lengths.
    #[test]
    fn both_ways_to_store_the_headers_are_read() {
        let plain = headers(3, 1 << 10, 4);
        let (ident, setup) = plain.split_at(IDENT_LEN);
        let comment = [b'c'; 300];
        let mut laced = vec![2, IDENT_LEN as u8, 255, 45];
        laced.extend(ident);
        laced.extend(comment);
        laced.extend(setup);
        assert!(table_bytes(&plain) > 3 * 1_024 * 4 * 4);
        assert_eq!(table_bytes(&laced), table_bytes(&plain));
    }

    #[test]
    fn headers_that_are_cut_short_or_random_do_not_panic() {
        let whole = headers(5, 1 << 12, 8);
        let bytes = table_bytes(&whole);
        for length in 0..whole.len() {
            assert!(table_bytes(&whole[..length]) <= bytes);
        }
        let mut x = 1_u32;
        for _ in 0..20_000 {
            let mut noisy = whole.clone();
            for _ in 0..3 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let at = x as usize % noisy.len();
                noisy[at] = (x >> 24) as u8;
            }
            let _ = table_bytes(&noisy);
        }
    }

    #[test]
    fn root_is_the_largest_whole_number_below() {
        for (n, degree, expected) in [
            (0, 1, 0),
            (1, 32, 1),
            (6_560, 8, 2),
            (6_561, 8, 3),
            (131_072, 1, 131_072),
            (131_072, 17, 2),
            (131_071, 17, 1),
        ] {
            assert_eq!(root(n, degree), expected, "{n}, {degree}");
        }
    }
}
