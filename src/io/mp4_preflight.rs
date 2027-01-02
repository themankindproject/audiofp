//! A check of the fragments of an MP4 file before Symphonia reads it.
//!
//! A track run (`trun`) declares how many samples it has. Their sizes and
//! durations may be left to defaults, so 20 bytes can declare four billion of
//! them. Symphonia counts through them one by one, in the middle of opening the
//! file, where no timeout can stop it: a file of 935 bytes took a minute.

use std::io::{BufReader, ErrorKind, Read, Seek};

/// How far Symphonia looks for the beginning of a file it can read.
const PROBE_DEPTH: usize = 1 << 20;

/// Sum of the samples that all track runs in `reader` declare, or the first sum
/// over `limit`. 0 if it is not an MP4 file.
///
/// `reader` is at the beginning of the file, which is `len` bytes long.
pub(super) fn declared_samples<R: Read + Seek>(
    reader: &mut BufReader<R>,
    len: u64,
    limit: u64,
) -> std::io::Result<u64> {
    let mut boxes = Boxes {
        reader,
        at: 0,
        limit,
        samples: 0,
    };
    let walked = match boxes.find_start() {
        Ok(Some(start)) => boxes.walk(start, len, Level::File),
        other => other.map(|_| ()),
    };
    match walked {
        // A file that ends early is for Symphonia to report.
        Err(e) if e.kind() != ErrorKind::UnexpectedEof => Err(e),
        _ => Ok(boxes.samples),
    }
}

/// What the boxes being walked are in.
#[derive(Clone, Copy)]
enum Level {
    File,
    Moof,
    Traf,
}

struct Boxes<'a, R> {
    reader: &'a mut BufReader<R>,
    /// Position of `reader`.
    at: u64,
    limit: u64,
    samples: u64,
}

impl<R: Read + Seek> Boxes<'_, R> {
    /// Go to `pos`, within the buffer if it is in there.
    fn go_to(&mut self, pos: u64) -> std::io::Result<()> {
        let offset = i64::try_from(i128::from(pos) - i128::from(self.at));
        self.reader
            .seek_relative(offset.map_err(|_| ErrorKind::UnexpectedEof)?)?;
        self.at = pos;
        Ok(())
    }

    fn read<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.reader.read_exact(&mut bytes)?;
        self.at += N as u64;
        Ok(bytes)
    }

    /// Where the first box begins. Symphonia skips what comes before it, such
    /// as ID3 tags, if it is no longer than [`PROBE_DEPTH`].
    fn find_start(&mut self) -> std::io::Result<Option<u64>> {
        // Formats that Symphonia recognises by their first bytes for certain.
        const OTHERS: [&[u8]; 6] = [
            b"RIFF",
            b"RIFX",
            b"FORM",
            b"fLaC",
            b"OggS",
            b"\x1A\x45\xDF\xA3",
        ];
        let mut start = 0;
        let head = loop {
            self.go_to(start)?;
            let head: [u8; 12] = self.read()?;
            let [b'I', b'D', b'3', _, _, _, size @ .., _, _] = head else {
                break head;
            };
            // Four times seven bits.
            let size = size
                .iter()
                .fold(0, |sum, &byte| sum << 7 | u64::from(byte & 127));
            start += 10 + size;
        };
        if &head[4..8] == b"ftyp" {
            return Ok(Some(start));
        }
        if OTHERS.iter().any(|magic| head.starts_with(magic)) {
            return Ok(None);
        }
        let mut bytes = Vec::new();
        self.go_to(start)?;
        let depth = PROBE_DEPTH as u64 + 8;
        self.at += self.reader.take(depth).read_to_end(&mut bytes)? as u64;
        Ok(find_ftyp(&bytes).map(|at| start + at.saturating_sub(4) as u64))
    }

    /// Go through the boxes from `pos` to `end`.
    fn walk(&mut self, mut pos: u64, end: u64, level: Level) -> std::io::Result<()> {
        while self.samples <= self.limit && end.saturating_sub(pos) >= 8 {
            self.go_to(pos)?;
            let [a, b, c, d, kind @ ..] = self.read::<8>()?;
            let size = match u32::from_be_bytes([a, b, c, d]) {
                // To the end of what it is in.
                0 => end - pos,
                1 => u64::from_be_bytes(self.read()?),
                size => u64::from(size),
            };
            let (body, next) = (self.at, pos.saturating_add(size));
            if next < body {
                break;
            }
            match (level, &kind) {
                (Level::File, b"moof") => self.walk(body, next.min(end), Level::Moof)?,
                (Level::Moof, b"traf") => self.walk(body, next.min(end), Level::Traf)?,
                (Level::Traf, b"trun") => {
                    // Version and flags, then the count.
                    let [_, _, _, _, count @ ..] = self.read::<8>()?;
                    self.samples += u64::from(u32::from_be_bytes(count));
                }
                _ => {}
            }
            pos = next;
        }
        Ok(())
    }
}

/// The first "ftyp" in `bytes`.
fn find_ftyp(bytes: &[u8]) -> Option<usize> {
    const BLOCK: usize = 64;
    let mut at = 0;
    while at + 4 <= bytes.len() {
        // One comparison of many bytes at once rules out nearly every block.
        let end = (at + BLOCK).min(bytes.len() - 1);
        let pairs = bytes[at..end].iter().zip(&bytes[at + 1..=end]);
        if pairs.fold(false, |hit, (&a, &b)| hit | ((a == b'f') & (b == b't')))
            && let Some(found) = (at..end).find(|&i| bytes[i..].starts_with(b"ftyp"))
        {
            return Some(found);
        }
        at = end;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let size = 8 + body.len() as u32;
        [&size.to_be_bytes(), &kind[..], body].concat()
    }

    /// A run of `count` samples that leaves everything else to defaults.
    fn run(count: u32) -> Vec<u8> {
        atom(b"trun", &[[0; 4], count.to_be_bytes()].concat())
    }

    fn fragment(runs: &[Vec<u8>]) -> Vec<u8> {
        let traf = [atom(b"tfhd", &[0; 8]), runs.concat()].concat();
        let moof = [atom(b"mfhd", &[0; 8]), atom(b"traf", &traf)].concat();
        atom(b"moof", &moof)
    }

    fn start() -> Vec<u8> {
        [atom(b"ftyp", b"isom\0\0\0\0"), atom(b"moov", &[7; 100])].concat()
    }

    fn samples(bytes: &[u8], limit: u64) -> u64 {
        let mut reader = BufReader::with_capacity(64, Cursor::new(bytes));
        declared_samples(&mut reader, bytes.len() as u64, limit).unwrap()
    }

    #[test]
    fn runs_are_added_up_over_all_fragments() {
        let media = atom(b"mdat", &[1; 500]);
        let file = [
            start(),
            fragment(&[run(10), run(20)]),
            media.clone(),
            fragment(&[run(300)]),
            media,
        ]
        .concat();
        assert_eq!(samples(&file, 10_000), 330);
        // It stops as soon as there are too many.
        assert_eq!(samples(&file, 5), 10);
        assert_eq!(samples(&start(), 10_000), 0);
    }

    #[test]
    fn an_mp4_behind_something_else_is_found() {
        let file = [start(), fragment(&[run(u32::MAX)])].concat();
        let tag = [&b"ID3\x04\0\0\0\0\x01\x02"[..], &[b'x'; 130]].concat();
        for before in [
            tag.clone(),
            [tag.clone(), tag].concat(),
            vec![b'f'; 1],
            vec![b't'; 63],
            b"ft".repeat(5_000),
            vec![0; 1_000_000],
        ] {
            let bytes = [&before[..], &file].concat();
            assert_eq!(samples(&bytes, 1_000), u64::from(u32::MAX));
        }
        for other in [b"RIFF", b"fLaC", b"OggS"] {
            assert_eq!(samples(&[&other[..], &file].concat(), 1_000), 0);
        }
    }

    /// Sizes that are 0 ("to the end"), 64 bits long, too small or too large.
    #[test]
    fn odd_sizes_end_the_walk_or_go_on() {
        let mut open = fragment(&[run(77)]);
        open[..4].fill(0);
        assert_eq!(samples(&[start(), open].concat(), 1_000), 77);

        let inner = &fragment(&[run(77)])[8..];
        let mut long = [&1_u32.to_be_bytes(), &b"moof"[..]].concat();
        long.extend((16 + inner.len() as u64).to_be_bytes());
        long.extend(inner);
        assert_eq!(samples(&[start(), long].concat(), 1_000), 77);

        for size in [1_u32, 2, 7] {
            let mut small = fragment(&[run(77)]);
            small[..4].copy_from_slice(&size.to_be_bytes());
            assert!(samples(&[start(), small].concat(), 1_000) <= 77);
        }
        let mut large = atom(b"free", &[0; 8]);
        large[..4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(
            samples(&[start(), large, fragment(&[run(77)])].concat(), 9),
            0
        );
    }

    #[test]
    fn files_that_are_cut_short_or_random_do_not_fail() {
        let file = [start(), fragment(&vec![run(5); 9])].concat();
        for length in 0..file.len() {
            assert!(samples(&file[..length], 1_000) <= 45);
        }
        let mut x = 1_u32;
        for _ in 0..20_000 {
            let mut noisy = file.clone();
            for _ in 0..3 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let at = x as usize % noisy.len();
                noisy[at] = (x >> 24) as u8;
            }
            samples(&noisy, 1_000);
        }
    }
}
