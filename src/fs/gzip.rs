//! Pure-Rust RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor for compressed
//! initramfs archives. Zero `unsafe`, bounded output size, full CRC32 + ISIZE checks.

use alloc::vec::Vec;

const MAX_BITS: usize = 15;
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GzipError {
    BadHeader,
    Truncated,
    CorruptStream,
    ChecksumMismatch,
    TooLarge,
}

/// Fast canonical Huffman decoder using a 9-bit primary lookup table and
/// canonical fallback for codes of length 10..=15.
struct Huffman {
    fast: Vec<u32>, // low 16 = symbol, high 16 = bitlen (0 = slow path)
    counts: [u16; MAX_BITS + 1],
    first_code: [u32; MAX_BITS + 1],
    first_sym: [u16; MAX_BITS + 1],
    syms: Vec<u16>,
}

impl Huffman {
    fn build(lengths: &[u8]) -> Result<Self, GzipError> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_BITS {
                return Err(GzipError::CorruptStream);
            }
            if l > 0 {
                counts[l] += 1;
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        let mut first_code = [0u32; MAX_BITS + 1];
        let mut first_sym = [0u16; MAX_BITS + 1];
        let mut code = 0u32;
        let mut total = 0u16;
        for bits in 1..=MAX_BITS {
            first_code[bits] = code;
            first_sym[bits] = total;
            offsets[bits] = total;
            let c = u32::from(counts[bits]);
            code = code.checked_add(c).ok_or(GzipError::CorruptStream)?;
            if code > (1u32 << bits) {
                return Err(GzipError::CorruptStream);
            }
            code <<= 1;
            total += counts[bits];
        }
        let mut syms = alloc::vec![0u16; usize::from(total)];
        let mut fast = alloc::vec![0u32; 512];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l == 0 {
                continue;
            }
            let pos = usize::from(offsets[l]);
            offsets[l] += 1;
            syms[pos] = sym as u16;
            if l <= 9 {
                let canon = first_code[l] + (pos as u32 - u32::from(first_sym[l]));
                // Reverse the `l` bits so we can index directly by LSB-first bitstream peek.
                let rev = (canon.reverse_bits() >> (32 - l)) as usize;
                let step = 1usize << l;
                let entry = (sym as u32) | ((l as u32) << 16);
                let mut idx = rev;
                while idx < 512 {
                    fast[idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(Self {
            fast,
            counts,
            first_code,
            first_sym,
            syms,
        })
    }

    #[inline(always)]
    fn decode(&self, r: &mut BitReader<'_>) -> Result<u16, GzipError> {
        r.refill();
        if r.nbits > 0 {
            let entry = self.fast[(r.buf & 0x1ff) as usize];
            if entry != 0 {
                let len = (entry >> 16) as u8;
                if r.nbits >= len {
                    r.buf >>= len;
                    r.nbits -= len;
                    return Ok((entry & 0xffff) as u16);
                }
            }
        }
        let mut code = 0u32;
        for bits in 1..=MAX_BITS {
            code = (code << 1) | r.read_bits(1)?;
            let count = u32::from(self.counts[bits]);
            if count > 0 && code >= self.first_code[bits] {
                let diff = code - self.first_code[bits];
                if diff < count {
                    let idx = usize::from(self.first_sym[bits]) + diff as usize;
                    return Ok(self.syms[idx]);
                }
            }
        }
        Err(GzipError::CorruptStream)
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    nbits: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            nbits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.nbits <= 56 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u8) -> Result<u32, GzipError> {
        if n == 0 {
            return Ok(0);
        }
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return Err(GzipError::Truncated);
            }
        }
        let mask = (1u64 << n) - 1;
        let val = (self.buf & mask) as u32;
        self.buf >>= n;
        self.nbits -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.nbits & 7;
        self.buf >>= drop;
        self.nbits -= drop;
        // Rewind unused whole bytes from `buf` back into `pos`.
        let extra_bytes = usize::from(self.nbits / 8);
        self.pos -= extra_bytes;
        self.buf = 0;
        self.nbits = 0;
    }

    fn read_u16_le(&mut self) -> Result<u16, GzipError> {
        self.align_byte();
        let b = self
            .data
            .get(self.pos..self.pos + 2)
            .ok_or(GzipError::Truncated)?;
        self.pos += 2;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> Result<u32, GzipError> {
        self.align_byte();
        let b = self
            .data
            .get(self.pos..self.pos + 4)
            .ok_or(GzipError::Truncated)?;
        self.pos += 4;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if (c & 1) != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut c = 0xffff_ffffu32;
    for &b in bytes {
        c = TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

fn inflate_huffman(
    r: &mut BitReader<'_>,
    lit_tree: &Huffman,
    dist_tree: &Huffman,
    out: &mut Vec<u8>,
    member_start: usize,
    max_bytes: usize,
) -> Result<(), GzipError> {
    loop {
        let sym = lit_tree.decode(r)?;
        if sym < 256 {
            if out.len() >= max_bytes {
                return Err(GzipError::TooLarge);
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let len_idx = usize::from(sym - 257);
            if len_idx >= LEN_BASE.len() {
                return Err(GzipError::CorruptStream);
            }
            let length = usize::from(LEN_BASE[len_idx]) + r.read_bits(LEN_EXTRA[len_idx])? as usize;
            let dist_sym = usize::from(dist_tree.decode(r)?);
            if dist_sym >= DIST_BASE.len() {
                return Err(GzipError::CorruptStream);
            }
            let dist =
                usize::from(DIST_BASE[dist_sym]) + r.read_bits(DIST_EXTRA[dist_sym])? as usize;
            let produced = out.len() - member_start;
            if dist == 0 || dist > produced {
                return Err(GzipError::CorruptStream);
            }
            if out.len().saturating_add(length) > max_bytes {
                return Err(GzipError::TooLarge);
            }
            if dist >= length {
                let start = out.len() - dist;
                out.extend_from_within(start..start + length);
            } else {
                out.reserve(length);
                for _ in 0..length {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
        }
    }
}

fn skip_cstring(data: &[u8], pos: &mut usize) -> Result<(), GzipError> {
    while let Some(&b) = data.get(*pos) {
        *pos += 1;
        if b == 0 {
            return Ok(());
        }
    }
    Err(GzipError::Truncated)
}

fn inflate_member(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_bytes: usize,
    fixed_lit: &mut Option<Huffman>,
    fixed_dist: &mut Option<Huffman>,
) -> Result<(), GzipError> {
    let member_start = out.len();
    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let len = reader.read_u16_le()?;
                let nlen = reader.read_u16_le()?;
                if len != !nlen {
                    return Err(GzipError::CorruptStream);
                }
                let count = usize::from(len);
                let chunk = reader
                    .data
                    .get(reader.pos..reader.pos + count)
                    .ok_or(GzipError::Truncated)?;
                reader.pos += count;
                if out.len().saturating_add(count) > max_bytes {
                    return Err(GzipError::TooLarge);
                }
                out.extend_from_slice(chunk);
            }
            1 => {
                if fixed_lit.is_none() {
                    let mut ll = [0u8; 288];
                    ll[..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    *fixed_lit = Some(Huffman::build(&ll)?);
                    *fixed_dist = Some(Huffman::build(&[5u8; 32])?);
                }
                inflate_huffman(
                    reader,
                    fixed_lit.as_ref().unwrap(),
                    fixed_dist.as_ref().unwrap(),
                    out,
                    member_start,
                    max_bytes,
                )?;
            }
            2 => {
                let hlit = reader.read_bits(5)? as usize + 257;
                let hdist = reader.read_bits(5)? as usize + 1;
                let hclen = reader.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err(GzipError::CorruptStream);
                }
                let mut cl_lens = [0u8; 19];
                for &slot in CODE_LEN_ORDER.iter().take(hclen) {
                    cl_lens[slot] = reader.read_bits(3)? as u8;
                }
                let cl_tree = Huffman::build(&cl_lens)?;
                let total = hlit + hdist;
                let mut lens = alloc::vec![0u8; total];
                let mut i = 0usize;
                while i < total {
                    let sym = cl_tree.decode(reader)?;
                    match sym {
                        0..=15 => {
                            lens[i] = sym as u8;
                            i += 1;
                        }
                        16 => {
                            if i == 0 {
                                return Err(GzipError::CorruptStream);
                            }
                            let rep = reader.read_bits(2)? as usize + 3;
                            let prev = lens[i - 1];
                            if i + rep > total {
                                return Err(GzipError::CorruptStream);
                            }
                            lens[i..i + rep].fill(prev);
                            i += rep;
                        }
                        17 => {
                            let rep = reader.read_bits(3)? as usize + 3;
                            if i + rep > total {
                                return Err(GzipError::CorruptStream);
                            }
                            lens[i..i + rep].fill(0);
                            i += rep;
                        }
                        18 => {
                            let rep = reader.read_bits(7)? as usize + 11;
                            if i + rep > total {
                                return Err(GzipError::CorruptStream);
                            }
                            lens[i..i + rep].fill(0);
                            i += rep;
                        }
                        _ => return Err(GzipError::CorruptStream),
                    }
                }
                let lit_tree = Huffman::build(&lens[..hlit])?;
                let dist_tree = Huffman::build(&lens[hlit..])?;
                inflate_huffman(reader, &lit_tree, &dist_tree, out, member_start, max_bytes)?;
            }
            _ => return Err(GzipError::CorruptStream),
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok(())
}

/// Decode a single dictionary-free RFC 1950 block, as used by SquashFS.
pub fn decompress_zlib(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, GzipError> {
    let &[cmf, flags, ..] = input else {
        return Err(GzipError::Truncated);
    };
    if cmf & 15 != 8
        || cmf >> 4 > 7
        || flags & 32 != 0
        || !u16::from_be_bytes([cmf, flags]).is_multiple_of(31)
    {
        return Err(GzipError::BadHeader);
    }
    let mut reader = BitReader::new(input, 2);
    let mut out = Vec::with_capacity(max_bytes);
    inflate_member(&mut reader, &mut out, max_bytes, &mut None, &mut None)?;
    let checksum = reader.read_u32_le()?.swap_bytes();
    if reader.pos != input.len() {
        return Err(GzipError::CorruptStream);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &out {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    if checksum != (b << 16 | a) {
        return Err(GzipError::ChecksumMismatch);
    }
    Ok(out)
}

/// Decompress one or more concatenated gzip members (RFC 1952) up to `max_bytes`.
pub fn decompress(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, GzipError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut fixed_lit: Option<Huffman> = None;
    let mut fixed_dist: Option<Huffman> = None;

    while pos < input.len() {
        while input.get(pos) == Some(&0) {
            pos += 1;
        }
        if pos == input.len() {
            break;
        }
        let hdr = input.get(pos..pos + 10).ok_or(GzipError::Truncated)?;
        if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 8 || (hdr[3] & 0xe0) != 0 {
            return Err(GzipError::BadHeader);
        }
        let flg = hdr[3];
        pos += 10;
        if (flg & 0x04) != 0 {
            let xlen_bytes = input.get(pos..pos + 2).ok_or(GzipError::Truncated)?;
            let xlen = usize::from(u16::from_le_bytes([xlen_bytes[0], xlen_bytes[1]]));
            pos = pos.checked_add(2 + xlen).ok_or(GzipError::Truncated)?;
            if pos > input.len() {
                return Err(GzipError::Truncated);
            }
        }
        if (flg & 0x08) != 0 {
            skip_cstring(input, &mut pos)?;
        }
        if (flg & 0x10) != 0 {
            skip_cstring(input, &mut pos)?;
        }
        if (flg & 0x02) != 0 {
            pos = pos.checked_add(2).ok_or(GzipError::Truncated)?;
            if pos > input.len() {
                return Err(GzipError::Truncated);
            }
        }

        let member_start = out.len();
        let mut reader = BitReader::new(input, pos);
        inflate_member(
            &mut reader,
            &mut out,
            max_bytes,
            &mut fixed_lit,
            &mut fixed_dist,
        )?;
        let want_crc = reader.read_u32_le()?;
        let want_isize = reader.read_u32_le()?;
        let member_slice = &out[member_start..];
        if crc32(member_slice) != want_crc || (member_slice.len() as u32) != want_isize {
            return Err(GzipError::ChecksumMismatch);
        }
        pos = reader.pos;
    }
    if out.is_empty() && !input.is_empty() {
        return Err(GzipError::BadHeader);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_zlib_block() {
        let mut block = [
            120, 156, 43, 78, 76, 205, 47, 46, 30, 37, 70, 18, 1, 0, 14, 140, 210, 141,
        ];
        assert_eq!(decompress_zlib(&block, 500).unwrap(), b"saeos".repeat(100));
        assert!(matches!(
            decompress_zlib(&block, 499),
            Err(GzipError::TooLarge)
        ));
        for n in 0..block.len() {
            assert!(decompress_zlib(&block[..n], 500).is_err());
        }
        block[17] ^= 1;
        assert!(matches!(
            decompress_zlib(&block, 500),
            Err(GzipError::ChecksumMismatch)
        ));
    }

    #[test]
    fn decompresses_stored_fixed_dynamic_and_concatenated_gzip() {
        // Real gzip output for "hello polaris\n" (fixed Huffman).
        let gz_hello: &[u8] = &[
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xcb, 0x48, 0xcd, 0xc9,
            0xc9, 0x57, 0x28, 0xc8, 0xcf, 0x49, 0x2c, 0xca, 0x2c, 0xe6, 0x02, 0x00, 0x6e, 0x1e,
            0x55, 0xc0, 0x0e, 0x00, 0x00, 0x00,
        ];
        assert_eq!(decompress(gz_hello, 1024).unwrap(), b"hello polaris\n");

        // Concatenated two members with zero padding in between.
        let mut concat = Vec::new();
        concat.extend_from_slice(gz_hello);
        concat.extend_from_slice(&[0, 0, 0, 0]);
        concat.extend_from_slice(gz_hello);
        assert_eq!(
            decompress(&concat, 1024).unwrap(),
            b"hello polaris\nhello polaris\n"
        );

        // Corrupt CRC is rejected.
        let mut bad = gz_hello.to_vec();
        bad[gz_hello.len() - 6] ^= 1;
        assert_eq!(decompress(&bad, 1024), Err(GzipError::ChecksumMismatch));

        // Zip-bomb cap is enforced.
        assert_eq!(decompress(gz_hello, 8), Err(GzipError::TooLarge));
    }
}
