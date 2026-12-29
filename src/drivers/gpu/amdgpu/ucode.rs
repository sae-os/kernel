//! Polaris10 firmware containers and SMU7 DRAM table.
//! Linux v6.12 amdgpu_ucode.h, amdgpu_cgs.c and smu_ucode_xfer_vi.h.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    Mc,
    Smc,
    Gfx,
    Mec,
    Rlc,
    Sdma,
}

pub(super) struct Image<'a> {
    pub version: u32,
    pub feature: u32,
    pub code: &'a [u8],
    pub aux: &'a [u8],
}

pub(super) fn parse(bytes: &[u8], kind: Kind) -> Result<Image<'_>, &'static str> {
    let head = bytes.get(..256).ok_or("short firmware")?;
    let word = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().unwrap());
    let expected = match kind {
        Kind::Mc => (40, 1, 0x10008),
        Kind::Smc => (36, 1, 0x20007),
        Kind::Gfx | Kind::Mec => (44, 1, 8),
        Kind::Rlc => (104, 2, 8),
        Kind::Sdma => (52, 0x10001, 0x10003),
    };
    if word(0) as usize != bytes.len()
        || (word(4), word(8), word(12)) != expected
        || word(16) == 0
        || word(20) == 0
        || (word(20) | word(24)) & 3 != 0
        || word(24) < 256
    {
        return Err("bad Polaris firmware header");
    }
    let end = word(24).checked_add(word(20)).ok_or("firmware overflow")? as usize;
    if kind != Kind::Rlc && end != bytes.len() {
        return Err("firmware length mismatch");
    }
    let mut code = bytes
        .get(word(24) as usize..end)
        .ok_or("short firmware payload")?;
    let mut aux = &bytes[..0];
    match kind {
        Kind::Mc => {
            if word(36) != 256
                || word(32) == 0
                || word(32) % 8 != 0
                || word(36).checked_add(word(32)) != Some(word(24))
            {
                return Err("invalid MC IO table");
            }
            aux = &bytes[256..word(24) as usize];
        }
        Kind::Smc if word(32) != 0x20000 || code.len() > 0x20000 => {
            return Err("invalid SMC SRAM span");
        }
        Kind::Mec => {
            let split = word(36) as usize * 4;
            if split == 0 || word(40) == 0 || split + word(40) as usize * 4 != code.len() {
                return Err("invalid MEC jump table");
            }
            (code, aux) = code.split_at(split);
        }
        _ => {}
    }
    let feature = match kind {
        Kind::Gfx | Kind::Mec | Kind::Rlc | Kind::Sdma => word(32),
        Kind::Mc | Kind::Smc => 0,
    };
    Ok(Image {
        version: word(16),
        feature,
        code,
        aux,
    })
}

pub(super) const IDS: [u16; 9] = [10, 3, 4, 5, 6, 7, 8, 1, 2];
pub(super) const MASK: u32 = 0x47e;
pub(super) const TOC_WORDS: usize = 2 + 7 * 9;

pub(super) fn table(entries: [(u32, u64, usize); 9]) -> Result<[u32; TOC_WORDS], &'static str> {
    let mut words = [0; TOC_WORDS];
    words[0] = 1;
    words[1] = 9;
    for ((id, (version, addr, len)), out) in IDS
        .into_iter()
        .zip(entries)
        .zip(words[2..].as_chunks_mut::<7>().0)
    {
        if addr & 4095 != 0
            || len == 0
            || len > u32::MAX as usize
            || len % 4 != 0
            || version > 65535
            || addr.checked_add(len as u64).is_none_or(|e| e > 1 << 40)
        {
            return Err("invalid SMU entry");
        }
        out[0] = version << 16 | u32::from(id);
        out[1] = (addr >> 32) as u32;
        out[2] = addr as u32;
        out[5] = len as u32;
        out[6] = u32::from(matches!(id, 6 | 10));
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn toc_fields_and_limits() {
        let mut entries = [(58, 0xf400001000, 4096); 9];
        let t = table(entries).unwrap();
        assert_eq!(&t[..9], &[1, 9, 58 << 16 | 10, 0xf4, 4096, 0, 0, 4096, 1]);
        assert_eq!(t[51], 58 << 16 | 1);
        assert_eq!(
            MASK,
            IDS.into_iter()
                .filter(|id| !matches!(id, 7 | 8))
                .fold(0, |a, id| a | (1 << id))
        );
        for addr in [1, 1 << 40, u64::MAX - 4095] {
            entries[8].1 = addr;
            assert!(table(entries).is_err());
        }
    }
    #[test]
    fn malformed_and_truncated() {
        let mut buf = [0u8; 268];
        for (i, v) in [268u32, 40, 1, 0x10008, 1, 4, 264, 0, 8, 256]
            .into_iter()
            .enumerate()
        {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let img = parse(&buf, Kind::Mc).unwrap();
        assert_eq!((img.version, img.code.len(), img.aux.len()), (1, 4, 8));
        for n in 0..buf.len() {
            assert!(parse(&buf[..n], Kind::Mc).is_err());
        }
        for k in [Kind::Gfx, Kind::Mec, Kind::Smc, Kind::Rlc, Kind::Sdma] {
            assert!(parse(&buf, k).is_err());
        }
        buf[32] = 16;
        assert!(parse(&buf, Kind::Mc).is_err());
    }
}
