//! Little-endian SDMA 1.1 container for the Polaris10 profile.
//! Field layout reference: AMD's amdgpu_ucode.h, sdma_firmware_header_v1_1.
//! Only parse metadata. This does not authenticate or execute the payload.

#[derive(Debug, PartialEq, Eq)]
pub struct Header {
    pub version: u32,
    pub offset: u32,
    pub size: u32,
}

fn valid_payload(total: u32, offset: u32, size: u32) -> bool {
    offset >= 52
        && offset.is_multiple_of(4)
        && size != 0
        && size.is_multiple_of(4)
        && offset.checked_add(size) == Some(total)
}

pub fn parse(data: &[u8]) -> Result<Header, &'static str> {
    let fields = data.first_chunk::<52>().ok_or("truncated SDMA header")?;
    let word =
        |i: usize| u32::from_le_bytes([fields[i], fields[i + 1], fields[i + 2], fields[i + 3]]);
    if word(0) as usize != data.len() || word(4) != 52 {
        return Err("invalid SDMA lengths");
    }
    if word(8) != 0x00010001 || word(12) != 0x00010003 {
        return Err("unsupported SDMA header or IP");
    }
    let offset = word(24);
    let size = word(20);
    if !valid_payload(word(0), offset, size) {
        return Err("invalid SDMA payload");
    }
    // Jump table fields are dword counts relative to the microcode.
    if word(40)
        .checked_add(word(44))
        .is_none_or(|end| end > size / 4)
        || word(48) > size
    {
        return Err("invalid SDMA table or digest");
    }
    Ok(Header {
        version: word(16),
        offset,
        size,
    })
}

#[cfg(kani)]
#[kani::proof]
fn accepted_payload_is_contained() {
    let (total, offset, size): (u32, u32, u32) = kani::any();
    if valid_payload(total, offset, size) {
        assert!(offset >= 52 && size > 0 && offset < total);
        assert_eq!(offset as u64 + size as u64, total as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn firmware_sdma_bounds() {
        let mut data = [0u8; 64];
        for (i, value) in [64u32, 52, 0x10001, 0x10003, 58, 12, 52, 0, 0, 0, 1, 2, 0]
            .into_iter()
            .enumerate()
        {
            data[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(parse(&data).unwrap().size, 12);
        for end in 0..64 {
            assert!(parse(&data[..end]).is_err());
        }
        for i in [0, 4, 8, 12, 20, 24, 40, 44, 48] {
            let mut bad = data;
            bad[i..i + 4].fill(255);
            assert!(parse(&bad).is_err());
        }
        for (offset, size) in (0..128).flat_map(|o| (0..128).map(move |s| (o, s))) {
            assert_eq!(
                valid_payload(64, offset, size),
                matches!((offset, size), (52, 12) | (56, 8) | (60, 4))
            );
        }
    }
}
