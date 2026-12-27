//! VMID0 and SDMA v3 packet encoding for a single diagnostic queue.
//! Linux v6.12 amdgpu_vm.h, sdma_v3_0.c, and tonga_sdma_pkt_open.h.
pub(super) const GART: u64 = 1 << 32;
pub(super) const RING: u64 = GART;
pub(super) const WB: u64 = GART + 4096;
pub(super) const SRC: u64 = GART + 0x10000;
pub(super) const DST: u64 = GART + 0x20000;
pub(super) const RING_WORDS: usize = 1024;
pub(super) const GFX_RPTR_OFF: usize = 0x40;
pub(super) const GFX_WPTR_POLL_OFF: usize = 0x48;
pub(super) const GFX_MARKER_OFF: usize = 0x50;
pub(super) const GFX_FENCE_OFF: usize = 0x60;

pub(super) fn pte(iova: u64, read: bool, write: bool) -> Result<u64, &'static str> {
    if (!read && !write) || iova >= 1 << 39 || iova & 4095 != 0 {
        return Err("invalid GART mapping");
    }
    // Valid, system, snooped, and explicit direction. Never executable.
    Ok(iova | 7 | (u64::from(read) << 5) | (u64::from(write) << 6))
}

pub(super) fn marker(value: u32) -> [u32; 5] {
    [2, (WB + 16) as u32, (WB >> 32) as u32, 1, value]
}
pub(super) fn fence(seq: u32) -> [u32; 4] {
    [5, (WB + 32) as u32, (WB >> 32) as u32, seq]
}
pub(super) fn copy(src: u64, dst: u64, bytes: usize) -> Result<[u32; 7], &'static str> {
    if bytes == 0
        || bytes > 0x10000
        || (src | dst | bytes as u64) & 3 != 0
        || [src, dst].into_iter().any(|addr| {
            addr.checked_add(bytes as u64)
                .is_none_or(|end| end > 1 << 40)
        })
        || src.abs_diff(dst) < bytes as u64
    {
        return Err("invalid linear copy");
    }
    Ok([
        1,
        bytes as u32,
        0,
        src as u32,
        (src >> 32) as u32,
        dst as u32,
        (dst >> 32) as u32,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn addresses_and_permissions() {
        assert_eq!(pte(0x12000, true, false), Ok(0x12027));
        assert_eq!(pte(0x12000, false, true), Ok(0x12047));
        for a in [1, 1 << 39, u64::MAX] {
            assert!(pte(a, true, true).is_err());
        }
        assert!(pte(0, false, false).is_err());
        assert_eq!(marker(0x42), [2, 0x1010, 1, 1, 0x42]);
        assert_eq!(fence(0x1234), [5, 0x1020, 1, 0x1234]);
        assert_eq!(WB - RING, RING_WORDS as u64 * 4);
        assert_eq!(
            copy(SRC, DST, 4096),
            Ok([1, 4096, 0, 0x10000, 1, 0x20000, 1])
        );
        for (a, b, n) in [
            (0, 1, 4),
            (0, 4, 8),
            (0, 4, 0),
            (0, 1 << 40, 4),
            (u64::MAX - 3, 0, 4),
        ] {
            assert!(copy(a, b, n).is_err());
        }
    }
}
