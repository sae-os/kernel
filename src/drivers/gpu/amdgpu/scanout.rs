//! Pure-Rust scanout VRAM layout planner and address/guard invariants for
//! Polaris10 DCE 11.2 linear XRGB8888 dual-buffer scanout. Zero `unsafe`.

pub const SCANOUT_BASE_OFFSET: u64 = 256 << 20;
pub const GUARD_BYTES: u64 = 4096;
pub const SURFACE_ALIGN_BYTES: u64 = 4096;
pub const PITCH_ALIGN_PIXELS: u32 = 64;
pub const BYTES_PER_PIXEL: u32 = 4;
pub const MIN_WIDTH: u16 = 640;
pub const MAX_WIDTH: u16 = 1920;
pub const MIN_HEIGHT: u16 = 480;
pub const MAX_HEIGHT: u16 = 1080;
/// DCE 11.2 GRPH surface address registers hold 32 low bits + 8 high bits.
pub const DCE_ADDR_LIMIT: u64 = 1u64 << 40;
/// Maximum host staging chunk size matching the existing 64 KiB GART SRC/DST window.
pub const MAX_SDMA_CHUNK_BYTES: usize = 65536;

/// Known fixed VRAM offset reservations (relative to GPU VRAM base).
pub const VGA_SHADOW_RANGE: (u64, u64) = (0, 64 << 10);
pub const GART_RANGE: (u64, u64) = (244 << 20, 246 << 20);
pub const SMU_RANGE: (u64, u64) = (248 << 20, 250 << 20);
pub const SCRATCH_RANGE: (u64, u64) = ((255 << 20) - 4096, (255 << 20) + 8192);

/// Checked 40-bit GPU surface address split for DCE GRPH registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceAddress {
    pub gpu_addr: u64,
    pub low32: u32,
    pub high32: u32,
}

impl SurfaceAddress {
    pub fn from_gpu_addr(gpu_addr: u64) -> Result<Self, &'static str> {
        if gpu_addr & 0xff != 0 {
            return Err("scanout surface address not 256-byte aligned");
        }
        if gpu_addr >= DCE_ADDR_LIMIT {
            return Err("scanout surface address exceeds 40-bit DCE limit");
        }
        let low32 = gpu_addr as u32;
        let high32 = (gpu_addr >> 32) as u32;
        debug_assert!(high32 <= 0xff);
        Ok(Self {
            gpu_addr,
            low32,
            high32,
        })
    }

    #[allow(dead_code)]
    pub fn reassemble(&self) -> u64 {
        u64::from(self.low32) | (u64::from(self.high32) << 32)
    }
}

/// Complete, non-overlapping dual-buffer linear XRGB8888 scanout layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanoutLayout {
    pub width: u16,
    pub height: u16,
    pub pitch_pixels: u32,
    pub pitch_bytes: u32,
    pub raw_bytes: u64,
    pub surface_bytes: u64,
    pub guard0_gpu: u64,
    pub front: SurfaceAddress,
    pub guard1_gpu: u64,
    pub back: SurfaceAddress,
    pub guard2_gpu: u64,
    pub total_start_off: u64,
    pub total_end_off: u64,
}

impl ScanoutLayout {
    pub fn buffer_addr(&self, index: usize) -> SurfaceAddress {
        if index & 1 == 0 {
            self.front
        } else {
            self.back
        }
    }

    pub fn guard_addrs(&self) -> [u64; 3] {
        [self.guard0_gpu, self.guard1_gpu, self.guard2_gpu]
    }
}

/// Returns true if two half-open ranges `[a.0, a.1)` and `[b.0, b.1)` overlap.
pub const fn ranges_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Deterministic non-zero guard-page word pattern for guard page `guard_id` (`0..3`).
pub const fn guard_word(guard_id: u32, word_index: u32) -> u32 {
    let tag = 0x5ae7_0001u32.wrapping_add(guard_id.wrapping_mul(0x1111_0001));
    tag ^ word_index.wrapping_mul(0x9e37_79b9)
}

/// Plan a dual-buffer linear XRGB8888 scanout region with 3 guard pages.
///
/// All reservation arguments (`atom_driver`, `atom_fw`) are half-open byte
/// offset ranges relative to `vram_base`.
pub fn plan_scanout(
    vram_base: u64,
    vram_size: u64,
    atom_driver: (u64, u64),
    atom_fw: Option<(u64, u64)>,
    width: u16,
    height: u16,
) -> Result<ScanoutLayout, &'static str> {
    if !(MIN_WIDTH..=MAX_WIDTH).contains(&width) || !width.is_multiple_of(8) {
        return Err("unsupported scanout width");
    }
    if !(MIN_HEIGHT..=MAX_HEIGHT).contains(&height) || !height.is_multiple_of(2) {
        return Err("unsupported scanout height");
    }
    if vram_base & 0xfff != 0 {
        return Err("unaligned VRAM base");
    }
    if vram_size < (512 << 20) {
        return Err("VRAM too small for scanout");
    }
    let vram_end = vram_base
        .checked_add(vram_size)
        .ok_or("VRAM address overflow")?;
    if vram_end > DCE_ADDR_LIMIT {
        return Err("VRAM exceeds 40-bit DCE limit");
    }
    if atom_driver.0 > atom_driver.1 || atom_driver.1 > vram_size {
        return Err("invalid Atom driver reservation");
    }
    if let Some(fw) = atom_fw
        && (fw.0 > fw.1 || fw.1 > vram_size)
    {
        return Err("invalid Atom firmware reservation");
    }

    let pitch_pixels = u32::from(width)
        .checked_next_multiple_of(PITCH_ALIGN_PIXELS)
        .ok_or("pitch overflow")?;
    let pitch_bytes = pitch_pixels
        .checked_mul(BYTES_PER_PIXEL)
        .ok_or("pitch bytes overflow")?;
    let raw_bytes = u64::from(pitch_bytes)
        .checked_mul(u64::from(height))
        .ok_or("surface byte size overflow")?;
    let surface_bytes = raw_bytes
        .checked_next_multiple_of(SURFACE_ALIGN_BYTES)
        .ok_or("aligned surface size overflow")?;

    let guard0_off = SCANOUT_BASE_OFFSET;
    let front_off = guard0_off
        .checked_add(GUARD_BYTES)
        .ok_or("front offset overflow")?;
    let guard1_off = front_off
        .checked_add(surface_bytes)
        .ok_or("guard1 offset overflow")?;
    let back_off = guard1_off
        .checked_add(GUARD_BYTES)
        .ok_or("back offset overflow")?;
    let guard2_off = back_off
        .checked_add(surface_bytes)
        .ok_or("guard2 offset overflow")?;
    let total_end_off = guard2_off
        .checked_add(GUARD_BYTES)
        .ok_or("scanout end overflow")?;

    if total_end_off > vram_size {
        return Err("scanout region exceeds VRAM");
    }

    let scanout_range = (guard0_off, total_end_off);
    let reserved = [
        VGA_SHADOW_RANGE,
        GART_RANGE,
        SMU_RANGE,
        SCRATCH_RANGE,
        atom_driver,
    ];
    for r in reserved {
        if ranges_overlap(scanout_range, r) {
            return Err("scanout overlaps reserved VRAM");
        }
    }
    if let Some(fw) = atom_fw
        && ranges_overlap(scanout_range, fw)
    {
        return Err("scanout overlaps Atom firmware VRAM");
    }

    let guard0_gpu = vram_base
        .checked_add(guard0_off)
        .ok_or("guard0 addr overflow")?;
    let front_gpu = vram_base
        .checked_add(front_off)
        .ok_or("front addr overflow")?;
    let guard1_gpu = vram_base
        .checked_add(guard1_off)
        .ok_or("guard1 addr overflow")?;
    let back_gpu = vram_base
        .checked_add(back_off)
        .ok_or("back addr overflow")?;
    let guard2_gpu = vram_base
        .checked_add(guard2_off)
        .ok_or("guard2 addr overflow")?;

    let front = SurfaceAddress::from_gpu_addr(front_gpu)?;
    let back = SurfaceAddress::from_gpu_addr(back_gpu)?;

    Ok(ScanoutLayout {
        width,
        height,
        pitch_pixels,
        pitch_bytes,
        raw_bytes,
        surface_bytes,
        guard0_gpu,
        front,
        guard1_gpu,
        back,
        guard2_gpu,
        total_start_off: guard0_off,
        total_end_off,
    })
}

/// Iterator splitting a `total_bytes` transfer into bounded `<= chunk_bytes` slices
/// aligned to whole scanlines when `row_bytes` divides `chunk_bytes`, or exact
/// `chunk_bytes` chunks otherwise.
#[derive(Debug, Clone, Copy)]
pub struct ChunkIter {
    offset: u64,
    total: u64,
    max_chunk: usize,
}

impl ChunkIter {
    pub fn new(total: u64, max_chunk: usize) -> Result<Self, &'static str> {
        if max_chunk == 0 || !max_chunk.is_multiple_of(4) || max_chunk > MAX_SDMA_CHUNK_BYTES {
            return Err("invalid SDMA chunk size");
        }
        if !total.is_multiple_of(4) {
            return Err("unaligned transfer size");
        }
        Ok(Self {
            offset: 0,
            total,
            max_chunk,
        })
    }
}

impl Iterator for ChunkIter {
    type Item = (u64, usize);

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.total {
            return None;
        }
        let rem = self.total - self.offset;
        let len = rem.min(self.max_chunk as u64) as usize;
        let off = self.offset;
        self.offset += len as u64;
        Some((off, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RX570_BASE: u64 = 0xf4_0000_0000;
    const RX570_SIZE: u64 = 8 << 30;
    const RX570_DRV: (u64, u64) = (0x1_ffff_0000, 0x1_ffff_8000);
    const RX570_FW: Option<(u64, u64)> = Some((0x1_ffff_8000, 0x2_0000_0000));

    #[test]
    fn plans_720p_and_1080p_on_rx570() {
        let l720 = plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 1280, 720).unwrap();
        assert_eq!(l720.pitch_pixels, 1280);
        assert_eq!(l720.pitch_bytes, 5120);
        assert_eq!(l720.raw_bytes, 1280 * 720 * 4);
        assert_eq!(l720.surface_bytes % 4096, 0);
        assert_eq!(l720.front.high32, 0xf4);
        assert_eq!(l720.front.reassemble(), l720.front.gpu_addr);
        assert_eq!(l720.back.reassemble(), l720.back.gpu_addr);
        assert_eq!(l720.guard0_gpu + GUARD_BYTES, l720.front.gpu_addr);
        assert_eq!(l720.front.gpu_addr + l720.surface_bytes, l720.guard1_gpu);
        assert_eq!(l720.guard1_gpu + GUARD_BYTES, l720.back.gpu_addr);
        assert_eq!(l720.back.gpu_addr + l720.surface_bytes, l720.guard2_gpu);

        let l1080 = plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 1920, 1080).unwrap();
        assert_eq!(l1080.pitch_pixels, 1920);
        assert_eq!(l1080.raw_bytes, 1920 * 1080 * 4);
        assert_eq!(l1080.front.reassemble(), l1080.front.gpu_addr);
        assert_eq!(l1080.back.reassemble(), l1080.back.gpu_addr);

        // Non-64-pixel multiple width pads pitch up cleanly.
        let l1368 = plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 1368, 768).unwrap();
        assert_eq!(l1368.pitch_pixels, 1408);
        assert_eq!(l1368.pitch_bytes, 1408 * 4);
    }

    #[test]
    fn rejects_overlaps_and_bad_bounds() {
        // Atom reservation overlapping scanout at 256 MiB
        assert!(
            plan_scanout(
                RX570_BASE,
                RX570_SIZE,
                (256 << 20, 257 << 20),
                None,
                1280,
                720
            )
            .is_err()
        );
        assert!(
            plan_scanout(
                RX570_BASE,
                RX570_SIZE,
                RX570_DRV,
                Some((256 << 20, 258 << 20)),
                1280,
                720
            )
            .is_err()
        );
        // Exceeds 40-bit DCE address space
        assert!(plan_scanout(1u64 << 40, RX570_SIZE, RX570_DRV, RX570_FW, 1280, 720).is_err());
        assert!(SurfaceAddress::from_gpu_addr(1u64 << 40).is_err());
        assert!(SurfaceAddress::from_gpu_addr(0x1000 + 4).is_err());
        // Out of range dimensions
        assert!(plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 0, 720).is_err());
        assert!(plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 2560, 1440).is_err());
        assert!(plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 1284, 720).is_err());
    }

    #[test]
    fn chunk_iter_covers_exact_surface() {
        let l = plan_scanout(RX570_BASE, RX570_SIZE, RX570_DRV, RX570_FW, 1280, 720).unwrap();
        let mut cursor = 0u64;
        for (off, len) in ChunkIter::new(l.raw_bytes, MAX_SDMA_CHUNK_BYTES).unwrap() {
            assert_eq!(off, cursor);
            assert!(len > 0 && len <= MAX_SDMA_CHUNK_BYTES);
            cursor += len as u64;
        }
        assert_eq!(cursor, l.raw_bytes);
        assert!(ChunkIter::new(100, 0).is_err());
        assert!(ChunkIter::new(100, 65540).is_err());
        assert!(ChunkIter::new(102, 65536).is_err());
    }
}
