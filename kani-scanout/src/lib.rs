#![cfg(kani)]

#[path = "../../src/drivers/gpu/amdgpu/scanout.rs"]
mod scanout;

use scanout::{
    BYTES_PER_PIXEL, ChunkIter, DCE_ADDR_LIMIT, GART_RANGE, GUARD_BYTES, MAX_HEIGHT,
    MAX_SDMA_CHUNK_BYTES, MAX_WIDTH, MIN_HEIGHT, MIN_WIDTH, PITCH_ALIGN_PIXELS, SCRATCH_RANGE,
    SMU_RANGE, SURFACE_ALIGN_BYTES, SurfaceAddress, VGA_SHADOW_RANGE, plan_scanout, ranges_overlap,
};

#[kani::proof]
fn scanout_layout_is_disjoint_aligned_and_within_40bit_dce_limit() {
    let vram_base: u64 = kani::any();
    let vram_size: u64 = kani::any();
    let drv_start: u64 = kani::any();
    let drv_end: u64 = kani::any();
    let has_fw: bool = kani::any();
    let fw_start: u64 = kani::any();
    let fw_end: u64 = kani::any();
    let width: u16 = kani::any();
    let height: u16 = kani::any();

    let atom_fw = if has_fw {
        Some((fw_start, fw_end))
    } else {
        None
    };

    if let Ok(layout) = plan_scanout(
        vram_base,
        vram_size,
        (drv_start, drv_end),
        atom_fw,
        width,
        height,
    ) {
        assert!(width >= MIN_WIDTH && width <= MAX_WIDTH && width % 8 == 0);
        assert!(height >= MIN_HEIGHT && height <= MAX_HEIGHT && height % 2 == 0);
        assert!(layout.pitch_pixels >= u32::from(width));
        assert_eq!(layout.pitch_pixels % PITCH_ALIGN_PIXELS, 0);
        assert_eq!(layout.pitch_bytes, layout.pitch_pixels * BYTES_PER_PIXEL);
        assert_eq!(layout.pitch_bytes % 256, 0);
        assert!(layout.surface_bytes >= layout.raw_bytes);
        assert_eq!(layout.surface_bytes % SURFACE_ALIGN_BYTES, 0);

        // Strictly ordered, non-overlapping guards and surfaces.
        assert_eq!(layout.guard0_gpu + GUARD_BYTES, layout.front.gpu_addr);
        assert_eq!(
            layout.front.gpu_addr + layout.surface_bytes,
            layout.guard1_gpu
        );
        assert_eq!(layout.guard1_gpu + GUARD_BYTES, layout.back.gpu_addr);
        assert_eq!(
            layout.back.gpu_addr + layout.surface_bytes,
            layout.guard2_gpu
        );
        assert_eq!(
            layout.guard2_gpu + GUARD_BYTES - vram_base,
            layout.total_end_off
        );
        assert!(layout.total_end_off <= vram_size);

        // Non-truncated 40-bit split for both surfaces.
        for surf in [layout.front, layout.back] {
            assert_eq!(surf.gpu_addr & 0xff, 0);
            assert!(surf.gpu_addr < DCE_ADDR_LIMIT);
            assert!(surf.high32 <= 0xff);
            assert_eq!(surf.reassemble(), surf.gpu_addr);
        }

        // Disjoint from all fixed and AtomBIOS reservations.
        let span = (layout.total_start_off, layout.total_end_off);
        assert!(!ranges_overlap(span, VGA_SHADOW_RANGE));
        assert!(!ranges_overlap(span, GART_RANGE));
        assert!(!ranges_overlap(span, SMU_RANGE));
        assert!(!ranges_overlap(span, SCRATCH_RANGE));
        assert!(!ranges_overlap(span, (drv_start, drv_end)));
        if let Some(fw) = atom_fw {
            assert!(!ranges_overlap(span, fw));
        }
    }
}

#[kani::proof]
fn surface_address_split_is_lossless() {
    let addr: u64 = kani::any();
    match SurfaceAddress::from_gpu_addr(addr) {
        Ok(s) => {
            assert_eq!(addr & 0xff, 0);
            assert!(addr < DCE_ADDR_LIMIT);
            assert!(s.high32 <= 0xff);
            assert_eq!(s.reassemble(), addr);
        }
        Err(_) => {
            assert!(addr & 0xff != 0 || addr >= DCE_ADDR_LIMIT);
        }
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn chunk_iter_partitions_bounded_transfer_without_gap_or_overflow() {
    let total: u64 = kani::any();
    let max_chunk: usize = kani::any();
    kani::assume(total <= 4 * MAX_SDMA_CHUNK_BYTES as u64);
    kani::assume(max_chunk >= MAX_SDMA_CHUNK_BYTES / 2 && max_chunk <= MAX_SDMA_CHUNK_BYTES);

    if let Ok(mut it) = ChunkIter::new(total, max_chunk) {
        let mut cursor = 0u64;
        for (off, len) in it.by_ref().take(5) {
            assert_eq!(off, cursor);
            assert!(len > 0 && len <= max_chunk);
            assert!(len % 4 == 0);
            cursor += len as u64;
        }
        if total <= 4 * (max_chunk as u64) {
            assert_eq!(cursor, total);
            assert!(it.next().is_none());
        }
    }
}
