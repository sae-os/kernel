//! Opt-in lab diagnostic. No DMA, firmware upload or command submission.
use super::*;
use paging::ReadWriteMmio;

const PAGE: u64 = 4096;
const VGA: u64 = 0xca * 4;
const VGA_MEMORY_DISABLE: u32 = 0x10;

// Linux v6.12 vi_flush_hdp / vi_invalidate_hdp. The reads drain posted writes.
pub(super) fn sync(regs: &ReadWriteMmio) -> bool {
    for offset in [0x1520 * 4, 0xbcc * 4] {
        if !regs.write32(offset, 1) || !matches!(regs.read32(offset), Some(v) if v != u32::MAX) {
            return false;
        }
    }
    true
}

fn exercise(regs: &ReadWriteMmio, data: &ReadWriteMmio) -> Result<(), &'static str> {
    let mut saved = Vec::new();
    saved
        .try_reserve_exact(3072)
        .map_err(|_| "scratch save allocation failed")?;
    if !sync(regs) {
        return Err("HDP sync failed");
    }
    for off in (0..3 * PAGE).step_by(4) {
        saved.push(data.read32(off).ok_or("scratch read outside window")?);
    }
    if saved.iter().all(|&word| word == u32::MAX) {
        return Err("VRAM reads all ones");
    }
    let mut passed = true;
    for seed in [0xa55a_6996u32, 0x5aa5_9669] {
        let pattern = |off: u64| seed ^ (off as u32).wrapping_mul(0x9e37_79b1);
        for off in (PAGE..2 * PAGE).step_by(4) {
            passed &= data.write32(off, pattern(off));
        }
        passed &= sync(regs);
        for off in (0..3 * PAGE).step_by(4) {
            let expected = if (PAGE..2 * PAGE).contains(&off) {
                pattern(off)
            } else {
                saved[off as usize / 4]
            };
            passed &= data.read32(off) == Some(expected);
        }
        if !passed {
            break;
        }
    }
    // No early returns after the first store until restoration has been attempted.
    for off in (PAGE..2 * PAGE).step_by(4) {
        passed &= data.write32(off, saved[off as usize / 4]);
    }
    if !sync(regs)
        || saved
            .iter()
            .enumerate()
            .any(|(i, &v)| data.read32(i as u64 * 4) != Some(v))
    {
        return Err("scratch restore or guard verification failed");
    }
    if !passed {
        return Err("scratch pattern mismatch");
    }
    Ok(())
}

pub(super) fn run(device: &PciDevice, layout: &inventory::Layout) -> Result<(), &'static str> {
    let cfg = config_space();
    let addr = device.address;
    let (base, size) = pci::aperture(device, |offset| cfg.read32(addr, offset))?;
    let bar = inventory_profile(device)?;
    let offset = layout.scratch_offset()?;
    if !crate::drivers::fb::console_outside(bar, bar + (256 << 20))
        || cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0
    {
        return Err("unsafe console or DMA state");
    }
    // SAFETY: serialized boot probe, matching BARs, reserved test slice and
    // no other CPU mappings. Keep both guards through final restoration.
    let (regs, data) = unsafe {
        paging::map_mmio_pair(
            PhysAddr(base),
            size,
            PhysAddr(bar + offset - PAGE),
            3 * PAGE,
        )?
    };
    let s = registers::sample(size, |off| regs.read32(off).unwrap_or(u32::MAX))?;
    if s.mib != 8192
        || s.crtcs != [Some(false); 6]
        || s.sdma_idle != [Some(true); 2]
        || s.cp_busy != Some(false)
        || s.ih_ring != Some(false)
        || !matches!(s.srbm[0],Some(v) if v & 0x1900 == 0)
        || !matches!(s.srbm[2],Some(v) if v & 0xff == 0)
        || regs.read32(0x1524 * 4) != Some(3)
        || regs.read32(0xb01 * 4) != Some((layout.gpu.start >> 8) as u32)
        || regs.read32(0x809 * 4)
            != Some((((layout.gpu.end - 1) >> 24) as u32) << 16 | (layout.gpu.start >> 24) as u32)
    {
        return Err("scratch preflight failed");
    }
    let vga = regs
        .read32(VGA)
        .filter(|v| *v != u32::MAX)
        .ok_or("VGA unavailable")?;
    let locked = vga | VGA_MEMORY_DISABLE;
    let result = if regs.write32(VGA, locked) && regs.read32(VGA) == Some(locked) {
        exercise(&regs, &data)
    } else {
        Err("VGA lockout failed")
    };
    if !regs.write32(VGA, vga)
        || regs.read32(VGA) != Some(vga)
        || cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0
    {
        return Err("scratch teardown failed");
    }
    result?;
    crate::kinfo!(
        "amdgpu: {} scratch offset={:#x} bytes=4096 patterns=2 guards=ok restore=ok vga=restored bm=0",
        addr,
        offset
    );
    Ok(())
}
