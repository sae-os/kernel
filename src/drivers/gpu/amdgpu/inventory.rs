//! Stage 4A observations only. No decoded range grants ownership of VRAM.
use core::ops::Range;

#[derive(Debug, PartialEq)]
pub(super) struct Layout {
    pub gpu: Range<u64>,
    pub visible: Range<u64>,
    // Atom reservations are offsets from VRAM start, not GPU addresses.
    pub driver: Range<u64>,
    pub firmware: Option<Range<u64>>,
}

// Linux v6.12 gmc_v8_0.c and atombios.h, ATOM_VRAM_USAGE_BY_FIRMWARE_V1_5.
// The board profile has an 8 GiB framebuffer and a 256 MiB CPU aperture.
pub(super) fn layout(
    fb: u32,
    hdp: u32,
    start_kib: u32,
    fw_kib: u16,
    drv_kib: u16,
) -> Result<Layout, &'static str> {
    let base = u64::from(fb & 0xffff) << 24;
    let end = (u64::from(fb >> 16) + 1) << 24;
    if end.checked_sub(base) != Some(8 << 30) {
        return Err("unexpected framebuffer span");
    }
    let visible = u64::from(hdp) << 8;
    let limit = visible + (256 << 20);
    if visible != base || limit > end {
        return Err("unexpected HDP aperture");
    }
    // The ROM has no firmware region. Firmware fills it in when it starts the
    // card, so on a card that it left alone nothing is in use. Keep the end of
    // VRAM reserved as firmware does, so that both cases have one layout.
    let (start_kib, fw_kib) = if (start_kib, fw_kib) == (0, 0) {
        (((end - base) >> 10) as u32 - 32, 32)
    } else {
        (start_kib, fw_kib)
    };
    if fw_kib == 0 || drv_kib == 0 {
        return Err("empty Atom reservation");
    }
    // A zero start specifies driver storage at the aperture end on >2 GiB
    // boards. It does not identify a firmware region.
    let boundary = if start_kib == 0 {
        limit - base
    } else {
        u64::from(start_kib) << 10
    };
    let first = boundary
        .checked_sub(u64::from(drv_kib) << 10)
        .ok_or("driver reservation underflow")?;
    let last = boundary + (u64::from(fw_kib) << 10);
    if first < 65536 || last > end - base || (first | boundary | last) & 4095 != 0 {
        return Err("invalid or overlapping Atom reservations");
    }
    Ok(Layout {
        gpu: base..end,
        visible: visible..limit,
        driver: first..boundary,
        firmware: (start_kib != 0).then_some(boundary..last),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonzero_gpu_base_and_inclusive_top() {
        let l = layout(0x02ff0100, 0x1000000, 8388576, 32, 32).unwrap();
        assert_eq!(l.gpu, 0x100000000..0x300000000);
        assert_eq!(l.visible, 0x100000000..0x110000000);
        assert_eq!(l.driver, 0x1ffff0000..0x1ffff8000);
        assert_eq!(l.firmware, Some(0x1ffff8000..0x200000000));
    }
    #[test]
    fn unknown_firmware_is_not_a_free_range() {
        let l = layout(0x01ff0000, 0, 0, 32, 32).unwrap();
        assert_eq!(l.driver, 0xfff8000..0x10000000);
        assert_eq!(l.firmware, None);
    }
    #[test]
    fn card_that_firmware_did_not_start() {
        let started = layout(0xf5fff400, 0xf4000000, 8388576, 32, 32).unwrap();
        let rom = layout(0xf5fff400, 0xf4000000, 0, 0, 32).unwrap();
        assert_eq!(rom, started);
        assert_eq!(rom.scratch_offset(), Ok(255 << 20));
        assert!(layout(0xf5fff400, 0xf4000000, 0, 0, 0).is_err());
    }
    #[test]
    fn reject_invalid_maps() {
        for fb in [0, 0x00ff0000, 0x01000200, u32::MAX] {
            assert!(layout(fb, 0, 128, 32, 32).is_err());
        }
        for start in [1, 64, 97, 8388608, u32::MAX] {
            assert!(layout(0x01ff0000, 0, start, 32, 32).is_err());
        }
        assert!(layout(0x01ff0000, 1, 128, 32, 32).is_err());
        assert!(layout(0x01ff0000, 0, 128, 0, 32).is_err());
        assert!(layout(0x01ff0000, 0, 128, 32, 0).is_err());
    }
}

impl Layout {
    // Reserve the middle page of a three-page window near the aperture end.
    // Keep the last MiB clear of legacy aperture-relative reservations.
    pub(super) fn scratch_offset(&self) -> Result<u64, &'static str> {
        let offset = 255 << 20;
        if self.gpu.end - self.gpu.start != 8 << 30
            || self.visible.start != self.gpu.start
            || self.visible.end - self.visible.start != 256 << 20
            || self.driver != (0x1ffff0000..0x1ffff8000)
            || self.firmware != Some(0x1ffff8000..0x200000000)
        {
            return Err("unqualified VRAM reservations");
        }
        Ok(offset)
    }
}

#[test]
fn scratch_requires_observed_reservations() {
    assert_eq!(
        layout(0xf5fff400, 0xf4000000, 8388576, 32, 32)
            .unwrap()
            .scratch_offset(),
        Ok(255 << 20)
    );
    for start in [0, 261120, 8388544] {
        assert!(
            layout(0xf5fff400, 0xf4000000, start, 32, 32)
                .unwrap()
                .scratch_offset()
                .is_err()
        );
    }
}
