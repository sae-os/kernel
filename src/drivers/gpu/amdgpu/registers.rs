//! Only direct, reviewed DWORD indices belong here. No indexed access fallback.
struct Register<T> {
    index: u32,
    decode: fn(u32) -> Result<T, &'static str>,
}

impl<T> Register<T> {
    fn read(&self, length: u64, load: impl FnOnce(u64) -> u32) -> Result<T, &'static str> {
        let offset = u64::from(self.index) * 4;
        if offset + 4 > length {
            return Err("register outside BAR5");
        }
        let raw = load(offset);
        if raw == u32::MAX {
            return Err("BAR5 register did not respond");
        }
        (self.decode)(raw)
    }
}

pub(super) mod bif {
    use super::Register;

    // Linux drivers/gpu/drm/amd/include/asic_reg/bif/bif_5_0_d.h,
    // mmCONFIG_MEMSIZE. gmc_v8_0.c interprets the result as MiB.
    // For discovery reject malformed upper bits instead of guessing capacity.
    // PCIE_EFUSE4. Report only STRAP_BIF_ATI_REV_ID, not the whole fuse word.
    pub(super) const REVISION: Register<u8> = Register {
        index: 0xfc3,
        decode: |raw| Ok((raw >> 28) as u8),
    };

    pub(crate) const CONFIG_MEMSIZE_INDEX: u32 = 0x150a;

    const CONFIG_MEMSIZE: Register<u32> = Register {
        index: CONFIG_MEMSIZE_INDEX,
        decode: |raw| match raw {
            4096 | 8192 => Ok(raw),
            _ => Err("unexpected RX 570 CONFIG_MEMSIZE"),
        },
    };

    pub(crate) fn vram_mib(
        length: u64,
        load: impl FnOnce(u64) -> u32,
    ) -> Result<u32, &'static str> {
        CONFIG_MEMSIZE.read(length, load)
    }

    // bif_5_0_d.h: mmBIOS_SCRATCH_3 (0x5cc), mmBIOS_SCRATCH_7 (0x5d0).
    // atombios.h: ATOM_S3_ASIC_GUI_ENGINE_HUNG = 0x2000_0000,
    //             ATOM_S7_ASIC_INIT_COMPLETE_MASK = 0x0000_0200.
    // amdgpu.h / amdgpu_device.c: PCI config reset register 0x7c, magic 0x39d5_e86b.
    pub(crate) const BIOS_SCRATCH_3_INDEX: u32 = 0x5cc;
    pub(crate) const ATOM_S3_ASIC_GUI_ENGINE_HUNG: u32 = 0x2000_0000;
    pub(crate) const BIOS_SCRATCH_7_INDEX: u32 = 0x5d0;
    pub(crate) const ATOM_S7_ASIC_INIT_COMPLETE_MASK: u32 = 0x0000_0200;
    pub(crate) const PCI_CONFIG_RESET_OFFSET: u8 = 0x7c;
    pub(crate) const ASIC_RESET_DATA: u32 = 0x39d5_e86b;

    const BIOS_SCRATCH_7: Register<u32> = Register {
        index: BIOS_SCRATCH_7_INDEX,
        decode: Ok,
    };

    pub(crate) fn bios_scratch7(
        length: u64,
        load: impl FnOnce(u64) -> u32,
    ) -> Result<u32, &'static str> {
        BIOS_SCRATCH_7.read(length, load)
    }
}

/// smu_7_1_3_d.h: indirect SMC registers used by Linux `vi_read_bios_from_rom`.
pub(super) mod smu {
    pub(crate) const SMC_IND_INDEX_11: u32 = 0x1ac;
    pub(crate) const SMC_IND_DATA_11: u32 = 0x1ad;
    pub(crate) const IX_ROM_INDEX: u32 = 0xc060_0010;
    pub(crate) const IX_ROM_DATA: u32 = 0xc060_0014;
}

// Source names below refer to AMD's ASIC register tables in Linux v6.12.
// Optional telemetry never selects an instance, wakes an engine or polls.
mod gmc {
    use super::Register;

    // gmc_8_1: MC_ARB_RAMCFG.CHANSIZE and MC_SHARED_CHMAP.NOOFCHAN.
    pub(super) const CHANNEL_BITS: Register<u16> = Register {
        index: 0x9d8,
        decode: |value| Ok(if value & 0x100 != 0 { 64 } else { 32 }),
    };
    pub(super) const CHANNELS: Register<u16> = Register {
        index: 0x801,
        decode: |value| {
            [1, 2, 4, 8, 3, 6, 10, 12, 16]
                .get(((value >> 12) & 15) as usize)
                .copied()
                .ok_or("reserved memory channel encoding")
        },
    };
}

mod oss {
    use super::Register;

    // oss_3_0: SRBM_STATUS{,2,3} expose busy bits even for blocks whose
    // local registers we avoid. Read the shared word once per sample.
    pub(super) const STATUS: Register<u32> = Register {
        index: 0x394,
        decode: Ok,
    };
    pub(super) const STATUS2: Register<u32> = Register {
        index: 0x393,
        decode: Ok,
    };
    pub(super) const STATUS3: Register<u32> = Register {
        index: 0x395,
        decode: Ok,
    };
    pub(super) const IH_RING: Register<bool> = Register {
        index: 0xe30,
        decode: |v| Ok(v & 1 != 0),
    };
    // Both instances have a direct STATUS_REG.IDLE field.
    pub(super) const SDMA_IDLE: [Register<bool>; 2] = [idle(0x340d), idle(0x360d)];
    const fn idle(index: u32) -> Register<bool> {
        Register {
            index,
            decode: |v| Ok(v & 1 != 0),
        }
    }
}

mod gfx {
    use super::Register;

    // gfx_8_0: these are global status registers. No GRBM_GFX_INDEX writes.
    pub(super) const GRBM: Register<u32> = Register {
        index: 0x2004,
        decode: Ok,
    };
    pub(super) const GRBM2: Register<u32> = Register {
        index: 0x2002,
        decode: Ok,
    };
    pub(super) const CP_BUSY: Register<bool> = Register {
        index: 0x21a0,
        decode: |v| Ok(v >> 31 != 0),
    };
}

mod dce {
    use super::Register;

    // dce_11_0: Polaris10 has six CRTC_CONTROL.MASTER_EN fields.
    // CRTC3 crosses a gap. Do not derive these offsets from the first pair.
    const fn master(index: u32) -> Register<bool> {
        Register {
            index,
            decode: |v| Ok(v & 1 != 0),
        }
    }
    pub(super) const ENABLED: [Register<bool>; 6] = [
        master(0x1b9c),
        master(0x1d9c),
        master(0x1f9c),
        master(0x419c),
        master(0x439c),
        master(0x459c),
    ];
}

pub(super) struct Snapshot {
    pub mib: u32,
    pub revision: Option<u8>,
    pub width: Option<u16>,
    pub srbm: [Option<u32>; 3],
    pub grbm: [Option<u32>; 2],
    pub cp_busy: Option<bool>,
    pub sdma_idle: [Option<bool>; 2],
    pub ih_ring: Option<bool>,
    pub crtcs: [Option<bool>; 6],
}

pub(super) fn sample(
    length: u64,
    mut load: impl FnMut(u64) -> u32,
) -> Result<Snapshot, &'static str> {
    let mib = bif::vram_mib(length, &mut load)?;
    let revision = bif::REVISION.read(length, &mut load).ok();
    let width = gmc::CHANNELS
        .read(length, &mut load)
        .ok()
        .zip(gmc::CHANNEL_BITS.read(length, &mut load).ok())
        .map(|(channels, bits)| channels * bits);
    Ok(Snapshot {
        mib,
        revision,
        width,
        srbm: [oss::STATUS, oss::STATUS2, oss::STATUS3].map(|r| r.read(length, &mut load).ok()),
        grbm: [gfx::GRBM, gfx::GRBM2].map(|r| r.read(length, &mut load).ok()),
        cp_busy: gfx::CP_BUSY.read(length, &mut load).ok(),
        sdma_idle: oss::SDMA_IDLE.map(|r| r.read(length, &mut load).ok()),
        ih_ring: oss::IH_RING.read(length, &mut load).ok(),
        crtcs: dce::ENABLED.map(|r| r.read(length, &mut load).ok()),
    })
}

#[cfg(test)]
mod tests {
    use super::bif::vram_mib;

    #[test]
    fn bif_dword_offset_and_limit() {
        assert_eq!(
            vram_mib(0x542c, |offset| {
                assert_eq!(offset, 0x5428);
                8192
            }),
            Ok(8192)
        );
        for len in [0, 0x5428, 0x542b] {
            assert!(vram_mib(len, |_| panic!("short mapping reached hardware")).is_err());
        }
    }

    #[test]
    fn reject_invalid_capacity() {
        for raw in [0, 1, 8191, 0xffff2000, u32::MAX] {
            assert!(vram_mib(256 << 10, |_| raw).is_err());
        }
    }

    #[test]
    fn only_reviewed_offsets_are_read_once() {
        let mut seen = std::collections::BTreeSet::new();
        let snap = super::sample(256 << 10, |offset| {
            assert_eq!(offset % 4, 0);
            assert!(seen.insert(offset));
            match offset / 4 {
                0x150a => 8192,
                0xfc3 => 0x51234567,
                0x801 => 3 << 12,
                0x9d8 => 0,
                0x394 | 0x393 | 0x395 | 0x2004 | 0x2002 => 0,
                0x21a0 => 1 << 31,
                0x340d | 0xe30 | 0x419c => 1,
                0x360d | 0x1b9c | 0x1d9c | 0x1f9c | 0x439c | 0x459c => 0,
                _ => panic!("unapproved offset"),
            }
        })
        .unwrap();
        assert_eq!(seen.len(), 19);
        assert_eq!(
            (snap.mib, snap.revision, snap.width),
            (8192, Some(5), Some(256))
        );
        assert_eq!(snap.srbm, [Some(0); 3]);
        assert_eq!(snap.grbm, [Some(0); 2]);
        assert_eq!(snap.cp_busy, Some(true));
        assert_eq!(snap.sdma_idle, [Some(true), Some(false)]);
        assert_eq!(snap.ih_ring, Some(true));
        assert_eq!(
            snap.crtcs,
            [false, false, false, true, false, false].map(Some)
        );
    }

    #[test]
    fn bad_core_stops_and_bad_optional_data_is_local() {
        let mut reads = 0;
        assert!(
            super::sample(256 << 10, |_| {
                reads += 1;
                u32::MAX
            })
            .is_err()
        );
        assert_eq!(reads, 1);
        let snap = super::sample(256 << 10, |offset| match offset / 4 {
            0x150a => 4096,
            0x801 => 15 << 12,
            0x9d8 => 256,
            0x360d => 1,
            _ => u32::MAX,
        })
        .unwrap();
        assert_eq!(snap.width, None);
        assert_eq!(snap.srbm, [None; 3]);
        assert_eq!(snap.sdma_idle, [None, Some(true)]);
        assert_eq!(snap.crtcs, [None; 6]);
    }
}
