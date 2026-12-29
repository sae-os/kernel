//! Polaris20 MC and SMU7 boot. Linux v6.12 gmc_v8_0.c, polaris10_smumgr.c,
//! smu7_smumgr.c, smu74.h, gmc_8_1_d.h and smu_7_1_3_{d,sh_mask}.h.
use super::{
    ucode::{Image, Kind, parse},
    *,
};
use paging::ReadWriteMmio;
type Result<T> = core::result::Result<T, &'static str>;
const RESET: u32 = 0x80000000;
const CLOCK: u32 = 0x80000004;
const STATUS: u32 = 0xe0003088;
const FLAGS: u32 = 0x3f000;
const EVENTS: u32 = 0xc0000004;
const SRAM: u32 = 0x20000;
const STAGING: u64 = 248 << 20;
const BYTES: u64 = 2 << 20;

struct Io<'a>(&'a ReadWriteMmio);
impl Io<'_> {
    fn read(&self, index: u32) -> Result<u32> {
        self.0
            .read32(u64::from(index) * 4)
            .filter(|v| *v != u32::MAX)
            .ok_or("SMU register unavailable")
    }
    fn write(&self, index: u32, value: u32) -> Result<()> {
        self.0
            .write32(u64::from(index) * 4, value)
            .then_some(())
            .ok_or("SMU register outside BAR5")
    }
    fn indirect(&self, index: u32) -> Result<u32> {
        self.write(0x80, index)?;
        self.read(0x81)
    }
    fn set(&self, index: u32, value: u32) -> Result<()> {
        self.write(0x80, index)?;
        self.write(0x81, value)
    }
    fn bit(&self, index: u32, one: bool) -> Result<()> {
        let old = self.indirect(index)?;
        self.set(index, (old & !1) | u32::from(one))
    }
    fn wait(&self, reg: u32, mask: u32, indirect: bool) -> Result<u32> {
        let mut v = 0;
        for _ in 0..20000 {
            v = if indirect {
                self.indirect(reg)?
            } else {
                self.read(reg)?
            };
            if v & mask == mask {
                return Ok(v);
            }
            tsc::delay_us(5);
        }
        crate::kerror!(
            "amdgpu: timeout reg={:#x} mask={:#x} value={:#x}",
            reg,
            mask,
            v
        );
        Err("firmware timeout")
    }
    fn message(&self, id: u32, value: u32) -> Result<()> {
        for _ in 0..20000 {
            if self.read(0x95)? & 0xffff != 0 {
                self.write(0xa4, value)?;
                self.write(0x95, 0)?;
                self.write(0x94, id)?;
                for _ in 0..20000 {
                    let reply = self.read(0x95)? & 0xffff;
                    if reply == 1 {
                        return Ok(());
                    }
                    if reply != 0 {
                        crate::kerror!("amdgpu: SMU message={:#x} reply={:#x}", id, reply);
                        return Err("SMU rejected message");
                    }
                    tsc::delay_us(5);
                }
                return Err("SMU response timeout");
            }
            tsc::delay_us(5);
        }
        Err("SMU mailbox busy")
    }
    fn mc(&self, image: Image<'_>) -> Result<()> {
        let misc = self.read(0xa80)?;
        self.write(0xa80, misc & !0x40)?;
        for pair in image.aux.as_chunks::<8>().0 {
            self.write(0xa91, word(&pair[..4]))?;
            self.write(0xa92, word(&pair[4..]))?;
        }
        self.write(0xa32, 8)?;
        self.write(0xa32, 16)?;
        for bytes in image.code.as_chunks::<4>().0 {
            self.write(0xa33, word(bytes))?;
        }
        for v in [8, 4, 1] {
            self.write(0xa32, v)?;
        }
        self.wait(0xa80, 0x80, false)?;
        crate::kinfo!("amdgpu: Polaris MC trained version={:#x}", image.version);
        Ok(())
    }
    fn start(&self, image: Image<'_>, protected: bool) -> Result<()> {
        if !protected {
            self.wait(EVENTS, 0x80, true)?;
            self.set(FLAGS, 0)?;
        }
        self.bit(RESET, true)?;
        let access = self.read(0x92)?;
        if access & 0x800 != 0 {
            return Err("SMC SRAM port busy");
        }
        self.write(0x1ac, SRAM)?;
        self.write(0x92, access | 0x800)?;
        for bytes in image.code.as_chunks::<4>().0 {
            self.write(0x1ad, word(bytes))?;
        }
        self.write(0x92, access)?;
        if protected {
            self.set(STATUS, 0)?;
        } else {
            self.write(0x1ac, 0)?;
            self.write(0x1ad, 0xe0008040)?;
        }
        self.bit(CLOCK, false)?;
        self.bit(RESET, false)?;
        if protected {
            self.wait(EVENTS, 1 << 16, true)?;
            self.message(0x100, SRAM)?;
            if self.wait(STATUS, 1, true)? & 2 == 0 {
                return Err("SMU firmware rejected");
            }
            self.set(FLAGS, 0)?;
            self.bit(RESET, true)?;
            self.bit(RESET, false)?;
        }
        self.wait(FLAGS, 1, true)?;
        crate::kinfo!(
            "amdgpu: SMU7 started version={:#x} protected={}",
            image.version,
            protected
        );
        Ok(())
    }
}
fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().unwrap())
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct FwVersions {
    pub rlc: (u32, u32),
    pub ce: (u32, u32),
    pub pfp: (u32, u32),
    pub me: (u32, u32),
    pub mec: (u32, u32),
    pub sdma0: (u32, u32),
    pub sdma1: (u32, u32),
    pub mc: (u32, u32),
    pub smc: (u32, u32),
}

fn stage(data: &ReadWriteMmio, base: u64, versions: &mut FwVersions) -> Result<()> {
    let mut entries = [(0, 0, 0); 9];
    let mut cursor = 0x100000u64;
    // The first page is the TOC, followed by SMU scratch (200 pages).
    for off in (0..0x100000).step_by(4) {
        if !data.write32(off, 0) {
            return Err("SMU scratch outside staging");
        }
    }
    for (idx, kind, name) in [
        (0, Kind::Rlc, "amdgpu/polaris10_rlc.bin"),
        (1, Kind::Gfx, "amdgpu/polaris10_ce_2.bin"),
        (2, Kind::Gfx, "amdgpu/polaris10_pfp_2.bin"),
        (3, Kind::Gfx, "amdgpu/polaris10_me_2.bin"),
        (4, Kind::Mec, "amdgpu/polaris10_mec_2.bin"),
        (7, Kind::Sdma, "amdgpu/polaris10_sdma.bin"),
        (8, Kind::Sdma, "amdgpu/polaris10_sdma1.bin"),
    ] {
        let fw = pins::load(kind, name)?;
        let img = parse(fw.as_bytes(), kind)?;
        let pair = (img.version, img.feature);
        match idx {
            0 => versions.rlc = pair,
            1 => versions.ce = pair,
            2 => versions.pfp = pair,
            3 => versions.me = pair,
            4 => versions.mec = pair,
            7 => versions.sdma0 = pair,
            8 => versions.sdma1 = pair,
            _ => {}
        }
        for (slot, bytes) in [(idx, img.code), (idx + 1, img.aux)] {
            if bytes.is_empty() {
                continue;
            }
            entries[slot] = (img.version, base + cursor, bytes.len());
            for chunk in bytes.as_chunks::<4>().0 {
                if !data.write32(cursor, word(chunk)) {
                    return Err("firmware staging overflow");
                }
                cursor += 4;
            }
            cursor = cursor.next_multiple_of(4096);
        }
    }
    entries[6] = entries[5];
    let toc = ucode::table(entries)?;
    for (i, v) in toc.iter().enumerate() {
        if !data.write32(i as u64 * 4, *v) {
            return Err("TOC overflow");
        }
    }
    Ok(())
}

pub(super) fn run(device: &PciDevice, layout: &inventory::Layout) -> Result<FwVersions> {
    let addr = device.address;
    let cfg = config_space();
    let (reg, size) = pci::aperture(device, |off| cfg.read32(addr, off))?;
    let bar = inventory_profile(device)?;
    layout.scratch_offset()?;
    let base = layout.gpu.start + STAGING;
    let mc = pins::load(Kind::Mc, "amdgpu/polaris10_mc.bin")?;
    // SAFETY: scratch preflight checked console ownership, inactive CRTCs and
    // the fixed reservations. This range is below the tested scratch page.
    let (regs, data) =
        unsafe { paging::map_mmio_pair(PhysAddr(reg), size, PhysAddr(bar + STAGING), BYTES)? };
    let io = Io(&regs);
    if cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0
        || io.read(0x394)? & 0x1900 != 0
        || io.read(0x1524)? != 3
    {
        return Err("MC preflight failed");
    }
    let mode = io.indirect(0xe00030a4)?;
    let smc = pins::load(
        Kind::Smc,
        if mode & 0x20000 != 0 {
            "amdgpu/polaris10_k_smc.bin"
        } else {
            "amdgpu/polaris10_smc_sk.bin"
        },
    )?;
    if io.indirect(CLOCK)? & 1 == 0 && io.indirect(0x80000370)? >= 0x20100 {
        return Err("unexpected running SMC");
    }
    io.write(0xca, io.read(0xca)? | 0x10)?;
    if io.read(0xca)? & 0x10 == 0 {
        return Err("VGA lockout failed");
    }
    let mut versions = FwVersions::default();
    let mc_img = parse(mc.as_bytes(), Kind::Mc)?;
    versions.mc = (mc_img.version, mc_img.feature);
    io.mc(mc_img)?;
    stage(&data, base, &mut versions)?;
    if !scratch::sync(&regs) {
        return Err("SMU staging flush failed");
    }
    let smc_img = parse(smc.as_bytes(), Kind::Smc)?;
    versions.smc = (smc_img.version, smc_img.feature);
    io.start(smc_img, mode & 0x10000 != 0)?;
    io.write(0x1ac, SRAM + 48)?;
    let soft = io.read(0x1ad)?;
    if !(0x20000..=0x3ff80).contains(&soft) || soft & 3 != 0 {
        crate::kerror!("amdgpu: bad soft registers {:#x}", soft);
        return Err("SMU soft register address");
    }
    let status = soft + 108;
    io.set(status, 0)?;
    for (id, address) in [(0x252, base + 4096), (0x250, base)] {
        io.message(id, (address >> 32) as u32)?;
        io.message(id + 1, address as u32)?;
    }
    io.message(0x254, ucode::MASK)?;
    let loaded = io.wait(status, ucode::MASK, true)?;
    if cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0 {
        return Err("unexpected firmware DMA");
    }
    crate::kinfo!(
        "amdgpu: {} SMU7 ucode mask={:#x} status={:#x} bm=0",
        addr,
        ucode::MASK,
        loaded
    );
    Ok(versions)
}
