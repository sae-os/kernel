//! Polaris10 AMDGPU bring-up driver.
//!
//! Modes gated by `saeos.amdgpu=`:
//! - `probe`    (Stage 1): PCI identity + SDMA firmware validation.
//! - `discover` (Stage 2): Stage 1 + 19-register read-only BAR5 snapshot.
//! - `vbios`    (Stage 3 RO): Stage 2 + VBIOS acquisition + AtomBIOS parsing.
//! - `post`     (Stage 3 RW): Stage 3 RO + BACO/PCI reset + live `ASIC_Init`.
//! - `inventory` (Stage 4A): Stage 3 BACO POST + read-only VRAM inventory.
//! - `scratch` (Stage 4A): inventory + reversible one-page VRAM test.
//! - `ucode` (Stage 4B): VRAM-local MC and SMU7 firmware test.
//! - `gart` (Stage 4C): strict DMA mappings with BM off.
//! - `ring` (Stage 4D): one polled SDMA write and fence.
//! - `copy` (Stage 4E): polled VRAM round trips and ring wrap.
//! - `irq` (Stage 4F): repeat using IH and remapped MSI.
//! - `gfx-ring` (Stage 5A): GFX8 RLC/CP_RB0 PM4 ring scratch, write and EOP fence.
//! - `gfx-irq` (Stage 5B): CP_RB0 EOP interrupts across ring wrap via Tonga IH.
//! - `compute` (Stage 5C): live multi-workgroup GCN4 compute shader + SDMA interop.
//! - Stage 6: rt-copy, triangle, triangle-rgb, triangle-texture, triangle-irq.
//! - Stage 7: hdmi-ddc, hdmi-scanout, hdmi-light, hdmi-flip, hdmi-render, hdmi-hotplug.
mod atom_exec;
mod atombios;
mod baco;
#[cfg(feature = "iommu")]
mod dce;
#[cfg(feature = "iommu")]
mod dce_atom;
mod ddc;
#[cfg(feature = "iommu")]
mod display;
mod drm_abi;
mod edid;
mod firmware;
#[cfg(feature = "iommu")]
mod gart;
#[cfg(feature = "iommu")]
mod gfx8;
mod hdmi;
#[cfg(feature = "iommu")]
mod hotplug;
#[cfg(feature = "iommu")]
mod ih;
mod inventory;
#[cfg(feature = "iommu")]
mod link;
#[cfg(feature = "iommu")]
mod packets;
mod pci;
mod pins;
#[cfg(feature = "iommu")]
mod pm4;
mod registers;
#[cfg(feature = "iommu")]
mod render_dev;
#[cfg(feature = "iommu")]
mod scanout;
mod scratch;
#[cfg(feature = "iommu")]
mod sdma;
mod smu;
mod sync;
mod ucode;
mod vbios;
mod vm;
mod vram;
use crate::arch::x86_64::acpi;
use crate::drivers::pci::{
    config::{
        Address, COMMAND, COMMAND_BUS_MASTER, COMMAND_MEMORY, ConfigSpace, EXPANSION_ROM_BAR,
        EXPANSION_ROM_ENABLE,
    },
    config_space,
    device::{Bar, PciDevice, read_expansion_rom},
};
use crate::mm::{PhysAddr, paging};
use crate::{firmware::Firmware, sync::SpinMutex, time::tsc};
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Probe,
    Discover,
    Vbios,
    Post,
    Inventory,
    Scratch,
    HdmiDdc,
    Ucode,
    #[cfg(feature = "iommu")]
    Gart,
    #[cfg(feature = "iommu")]
    Ring,
    #[cfg(feature = "iommu")]
    Copy,
    #[cfg(feature = "iommu")]
    Irq,
    #[cfg(feature = "iommu")]
    GfxRing,
    #[cfg(feature = "iommu")]
    GfxIrq,
    #[cfg(feature = "iommu")]
    Compute,
    #[cfg(feature = "iommu")]
    Draw(pm4::draw::Pass),
    #[cfg(feature = "iommu")]
    Hdmi(hdmi::HdmiMode),
    #[cfg(feature = "iommu")]
    Display,
    #[cfg(feature = "iommu")]
    Render,
    #[cfg(feature = "iommu")]
    Desktop,
}

impl Mode {
    fn loads_firmware(self) -> bool {
        match self {
            Self::Ucode => true,
            #[cfg(feature = "iommu")]
            Self::Gart
            | Self::Ring
            | Self::Copy
            | Self::Irq
            | Self::GfxRing
            | Self::GfxIrq
            | Self::Compute
            | Self::Draw(_)
            | Self::Display
            | Self::Render
            | Self::Desktop
            | Self::Hdmi(_) => true,
            _ => false,
        }
    }
}

#[cfg(feature = "iommu")]
pub fn render_available() -> bool {
    render_dev::available()
}

#[cfg(not(feature = "iommu"))]
pub fn render_available() -> bool {
    false
}

/// Start reporting finished GPU jobs, if there is a render device.
pub fn start_render_worker() {
    #[cfg(feature = "iommu")]
    render_dev::start_worker();
}

#[cfg(feature = "iommu")]
pub fn render_pci_address() -> Option<Address> {
    render_dev::pci_address()
}

#[cfg(not(feature = "iommu"))]
pub fn render_pci_address() -> Option<Address> {
    None
}

#[cfg(feature = "iommu")]
pub fn open_render(
    stat: crate::fs::inode::Stat,
) -> crate::fs::FsResult<alloc::sync::Arc<dyn crate::fs::inode::Inode>> {
    render_dev::open(stat)
}

#[cfg(not(feature = "iommu"))]
pub fn open_render(
    _stat: crate::fs::inode::Stat,
) -> crate::fs::FsResult<alloc::sync::Arc<dyn crate::fs::inode::Inode>> {
    Err(crate::fs::Errno::ENODEV)
}

#[cfg(all(feature = "iommu", feature = "framebuffer"))]
pub use render_dev::show_console_for_panic;

/// Whether the text console moves to the HDMI port in desktop mode.
#[cfg(all(feature = "iommu", feature = "framebuffer"))]
fn moves_console() -> bool {
    crate::cmdline::params().get("saeos.console") != Some("boot")
}

/// The card may be the firmware's display. Take the console off it before the
/// reset, or leave the card alone if the console could not come back.
fn free_console(device: &PciDevice, mode: Mode) -> Result<(), &'static str> {
    #[cfg(feature = "iommu")]
    {
        let bar = inventory_profile(device)?;
        let end = bar + (256 << 20);
        if crate::drivers::fb::console_inside(bar, end) {
            #[cfg(feature = "framebuffer")]
            if mode == Mode::Desktop
                && moves_console()
                && crate::arch::x86_64::iommu::translates_device(device.address)
            {
                crate::kinfo!("amdgpu: the screen goes dark until the display starts");
                crate::drivers::fb::evict_console(bar, end);
                return Ok(());
            }
            return Err("the text console is on this card");
        }
    }
    let _ = (device, mode);
    Ok(())
}

fn active_mode() -> Option<Mode> {
    match crate::cmdline::params().get("saeos.amdgpu") {
        Some("probe") => Some(Mode::Probe),
        Some("discover") => Some(Mode::Discover),
        Some("vbios") => Some(Mode::Vbios),
        #[cfg(feature = "iommu")]
        Some("gfx-ring") => Some(Mode::GfxRing),
        #[cfg(feature = "iommu")]
        Some("gfx-irq") => Some(Mode::GfxIrq),
        #[cfg(feature = "iommu")]
        Some("rt-copy") => Some(Mode::Draw(pm4::draw::Pass::Copy)),
        #[cfg(feature = "iommu")]
        Some("triangle") => Some(Mode::Draw(pm4::draw::Pass::Solid)),
        #[cfg(feature = "iommu")]
        Some("triangle-rgb") => Some(Mode::Draw(pm4::draw::Pass::Rgb)),
        #[cfg(feature = "iommu")]
        Some("triangle-texture") => Some(Mode::Draw(pm4::draw::Pass::Texture)),
        #[cfg(feature = "iommu")]
        Some("triangle-irq") => Some(Mode::Draw(pm4::draw::Pass::Irq)),
        #[cfg(feature = "iommu")]
        Some("compute") => Some(Mode::Compute),
        #[cfg(feature = "iommu")]
        Some("display") => Some(Mode::Display),
        #[cfg(feature = "iommu")]
        Some("render") => Some(Mode::Render),
        #[cfg(feature = "iommu")]
        Some("desktop") => Some(Mode::Desktop),
        Some("hdmi-ddc") => Some(Mode::HdmiDdc),
        #[cfg(feature = "iommu")]
        Some("hdmi-scanout") => Some(Mode::Hdmi(hdmi::HdmiMode::Scanout)),
        #[cfg(feature = "iommu")]
        Some("hdmi-light") => Some(Mode::Hdmi(hdmi::HdmiMode::Light)),
        #[cfg(feature = "iommu")]
        Some("hdmi-flip") => Some(Mode::Hdmi(hdmi::HdmiMode::Flip)),
        #[cfg(feature = "iommu")]
        Some("hdmi-render") => Some(Mode::Hdmi(hdmi::HdmiMode::Render)),
        #[cfg(feature = "iommu")]
        Some("hdmi-hotplug") => Some(Mode::Hdmi(hdmi::HdmiMode::Hotplug)),
        #[cfg(feature = "iommu")]
        Some("ring") => Some(Mode::Ring),
        #[cfg(feature = "iommu")]
        Some("irq") => Some(Mode::Irq),
        #[cfg(feature = "iommu")]
        Some("copy") => Some(Mode::Copy),
        #[cfg(feature = "iommu")]
        Some("gart") => Some(Mode::Gart),
        Some("ucode") => Some(Mode::Ucode),
        Some("scratch") => Some(Mode::Scratch),
        Some("inventory") => Some(Mode::Inventory),
        Some("post") => Some(Mode::Post),
        _ => None,
    }
}

// Keep successful probe state for the life of the PCI claim.
struct Claim {
    _address: Address,
    _images: [Firmware; 2],
    _window: Option<paging::ReadOnlyMmio>,
    _vbios: Option<vbios::VbiosImage>,
    _atombios: Option<atombios::AtomBios>,
}

static DEVICES: SpinMutex<Vec<Claim>> = SpinMutex::new(Vec::new());

pub fn matches(device: &PciDevice) -> bool {
    active_mode().is_some() && pci::supported(device)
}

fn map_and_copy_ro(base: u64, size: u64) -> Option<Vec<u8>> {
    let len = usize::try_from(size).ok()?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    // SAFETY: caller validated page-aligned, non-system-RAM device aperture.
    let window = unsafe { paging::map_read_only_mmio(PhysAddr(base), size).ok()? };
    for offset in (0..len).step_by(4) {
        let word = window.read32(offset as u64)?;
        out.extend_from_slice(&word.to_le_bytes());
    }
    drop(window);
    Some(out)
}

fn read_smc_rom_aperture(bar5_addr: u64, bar5_size: u64) -> Option<Vec<u8>> {
    // SAFETY: serialized boot probe, verified BAR5, no other aperture active.
    let window = unsafe { paging::map_read_write_mmio(PhysAddr(bar5_addr), bar5_size).ok()? };
    let idx_off = u64::from(registers::smu::SMC_IND_INDEX_11) * 4;
    let data_off = u64::from(registers::smu::SMC_IND_DATA_11) * 4;
    if !window.write32(idx_off, registers::smu::IX_ROM_INDEX)
        || !window.write32(data_off, 0)
        || !window.write32(idx_off, registers::smu::IX_ROM_DATA)
    {
        return None;
    }

    // Read the first 8 bytes to inspect the ROM magic and declared 512-byte length.
    let mut header = [0u8; 8];
    let w0 = window.read32(data_off)?;
    let w1 = window.read32(data_off)?;
    header[0..4].copy_from_slice(&w0.to_le_bytes());
    header[4..8].copy_from_slice(&w1.to_le_bytes());
    if header[0] != 0x55 || header[1] != 0xaa || header[2] == 0 {
        return None;
    }
    let declared = (usize::from(header[2]) * 512).min(vbios::MAX_VBIOS_LEN);
    let mut out = Vec::new();
    out.try_reserve_exact(declared).ok()?;
    out.extend_from_slice(&header);
    let remaining_dwords = (declared - 8).div_ceil(4);
    for _ in 0..remaining_dwords {
        let word = window.read32(data_off)?;
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.truncate(declared);
    drop(window);
    Some(out)
}

struct KernelVbiosBackend<'a> {
    device: &'a PciDevice,
    posted: bool,
    bar5: Option<(u64, u64)>,
}

impl vbios::VbiosBackend for KernelVbiosBackend<'_> {
    fn acpi_vfct(&mut self) -> Option<Vec<u8>> {
        acpi::find_boot_table(b"VFCT")
    }

    fn is_posted(&mut self) -> bool {
        self.posted
    }

    fn read_vram_shadow(&mut self) -> Option<Vec<u8>> {
        let Some(Bar::Memory { address, size, .. }) = self.device.bars[0] else {
            return None;
        };
        let copy_len = size.min(vbios::MAX_VBIOS_LEN as u64);
        map_and_copy_ro(address, copy_len)
    }

    fn read_pci_rom(&mut self) -> Option<Vec<u8>> {
        let cfg = config_space();
        let addr = self.device.address;
        let rom = read_expansion_rom(cfg, addr)?;
        if !vbios::pci_rom_range_valid(rom.address, rom.size) {
            return None;
        }
        let orig = cfg.read32(addr, EXPANSION_ROM_BAR);
        if orig & EXPANSION_ROM_ENABLE == 0 {
            cfg.write32(addr, EXPANSION_ROM_BAR, orig | EXPANSION_ROM_ENABLE);
        }
        let copied = map_and_copy_ro(rom.address, rom.size);
        cfg.write32(addr, EXPANSION_ROM_BAR, orig);
        copied
    }

    fn allow_smc_rom_aperture(&self) -> bool {
        self.bar5.is_some()
    }

    fn read_smc_rom(&mut self) -> Option<Vec<u8>> {
        let (addr, size) = self.bar5?;
        read_smc_rom_aperture(addr, size)
    }
}

/// Audited BAR5 MMIO backend for AtomBIOS command table execution.
pub(super) struct Bar5AtomIo<'a> {
    pub(super) window: &'a paging::ReadWriteMmio,
}

impl Bar5AtomIo<'_> {
    fn rreg32(&self, reg: u32) -> Result<u32, &'static str> {
        let byte_off = u64::from(reg) * 4;
        if byte_off + 4 <= self.window.len() {
            self.window
                .read32(byte_off)
                .ok_or("BAR5 direct read out of range")
        } else {
            if !self.window.write32(0, reg.wrapping_shl(2)) {
                return Err("BAR5 MM_INDEX write failed");
            }
            self.window.read32(4).ok_or("BAR5 MM_DATA read failed")
        }
    }

    fn wreg32(&self, reg: u32, val: u32) -> Result<(), &'static str> {
        let byte_off = u64::from(reg) * 4;
        if byte_off + 4 <= self.window.len() {
            if self.window.write32(byte_off, val) {
                Ok(())
            } else {
                Err("BAR5 direct write out of range")
            }
        } else {
            if !self.window.write32(0, reg.wrapping_shl(2)) {
                return Err("BAR5 MM_INDEX write failed");
            }
            if self.window.write32(4, val) {
                Ok(())
            } else {
                Err("BAR5 MM_DATA write failed")
            }
        }
    }
}

impl atom_exec::AtomIo for Bar5AtomIo<'_> {
    fn reg_read(&mut self, reg: u32) -> Result<u32, &'static str> {
        self.rreg32(reg)
    }

    fn reg_write(&mut self, reg: u32, val: u32) -> Result<(), &'static str> {
        self.wreg32(reg, val)
    }

    fn delay_us(&mut self, micros: u32) {
        tsc::delay_us(u64::from(micros));
    }

    fn delay_ms(&mut self, millis: u32) {
        tsc::delay_us(u64::from(millis).saturating_mul(1000));
    }
}

/// Perform Polaris PCI CONFIG soft reset matching Linux `vi_asic_pci_config_reset`,
/// keeping PCI bus mastering disabled throughout Stage 3.
fn pci_config_reset(
    addr: Address,
    window: &paging::ReadWriteMmio,
) -> Result<(u32, u32), &'static str> {
    let cfg = config_space();
    let scratch3_off = u64::from(registers::bif::BIOS_SCRATCH_3_INDEX) * 4;
    let scratch7_off = u64::from(registers::bif::BIOS_SCRATCH_7_INDEX) * 4;
    let memsize_off = u64::from(registers::bif::CONFIG_MEMSIZE_INDEX) * 4;

    if let Some(s3) = window.read32(scratch3_off) {
        let _ = window.write32(
            scratch3_off,
            s3 | registers::bif::ATOM_S3_ASIC_GUI_ENGINE_HUNG,
        );
    }

    let cmd = cfg.read16(addr, COMMAND);
    if cmd & COMMAND_BUS_MASTER != 0 {
        cfg.write16(addr, COMMAND, cmd & !COMMAND_BUS_MASTER);
    }

    cfg.write32(
        addr,
        registers::bif::PCI_CONFIG_RESET_OFFSET,
        registers::bif::ASIC_RESET_DATA,
    );
    tsc::delay_us(100);

    let mut recovered = false;
    for _ in 0..100_000u32 {
        if window.read32(memsize_off).is_some_and(|v| v != u32::MAX) {
            recovered = true;
            break;
        }
        tsc::delay_us(1);
    }

    if let Some(s3) = window.read32(scratch3_off) {
        let _ = window.write32(
            scratch3_off,
            s3 & !registers::bif::ATOM_S3_ASIC_GUI_ENGINE_HUNG,
        );
    }

    if !recovered {
        return Err("Polaris PCI CONFIG reset timed out");
    }

    let post_reset_s7 = window.read32(scratch7_off).unwrap_or(0);
    let post_reset_mem = window.read32(memsize_off).unwrap_or(0);
    Ok((post_reset_s7, post_reset_mem))
}

fn discover_bar5(
    device: &PciDevice,
    sample_scratch7: bool,
) -> Result<(paging::ReadOnlyMmio, Option<u32>), &'static str> {
    let cfg = config_space();
    let addr = device.address;
    let (address, size) = pci::aperture(device, |offset| cfg.read32(addr, offset))?;
    // SAFETY: serialized boot probe, matching 32-bit non-prefetchable BAR5
    // checked by pci::check. Keep the guard alive through all volatile reads.
    let window = unsafe { paging::map_read_only_mmio(PhysAddr(address), size)? };
    let snapshot = registers::sample(size, |offset| {
        // SAFETY: the register descriptor bounds the aligned DWORD inside BAR5.
        unsafe { core::ptr::read_volatile((window.base().0 + offset) as *const u32) }
    })?;
    let scratch7 = if sample_scratch7 {
        registers::bif::bios_scratch7(size, |offset| {
            // SAFETY: BIOS_SCRATCH_7 index 0x5d0 is bounds-checked inside BAR5.
            unsafe { core::ptr::read_volatile((window.base().0 + offset) as *const u32) }
        })
        .ok()
    } else {
        None
    };
    crate::kinfo!(
        "amdgpu: {} CONFIG_MEMSIZE reports {} MiB VRAM",
        addr,
        snapshot.mib
    );
    report(&snapshot);
    Ok((window, scratch7))
}

// A zero busy bit is a sample, not evidence that firmware is loaded
// or a particular engine is present. Preserve unavailable values as '?'.
fn report(s: &registers::Snapshot) {
    use core::fmt;
    struct Reading<T>(Option<T>);
    impl<T: fmt::Display> fmt::Display for Reading<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match &self.0 {
                Some(v) => v.fmt(f),
                None => f.write_str("?"),
            }
        }
    }
    let bit = |v: Option<bool>| Reading(v.map(u8::from));
    let flag = |word: Option<u32>, mask| bit(word.map(|v| v & mask != 0));
    let [status, status2, status3] = s.srbm;
    crate::kinfo!(
        "amdgpu: BIF fuse revision {}, GMC width {} bits",
        Reading(s.revision),
        Reading(s.width)
    );
    crate::kinfo!(
        "amdgpu: SRBM VMC busy {} MCC busy {} MCD busy {} MCC mask {}",
        flag(status, 1 << 8),
        flag(status, 1 << 11),
        flag(status, 1 << 12),
        Reading(status3.map(|v| v & 0xff))
    );
    crate::kinfo!(
        "amdgpu: GRBM GUI active {} RLC busy {} CP busy {}",
        flag(s.grbm[0], 1 << 31),
        flag(s.grbm[1], 1 << 24),
        bit(s.cp_busy)
    );
    crate::kinfo!(
        "amdgpu: SDMA idle [{},{}] IH ring enabled {} IH busy {}",
        bit(s.sdma_idle[0]),
        bit(s.sdma_idle[1]),
        bit(s.ih_ring),
        flag(status, 1 << 17)
    );
    crate::kinfo!(
        "amdgpu: SRBM UVD busy {} VCE busy [{},{}] SMU request pending {}",
        flag(status, 1 << 19),
        flag(status2, 1 << 7),
        flag(status2, 1 << 14),
        flag(status, 1 << 4)
    );
    let [a, b, c, d, e, f] = s.crtcs.map(bit);
    crate::kinfo!(
        "amdgpu: DCE CRTC master enables [{},{},{},{},{},{}]",
        a,
        b,
        c,
        d,
        e,
        f
    );
}

fn report_atombios(img: &vbios::VbiosImage, atom: &atombios::AtomBios, scratch7: Option<u32>) {
    let posted = scratch7
        .map(|v| v & registers::bif::ATOM_S7_ASIC_INIT_COMPLETE_MASK != 0)
        .unwrap_or(false);
    crate::kinfo!(
        "amdgpu: VBIOS {} bytes from {} (ATOM rev {}.{}, BIOS_SCRATCH_7={:#x}, posted={})",
        img.declared_len,
        img.source,
        atom.rom_header.header.format_rev,
        atom.rom_header.header.content_rev,
        scratch7.unwrap_or(0),
        posted
    );
    crate::kinfo!(
        "amdgpu: ATOM BIOS pn='{}' ver='{}' date='{}' msg='{}'",
        atom.rom_header.vbios_pn,
        atom.rom_header.vbios_version,
        atom.rom_header.vbios_date,
        atom.rom_header.boot_message
    );
    crate::kinfo!(
        "amdgpu: ATOM tables cmd={}/{} data={}/{} iio={}",
        atom.cmd_table.populated,
        atom.cmd_table.entries.len(),
        atom.data_table.populated,
        atom.data_table.entries.len(),
        atom.indirect_io_offset.is_some()
    );
    let fw = &atom.firmware_info;
    crate::kinfo!(
        "amdgpu: FirmwareInfo v{}.{} rev={:#x} sclk={} kHz mclk={} kHz ref={}/{} kHz vddc={} mV",
        fw.header.format_rev,
        fw.header.content_rev,
        fw.firmware_rev,
        fw.default_sclk_10khz * 10,
        fw.default_mclk_10khz * 10,
        u32::from(fw.core_ref_clk_10khz) * 10,
        u32::from(fw.mem_ref_clk_10khz) * 10,
        fw.bootup_vddc_mv
    );
    if let Some(m) = atom.vram_info.modules.first() {
        crate::kinfo!(
            "amdgpu: VRAM_Info v{}.{} modules={} {} {} {} MiB pn='{}'",
            atom.vram_info.header.format_rev,
            atom.vram_info.header.content_rev,
            atom.vram_info.num_modules,
            m.vendor_name(),
            m.memory_type_name(),
            m.total_mib,
            m.part_number
        );
    }
    match &atom.object_header {
        Some(obj) => {
            crate::kinfo!(
                "amdgpu: Object_Header v{}.{} connectors={} encoders={} paths={}",
                obj.header.format_rev,
                obj.header.content_rev,
                obj.connectors,
                obj.encoders,
                obj.display_paths
            );
            if let Ok(route) = atom.resolve_hdmi_route() {
                crate::kinfo!(
                    "amdgpu: HDMI AtomBIOS route conn={:#x} enc={:#x} dig={} phy={} pll={} ddc={} hpd={}",
                    route.conn_object_id,
                    route.encoder_object_id,
                    route.dig_encoder,
                    route.phy_id,
                    route.pll_id,
                    route.ddc_line + 1,
                    route.hpd_sel
                );
            }
        }
        None => crate::kinfo!("amdgpu: Object_Header ?"),
    }
    match atom.powerplay {
        Some(pp) => crate::kinfo!(
            "amdgpu: PowerPlayInfo v{}.{} size={} flags={:#x}",
            pp.header.format_rev,
            pp.header.content_rev,
            pp.table_size,
            pp.flags
        ),
        None => crate::kinfo!("amdgpu: PowerPlayInfo ?"),
    }
    match atom.vram_usage {
        Some(vu) => crate::kinfo!(
            "amdgpu: VRAM_UsageByFirmware v{}.{} fw={} KiB drv={} KiB",
            vu.header.format_rev,
            vu.header.content_rev,
            vu.firmware_kb,
            vu.driver_kb
        ),
        None => crate::kinfo!("amdgpu: VRAM_UsageByFirmware ?"),
    }
    match atom.gfx_info {
        Some(g) => crate::kinfo!(
            "amdgpu: GFX_Info v{}.{} ip={}.{} SE={} SH/SE={} CU/SH={} pipes={}",
            g.header.format_rev,
            g.header.content_rev,
            g.ip_major,
            g.ip_minor,
            g.max_shader_engines,
            g.max_sh_per_se,
            g.max_cu_per_sh,
            g.max_tile_pipes
        ),
        None => crate::kinfo!("amdgpu: GFX_Info ?"),
    }
}

fn sdma(name: &str) -> Result<Firmware, &'static str> {
    let fw = crate::firmware::request(name).map_err(|e| {
        crate::kerror!("amdgpu: {}: {:?}", name, e);
        "SDMA firmware unavailable"
    })?;
    let header = firmware::parse(fw.as_bytes()).inspect_err(|reason| {
        crate::kerror!("amdgpu: {}: {}", name, reason);
    })?;
    crate::kinfo!(
        "amdgpu: {} version {} payload {} bytes at {}",
        name,
        header.version,
        header.size,
        header.offset
    );
    Ok(fw)
}

fn inventory_profile(device: &PciDevice) -> Result<u64, &'static str> {
    let cfg = config_space();
    let addr = device.address;
    if cfg.read32(addr, 0x2c) != 0x50311849 || device.has_capability(1).is_none() {
        return Err("inventory requires ASRock RX 570 with PCI power management");
    }
    let Some(Bar::Memory { address, .. }) = device.bars[0] else {
        return Err("missing VRAM BAR");
    };
    let live = (u64::from(cfg.read32(addr, 0x14)) << 32) | u64::from(cfg.read32(addr, 0x10));
    if live != address | 0xc {
        return Err("unexpected live VRAM BAR");
    }
    Ok(address)
}

fn report_inventory(
    device: &PciDevice,
    ro: &paging::ReadOnlyMmio,
    atom: &atombios::AtomBios,
) -> Result<inventory::Layout, &'static str> {
    let addr = device.address;
    let bar = inventory_profile(device)?;
    // Linux v6.12 asic_reg/{gmc_8_1,oss_3_0,bif_5_0,dce_11_0}_d.h.
    // Direct DWORD reads only. The POST guard has already been dropped.
    let read = |index: u32| {
        ro.read32(u64::from(index) * 4)
            .filter(|v| *v != u32::MAX)
            .ok_or("inventory register unavailable")
    };
    let fb = read(0x809)?;
    let hdp = read(0xb01)?;
    let bif = read(0x1524)?;
    let vga = read(0xca)?;
    crate::kinfo!(
        "amdgpu: {} inventory bar0={:#x} fb={:#x} hdp={:#x} bif={:#x} vga={:#x}",
        addr,
        bar,
        fb,
        hdp,
        bif,
        vga
    );
    if read(registers::bif::CONFIG_MEMSIZE_INDEX)? != 8192 {
        return Err("inventory requires 8192 MiB");
    }
    let usage = atom
        .vram_usage
        .filter(|u| (u.header.format_rev, u.header.content_rev) == (1, 5))
        .ok_or("inventory requires VRAM usage v1.5")?;
    crate::kinfo!(
        "amdgpu: {} inventory atom_kib start={} fw={} drv={}",
        addr,
        usage.start_addr,
        usage.firmware_kb,
        usage.driver_kb
    );
    let layout = inventory::layout(
        fb,
        hdp,
        usage.start_addr,
        usage.firmware_kb,
        usage.driver_kb,
    )?;
    crate::kinfo!(
        "amdgpu: {} inventory gpu={:#x}..{:#x} visible={:#x}..{:#x}",
        addr,
        layout.gpu.start,
        layout.gpu.end,
        layout.visible.start,
        layout.visible.end
    );
    let fw = layout.firmware.as_ref().map_or(0, |r| r.end);
    crate::kinfo!(
        "amdgpu: {} inventory shadow=0..0x10000 driver={:#x}..{:#x} fw_end={:#x} scanout=unverified scratch=blocked",
        addr,
        layout.driver.start,
        layout.driver.end,
        fw
    );
    #[cfg(feature = "iommu")]
    let domain = if crate::arch::x86_64::iommu::translates_device(addr) {
        "translated"
    } else {
        "untranslated"
    };
    #[cfg(not(feature = "iommu"))]
    let domain = "disabled";
    if config_space().read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0 {
        return Err("bus mastering changed during inventory");
    }
    crate::kinfo!(
        "amdgpu: {} inventory domain={} mc=deferred smu=deferred sdma=validated-only bm=0",
        addr,
        domain
    );
    Ok(layout)
}

pub fn probe(device: &PciDevice) -> Result<(), &'static str> {
    let mode = active_mode().ok_or("amdgpu driver disabled")?;
    let addr = device.address;
    let cfg = config_space();
    crate::kinfo!(
        "amdgpu: {} Polaris10 rev {:02x} subsystem {:04x}:{:04x}",
        addr,
        device.revision,
        cfg.read16(addr, 0x2c),
        cfg.read16(addr, 0x2e)
    );
    pci::check(&device.bars)?;
    let images = [
        sdma("amdgpu/polaris10_sdma.bin")?,
        sdma("amdgpu/polaris10_sdma1.bin")?,
    ];
    // Firmware leaves a card that is not its display closed.
    if cfg.read16(addr, COMMAND) & COMMAND_MEMORY == 0 {
        crate::kinfo!("amdgpu: {} turning on PCI memory decoding", addr);
        crate::drivers::pci::enable(
            device,
            crate::drivers::pci::Enable {
                memory: true,
                ..Default::default()
            },
        );
    }

    let mut window = None;
    let mut vbios_img = None;
    let mut atom_parsed = None;

    match mode {
        Mode::Probe => {}
        Mode::Discover => {
            let (ro, _) = discover_bar5(device, false)?;
            window = Some(ro);
        }
        Mode::Vbios => {
            // Sample Stage 2 registers and BIOS_SCRATCH_7 first, then drop the
            // exclusive MMIO window briefly if VBIOS fallback needs BAR0 or PCI ROM.
            let (ro, scratch7) = discover_bar5(device, true)?;
            drop(ro);
            let posted = scratch7
                .map(|v| v & registers::bif::ATOM_S7_ASIC_INIT_COMPLETE_MASK != 0)
                .unwrap_or(false);
            let mut backend = KernelVbiosBackend {
                device,
                posted,
                bar5: None,
            };
            let target = vbios::PciRomIdentity {
                bus: addr.bus,
                device: addr.device,
                function: addr.function,
                vendor: device.vendor,
                device_id: device.device_id,
            };
            let img = vbios::acquire(&mut backend, target)?;
            let atom = atombios::parse(&img.bytes)?;
            report_atombios(&img, &atom, scratch7);
            // Re-establish the read-only BAR5 guard for the life of the claim.
            let (bar5_addr, bar5_size) = pci::aperture(device, |offset| cfg.read32(addr, offset))?;
            // SAFETY: serialized boot probe, verified BAR5, no other aperture active.
            window = Some(unsafe { paging::map_read_only_mmio(PhysAddr(bar5_addr), bar5_size)? });
            vbios_img = Some(img);
            atom_parsed = Some(atom);
        }
        _ => {
            if mode != Mode::Post {
                inventory_profile(device)?;
            }
            let (bar5_addr, bar5_size) = pci::aperture(device, |offset| cfg.read32(addr, offset))?;
            // Read pre-POST BIOS_SCRATCH_7 under ReadOnlyMmio without failing if
            // CONFIG_MEMSIZE is 0 on a cold unposted card.
            let pre_scratch7 = {
                // SAFETY: serialized boot probe, verified BAR5, no other aperture active.
                let ro = unsafe { paging::map_read_only_mmio(PhysAddr(bar5_addr), bar5_size)? };
                ro.read32(u64::from(registers::bif::BIOS_SCRATCH_7_INDEX) * 4)
            };
            let posted = pre_scratch7
                .map(|v| v & registers::bif::ATOM_S7_ASIC_INIT_COMPLETE_MASK != 0)
                .unwrap_or(false);
            let mut backend = KernelVbiosBackend {
                device,
                posted,
                bar5: Some((bar5_addr, bar5_size)),
            };
            let target = vbios::PciRomIdentity {
                bus: addr.bus,
                device: addr.device,
                function: addr.function,
                vendor: device.vendor,
                device_id: device.device_id,
            };
            let img = vbios::acquire(&mut backend, target)?;
            let atom = atombios::parse(&img.bytes)?;
            report_atombios(&img, &atom, pre_scratch7);

            // Construct and validate the AtomBIOS VM before mapping writable MMIO.
            let mut vm = atom_exec::AtomVm::new(&img.bytes, &atom).map_err(|e| {
                crate::kerror!("amdgpu: AtomVM init failed: {:?}", e);
                "AtomBIOS VM initialization failed"
            })?;
            crate::kinfo!(
                "amdgpu: {} AtomVM ready (iio={} methods, scratch={} bytes)",
                addr,
                vm.iio_count(),
                vm.scratch_len_bytes()
            );

            if mode != Mode::Post {
                free_console(device, mode)?;
            }

            // Bounded writable BAR5 window strictly for BACO/PCI reset + ASIC_Init.
            let stats = {
                // SAFETY: serialized boot probe, verified BAR5, no other aperture active.
                let rw = unsafe { paging::map_read_write_mmio(PhysAddr(bar5_addr), bar5_size)? };
                let mut bar5_io = Bar5AtomIo { window: &rw };
                if baco::is_capable(&mut bar5_io)? {
                    let scratch3_off = u64::from(registers::bif::BIOS_SCRATCH_3_INDEX) * 4;
                    let scratch7_off = u64::from(registers::bif::BIOS_SCRATCH_7_INDEX) * 4;
                    let memsize_off = u64::from(registers::bif::CONFIG_MEMSIZE_INDEX) * 4;
                    if let Some(s3) = rw.read32(scratch3_off) {
                        let _ = rw.write32(
                            scratch3_off,
                            s3 | registers::bif::ATOM_S3_ASIC_GUI_ENGINE_HUNG,
                        );
                    }
                    let cmd = cfg.read16(addr, COMMAND);
                    if cmd & COMMAND_BUS_MASTER != 0 {
                        cfg.write16(addr, COMMAND, cmd & !COMMAND_BUS_MASTER);
                    }
                    let baco_res = baco::reset(&mut bar5_io);
                    if let Some(s3) = rw.read32(scratch3_off) {
                        let _ = rw.write32(
                            scratch3_off,
                            s3 & !registers::bif::ATOM_S3_ASIC_GUI_ENGINE_HUNG,
                        );
                    }
                    baco_res?;
                    let reset_s7 = rw.read32(scratch7_off).unwrap_or(0);
                    let reset_mem = rw.read32(memsize_off).unwrap_or(0);
                    crate::kinfo!(
                        "amdgpu: {} BACO reset complete (BIOS_SCRATCH_7={:#x}, CONFIG_MEMSIZE={:#x})",
                        addr,
                        reset_s7,
                        reset_mem
                    );
                } else {
                    if mode != Mode::Post {
                        return Err("inventory requires BACO");
                    }
                    let (reset_s7, reset_mem) = pci_config_reset(addr, &rw)?;
                    crate::kinfo!(
                        "amdgpu: {} PCI CONFIG reset complete (BIOS_SCRATCH_7={:#x}, CONFIG_MEMSIZE={:#x})",
                        addr,
                        reset_s7,
                        reset_mem
                    );
                }
                let res = vm.execute_asic_init(&mut bar5_io);
                match res {
                    Ok(stats) => stats,
                    Err(e) => {
                        let s = vm.stats();
                        crate::kerror!(
                            "amdgpu: {} ASIC_Init failed: {:?} (tables={}, ops={}, reads={}, writes={})",
                            addr,
                            e,
                            s.tables_called,
                            s.opcodes_executed,
                            s.reg_reads,
                            s.reg_writes
                        );
                        return Err("AtomBIOS ASIC_Init execution failed");
                    }
                }
            };

            // Verify post-POST hardware state under ReadOnlyMmio and keep RO guard.
            let (mut ro, post_scratch7) = discover_bar5(device, true)?;
            let post_s7 = post_scratch7.unwrap_or(0);
            if post_s7 & registers::bif::ATOM_S7_ASIC_INIT_COMPLETE_MASK == 0 {
                return Err("ASIC_Init did not set BIOS_SCRATCH_7 complete bit");
            }
            let bm = u8::from(cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0);
            if bm != 0 {
                return Err("PCI bus master unexpectedly enabled after POST");
            }
            let total_delay_us = stats
                .delays_us
                .saturating_add(stats.delays_ms.saturating_mul(1000));
            crate::kinfo!(
                "amdgpu: {} ASIC_Init POST complete (tables={}, depth={}, ops={}, reads={}, writes={}, iio={}/{}, delay={}us, BIOS_SCRATCH_7={:#x}, bm={})",
                addr,
                stats.tables_called,
                stats.max_depth,
                stats.opcodes_executed,
                stats.reg_reads,
                stats.reg_writes,
                stats.iio_reads,
                stats.iio_writes,
                total_delay_us,
                post_s7,
                bm
            );
            if mode != Mode::Post {
                let layout = report_inventory(device, &ro, &atom)?;
                if mode != Mode::Inventory {
                    drop(ro);
                    scratch::run(device, &layout)?;
                    if mode == Mode::HdmiDdc {
                        hdmi::run_ddc_only(device, &atom)?;
                    } else if mode.loads_firmware() {
                        #[cfg(feature = "iommu")]
                        if mode == Mode::Display {
                            let _ = smu::run(device, &layout)?;
                            display::register(device, layout, img.bytes, atom)?;
                            DEVICES.lock().push(Claim {
                                _address: addr,
                                _images: images,
                                _window: None,
                                _vbios: None,
                                _atombios: None,
                            });
                            return Ok(());
                        }
                        #[cfg(feature = "iommu")]
                        if mode == Mode::Render {
                            let fw = smu::run(device, &layout)?;
                            render_dev::register(device, layout, atom, fw)?;
                            DEVICES.lock().push(Claim {
                                _address: addr,
                                _images: images,
                                _window: None,
                                _vbios: None,
                                _atombios: None,
                            });
                            return Ok(());
                        }
                        #[cfg(feature = "iommu")]
                        if mode == Mode::Desktop {
                            let fw = smu::run(device, &layout)?;
                            render_dev::register_desktop(device, layout, img.bytes, atom, fw)?;
                            DEVICES.lock().push(Claim {
                                _address: addr,
                                _images: images,
                                _window: None,
                                _vbios: None,
                                _atombios: None,
                            });
                            return Ok(());
                        }
                        let mut recovery = atom_exec::AtomVm::new(&img.bytes, &atom)
                            .map_err(|_| "cannot prepare recovery POST")?;
                        let result = smu::run(device, &layout).map(|_| ());
                        #[cfg(feature = "iommu")]
                        let result = result.and_then(|()| {
                            if mode == Mode::Ucode {
                                Ok(())
                            } else {
                                gart::run(device, &layout, &img.bytes, &atom, mode)
                            }
                        });
                        if let Err(reason) = result {
                            crate::kerror!("amdgpu: firmware diagnostic failed: {}", reason);
                        }
                        if cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0 {
                            return Err("refusing reset with DMA enabled");
                        }
                        // SAFETY: both temporary mappings have been released.
                        let rw =
                            unsafe { paging::map_read_write_mmio(PhysAddr(bar5_addr), bar5_size)? };
                        let mut io = Bar5AtomIo { window: &rw };
                        baco::reset(&mut io)?;
                        recovery
                            .execute_asic_init(&mut io)
                            .map_err(|_| "recovery POST failed")?;
                        let scratch = rw
                            .read32(u64::from(registers::bif::BIOS_SCRATCH_7_INDEX) * 4)
                            .filter(|v| *v != u32::MAX)
                            .ok_or("recovery scratch unavailable")?;
                        if scratch & registers::bif::ATOM_S7_ASIC_INIT_COMPLETE_MASK == 0
                            || cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0
                        {
                            return Err("recovery POST not verified");
                        }
                        crate::kinfo!("amdgpu: {} recovery BACO POST verified bm=0", addr);
                        result?;
                    }
                    // SAFETY: both temporary guards have been released.
                    ro = unsafe { paging::map_read_only_mmio(PhysAddr(bar5_addr), bar5_size)? };
                }
            }
            window = Some(ro);
            vbios_img = Some(img);
            atom_parsed = Some(atom);
        }
    }

    DEVICES.lock().push(Claim {
        _address: addr,
        _images: images,
        _window: window,
        _vbios: vbios_img,
        _atombios: atom_parsed,
    });
    if mode.loads_firmware() {
        crate::kinfo!("amdgpu: {} discovery complete (firmware test reset)", addr);
    } else {
        crate::kinfo!("amdgpu: {} discovery complete (no firmware upload)", addr);
    }
    Ok(())
}
