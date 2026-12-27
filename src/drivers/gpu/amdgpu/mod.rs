//! Polaris10 AMDGPU bring-up driver.
//!
//! Modes gated by `saeos.amdgpu=`:
//! - `probe`    (Stage 1): PCI identity + SDMA firmware validation.
//! - `discover` (Stage 2): Stage 1 + 19-register read-only BAR5 snapshot.
//! - `vbios`    (Stage 3 RO): Stage 2 + VBIOS acquisition + AtomBIOS parsing.
mod atombios;
mod firmware;
mod pci;
mod registers;
mod vbios;
use crate::arch::x86_64::acpi;
use crate::drivers::pci::{
    config::{Address, ConfigSpace, EXPANSION_ROM_BAR, EXPANSION_ROM_ENABLE},
    config_space,
    device::{Bar, PciDevice, read_expansion_rom},
};
use crate::mm::{PhysAddr, paging};
use crate::{firmware::Firmware, sync::SpinMutex};
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Probe,
    Discover,
    Vbios,
}

fn active_mode() -> Option<Mode> {
    match crate::cmdline::params().get("saeos.amdgpu") {
        Some("probe") => Some(Mode::Probe),
        Some("discover") => Some(Mode::Discover),
        Some("vbios") => Some(Mode::Vbios),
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

struct ReadOnlyVbiosBackend<'a> {
    device: &'a PciDevice,
    posted: bool,
}

impl vbios::VbiosBackend for ReadOnlyVbiosBackend<'_> {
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
        false
    }

    fn read_smc_rom(&mut self) -> Option<Vec<u8>> {
        None
    }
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
    match atom.object_header {
        Some(obj) => crate::kinfo!(
            "amdgpu: Object_Header v{}.{} connectors={} encoders={} paths={}",
            obj.header.format_rev,
            obj.header.content_rev,
            obj.connectors,
            obj.encoders,
            obj.display_paths
        ),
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
            let mut backend = ReadOnlyVbiosBackend { device, posted };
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
    }

    DEVICES.lock().push(Claim {
        _address: addr,
        _images: images,
        _window: window,
        _vbios: vbios_img,
        _atombios: atom_parsed,
    });
    crate::kinfo!("amdgpu: {} discovery complete (no firmware upload)", addr);
    Ok(())
}
