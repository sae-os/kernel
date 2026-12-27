//! Discovery only. Do not enable bus mastering, write registers or submit work.
mod firmware;
mod pci;
mod registers;
use crate::drivers::pci::device::Bar;
use crate::drivers::pci::{config::ConfigSpace, config_space, device::PciDevice};
use crate::mm::{PhysAddr, paging};
use crate::{firmware::Firmware, sync::SpinMutex};
use alloc::vec::Vec;

// Keep successful probe state for the life of the PCI claim.
struct Claim {
    _address: crate::drivers::pci::config::Address,
    _images: [Firmware; 2],
    _window: Option<paging::ReadOnlyMmio>,
}

static DEVICES: SpinMutex<Vec<Claim>> = SpinMutex::new(Vec::new());

pub fn matches(device: &PciDevice) -> bool {
    matches!(
        crate::cmdline::params().get("saeos.amdgpu"),
        Some("probe" | "discover")
    ) && pci::supported(device)
}

fn discover(device: &PciDevice) -> Result<paging::ReadOnlyMmio, &'static str> {
    let cfg = config_space();
    let addr = device.address;
    let Some(Bar::Memory { address, size, .. }) = device.bars[5] else {
        return Err("missing register BAR");
    };
    let command = cfg.read16(addr, 4);
    if command == u16::MAX || command & 2 == 0 {
        return Err("PCI memory decoding unavailable");
    }
    if cfg.read32(addr, 0) != 0x67df1002 || u64::from(cfg.read32(addr, 0x24) & !15) != address {
        return Err("PCI identity or BAR5 changed");
    }
    // SAFETY: serialized boot probe, matching 32-bit non-prefetchable BAR5
    // checked by pci::check. Keep the guard alive through all volatile reads.
    let window = unsafe { paging::map_read_only_mmio(PhysAddr(address), size)? };
    let mib = registers::bif::vram_mib(size, |offset| {
        // SAFETY: the register descriptor bounds the aligned DWORD inside BAR5.
        unsafe { core::ptr::read_volatile((window.base().0 + offset) as *const u32) }
    })?;
    crate::kinfo!("amdgpu: {} CONFIG_MEMSIZE reports {} MiB VRAM", addr, mib);
    Ok(window)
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
    let window = if crate::cmdline::params().get("saeos.amdgpu") == Some("discover") {
        Some(discover(device)?)
    } else {
        None
    };
    DEVICES.lock().push(Claim {
        _address: addr,
        _images: images,
        _window: window,
    });
    crate::kinfo!("amdgpu: {} discovery complete (no firmware upload)", addr);
    Ok(())
}
