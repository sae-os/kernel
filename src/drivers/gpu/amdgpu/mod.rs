//! Discovery only. Do not enable bus mastering, map registers or submit work.
mod firmware;
mod pci;
use crate::drivers::pci::{config::ConfigSpace, config_space, device::PciDevice};
use crate::{firmware::Firmware, sync::SpinMutex};
use alloc::vec::Vec;

// Keep successful probe state for the life of the PCI claim.
static DEVICES: SpinMutex<Vec<(crate::drivers::pci::config::Address, [Firmware; 2])>> =
    SpinMutex::new(Vec::new());

pub fn matches(device: &PciDevice) -> bool {
    crate::cmdline::params().get("saeos.amdgpu") == Some("probe") && pci::supported(device)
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
    DEVICES.lock().push((addr, images));
    crate::kinfo!("amdgpu: {} discovery complete (no firmware upload)", addr);
    Ok(())
}
