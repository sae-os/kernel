//! Discovery only. Do not enable bus mastering, write registers or submit work.
mod firmware;
mod pci;
mod registers;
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
    let (address, size) = pci::aperture(device, |offset| cfg.read32(addr, offset))?;
    // SAFETY: serialized boot probe, matching 32-bit non-prefetchable BAR5
    // checked by pci::check. Keep the guard alive through all volatile reads.
    let window = unsafe { paging::map_read_only_mmio(PhysAddr(address), size)? };
    let snapshot = registers::sample(size, |offset| {
        // SAFETY: the register descriptor bounds the aligned DWORD inside BAR5.
        unsafe { core::ptr::read_volatile((window.base().0 + offset) as *const u32) }
    })?;
    crate::kinfo!(
        "amdgpu: {} CONFIG_MEMSIZE reports {} MiB VRAM",
        addr,
        snapshot.mib
    );
    report(&snapshot);
    Ok(window)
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
