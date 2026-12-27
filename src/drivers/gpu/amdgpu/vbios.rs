//! Polaris VBIOS acquisition and ROM container validation.
//!
//! Acquisition follows Linux `amdgpu_get_bios()` ordering adapted for SaeOS:
//! 1. ACPI `VFCT` table (zero hardware writes; primary path under OVMF/QEMU).
//! 2. VRAM BAR0+0 shadow copy (only when the card is already POSTed).
//! 3. PCI Expansion ROM BAR (`0x30`) temporary read-only decode.
//! 4. GPU SMC ROM aperture (`mmSMC_IND_INDEX_11` / `mmSMC_IND_DATA_11`),
//!    permitted only when writable MMIO is explicitly active.

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;

/// Maximum accepted VBIOS ROM length (256 KiB).
pub const MAX_VBIOS_LEN: usize = 256 * 1024;
/// Minimum accepted VBIOS ROM length (one 512-byte ROM block).
pub const MIN_VBIOS_LEN: usize = 512;
/// `sizeof(UEFI_ACPI_VFCT)` in Linux `atombios.h`.
const VFCT_HEADER_LEN: usize = 76;
/// `sizeof(VFCT_IMAGE_HEADER)` in Linux `atombios.h`.
const VFCT_IMAGE_HEADER_LEN: usize = 28;
/// Minimum valid PCI Data Structure (`PCIR`) length.
const PCIR_MIN_LEN: usize = 24;
/// Minimum ROM prefix needed to read the AtomBIOS header pointer at `0x48`.
const ROM_HEADER_MIN_LEN: usize = 0x4a;

/// Origin of a validated VBIOS image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VbiosSource {
    AcpiVfct,
    VramShadow,
    PciExpansionRom,
    SmcRomAperture,
}

impl fmt::Display for VbiosSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AcpiVfct => "ACPI VFCT",
            Self::VramShadow => "VRAM BAR0 shadow",
            Self::PciExpansionRom => "PCI Expansion ROM",
            Self::SmcRomAperture => "SMC ROM aperture",
        })
    }
}

/// Target PCI function identity for matching VFCT entries and `PCIR` headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciRomIdentity {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub vendor: u16,
    pub device_id: u16,
}

/// Validated VBIOS ROM image ready for AtomBIOS table parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VbiosImage {
    pub source: VbiosSource,
    pub bytes: Vec<u8>,
    pub declared_len: usize,
    pub pci_data_offset: usize,
    pub atom_header_offset: usize,
}

/// Hardware/firmware callbacks for the ordered VBIOS acquisition chain.
pub trait VbiosBackend {
    /// Return the raw ACPI `VFCT` table bytes, if present.
    fn acpi_vfct(&mut self) -> Option<Vec<u8>>;
    /// Return whether the GPU is already POSTed so VRAM BAR0+0 may hold a shadow copy.
    fn is_posted(&mut self) -> bool;
    /// Read up to `MAX_VBIOS_LEN` bytes from VRAM BAR0+0 (called only if `is_posted()`).
    fn read_vram_shadow(&mut self) -> Option<Vec<u8>>;
    /// Read the PCI Expansion ROM BAR (`0x30`) image, restoring decode state afterward.
    fn read_pci_rom(&mut self) -> Option<Vec<u8>>;
    /// Whether GPU MMIO writes are allowed for the SMC ROM aperture fallback.
    fn allow_smc_rom_aperture(&self) -> bool;
    /// Read the VBIOS image via `mmSMC_IND_INDEX_11` / `mmSMC_IND_DATA_11` (`ixROM_INDEX`/`ixROM_DATA`).
    fn read_smc_rom(&mut self) -> Option<Vec<u8>>;
}

fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let slice = buf.get(offset..end)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Check that a byte slice `[offset..offset + len]` fits within `total`.
pub fn checked_span(offset: usize, len: usize, total: usize) -> Option<core::ops::Range<usize>> {
    let end = offset.checked_add(len)?;
    (end <= total).then_some(offset..end)
}

/// Check whether a PCI Expansion ROM physical address and size are safe to map.
/// Rejects unprogrammed (`0`), misaligned, oversized, or x86 system-MMIO (`>= 0xfec0_0000`) ranges.
pub fn pci_rom_range_valid(address: u64, size: u64) -> bool {
    if address == 0 || size < 4096 || size > MAX_VBIOS_LEN as u64 || !size.is_power_of_two() {
        return false;
    }
    if !address.is_multiple_of(size) || !address.is_multiple_of(4096) {
        return false;
    }
    let Some(end) = address.checked_add(size) else {
        return false;
    };
    // Stay below IOAPIC/HPET/LAPIC/firmware flash region (0xfec0_0000..0x1_0000_0000).
    end <= 0xfec0_0000
}

/// Extract a matching VBIOS image from an ACPI `VFCT` table.
pub fn extract_vfct(table: &[u8], target: PciRomIdentity) -> Result<Vec<u8>, &'static str> {
    if table.len() < VFCT_HEADER_LEN || &table[0..4] != b"VFCT" {
        return Err("invalid ACPI VFCT header");
    }
    let declared = read_u32_le(table, 4).ok_or("truncated VFCT length")? as usize;
    if declared < VFCT_HEADER_LEN || declared > table.len() {
        return Err("VFCT length exceeds table buffer");
    }
    let table = &table[..declared];
    let mut offset = read_u32_le(table, 0x34).ok_or("missing VFCT image offset")? as usize;
    if offset < VFCT_HEADER_LEN || offset >= table.len() {
        return Err("invalid VFCT VBIOSImageOffset");
    }

    while offset < table.len() {
        let hdr_span = checked_span(offset, VFCT_IMAGE_HEADER_LEN, table.len())
            .ok_or("truncated VFCT image header")?;
        let bus = read_u32_le(table, hdr_span.start).ok_or("VFCT bus")?;
        let dev = read_u32_le(table, hdr_span.start + 4).ok_or("VFCT device")?;
        let func = read_u32_le(table, hdr_span.start + 8).ok_or("VFCT function")?;
        let vid = read_u16_le(table, hdr_span.start + 12).ok_or("VFCT vendor")?;
        let did = read_u16_le(table, hdr_span.start + 14).ok_or("VFCT device_id")?;
        let img_len = read_u32_le(table, hdr_span.start + 24).ok_or("VFCT image length")? as usize;

        let img_span = checked_span(hdr_span.end, img_len, table.len())
            .ok_or("truncated VFCT image payload")?;

        if img_len != 0
            && bus == u32::from(target.bus)
            && dev == u32::from(target.device)
            && func == u32::from(target.function)
            && vid == target.vendor
            && did == target.device_id
        {
            return Ok(table[img_span].to_vec());
        }
        offset = img_span.end;
    }

    Err("no matching GPU image in ACPI VFCT")
}

/// Validate a raw VBIOS ROM container: `0x55 0xaa` magic, declared 512-byte length,
/// byte checksum, `PCIR` vendor/device match, and `ATOM` header signature.
pub fn validate_rom(
    source: VbiosSource,
    mut raw: Vec<u8>,
    expected_vendor: u16,
    expected_device: u16,
) -> Result<VbiosImage, &'static str> {
    if raw.len() < ROM_HEADER_MIN_LEN {
        return Err("VBIOS image shorter than ROM header");
    }
    if raw[0] != 0x55 || raw[1] != 0xaa {
        return Err("invalid VBIOS option ROM signature");
    }
    let declared_len = usize::from(raw[2]) * 512;
    if !(MIN_VBIOS_LEN..=MAX_VBIOS_LEN).contains(&declared_len) || declared_len > raw.len() {
        return Err("invalid VBIOS declared ROM length");
    }
    raw.truncate(declared_len);

    let checksum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    if checksum != 0 {
        return Err("VBIOS ROM checksum mismatch");
    }

    let pci_data_offset = usize::from(read_u16_le(&raw, 0x18).ok_or("missing PCIR offset")?);
    let pcir_span = checked_span(pci_data_offset, PCIR_MIN_LEN, declared_len)
        .ok_or("PCIR structure outside VBIOS")?;
    if &raw[pcir_span.start..pcir_span.start + 4] != b"PCIR" {
        return Err("invalid PCIR signature");
    }
    let pcir_vendor = read_u16_le(&raw, pcir_span.start + 4).ok_or("PCIR vendor")?;
    let pcir_device = read_u16_le(&raw, pcir_span.start + 6).ok_or("PCIR device")?;
    let pcir_len = usize::from(read_u16_le(&raw, pcir_span.start + 10).ok_or("PCIR length")?);
    if pcir_len < PCIR_MIN_LEN || checked_span(pci_data_offset, pcir_len, declared_len).is_none() {
        return Err("invalid PCIR structure length");
    }
    if pcir_vendor != expected_vendor || pcir_device != expected_device {
        return Err("PCIR vendor/device does not match Polaris10");
    }

    let atom_header_offset =
        usize::from(read_u16_le(&raw, 0x48).ok_or("missing AtomBIOS header offset")?);
    let atom_sig_span = checked_span(atom_header_offset + 4, 4, declared_len)
        .ok_or("AtomBIOS header outside VBIOS")?;
    if atom_header_offset == 0 || &raw[atom_sig_span] != b"ATOM" {
        return Err("missing ATOM signature in VBIOS");
    }

    Ok(VbiosImage {
        source,
        bytes: raw,
        declared_len,
        pci_data_offset,
        atom_header_offset,
    })
}

/// Acquire and validate a VBIOS image using the ordered fallback chain.
pub fn acquire(
    backend: &mut dyn VbiosBackend,
    target: PciRomIdentity,
) -> Result<VbiosImage, &'static str> {
    if let Some(vfct) = backend.acpi_vfct()
        && let Ok(raw) = extract_vfct(&vfct, target)
        && let Ok(image) = validate_rom(VbiosSource::AcpiVfct, raw, target.vendor, target.device_id)
    {
        return Ok(image);
    }

    if backend.is_posted()
        && let Some(raw) = backend.read_vram_shadow()
        && let Ok(image) = validate_rom(
            VbiosSource::VramShadow,
            raw,
            target.vendor,
            target.device_id,
        )
    {
        return Ok(image);
    }

    if let Some(raw) = backend.read_pci_rom()
        && let Ok(image) = validate_rom(
            VbiosSource::PciExpansionRom,
            raw,
            target.vendor,
            target.device_id,
        )
    {
        return Ok(image);
    }

    if backend.allow_smc_rom_aperture()
        && let Some(raw) = backend.read_smc_rom()
        && let Ok(image) = validate_rom(
            VbiosSource::SmcRomAperture,
            raw,
            target.vendor,
            target.device_id,
        )
    {
        return Ok(image);
    }

    Err("no valid Polaris VBIOS found across VFCT, VRAM, PCI ROM, or ROM aperture")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rom(vendor: u16, device: u16) -> Vec<u8> {
        let mut rom = vec![0u8; 1024];
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[2] = 2; // 1024 bytes
        rom[0x18..0x1a].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[0x48..0x4a].copy_from_slice(&0x0140u16.to_le_bytes());
        rom[0x100..0x104].copy_from_slice(b"PCIR");
        rom[0x104..0x106].copy_from_slice(&vendor.to_le_bytes());
        rom[0x106..0x108].copy_from_slice(&device.to_le_bytes());
        rom[0x10a..0x10c].copy_from_slice(&24u16.to_le_bytes());
        rom[0x140..0x142].copy_from_slice(&36u16.to_le_bytes());
        rom[0x142] = 1;
        rom[0x143] = 1;
        rom[0x144..0x148].copy_from_slice(b"ATOM");
        let sum = rom.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        rom[1023] = sum.wrapping_neg();
        rom
    }

    fn wrap_vfct(target: PciRomIdentity, payload: &[u8]) -> Vec<u8> {
        let total = VFCT_HEADER_LEN + VFCT_IMAGE_HEADER_LEN + payload.len();
        let mut t = vec![0u8; total];
        t[0..4].copy_from_slice(b"VFCT");
        t[4..8].copy_from_slice(&(total as u32).to_le_bytes());
        t[0x34..0x38].copy_from_slice(&(VFCT_HEADER_LEN as u32).to_le_bytes());
        let h = VFCT_HEADER_LEN;
        t[h..h + 4].copy_from_slice(&u32::from(target.bus).to_le_bytes());
        t[h + 4..h + 8].copy_from_slice(&u32::from(target.device).to_le_bytes());
        t[h + 8..h + 12].copy_from_slice(&u32::from(target.function).to_le_bytes());
        t[h + 12..h + 14].copy_from_slice(&target.vendor.to_le_bytes());
        t[h + 14..h + 16].copy_from_slice(&target.device_id.to_le_bytes());
        t[h + 24..h + 28].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        t[h + VFCT_IMAGE_HEADER_LEN..].copy_from_slice(payload);
        t
    }

    struct MockBackend {
        vfct: Option<Vec<u8>>,
        posted: bool,
        vram: Option<Vec<u8>>,
        pci_rom: Option<Vec<u8>>,
        allow_smc: bool,
        smc_rom: Option<Vec<u8>>,
        smc_called: bool,
        vram_called: bool,
    }

    impl VbiosBackend for MockBackend {
        fn acpi_vfct(&mut self) -> Option<Vec<u8>> {
            self.vfct.clone()
        }
        fn is_posted(&mut self) -> bool {
            self.posted
        }
        fn read_vram_shadow(&mut self) -> Option<Vec<u8>> {
            self.vram_called = true;
            self.vram.clone()
        }
        fn read_pci_rom(&mut self) -> Option<Vec<u8>> {
            self.pci_rom.clone()
        }
        fn allow_smc_rom_aperture(&self) -> bool {
            self.allow_smc
        }
        fn read_smc_rom(&mut self) -> Option<Vec<u8>> {
            self.smc_called = true;
            self.smc_rom.clone()
        }
    }

    #[test]
    fn vfct_extraction_and_validation() {
        let id = PciRomIdentity {
            bus: 1,
            device: 0,
            function: 0,
            vendor: 0x1002,
            device_id: 0x67df,
        };
        let rom = synthetic_rom(0x1002, 0x67df);
        let vfct = wrap_vfct(id, &rom);
        let extracted = extract_vfct(&vfct, id).unwrap();
        assert_eq!(extracted, rom);
        let img = validate_rom(VbiosSource::AcpiVfct, extracted, 0x1002, 0x67df).unwrap();
        assert_eq!(img.declared_len, 1024);
        assert_eq!(img.pci_data_offset, 0x100);
        assert_eq!(img.atom_header_offset, 0x140);
    }

    #[test]
    fn rom_rejects_bad_checksum_magic_and_pcir() {
        let mut bad_sum = synthetic_rom(0x1002, 0x67df);
        bad_sum[100] ^= 1;
        assert!(validate_rom(VbiosSource::AcpiVfct, bad_sum, 0x1002, 0x67df).is_err());

        let mut bad_magic = synthetic_rom(0x1002, 0x67df);
        bad_magic[0] = 0;
        assert!(validate_rom(VbiosSource::AcpiVfct, bad_magic, 0x1002, 0x67df).is_err());

        let wrong_id = synthetic_rom(0x1002, 0x67ef);
        assert!(validate_rom(VbiosSource::AcpiVfct, wrong_id, 0x1002, 0x67df).is_err());

        assert!(!pci_rom_range_valid(0, 128 << 10));
        assert!(!pci_rom_range_valid(0xfffe_0000, 128 << 10));
        assert!(pci_rom_range_valid(0x8126_0000, 128 << 10));
    }

    #[test]
    fn fallback_chain_respects_order_and_guards() {
        let id = PciRomIdentity {
            bus: 1,
            device: 0,
            function: 0,
            vendor: 0x1002,
            device_id: 0x67df,
        };
        let rom = synthetic_rom(0x1002, 0x67df);

        // Unposted card must skip VRAM shadow and refuse SMC aperture when disallowed.
        let mut b = MockBackend {
            vfct: None,
            posted: false,
            vram: Some(rom.clone()),
            pci_rom: None,
            allow_smc: false,
            smc_rom: Some(rom.clone()),
            smc_called: false,
            vram_called: false,
        };
        assert!(acquire(&mut b, id).is_err());
        assert!(!b.vram_called);
        assert!(!b.smc_called);

        // Allowing SMC aperture in post mode reaches fallback 4.
        b.allow_smc = true;
        let img = acquire(&mut b, id).unwrap();
        assert_eq!(img.source, VbiosSource::SmcRomAperture);
        assert!(b.smc_called);

        // PCI ROM takes precedence over SMC aperture.
        b.pci_rom = Some(rom.clone());
        let img = acquire(&mut b, id).unwrap();
        assert_eq!(img.source, VbiosSource::PciExpansionRom);

        // VRAM shadow is used when posted and VFCT is absent.
        b.posted = true;
        let img = acquire(&mut b, id).unwrap();
        assert_eq!(img.source, VbiosSource::VramShadow);

        // VFCT takes top precedence.
        b.vfct = Some(wrap_vfct(id, &rom));
        let img = acquire(&mut b, id).unwrap();
        assert_eq!(img.source, VbiosSource::AcpiVfct);
    }
}
