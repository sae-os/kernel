//! Pure-Rust, unaligned-safe Polaris10 AtomBIOS table parser.
//!
//! Mandatory core structures (`AtomRomHeader`, `MasterCommandTable`,
//! `MasterDataTable`, `FirmwareInfo`, `VRAM_Info`) fail parsing on corruption
//! or truncation. Optional secondary tables (`Object_Header`, `PowerPlayInfo`,
//! `VRAM_UsageByFirmware`, `GFX_Info`) degrade to `None` on unknown revisions.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

/// MasterDataTable indices matching Linux `ATOM_MASTER_LIST_OF_DATA_TABLES`.
pub const DATA_FIRMWARE_INFO: usize = 4;
pub const DATA_VRAM_USAGE_BY_FIRMWARE: usize = 11;
pub const DATA_GFX_INFO: usize = 14;
pub const DATA_POWERPLAY_INFO: usize = 15;
pub const DATA_OBJECT_HEADER: usize = 22;
pub const DATA_INDIRECT_IO_ACCESS: usize = 23;
pub const DATA_VRAM_INFO: usize = 28;

/// MasterCommandTable index for `ASIC_Init`.
pub const CMD_ASIC_INIT: usize = 0;

/// Common 4-byte AtomBIOS table header (`ATOM_COMMON_TABLE_HEADER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommonHeader {
    pub size: u16,
    pub format_rev: u8,
    pub content_rev: u8,
}

/// Validated master table directory (command or data table offsets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MasterTable {
    pub offset: usize,
    pub header: CommonHeader,
    pub entries: Vec<u16>,
    pub populated: usize,
}

impl MasterTable {
    pub fn slot(&self, index: usize) -> Option<usize> {
        let off = *self.entries.get(index)?;
        (off != 0).then_some(usize::from(off))
    }

    pub fn table_slice<'a>(&self, rom: &'a [u8], index: usize) -> Option<(CommonHeader, &'a [u8])> {
        let offset = self.slot(index)?;
        let header = parse_common_header(rom, offset)?;
        let end = offset.checked_add(usize::from(header.size))?;
        let slice = rom.get(offset..end)?;
        Some((header, slice))
    }
}

/// Parsed `ATOM_ROM_HEADER` and metadata strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomRomHeader {
    pub offset: usize,
    pub header: CommonHeader,
    pub subsystem_vendor: u16,
    pub subsystem_device: u16,
    pub boot_message_offset: usize,
    pub cmd_table_offset: usize,
    pub data_table_offset: usize,
    pub boot_message: String,
    pub vbios_pn: String,
    pub vbios_version: String,
    pub vbios_date: String,
}

/// Mandatory `FirmwareInfo` (`ATOM_FIRMWARE_INFO_V2_2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirmwareInfo {
    pub header: CommonHeader,
    pub firmware_rev: u32,
    /// Default engine clock in 10 kHz units (e.g. `30000` = 300 MHz).
    pub default_sclk_10khz: u32,
    /// Default memory clock in 10 kHz units (e.g. `40000` = 400 MHz).
    pub default_mclk_10khz: u32,
    pub bootup_vddc_mv: u16,
    pub bootup_vddci_mv: u16,
    pub bootup_mvddc_mv: u16,
    pub firmware_capability: u16,
    pub core_ref_clk_10khz: u16,
    pub mem_ref_clk_10khz: u16,
}

/// One decoded `ATOM_VRAM_MODULE_V8` record from `VRAM_Info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramModule {
    pub memory_type: u8,
    pub vendor_id: u8,
    pub channels: u8,
    pub channel_width: u8,
    pub total_mib: u16,
    pub part_number: String,
}

impl VramModule {
    pub fn memory_type_name(&self) -> &'static str {
        match self.memory_type >> 4 {
            1 => "DDR1",
            2 => "DDR2",
            3 => "DDR3",
            4 => "DDR4",
            5 => "GDDR5",
            6 => "HBM",
            _ => "unknown",
        }
    }

    pub fn vendor_name(&self) -> &'static str {
        match self.vendor_id & 0x0f {
            0x1 => "Samsung",
            0x2 => "Infineon",
            0x3 => "Elpida",
            0x4 => "Etron",
            0x5 => "Nanya",
            0x6 => "SK Hynix",
            0x7 => "Mosel",
            0x8 => "Winbond",
            0x9 => "ESMT",
            0xf => "Micron",
            _ => "unknown",
        }
    }
}

/// Mandatory `VRAM_Info` (`ATOM_VRAM_INFO_HEADER_V2_2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramInfo {
    pub header: CommonHeader,
    pub num_modules: u8,
    pub module_ver: u8,
    pub patch_tbl_ver: u8,
    pub mc_phy_tile_num: u8,
    pub modules: Vec<VramModule>,
}

/// Optional `Object_Header` (`ATOM_OBJECT_HEADER` / `_V3`) summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectHeaderInfo {
    pub header: CommonHeader,
    pub device_support: u16,
    pub connectors: u8,
    pub encoders: u8,
    pub display_paths: u8,
}

/// Optional `PowerPlayInfo` header summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerPlaySummary {
    pub header: CommonHeader,
    pub table_size: u16,
    pub flags: u16,
}

/// Optional `VRAM_UsageByFirmware` (`V1_5` or legacy) summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramUsageInfo {
    pub header: CommonHeader,
    pub start_addr: u32,
    pub firmware_kb: u16,
    pub driver_kb: u16,
}

/// Optional `GFX_Info` (`ATOM_GFX_INFO_V2_1` / `_V2_3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GfxInfo {
    pub header: CommonHeader,
    pub ip_major: u8,
    pub ip_minor: u8,
    pub max_shader_engines: u8,
    pub max_tile_pipes: u8,
    pub max_cu_per_sh: u8,
    pub max_sh_per_se: u8,
    pub max_backends_per_se: u8,
    pub max_texture_channel_caches: u8,
}

/// Complete parsed AtomBIOS view of a validated VBIOS ROM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomBios {
    pub rom_header: AtomRomHeader,
    pub cmd_table: MasterTable,
    pub data_table: MasterTable,
    pub firmware_info: FirmwareInfo,
    pub vram_info: VramInfo,
    pub object_header: Option<ObjectHeaderInfo>,
    pub powerplay: Option<PowerPlaySummary>,
    pub vram_usage: Option<VramUsageInfo>,
    pub gfx_info: Option<GfxInfo>,
    pub indirect_io_offset: Option<usize>,
}

fn u8_at(buf: &[u8], offset: usize) -> Option<u8> {
    buf.get(offset).copied()
}

fn u16_at(buf: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let s = buf.get(offset..end)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let s = buf.get(offset..end)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub fn parse_common_header(rom: &[u8], offset: usize) -> Option<CommonHeader> {
    let size = u16_at(rom, offset)?;
    let format_rev = u8_at(rom, offset.checked_add(2)?)?;
    let content_rev = u8_at(rom, offset.checked_add(3)?)?;
    if usize::from(size) < 4 {
        return None;
    }
    let end = offset.checked_add(usize::from(size))?;
    if end > rom.len() {
        return None;
    }
    Some(CommonHeader {
        size,
        format_rev,
        content_rev,
    })
}

fn read_sanitized_ascii(buf: &[u8], start: usize, max_len: usize) -> String {
    let mut out = String::new();
    let Some(slice) = buf.get(start..) else {
        return out;
    };
    for &b in slice.iter().take(max_len) {
        if b == 0 {
            break;
        }
        if b == b'\r' || b == b'\n' {
            if out.is_empty() {
                continue;
            }
            break;
        }
        if (0x20..=0x7e).contains(&b) {
            if out.is_empty() && b == b' ' {
                continue;
            }
            out.push(b as char);
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_vbios_pn(rom: &[u8]) -> String {
    let str_num = u8_at(rom, 0x2f).unwrap_or(0);
    let mut start = if str_num != 0 {
        usize::from(u16_at(rom, 0x6e).unwrap_or(0))
    } else {
        0x80
    };
    if u8_at(rom, start).unwrap_or(0) == 0 {
        let search_end = rom.len().min(1024);
        if let Some(pos) = find_subslice(&rom[3..search_end], b"ATOMBIOS") {
            start = 3 + pos + b"ATOMBIOS".len();
        }
    }
    if u8_at(rom, start) == Some(0) {
        start = start.saturating_add(1);
    }
    read_sanitized_ascii(rom, start, 63)
}

fn extract_vbios_version(rom: &[u8], atom_offset: usize) -> String {
    let mut start = usize::from(u16_at(rom, 0x6e).unwrap_or(3));
    let mut end = atom_offset.min(rom.len());
    if end <= start {
        start = 3;
        end = rom.len().min(1024);
    }
    let prefix = b"ATOMBIOSBK-AMD VER";
    if let Some(window) = rom.get(start..end)
        && let Some(pos) = find_subslice(window, prefix)
    {
        return read_sanitized_ascii(rom, start + pos + prefix.len(), 32);
    }
    String::new()
}

fn extract_vbios_date(rom: &[u8]) -> String {
    let Some(d) = rom.get(0x50..0x5e) else {
        return String::new();
    };
    if !d[0..8].iter().all(|&b| b.is_ascii_digit() || b == b'/') {
        return String::new();
    }
    let mut out = String::with_capacity(16);
    out.push_str("20");
    out.push(d[6] as char);
    out.push(d[7] as char);
    out.push('/');
    out.push(d[0] as char);
    out.push(d[1] as char);
    out.push('/');
    out.push(d[3] as char);
    out.push(d[4] as char);
    if d[9..14].iter().all(|&b| b.is_ascii_digit() || b == b':') {
        out.push(' ');
        for &b in &d[9..14] {
            out.push(b as char);
        }
    }
    out
}

fn parse_master_table(rom: &[u8], offset: usize) -> Result<MasterTable, &'static str> {
    if offset == 0 {
        return Err("zero AtomBIOS master table offset");
    }
    let header = parse_common_header(rom, offset).ok_or("invalid master table header")?;
    let body_bytes = usize::from(header.size) - 4;
    if body_bytes % 2 != 0 {
        return Err("misaligned master table length");
    }
    let count = body_bytes / 2;
    let mut entries = Vec::with_capacity(count);
    let mut populated = 0usize;
    for i in 0..count {
        let entry = u16_at(rom, offset + 4 + i * 2).ok_or("truncated master table entry")?;
        if entry != 0 {
            parse_common_header(rom, usize::from(entry))
                .ok_or("master table entry points outside VBIOS")?;
            populated += 1;
        }
        entries.push(entry);
    }
    Ok(MasterTable {
        offset,
        header,
        entries,
        populated,
    })
}

fn parse_firmware_info(data_table: &MasterTable, rom: &[u8]) -> Result<FirmwareInfo, &'static str> {
    let (header, slice) = data_table
        .table_slice(rom, DATA_FIRMWARE_INFO)
        .ok_or("missing AtomBIOS FirmwareInfo table")?;
    if header.format_rev != 2 || slice.len() < 96 {
        return Err("unsupported FirmwareInfo revision or length");
    }
    let firmware_rev = u32_at(slice, 4).ok_or("FirmwareInfo rev")?;
    let default_sclk_10khz = u32_at(slice, 8).ok_or("FirmwareInfo sclk")?;
    let default_mclk_10khz = u32_at(slice, 12).ok_or("FirmwareInfo mclk")?;
    if default_sclk_10khz == 0 || default_mclk_10khz == 0 {
        return Err("zero default clocks in FirmwareInfo");
    }
    Ok(FirmwareInfo {
        header,
        firmware_rev,
        default_sclk_10khz,
        default_mclk_10khz,
        bootup_vddc_mv: u16_at(slice, 46).ok_or("FirmwareInfo vddc")?,
        bootup_vddci_mv: u16_at(slice, 78).ok_or("FirmwareInfo vddci")?,
        firmware_capability: u16_at(slice, 80).ok_or("FirmwareInfo capability")?,
        core_ref_clk_10khz: u16_at(slice, 82).ok_or("FirmwareInfo core refclk")?,
        mem_ref_clk_10khz: u16_at(slice, 84).ok_or("FirmwareInfo mem refclk")?,
        bootup_mvddc_mv: u16_at(slice, 92).ok_or("FirmwareInfo mvddc")?,
    })
}

fn parse_vram_info(data_table: &MasterTable, rom: &[u8]) -> Result<VramInfo, &'static str> {
    let (header, slice) = data_table
        .table_slice(rom, DATA_VRAM_INFO)
        .ok_or("missing AtomBIOS VRAM_Info table")?;
    if header.format_rev != 2 || slice.len() < 20 {
        return Err("unsupported VRAM_Info revision or length");
    }
    let num_modules = u8_at(slice, 16).ok_or("VRAM_Info module count")?;
    let patch_tbl_ver = u8_at(slice, 17).ok_or("VRAM_Info patch version")?;
    let module_ver = u8_at(slice, 18).ok_or("VRAM_Info module version")?;
    let mc_phy_tile_num = u8_at(slice, 19).ok_or("VRAM_Info tile count")?;
    if num_modules == 0 || num_modules > 16 {
        return Err("invalid VRAM_Info module count");
    }

    let mut modules = Vec::with_capacity(usize::from(num_modules));
    let mut cursor = 20usize;
    for _ in 0..num_modules {
        // Fixed prefix of ATOM_VRAM_MODULE_V8 is 44 bytes, followed by variable strMemPNString.
        let mod_size = usize::from(u16_at(slice, cursor + 4).ok_or("truncated VRAM module")?);
        if mod_size < 44 {
            return Err("invalid VRAM module size");
        }
        let end = cursor
            .checked_add(mod_size)
            .filter(|&e| e <= slice.len())
            .ok_or("VRAM module exceeds VRAM_Info table")?;
        let m = &slice[cursor..end];
        let part_number = read_sanitized_ascii(m, 44, (mod_size - 44).min(20));
        modules.push(VramModule {
            memory_type: m[11],
            vendor_id: m[28],
            channels: m[12],
            channel_width: m[13],
            total_mib: u16_at(m, 20).ok_or("VRAM module size MiB")?,
            part_number,
        });
        cursor = end;
    }

    Ok(VramInfo {
        header,
        num_modules,
        module_ver,
        patch_tbl_ver,
        mc_phy_tile_num,
        modules,
    })
}

fn parse_object_header(data_table: &MasterTable, rom: &[u8]) -> Option<ObjectHeaderInfo> {
    let (header, slice) = data_table.table_slice(rom, DATA_OBJECT_HEADER)?;
    if slice.len() < 16 {
        return None;
    }
    let device_support = u16_at(slice, 4)?;
    let conn_off = usize::from(u16_at(slice, 6)?);
    let enc_off = usize::from(u16_at(slice, 10)?);
    let path_off = usize::from(u16_at(slice, 14)?);
    Some(ObjectHeaderInfo {
        header,
        device_support,
        connectors: u8_at(slice, conn_off)?,
        encoders: u8_at(slice, enc_off)?,
        display_paths: u8_at(slice, path_off)?,
    })
}

fn parse_powerplay(data_table: &MasterTable, rom: &[u8]) -> Option<PowerPlaySummary> {
    let (header, slice) = data_table.table_slice(rom, DATA_POWERPLAY_INFO)?;
    if slice.len() < 8 {
        return None;
    }
    Some(PowerPlaySummary {
        header,
        table_size: header.size,
        flags: u16_at(slice, 4)?,
    })
}

fn parse_vram_usage(data_table: &MasterTable, rom: &[u8]) -> Option<VramUsageInfo> {
    let (header, slice) = data_table.table_slice(rom, DATA_VRAM_USAGE_BY_FIRMWARE)?;
    if slice.len() < 12 {
        return None;
    }
    Some(VramUsageInfo {
        header,
        start_addr: u32_at(slice, 4)?,
        firmware_kb: u16_at(slice, 8)?,
        driver_kb: u16_at(slice, 10)?,
    })
}

fn parse_gfx_info(data_table: &MasterTable, rom: &[u8]) -> Option<GfxInfo> {
    let (header, slice) = data_table.table_slice(rom, DATA_GFX_INFO)?;
    if header.format_rev != 2 || slice.len() < 12 {
        return None;
    }
    Some(GfxInfo {
        header,
        ip_minor: slice[4],
        ip_major: slice[5],
        max_shader_engines: slice[6],
        max_tile_pipes: slice[7],
        max_cu_per_sh: slice[8],
        max_sh_per_se: slice[9],
        max_backends_per_se: slice[10],
        max_texture_channel_caches: slice[11],
    })
}

/// Parse and validate all mandatory core AtomBIOS structures and optional secondary tables.
pub fn parse(rom: &[u8]) -> Result<AtomBios, &'static str> {
    let atom_offset = usize::from(u16_at(rom, 0x48).ok_or("missing AtomBIOS header pointer")?);
    let header = parse_common_header(rom, atom_offset).ok_or("invalid AtomBIOS ROM header")?;
    if usize::from(header.size) < 34 {
        return Err("truncated AtomBIOS ROM header");
    }
    if rom.get(atom_offset + 4..atom_offset + 8) != Some(b"ATOM") {
        return Err("missing ATOM signature");
    }
    let boot_message_offset = usize::from(u16_at(rom, atom_offset + 16).ok_or("boot msg off")?);
    let subsystem_vendor = u16_at(rom, atom_offset + 24).ok_or("subsys vendor")?;
    let subsystem_device = u16_at(rom, atom_offset + 26).ok_or("subsys device")?;
    let cmd_table_offset = usize::from(u16_at(rom, atom_offset + 30).ok_or("cmd table off")?);
    let data_table_offset = usize::from(u16_at(rom, atom_offset + 32).ok_or("data table off")?);

    let cmd_table = parse_master_table(rom, cmd_table_offset)?;
    let data_table = parse_master_table(rom, data_table_offset)?;

    let firmware_info = parse_firmware_info(&data_table, rom)?;
    let vram_info = parse_vram_info(&data_table, rom)?;
    let indirect_io_offset = data_table
        .table_slice(rom, DATA_INDIRECT_IO_ACCESS)
        .map(|(_, _)| data_table.slot(DATA_INDIRECT_IO_ACCESS).unwrap_or(0))
        .filter(|&o| o != 0);

    let rom_header = AtomRomHeader {
        offset: atom_offset,
        header,
        subsystem_vendor,
        subsystem_device,
        boot_message_offset,
        cmd_table_offset,
        data_table_offset,
        boot_message: read_sanitized_ascii(rom, boot_message_offset, 96),
        vbios_pn: extract_vbios_pn(rom),
        vbios_version: extract_vbios_version(rom, atom_offset),
        vbios_date: extract_vbios_date(rom),
    };

    let object_header = parse_object_header(&data_table, rom);
    let powerplay = parse_powerplay(&data_table, rom);
    let vram_usage = parse_vram_usage(&data_table, rom);
    let gfx_info = parse_gfx_info(&data_table, rom);

    Ok(AtomBios {
        rom_header,
        cmd_table,
        data_table,
        firmware_info,
        vram_info,
        object_header,
        powerplay,
        vram_usage,
        gfx_info,
        indirect_io_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_atombios() -> Vec<u8> {
        let mut rom = vec![0u8; 2048];
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[2] = 4;
        rom[0x48..0x4a].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[0x50..0x5e].copy_from_slice(b"03/14/22 12:34");
        // ATOM_ROM_HEADER at 0x0100
        let ah = 0x0100usize;
        rom[ah..ah + 2].copy_from_slice(&36u16.to_le_bytes());
        rom[ah + 2] = 1;
        rom[ah + 3] = 1;
        rom[ah + 4..ah + 8].copy_from_slice(b"ATOM");
        rom[ah + 16..ah + 18].copy_from_slice(&0x0140u16.to_le_bytes());
        rom[ah + 24..ah + 26].copy_from_slice(&0x1849u16.to_le_bytes());
        rom[ah + 26..ah + 28].copy_from_slice(&0x5031u16.to_le_bytes());
        rom[ah + 30..ah + 32].copy_from_slice(&0x0200u16.to_le_bytes()); // cmd master
        rom[ah + 32..ah + 34].copy_from_slice(&0x0240u16.to_le_bytes()); // data master
        let msg = b"Polaris10 Synthetic";
        rom[0x0140..0x0140 + msg.len()].copy_from_slice(msg);

        // MasterCommandTable at 0x0200 (1 slot: ASIC_Init at 0x0300)
        rom[0x0200..0x0202].copy_from_slice(&6u16.to_le_bytes());
        rom[0x0202] = 1;
        rom[0x0203] = 1;
        rom[0x0204..0x0206].copy_from_slice(&0x0300u16.to_le_bytes());
        // Dummy ASIC_Init command table at 0x0300 (EOT)
        rom[0x0300..0x0302].copy_from_slice(&7u16.to_le_bytes());
        rom[0x0302] = 1;
        rom[0x0303] = 2;
        rom[0x0306] = 91; // EOT

        // MasterDataTable at 0x0240 (30 slots = 64 bytes)
        rom[0x0240..0x0242].copy_from_slice(&64u16.to_le_bytes());
        rom[0x0242] = 1;
        rom[0x0243] = 1;
        // FirmwareInfo at slot 4 -> 0x0340 (108 bytes)
        rom[0x0240 + 4 + DATA_FIRMWARE_INFO * 2..0x0240 + 6 + DATA_FIRMWARE_INFO * 2]
            .copy_from_slice(&0x0340u16.to_le_bytes());
        let fw = 0x0340usize;
        rom[fw..fw + 2].copy_from_slice(&108u16.to_le_bytes());
        rom[fw + 2] = 2;
        rom[fw + 3] = 2;
        rom[fw + 4..fw + 8].copy_from_slice(&0x0f320201u32.to_le_bytes());
        rom[fw + 8..fw + 12].copy_from_slice(&30000u32.to_le_bytes());
        rom[fw + 12..fw + 16].copy_from_slice(&40000u32.to_le_bytes());
        rom[fw + 46..fw + 48].copy_from_slice(&900u16.to_le_bytes());
        rom[fw + 78..fw + 80].copy_from_slice(&850u16.to_le_bytes());
        rom[fw + 80..fw + 82].copy_from_slice(&0x401fu16.to_le_bytes());
        rom[fw + 82..fw + 84].copy_from_slice(&10000u16.to_le_bytes());
        rom[fw + 84..fw + 86].copy_from_slice(&10000u16.to_le_bytes());
        rom[fw + 92..fw + 94].copy_from_slice(&1500u16.to_le_bytes());

        // VRAM_Info at slot 28 -> 0x0400 (76 bytes = 20 hdr + 56 mod)
        rom[0x0240 + 4 + DATA_VRAM_INFO * 2..0x0240 + 6 + DATA_VRAM_INFO * 2]
            .copy_from_slice(&0x0400u16.to_le_bytes());
        let vr = 0x0400usize;
        rom[vr..vr + 2].copy_from_slice(&76u16.to_le_bytes());
        rom[vr + 2] = 2;
        rom[vr + 3] = 2;
        rom[vr + 16] = 1; // 1 module
        rom[vr + 17] = 1;
        rom[vr + 18] = 8;
        rom[vr + 19] = 4;
        let m = vr + 20;
        rom[m + 4..m + 6].copy_from_slice(&56u16.to_le_bytes());
        rom[m + 11] = 0x50; // GDDR5
        rom[m + 12] = 3;
        rom[m + 13] = 5;
        rom[m + 20..m + 22].copy_from_slice(&8192u16.to_le_bytes());
        rom[m + 28] = 0x86; // SK Hynix
        rom[m + 44..m + 55].copy_from_slice(b"H5GC8H24AJR");

        // GFX_Info at slot 14 -> 0x0480 (24 bytes)
        rom[0x0240 + 4 + DATA_GFX_INFO * 2..0x0240 + 6 + DATA_GFX_INFO * 2]
            .copy_from_slice(&0x0480u16.to_le_bytes());
        let gx = 0x0480usize;
        rom[gx..gx + 2].copy_from_slice(&24u16.to_le_bytes());
        rom[gx + 2] = 2;
        rom[gx + 3] = 3;
        rom[gx + 4..gx + 12].copy_from_slice(&[1, 8, 4, 8, 9, 1, 2, 8]);

        rom
    }

    #[test]
    fn parses_mandatory_and_optional_tables() {
        let rom = synthetic_atombios();
        let atom = parse(&rom).unwrap();
        assert_eq!(atom.rom_header.subsystem_vendor, 0x1849);
        assert_eq!(atom.rom_header.subsystem_device, 0x5031);
        assert_eq!(atom.rom_header.boot_message, "Polaris10 Synthetic");
        assert_eq!(atom.rom_header.vbios_date, "2022/03/14 12:34");
        assert_eq!(atom.cmd_table.populated, 1);
        assert_eq!(atom.firmware_info.default_sclk_10khz, 30000);
        assert_eq!(atom.firmware_info.default_mclk_10khz, 40000);
        assert_eq!(atom.firmware_info.core_ref_clk_10khz, 10000);
        assert_eq!(atom.vram_info.modules.len(), 1);
        assert_eq!(atom.vram_info.modules[0].memory_type_name(), "GDDR5");
        assert_eq!(atom.vram_info.modules[0].vendor_name(), "SK Hynix");
        assert_eq!(atom.vram_info.modules[0].part_number, "H5GC8H24AJR");
        let gfx = atom.gfx_info.unwrap();
        assert_eq!(
            (
                gfx.ip_major,
                gfx.ip_minor,
                gfx.max_shader_engines,
                gfx.max_cu_per_sh
            ),
            (8, 1, 4, 9)
        );
        // Absent optional tables degrade cleanly to None.
        assert!(atom.object_header.is_none());
        assert!(atom.powerplay.is_none());
    }

    #[test]
    fn rejects_missing_mandatory_tables_and_oob_entries() {
        // Missing FirmwareInfo fails mandatory core parsing.
        let mut no_fwi = synthetic_atombios();
        no_fwi[0x0240 + 4 + DATA_FIRMWARE_INFO * 2..0x0240 + 6 + DATA_FIRMWARE_INFO * 2]
            .copy_from_slice(&0u16.to_le_bytes());
        assert!(parse(&no_fwi).is_err());

        // Zero default clock fails FirmwareInfo validation.
        let mut zero_clk = synthetic_atombios();
        zero_clk[0x0340 + 8..0x0340 + 12].copy_from_slice(&0u32.to_le_bytes());
        assert!(parse(&zero_clk).is_err());

        // Out-of-bounds command table entry fails master directory validation.
        let mut oob = synthetic_atombios();
        oob[0x0204..0x0206].copy_from_slice(&0xff00u16.to_le_bytes());
        assert!(parse(&oob).is_err());
    }
}
