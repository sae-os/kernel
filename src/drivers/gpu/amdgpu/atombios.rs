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
pub const DATA_GPIO_I2C_INFO: usize = 10;
pub const DATA_VRAM_USAGE_BY_FIRMWARE: usize = 11;
pub const DATA_GPIO_PIN_LUT: usize = 12;
pub const DATA_GFX_INFO: usize = 14;
pub const DATA_POWERPLAY_INFO: usize = 15;
pub const DATA_OBJECT_HEADER: usize = 22;
pub const DATA_INDIRECT_IO_ACCESS: usize = 23;
pub const DATA_VRAM_INFO: usize = 28;

/// MasterCommandTable indices matching Linux `ATOM_MASTER_LIST_OF_COMMAND_TABLES`.
#[allow(dead_code)]
pub const CMD_ASIC_INIT: usize = 0;
#[allow(dead_code)]
pub const CMD_DIGX_ENCODER_CONTROL: usize = 4;
#[allow(dead_code)]
pub const CMD_SET_PIXEL_CLOCK: usize = 12;
#[allow(dead_code)]
pub const CMD_ENABLE_DISP_POWER_GATING: usize = 13;
#[allow(dead_code)]
pub const CMD_ENABLE_SCALER: usize = 33;
#[allow(dead_code)]
pub const CMD_BLANK_CRTC: usize = 34;
#[allow(dead_code)]
pub const CMD_ENABLE_CRTC: usize = 35;
#[allow(dead_code)]
pub const CMD_ENABLE_VGA_RENDER: usize = 37;
#[allow(dead_code)]
pub const CMD_SET_CRTC_OVERSCAN: usize = 40;
#[allow(dead_code)]
pub const CMD_SELECT_CRTC_SOURCE: usize = 42;
#[allow(dead_code)]
pub const CMD_UPDATE_CRTC_DOUBLE_BUFFER: usize = 44;
#[allow(dead_code)]
pub const CMD_SET_DCE_CLOCK: usize = 46;
#[allow(dead_code)]
pub const CMD_SET_CRTC_USING_DTD_TIMING: usize = 49;
#[allow(dead_code)]
pub const CMD_UNIPHY_TRANSMITTER_CONTROL: usize = 76;

/// ObjectID.h constants for connector, encoder, and object-type decoding.
pub const GRAPH_OBJECT_TYPE_ENCODER: u8 = 2;
pub const GRAPH_OBJECT_TYPE_CONNECTOR: u8 = 3;
pub const GRAPH_OBJECT_TYPE_ROUTER: u8 = 4;
pub const CONNECTOR_OBJECT_ID_HDMI_TYPE_A: u8 = 0x0c;
pub const ENCODER_OBJECT_ID_INTERNAL_UNIPHY: u8 = 0x1e;
pub const ENCODER_OBJECT_ID_INTERNAL_UNIPHY1: u8 = 0x20;
pub const ENCODER_OBJECT_ID_INTERNAL_UNIPHY2: u8 = 0x21;
#[allow(dead_code)]
pub const ENCODER_OBJECT_ID_INTERNAL_UNIPHY3: u8 = 0x22;

/// Linux `dce_11_0_d.h`: `mmDC_GPIO_HPD_A`.
pub const MM_DC_GPIO_HPD_A: u16 = 0x488d;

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

/// Decoded `ATOM_GPIO_I2C_ASSIGMENT` entry from `GPIO_I2C_Info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpioI2cEntry {
    pub i2c_id: u8,
    pub clk_mask_reg: u16,
    pub clk_en_reg: u16,
    pub clk_y_reg: u16,
    pub clk_a_reg: u16,
    pub data_mask_reg: u16,
    pub data_en_reg: u16,
    pub data_y_reg: u16,
    pub data_a_reg: u16,
    pub clk_mask_shift: u8,
    pub clk_en_shift: u8,
    pub clk_y_shift: u8,
    pub clk_a_shift: u8,
    pub data_mask_shift: u8,
    pub data_en_shift: u8,
    pub data_y_shift: u8,
    pub data_a_shift: u8,
}

impl GpioI2cEntry {
    pub fn hw_capable(&self) -> bool {
        self.i2c_id & 0x80 != 0
    }

    pub fn hw_engine(&self) -> u8 {
        (self.i2c_id >> 4) & 0x07
    }

    pub fn ddc_line(&self) -> u8 {
        self.i2c_id & 0x0f
    }
}

/// Decoded `ATOM_GPIO_PIN_ASSIGNMENT` entry from `GPIO_Pin_LUT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpioPinEntry {
    pub gpio_id: u8,
    pub reg_index: u16,
    pub bit_shift: u8,
}

impl GpioPinEntry {
    /// Map `mmDC_GPIO_HPD_A` (0x488d) bit shift to 0-based HPD index (`0..=5`)
    /// matching Linux `amdgpu_atombios_get_hpd_info_from_gpio()`.
    pub fn hpd_index(&self) -> Option<u8> {
        if self.reg_index != MM_DC_GPIO_HPD_A {
            return None;
        }
        match self.bit_shift {
            0 => Some(0),
            8 => Some(1),
            16 => Some(2),
            24 => Some(3),
            26 => Some(4),
            28 => Some(5),
            _ => None,
        }
    }
}

/// Decoded connector object from `Object_Header`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectorObject {
    pub object_id: u16,
    pub id: u8,
    pub enum_id: u8,
    pub i2c_id: Option<u8>,
    pub hpd_gpio_id: Option<u8>,
    pub hpd_plugged_state: u8,
    pub has_router: bool,
    pub device_tags: Vec<u16>,
    pub record_count: u8,
}

impl ConnectorObject {
    #[allow(dead_code)]
    pub fn kind_name(&self) -> &'static str {
        match self.id {
            0x01 => "SingleLink-DVI-I",
            0x02 => "DualLink-DVI-I",
            0x03 => "SingleLink-DVI-D",
            0x04 => "DualLink-DVI-D",
            0x05 => "VGA",
            0x0c => "HDMI-A",
            0x0d => "HDMI-B",
            0x13 => "DP",
            0x14 => "eDP",
            _ => "other",
        }
    }
}

/// Decoded encoder object from `Object_Header`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderObject {
    pub object_id: u16,
    pub id: u8,
    pub enum_id: u8,
    pub cap_flags: u16,
    pub record_count: u8,
}

impl EncoderObject {
    pub fn link_b(&self) -> bool {
        self.enum_id == 2
    }

    #[allow(dead_code)]
    pub fn name(&self) -> &'static str {
        match self.id {
            ENCODER_OBJECT_ID_INTERNAL_UNIPHY => "UNIPHY",
            ENCODER_OBJECT_ID_INTERNAL_UNIPHY1 => "UNIPHY1",
            ENCODER_OBJECT_ID_INTERNAL_UNIPHY2 => "UNIPHY2",
            ENCODER_OBJECT_ID_INTERNAL_UNIPHY3 => "UNIPHY3",
            _ => "other",
        }
    }
}

/// Decoded display path from `ATOM_DISPLAY_OBJECT_PATH_TABLE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayPath {
    pub device_tag: u16,
    pub conn_object_id: u16,
    pub gpu_object_id: u16,
    pub encoder_object_id: u16,
    pub has_router: bool,
    pub graphic_object_ids: Vec<u16>,
}

/// Fully validated `Object_Header` v1.3 display topology.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectTopology {
    pub header: CommonHeader,
    pub device_support: u16,
    pub path_table_version: u8,
    pub connectors: Vec<ConnectorObject>,
    pub encoders: Vec<EncoderObject>,
    pub paths: Vec<DisplayPath>,
}

/// Validated end-to-end hardware route for a direct HDMI Type-A connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HdmiRoute {
    pub device_tag: u16,
    pub conn_object_id: u16,
    pub conn_id: u8,
    pub conn_enum: u8,
    pub encoder_object_id: u16,
    pub encoder_id: u8,
    pub encoder_enum: u8,
    pub link_b: bool,
    /// `ATOM_PHY_ID_UNIPHYA..=G` (`0..=6`).
    pub phy_id: u8,
    /// `ATOM_COMBOPHY_PLL0..=5` (`20..=25`).
    pub pll_id: u8,
    /// DCE 11.2 DIG front-end index (`0..=6`) from `dce_v11_0_pick_dig_encoder`.
    pub dig_encoder: u8,
    /// `ASIC_INT_DIG1..7_ENCODER_ID` (`0x03`, `0x09..=0x0e`).
    pub dig_encoder_atom_id: u8,
    /// DWORD register delta from DIG0 (`0x000`, `0x100`, ..., `0x500`, `0xa00`).
    pub dig_reg_offset: u32,
    /// Resolved `GPIO_I2C_Info` entry for DDC.
    pub ddc: GpioI2cEntry,
    /// 0-based DDC hardware line (`0..=5` -> DDC1..DDC6).
    pub ddc_line: u8,
    /// Resolved `GPIO_Pin_LUT` entry for HPD.
    pub hpd_pin: GpioPinEntry,
    /// 0-based HPD index (`0..=5` -> HPD1..HPD6).
    pub hpd_index: u8,
    /// AtomBIOS `ucHPDSel` (`1..=6` = `hpd_index + 1`).
    pub hpd_sel: u8,
    /// HPD plugged pin state from `ATOM_HPD_INT_RECORD`.
    pub hpd_plugged_state: u8,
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
    pub display_topology: Option<ObjectTopology>,
    pub gpio_i2c: Vec<GpioI2cEntry>,
    pub gpio_pins: Vec<GpioPinEntry>,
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

const RECORD_I2C: u8 = 1;
const RECORD_HPD_INT: u8 = 2;
const RECORD_CONNECTOR_DEVICE_TAG: u8 = 4;
const RECORD_ROUTER_DDC_PATH_SELECT: u8 = 14;
const RECORD_ROUTER_DATA_CLOCK_PATH_SELECT: u8 = 15;
const RECORD_ENCODER_CAP: u8 = 20;
const RECORD_END: u8 = 0xff;
const MAX_OBJECT_RECORDS: usize = 64;

fn parse_gpio_i2c_info(data_table: &MasterTable, rom: &[u8]) -> Vec<GpioI2cEntry> {
    let Some((header, slice)) = data_table.table_slice(rom, DATA_GPIO_I2C_INFO) else {
        return Vec::new();
    };
    if header.format_rev != 1 || slice.len() < 4 || (slice.len() - 4) % 27 != 0 {
        return Vec::new();
    }
    let count = (slice.len() - 4) / 27;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 4 + i * 27;
        let Some(entry) = (|| {
            Some(GpioI2cEntry {
                clk_mask_reg: u16_at(slice, base)?,
                clk_en_reg: u16_at(slice, base + 2)?,
                clk_y_reg: u16_at(slice, base + 4)?,
                clk_a_reg: u16_at(slice, base + 6)?,
                data_mask_reg: u16_at(slice, base + 8)?,
                data_en_reg: u16_at(slice, base + 10)?,
                data_y_reg: u16_at(slice, base + 12)?,
                data_a_reg: u16_at(slice, base + 14)?,
                i2c_id: u8_at(slice, base + 16)?,
                clk_mask_shift: u8_at(slice, base + 17)?,
                clk_en_shift: u8_at(slice, base + 18)?,
                clk_y_shift: u8_at(slice, base + 19)?,
                clk_a_shift: u8_at(slice, base + 20)?,
                data_mask_shift: u8_at(slice, base + 21)?,
                data_en_shift: u8_at(slice, base + 22)?,
                data_y_shift: u8_at(slice, base + 23)?,
                data_a_shift: u8_at(slice, base + 24)?,
            })
        })() else {
            return Vec::new();
        };
        out.push(entry);
    }
    out
}

fn parse_gpio_pin_lut(data_table: &MasterTable, rom: &[u8]) -> Vec<GpioPinEntry> {
    let Some((header, slice)) = data_table.table_slice(rom, DATA_GPIO_PIN_LUT) else {
        return Vec::new();
    };
    if header.format_rev != 1 || slice.len() < 4 || (slice.len() - 4) % 4 != 0 {
        return Vec::new();
    }
    let count = (slice.len() - 4) / 4;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 4 + i * 4;
        let Some(entry) = (|| {
            Some(GpioPinEntry {
                reg_index: u16_at(slice, base)?,
                bit_shift: u8_at(slice, base + 2)?,
                gpio_id: u8_at(slice, base + 3)?,
            })
        })() else {
            return Vec::new();
        };
        out.push(entry);
    }
    out
}

fn parse_object_topology(
    data_table: &MasterTable,
    rom: &[u8],
) -> Result<ObjectTopology, &'static str> {
    let (header, slice) = data_table
        .table_slice(rom, DATA_OBJECT_HEADER)
        .ok_or("missing Object_Header table")?;
    if header.format_rev != 1 || header.content_rev < 3 || slice.len() < 16 {
        return Err("unsupported Object_Header revision or length");
    }
    let device_support = u16_at(slice, 4).ok_or("Object_Header device_support")?;
    let conn_off = usize::from(u16_at(slice, 6).ok_or("Object_Header conn_off")?);
    let enc_off = usize::from(u16_at(slice, 10).ok_or("Object_Header enc_off")?);
    let path_off = usize::from(u16_at(slice, 14).ok_or("Object_Header path_off")?);
    if conn_off == 0 || enc_off == 0 || path_off == 0 {
        return Err("Object_Header missing subtable offset");
    }

    // Parse connector object table (`ATOM_OBJECT_TABLE` + `ATOM_OBJECT[n]`, 8 bytes each).
    let conn_cnt = usize::from(u8_at(slice, conn_off).ok_or("truncated connector table")?);
    if conn_cnt == 0 || conn_cnt > 16 {
        return Err("invalid connector count");
    }
    let conn_end = conn_off
        .checked_add(4)
        .and_then(|o| o.checked_add(conn_cnt * 8))
        .filter(|&e| e <= slice.len())
        .ok_or("connector table exceeds Object_Header")?;
    let mut connectors = Vec::with_capacity(conn_cnt);
    for i in 0..conn_cnt {
        let base = conn_off + 4 + i * 8;
        let object_id = u16_at(slice, base).ok_or("connector oid")?;
        let rec_off = usize::from(u16_at(slice, base + 4).ok_or("connector rec_off")?);
        let obj_type = ((object_id >> 12) & 0x0f) as u8;
        if obj_type != GRAPH_OBJECT_TYPE_CONNECTOR {
            return Err("unexpected non-connector object in connector table");
        }
        if connectors
            .iter()
            .any(|c: &ConnectorObject| c.object_id == object_id)
        {
            return Err("duplicate connector object ID");
        }
        let mut i2c_id = None;
        let mut hpd_gpio_id = None;
        let mut hpd_plugged_state = 0u8;
        let mut has_router = false;
        let mut device_tags = Vec::new();
        let mut record_count = 0u8;
        if rec_off != 0 {
            let mut cur = rec_off;
            let mut terminated = false;
            for _ in 0..MAX_OBJECT_RECORDS {
                let rtype = u8_at(slice, cur).ok_or("connector record out of bounds")?;
                if rtype == RECORD_END {
                    terminated = true;
                    break;
                }
                let rsize = usize::from(
                    u8_at(slice, cur.checked_add(1).ok_or("record offset overflow")?)
                        .ok_or("truncated connector record header")?,
                );
                if rsize < 2 {
                    return Err("zero or short connector record");
                }
                let next = cur
                    .checked_add(rsize)
                    .filter(|&e| e <= slice.len())
                    .ok_or("connector record exceeds Object_Header")?;
                let rec = &slice[cur..next];
                match rtype {
                    RECORD_I2C => {
                        if rec.len() < 4 {
                            return Err("truncated I2C record");
                        }
                        if i2c_id.is_some() {
                            return Err("duplicate I2C record on connector");
                        }
                        i2c_id = Some(rec[2]);
                    }
                    RECORD_HPD_INT => {
                        if rec.len() < 4 {
                            return Err("truncated HPD record");
                        }
                        if hpd_gpio_id.is_some() {
                            return Err("duplicate HPD record on connector");
                        }
                        hpd_gpio_id = Some(rec[2]);
                        hpd_plugged_state = rec[3];
                    }
                    RECORD_CONNECTOR_DEVICE_TAG => {
                        if rec.len() < 4 {
                            return Err("truncated connector device tag record");
                        }
                        let num = usize::from(rec[2]);
                        let needed = 4usize
                            .checked_add(num.checked_mul(8).ok_or("device tag overflow")?)
                            .ok_or("device tag overflow")?;
                        if rec.len() < needed {
                            return Err("connector device tag list truncated");
                        }
                        for j in 0..num {
                            let tag = u16_at(rec, 4 + j * 8 + 4).ok_or("device tag entry")?;
                            device_tags.push(tag);
                        }
                    }
                    RECORD_ROUTER_DDC_PATH_SELECT | RECORD_ROUTER_DATA_CLOCK_PATH_SELECT => {
                        has_router = true;
                    }
                    _ => {}
                }
                record_count = record_count.saturating_add(1);
                cur = next;
            }
            if !terminated {
                return Err("unterminated or cyclic connector record list");
            }
        }
        connectors.push(ConnectorObject {
            object_id,
            id: (object_id & 0xff) as u8,
            enum_id: ((object_id >> 8) & 0x0f) as u8,
            i2c_id,
            hpd_gpio_id,
            hpd_plugged_state,
            has_router,
            device_tags,
            record_count,
        });
    }
    let _ = conn_end;

    // Parse encoder object table.
    let enc_cnt = usize::from(u8_at(slice, enc_off).ok_or("truncated encoder table")?);
    if enc_cnt == 0 || enc_cnt > 16 {
        return Err("invalid encoder count");
    }
    let enc_end = enc_off
        .checked_add(4)
        .and_then(|o| o.checked_add(enc_cnt * 8))
        .filter(|&e| e <= slice.len())
        .ok_or("encoder table exceeds Object_Header")?;
    let mut encoders = Vec::with_capacity(enc_cnt);
    for i in 0..enc_cnt {
        let base = enc_off + 4 + i * 8;
        let object_id = u16_at(slice, base).ok_or("encoder oid")?;
        let rec_off = usize::from(u16_at(slice, base + 4).ok_or("encoder rec_off")?);
        let obj_type = ((object_id >> 12) & 0x0f) as u8;
        if obj_type != GRAPH_OBJECT_TYPE_ENCODER {
            return Err("unexpected non-encoder object in encoder table");
        }
        if encoders
            .iter()
            .any(|e: &EncoderObject| e.object_id == object_id)
        {
            return Err("duplicate encoder object ID");
        }
        let mut cap_flags = 0u16;
        let mut record_count = 0u8;
        if rec_off != 0 {
            let mut cur = rec_off;
            let mut terminated = false;
            for _ in 0..MAX_OBJECT_RECORDS {
                let rtype = u8_at(slice, cur).ok_or("encoder record out of bounds")?;
                if rtype == RECORD_END {
                    terminated = true;
                    break;
                }
                let rsize = usize::from(
                    u8_at(slice, cur.checked_add(1).ok_or("record offset overflow")?)
                        .ok_or("truncated encoder record header")?,
                );
                if rsize < 2 {
                    return Err("zero or short encoder record");
                }
                let next = cur
                    .checked_add(rsize)
                    .filter(|&e| e <= slice.len())
                    .ok_or("encoder record exceeds Object_Header")?;
                let rec = &slice[cur..next];
                if rtype == RECORD_ENCODER_CAP {
                    if rec.len() < 4 {
                        return Err("truncated encoder cap record");
                    }
                    cap_flags = u16_at(rec, 2).ok_or("encoder cap flags")?;
                }
                record_count = record_count.saturating_add(1);
                cur = next;
            }
            if !terminated {
                return Err("unterminated or cyclic encoder record list");
            }
        }
        encoders.push(EncoderObject {
            object_id,
            id: (object_id & 0xff) as u8,
            enum_id: ((object_id >> 8) & 0x0f) as u8,
            cap_flags,
            record_count,
        });
    }
    let _ = enc_end;

    // Parse display path table (`ATOM_DISPLAY_OBJECT_PATH_TABLE`).
    let path_cnt = usize::from(u8_at(slice, path_off).ok_or("truncated display path table")?);
    let path_table_version = u8_at(slice, path_off + 1).ok_or("display path version")?;
    if path_cnt == 0 || path_cnt > 16 {
        return Err("invalid display path count");
    }
    let mut cur = path_off
        .checked_add(4)
        .ok_or("display path start overflow")?;
    let mut paths = Vec::with_capacity(path_cnt);
    for _ in 0..path_cnt {
        let device_tag = u16_at(slice, cur).ok_or("display path device_tag")?;
        let path_size = usize::from(u16_at(slice, cur + 2).ok_or("display path size")?);
        if path_size < 10 || path_size % 2 != 0 {
            return Err("invalid display path entry size");
        }
        let end = cur
            .checked_add(path_size)
            .filter(|&e| e <= slice.len())
            .ok_or("display path exceeds Object_Header")?;
        let conn_object_id = u16_at(slice, cur + 4).ok_or("display path conn_id")?;
        let gpu_object_id = u16_at(slice, cur + 6).ok_or("display path gpu_id")?;
        let num_graphics = (path_size - 8) / 2;
        let mut graphic_object_ids = Vec::with_capacity(num_graphics);
        let mut encoder_object_id = None;
        let mut has_router = false;
        for j in 0..num_graphics {
            let gid = u16_at(slice, cur + 8 + j * 2).ok_or("display path graphic_id")?;
            let gtype = ((gid >> 12) & 0x0f) as u8;
            if gtype == GRAPH_OBJECT_TYPE_ENCODER && encoder_object_id.is_none() {
                encoder_object_id = Some(gid);
            } else if gtype == GRAPH_OBJECT_TYPE_ROUTER {
                has_router = true;
            }
            graphic_object_ids.push(gid);
        }
        let encoder_object_id = encoder_object_id.ok_or("display path has no encoder object")?;
        if device_tag == 0 || (device_support != 0 && device_tag & device_support == 0) {
            return Err("display path device tag not in Object_Header support mask");
        }
        if paths
            .iter()
            .any(|p: &DisplayPath| p.device_tag == device_tag || p.conn_object_id == conn_object_id)
        {
            return Err("duplicate display path device tag or connector");
        }
        if !connectors.iter().any(|c| c.object_id == conn_object_id) {
            return Err("display path references unknown connector");
        }
        if !encoders.iter().any(|e| e.object_id == encoder_object_id) {
            return Err("display path references unknown encoder");
        }
        paths.push(DisplayPath {
            device_tag,
            conn_object_id,
            gpu_object_id,
            encoder_object_id,
            has_router,
            graphic_object_ids,
        });
        cur = end;
    }

    Ok(ObjectTopology {
        header,
        device_support,
        path_table_version,
        connectors,
        encoders,
        paths,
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

impl AtomBios {
    /// Resolve the unique direct HDMI Type-A path from `Object_Header`,
    /// `GPIO_I2C_Info`, and `GPIO_Pin_LUT`. Never infers routing from connector index.
    pub fn resolve_hdmi_route(&self) -> Result<HdmiRoute, &'static str> {
        let topo = self
            .display_topology
            .as_ref()
            .ok_or("validated Object_Header topology unavailable")?;
        let mut found: Option<(&DisplayPath, &ConnectorObject, &EncoderObject)> = None;
        for path in &topo.paths {
            let conn = topo
                .connectors
                .iter()
                .find(|c| c.object_id == path.conn_object_id)
                .ok_or("HDMI path missing connector object")?;
            if conn.id != CONNECTOR_OBJECT_ID_HDMI_TYPE_A {
                continue;
            }
            if found.is_some() {
                return Err("ambiguous multiple HDMI-A display paths");
            }
            let enc = topo
                .encoders
                .iter()
                .find(|e| e.object_id == path.encoder_object_id)
                .ok_or("HDMI path missing encoder object")?;
            found = Some((path, conn, enc));
        }
        let (path, conn, enc) = found.ok_or("no HDMI Type-A display path in Object_Header")?;
        if path.has_router || conn.has_router {
            return Err("HDMI path requires unsupported external router");
        }
        let i2c_id = conn.i2c_id.ok_or("HDMI connector missing I2C DDC record")?;
        let ddc = self
            .gpio_i2c
            .iter()
            .copied()
            .find(|e| e.i2c_id == i2c_id)
            .ok_or("HDMI I2C ID not found in GPIO_I2C_Info")?;
        if !ddc.hw_capable() || ddc.hw_engine() != 1 || ddc.ddc_line() >= 6 {
            return Err("HDMI DDC line is not a supported DCE hardware I2C engine");
        }
        let hpd_gid = conn
            .hpd_gpio_id
            .ok_or("HDMI connector missing HPD interrupt record")?;
        let hpd_pin = self
            .gpio_pins
            .iter()
            .copied()
            .find(|p| p.gpio_id == hpd_gid)
            .ok_or("HDMI HPD GPIO ID not found in GPIO_Pin_LUT")?;
        let hpd_index = hpd_pin
            .hpd_index()
            .ok_or("HDMI HPD GPIO pin does not map to DC_GPIO_HPD_A")?;

        let link_b = enc.link_b();
        if enc.enum_id != 1 && enc.enum_id != 2 {
            return Err("unsupported UNIPHY encoder link enum ID");
        }
        let (phy_id, pll_id, dig_encoder) = match (enc.id, link_b) {
            (ENCODER_OBJECT_ID_INTERNAL_UNIPHY, false) => (0u8, 20u8, 0u8),
            (ENCODER_OBJECT_ID_INTERNAL_UNIPHY, true) => (1u8, 21u8, 1u8),
            (ENCODER_OBJECT_ID_INTERNAL_UNIPHY1, false) => (2u8, 22u8, 2u8),
            (ENCODER_OBJECT_ID_INTERNAL_UNIPHY1, true) => (3u8, 23u8, 3u8),
            (ENCODER_OBJECT_ID_INTERNAL_UNIPHY2, false) => (4u8, 24u8, 4u8),
            (ENCODER_OBJECT_ID_INTERNAL_UNIPHY2, true) => (5u8, 25u8, 5u8),
            _ => return Err("unsupported HDMI encoder object ID"),
        };
        let dig_encoder_atom_id = match dig_encoder {
            0 => 0x03, // ASIC_INT_DIG1_ENCODER_ID
            1 => 0x09, // ASIC_INT_DIG2_ENCODER_ID
            2 => 0x0a, // ASIC_INT_DIG3_ENCODER_ID
            3 => 0x0b, // ASIC_INT_DIG4_ENCODER_ID
            4 => 0x0c, // ASIC_INT_DIG5_ENCODER_ID
            5 => 0x0d, // ASIC_INT_DIG6_ENCODER_ID
            _ => return Err("unsupported DIG encoder index"),
        };
        let dig_reg_offset = u32::from(dig_encoder) * 0x100;

        Ok(HdmiRoute {
            device_tag: path.device_tag,
            conn_object_id: conn.object_id,
            conn_id: conn.id,
            conn_enum: conn.enum_id,
            encoder_object_id: enc.object_id,
            encoder_id: enc.id,
            encoder_enum: enc.enum_id,
            link_b,
            phy_id,
            pll_id,
            dig_encoder,
            dig_encoder_atom_id,
            dig_reg_offset,
            ddc,
            ddc_line: ddc.ddc_line(),
            hpd_pin,
            hpd_index,
            hpd_sel: hpd_index + 1,
            hpd_plugged_state: conn.hpd_plugged_state,
        })
    }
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
    let display_topology = parse_object_topology(&data_table, rom).ok();
    let gpio_i2c = parse_gpio_i2c_info(&data_table, rom);
    let gpio_pins = parse_gpio_pin_lut(&data_table, rom);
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
        display_topology,
        gpio_i2c,
        gpio_pins,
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

    fn synthetic_with_hdmi_topology() -> Vec<u8> {
        let mut rom = synthetic_atombios();

        // GPIO_I2C_Info at 0x0500 (slot 10): 4 + 27 = 31 bytes (DDC4, i2c_id = 0x93)
        let i2c_off = 0x0500usize;
        rom[0x0240 + 4 + DATA_GPIO_I2C_INFO * 2..0x0240 + 6 + DATA_GPIO_I2C_INFO * 2]
            .copy_from_slice(&(i2c_off as u16).to_le_bytes());
        rom[i2c_off..i2c_off + 2].copy_from_slice(&31u16.to_le_bytes());
        rom[i2c_off + 2] = 1;
        rom[i2c_off + 3] = 1;
        let e = i2c_off + 4;
        for (idx, reg) in [
            0x4874u16, 0x4876, 0x4877, 0x4875, 0x4874, 0x4876, 0x4877, 0x4875,
        ]
        .into_iter()
        .enumerate()
        {
            rom[e + idx * 2..e + idx * 2 + 2].copy_from_slice(&reg.to_le_bytes());
        }
        rom[e + 16] = 0x93; // hw_cap=1, engine=1, line=3 (DDC4)
        rom[e + 17..e + 21].copy_from_slice(&[0, 0, 0, 0]);
        rom[e + 21..e + 25].copy_from_slice(&[8, 8, 8, 8]);

        // GPIO_Pin_LUT at 0x0540 (slot 12): 4 + 2*4 = 12 bytes (HPD1 and HPD5)
        let pin_off = 0x0540usize;
        rom[0x0240 + 4 + DATA_GPIO_PIN_LUT * 2..0x0240 + 6 + DATA_GPIO_PIN_LUT * 2]
            .copy_from_slice(&(pin_off as u16).to_le_bytes());
        rom[pin_off..pin_off + 2].copy_from_slice(&12u16.to_le_bytes());
        rom[pin_off + 2] = 1;
        rom[pin_off + 3] = 1;
        rom[pin_off + 4..pin_off + 6].copy_from_slice(&MM_DC_GPIO_HPD_A.to_le_bytes());
        rom[pin_off + 6] = 0; // HPD1
        rom[pin_off + 7] = 1;
        rom[pin_off + 8..pin_off + 10].copy_from_slice(&MM_DC_GPIO_HPD_A.to_le_bytes());
        rom[pin_off + 10] = 26; // HPD5
        rom[pin_off + 11] = 5;

        // Object_Header v1.3 at 0x0580 (slot 22): 160 bytes
        let obj_off = 0x0580usize;
        rom[0x0240 + 4 + DATA_OBJECT_HEADER * 2..0x0240 + 6 + DATA_OBJECT_HEADER * 2]
            .copy_from_slice(&(obj_off as u16).to_le_bytes());
        rom[obj_off..obj_off + 2].copy_from_slice(&160u16.to_le_bytes());
        rom[obj_off + 2] = 1;
        rom[obj_off + 3] = 3;
        rom[obj_off + 4..obj_off + 6].copy_from_slice(&0x0408u16.to_le_bytes()); // DFP1 + DFP5
        rom[obj_off + 6..obj_off + 8].copy_from_slice(&0x0020u16.to_le_bytes()); // connectors
        rom[obj_off + 10..obj_off + 12].copy_from_slice(&0x0040u16.to_le_bytes()); // encoders
        rom[obj_off + 14..obj_off + 16].copy_from_slice(&0x0060u16.to_le_bytes()); // paths

        // Connectors at +0x20: 2 connectors (DP first at index 0, HDMI at index 1)
        let c = obj_off + 0x20;
        rom[c] = 2;
        // [0] DP 0x3113, rec at +0x58
        rom[c + 4..c + 6].copy_from_slice(&0x3113u16.to_le_bytes());
        rom[c + 8..c + 10].copy_from_slice(&0x0058u16.to_le_bytes());
        // [1] HDMI-A 0x310c, rec at +0x80
        rom[c + 12..c + 14].copy_from_slice(&0x310cu16.to_le_bytes());
        rom[c + 16..c + 18].copy_from_slice(&0x0080u16.to_le_bytes());

        // Encoders at +0x40: 2 encoders
        let en = obj_off + 0x40;
        rom[en] = 2;
        rom[en + 4..en + 6].copy_from_slice(&0x2121u16.to_le_bytes()); // UNIPHY2 #1
        rom[en + 8..en + 10].copy_from_slice(&0x0058u16.to_le_bytes());
        rom[en + 12..en + 14].copy_from_slice(&0x2220u16.to_le_bytes()); // UNIPHY1 #2 (link B)
        rom[en + 16..en + 18].copy_from_slice(&0x0058u16.to_le_bytes());

        // Empty terminator record at +0x58
        rom[obj_off + 0x58] = RECORD_END;

        // Paths at +0x60: 2 paths (DP then HDMI)
        let p = obj_off + 0x60;
        rom[p] = 2;
        rom[p + 1] = 1;
        // Path 0: DP
        rom[p + 4..p + 6].copy_from_slice(&0x0008u16.to_le_bytes());
        rom[p + 6..p + 8].copy_from_slice(&10u16.to_le_bytes());
        rom[p + 8..p + 10].copy_from_slice(&0x3113u16.to_le_bytes());
        rom[p + 10..p + 12].copy_from_slice(&0x1100u16.to_le_bytes());
        rom[p + 12..p + 14].copy_from_slice(&0x2121u16.to_le_bytes());
        // Path 1: HDMI-A (index 1, never inferred from 0)
        rom[p + 14..p + 16].copy_from_slice(&0x0400u16.to_le_bytes());
        rom[p + 16..p + 18].copy_from_slice(&10u16.to_le_bytes());
        rom[p + 18..p + 20].copy_from_slice(&0x310cu16.to_le_bytes());
        rom[p + 20..p + 22].copy_from_slice(&0x1100u16.to_le_bytes());
        rom[p + 22..p + 24].copy_from_slice(&0x2220u16.to_le_bytes());

        // HDMI connector records at +0x80: I2C(0x93), HPD(0x05), END(0xff)
        let r = obj_off + 0x80;
        rom[r..r + 9].copy_from_slice(&[
            RECORD_I2C,
            4,
            0x93,
            0,
            RECORD_HPD_INT,
            4,
            0x05,
            0,
            RECORD_END,
        ]);

        rom
    }

    #[test]
    fn resolves_hdmi_route_and_rejects_malformed_topologies() {
        let rom = synthetic_with_hdmi_topology();
        let atom = parse(&rom).unwrap();
        let route = atom.resolve_hdmi_route().unwrap();
        assert_eq!(route.device_tag, 0x0400);
        assert_eq!(route.conn_object_id, 0x310c);
        assert_eq!(route.encoder_object_id, 0x2220);
        assert!(route.link_b);
        assert_eq!(route.phy_id, 3);
        assert_eq!(route.pll_id, 23);
        assert_eq!(route.dig_encoder, 3);
        assert_eq!(route.dig_encoder_atom_id, 0x0b);
        assert_eq!(route.dig_reg_offset, 0x300);
        assert_eq!(route.ddc_line, 3);
        assert_eq!(route.hpd_index, 4);
        assert_eq!(route.hpd_sel, 5);

        // Zero-length record (potential infinite loop/cycle) is rejected.
        let mut zero_rec = rom.clone();
        zero_rec[0x0580 + 0x80 + 1] = 0;
        assert!(parse(&zero_rec).unwrap().display_topology.is_none());

        // Missing terminator is rejected.
        let mut unterm = rom.clone();
        unterm[0x0580 + 0x80 + 8] = 0x55;
        assert!(parse(&unterm).unwrap().display_topology.is_none());

        // Duplicate display path device_tag is rejected.
        let mut dup_path = rom.clone();
        dup_path[0x0580 + 0x60 + 14..0x0580 + 0x60 + 16].copy_from_slice(&0x0008u16.to_le_bytes());
        assert!(parse(&dup_path).unwrap().display_topology.is_none());

        // Router record on HDMI connector is rejected.
        let mut routed = rom.clone();
        routed[0x0580 + 0x80 + 8..0x0580 + 0x80 + 11].copy_from_slice(&[
            RECORD_ROUTER_DDC_PATH_SELECT,
            2,
            RECORD_END,
        ]);
        assert!(parse(&routed).unwrap().resolve_hdmi_route().is_err());

        // Invalid HPD register in GPIO_Pin_LUT is rejected.
        let mut bad_hpd = rom.clone();
        bad_hpd[0x0540 + 8..0x0540 + 10].copy_from_slice(&0x1234u16.to_le_bytes());
        assert!(parse(&bad_hpd).unwrap().resolve_hdmi_route().is_err());
    }

    #[test]
    #[cfg(not(miri))]
    fn decodes_captured_asrock_rx570_vbios_when_present() {
        let path = std::path::Path::new("../../target/stage7/a1/vbios.rom");
        if !path.exists() {
            return;
        }
        let rom = std::fs::read(path).unwrap();
        let atom = parse(&rom).unwrap();
        let topo = atom.display_topology.as_ref().expect("Object_Header v1.3");
        assert_eq!(topo.connectors.len(), 5);
        assert_eq!(topo.encoders.len(), 5);
        assert_eq!(topo.paths.len(), 5);
        let route = atom.resolve_hdmi_route().expect("ASRock RX 570 HDMI route");
        assert_eq!(route.device_tag, 0x0400);
        assert_eq!(route.conn_object_id, 0x310c);
        assert_eq!(route.encoder_object_id, 0x2220);
        assert!(route.link_b);
        assert_eq!(route.phy_id, 3);
        assert_eq!(route.pll_id, 23);
        assert_eq!(route.dig_encoder, 3);
        assert_eq!(route.dig_encoder_atom_id, 0x0b);
        assert_eq!(route.dig_reg_offset, 0x300);
        assert_eq!(route.ddc.i2c_id, 0x93);
        assert_eq!(route.ddc_line, 3);
        assert_eq!(route.ddc.clk_mask_reg, 0x4874);
        assert_eq!(route.hpd_pin.gpio_id, 5);
        assert_eq!(route.hpd_pin.reg_index, MM_DC_GPIO_HPD_A);
        assert_eq!(route.hpd_pin.bit_shift, 26);
        assert_eq!(route.hpd_index, 4);
        assert_eq!(route.hpd_sel, 5);
    }
}
