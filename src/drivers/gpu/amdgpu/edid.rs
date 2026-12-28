//! Pure-Rust EDID 1.4 and CTA-861 parser, progressive RGB HDMI mode selector,
//! and HDMI AVI InfoFrame builder. Zero `unsafe`.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

pub const EDID_BLOCK_LEN: usize = 128;
pub const MAX_EDID_BLOCKS: usize = 4;
pub const MAX_SINGLE_LINK_TMDS_KHZ: u32 = 165_000;
pub const MIN_TMDS_KHZ: u32 = 25_000;

const EDID_HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];
const CTA_EXTENSION_TAG: u8 = 0x02;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeSource {
    BaseDtd,
    CtaDtd,
    CtaVic,
    Established,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayMode {
    pub width: u16,
    pub height: u16,
    pub h_total: u16,
    pub h_sync_start: u16,
    pub h_sync_end: u16,
    pub v_total: u16,
    pub v_sync_start: u16,
    pub v_sync_end: u16,
    /// Pixel clock in kHz (e.g., 74_250 for 720p60).
    pub pixel_clock_khz: u32,
    pub hsync_pos: bool,
    pub vsync_pos: bool,
    pub interlaced: bool,
    /// CTA-861 Video Identification Code (`0` if non-CEA / DMT).
    pub vic: u8,
    pub aspect_16_9: bool,
    pub source: ModeSource,
}

#[allow(dead_code)]
impl DisplayMode {
    pub fn h_blank(&self) -> u16 {
        self.h_total.saturating_sub(self.width)
    }

    pub fn h_sync_offset(&self) -> u16 {
        self.h_sync_start.saturating_sub(self.width)
    }

    pub fn h_sync_width(&self) -> u16 {
        self.h_sync_end.saturating_sub(self.h_sync_start)
    }

    pub fn v_blank(&self) -> u16 {
        self.v_total.saturating_sub(self.height)
    }

    pub fn v_sync_offset(&self) -> u16 {
        self.v_sync_start.saturating_sub(self.height)
    }

    pub fn v_sync_width(&self) -> u16 {
        self.v_sync_end.saturating_sub(self.v_sync_start)
    }

    /// Exact vertical refresh rate in millihertz (distinguishes 60000 vs 59940).
    pub fn refresh_mhz(&self) -> u32 {
        let pixels = u64::from(self.h_total).saturating_mul(u64::from(self.v_total));
        if pixels == 0 {
            return 0;
        }
        let num = u64::from(self.pixel_clock_khz).saturating_mul(1_000_000);
        ((num + pixels / 2) / pixels) as u32
    }

    pub fn is_fractional_60(&self) -> bool {
        let r = self.refresh_mhz();
        (59_900..59_970).contains(&r)
    }

    pub fn is_valid_geometry(&self) -> bool {
        self.width >= 640
            && self.height >= 480
            && self.width <= 1920
            && self.height <= 1080
            && self.width.is_multiple_of(8)
            && self.height.is_multiple_of(2)
            && self.h_total > self.width
            && self.v_total > self.height
            && self.h_sync_start > self.width
            && self.h_sync_end > self.h_sync_start
            && self.h_sync_end < self.h_total
            && self.v_sync_start > self.height
            && self.v_sync_end > self.v_sync_start
            && self.v_sync_end < self.v_total
            && self.pixel_clock_khz >= MIN_TMDS_KHZ
            && self.pixel_clock_khz <= MAX_SINGLE_LINK_TMDS_KHZ
    }
}

/// Validated summary of an EDID 1.3/1.4 + optional CTA-861 payload.
/// Raw serial numbers are intentionally excluded to keep public logs clean.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdidInfo {
    pub version: u8,
    pub revision: u8,
    pub blocks: u8,
    pub manufacturer: [u8; 3],
    pub product_code: u16,
    pub mfg_week: u8,
    pub mfg_year: u16,
    pub monitor_name: String,
    pub digital_input: bool,
    pub bpc: u8,
    pub hdmi_capable: bool,
    pub max_tmds_khz: u32,
    pub vics: Vec<u8>,
    pub modes: Vec<DisplayMode>,
}

impl EdidInfo {
    pub fn manufacturer_str(&self) -> &str {
        core::str::from_utf8(&self.manufacturer).unwrap_or("???")
    }
}

fn verify_checksum(block: &[u8]) -> bool {
    block.len() == EDID_BLOCK_LEN && block.iter().copied().fold(0u8, u8::wrapping_add) == 0
}

fn decode_manufacturer(b0: u8, b1: u8) -> Option<[u8; 3]> {
    if b0 & 0x80 != 0 {
        return None;
    }
    let raw = u16::from_be_bytes([b0, b1]);
    let c0 = ((raw >> 10) & 0x1f) as u8;
    let c1 = ((raw >> 5) & 0x1f) as u8;
    let c2 = (raw & 0x1f) as u8;
    if !(1..=26).contains(&c0) || !(1..=26).contains(&c1) || !(1..=26).contains(&c2) {
        return None;
    }
    Some([b'@' + c0, b'@' + c1, b'@' + c2])
}

fn parse_dtd(d: &[u8], source: ModeSource) -> Option<DisplayMode> {
    if d.len() != 18 {
        return None;
    }
    let pix_10khz = u16::from_le_bytes([d[0], d[1]]);
    if pix_10khz == 0 {
        return None;
    }
    let pixel_clock_khz = u32::from(pix_10khz) * 10;
    let width = u16::from(d[2]) | (u16::from(d[4] >> 4) << 8);
    let h_blank = u16::from(d[3]) | (u16::from(d[4] & 0x0f) << 8);
    let height = u16::from(d[5]) | (u16::from(d[7] >> 4) << 8);
    let v_blank = u16::from(d[6]) | (u16::from(d[7] & 0x0f) << 8);

    let h_sync_off = u16::from(d[8]) | (u16::from((d[11] >> 6) & 0x03) << 8);
    let h_sync_w = u16::from(d[9]) | (u16::from((d[11] >> 4) & 0x03) << 8);
    let v_sync_off = u16::from(d[10] >> 4) | (u16::from((d[11] >> 2) & 0x03) << 4);
    let v_sync_w = u16::from(d[10] & 0x0f) | (u16::from(d[11] & 0x03) << 4);

    let flags = d[17];
    let interlaced = (flags & 0x80) != 0;
    // Digital separate sync is bits [4:3] == 0b11.
    let digital_separate = (flags & 0x18) == 0x18;
    let vsync_pos = digital_separate && (flags & 0x04) != 0;
    let hsync_pos = digital_separate && (flags & 0x02) != 0;

    let h_total = width.checked_add(h_blank)?;
    let v_total = height.checked_add(v_blank)?;
    let h_sync_start = width.checked_add(h_sync_off)?;
    let h_sync_end = h_sync_start.checked_add(h_sync_w)?;
    let v_sync_start = height.checked_add(v_sync_off)?;
    let v_sync_end = v_sync_start.checked_add(v_sync_w)?;

    let vic = match_standard_vic(width, height, h_total, v_total, pixel_clock_khz, interlaced);
    let aspect_16_9 = u32::from(width) * 9 == u32::from(height) * 16;

    Some(DisplayMode {
        width,
        height,
        h_total,
        h_sync_start,
        h_sync_end,
        v_total,
        v_sync_start,
        v_sync_end,
        pixel_clock_khz,
        hsync_pos,
        vsync_pos,
        interlaced,
        vic,
        aspect_16_9,
        source,
    })
}

fn match_standard_vic(
    width: u16,
    height: u16,
    h_total: u16,
    v_total: u16,
    pixel_clock_khz: u32,
    interlaced: bool,
) -> u8 {
    if interlaced {
        return 0;
    }
    match (width, height, h_total, v_total, pixel_clock_khz) {
        (640, 480, 800, 525, 25_170..=25_200) => 1,
        (720, 480, 858, 525, 27_000..=27_030) => 2,
        (1280, 720, 1650, 750, 74_170..=74_250) => 4,
        (1920, 1080, 2200, 1125, 148_350..=148_500) => 16,
        (1280, 720, 1980, 750, 74_250) => 19,
        (1920, 1080, 2640, 1125, 148_500) => 31,
        _ => 0,
    }
}

/// Standard progressive CTA-861 VIC timings within Polaris10 single-link HDMI budget.
pub fn cta_vic_mode(vic: u8) -> Option<DisplayMode> {
    let m = match vic {
        // VIC 1: 640x480p @ 59.94/60 Hz (4:3)
        1 => DisplayMode {
            width: 640,
            height: 480,
            h_total: 800,
            h_sync_start: 656,
            h_sync_end: 752,
            v_total: 525,
            v_sync_start: 490,
            v_sync_end: 492,
            pixel_clock_khz: 25_175,
            hsync_pos: false,
            vsync_pos: false,
            interlaced: false,
            vic: 1,
            aspect_16_9: false,
            source: ModeSource::CtaVic,
        },
        // VIC 2/3: 720x480p @ 59.94/60 Hz
        2 | 3 => DisplayMode {
            width: 720,
            height: 480,
            h_total: 858,
            h_sync_start: 736,
            h_sync_end: 798,
            v_total: 525,
            v_sync_start: 489,
            v_sync_end: 495,
            pixel_clock_khz: 27_000,
            hsync_pos: false,
            vsync_pos: false,
            interlaced: false,
            vic,
            aspect_16_9: vic == 3,
            source: ModeSource::CtaVic,
        },
        // VIC 4: 1280x720p @ 60.00 Hz (16:9)
        4 => DisplayMode {
            width: 1280,
            height: 720,
            h_total: 1650,
            h_sync_start: 1390,
            h_sync_end: 1430,
            v_total: 750,
            v_sync_start: 725,
            v_sync_end: 730,
            pixel_clock_khz: 74_250,
            hsync_pos: true,
            vsync_pos: true,
            interlaced: false,
            vic: 4,
            aspect_16_9: true,
            source: ModeSource::CtaVic,
        },
        // VIC 16: 1920x1080p @ 60.00 Hz (16:9)
        16 => DisplayMode {
            width: 1920,
            height: 1080,
            h_total: 2200,
            h_sync_start: 2008,
            h_sync_end: 2052,
            v_total: 1125,
            v_sync_start: 1084,
            v_sync_end: 1089,
            pixel_clock_khz: 148_500,
            hsync_pos: true,
            vsync_pos: true,
            interlaced: false,
            vic: 16,
            aspect_16_9: true,
            source: ModeSource::CtaVic,
        },
        // VIC 19: 1280x720p @ 50.00 Hz (16:9)
        19 => DisplayMode {
            width: 1280,
            height: 720,
            h_total: 1980,
            h_sync_start: 1720,
            h_sync_end: 1760,
            v_total: 750,
            v_sync_start: 725,
            v_sync_end: 730,
            pixel_clock_khz: 74_250,
            hsync_pos: true,
            vsync_pos: true,
            interlaced: false,
            vic: 19,
            aspect_16_9: true,
            source: ModeSource::CtaVic,
        },
        // VIC 31: 1920x1080p @ 50.00 Hz (16:9)
        31 => DisplayMode {
            width: 1920,
            height: 1080,
            h_total: 2640,
            h_sync_start: 2448,
            h_sync_end: 2492,
            v_total: 1125,
            v_sync_start: 1084,
            v_sync_end: 1089,
            pixel_clock_khz: 148_500,
            hsync_pos: true,
            vsync_pos: true,
            interlaced: false,
            vic: 31,
            aspect_16_9: true,
            source: ModeSource::CtaVic,
        },
        _ => return None,
    };
    Some(m)
}

fn parse_descriptor_string(d: &[u8]) -> String {
    let mut out = String::new();
    for &b in &d[5..18] {
        if b == 0x0a || b == 0x00 {
            break;
        }
        if (0x20..=0x7e).contains(&b) {
            out.push(b as char);
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Parse and strictly validate an EDID 1.3/1.4 + optional CTA-861 payload.
pub fn parse(raw: &[u8]) -> Result<EdidInfo, &'static str> {
    if raw.len() < EDID_BLOCK_LEN || !raw.len().is_multiple_of(EDID_BLOCK_LEN) {
        return Err("invalid EDID byte length");
    }
    let blocks = raw.len() / EDID_BLOCK_LEN;
    if blocks > MAX_EDID_BLOCKS {
        return Err("EDID exceeds maximum supported extension blocks");
    }
    let base = &raw[..EDID_BLOCK_LEN];
    if base[..8] != EDID_HEADER {
        return Err("invalid EDID header magic");
    }
    for i in 0..blocks {
        let blk = &raw[i * EDID_BLOCK_LEN..(i + 1) * EDID_BLOCK_LEN];
        if !verify_checksum(blk) {
            return Err("EDID block checksum mismatch");
        }
    }
    let declared_ext = usize::from(base[126]);
    if declared_ext + 1 != blocks {
        return Err("EDID extension block count mismatch");
    }
    let version = base[18];
    let revision = base[19];
    if version != 1 || (revision != 3 && revision != 4) {
        return Err("unsupported EDID version");
    }
    let manufacturer = decode_manufacturer(base[8], base[9]).ok_or("invalid EDID manufacturer")?;
    let product_code = u16::from_le_bytes([base[10], base[11]]);
    let mfg_week = base[16];
    let mfg_year = 1990u16.saturating_add(u16::from(base[17]));

    let input_def = base[20];
    let digital_input = (input_def & 0x80) != 0;
    let bpc = if digital_input && revision >= 4 {
        match (input_def >> 4) & 0x07 {
            0 => 8, // undefined -> standard 8 bpc
            1 => 6,
            2 => 8,
            3 => 10,
            4 => 12,
            5 => 14,
            6 => 16,
            _ => return Err("reserved EDID color bit depth"),
        }
    } else {
        8
    };

    let mut monitor_name = String::new();
    let mut modes = Vec::new();
    let mut vics = Vec::new();
    let mut hdmi_capable = false;
    let mut max_tmds_khz = MAX_SINGLE_LINK_TMDS_KHZ;

    // Parse 4 18-byte descriptor slots in base block (bytes 54..126).
    for i in 0..4 {
        let d = &base[54 + i * 18..54 + (i + 1) * 18];
        if d[0] == 0 && d[1] == 0 {
            if d[2] == 0 && d[3] == 0xfc && monitor_name.is_empty() {
                monitor_name = parse_descriptor_string(d);
            }
        } else if let Some(m) = parse_dtd(d, ModeSource::BaseDtd) {
            modes.push(m);
        }
    }

    // Parse Established Timings I/II (only progressive 60 Hz VESA/DMT modes).
    if base[35] & 0x20 != 0 {
        modes.push(DisplayMode {
            width: 640,
            height: 480,
            h_total: 800,
            h_sync_start: 656,
            h_sync_end: 752,
            v_total: 525,
            v_sync_start: 490,
            v_sync_end: 492,
            pixel_clock_khz: 25_175,
            hsync_pos: false,
            vsync_pos: false,
            interlaced: false,
            vic: 1,
            aspect_16_9: false,
            source: ModeSource::Established,
        });
    }
    if base[35] & 0x01 != 0 {
        modes.push(DisplayMode {
            width: 800,
            height: 600,
            h_total: 1056,
            h_sync_start: 840,
            h_sync_end: 968,
            v_total: 628,
            v_sync_start: 601,
            v_sync_end: 605,
            pixel_clock_khz: 40_000,
            hsync_pos: true,
            vsync_pos: true,
            interlaced: false,
            vic: 0,
            aspect_16_9: false,
            source: ModeSource::Established,
        });
    }
    if base[36] & 0x08 != 0 {
        modes.push(DisplayMode {
            width: 1024,
            height: 768,
            h_total: 1344,
            h_sync_start: 1048,
            h_sync_end: 1184,
            v_total: 806,
            v_sync_start: 771,
            v_sync_end: 777,
            pixel_clock_khz: 65_000,
            hsync_pos: false,
            vsync_pos: false,
            interlaced: false,
            vic: 0,
            aspect_16_9: false,
            source: ModeSource::Established,
        });
    }

    // Parse CTA-861 extension blocks.
    for blk_idx in 1..blocks {
        let ext = &raw[blk_idx * EDID_BLOCK_LEN..(blk_idx + 1) * EDID_BLOCK_LEN];
        if ext[0] != CTA_EXTENSION_TAG {
            continue;
        }
        let cta_rev = ext[1];
        let dtd_off = usize::from(ext[2]);
        if dtd_off != 0 && !(4..=127).contains(&dtd_off) {
            return Err("invalid CTA-861 DTD offset");
        }
        if cta_rev >= 3 && dtd_off > 4 {
            let mut cur = 4usize;
            while cur < dtd_off {
                let hdr = ext[cur];
                let tag = (hdr >> 5) & 0x07;
                let len = usize::from(hdr & 0x1f);
                let payload_start = cur + 1;
                let next = payload_start
                    .checked_add(len)
                    .filter(|&e| e <= dtd_off)
                    .ok_or("CTA-861 data block exceeds DTD offset")?;
                let payload = &ext[payload_start..next];
                match tag {
                    // Video Data Block: Short Video Descriptors (VICs).
                    2 => {
                        for &svd in payload {
                            let vic = svd & 0x7f;
                            if vic != 0 {
                                vics.push(vic);
                                if let Some(m) = cta_vic_mode(vic) {
                                    modes.push(m);
                                }
                            }
                        }
                    }
                    // Vendor-Specific Data Block: check HDMI 1.4 / 2.0 IEEE OUI.
                    3 if payload.len() >= 3 => {
                        if payload[0..3] == [0x03, 0x0c, 0x00] {
                            hdmi_capable = true;
                            if payload.len() >= 7 && payload[6] != 0 {
                                let tmds = u32::from(payload[6]) * 5_000;
                                max_tmds_khz = max_tmds_khz.min(tmds);
                            }
                        } else if payload[0..3] == [0xd8, 0x5d, 0xc4] {
                            hdmi_capable = true;
                        }
                    }
                    _ => {}
                }
                cur = next;
            }
        }
        if dtd_off >= 4 {
            let mut cur = dtd_off;
            while cur + 18 <= 127 {
                let d = &ext[cur..cur + 18];
                if d[0] == 0 && d[1] == 0 {
                    break;
                }
                if let Some(m) = parse_dtd(d, ModeSource::CtaDtd) {
                    modes.push(m);
                }
                cur += 18;
            }
        }
    }

    Ok(EdidInfo {
        version,
        revision,
        blocks: blocks as u8,
        manufacturer,
        product_code,
        mfg_week,
        mfg_year,
        monitor_name,
        digital_input,
        bpc,
        hdmi_capable,
        max_tmds_khz,
        vics,
        modes,
    })
}

/// Select a progressive RGB 8-bpc HDMI timing advertised by the sink.
/// Prefers 1280x720p60, then a validated lower progressive 60 Hz mode,
/// then 1920x1080p60, then 50 Hz progressive fallback. Never forces an unknown mode.
pub fn select_hdmi_mode(edid: &EdidInfo) -> Result<DisplayMode, &'static str> {
    if !edid.digital_input {
        return Err("analog-only EDID sink rejected");
    }
    if edid.bpc < 8 {
        return Err("sink does not support 8-bpc RGB");
    }
    if !edid.hdmi_capable {
        return Err("DVI-only sink lacks HDMI vendor-specific data block");
    }

    let tmds_cap = edid.max_tmds_khz.min(MAX_SINGLE_LINK_TMDS_KHZ);
    let mut best: Option<(u32, DisplayMode)> = None;

    for &m in &edid.modes {
        if m.interlaced || !m.is_valid_geometry() || m.pixel_clock_khz > tmds_cap {
            continue;
        }
        let r = m.refresh_mhz();
        let is_60 = (59_800..=60_200).contains(&r);
        let is_50 = (49_800..=50_200).contains(&r);
        if !is_60 && !is_50 {
            continue;
        }

        // Lower score = higher priority.
        let tier = if m.width == 1280 && m.height == 720 && is_60 {
            0
        } else if is_60 && m.width <= 1280 && m.height <= 768 {
            // Lower validated 60 Hz mode; prefer larger within <= 720p tier.
            100 + (1280u32.saturating_sub(u32::from(m.width))) / 16
        } else if m.width == 1920 && m.height == 1080 && is_60 {
            300
        } else if is_60 {
            400
        } else if m.width == 1280 && m.height == 720 && is_50 {
            500
        } else if m.width == 1920 && m.height == 1080 && is_50 {
            600
        } else {
            700
        };

        let frac_penalty = if m.is_fractional_60() { 10 } else { 0 };
        let src_penalty = match m.source {
            ModeSource::BaseDtd => 0,
            ModeSource::CtaDtd => 1,
            ModeSource::CtaVic => 2,
            ModeSource::Established => 3,
        };
        let score = tier * 100 + frac_penalty + src_penalty;
        if best.is_none_or(|(b, _)| score < b) {
            best = Some((score, m));
        }
    }

    best.map(|(_, m)| m)
        .ok_or("no supported progressive RGB 8-bpc HDMI mode advertised by sink")
}

/// Build an HDMI 1.4 / CTA-861 AVI InfoFrame Version 2 (3-byte header + checksum + 13 payload bytes).
/// Signals RGB 4:4:4, 8-bpc, Full-Range quantization, explicit picture aspect ratio, and VIC.
pub fn build_avi_infoframe(mode: &DisplayMode) -> [u8; 17] {
    let mut buf = [0u8; 17];
    buf[0] = 0x82; // Type: AVI InfoFrame
    buf[1] = 0x02; // Version 2
    buf[2] = 0x0d; // Length: 13 bytes
    // PB1 (buf[4]): Y=00 (RGB), A0=1 (Active Format Information Present), B=00, S=00
    buf[4] = 0x10;
    // PB2 (buf[5]): C=00 (No Data), M=10 (16:9) or 01 (4:3), R=1000 (Same as coded frame aspect)
    let m_bits = if mode.aspect_16_9 { 0x20 } else { 0x10 };
    buf[5] = m_bits | 0x08;
    // PB3 (buf[6]): ITC=0, EC=000, Q=10 (Full Range RGB 0..255), SC=00
    buf[6] = 0x08;
    // PB4 (buf[7]): VIC (0..=127)
    buf[7] = mode.vic & 0x7f;
    // Checksum at buf[3] such that sum(buf[0..17]) mod 256 == 0.
    let sum = buf.iter().copied().fold(0u8, u8::wrapping_add);
    buf[3] = 0u8.wrapping_sub(sum);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finalize_block(blk: &mut [u8; 128]) {
        blk[127] = 0;
        let sum = blk[..127].iter().copied().fold(0u8, u8::wrapping_add);
        blk[127] = 0u8.wrapping_sub(sum);
    }

    fn write_dtd(dst: &mut [u8], m: &DisplayMode) {
        let clk = (m.pixel_clock_khz / 10) as u16;
        dst[0..2].copy_from_slice(&clk.to_le_bytes());
        let hb = m.h_blank();
        let vb = m.v_blank();
        dst[2] = (m.width & 0xff) as u8;
        dst[3] = (hb & 0xff) as u8;
        dst[4] = (((m.width >> 8) as u8) << 4) | ((hb >> 8) as u8 & 0x0f);
        dst[5] = (m.height & 0xff) as u8;
        dst[6] = (vb & 0xff) as u8;
        dst[7] = (((m.height >> 8) as u8) << 4) | ((vb >> 8) as u8 & 0x0f);
        let hso = m.h_sync_offset();
        let hsw = m.h_sync_width();
        let vso = m.v_sync_offset();
        let vsw = m.v_sync_width();
        dst[8] = (hso & 0xff) as u8;
        dst[9] = (hsw & 0xff) as u8;
        dst[10] = (((vso & 0x0f) as u8) << 4) | ((vsw & 0x0f) as u8);
        dst[11] = ((((hso >> 8) & 0x03) as u8) << 6)
            | ((((hsw >> 8) & 0x03) as u8) << 4)
            | ((((vso >> 4) & 0x03) as u8) << 2)
            | (((vsw >> 4) & 0x03) as u8);
        dst[17] = 0x18
            | if m.interlaced { 0x80 } else { 0 }
            | if m.vsync_pos { 0x04 } else { 0 }
            | if m.hsync_pos { 0x02 } else { 0 };
    }

    fn synthetic_hdmi_edid(vics: &[u8], base_dtd: Option<DisplayMode>, hdmi_vsdb: bool) -> Vec<u8> {
        let mut b0 = [0u8; 128];
        b0[..8].copy_from_slice(&EDID_HEADER);
        // Manufacturer "DEL" -> D=4, E=5, L=12 => (4<<10)|(5<<5)|12 = 0x10ac
        b0[8..10].copy_from_slice(&0x10acu16.to_be_bytes());
        b0[10..12].copy_from_slice(&0x4201u16.to_le_bytes());
        b0[16] = 10;
        b0[17] = 34; // 2024
        b0[18] = 1;
        b0[19] = 4;
        b0[20] = 0xa5; // Digital, 8-bpc, HDMI-a
        if let Some(m) = base_dtd {
            write_dtd(&mut b0[54..72], &m);
        }
        // Monitor name descriptor in slot 1
        b0[72..77].copy_from_slice(&[0, 0, 0, 0xfc, 0]);
        b0[77..86].copy_from_slice(b"SAEOS MON");
        b0[86] = 0x0a;
        b0[126] = 1; // 1 extension block
        finalize_block(&mut b0);

        let mut b1 = [0u8; 128];
        b1[0] = CTA_EXTENSION_TAG;
        b1[1] = 3;
        let mut cur = 4usize;
        if !vics.is_empty() {
            b1[cur] = (2 << 5) | (vics.len() as u8);
            cur += 1;
            for &v in vics {
                b1[cur] = v;
                cur += 1;
            }
        }
        if hdmi_vsdb {
            b1[cur] = (3 << 5) | 7;
            b1[cur + 1..cur + 8].copy_from_slice(&[0x03, 0x0c, 0x00, 0x10, 0x00, 0x00, 33]); // 165 MHz
            cur += 8;
        }
        b1[2] = cur as u8;
        finalize_block(&mut b1);

        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&b0);
        out.extend_from_slice(&b1);
        out
    }

    #[test]
    fn prefers_720p60_and_distinguishes_fractional_rate() {
        let m1080 = cta_vic_mode(16).unwrap();
        let raw = synthetic_hdmi_edid(&[16, 4, 1], Some(m1080), true);
        let edid = parse(&raw).unwrap();
        assert_eq!(edid.manufacturer_str(), "DEL");
        assert_eq!(edid.monitor_name, "SAEOS MON");
        assert!(edid.hdmi_capable);
        let chosen = select_hdmi_mode(&edid).unwrap();
        assert_eq!((chosen.width, chosen.height, chosen.vic), (1280, 720, 4));
        assert_eq!(chosen.refresh_mhz(), 60_000);
        assert!(!chosen.is_fractional_60());

        // Fractional 59.94 Hz 720p DTD (74.18 MHz) vs integer 60.00 Hz (74.25 MHz)
        let mut frac = cta_vic_mode(4).unwrap();
        frac.pixel_clock_khz = 74_180;
        assert!(frac.is_fractional_60());
        assert_eq!(frac.refresh_mhz(), 59_943);

        let raw_frac = synthetic_hdmi_edid(&[], Some(frac), true);
        let edid_frac = parse(&raw_frac).unwrap();
        let chosen_frac = select_hdmi_mode(&edid_frac).unwrap();
        assert!(chosen_frac.is_fractional_60());

        // AVI InfoFrame checksum and fields
        let avi = build_avi_infoframe(&chosen);
        assert_eq!(avi.iter().copied().fold(0u8, u8::wrapping_add), 0);
        assert_eq!(avi[0], 0x82);
        assert_eq!(avi[7], 4);
    }

    #[test]
    fn falls_back_to_lower_60hz_then_1080p60() {
        // Lower mode (640x480p60) preferred over 1080p60 when 720p60 absent
        let raw_low = synthetic_hdmi_edid(&[16, 1], None, true);
        let chosen_low = select_hdmi_mode(&parse(&raw_low).unwrap()).unwrap();
        assert_eq!((chosen_low.width, chosen_low.height), (640, 480));

        // 1080p60 selected when neither 720p60 nor lower mode is present
        let raw_1080 = synthetic_hdmi_edid(&[16], None, true);
        let chosen_1080 = select_hdmi_mode(&parse(&raw_1080).unwrap()).unwrap();
        assert_eq!(
            (chosen_1080.width, chosen_1080.height, chosen_1080.vic),
            (1920, 1080, 16)
        );
    }

    #[test]
    fn rejects_malformed_truncated_dvi_only_and_interlaced_edids() {
        // Empty / truncated
        assert!(parse(&[]).is_err());
        assert!(parse(&[0u8; 64]).is_err());

        // Bad checksum
        let mut bad_cs = synthetic_hdmi_edid(&[4], None, true);
        bad_cs[100] ^= 0x01;
        assert!(parse(&bad_cs).is_err());

        // Bad header
        let mut bad_hdr = synthetic_hdmi_edid(&[4], None, true);
        bad_hdr[0] = 0xff;
        assert!(parse(&bad_hdr).is_err());

        // Extension count mismatch
        let mut trunc = synthetic_hdmi_edid(&[4], None, true);
        trunc.truncate(128);
        assert!(parse(&trunc).is_err());

        // DVI-only sink (no HDMI VSDB)
        let dvi_only = synthetic_hdmi_edid(&[4], Some(cta_vic_mode(4).unwrap()), false);
        let edid_dvi = parse(&dvi_only).unwrap();
        assert!(!edid_dvi.hdmi_capable);
        assert!(select_hdmi_mode(&edid_dvi).is_err());

        // Interlaced-only sink -> rejected (never force unknown mode)
        let mut interlaced = cta_vic_mode(16).unwrap();
        interlaced.interlaced = true;
        let raw_i = synthetic_hdmi_edid(&[], Some(interlaced), true);
        assert!(select_hdmi_mode(&parse(&raw_i).unwrap()).is_err());

        // Analog-only sink -> rejected
        let mut analog = synthetic_hdmi_edid(&[4], None, true);
        analog[20] = 0x00;
        let mut b0: [u8; 128] = analog[..128].try_into().unwrap();
        finalize_block(&mut b0);
        analog[..128].copy_from_slice(&b0);
        assert!(select_hdmi_mode(&parse(&analog).unwrap()).is_err());

        // Over-clocked 4K-only DTD (>165 MHz single-link TMDS) -> rejected
        let mut uhd = cta_vic_mode(16).unwrap();
        uhd.width = 3840;
        uhd.height = 2160;
        uhd.h_total = 4400;
        uhd.v_total = 2250;
        uhd.pixel_clock_khz = 297_000;
        let raw_4k = synthetic_hdmi_edid(&[], Some(uhd), true);
        assert!(select_hdmi_mode(&parse(&raw_4k).unwrap()).is_err());
    }
}
