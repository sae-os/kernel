//! Polaris10 DCE 11.2 display controller programming, test-card staging,
//! synchronous VBlank-locked page flipping, and reverse-order teardown.
//!
//! Register offsets and sequences verified against Linux v6.12 `dce_v11_0.c`,
//! `dce_11_0_{d,sh_mask}.h`, and `target/stage7/a1/vbios.rom`.

use super::{
    atom_exec::AtomVm,
    atombios::{AtomBios, HdmiRoute},
    dce_atom,
    edid::{DisplayMode, build_avi_infoframe},
    gart::{Res, Session},
    ih,
    packets::{DST, SRC},
    scanout::{self, ChunkIter, GUARD_BYTES, MAX_SDMA_CHUNK_BYTES, ScanoutLayout},
    sdma,
};
use crate::time::tsc;
use alloc::vec::Vec;

// CRTC0 / DCP0 / LB0 / FMT0 register DWORD indices (DCE 11.2).
const VGA_RENDER_CONTROL: u64 = 0xc0;
const VGA_HDP_CONTROL: u64 = 0xca;
const D1VGA_CONTROL: u64 = 0xcc;
const DCI_CLK_CNTL: u64 = 0x319;
const PIPE0_DMIF_BUFFER_CONTROL: u64 = 0x321;

const GRPH_ENABLE: u64 = 0x1a00;
const GRPH_CONTROL: u64 = 0x1a01;
const GRPH_LUT_10BIT_BYPASS: u64 = 0x1a02;
const GRPH_SWAP_CNTL: u64 = 0x1a03;
const GRPH_PRIMARY_SURFACE_ADDRESS: u64 = 0x1a04;
const GRPH_SECONDARY_SURFACE_ADDRESS: u64 = 0x1a05;
const GRPH_PITCH: u64 = 0x1a06;
const GRPH_PRIMARY_SURFACE_ADDRESS_HIGH: u64 = 0x1a07;
const GRPH_SECONDARY_SURFACE_ADDRESS_HIGH: u64 = 0x1a08;
const GRPH_SURFACE_OFFSET_X: u64 = 0x1a09;
const GRPH_SURFACE_OFFSET_Y: u64 = 0x1a0a;
const GRPH_X_START: u64 = 0x1a0b;
const GRPH_Y_START: u64 = 0x1a0c;
const GRPH_X_END: u64 = 0x1a0d;
const GRPH_Y_END: u64 = 0x1a0e;
const INPUT_GAMMA_CONTROL: u64 = 0x1a10;
const GRPH_UPDATE: u64 = 0x1a11;
const GRPH_FLIP_CONTROL: u64 = 0x1a12;
const GRPH_INTERRUPT_STATUS: u64 = 0x1a16;
const GRPH_INTERRUPT_CONTROL: u64 = 0x1a17;
const PRESCALE_GRPH_CONTROL: u64 = 0x1a2d;
const PRESCALE_VALUES_GRPH_R: u64 = 0x1a2e;
const PRESCALE_VALUES_GRPH_G: u64 = 0x1a2f;
const PRESCALE_VALUES_GRPH_B: u64 = 0x1a30;
const INPUT_CSC_CONTROL: u64 = 0x1a35;
const OUTPUT_CSC_CONTROL: u64 = 0x1a3c;
const DENORM_CONTROL: u64 = 0x1a50;
const DEGAMMA_CONTROL: u64 = 0x1a58;
const GAMUT_REMAP_CONTROL: u64 = 0x1a59;
const CUR_CONTROL: u64 = 0x1a66;
const REGAMMA_CONTROL: u64 = 0x1aa0;
const GRPH_XDMA_CACHE_UNDERFLOW_DET_STATUS: u64 = 0x1abf;

const LB_DATA_FORMAT: u64 = 0x1ac0;
const LB_MEMORY_CTRL: u64 = 0x1ac1;
const LB_DESKTOP_HEIGHT: u64 = 0x1ac3;
const LB_INTERRUPT_MASK: u64 = 0x1ac8;
const LB_VBLANK_STATUS: u64 = 0x1acb;
const DCFE_CLOCK_CONTROL: u64 = 0x1b00;
const DCFE_MEM_PWR_CTRL: u64 = 0x1b03;
const DPG_PIPE_ARBITRATION_CONTROL1: u64 = 0x1b30;

const VIEWPORT_START: u64 = 0x1b5c;
const VIEWPORT_SIZE: u64 = 0x1b5d;
const BLND_UNDERFLOW_INTERRUPT: u64 = 0x1b71;
const CRTC_CONTROL: u64 = 0x1b9c;
const CRTC_BLANK_CONTROL: u64 = 0x1b9d;
const CRTC_STATUS: u64 = 0x1ba3;
const CRTC_STATUS_POSITION: u64 = 0x1ba4;
const CRTC_STATUS_FRAME_COUNT: u64 = 0x1ba6;
const CRTC_UPDATE_LOCK: u64 = 0x1bb5;
const CRTC_DOUBLE_BUFFER_CONTROL: u64 = 0x1bb6;
const CRTC_MASTER_UPDATE_LOCK: u64 = 0x1bbd;
const CRTC_MASTER_UPDATE_MODE: u64 = 0x1bbe;
const FMT_BIT_DEPTH_CONTROL: u64 = 0x1bf2;

// DIG / AFMT / HDMI base offsets (add `route.dig_reg_offset`!).
const HDMI_CONTROL_BASE: u64 = 0x4a09;
const HDMI_VBI_PACKET_CONTROL_BASE: u64 = 0x4a0d;
const HDMI_INFOFRAME_CONTROL0_BASE: u64 = 0x4a0e;
const HDMI_INFOFRAME_CONTROL1_BASE: u64 = 0x4a0f;
const HDMI_GC_BASE: u64 = 0x4a13;
const AFMT_AVI_INFO0_BASE: u64 = 0x4a1e;
const AFMT_AVI_INFO1_BASE: u64 = 0x4a1f;
const AFMT_AVI_INFO2_BASE: u64 = 0x4a20;
const AFMT_AVI_INFO3_BASE: u64 = 0x4a21;
const DIG_BE_EN_CNTL_BASE: u64 = 0x4a48;

/// All 6 DCE 11.2 CRTC_CONTROL register DWORD indices for active-owner checks.
pub const CRTC_CONTROL_REGS: [u32; 6] = [0x1b9c, 0x1d9c, 0x1f9c, 0x419c, 0x439c, 0x459c];

/// Convert one RGBA8 pixel (`[r, g, b, a]`) to little-endian XRGB8888 (`0x00RR_GGBB`).
pub const fn rgba8_to_xrgb8888(rgba: [u8; 4]) -> u32 {
    (rgba[2] as u32) | ((rgba[1] as u32) << 8) | ((rgba[0] as u32) << 16)
}

/// Pack RGB channels into little-endian XRGB8888 (`0x00RR_GGBB`).
pub const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    (b as u32) | ((g as u32) << 8) | ((r as u32) << 16)
}

/// Verify no other DCE CRTC (CRTC0..5) is currently active before taking display ownership.
/// Let CRTC0 show `target` from the next VBlank on.
pub fn show_surface(
    s: &Session<'_>,
    target: scanout::SurfaceAddress,
    pitch_pixels: u32,
) -> Res<()> {
    s.change(GRPH_FLIP_CONTROL, 0x11, 0x20)?;
    s.write(GRPH_PITCH, pitch_pixels)?;
    s.write(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH, target.high32)?;
    s.write(GRPH_PRIMARY_SURFACE_ADDRESS, target.low32)?;
    s.read(GRPH_PRIMARY_SURFACE_ADDRESS).map(|_| ())
}

pub fn assert_all_crtcs_idle(s: &Session<'_>) -> Res<()> {
    for (idx, &reg) in CRTC_CONTROL_REGS.iter().enumerate() {
        let v = s.read(u64::from(reg))?;
        if v & 0x10001 != 0 {
            crate::kerror!("amdgpu: CRTC{} already active ({:#x})", idx, v);
            return Err("pre-existing active CRTC owner");
        }
    }
    Ok(())
}

/// Optional 3-panel Stage 6 GFX8 hardware-rendered triangles (each 128x96 RGBA8)
/// to composite directly onto the live HDMI scanout surface.
pub struct RenderedPanels<'a> {
    pub rgb: &'a [u8],
    pub tex0: &'a [u8],
    pub tex1: &'a [u8],
}

/// Deterministic XRGB8888 test card pixel generator for `(x, y)` on a `width x height`
/// surface. Features:
/// - 4 px crisp white border around all edges
/// - 4 distinct colored corner target squares (R/G/B/Y)
/// - Unique `run_id` high-contrast stripe across the top band
/// - 8 SMPTE-like RGB/CMY color bars in the main body (or 3 hardware-rendered
///   Stage 6 triangles centered over a dark slate frame when `panels` is `Some`)
/// - Moving bright animation bar in the bottom band driven by `anim_step`
pub fn test_card_pixel(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    run_id: u32,
    anim_step: u32,
    panels: Option<&RenderedPanels<'_>>,
) -> u32 {
    // 1. Crisp 4-pixel white outer border.
    if x < 4 || x + 4 >= width || y < 4 || y + 4 >= height {
        return rgb(245, 245, 245);
    }

    // 2. 4 distinct 36x36 corner marks (inset by border).
    let corner = 36u32;
    let in_left = x >= 6 && x < 6 + corner;
    let in_right = x + 6 + corner >= width && x + 6 < width;
    let in_top = y >= 6 && y < 6 + corner;
    let in_bot = y + 6 + corner >= height && y + 6 < height;
    if (in_left || in_right) && (in_top || in_bot) {
        let lx = if in_left {
            x - 6
        } else {
            x - (width - 6 - corner)
        };
        let ly = if in_top {
            y - 6
        } else {
            y - (height - 6 - corner)
        };
        if lx < 4 || lx + 4 >= corner || ly < 4 || ly + 4 >= corner {
            return rgb(255, 255, 255);
        }
        return match (in_top, in_left) {
            (true, true) => rgb(235, 40, 40),    // Top-left: Red
            (true, false) => rgb(40, 220, 60),   // Top-right: Green
            (false, true) => rgb(45, 110, 245),  // Bottom-left: Blue
            (false, false) => rgb(245, 210, 35), // Bottom-right: Yellow
        };
    }

    // 3. Top unique run-ID color & bit stripe (y in 10..42, between corners).
    if (10..42).contains(&y) && x >= 52 && x + 52 < width {
        let span = width - 104;
        let bit = ((x - 52) * 16) / span;
        let set = ((run_id >> (bit & 15)) & 1) != 0;
        let r = ((run_id >> 16) & 0xff) as u8 | 0x40;
        let g = ((run_id >> 8) & 0xff) as u8 | 0x40;
        let b = (run_id & 0xff) as u8 | 0x40;
        if y < 22 {
            return rgb(r, g, b);
        }
        return if set {
            rgb(255, 255, 255)
        } else {
            rgb(24, 30, 42)
        };
    }

    // 4. Bottom animated flip marker strip (last 48..12 px from bottom).
    let anim_top = height.saturating_sub(48);
    let anim_bot = height.saturating_sub(12);
    if y >= anim_top && y < anim_bot && x >= 52 && x + 52 < width {
        let span = width - 104;
        let bar_w = (span / 10).max(48);
        let travel = span.saturating_sub(bar_w).max(1);
        let pos = (anim_step.wrapping_mul(11)) % travel;
        let rel_x = x - 52;
        if rel_x >= pos && rel_x < pos + bar_w {
            return if anim_step & 1 == 0 {
                rgb(0, 245, 255)
            } else {
                rgb(255, 220, 40)
            };
        }
        return rgb(28, 34, 48);
    }

    // 5. Main interior: either 3 real Stage 6 GFX8 triangles or 8 color bars.
    if let Some(p) = panels {
        // Aspect-preserving integer scale so all 3 128x96 panels fit cleanly side-by-side.
        let scale: u32 = if width >= 1700 && height >= 900 {
            4
        } else if width >= 1240 && height >= 600 {
            3
        } else if width >= 820 && height >= 480 {
            2
        } else {
            1
        };
        let pw = 128 * scale;
        let ph = 96 * scale;
        let gap = 20u32;
        let total_w = 3 * pw + 2 * gap;
        let ox = width.saturating_sub(total_w) / 2;
        let oy = height.saturating_sub(ph) / 2;
        if y >= oy && y < oy + ph && x >= ox && x < ox + total_w {
            let rx = x - ox;
            let stride = pw + gap;
            let idx = rx / stride;
            let local_x = rx % stride;
            if idx < 3 && local_x < pw {
                let src = match idx {
                    0 => p.rgb,
                    1 => p.tex0,
                    _ => p.tex1,
                };
                let sx = (local_x / scale) as usize;
                let sy = ((y - oy) / scale) as usize;
                let off = (sy * 128 + sx) * 4;
                if off + 4 <= src.len() {
                    return rgba8_to_xrgb8888([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                }
            }
        }
        // Subtle checkerboard frame around the hardware-rendered panels.
        return if ((x >> 5) ^ (y >> 5)) & 1 == 0 {
            rgb(18, 22, 34)
        } else {
            rgb(26, 32, 46)
        };
    }

    // 8 standard color bars across the middle body.
    const BARS: [u32; 8] = [
        rgb(235, 235, 235), // White
        rgb(235, 235, 20),  // Yellow
        rgb(20, 235, 235),  // Cyan
        rgb(20, 210, 20),   // Green
        rgb(225, 25, 225),  // Magenta
        rgb(230, 25, 25),   // Red
        rgb(25, 45, 235),   // Blue
        rgb(20, 20, 24),    // Dark black
    ];
    let bar = ((x * 8) / width).min(7) as usize;
    BARS[bar]
}

/// Write and verify all 3 scanout VRAM guard pages via SDMA0.
pub fn init_guard_pages(s: &mut Session<'_>, layout: &ScanoutLayout) -> Res<()> {
    for (id, gpu_addr) in layout.guard_addrs().into_iter().enumerate() {
        s.src.sync_for_cpu();
        let slice = &mut s.src.as_mut_slice()[..GUARD_BYTES as usize];
        for (w, chunk) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            chunk.copy_from_slice(&scanout::guard_word(id as u32, w as u32).to_le_bytes());
        }
        s.src.sync_for_device();
        sdma::copy_polled(s, SRC, gpu_addr, GUARD_BYTES as usize)?;
    }
    verify_guard_pages(s, layout)
}

/// Read back and verify all 3 scanout VRAM guard pages via SDMA0.
pub fn verify_guard_pages(s: &mut Session<'_>, layout: &ScanoutLayout) -> Res<()> {
    for (id, gpu_addr) in layout.guard_addrs().into_iter().enumerate() {
        s.dst.sync_for_cpu();
        s.dst.as_mut_slice()[..GUARD_BYTES as usize].fill(0x5a);
        s.dst.sync_for_device();
        sdma::copy_polled(s, gpu_addr, DST, GUARD_BYTES as usize)?;
        s.dst.sync_for_cpu();
        let slice = &s.dst.as_slice()[..GUARD_BYTES as usize];
        for (w, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
            let got = u32::from_le_bytes(*chunk);
            let want = scanout::guard_word(id as u32, w as u32);
            if got != want {
                crate::kerror!(
                    "amdgpu: scanout guard {} corrupted at word {} got={:#x} want={:#x}",
                    id,
                    w,
                    got,
                    want
                );
                return Err("scanout guard page corrupted");
            }
        }
    }
    Ok(())
}

/// Stage a full XRGB8888 surface into scanout buffer `buf_index` (0=front, 1=back)
/// using bounded 64 KiB SDMA0 chunks from the existing VT-d-translated host `SRC`.
pub fn stage_full_surface(
    s: &mut Session<'_>,
    layout: &ScanoutLayout,
    buf_index: usize,
    run_id: u32,
    anim_step: u32,
    panels: Option<&RenderedPanels<'_>>,
) -> Res<()> {
    let dst_base = layout.buffer_addr(buf_index).gpu_addr;
    let width = u32::from(layout.width);
    let height = u32::from(layout.height);
    let pitch_bytes = layout.pitch_bytes as usize;
    let rows_per_chunk = (MAX_SDMA_CHUNK_BYTES / pitch_bytes).max(1);

    let mut y = 0u32;
    while y < height {
        let rows = (height - y).min(rows_per_chunk as u32);
        let bytes = (rows as usize) * pitch_bytes;
        s.src.sync_for_cpu();
        let buf = &mut s.src.as_mut_slice()[..bytes];
        for dy in 0..rows {
            let row_y = y + dy;
            let row_off = (dy as usize) * pitch_bytes;
            let row = &mut buf[row_off..row_off + pitch_bytes];
            for x in 0..width {
                let px = test_card_pixel(x, row_y, width, height, run_id, anim_step, panels);
                let p_off = (x as usize) * 4;
                row[p_off..p_off + 4].copy_from_slice(&px.to_le_bytes());
            }
            if (width as usize) * 4 < pitch_bytes {
                row[(width as usize) * 4..].fill(0);
            }
        }
        s.src.sync_for_device();
        let vram_off = u64::from(y) * u64::from(layout.pitch_bytes);
        sdma::copy_polled(s, SRC, dst_base + vram_off, bytes)?;
        y += rows;
    }
    Ok(())
}

/// Fast update of only the bottom animated flip-marker strip (36 rows) in
/// buffer `buf_index`, keeping 60 Hz animation well inside a single frame budget.
pub fn update_anim_strip(
    s: &mut Session<'_>,
    layout: &ScanoutLayout,
    buf_index: usize,
    run_id: u32,
    anim_step: u32,
) -> Res<()> {
    let dst_base = layout.buffer_addr(buf_index).gpu_addr;
    let width = u32::from(layout.width);
    let height = u32::from(layout.height);
    let pitch_bytes = layout.pitch_bytes as usize;
    let y_start = height.saturating_sub(48);
    let y_end = height.saturating_sub(12);
    let rows_per_chunk = (MAX_SDMA_CHUNK_BYTES / pitch_bytes).max(1);

    let mut y = y_start;
    while y < y_end {
        let rows = (y_end - y).min(rows_per_chunk as u32);
        let bytes = (rows as usize) * pitch_bytes;
        s.src.sync_for_cpu();
        let buf = &mut s.src.as_mut_slice()[..bytes];
        for dy in 0..rows {
            let row_y = y + dy;
            let row_off = (dy as usize) * pitch_bytes;
            let row = &mut buf[row_off..row_off + pitch_bytes];
            for x in 0..width {
                let px = test_card_pixel(x, row_y, width, height, run_id, anim_step, None);
                let p_off = (x as usize) * 4;
                row[p_off..p_off + 4].copy_from_slice(&px.to_le_bytes());
            }
            if (width as usize) * 4 < pitch_bytes {
                row[(width as usize) * 4..].fill(0);
            }
        }
        s.src.sync_for_device();
        let vram_off = u64::from(y) * u64::from(layout.pitch_bytes);
        sdma::copy_polled(s, SRC, dst_base + vram_off, bytes)?;
        y += rows;
    }
    Ok(())
}

/// Read back and verify sampled scanlines of buffer `buf_index` via SDMA0
/// (used by `hdmi-scanout` to prove bit-exact VRAM scanout staging).
pub fn verify_surface_samples(
    s: &mut Session<'_>,
    layout: &ScanoutLayout,
    buf_index: usize,
    run_id: u32,
    anim_step: u32,
    panels: Option<&RenderedPanels<'_>>,
) -> Res<()> {
    let base = layout.buffer_addr(buf_index).gpu_addr;
    let width = u32::from(layout.width);
    let height = u32::from(layout.height);
    let pitch_bytes = layout.pitch_bytes as usize;
    let sample_rows = [0u32, 16, 28, height / 2, height - 30, height - 1];
    for &row_y in &sample_rows {
        s.dst.sync_for_cpu();
        s.dst.as_mut_slice()[..pitch_bytes].fill(0x5a);
        s.dst.sync_for_device();
        let vram_off = u64::from(row_y) * u64::from(layout.pitch_bytes);
        sdma::copy_polled(s, base + vram_off, DST, pitch_bytes)?;
        s.dst.sync_for_cpu();
        let row = &s.dst.as_slice()[..pitch_bytes];
        for x in 0..width {
            let p_off = (x as usize) * 4;
            let got =
                u32::from_le_bytes([row[p_off], row[p_off + 1], row[p_off + 2], row[p_off + 3]]);
            let want = test_card_pixel(x, row_y, width, height, run_id, anim_step, panels);
            if got != want {
                crate::kerror!(
                    "amdgpu: scanout sample mismatch buf={} ({},{}) got={:#x} want={:#x}",
                    buf_index,
                    x,
                    row_y,
                    got,
                    want
                );
                return Err("scanout sample verification failed");
            }
        }
    }
    Ok(())
}

/// Verify ChunkIter covers the full surface cleanly (used for telemetry).
pub fn surface_chunk_count(layout: &ScanoutLayout) -> Res<usize> {
    Ok(ChunkIter::new(layout.raw_bytes, MAX_SDMA_CHUNK_BYTES)?.count())
}

/// Live DCE 11.2 CRTC0 + DIG/HDMI pipeline state.
pub struct ActivePipe {
    pub route: HdmiRoute,
    pub mode: DisplayMode,
    pub layout: ScanoutLayout,
    pub active_buf: usize,
    pub enabled: bool,
}

impl ActivePipe {
    fn program_lut_and_color_bypass(s: &Session<'_>) -> Res<()> {
        // Match Linux 6.12 DC (`dce_ipp.c` + `dce_transform.c` + live `polaris-ref` dump):
        // bypass the power-gated legacy 256-entry LUT SRAM (`GRPH_INPUT_GAMMA_MODE=1`) and
        // normalize 8-bpc XRGB8888 through fixed-point prescale (`256/255 = 0x2020`) into
        // the 30-bpp line buffer (`DENORM_MODE=3`, `1023/1024`).
        s.write(DCFE_MEM_PWR_CTRL, 0)?;
        s.write(INPUT_CSC_CONTROL, 0)?;
        s.write(PRESCALE_GRPH_CONTROL, 0x10)?; // bypass while updating scale/bias
        s.write(PRESCALE_VALUES_GRPH_R, 0x2020_0000)?;
        s.write(PRESCALE_VALUES_GRPH_G, 0x2020_0000)?;
        s.write(PRESCALE_VALUES_GRPH_B, 0x2020_0000)?;
        s.write(PRESCALE_GRPH_CONTROL, 0)?; // GRPH_PRESCALE_BYPASS=0, fixed unsigned
        s.write(INPUT_GAMMA_CONTROL, 1)?; // GRPH_INPUT_GAMMA_MODE=1 (bypass legacy LUT)

        s.write(DEGAMMA_CONTROL, 0)?;
        s.write(GAMUT_REMAP_CONTROL, 0)?;
        s.write(REGAMMA_CONTROL, 0)?;
        s.write(OUTPUT_CSC_CONTROL, 0)?;
        s.write(DENORM_CONTROL, 3)?; // DENORM_MODE=3 (1023/1024 for 30-bpp LB)
        Ok(())
    }

    fn program_lb_and_dmif(s: &Session<'_>, mode: &DisplayMode, enable: bool) -> Res<()> {
        let (mem_cfg, buf_alloc) = if !enable {
            (1u32, 0u32)
        } else if mode.width < 1920 {
            (1u32, 2u32)
        } else {
            (2u32, 2u32)
        };
        // PIXEL_DEPTH=0 (30-bpp), PIXEL_EXPAN_MODE=1, INTERLEAVE_EN=0 (matches Linux 6.12 DC).
        s.write(LB_DATA_FORMAT, 0x4)?;
        s.change(LB_MEMORY_CTRL, 0x3 << 20, mem_cfg << 20)?;
        s.change(PIPE0_DMIF_BUFFER_CONTROL, 0x7, buf_alloc)?;
        s.wait(PIPE0_DMIF_BUFFER_CONTROL, 0x10, 0x10)?;
        if enable && mode.pixel_clock_khz != 0 {
            let pix_dur = 1_000_000_000u32 / mode.pixel_clock_khz;
            s.write(DPG_PIPE_ARBITRATION_CONTROL1, pix_dur)?;
        }
        Ok(())
    }

    fn program_grph(s: &Session<'_>, mode: &DisplayMode, layout: &ScanoutLayout) -> Res<()> {
        // Ensure DCFE0 clock is enabled, disable VGA decode on CRTC0 and hardware cursor.
        s.change(DCFE_CLOCK_CONTROL, 0, 1 << 31)?;
        s.write(D1VGA_CONTROL, 0)?;
        s.write(CUR_CONTROL, 0)?;

        // Match Linux dce_v11_0_crtc_do_set_base: VBlank sync flips + pending mode.
        s.change(GRPH_UPDATE, 1 << 16, 0)?;
        s.change(GRPH_FLIP_CONTROL, 0x11, 0x20)?; // H_RETRACE=0, IMMEDIATE=0, PENDING_MODE=1

        let surf = layout.front;
        s.write(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH, surf.high32)?;
        s.write(GRPH_SECONDARY_SURFACE_ADDRESS_HIGH, surf.high32)?;
        s.write(GRPH_PRIMARY_SURFACE_ADDRESS, surf.low32)?;
        s.write(GRPH_SECONDARY_SURFACE_ADDRESS, surf.low32)?;

        // Linear XRGB8888: GRPH_DEPTH=2, GRPH_FORMAT=0, ARRAY_MODE=0, COLOR_EXPANSION_MODE=1.
        s.write(GRPH_CONTROL, 0x8000_0002)?;
        s.write(GRPH_SWAP_CNTL, 0)?;
        s.change(GRPH_LUT_10BIT_BYPASS, 0x100, 0)?;

        s.write(GRPH_SURFACE_OFFSET_X, 0)?;
        s.write(GRPH_SURFACE_OFFSET_Y, 0)?;
        s.write(GRPH_X_START, 0)?;
        s.write(GRPH_Y_START, 0)?;
        s.write(GRPH_X_END, u32::from(layout.width))?;
        s.write(GRPH_Y_END, u32::from(layout.height))?;
        s.write(GRPH_PITCH, layout.pitch_pixels)?;
        s.write(GRPH_ENABLE, 1)?;

        s.write(LB_DESKTOP_HEIGHT, u32::from(layout.height))?;
        s.write(VIEWPORT_START, 0)?;
        s.write(
            VIEWPORT_SIZE,
            (u32::from(mode.width) << 16) | u32::from(mode.height),
        )?;
        s.write(CRTC_DOUBLE_BUFFER_CONTROL, 0x0001_0000)?;
        s.write(CRTC_MASTER_UPDATE_MODE, 0)?;

        // Clear any pre-existing underflow latches.
        s.write(BLND_UNDERFLOW_INTERRUPT, 0x100)?;
        Ok(())
    }

    fn program_hdmi_afmt(s: &Session<'_>, route: &HdmiRoute, mode: &DisplayMode) -> Res<()> {
        let dig = u64::from(route.dig_reg_offset);
        // Linux Polaris10 DCE golden settings.
        s.change(DCI_CLK_CNTL, 0x80, 0)?;
        s.change(HDMI_CONTROL_BASE + dig, 0x313f_031f, 0x0000_0011)?;
        // 8-bpc RGB: disable deep color.
        s.change(HDMI_CONTROL_BASE + dig, 0x3100_0000, 0)?;
        // Send NULL + General Control packets (AVMUTE unset).
        s.change(HDMI_VBI_PACKET_CONTROL_BASE + dig, 0, 0x31)?;
        s.write(HDMI_GC_BASE + dig, 0)?;

        // Program AVI InfoFrame v2 (progressive RGB 8-bpc, VIC, aspect ratio).
        let avi = build_avi_infoframe(mode);
        let f = &avi[3..17];
        s.write(
            AFMT_AVI_INFO0_BASE + dig,
            u32::from(f[0])
                | (u32::from(f[1]) << 8)
                | (u32::from(f[2]) << 16)
                | (u32::from(f[3]) << 24),
        )?;
        s.write(
            AFMT_AVI_INFO1_BASE + dig,
            u32::from(f[4])
                | (u32::from(f[5]) << 8)
                | (u32::from(f[6]) << 16)
                | (u32::from(f[7]) << 24),
        )?;
        s.write(
            AFMT_AVI_INFO2_BASE + dig,
            u32::from(f[8])
                | (u32::from(f[9]) << 8)
                | (u32::from(f[10]) << 16)
                | (u32::from(f[11]) << 24),
        )?;
        s.write(
            AFMT_AVI_INFO3_BASE + dig,
            u32::from(f[12]) | (u32::from(f[13]) << 8) | (u32::from(avi[1]) << 24),
        )?;

        // Enable continuous AVI InfoFrame transmission on line 2.
        s.change(HDMI_INFOFRAME_CONTROL0_BASE + dig, 0, 0x3)?;
        s.change(HDMI_INFOFRAME_CONTROL1_BASE + dig, 0x3f, 2)?;
        Ok(())
    }

    /// Bring up CRTC0 + GRPH0 + LB0 + DMIF0 + DIG/HDMI + UNIPHY PHY for `mode`
    /// using verified AtomBIOS command tables + direct DCE 11.2 programming.
    pub fn enable(
        s: &Session<'_>,
        rom: &[u8],
        atom: &AtomBios,
        route: HdmiRoute,
        mode: DisplayMode,
        layout: ScanoutLayout,
    ) -> Res<Self> {
        dce_atom::verify_hdmi_cmd_tables(rom, atom)?;
        let mut disp = Self {
            route,
            mode,
            layout,
            active_buf: 0,
            enabled: true,
        };
        if let Err(err) = disp.enable_inner(s, rom, atom) {
            let _ = disp.teardown(s, rom, atom);
            return Err(err);
        }
        Ok(disp)
    }

    fn enable_inner(&mut self, s: &Session<'_>, rom: &[u8], atom: &AtomBios) -> Res<()> {
        let route = self.route;
        let mode = self.mode;
        let layout = self.layout;
        let mut vm = AtomVm::new(rom, atom).map_err(|_| "AtomVM init failed for DCE")?;
        let mut io = super::Bar5AtomIo { window: &s.regs };

        // 0. Match Linux dce_v11_0_hw_init: disable VGA render, init powergating & UNIPHY PHY.
        s.change(VGA_HDP_CONTROL, 0, 0x10)?; // VGA_MEMORY_DISABLE=1
        s.change(VGA_RENDER_CONTROL, 0x30000, 0)?; // VGA_VSTATUS_CNTL=0
        dce_atom::exec_disp_power_gating_init(&mut vm, &mut io)
            .map_err(|_| "EnableDispPowerGating(INIT) failed")?;
        dce_atom::exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &route,
            dce_atom::ATOM_TRANSMITTER_ACTION_INIT,
            0,
        )
        .map_err(|_| "UNIPHYTransmitterControl(INIT) failed")?;

        // 1. Disable display pipe power gating, lock & blank CRTC0.
        dce_atom::exec_disp_power_gating(&mut vm, &mut io, 0, false)
            .map_err(|_| "EnableDispPowerGating(disable) failed")?;
        dce_atom::exec_update_crtc_double_buffer(&mut vm, &mut io, 0, true)
            .map_err(|_| "UpdateCRTC_DoubleBuffer(lock) failed")?;
        dce_atom::exec_blank_crtc(&mut vm, &mut io, 0, true).map_err(|_| "BlankCRTC(1) failed")?;
        dce_atom::exec_enable_crtc(&mut vm, &mut io, 0, false)
            .map_err(|_| "EnableCRTC(0) failed")?;

        // 2. Select CRTC0 -> DIG encoder source and configure 8-bpc FMT.
        dce_atom::exec_select_crtc_source(&mut vm, &mut io, &route, 0)
            .map_err(|_| "SelectCRTC_Source failed")?;
        // FMT_TRUNCATE_EN=1, FMT_TRUNCATE_DEPTH=1 (8-bpc).
        s.write(FMT_BIT_DEPTH_CONTROL, 0x11)?;

        // 3. Program pixel clock PLL, CRTC0 DTD timings, overscan, scaler bypass.
        dce_atom::exec_set_pixel_clock(&mut vm, &mut io, &route, 0, mode.pixel_clock_khz)
            .map_err(|_| "SetPixelClock v1.7 failed")?;
        dce_atom::exec_set_crtc_dtd_timing(&mut vm, &mut io, 0, &mode)
            .map_err(|_| "SetCRTC_UsingDTDTiming v2.3 failed")?;
        dce_atom::exec_set_crtc_overscan(&mut vm, &mut io, 0)
            .map_err(|_| "SetCRTC_OverScan failed")?;
        dce_atom::exec_enable_scaler(&mut vm, &mut io, 0, dce_atom::ATOM_SCALER_DISABLE)
            .map_err(|_| "EnableScaler(0) failed")?;

        // 4. Program LB/DMIF buffers, GRPH linear XRGB8888 surface, and identity LUT.
        Self::program_lb_and_dmif(s, &mode, true)?;
        Self::program_grph(s, &mode, &layout)?;
        Self::program_lut_and_color_bypass(s)?;

        // 5. Program DIG HDMI stream, AVI InfoFrames, and enable UNIPHY TMDS transmitter.
        dce_atom::exec_dig_encoder_stream_setup(&mut vm, &mut io, &route, mode.pixel_clock_khz)
            .map_err(|_| "DIGxEncoderControl failed")?;
        Self::program_hdmi_afmt(s, &route, &mode)?;
        dce_atom::exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &route,
            dce_atom::ATOM_TRANSMITTER_ACTION_ENABLE,
            mode.pixel_clock_khz,
        )
        .map_err(|_| "UNIPHYTransmitterControl(ENABLE) failed")?;
        dce_atom::exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &route,
            dce_atom::ATOM_TRANSMITTER_ACTION_ENABLE_OUTPUT,
            mode.pixel_clock_khz,
        )
        .map_err(|_| "UNIPHYTransmitterControl(ENABLE_OUTPUT) failed")?;

        // 6. Enable CRTC0, unblank, unlock double-buffer registers (matching dce_v11_0_crtc_dpms).
        dce_atom::exec_enable_crtc(&mut vm, &mut io, 0, true)
            .map_err(|_| "EnableCRTC(1) failed")?;
        s.write(D1VGA_CONTROL, 1)?;
        dce_atom::exec_blank_crtc(&mut vm, &mut io, 0, false).map_err(|_| "BlankCRTC(0) failed")?;
        s.write(D1VGA_CONTROL, 0)?;
        dce_atom::exec_update_crtc_double_buffer(&mut vm, &mut io, 0, false)
            .map_err(|_| "UpdateCRTC_DoubleBuffer(unlock) failed")?;
        s.write(CRTC_MASTER_UPDATE_LOCK, 0)?;
        s.write(CRTC_UPDATE_LOCK, 0)?;

        // Post primary surface address after unlock so running CRTC0 latches it on VBlank.
        s.write(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH, layout.front.high32)?;
        s.write(GRPH_PRIMARY_SURFACE_ADDRESS, layout.front.low32)?;
        let _ = s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?;

        // Verify CRTC0 is live, frame counter advances across >=2 frames, and
        // GRPH primary surface address is programmed with no pending update.
        // Note: on Polaris10 DCE 11.2, mmGRPH_SURFACE_ADDRESS_INUSE reads 0 even
        // during live scanout (verified against Linux 6.12 amdgpu), so hardware
        // acceptance is confirmed via GRPH_UPDATE.PENDING==0 + frame advance.
        s.wait(CRTC_CONTROL, 0x10001, 0x10001)?;
        let f0 = s.read(CRTC_STATUS_FRAME_COUNT)?;
        let mut advanced = false;
        let mut latched = false;
        for _ in 0..2500 {
            let df = s.read(CRTC_STATUS_FRAME_COUNT)?.wrapping_sub(f0);
            let pending = s.read(GRPH_UPDATE)? & 0x4;
            let pri_lo = s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?;
            let pri_hi = s.read(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH)? & 0xff;
            if df >= 2 {
                advanced = true;
            }
            if pending == 0
                && pri_lo == layout.front.low32
                && pri_hi == layout.front.high32
                && (s.read(GRPH_ENABLE)? & 1) == 1
            {
                latched = true;
            }
            if advanced && latched {
                break;
            }
            tsc::delay_us(100);
        }
        if !advanced {
            crate::kerror!(
                "amdgpu: CRTC0 frame counter stalled at {} (ctrl={:#x} blank={:#x} dig={:#x})",
                f0,
                s.read(CRTC_CONTROL)?,
                s.read(CRTC_BLANK_CONTROL)?,
                s.read(DIG_BE_EN_CNTL_BASE + u64::from(route.dig_reg_offset))?
            );
            return Err("CRTC0 frame counter did not advance");
        }
        if !latched {
            crate::kerror!(
                "amdgpu: GRPH latch failed en={:#x} upd={:#x} pri={:#x}:{:#x} want={:#x}:{:#x}",
                s.read(GRPH_ENABLE)?,
                s.read(GRPH_UPDATE)?,
                s.read(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH)?,
                s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?,
                layout.front.high32,
                layout.front.low32
            );
            return Err("GRPH primary surface did not latch");
        }

        // Clear any initial startup underflow latch and check steady-state health.
        s.write(BLND_UNDERFLOW_INTERRUPT, 0x100)?;
        tsc::delay_us(20_000);
        let underflow = s.read(BLND_UNDERFLOW_INTERRUPT)? & 1;
        let xdma_uf = s.read(GRPH_XDMA_CACHE_UNDERFLOW_DET_STATUS)?;
        if underflow != 0 || xdma_uf != 0 {
            crate::kerror!(
                "amdgpu: DCE underflow detected blnd={} xdma={:#x}",
                underflow,
                xdma_uf
            );
            return Err("DCE scanout underflow");
        }

        crate::kinfo!(
            "amdgpu: DCE CRTC0 live {}x{}@{}.{:03}Hz pclk={}kHz dig={} phy={} pll={} frames={}",
            mode.width,
            mode.height,
            mode.refresh_mhz() / 1000,
            mode.refresh_mhz() % 1000,
            mode.pixel_clock_khz,
            route.dig_encoder,
            route.phy_id,
            route.pll_id,
            s.read(CRTC_STATUS_FRAME_COUNT)?.wrapping_sub(f0)
        );

        Ok(())
    }

    /// Enable CRTC0 VBlank and PageFlip hardware interrupt sources.
    pub fn enable_vblank_pflip_irqs(&self, s: &Session<'_>) -> Res<()> {
        s.write(LB_VBLANK_STATUS, 0x10)?;
        s.write(GRPH_INTERRUPT_STATUS, 0x100)?;
        s.change(LB_INTERRUPT_MASK, 0, 1)?;
        s.change(GRPH_INTERRUPT_CONTROL, 0, 1)?;
        Ok(())
    }

    /// Disable CRTC0 VBlank and PageFlip hardware interrupt sources.
    pub fn disable_vblank_pflip_irqs(&self, s: &Session<'_>) -> Res<()> {
        s.change(LB_INTERRUPT_MASK, 1, 0)?;
        s.change(GRPH_INTERRUPT_CONTROL, 1, 0)?;
        s.write(LB_VBLANK_STATUS, 0x10)?;
        s.write(GRPH_INTERRUPT_STATUS, 0x100)?;
        Ok(())
    }

    /// Read current CRTC0 hardware frame counter.
    pub fn frame_count(&self, s: &Session<'_>) -> Res<u32> {
        s.read(CRTC_STATUS_FRAME_COUNT)
    }

    /// Bring up CRTC0 directly on an arbitrary 256-byte-aligned linear VRAM surface
    /// (used for zero-copy RadeonSI/GBM DMA-BUF scanout in `saeos.amdgpu=desktop`).
    pub fn enable_at_surface(
        s: &Session<'_>,
        rom: &[u8],
        atom: &AtomBios,
        route: HdmiRoute,
        mode: DisplayMode,
        surface: scanout::SurfaceAddress,
        pitch_pixels: u32,
    ) -> Res<Self> {
        let surf_bytes = u64::from(pitch_pixels * 4) * u64::from(mode.height);
        let layout = scanout::ScanoutLayout {
            width: mode.width,
            height: mode.height,
            pitch_pixels,
            pitch_bytes: pitch_pixels * 4,
            raw_bytes: surf_bytes,
            surface_bytes: surf_bytes,
            guard0_gpu: 0,
            front: surface,
            guard1_gpu: 0,
            back: surface,
            guard2_gpu: 0,
            total_start_off: 0,
            total_end_off: 0,
        };
        Self::enable(s, rom, atom, route, mode, layout)
    }

    /// Program a VBlank-locked surface flip onto CRTC0 and return the current
    /// hardware frame count. Caller polls completion via `poll_flip_surface`.
    pub fn arm_flip_surface(
        &self,
        s: &Session<'_>,
        target: scanout::SurfaceAddress,
        pitch_pixels: u32,
    ) -> Res<u32> {
        let frame_before = s.read(CRTC_STATUS_FRAME_COUNT)?;
        show_surface(s, target, pitch_pixels)?;
        Ok(frame_before)
    }

    /// Check whether an armed zero-copy surface flip has latched on VBlank.
    pub fn poll_flip_surface(
        &mut self,
        s: &Session<'_>,
        target: scanout::SurfaceAddress,
        pitch_pixels: u32,
        pflip_before: u64,
        pflip_now: u64,
        frame_before: u32,
    ) -> Res<bool> {
        let pending = s.read(GRPH_UPDATE)? & 0x4;
        let pri_lo = s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?;
        let pri_hi = s.read(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH)? & 0xff;
        let frame_now = s.read(CRTC_STATUS_FRAME_COUNT)?;
        if pending == 0
            && pri_lo == target.low32
            && pri_hi == target.high32
            && pflip_now > pflip_before
            && frame_now != frame_before
        {
            self.layout.front = target;
            self.layout.pitch_pixels = pitch_pixels;
            return Ok(true);
        }
        Ok(false)
    }

    /// Program a synchronous VBlank-locked flip to `next_buf` (0 or 1), then wait
    /// for PageFlip completion IV + VBlank frame advance + pending clear while
    /// watching for HPD unplug events!
    ///
    /// Returns `Ok(true)` if the flip completed cleanly, or `Ok(false)` if an HPD
    /// interrupt/disconnect interrupted the wait.
    pub fn flip_vsync(
        &mut self,
        s: &Session<'_>,
        ih_handler: &mut ih::Handler,
        next_buf: usize,
        watch_hpd: bool,
    ) -> Res<bool> {
        let target = self.layout.buffer_addr(next_buf);
        let pflip_before = ih_handler.display_counters().pflip;
        let frame_before = s.read(CRTC_STATUS_FRAME_COUNT)?;

        // Ensure VBlank-locked flip mode, write HIGH then LOW (LOW latches update).
        s.change(GRPH_FLIP_CONTROL, 0x11, 0x20)?;
        s.write(GRPH_PITCH, self.layout.pitch_pixels)?;
        s.write(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH, target.high32)?;
        s.write(GRPH_PRIMARY_SURFACE_ADDRESS, target.low32)?;
        let _ = s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?;

        // Bounded 120 ms wait (covers even 50 Hz = 20 ms frame period with ample margin).
        for _ in 0..2400 {
            let _ = ih_handler.drain_display(s)?;
            if watch_hpd && ih_handler.take_hpd_pending() {
                return Ok(false);
            }
            let pending = s.read(GRPH_UPDATE)? & 0x4;
            let pri_lo = s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?;
            let pri_hi = s.read(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH)? & 0xff;
            let pflip_now = ih_handler.display_counters().pflip;
            let frame_now = s.read(CRTC_STATUS_FRAME_COUNT)?;
            if pending == 0
                && pri_lo == target.low32
                && pri_hi == target.high32
                && pflip_now > pflip_before
                && frame_now != frame_before
            {
                self.active_buf = next_buf;
                return Ok(true);
            }
            tsc::delay_us(50);
        }
        crate::kerror!(
            "amdgpu: flip timeout pending={:#x} pri={:#x}:{:#x} want={:#x}:{:#x} pflip={}->{} frame={}->{} pos={:#x} stat={:#x}",
            s.read(GRPH_UPDATE)?,
            s.read(GRPH_PRIMARY_SURFACE_ADDRESS_HIGH)?,
            s.read(GRPH_PRIMARY_SURFACE_ADDRESS)?,
            target.high32,
            target.low32,
            pflip_before,
            ih_handler.display_counters().pflip,
            frame_before,
            s.read(CRTC_STATUS_FRAME_COUNT)?,
            s.read(CRTC_STATUS_POSITION)?,
            s.read(CRTC_STATUS)?
        );
        Err("synchronous VBlank page flip timed out")
    }

    /// Check for any DCE blender/XDMA underflow or VM fault.
    pub fn check_health(&self, s: &Session<'_>) -> Res<()> {
        let uf = s.read(BLND_UNDERFLOW_INTERRUPT)? & 1;
        let xdma_uf = s.read(GRPH_XDMA_CACHE_UNDERFLOW_DET_STATUS)?;
        let vm_fault = s.read(0x536)? & 0xff;
        if uf != 0 || xdma_uf != 0 || vm_fault != 0 {
            crate::kerror!(
                "amdgpu: DCE health failure blnd_uf={} xdma_uf={:#x} vm_fault={:#x}",
                uf,
                xdma_uf,
                vm_fault
            );
            return Err("DCE underflow or VM fault");
        }
        Ok(())
    }

    /// Strict reverse-order teardown of CRTC0, GRPH0, HDMI/DIG, UNIPHY PHY,
    /// DMIF buffers, and pixel clock PLL. Safe to call on disconnect or exit.
    pub fn teardown(&mut self, s: &Session<'_>, rom: &[u8], atom: &AtomBios) -> Res<()> {
        if !self.enabled {
            return Ok(());
        }
        self.enabled = false;
        let _ = self.disable_vblank_pflip_irqs(s);

        let dig = u64::from(self.route.dig_reg_offset);
        let mut vm = AtomVm::new(rom, atom).map_err(|_| "AtomVM init failed for DCE teardown")?;
        let mut io = super::Bar5AtomIo { window: &s.regs };

        // 1. Blank CRTC0 first so the monitor receives clean black before link drop.
        let _ = dce_atom::exec_blank_crtc(&mut vm, &mut io, 0, true);
        let _ = s.wait(CRTC_BLANK_CONTROL, 0x1, 0x1);

        // 2. Stop AVI InfoFrames and disable UNIPHY TMDS output + PHY.
        let _ = s.change(HDMI_INFOFRAME_CONTROL0_BASE + dig, 0x3, 0);
        let _ = s.change(HDMI_VBI_PACKET_CONTROL_BASE + dig, 0x31, 0);
        let _ = dce_atom::exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &self.route,
            dce_atom::ATOM_TRANSMITTER_ACTION_DISABLE_OUTPUT,
            0,
        );
        let _ = dce_atom::exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &self.route,
            dce_atom::ATOM_TRANSMITTER_ACTION_DISABLE,
            0,
        );

        // 3. Disable GRPH0 scanout fetcher and CRTC0 timing generator.
        let _ = s.write(GRPH_ENABLE, 0);
        let _ = dce_atom::exec_enable_crtc(&mut vm, &mut io, 0, false);
        let _ = s.wait(CRTC_CONTROL, 0x10001, 0);

        // 4. Release DMIF line buffers and disable pixel clock PLL.
        let _ = Self::program_lb_and_dmif(s, &self.mode, false);
        let _ = dce_atom::exec_set_pixel_clock(&mut vm, &mut io, &self.route, 0, 0);

        // Verify all 6 CRTCs are completely disabled before returning!
        assert_all_crtcs_idle(s)?;
        crate::kinfo!("amdgpu: DCE CRTC0 teardown complete crtcs=idle");
        Ok(())
    }
}

/// Produce a deterministic non-zero `run_id` unique per boot using TSC + VBIOS hash.
pub fn boot_run_id(rom: &[u8]) -> u32 {
    let mut h = tsc::read() as u32 ^ ((tsc::read() >> 32) as u32);
    for &b in rom.iter().take(64) {
        h = h.wrapping_mul(0x0100_0193) ^ u32::from(b);
    }
    if h == 0 { 0x5ae7_1234 } else { h }
}

/// Verify rendered Stage 6 RGBA8 frames contain actual non-background triangle pixels.
pub fn validate_rendered_panel(frame: &[u8], background: u32) -> Res<usize> {
    let mut non_bg = 0usize;
    for px in frame.as_chunks::<4>().0 {
        let w = u32::from_le_bytes(*px);
        if w != background {
            non_bg += 1;
        }
    }
    if non_bg < 500 {
        return Err("rendered Stage 6 panel has too few triangle pixels");
    }
    Ok(non_bg)
}

/// Helper to read all 3 Stage 6 triangles via GFX8 hardware (RGB + tex0 + tex1).
pub struct GfxStage6Scene {
    pub rgb: Vec<u8>,
    pub tex0: Vec<u8>,
    pub tex1: Vec<u8>,
}
