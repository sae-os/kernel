//! Stage 7 Polaris10 native HDMI output and live hotplug orchestration.
//!
//! Modes gated by `saeos.amdgpu=`:
//! - `hdmi-ddc`     (B1): HPD sense + HW I2C EDID read + mode selection (BM=0).
//! - `hdmi-scanout` (B2): B1 + checked VRAM scanout layout + SDMA0 staging + guard verify.
//! - `hdmi-light`   (B3): B2 + live DCE 11.2 HDMI modeset, test card hold, clean teardown.
//! - `hdmi-flip`    (C1): B3 + >=120 synchronous VBlank-locked animated flips via Tonga IH.
//! - `hdmi-render`  (C2): C1 + real Stage 6 GFX8 `draw.bin` RGB + textured triangles live.
//! - `hdmi-hotplug` (D1): C2 + live physical unplug, teardown, reconnect, EDID re-read, resume.

use super::{
    atombios::{AtomBios, HdmiRoute},
    ddc, edid, pci,
};
#[cfg(feature = "iommu")]
use super::{
    dce::{self, ActivePipe, GfxStage6Scene, RenderedPanels},
    gart::{Res, Session},
    gfx8,
    hotplug::{HotplugAction, HotplugMachine},
    ih, inventory, scanout,
};
use crate::drivers::pci::{
    config::{COMMAND, COMMAND_BUS_MASTER, ConfigSpace},
    config_space,
    device::PciDevice,
};
use crate::mm::{PhysAddr, paging};
use crate::time::tsc;
use alloc::vec::Vec;

const CRTC_CONTROL_REGS: [u32; 6] = [0x1b9c, 0x1d9c, 0x1f9c, 0x419c, 0x439c, 0x459c];

#[cfg(feature = "iommu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HdmiMode {
    Scanout,
    Light,
    Flip,
    Render,
    Hotplug,
}

#[cfg(feature = "iommu")]
const MIN_REQUIRED_FLIPS: u32 = 120;
#[cfg(feature = "iommu")]
const FLIP_TARGET: u32 = 125;
/// Post-reconnect flip count for `hdmi-hotplug` (~5.0 s at 60 Hz so the monitor
/// has ample time to re-lock sync and unblank its backlight after replug).
#[cfg(feature = "iommu")]
const HOTPLUG_RESUME_FLIPS: u32 = 300;
#[cfg(feature = "iommu")]
const TEST_CARD_PREVIEW_FLIPS: u32 = 45;
/// Attended physical cable unplug/replug window (45 seconds, polled in 5 ms ticks).
#[cfg(feature = "iommu")]
const OPERATOR_WAIT_MS: u32 = 45_000;
/// Visual confirmation hold duration for `hdmi-light` (6 seconds).
#[cfg(feature = "iommu")]
const LIGHT_HOLD_MS: u32 = 6_000;

fn edid_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn log_route_and_edid(
    route: &HdmiRoute,
    raw_edid: &[u8],
    info: &edid::EdidInfo,
    mode: &edid::DisplayMode,
) {
    let mfg = info.manufacturer_str();
    let name = if info.monitor_name.is_empty() {
        "generic"
    } else {
        info.monitor_name.as_str()
    };
    crate::kinfo!(
        "amdgpu: HDMI route conn={:#x} enc={:#x} dig={} phy={} pll={} ddc={} hpd={}",
        route.conn_object_id,
        route.encoder_object_id,
        route.dig_encoder,
        route.phy_id,
        route.pll_id,
        route.ddc_line + 1,
        route.hpd_sel
    );
    crate::kinfo!(
        "amdgpu: HDMI EDID v{}.{} blocks={} crc={:#010x} mfg={} prod={:#06x} name='{}' hdmi={} modes={}",
        info.version,
        info.revision,
        info.blocks,
        edid_crc32(raw_edid),
        mfg,
        info.product_code,
        name,
        u8::from(info.hdmi_capable),
        info.modes.len()
    );
    crate::kinfo!(
        "amdgpu: HDMI mode={}x{}@{}.{:03}Hz pclk={}kHz htot={} vtot={} vic={} frac60={}",
        mode.width,
        mode.height,
        mode.refresh_mhz() / 1000,
        mode.refresh_mhz() % 1000,
        mode.pixel_clock_khz,
        mode.h_total,
        mode.v_total,
        mode.vic,
        u8::from(mode.is_fractional_60())
    );
}

/// Probe HPD + DDC + EDID with bounded retries (monitor may need ~200 ms after HPD high).
pub(super) fn probe_edid_and_mode(
    mmio: &paging::ReadWriteMmio,
    route: &HdmiRoute,
    ref_clk_khz: u32,
) -> Result<(Vec<u8>, edid::EdidInfo, edid::DisplayMode), &'static str> {
    let mut last_err = "HDMI EDID probe failed";
    for attempt in 0..4 {
        if attempt > 0 {
            tsc::delay_us(150_000);
        }
        match ddc::read_edid(mmio, route, ref_clk_khz) {
            Ok(raw) => match edid::parse(&raw)
                .and_then(|info| edid::select_hdmi_mode(&info).map(|mode| (info, mode)))
            {
                Ok((info, mode)) => return Ok((raw, info, mode)),
                Err(e) => {
                    crate::kerror!("amdgpu: EDID parse attempt {} failed: {}", attempt + 1, e);
                    last_err = e;
                }
            },
            Err(e) => {
                crate::kerror!("amdgpu: DDC read attempt {} failed: {}", attempt + 1, e);
                last_err = e;
            }
        }
    }
    Err(last_err)
}

/// Batch B1 (`saeos.amdgpu=hdmi-ddc`): pure BAR5 MMIO HPD sense + HW I2C EDID read
/// and progressive RGB 8-bpc mode selection, keeping PCI Bus Master = 0 throughout.
pub(super) fn run_ddc_only(device: &PciDevice, atom: &AtomBios) -> Result<(), &'static str> {
    let cfg = config_space();
    let addr = device.address;
    if cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0 {
        return Err("hdmi-ddc requires PCI bus master disabled");
    }
    let route = atom.resolve_hdmi_route()?;
    let ref_clk_khz = u32::from(atom.firmware_info.core_ref_clk_10khz) * 10;
    let (bar5_addr, bar5_size) = pci::aperture(device, |off| cfg.read32(addr, off))?;
    // SAFETY: serialized boot probe, verified BAR5, no other aperture active.
    let mmio = unsafe { paging::map_read_write_mmio(PhysAddr(bar5_addr), bar5_size)? };

    // Verify all 6 CRTCs are idle before touching HPD/DDC.
    for (idx, &reg) in CRTC_CONTROL_REGS.iter().enumerate() {
        let v = mmio
            .read32(u64::from(reg) * 4)
            .filter(|v| *v != u32::MAX)
            .ok_or("CRTC status unavailable")?;
        if v & 0x10001 != 0 {
            crate::kerror!("amdgpu: CRTC{} active during hdmi-ddc ({:#x})", idx, v);
            return Err("pre-existing active CRTC owner");
        }
    }

    ddc::hpd_init(&mmio, &route)?;
    let res = (|| -> Result<(), &'static str> {
        let hpd = ddc::hpd_sense(&mmio, &route)?;
        crate::kinfo!(
            "amdgpu: {} HDMI HPD{} sense={}",
            addr,
            route.hpd_sel,
            u8::from(hpd)
        );
        if !hpd {
            return Err("HDMI monitor not detected (HPD low)");
        }
        let (raw, info, mode) = probe_edid_and_mode(&mmio, &route, ref_clk_khz)?;
        let confirm = ddc::read_edid(&mmio, &route, ref_clk_khz)?;
        if raw != confirm || !ddc::hpd_sense(&mmio, &route)? {
            return Err("unstable HDMI EDID or disconnected sink");
        }
        log_route_and_edid(&route, &raw, &info, &mode);
        let avi = edid::build_avi_infoframe(&mode);
        if cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0 {
            return Err("bus master changed during hdmi-ddc");
        }
        crate::kinfo!(
            "amdgpu: {} hdmi-ddc ok avi_chk={:#04x} bm=0 reads=2",
            addr,
            avi[3]
        );
        Ok(())
    })();
    let fini = ddc::hpd_fini(&mmio, &route);
    drop(mmio);
    fini?;
    res
}

#[cfg(feature = "iommu")]
pub(super) fn plan_for_mode(
    layout: &inventory::Layout,
    mode: &edid::DisplayMode,
) -> Res<scanout::ScanoutLayout> {
    let vram_base = layout.gpu.start;
    let vram_size = layout.gpu.end - layout.gpu.start;
    let drv = (layout.driver.start, layout.driver.end);
    let fw = layout.firmware.as_ref().map(|r| (r.start, r.end));
    scanout::plan_scanout(vram_base, vram_size, drv, fw, mode.width, mode.height)
}

#[cfg(feature = "iommu")]
fn wait_for_hpd_state(
    s: &Session<'_>,
    ih_handler: &mut ih::Handler,
    route: &HdmiRoute,
    want_connected: bool,
    require_iv: bool,
    timeout_ms: u32,
) -> Res<bool> {
    let mut stable_ms = 0u32;
    let required_stable_ms = 150u32;
    let mut iv_seen = !require_iv;
    let mut elapsed = 0u32;
    while elapsed < timeout_ms {
        let _ = ih_handler.drain_display(s)?;
        if ih_handler.take_hpd_pending() {
            iv_seen = true;
            let _ = ddc::hpd_ack_and_rearm(&s.regs, route, true)?;
        }
        let sensed = ddc::hpd_sense(&s.regs, route)?;
        if iv_seen && sensed == want_connected {
            stable_ms += 5;
            if stable_ms >= required_stable_ms {
                return Ok(true);
            }
        } else {
            stable_ms = 0;
        }
        tsc::delay_us(5000);
        elapsed += 5;
    }
    Ok(false)
}

#[cfg(feature = "iommu")]
fn render_and_stage_scene(
    s: &mut Session<'_>,
    ih_handler: ih::Handler,
    assets: &crate::firmware::Firmware,
    scan: &scanout::ScanoutLayout,
    run_id: u32,
    anim_step: u32,
) -> (ih::Handler, Res<GfxStage6Scene>) {
    let (ih_back, scene_res) = gfx8::render_stage6_scene(s, ih_handler, assets);
    let scene = match scene_res {
        Ok(sc) => sc,
        Err(e) => return (ih_back, Err(e)),
    };
    let panels = RenderedPanels {
        rgb: &scene.rgb,
        tex0: &scene.tex0,
        tex1: &scene.tex1,
    };
    let stage_res = dce::stage_full_surface(s, scan, 0, run_id, anim_step, Some(&panels))
        .and_then(|()| dce::stage_full_surface(s, scan, 1, run_id, anim_step + 1, Some(&panels)));
    match stage_res {
        Ok(()) => (ih_back, Ok(scene)),
        Err(e) => (ih_back, Err(e)),
    }
}

/// Run Stage 7 DMA-capable HDMI modes (`hdmi-scanout`, `hdmi-light`, `hdmi-flip`,
/// `hdmi-render`, `hdmi-hotplug`) inside `gart::Session`.
/// Guarantees full DCE teardown and IH quiescence BEFORE returning to `gart::Session::shutdown()`.
#[cfg(feature = "iommu")]
pub(super) fn run_session(
    s: &mut Session<'_>,
    layout: &inventory::Layout,
    rom: &[u8],
    atom: &AtomBios,
    mode: HdmiMode,
) -> Res<()> {
    let addr = s.device.address;
    let route = atom.resolve_hdmi_route()?;
    let ref_clk_khz = u32::from(atom.firmware_info.core_ref_clk_10khz) * 10;
    let run_id = dce::boot_run_id(rom);

    dce::assert_all_crtcs_idle(s)?;

    // For `hdmi-render` and `hdmi-hotplug`, load and SHA-256 verify `saeos/polaris/draw.bin` upfront.
    let draw_assets = if matches!(mode, HdmiMode::Render | HdmiMode::Hotplug) {
        Some(gfx8::load_draw_bundle(s.base)?)
    } else {
        None
    };

    // Enable PCI bus mastering for SDMA0 staging and IH MSIs.
    ddc::hpd_init(&s.regs, &route)?;
    let session_res = s.master(true).and_then(|()| match mode {
        HdmiMode::Scanout => run_scanout(s, layout, &route, ref_clk_khz, run_id),
        HdmiMode::Light => run_light(s, layout, rom, atom, route, ref_clk_khz, run_id),
        HdmiMode::Flip => run_flip(s, layout, rom, atom, route, ref_clk_khz, run_id),
        HdmiMode::Render => run_render(
            s,
            layout,
            rom,
            atom,
            route,
            ref_clk_khz,
            run_id,
            draw_assets.as_ref().expect("draw assets loaded"),
        ),
        HdmiMode::Hotplug => run_hotplug(
            s,
            layout,
            rom,
            atom,
            route,
            ref_clk_khz,
            run_id,
            draw_assets.as_ref().expect("draw assets loaded"),
        ),
    });

    let hpd_res = ddc::hpd_fini(&s.regs, &route);
    let crtc_res = dce::assert_all_crtcs_idle(s);
    if let Err(e) = hpd_res {
        crate::kerror!("amdgpu: {} HPD fini failed: {}", addr, e);
    }
    crtc_res?;
    hpd_res?;
    session_res
}

#[cfg(feature = "iommu")]
fn run_scanout(
    s: &mut Session<'_>,
    layout: &inventory::Layout,
    route: &HdmiRoute,
    ref_clk_khz: u32,
    run_id: u32,
) -> Res<()> {
    let addr = s.device.address;
    let (raw, info, mode) = probe_edid_and_mode(&s.regs, route, ref_clk_khz)?;
    log_route_and_edid(route, &raw, &info, &mode);
    let scan = plan_for_mode(layout, &mode)?;
    let chunks = dce::surface_chunk_count(&scan)?;

    dce::init_guard_pages(s, &scan)?;
    dce::stage_full_surface(s, &scan, 0, run_id, 0, None)?;
    dce::stage_full_surface(s, &scan, 1, run_id, 1, None)?;
    dce::verify_surface_samples(s, &scan, 0, run_id, 0, None)?;
    dce::verify_surface_samples(s, &scan, 1, run_id, 1, None)?;
    dce::verify_guard_pages(s, &scan)?;

    crate::kinfo!(
        "amdgpu: {} hdmi-scanout ok run={:#010x} front={:#x} back={:#x} pitch={} bytes={} chunks={} guards=ok mismatches=0",
        addr,
        run_id,
        scan.front.gpu_addr,
        scan.back.gpu_addr,
        scan.pitch_pixels,
        scan.surface_bytes,
        chunks
    );
    Ok(())
}

#[cfg(feature = "iommu")]
fn run_light(
    s: &mut Session<'_>,
    layout: &inventory::Layout,
    rom: &[u8],
    atom: &AtomBios,
    route: HdmiRoute,
    ref_clk_khz: u32,
    run_id: u32,
) -> Res<()> {
    let addr = s.device.address;
    let (raw, info, mode) = probe_edid_and_mode(&s.regs, &route, ref_clk_khz)?;
    log_route_and_edid(&route, &raw, &info, &mode);
    let scan = plan_for_mode(layout, &mode)?;

    dce::init_guard_pages(s, &scan)?;
    dce::stage_full_surface(s, &scan, 0, run_id, 0, None)?;
    dce::stage_full_surface(s, &scan, 1, run_id, 1, None)?;
    dce::verify_guard_pages(s, &scan)?;

    let mut pipe = ActivePipe::enable(s, rom, atom, route, mode, scan)?;
    let hold_res = (|| -> Res<()> {
        let f_start = pipe.frame_count(s)?;
        crate::serial_println!(
            "S7 CUE: hdmi-light active {}x{} run={:#010x} holding {}ms for visual check",
            mode.width,
            mode.height,
            run_id,
            LIGHT_HOLD_MS
        );
        for _ in 0..(LIGHT_HOLD_MS / 50) {
            tsc::delay_us(50_000);
            pipe.check_health(s)?;
        }
        let f_delta = pipe.frame_count(s)?.wrapping_sub(f_start);
        if f_delta < 60 {
            return Err("CRTC0 frame count too low during light hold");
        }
        dce::verify_guard_pages(s, &scan)?;
        crate::kinfo!(
            "amdgpu: {} hdmi-light ok run={:#010x} frames={} guards=ok underflows=0",
            addr,
            run_id,
            f_delta
        );
        Ok(())
    })();
    let td = pipe.teardown(s, rom, atom);
    td?;
    hold_res
}

#[cfg(feature = "iommu")]
fn run_flip(
    s: &mut Session<'_>,
    layout: &inventory::Layout,
    rom: &[u8],
    atom: &AtomBios,
    route: HdmiRoute,
    ref_clk_khz: u32,
    run_id: u32,
) -> Res<()> {
    let addr = s.device.address;
    let (raw, info, mode) = probe_edid_and_mode(&s.regs, &route, ref_clk_khz)?;
    log_route_and_edid(&route, &raw, &info, &mode);
    let scan = plan_for_mode(layout, &mode)?;

    dce::init_guard_pages(s, &scan)?;
    dce::stage_full_surface(s, &scan, 0, run_id, 0, None)?;
    dce::stage_full_surface(s, &scan, 1, run_id, 1, None)?;

    let mut ih_handler = ih::Handler::start_display(s, route.hpd_index, false)?;
    let mut pipe = match ActivePipe::enable(s, rom, atom, route, mode, scan) {
        Ok(p) => p,
        Err(e) => {
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };

    let flip_res = (|| -> Res<u32> {
        pipe.enable_vblank_pflip_irqs(s)?;
        let f_start = pipe.frame_count(s)?;
        let mut flips = 0u32;
        for step in 0..FLIP_TARGET {
            let next_buf = (pipe.active_buf ^ 1) & 1;
            dce::update_anim_strip(s, &scan, next_buf, run_id, step + 2)?;
            let done = pipe.flip_vsync(s, &mut ih_handler, next_buf, false)?;
            if !done {
                return Err("unexpected flip abort in hdmi-flip");
            }
            flips += 1;
            if flips.is_multiple_of(30) {
                pipe.check_health(s)?;
            }
        }
        pipe.check_health(s)?;
        dce::verify_guard_pages(s, &scan)?;
        let f_delta = pipe.frame_count(s)?.wrapping_sub(f_start);
        let c = ih_handler.display_counters();
        if flips < MIN_REQUIRED_FLIPS
            || c.pflip < MIN_REQUIRED_FLIPS
            || c.vblank < MIN_REQUIRED_FLIPS
        {
            return Err("insufficient VBlank/PageFlip completions");
        }
        crate::kinfo!(
            "amdgpu: {} hdmi-flip ok run={:#010x} flips={} vblank={} pflip={} frames={} guards=ok underflows=0",
            addr,
            run_id,
            flips,
            c.vblank,
            c.pflip,
            f_delta
        );
        Ok(flips)
    })();

    let td = pipe.teardown(s, rom, atom);
    let ih_stop = ih_handler.stop_display(s);
    td?;
    ih_stop?;
    flip_res.map(|_| ())
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "iommu")]
fn run_render(
    s: &mut Session<'_>,
    layout: &inventory::Layout,
    rom: &[u8],
    atom: &AtomBios,
    route: HdmiRoute,
    ref_clk_khz: u32,
    run_id: u32,
    assets: &crate::firmware::Firmware,
) -> Res<()> {
    let addr = s.device.address;
    let (raw, info, mode) = probe_edid_and_mode(&s.regs, &route, ref_clk_khz)?;
    log_route_and_edid(&route, &raw, &info, &mode);
    let scan = plan_for_mode(layout, &mode)?;

    dce::init_guard_pages(s, &scan)?;
    dce::stage_full_surface(s, &scan, 0, run_id, 0, None)?;
    dce::stage_full_surface(s, &scan, 1, run_id, 1, None)?;

    let mut ih_handler = ih::Handler::start_display(s, route.hpd_index, true)?;
    let mut pipe = match ActivePipe::enable(s, rom, atom, route, mode, scan) {
        Ok(p) => p,
        Err(e) => {
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };

    // Phase 1: Brief animated test card preview before switching to live GFX8 triangles.
    let mut render_err: Option<&'static str> = None;
    let mut total_flips = 0u32;
    if let Err(e) = pipe.enable_vblank_pflip_irqs(s) {
        render_err = Some(e);
    }
    if render_err.is_none() {
        for step in 0..TEST_CARD_PREVIEW_FLIPS {
            let next_buf = (pipe.active_buf ^ 1) & 1;
            if let Err(e) =
                dce::update_anim_strip(s, &scan, next_buf, run_id, step + 2).and_then(|()| {
                    pipe.flip_vsync(s, &mut ih_handler, next_buf, false)
                        .map(|_| ())
                })
            {
                render_err = Some(e);
                break;
            }
        }
    }

    // Phase 2: While CRTC0 is live & VBlank IRQs are active, render Stage 6 RGB + both
    // textured triangles on real Polaris10 GFX8 hardware (`draw.bin`) and composite!
    if render_err.is_none() {
        let (ih_back, scene_res) =
            render_and_stage_scene(s, ih_handler, assets, &scan, run_id, 100);
        ih_handler = ih_back;
        if let Err(e) = scene_res {
            render_err = Some(e);
        }
    }

    // Phase 3: >= 120 synchronous VBlank-locked flips displaying the live GPU-rendered scene!
    if render_err.is_none() {
        for step in 0..FLIP_TARGET {
            let next_buf = (pipe.active_buf ^ 1) & 1;
            match dce::update_anim_strip(s, &scan, next_buf, run_id, 102 + step)
                .and_then(|()| pipe.flip_vsync(s, &mut ih_handler, next_buf, false))
            {
                Ok(true) => total_flips += 1,
                Ok(false) => {
                    render_err = Some("unexpected flip abort in hdmi-render");
                    break;
                }
                Err(e) => {
                    render_err = Some(e);
                    break;
                }
            }
            if total_flips.is_multiple_of(30)
                && let Err(e) = pipe.check_health(s)
            {
                render_err = Some(e);
                break;
            }
        }
    }

    if render_err.is_none() {
        let c = ih_handler.display_counters();
        if let Err(e) = pipe
            .check_health(s)
            .and_then(|()| dce::verify_guard_pages(s, &scan))
        {
            render_err = Some(e);
        } else if total_flips < MIN_REQUIRED_FLIPS || c.gfx_eop < 3 {
            render_err = Some("insufficient flips or GFX8 EOP interrupts in hdmi-render");
        } else {
            crate::kinfo!(
                "amdgpu: {} hdmi-render ok run={:#010x} panels=3 flips={} vblank={} pflip={} gfx_eop={} guards=ok underflows=0",
                addr,
                run_id,
                total_flips,
                c.vblank,
                c.pflip,
                c.gfx_eop
            );
        }
    }

    let td = pipe.teardown(s, rom, atom);
    let ih_stop = ih_handler.stop_display(s);
    td?;
    ih_stop?;
    if let Some(e) = render_err {
        return Err(e);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "iommu")]
fn run_hotplug(
    s: &mut Session<'_>,
    layout: &inventory::Layout,
    rom: &[u8],
    atom: &AtomBios,
    route: HdmiRoute,
    ref_clk_khz: u32,
    run_id: u32,
    assets: &crate::firmware::Firmware,
) -> Res<()> {
    let addr = s.device.address;
    let mut sm = HotplugMachine::new();
    let mut ih_handler = ih::Handler::start_display(s, route.hpd_index, true)?;

    if let Err(e) = (|| -> Res<()> {
        // Support booting either plugged or unplugged.
        let initial_hpd = ddc::hpd_sense(&s.regs, &route)?;
        ddc::hpd_arm_irq(&s.regs, &route, initial_hpd)?;
        if !initial_hpd {
            crate::serial_println!(
                "S7 CUE: HDMI unplugged at boot (boot_id={:#010x}); PLUG HDMI cable now (timeout 45s)",
                run_id
            );
            if !wait_for_hpd_state(s, &mut ih_handler, &route, true, true, OPERATOR_WAIT_MS)? {
                return Err("operator timeout waiting for initial HDMI plug");
            }
            let _ = ddc::hpd_ack_and_rearm(&s.regs, &route, true)?;
        }
        Ok(())
    })() {
        let _ = ih_handler.stop_display(s);
        return Err(e);
    }

    // Generation 1: initial EDID + test card + Stage 6 GFX8 render + >=120 flips + live unplug.
    let gen1 = match sm.on_hpd(true) {
        HotplugAction::BeginProbe { generation } => generation,
        _ => {
            let _ = ih_handler.stop_display(s);
            return Err("unexpected hotplug state on initial connect");
        }
    };
    let (raw1, info1, mode1) = match probe_edid_and_mode(&s.regs, &route, ref_clk_khz) {
        Ok(v) => v,
        Err(e) => {
            sm.on_probe_failure(gen1);
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };
    log_route_and_edid(&route, &raw1, &info1, &mode1);
    let scan1 = match plan_for_mode(layout, &mode1) {
        Ok(l) => l,
        Err(e) => {
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };
    if let Err(e) = dce::init_guard_pages(s, &scan1)
        .and_then(|()| dce::stage_full_surface(s, &scan1, 0, run_id, 0, None))
        .and_then(|()| dce::stage_full_surface(s, &scan1, 1, run_id, 1, None))
    {
        let _ = ih_handler.stop_display(s);
        return Err(e);
    }

    let mut pipe1 = match ActivePipe::enable(s, rom, atom, route, mode1, scan1) {
        Ok(p) => p,
        Err(e) => {
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };
    let mut err_out = sm
        .on_probe_success(gen1, mode1)
        .and_then(|()| ddc::hpd_arm_irq(&s.regs, &route, true))
        .and_then(|()| pipe1.enable_vblank_pflip_irqs(s))
        .err();
    let mut flips_before = 0u32;
    let mut unplugged_live = false;

    // Brief test card preview.
    if err_out.is_none() {
        for step in 0..TEST_CARD_PREVIEW_FLIPS {
            let next_buf = (pipe1.active_buf ^ 1) & 1;
            match dce::update_anim_strip(s, &scan1, next_buf, run_id, step + 2)
                .and_then(|()| pipe1.flip_vsync(s, &mut ih_handler, next_buf, true))
            {
                Ok(true) => {}
                Ok(false) => {
                    err_out = Some("HDMI unplugged before Stage 6 render phase");
                    break;
                }
                Err(e) => {
                    err_out = Some(e);
                    break;
                }
            }
        }
    }

    // Live Polaris10 GFX8 Stage 6 render while CRTC0 is active!
    let mut cached_scene: Option<GfxStage6Scene> = None;
    if err_out.is_none() {
        let (ih_back, scene_res) =
            render_and_stage_scene(s, ih_handler, assets, &scan1, run_id, 100);
        ih_handler = ih_back;
        match scene_res {
            Ok(sc) => cached_scene = Some(sc),
            Err(e) => err_out = Some(e),
        }
    }

    // Flip >= 120 frames, then prompt user to physically unplug HDMI while flipping continues!
    if err_out.is_none() {
        let mut cue_emitted = false;
        let max_wait_flips = FLIP_TARGET + (OPERATOR_WAIT_MS / 16);
        for step in 0..max_wait_flips {
            if flips_before == FLIP_TARGET && !cue_emitted {
                cue_emitted = true;
                crate::serial_println!(
                    "S7 CUE: UNPLUG HDMI cable now (boot_id={:#010x} gen={} flips={} timeout 45s)",
                    run_id,
                    gen1,
                    flips_before
                );
            }
            let next_buf = (pipe1.active_buf ^ 1) & 1;
            let flip_id = u64::from(step) + 1;
            if let Err(e) = sm.begin_flip(gen1, flip_id) {
                err_out = Some(e);
                break;
            }
            match dce::update_anim_strip(s, &scan1, next_buf, run_id, 102 + step)
                .and_then(|()| pipe1.flip_vsync(s, &mut ih_handler, next_buf, true))
            {
                Ok(true) => {
                    if let Err(e) = sm.complete_flip(gen1, flip_id) {
                        err_out = Some(e);
                        break;
                    }
                    flips_before += 1;
                }
                Ok(false) => {
                    // HPD disconnect detected live during flipping!
                    let sensed = match ddc::hpd_ack_and_rearm(&s.regs, &route, true) {
                        Ok(sensed) => sensed,
                        Err(e) => {
                            err_out = Some(e);
                            break;
                        }
                    };
                    let action = sm.on_hpd(sensed);
                    crate::kinfo!(
                        "amdgpu: {} HDMI hotplug disconnect gen={} flips={} action={:?}",
                        addr,
                        gen1,
                        flips_before,
                        action
                    );
                    unplugged_live = true;
                    break;
                }
                Err(e) => {
                    err_out = Some(e);
                    break;
                }
            }
        }
        if err_out.is_none() && !unplugged_live {
            err_out = Some("operator timeout waiting for HDMI unplug");
        }
        if err_out.is_none() && flips_before < MIN_REQUIRED_FLIPS {
            err_out = Some("HDMI unplugged before 120 initial flips completed");
        }
    }

    // Tear down generation 1 pipe cleanly while keeping GPU & session alive (NO GPU reset/BACO!).
    let td1 = pipe1.teardown(s, rom, atom);
    if err_out.is_none()
        && let Err(e) = td1.and_then(|()| dce::verify_guard_pages(s, &scan1))
    {
        err_out = Some(e);
    }
    if let Some(e) = err_out {
        let _ = ih_handler.stop_display(s);
        return Err(e);
    }

    if let Err(e) = (|| -> Res<()> {
        // Ensure HPD is stably low before prompting reconnect, then wait for live reconnect IV.
        if !wait_for_hpd_state(s, &mut ih_handler, &route, false, false, 2000)? {
            return Err("HDMI disconnect did not stabilize");
        }
        ddc::hpd_arm_irq(&s.regs, &route, false)?;
        crate::serial_println!(
            "S7 CUE: REPLUG HDMI cable now (boot_id={:#010x} gen1_teardown=ok timeout 45s)",
            run_id
        );
        if !wait_for_hpd_state(s, &mut ih_handler, &route, true, true, OPERATOR_WAIT_MS)? {
            return Err("operator timeout waiting for HDMI replug");
        }
        let _ = ddc::hpd_ack_and_rearm(&s.regs, &route, true)?;
        Ok(())
    })() {
        let _ = ih_handler.stop_display(s);
        return Err(e);
    }

    // Generation 2: fresh EDID re-read, fresh layout & modeset, same boot_id, ZERO GPU reset!
    let gen2 = match sm.on_hpd(true) {
        HotplugAction::BeginProbe { generation } => generation,
        HotplugAction::TeardownAndReprobe { new_generation, .. } => new_generation,
        _ => {
            let _ = ih_handler.stop_display(s);
            return Err("unexpected hotplug state on reconnect");
        }
    };
    let (raw2, info2, mode2) = match probe_edid_and_mode(&s.regs, &route, ref_clk_khz) {
        Ok(v) => v,
        Err(e) => {
            sm.on_probe_failure(gen2);
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };
    log_route_and_edid(&route, &raw2, &info2, &mode2);
    let scan2 = match plan_for_mode(layout, &mode2) {
        Ok(l) => l,
        Err(e) => {
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };

    // Stage freshly composited Stage 6 scene (with updated generation run stripe) into gen2 buffers.
    let run_id_gen2 = run_id ^ 0x00ff_00ff;
    let scene = cached_scene.as_ref().expect("Stage 6 scene cached");
    let panels = RenderedPanels {
        rgb: &scene.rgb,
        tex0: &scene.tex0,
        tex1: &scene.tex1,
    };
    if let Err(e) = dce::init_guard_pages(s, &scan2)
        .and_then(|()| dce::stage_full_surface(s, &scan2, 0, run_id_gen2, 500, Some(&panels)))
        .and_then(|()| dce::stage_full_surface(s, &scan2, 1, run_id_gen2, 501, Some(&panels)))
    {
        let _ = ih_handler.stop_display(s);
        return Err(e);
    }

    let mut pipe2 = match ActivePipe::enable(s, rom, atom, route, mode2, scan2) {
        Ok(p) => p,
        Err(e) => {
            let _ = ih_handler.stop_display(s);
            return Err(e);
        }
    };

    let mut flips_after = 0u32;
    let resume_res = (|| -> Res<()> {
        sm.on_probe_success(gen2, mode2)?;
        ddc::hpd_arm_irq(&s.regs, &route, true)?;
        pipe2.enable_vblank_pflip_irqs(s)?;
        for step in 0..HOTPLUG_RESUME_FLIPS {
            let next_buf = (pipe2.active_buf ^ 1) & 1;
            let flip_id = u64::from(step) + 1;
            sm.begin_flip(gen2, flip_id)?;
            dce::update_anim_strip(s, &scan2, next_buf, run_id_gen2, 502 + step)?;
            let done = pipe2.flip_vsync(s, &mut ih_handler, next_buf, true)?;
            if !done {
                return Err("unexpected second HDMI unplug during resumed flips");
            }
            sm.complete_flip(gen2, flip_id)?;
            flips_after += 1;
            if flips_after.is_multiple_of(30) {
                pipe2.check_health(s)?;
            }
        }
        pipe2.check_health(s)?;
        dce::verify_guard_pages(s, &scan2)?;
        let c = ih_handler.display_counters();
        let (hpd_ev, discs, reconns, _) = sm.stats();
        if flips_after < MIN_REQUIRED_FLIPS || c.hpd < 2 || discs < 1 || reconns < 1 {
            return Err("incomplete hotplug verification counts");
        }
        crate::kinfo!(
            "amdgpu: {} hdmi-hotplug ok boot_id={:#010x} gen={}->{} flips_before={} flips_after={} hpd_iv={} hpd_ev={} disconnects={} reconnects={} gfx_eop={} guards=ok underflows=0",
            addr,
            run_id,
            gen1,
            gen2,
            flips_before,
            flips_after,
            c.hpd,
            hpd_ev,
            discs,
            reconns,
            c.gfx_eop
        );
        Ok(())
    })();

    let td2 = pipe2.teardown(s, rom, atom);
    let ih_stop = ih_handler.stop_display(s);
    td2?;
    ih_stop?;
    resume_res
}
