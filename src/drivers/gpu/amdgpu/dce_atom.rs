//! Pure-Rust AtomBIOS DCE 11.2 HDMI command-table parameter builders and
//! verified command execution wrappers. Zero `unsafe`.
//!
//! Parameter layouts and revisions verified against Linux v6.12 `atombios.h`,
//! `atombios_crtc.c`, `atombios_encoders.c`, `dc/bios/command_table.c`, and
//! the captured ASRock RX 570 (`113-EXT800156-L02`) VBIOS image.

#[cfg(not(host_model))]
use super::{
    atom_exec::{AtomIo, AtomVm, ExecError, ExecStats},
    atombios::{
        AtomBios, CMD_BLANK_CRTC, CMD_DIGX_ENCODER_CONTROL, CMD_ENABLE_CRTC,
        CMD_ENABLE_DISP_POWER_GATING, CMD_ENABLE_SCALER, CMD_SELECT_CRTC_SOURCE,
        CMD_SET_CRTC_OVERSCAN, CMD_SET_CRTC_USING_DTD_TIMING, CMD_SET_PIXEL_CLOCK,
        CMD_UNIPHY_TRANSMITTER_CONTROL, CMD_UPDATE_CRTC_DOUBLE_BUFFER, HdmiRoute,
    },
    edid::DisplayMode,
};
#[cfg(host_model)]
use crate::{
    amdgpu_atom_exec::{AtomIo, AtomVm, ExecError, ExecStats},
    amdgpu_atombios::{
        AtomBios, CMD_BLANK_CRTC, CMD_DIGX_ENCODER_CONTROL, CMD_ENABLE_CRTC,
        CMD_ENABLE_DISP_POWER_GATING, CMD_ENABLE_SCALER, CMD_SELECT_CRTC_SOURCE,
        CMD_SET_CRTC_OVERSCAN, CMD_SET_CRTC_USING_DTD_TIMING, CMD_SET_PIXEL_CLOCK,
        CMD_UNIPHY_TRANSMITTER_CONTROL, CMD_UPDATE_CRTC_DOUBLE_BUFFER, HdmiRoute,
    },
    amdgpu_edid::DisplayMode,
};

#[allow(dead_code)]
pub const ATOM_DISABLE: u8 = 0;
#[allow(dead_code)]
pub const ATOM_ENABLE: u8 = 1;
pub const ATOM_INIT: u8 = 7;
pub const ATOM_BLANKING_OFF: u8 = 0;
pub const ATOM_BLANKING: u8 = 1;
pub const ATOM_SCALER_DISABLE: u8 = 0;
pub const ATOM_ENCODER_MODE_HDMI: u8 = 3;
pub const PANEL_8BIT_PER_COLOR: u8 = 2;
pub const ATOM_ENCODER_CMD_STREAM_SETUP: u8 = 0x0f;
pub const ATOM_TRANSMITTER_ACTION_DISABLE: u8 = 0;
pub const ATOM_TRANSMITTER_ACTION_ENABLE: u8 = 1;
pub const ATOM_TRANSMITTER_ACTION_INIT: u8 = 7;
pub const ATOM_TRANSMITTER_ACTION_DISABLE_OUTPUT: u8 = 8;
pub const ATOM_TRANSMITTER_ACTION_ENABLE_OUTPUT: u8 = 9;
pub const ATOM_CRTC_INVALID: u8 = 0xff;
pub const PIXEL_CLOCK_V7_DEEPCOLOR_RATIO_DIS: u8 = 0;

/// Verify that command table `index` exists in `atom` and has the exact
/// `(format_rev, content_rev)` expected by our parameter packing.
pub fn check_cmd_rev(
    rom: &[u8],
    atom: &AtomBios,
    index: usize,
    want_frev: u8,
    want_crev: u8,
) -> Result<(), &'static str> {
    let off = atom
        .cmd_table
        .entries
        .get(index)
        .copied()
        .ok_or("AtomBIOS command index out of range")?;
    if off == 0 {
        return Err("AtomBIOS command table missing");
    }
    let off = usize::from(off);
    if off + 4 > rom.len() {
        return Err("AtomBIOS command header truncated");
    }
    let frev = rom[off + 2];
    let crev = rom[off + 3];
    if frev != want_frev || crev != want_crev {
        return Err("AtomBIOS command table revision mismatch");
    }
    Ok(())
}

/// Verify all Polaris10 DCE 11.2 HDMI command table revisions upfront before
/// touching any display hardware registers.
pub fn verify_hdmi_cmd_tables(rom: &[u8], atom: &AtomBios) -> Result<(), &'static str> {
    check_cmd_rev(rom, atom, CMD_ENABLE_DISP_POWER_GATING, 2, 1)?;
    check_cmd_rev(rom, atom, CMD_SET_PIXEL_CLOCK, 1, 7)?;
    check_cmd_rev(rom, atom, CMD_SET_CRTC_USING_DTD_TIMING, 2, 3)?;
    check_cmd_rev(rom, atom, CMD_SET_CRTC_OVERSCAN, 1, 1)?;
    check_cmd_rev(rom, atom, CMD_ENABLE_SCALER, 1, 1)?;
    check_cmd_rev(rom, atom, CMD_SELECT_CRTC_SOURCE, 1, 3)?;
    check_cmd_rev(rom, atom, CMD_DIGX_ENCODER_CONTROL, 1, 5)?;
    check_cmd_rev(rom, atom, CMD_UNIPHY_TRANSMITTER_CONTROL, 1, 6)?;
    check_cmd_rev(rom, atom, CMD_ENABLE_CRTC, 1, 1)?;
    check_cmd_rev(rom, atom, CMD_BLANK_CRTC, 1, 1)?;
    check_cmd_rev(rom, atom, CMD_UPDATE_CRTC_DOUBLE_BUFFER, 1, 1)?;
    Ok(())
}

fn pack_u32s<const N: usize>(bytes: &[u8]) -> [u32; N] {
    let mut out = [0u32; N];
    for (i, chunk) in bytes.chunks(4).enumerate() {
        if i >= N {
            break;
        }
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        out[i] = u32::from_le_bytes(b);
    }
    out
}

/// `ENABLE_DISP_POWER_GATING_PARAMETERS_V2_1` (size 4 bytes + 16 reserved = 5 dwords).
pub fn params_disp_power_gating(crtc: u8, enable: bool) -> [u32; 5] {
    let bytes = [crtc, u8::from(enable), 0, 0];
    pack_u32s(&bytes)
}

/// `PIXEL_CLOCK_PARAMETERS_V7` (16 bytes = 4 dwords).
/// `pixel_clock_khz == 0` disables the PLL (`ucCRTC = ATOM_CRTC_INVALID`).
pub fn params_set_pixel_clock_v7(route: &HdmiRoute, crtc: u8, pixel_clock_khz: u32) -> [u32; 4] {
    let mut bytes = [0u8; 16];
    let clk_100hz = pixel_clock_khz.saturating_mul(10);
    bytes[0..4].copy_from_slice(&clk_100hz.to_le_bytes());
    bytes[4] = route.pll_id;
    bytes[5] = route.encoder_id;
    bytes[6] = ATOM_ENCODER_MODE_HDMI;
    bytes[7] = 0; // ucMiscInfo: XTALIN ref, 8-bpc single-link HDMI
    bytes[8] = if pixel_clock_khz == 0 {
        ATOM_CRTC_INVALID
    } else {
        crtc
    };
    bytes[9] = PIXEL_CLOCK_V7_DEEPCOLOR_RATIO_DIS;
    pack_u32s(&bytes)
}

/// `SET_CRTC_USING_DTD_TIMING_PARAMETERS` (24 bytes = 6 dwords).
pub fn params_set_crtc_dtd_timing(crtc: u8, mode: &DisplayMode) -> [u32; 6] {
    let mut bytes = [0u8; 24];
    bytes[0..2].copy_from_slice(&mode.width.to_le_bytes());
    bytes[2..4].copy_from_slice(&mode.h_blank().to_le_bytes());
    bytes[4..6].copy_from_slice(&mode.height.to_le_bytes());
    bytes[6..8].copy_from_slice(&mode.v_blank().to_le_bytes());
    bytes[8..10].copy_from_slice(&mode.h_sync_offset().to_le_bytes());
    bytes[10..12].copy_from_slice(&mode.h_sync_width().to_le_bytes());
    bytes[12..14].copy_from_slice(&mode.v_sync_offset().to_le_bytes());
    bytes[14..16].copy_from_slice(&mode.v_sync_width().to_le_bytes());
    let mut misc: u16 = 0;
    if !mode.hsync_pos {
        misc |= 0x0002; // ATOM_HSYNC_POLARITY (1 = negative)
    }
    if !mode.vsync_pos {
        misc |= 0x0004; // ATOM_VSYNC_POLARITY (1 = negative)
    }
    bytes[16..18].copy_from_slice(&misc.to_le_bytes());
    bytes[18] = 0; // ucH_Border
    bytes[19] = 0; // ucV_Border
    bytes[20] = crtc;
    pack_u32s(&bytes)
}

/// `SET_CRTC_OVERSCAN_PARAMETERS` (12 bytes = 3 dwords), all overscans zero.
pub fn params_set_crtc_overscan(crtc: u8) -> [u32; 3] {
    let mut bytes = [0u8; 12];
    bytes[8] = crtc;
    pack_u32s(&bytes)
}

/// `ENABLE_SCALER_PARAMETERS` (4 bytes = 1 dword).
pub fn params_enable_scaler(crtc: u8, enable: u8) -> [u32; 2] {
    let bytes = [crtc, enable, 0, 0];
    pack_u32s(&bytes)
}

/// `SELECT_CRTC_SOURCE_PARAMETERS_V3` (4 bytes = 1 dword).
pub fn params_select_crtc_source_v3(route: &HdmiRoute, crtc: u8) -> [u32; 2] {
    let bytes = [
        crtc,
        route.dig_encoder_atom_id,
        ATOM_ENCODER_MODE_HDMI,
        PANEL_8BIT_PER_COLOR,
    ];
    pack_u32s(&bytes)
}

/// `ENCODER_STREAM_SETUP_PARAMETERS_V5` (12 bytes = 3 dwords).
pub fn params_dig_encoder_stream_setup_v5(route: &HdmiRoute, pixel_clock_khz: u32) -> [u32; 4] {
    let mut bytes = [0u8; 12];
    bytes[0] = route.dig_encoder;
    bytes[1] = ATOM_ENCODER_CMD_STREAM_SETUP;
    bytes[2] = ATOM_ENCODER_MODE_HDMI;
    bytes[3] = 4; // single-link TMDS = 4 lanes
    let clk_10khz = pixel_clock_khz / 10;
    bytes[4..8].copy_from_slice(&clk_10khz.to_le_bytes());
    bytes[8] = PANEL_8BIT_PER_COLOR;
    bytes[9] = 0; // ucLinkRateIn270Mhz (unused for HDMI)
    pack_u32s(&bytes)
}

/// `DIG_TRANSMITTER_CONTROL_PARAMETERS_V1_6` (16 bytes = 4 dwords).
pub fn params_uniphy_transmitter_v1_6(
    route: &HdmiRoute,
    action: u8,
    pixel_clock_khz: u32,
) -> [u32; 4] {
    let mut bytes = [0u8; 16];
    bytes[0] = route.phy_id;
    bytes[1] = action;
    bytes[2] = ATOM_ENCODER_MODE_HDMI;
    bytes[3] = 4;
    let sym_10khz = pixel_clock_khz / 10;
    bytes[4..8].copy_from_slice(&sym_10khz.to_le_bytes());
    bytes[8] = route.hpd_sel;
    bytes[9] = 1u8 << route.dig_encoder;
    bytes[10] = route.conn_id;
    pack_u32s(&bytes)
}

/// `ENABLE_CRTC_PARAMETERS` / `UpdateCRTC_DoubleBufferRegisters` (4 bytes = 1 dword).
pub fn params_enable_crtc(crtc: u8, enable: bool) -> [u32; 2] {
    let bytes = [crtc, u8::from(enable), 0, 0];
    pack_u32s(&bytes)
}

/// `BLANK_CRTC_PARAMETERS` (8 bytes = 2 dwords), pure black blanking color.
pub fn params_blank_crtc(crtc: u8, blank: bool) -> [u32; 2] {
    let bytes = [
        crtc,
        if blank {
            ATOM_BLANKING
        } else {
            ATOM_BLANKING_OFF
        },
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    pack_u32s(&bytes)
}

pub fn exec_disp_power_gating<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
    enable: bool,
) -> Result<ExecStats, ExecError> {
    let mut p = params_disp_power_gating(crtc, enable);
    vm.execute_table(io, CMD_ENABLE_DISP_POWER_GATING, &mut p)
}

pub fn exec_disp_power_gating_init<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
) -> Result<ExecStats, ExecError> {
    let mut p = pack_u32s::<5>(&[0, ATOM_INIT, 0, 0]);
    vm.execute_table(io, CMD_ENABLE_DISP_POWER_GATING, &mut p)
}

pub fn exec_set_pixel_clock<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    route: &HdmiRoute,
    crtc: u8,
    pixel_clock_khz: u32,
) -> Result<ExecStats, ExecError> {
    let mut p = params_set_pixel_clock_v7(route, crtc, pixel_clock_khz);
    vm.execute_table(io, CMD_SET_PIXEL_CLOCK, &mut p)
}

pub fn exec_set_crtc_dtd_timing<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
    mode: &DisplayMode,
) -> Result<ExecStats, ExecError> {
    let mut p = params_set_crtc_dtd_timing(crtc, mode);
    vm.execute_table(io, CMD_SET_CRTC_USING_DTD_TIMING, &mut p)
}

pub fn exec_set_crtc_overscan<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
) -> Result<ExecStats, ExecError> {
    let mut p = params_set_crtc_overscan(crtc);
    vm.execute_table(io, CMD_SET_CRTC_OVERSCAN, &mut p)
}

pub fn exec_enable_scaler<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
    enable: u8,
) -> Result<ExecStats, ExecError> {
    let mut p = params_enable_scaler(crtc, enable);
    vm.execute_table(io, CMD_ENABLE_SCALER, &mut p)
}

pub fn exec_select_crtc_source<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    route: &HdmiRoute,
    crtc: u8,
) -> Result<ExecStats, ExecError> {
    let mut p = params_select_crtc_source_v3(route, crtc);
    vm.execute_table(io, CMD_SELECT_CRTC_SOURCE, &mut p)
}

pub fn exec_dig_encoder_stream_setup<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    route: &HdmiRoute,
    pixel_clock_khz: u32,
) -> Result<ExecStats, ExecError> {
    let mut p = params_dig_encoder_stream_setup_v5(route, pixel_clock_khz);
    vm.execute_table(io, CMD_DIGX_ENCODER_CONTROL, &mut p)
}

pub fn exec_uniphy_transmitter<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    route: &HdmiRoute,
    action: u8,
    pixel_clock_khz: u32,
) -> Result<ExecStats, ExecError> {
    let mut p = params_uniphy_transmitter_v1_6(route, action, pixel_clock_khz);
    vm.execute_table(io, CMD_UNIPHY_TRANSMITTER_CONTROL, &mut p)
}

pub fn exec_enable_crtc<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
    enable: bool,
) -> Result<ExecStats, ExecError> {
    let mut p = params_enable_crtc(crtc, enable);
    vm.execute_table(io, CMD_ENABLE_CRTC, &mut p)
}

pub fn exec_blank_crtc<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
    blank: bool,
) -> Result<ExecStats, ExecError> {
    let mut p = params_blank_crtc(crtc, blank);
    vm.execute_table(io, CMD_BLANK_CRTC, &mut p)
}

pub fn exec_update_crtc_double_buffer<IO: AtomIo>(
    vm: &mut AtomVm<'_>,
    io: &mut IO,
    crtc: u8,
    lock: bool,
) -> Result<ExecStats, ExecError> {
    let mut p = params_enable_crtc(crtc, lock);
    vm.execute_table(io, CMD_UPDATE_CRTC_DOUBLE_BUFFER, &mut p)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::amdgpu_atombios::parse;
    use crate::amdgpu_edid::ModeSource;
    use alloc::collections::BTreeMap;
    use alloc::vec::Vec;

    struct TraceIo {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        tables: Vec<usize>,
        delays_us: u64,
        last_read_reg: u32,
        same_read_streak: u32,
        polled_regs: Vec<(u32, u32)>,
    }

    impl TraceIo {
        fn new() -> Self {
            let mut regs = BTreeMap::new();
            regs.insert(0x95, 1);
            regs.insert(0x1b9d, 1);
            Self {
                regs,
                writes: Vec::new(),
                tables: Vec::new(),
                delays_us: 0,
                last_read_reg: u32::MAX,
                same_read_streak: 0,
                polled_regs: Vec::new(),
            }
        }
    }

    impl AtomIo for TraceIo {
        fn reg_read(&mut self, reg: u32) -> Result<u32, &'static str> {
            if reg == self.last_read_reg {
                self.same_read_streak = self.same_read_streak.saturating_add(1);
            } else {
                self.last_read_reg = reg;
                self.same_read_streak = 0;
            }
            if reg == 0x95 {
                return Ok(1);
            }
            let base = *self.regs.get(&reg).unwrap_or(&0);
            if self.same_read_streak >= 2 {
                // Simulate hardware status bit transition (lock/ready/done) on a polled register.
                let bit = (self.same_read_streak - 2) % 32;
                let probe = if self.same_read_streak < 34 {
                    base | (1u32 << bit)
                } else {
                    base & !(1u32 << bit)
                };
                if self.same_read_streak == 2 {
                    self.polled_regs.push((reg, base));
                }
                return Ok(probe);
            }
            Ok(base)
        }

        fn reg_write(&mut self, reg: u32, val: u32) -> Result<(), &'static str> {
            self.last_read_reg = u32::MAX;
            self.same_read_streak = 0;
            self.writes.push((reg, val));
            self.regs.insert(reg, val);
            if reg == 0x1b9c {
                let state = if val & 1 != 0 { 0x10000 } else { 0 };
                self.regs.insert(reg, (val & !0x10000) | state);
            } else if reg == 0x1b9d {
                let state = if val & 0x100 != 0 { 1 } else { 0 };
                self.regs.insert(reg, (val & !1) | state);
            }
            Ok(())
        }

        fn delay_us(&mut self, micros: u32) {
            self.delays_us += u64::from(micros);
        }

        fn on_table_enter(&mut self, _depth: usize, index: usize, _offset: usize) {
            self.tables.push(index);
        }
    }

    #[test]
    fn traces_full_polaris10_hdmi_modeset_and_teardown_on_real_vbios() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/stage7/a1/vbios.rom"
        );
        let Ok(rom) = std::fs::read(path) else {
            return;
        };
        let atom = parse(&rom).expect("real RX 570 VBIOS must parse");
        verify_hdmi_cmd_tables(&rom, &atom).expect("all Stage 7 HDMI command table revisions");
        let route = atom.resolve_hdmi_route().expect("HDMI route must resolve");
        let mode_720p = DisplayMode {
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
            source: ModeSource::BaseDtd,
        };

        let mut vm = AtomVm::new(&rom, &atom).expect("AtomVm init");
        let mut io = TraceIo::new();

        // Enable sequence (matches Linux dce_v11_0 + atombios_crtc + atombios_encoders)
        exec_disp_power_gating(&mut vm, &mut io, 0, false).expect("disable disp PG");
        exec_blank_crtc(&mut vm, &mut io, 0, true).expect("blank CRTC0");
        exec_enable_crtc(&mut vm, &mut io, 0, false).expect("disable CRTC0");
        exec_set_pixel_clock(&mut vm, &mut io, &route, 0, mode_720p.pixel_clock_khz)
            .expect("SetPixelClock v1.7");
        exec_set_crtc_dtd_timing(&mut vm, &mut io, 0, &mode_720p)
            .expect("SetCRTC_UsingDTDTiming v2.3");
        exec_set_crtc_overscan(&mut vm, &mut io, 0).expect("SetCRTC_OverScan");
        exec_enable_scaler(&mut vm, &mut io, 0, ATOM_SCALER_DISABLE).expect("EnableScaler");
        exec_select_crtc_source(&mut vm, &mut io, &route, 0).expect("SelectCRTC_Source v1.3");
        exec_dig_encoder_stream_setup(&mut vm, &mut io, &route, mode_720p.pixel_clock_khz)
            .expect("DIGxEncoderControl v1.5");
        exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &route,
            ATOM_TRANSMITTER_ACTION_ENABLE,
            mode_720p.pixel_clock_khz,
        )
        .expect("UNIPHYTransmitterControl ENABLE");
        exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &route,
            ATOM_TRANSMITTER_ACTION_ENABLE_OUTPUT,
            mode_720p.pixel_clock_khz,
        )
        .expect("UNIPHYTransmitterControl ENABLE_OUTPUT");
        exec_enable_crtc(&mut vm, &mut io, 0, true).expect("enable CRTC0");
        exec_blank_crtc(&mut vm, &mut io, 0, false).expect("unblank CRTC0");

        // Teardown sequence (strict reverse order)
        exec_blank_crtc(&mut vm, &mut io, 0, true).expect("teardown blank CRTC0");
        exec_uniphy_transmitter(
            &mut vm,
            &mut io,
            &route,
            ATOM_TRANSMITTER_ACTION_DISABLE_OUTPUT,
            0,
        )
        .expect("UNIPHYTransmitterControl DISABLE_OUTPUT");
        exec_uniphy_transmitter(&mut vm, &mut io, &route, ATOM_TRANSMITTER_ACTION_DISABLE, 0)
            .expect("UNIPHYTransmitterControl DISABLE");
        exec_enable_crtc(&mut vm, &mut io, 0, false).expect("teardown disable CRTC0");
        exec_set_pixel_clock(&mut vm, &mut io, &route, 0, 0).expect("disable pixel clock");

        assert_eq!(vm.stats().unimplemented_ops, 0);
        assert!(io.writes.len() >= 15, "expected display register writes");
        // Verify CRTC0 timing & DIG3/UNIPHYD register families were actually touched
        assert!(
            io.writes
                .iter()
                .any(|&(r, _)| (0x1b80..=0x1bcf).contains(&r))
        );
    }
}
