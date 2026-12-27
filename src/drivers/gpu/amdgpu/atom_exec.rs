//! Pure-Rust AtomBIOS bytecode interpreter and Indirect I/O (IIO) engine.
//!
//! Implements the AtomBIOS command-table virtual machine (opcodes 1..=126) and
//! IndirectIOAccess micro-engine matching Linux `drivers/gpu/drm/amd/amdgpu/atom.c`,
//! with explicit step, call-depth, and ROM bounds enforcement and zero `unsafe`.

#[cfg(host_model)]
extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(host_model))]
use super::atombios::{AtomBios, CMD_ASIC_INIT};
#[cfg(host_model)]
use crate::amdgpu_atombios::{AtomBios, CMD_ASIC_INIT};

/// Maximum number of opcodes (including `0`, which is invalid).
pub const ATOM_OP_CNT: u8 = 127;
/// End-of-table opcode.
pub const ATOM_OP_EOT: u8 = 91;

/// Default maximum bytecode steps per top-level table execution.
pub const DEFAULT_MAX_STEPS: usize = 500_000;
/// Maximum nested `CALL_TABLE` depth.
pub const MAX_CALL_DEPTH: usize = 16;
/// Maximum micro-instructions per single IIO execution.
pub const MAX_IIO_STEPS: usize = 256;
/// Default FB scratch buffer size in bytes if `VRAM_UsageByFirmware` is absent.
pub const DEFAULT_SCRATCH_BYTES: usize = 20 * 1024;
/// Upper cap on FB scratch allocation (256 KiB).
pub const MAX_SCRATCH_BYTES: usize = 256 * 1024;

// Operand source/destination classes.
const ARG_REG: u8 = 0;
const ARG_PS: u8 = 1;
const ARG_WS: u8 = 2;
const ARG_FB: u8 = 3;
const ARG_ID: u8 = 4;
const ARG_IMM: u8 = 5;
const ARG_PLL: u8 = 6;
const ARG_MC: u8 = 7;

// Source alignment encodings.
const SRC_DWORD: u8 = 0;

// Special workspace indices.
const WS_QUOTIENT: u8 = 0x40;
const WS_REMAINDER: u8 = 0x41;
const WS_DATAPTR: u8 = 0x42;
const WS_SHIFT: u8 = 0x43;
const WS_OR_MASK: u8 = 0x44;
const WS_AND_MASK: u8 = 0x45;
const WS_FB_WINDOW: u8 = 0x46;
const WS_ATTRIBUTES: u8 = 0x47;
const WS_REGPTR: u8 = 0x48;

// I/O modes.
const IO_MM: u16 = 0;
const IO_PCI: u16 = 1;
const IO_SYSIO: u16 = 2;
const IO_IIO_FLAG: u16 = 0x80;

// Jump condition codes.
const COND_ABOVE: u8 = 0;
const COND_ABOVE_OR_EQUAL: u8 = 1;
const COND_ALWAYS: u8 = 2;
const COND_BELOW: u8 = 3;
const COND_BELOW_OR_EQUAL: u8 = 4;
const COND_EQUAL: u8 = 5;
const COND_NOT_EQUAL: u8 = 6;

// Switch sentinels.
const CASE_MAGIC: u8 = 0x63;
const CASE_END: u16 = 0x5A5A;

// IIO opcodes.
const IIO_NOP: u8 = 0;
const IIO_START: u8 = 1;
const IIO_READ: u8 = 2;
const IIO_WRITE: u8 = 3;
const IIO_CLEAR: u8 = 4;
const IIO_SET: u8 = 5;
const IIO_MOVE_INDEX: u8 = 6;
const IIO_MOVE_ATTR: u8 = 7;
const IIO_MOVE_DATA: u8 = 8;
const IIO_END: u8 = 9;

const IIO_LEN: [usize; 10] = [1, 2, 3, 3, 3, 3, 4, 4, 4, 3];

const ARG_MASK: [u32; 8] = [
    0xFFFF_FFFF,
    0x0000_FFFF,
    0x00FF_FF00,
    0xFFFF_0000,
    0x0000_00FF,
    0x0000_FF00,
    0x00FF_0000,
    0xFF00_0000,
];

const ARG_SHIFT: [u32; 8] = [0, 0, 8, 16, 0, 8, 16, 24];

const DST_TO_SRC: [[u8; 4]; 8] = [
    [0, 0, 0, 0],
    [1, 2, 3, 0],
    [1, 2, 3, 0],
    [1, 2, 3, 0],
    [4, 5, 6, 7],
    [4, 5, 6, 7],
    [4, 5, 6, 7],
    [4, 5, 6, 7],
];

const DEF_DST: [u8; 8] = [0, 0, 1, 2, 0, 1, 2, 3];

/// Compute a contiguous low-bit mask of `width` bits without shift overflow.
pub fn bit_mask(width: u8) -> u32 {
    if width == 0 {
        0
    } else if width >= 32 {
        u32::MAX
    } else {
        u32::MAX >> (32 - width)
    }
}

/// Apply an AtomBIOS bit-field insertion: clear `width` bits at `dst_shift`
/// in `temp`, then insert `width` bits extracted from `src >> src_shift`.
pub fn iio_move_bits(temp: u32, src: u32, width: u8, src_shift: u8, dst_shift: u8) -> u32 {
    let mask = bit_mask(width);
    let shifted_mask = mask.checked_shl(u32::from(dst_shift)).unwrap_or(0);
    let extracted = src.checked_shr(u32::from(src_shift)).unwrap_or(0) & mask;
    let placed = extracted.checked_shl(u32::from(dst_shift)).unwrap_or(0);
    (temp & !shifted_mask) | placed
}

/// Apply an AtomBIOS destination field merge: replace `align` bits in `saved`
/// with `val` shifted into place.
pub fn merge_dst_field(val: u32, saved: u32, align: u8) -> u32 {
    let idx = usize::from(align & 7);
    let mask = ARG_MASK[idx];
    let shift = ARG_SHIFT[idx];
    ((val.wrapping_shl(shift)) & mask) | (saved & !mask)
}

/// Hardware I/O backend for the AtomBIOS bytecode interpreter.
pub trait AtomIo {
    /// Read a 32-bit MMIO register by DWORD index.
    fn reg_read(&mut self, reg: u32) -> Result<u32, &'static str>;
    /// Write a 32-bit MMIO register by DWORD index.
    fn reg_write(&mut self, reg: u32, val: u32) -> Result<(), &'static str>;
    /// Delay for `micros` microseconds.
    fn delay_us(&mut self, micros: u32);
    /// Delay for `millis` milliseconds (defaults to `delay_us(millis * 1000)`).
    fn delay_ms(&mut self, millis: u32) {
        self.delay_us(millis.saturating_mul(1000));
    }
    /// Read PLL register (returns 0 on Polaris/GCN, matching Linux `cail_pll_read`).
    fn pll_read(&mut self, _reg: u32) -> u32 {
        0
    }
    /// Write PLL register (no-op on Polaris/GCN, matching Linux `cail_pll_write`).
    fn pll_write(&mut self, _reg: u32, _val: u32) {}
    /// Read MC register (returns 0 on Polaris/GCN, matching Linux `cail_mc_read`).
    fn mc_read(&mut self, _reg: u32) -> u32 {
        0
    }
    /// Write MC register (no-op on Polaris/GCN, matching Linux `cail_mc_write`).
    fn mc_write(&mut self, _reg: u32, _val: u32) {}
    /// Optional hook called whenever a command table is entered.
    fn on_table_enter(&mut self, _depth: usize, _index: usize, _offset: usize) {}
    /// Optional hook called for POSTCARD / DEBUG opcodes.
    fn on_debug(&mut self, _is_postcard: bool, _val: u8) {}
}

/// Execution error returned by the AtomBIOS VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecError {
    MissingTable,
    BadTableHeader,
    OutOfBounds,
    StepLimitExceeded,
    CallDepthExceeded,
    IioStepLimitExceeded,
    InvalidOpcode(u8),
    InvalidIioOpcode(u8),
    InvalidSwitchCase,
    Io(&'static str),
}

/// Telemetry collected during a command-table execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecStats {
    pub tables_called: u32,
    pub max_depth: u32,
    pub opcodes_executed: u64,
    pub reg_reads: u64,
    pub reg_writes: u64,
    pub iio_reads: u64,
    pub iio_writes: u64,
    pub delays_us: u64,
    pub delays_ms: u64,
    pub unimplemented_ops: u32,
}

/// Indexed Indirect I/O (IIO) table mapping method IDs (0..256) to ROM offsets.
#[derive(Debug, Clone)]
pub struct IioTable {
    offsets: [u16; 256],
    count: usize,
}

impl IioTable {
    pub fn empty() -> Self {
        Self {
            offsets: [0; 256],
            count: 0,
        }
    }

    /// Index the `IndirectIOAccess` data table starting at `table_offset`.
    pub fn parse(rom: &[u8], table_offset: usize) -> Result<Self, ExecError> {
        let mut iio = Self::empty();
        let mut base = table_offset.checked_add(4).ok_or(ExecError::OutOfBounds)?;
        let mut guard = 0usize;
        while base < rom.len() && rom[base] == IIO_START {
            guard += 1;
            if guard > 256 {
                return Err(ExecError::IioStepLimitExceeded);
            }
            let id = *rom.get(base + 1).ok_or(ExecError::OutOfBounds)?;
            let code_start = base.checked_add(2).ok_or(ExecError::OutOfBounds)?;
            let code_u16 = u16::try_from(code_start).map_err(|_| ExecError::OutOfBounds)?;
            iio.offsets[usize::from(id)] = code_u16;
            iio.count += 1;
            base = code_start;

            let mut inner_guard = 0usize;
            loop {
                let op = *rom.get(base).ok_or(ExecError::OutOfBounds)?;
                if op == IIO_END {
                    base = base.checked_add(3).ok_or(ExecError::OutOfBounds)?;
                    break;
                }
                let len = *IIO_LEN
                    .get(usize::from(op))
                    .ok_or(ExecError::InvalidIioOpcode(op))?;
                base = base.checked_add(len).ok_or(ExecError::OutOfBounds)?;
                if base > rom.len() {
                    return Err(ExecError::OutOfBounds);
                }
                inner_guard += 1;
                if inner_guard > MAX_IIO_STEPS {
                    return Err(ExecError::IioStepLimitExceeded);
                }
            }
        }
        Ok(iio)
    }

    pub fn entry(&self, id: u8) -> Option<usize> {
        let off = self.offsets[usize::from(id)];
        if off == 0 {
            None
        } else {
            Some(usize::from(off))
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }
}

/// Stateful AtomBIOS interpreter context bound to a validated ROM and parsed tables.
pub struct AtomVm<'a> {
    rom: &'a [u8],
    atom: &'a AtomBios,
    iio: IioTable,
    data_block: u16,
    fb_base: u32,
    divmul: [u32; 2],
    io_attr: u16,
    reg_block: u16,
    shift: u8,
    cs_equal: bool,
    cs_above: bool,
    io_mode: u16,
    scratch: Vec<u32>,
    max_steps: usize,
    steps_remaining: usize,
    stats: ExecStats,
}

struct Frame<'p> {
    start: usize,
    end: usize,
    ps: &'p mut [u32],
    ps_shift: usize,
    ws: Vec<u32>,
}

impl<'a> AtomVm<'a> {
    /// Construct a new AtomBIOS VM from a validated ROM slice and parsed AtomBIOS tables.
    pub fn new(rom: &'a [u8], atom: &'a AtomBios) -> Result<Self, ExecError> {
        let iio = match atom.indirect_io_offset {
            Some(off) => IioTable::parse(rom, off)?,
            None => IioTable::empty(),
        };
        let scratch_bytes = atom
            .vram_usage
            .map(|u| usize::from(u.driver_kb).saturating_mul(1024))
            .filter(|&b| b > 0)
            .unwrap_or(DEFAULT_SCRATCH_BYTES)
            .min(MAX_SCRATCH_BYTES);
        let scratch_dwords = scratch_bytes.div_ceil(4);
        Ok(Self {
            rom,
            atom,
            iio,
            data_block: 0,
            fb_base: 0,
            divmul: [0, 0],
            io_attr: 0,
            reg_block: 0,
            shift: 0,
            cs_equal: false,
            cs_above: false,
            io_mode: IO_MM,
            scratch: vec![0u32; scratch_dwords],
            max_steps: DEFAULT_MAX_STEPS,
            steps_remaining: DEFAULT_MAX_STEPS,
            stats: ExecStats::default(),
        })
    }

    #[cfg(any(test, host_model))]
    pub fn set_max_steps(&mut self, max_steps: usize) {
        self.max_steps = max_steps;
    }

    pub fn iio_count(&self) -> usize {
        self.iio.count()
    }

    pub fn scratch_len_bytes(&self) -> usize {
        self.scratch.len() * 4
    }

    pub fn stats(&self) -> ExecStats {
        self.stats
    }

    /// Execute the standard Polaris `ASIC_Init` (command table 0) with default
    /// SCLK and MCLK from `FirmwareInfo`, matching `amdgpu_atom_asic_init()`.
    pub fn execute_asic_init<IO: AtomIo>(&mut self, io: &mut IO) -> Result<ExecStats, ExecError> {
        let sclk = self.atom.firmware_info.default_sclk_10khz;
        let mclk = self.atom.firmware_info.default_mclk_10khz;
        if sclk == 0 || mclk == 0 {
            return Err(ExecError::BadTableHeader);
        }
        let mut params = [0u32; 16];
        params[0] = sclk;
        params[1] = mclk;
        self.execute_table(io, CMD_ASIC_INIT, &mut params)
    }

    /// Execute command table `index` with parameter-space slice `params`.
    pub fn execute_table<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        index: usize,
        params: &mut [u32],
    ) -> Result<ExecStats, ExecError> {
        self.data_block = 0;
        self.reg_block = 0;
        self.fb_base = 0;
        self.io_mode = IO_MM;
        self.divmul = [0, 0];
        self.io_attr = 0;
        self.shift = 0;
        self.cs_equal = false;
        self.cs_above = false;
        self.steps_remaining = self.max_steps;
        self.stats = ExecStats::default();
        self.execute_table_inner(io, index, params, 0)?;
        Ok(self.stats)
    }

    fn execute_table_inner<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        index: usize,
        params: &mut [u32],
        depth: usize,
    ) -> Result<(), ExecError> {
        if depth >= MAX_CALL_DEPTH {
            return Err(ExecError::CallDepthExceeded);
        }
        let base = match self.atom.cmd_table.slot(index) {
            Some(off) if off != 0 => off,
            _ => return Err(ExecError::MissingTable),
        };
        let len = usize::from(self.rom_u16(base)?);
        if len < 7 {
            return Err(ExecError::BadTableHeader);
        }
        let end = base.checked_add(len).ok_or(ExecError::OutOfBounds)?;
        if end > self.rom.len() {
            return Err(ExecError::OutOfBounds);
        }
        let ws_count = usize::from(self.rom_u8(base + 4)?);
        let ps_bytes = usize::from(self.rom_u8(base + 5)? & 0x7F);

        self.stats.tables_called = self.stats.tables_called.saturating_add(1);
        let depth_u32 = (depth as u32) + 1;
        if depth_u32 > self.stats.max_depth {
            self.stats.max_depth = depth_u32;
        }
        io.on_table_enter(depth, index, base);

        let mut frame = Frame {
            start: base,
            end,
            ps: params,
            ps_shift: ps_bytes / 4,
            ws: vec![0u32; ws_count],
        };
        let mut ptr = base + 6;

        loop {
            if self.steps_remaining == 0 {
                return Err(ExecError::StepLimitExceeded);
            }
            self.steps_remaining -= 1;

            if ptr < frame.start || ptr >= frame.end {
                return Err(ExecError::OutOfBounds);
            }
            let op = self.read_u8(&mut ptr)?;
            self.stats.opcodes_executed = self.stats.opcodes_executed.saturating_add(1);

            if op == ATOM_OP_EOT {
                return Ok(());
            }
            if op == 0 || op >= ATOM_OP_CNT {
                return Err(ExecError::InvalidOpcode(op));
            }
            self.dispatch(io, &mut frame, &mut ptr, op, depth)?;
        }
    }

    fn dispatch<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        op: u8,
        depth: usize,
    ) -> Result<(), ExecError> {
        match op {
            1..=6 => self.op_move(io, frame, ptr, op - 1),
            7..=12 => self.op_alu(io, frame, ptr, op - 7, |d, s| d & s),
            13..=18 => self.op_alu(io, frame, ptr, op - 13, |d, s| d | s),
            19..=24 => self.op_shift_imm(io, frame, ptr, op - 19, true),
            25..=30 => self.op_shift_imm(io, frame, ptr, op - 25, false),
            31..=36 => self.op_mul(io, frame, ptr, op - 31),
            37..=42 => self.op_div(io, frame, ptr, op - 37),
            43..=48 => self.op_alu(io, frame, ptr, op - 43, u32::wrapping_add),
            49..=54 => self.op_alu(io, frame, ptr, op - 49, u32::wrapping_sub),
            55 => {
                let port = self.read_u16(ptr)?;
                self.io_mode = if port == 0 {
                    IO_MM
                } else {
                    IO_IIO_FLAG | (port & 0x7F)
                };
                Ok(())
            }
            56 => {
                let _ = self.read_u8(ptr)?;
                self.io_mode = IO_PCI;
                Ok(())
            }
            57 => {
                let _ = self.read_u8(ptr)?;
                self.io_mode = IO_SYSIO;
                Ok(())
            }
            58 => {
                self.reg_block = self.read_u16(ptr)?;
                Ok(())
            }
            59 => {
                let attr = self.read_u8(ptr)?;
                self.fb_base = self.get_src(io, frame, attr, ptr)?;
                Ok(())
            }
            60..=65 => self.op_compare(io, frame, ptr, op - 60),
            66 => self.op_switch(io, frame, ptr),
            67 => self.op_jump(frame, ptr, COND_ALWAYS),
            68 => self.op_jump(frame, ptr, COND_EQUAL),
            69 => self.op_jump(frame, ptr, COND_BELOW),
            70 => self.op_jump(frame, ptr, COND_ABOVE),
            71 => self.op_jump(frame, ptr, COND_BELOW_OR_EQUAL),
            72 => self.op_jump(frame, ptr, COND_ABOVE_OR_EQUAL),
            73 => self.op_jump(frame, ptr, COND_NOT_EQUAL),
            74..=79 => self.op_test(io, frame, ptr, op - 74),
            80 => {
                let count = u32::from(self.read_u8(ptr)?);
                self.stats.delays_ms = self.stats.delays_ms.saturating_add(u64::from(count));
                io.delay_ms(count);
                Ok(())
            }
            81 => {
                let count = u32::from(self.read_u8(ptr)?);
                self.stats.delays_us = self.stats.delays_us.saturating_add(u64::from(count));
                io.delay_us(count);
                Ok(())
            }
            82 => {
                let idx = usize::from(self.read_u8(ptr)?);
                if matches!(self.atom.cmd_table.slot(idx), Some(off) if off != 0) {
                    let shift = frame.ps_shift.min(frame.ps.len());
                    self.execute_table_inner(io, idx, &mut frame.ps[shift..], depth + 1)?;
                }
                Ok(())
            }
            83 | 100 | 101 => {
                // REPEAT, SAVEREG, RESTOREREG: unimplemented in Linux atom.c as well.
                self.stats.unimplemented_ops = self.stats.unimplemented_ops.saturating_add(1);
                Ok(())
            }
            84..=89 => self.op_clear(io, frame, ptr, op - 84),
            90 | 99 => Ok(()), // NOP, BEEP
            92..=97 => self.op_mask(io, frame, ptr, op - 92),
            98 => {
                let val = self.read_u8(ptr)?;
                io.on_debug(true, val);
                Ok(())
            }
            102 => {
                let idx = self.read_u8(ptr)?;
                self.data_block = if idx == 0 {
                    0
                } else if idx == 255 {
                    u16::try_from(frame.start).map_err(|_| ExecError::OutOfBounds)?
                } else {
                    let off = self.atom.data_table.slot(usize::from(idx)).unwrap_or(0);
                    u16::try_from(off).map_err(|_| ExecError::OutOfBounds)?
                };
                Ok(())
            }
            103..=108 => self.op_alu(io, frame, ptr, op - 103, |d, s| d ^ s),
            109..=114 => self.op_sh_full(io, frame, ptr, op - 109, true),
            115..=120 => self.op_sh_full(io, frame, ptr, op - 115, false),
            121 => {
                let val = self.read_u8(ptr)?;
                io.on_debug(false, val);
                Ok(())
            }
            122 => {
                let skip = usize::from(self.read_u16(ptr)?);
                *ptr = ptr.checked_add(skip).ok_or(ExecError::OutOfBounds)?;
                if *ptr > frame.end {
                    return Err(ExecError::OutOfBounds);
                }
                Ok(())
            }
            123 => self.op_mul32(io, frame, ptr, ARG_PS),
            124 => self.op_mul32(io, frame, ptr, ARG_WS),
            125 => self.op_div32(io, frame, ptr, ARG_PS),
            126 => self.op_div32(io, frame, ptr, ARG_WS),
            _ => Err(ExecError::InvalidOpcode(op)),
        }
    }

    fn op_move<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let mut dptr = *ptr;
        let saved = if ((attr >> 3) & 7) != SRC_DWORD {
            let mut s = 0u32;
            let _ = self.get_dst(io, frame, arg, attr, ptr, Some(&mut s))?;
            s
        } else {
            self.skip_dst(arg, attr, ptr)?;
            0xCDCD_CDCD
        };
        let src = self.get_src(io, frame, attr, ptr)?;
        self.put_dst(io, frame, arg, attr, &mut dptr, src, saved)
    }

    fn op_alu<IO: AtomIo, F: FnOnce(u32, u32) -> u32>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
        f: F,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let mut dptr = *ptr;
        let mut saved = 0u32;
        let dst = self.get_dst(io, frame, arg, attr, ptr, Some(&mut saved))?;
        let src = self.get_src(io, frame, attr, ptr)?;
        self.put_dst(io, frame, arg, attr, &mut dptr, f(dst, src), saved)
    }

    fn op_clear<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let raw_attr = self.read_u8(ptr)?;
        let mut dptr = *ptr;
        let align_bits = raw_attr & 0x38;
        let attr = align_bits | (DEF_DST[usize::from(align_bits >> 3)] << 6);
        let mut saved = 0u32;
        let _ = self.get_dst(io, frame, arg, attr, ptr, Some(&mut saved))?;
        self.put_dst(io, frame, arg, attr, &mut dptr, 0, saved)
    }

    fn op_mask<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let mut dptr = *ptr;
        let mut saved = 0u32;
        let dst = self.get_dst(io, frame, arg, attr, ptr, Some(&mut saved))?;
        let mask = self.get_src_direct((attr >> 3) & 7, ptr)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        self.put_dst(io, frame, arg, attr, &mut dptr, (dst & mask) | src, saved)
    }

    fn op_shift_imm<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
        left: bool,
    ) -> Result<(), ExecError> {
        let raw_attr = self.read_u8(ptr)?;
        let mut dptr = *ptr;
        let align_bits = raw_attr & 0x38;
        let attr = align_bits | (DEF_DST[usize::from(align_bits >> 3)] << 6);
        let mut saved = 0u32;
        let dst = self.get_dst(io, frame, arg, attr, ptr, Some(&mut saved))?;
        let shift = u32::from(self.read_u8(ptr)?);
        let res = if left {
            dst.wrapping_shl(shift)
        } else {
            dst.wrapping_shr(shift)
        };
        self.put_dst(io, frame, arg, attr, &mut dptr, res, saved)
    }

    fn op_sh_full<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
        left: bool,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let mut dptr = *ptr;
        let dst_align =
            usize::from(DST_TO_SRC[usize::from((attr >> 3) & 7)][usize::from((attr >> 6) & 3)]);
        let mut saved = 0u32;
        let _ = self.get_dst(io, frame, arg, attr, ptr, Some(&mut saved))?;
        let shift = self.get_src(io, frame, attr, ptr)?;
        let mut res = if left {
            saved.wrapping_shl(shift)
        } else {
            saved.wrapping_shr(shift)
        };
        res &= ARG_MASK[dst_align];
        res >>= ARG_SHIFT[dst_align];
        self.put_dst(io, frame, arg, attr, &mut dptr, res, saved)
    }

    fn op_mul<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let dst = self.get_dst(io, frame, arg, attr, ptr, None)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        self.divmul[0] = dst.wrapping_mul(src);
        Ok(())
    }

    fn op_mul32<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let dst = self.get_dst(io, frame, arg, attr, ptr, None)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        let val64 = u64::from(dst) * u64::from(src);
        self.divmul[0] = val64 as u32;
        self.divmul[1] = (val64 >> 32) as u32;
        Ok(())
    }

    fn op_div<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let dst = self.get_dst(io, frame, arg, attr, ptr, None)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        if let Some(q) = dst.checked_div(src) {
            self.divmul[0] = q;
            self.divmul[1] = dst % src;
        } else {
            self.divmul[0] = 0;
            self.divmul[1] = 0;
        }
        Ok(())
    }

    fn op_div32<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let dst = self.get_dst(io, frame, arg, attr, ptr, None)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        if src != 0 {
            // Matches Linux atom.c: do_div(val64, src) writes 64-bit quotient into val64.
            let val64 = u64::from(dst) | (u64::from(self.divmul[1]) << 32);
            let q = val64 / u64::from(src);
            self.divmul[0] = q as u32;
            self.divmul[1] = (q >> 32) as u32;
        } else {
            self.divmul[0] = 0;
            self.divmul[1] = 0;
        }
        Ok(())
    }

    fn op_compare<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let dst = self.get_dst(io, frame, arg, attr, ptr, None)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        self.cs_equal = dst == src;
        self.cs_above = dst > src;
        Ok(())
    }

    fn op_test<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
        arg: u8,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let dst = self.get_dst(io, frame, arg, attr, ptr, None)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        self.cs_equal = (dst & src) == 0;
        Ok(())
    }

    fn op_jump(&mut self, frame: &Frame<'_>, ptr: &mut usize, cond: u8) -> Result<(), ExecError> {
        let target = usize::from(self.read_u16(ptr)?);
        let execute = match cond {
            COND_ABOVE => self.cs_above,
            COND_ABOVE_OR_EQUAL => self.cs_above || self.cs_equal,
            COND_ALWAYS => true,
            COND_BELOW => !(self.cs_above || self.cs_equal),
            COND_BELOW_OR_EQUAL => !self.cs_above,
            COND_EQUAL => self.cs_equal,
            COND_NOT_EQUAL => !self.cs_equal,
            _ => false,
        };
        if execute {
            let dest = frame
                .start
                .checked_add(target)
                .ok_or(ExecError::OutOfBounds)?;
            if dest < frame.start || dest >= frame.end {
                return Err(ExecError::OutOfBounds);
            }
            *ptr = dest;
        }
        Ok(())
    }

    fn op_switch<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        ptr: &mut usize,
    ) -> Result<(), ExecError> {
        let attr = self.read_u8(ptr)?;
        let src = self.get_src(io, frame, attr, ptr)?;
        loop {
            if self.steps_remaining == 0 {
                return Err(ExecError::StepLimitExceeded);
            }
            self.steps_remaining -= 1;

            if self.rom_u16(*ptr)? == CASE_END {
                *ptr = ptr.checked_add(2).ok_or(ExecError::OutOfBounds)?;
                return Ok(());
            }
            if self.rom_u8(*ptr)? != CASE_MAGIC {
                return Err(ExecError::InvalidSwitchCase);
            }
            *ptr = ptr.checked_add(1).ok_or(ExecError::OutOfBounds)?;
            let val = self.get_src(io, frame, (attr & 0x38) | ARG_IMM, ptr)?;
            let target = usize::from(self.read_u16(ptr)?);
            if val == src {
                let dest = frame
                    .start
                    .checked_add(target)
                    .ok_or(ExecError::OutOfBounds)?;
                if dest < frame.start || dest >= frame.end {
                    return Err(ExecError::OutOfBounds);
                }
                *ptr = dest;
                return Ok(());
            }
        }
    }

    fn get_src<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &Frame<'_>,
        attr: u8,
        ptr: &mut usize,
    ) -> Result<u32, ExecError> {
        self.get_src_int(io, frame, attr, ptr, None)
    }

    fn get_dst<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &Frame<'_>,
        arg: u8,
        attr: u8,
        ptr: &mut usize,
        saved: Option<&mut u32>,
    ) -> Result<u32, ExecError> {
        let dst_align = DST_TO_SRC[usize::from((attr >> 3) & 7)][usize::from((attr >> 6) & 3)];
        self.get_src_int(io, frame, (arg & 7) | (dst_align << 3), ptr, saved)
    }

    fn get_src_int<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &Frame<'_>,
        attr: u8,
        ptr: &mut usize,
        saved: Option<&mut u32>,
    ) -> Result<u32, ExecError> {
        let arg = attr & 7;
        let align = usize::from((attr >> 3) & 7);
        let mut val: u32 = match arg {
            ARG_REG => {
                let idx = u32::from(self.read_u16(ptr)?) + u32::from(self.reg_block);
                self.read_reg(io, idx)?
            }
            ARG_PS => {
                let idx = usize::from(self.read_u8(ptr)?);
                frame.ps.get(idx).copied().unwrap_or(0)
            }
            ARG_WS => {
                let idx = self.read_u8(ptr)?;
                match idx {
                    WS_QUOTIENT => self.divmul[0],
                    WS_REMAINDER => self.divmul[1],
                    WS_DATAPTR => u32::from(self.data_block),
                    WS_SHIFT => u32::from(self.shift),
                    WS_OR_MASK => 1u32.wrapping_shl(u32::from(self.shift)),
                    WS_AND_MASK => !(1u32.wrapping_shl(u32::from(self.shift))),
                    WS_FB_WINDOW => self.fb_base,
                    WS_ATTRIBUTES => u32::from(self.io_attr),
                    WS_REGPTR => u32::from(self.reg_block),
                    _ => frame.ws.get(usize::from(idx)).copied().unwrap_or(0),
                }
            }
            ARG_ID => {
                let idx = usize::from(self.read_u16(ptr)?);
                let off = idx
                    .checked_add(usize::from(self.data_block))
                    .ok_or(ExecError::OutOfBounds)?;
                self.rom_u32_padded(off)?
            }
            ARG_FB => {
                let idx = usize::from(self.read_u8(ptr)?);
                let dw = (self.fb_base as usize / 4).checked_add(idx);
                dw.and_then(|i| self.scratch.get(i).copied()).unwrap_or(0)
            }
            ARG_IMM => return self.get_src_direct((attr >> 3) & 7, ptr),
            ARG_PLL => {
                let idx = u32::from(self.read_u8(ptr)?);
                io.pll_read(idx)
            }
            ARG_MC => {
                let idx = u32::from(self.read_u8(ptr)?);
                io.mc_read(idx)
            }
            _ => 0,
        };
        if let Some(s) = saved {
            *s = val;
        }
        val &= ARG_MASK[align];
        val >>= ARG_SHIFT[align];
        Ok(val)
    }

    fn get_src_direct(&self, align: u8, ptr: &mut usize) -> Result<u32, ExecError> {
        match align & 7 {
            0 => self.read_u32(ptr),
            1..=3 => Ok(u32::from(self.read_u16(ptr)?)),
            _ => Ok(u32::from(self.read_u8(ptr)?)),
        }
    }

    fn skip_dst(&self, arg: u8, attr: u8, ptr: &mut usize) -> Result<(), ExecError> {
        let dst_align = DST_TO_SRC[usize::from((attr >> 3) & 7)][usize::from((attr >> 6) & 3)];
        let advance = match arg & 7 {
            ARG_REG | ARG_ID => 2,
            ARG_PLL | ARG_MC | ARG_PS | ARG_WS | ARG_FB => 1,
            ARG_IMM => match dst_align {
                0 => 4,
                1..=3 => 2,
                _ => 1,
            },
            _ => 0,
        };
        *ptr = ptr.checked_add(advance).ok_or(ExecError::OutOfBounds)?;
        if *ptr > self.rom.len() {
            return Err(ExecError::OutOfBounds);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn put_dst<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        frame: &mut Frame<'_>,
        arg: u8,
        attr: u8,
        ptr: &mut usize,
        val: u32,
        saved: u32,
    ) -> Result<(), ExecError> {
        let align = DST_TO_SRC[usize::from((attr >> 3) & 7)][usize::from((attr >> 6) & 3)];
        let merged = merge_dst_field(val, saved, align);
        match arg & 7 {
            ARG_REG => {
                let idx = u32::from(self.read_u16(ptr)?) + u32::from(self.reg_block);
                self.write_reg(io, idx, merged)?;
            }
            ARG_PS => {
                let idx = usize::from(self.read_u8(ptr)?);
                if let Some(slot) = frame.ps.get_mut(idx) {
                    *slot = merged;
                }
            }
            ARG_WS => {
                let idx = self.read_u8(ptr)?;
                match idx {
                    WS_QUOTIENT => self.divmul[0] = merged,
                    WS_REMAINDER => self.divmul[1] = merged,
                    WS_DATAPTR => self.data_block = merged as u16,
                    WS_SHIFT => self.shift = merged as u8,
                    WS_OR_MASK | WS_AND_MASK => {}
                    WS_FB_WINDOW => self.fb_base = merged,
                    WS_ATTRIBUTES => self.io_attr = merged as u16,
                    WS_REGPTR => self.reg_block = merged as u16,
                    _ => {
                        if let Some(slot) = frame.ws.get_mut(usize::from(idx)) {
                            *slot = merged;
                        }
                    }
                }
            }
            ARG_FB => {
                let idx = usize::from(self.read_u8(ptr)?);
                if let Some(dw) = (self.fb_base as usize / 4).checked_add(idx)
                    && let Some(slot) = self.scratch.get_mut(dw)
                {
                    *slot = merged;
                }
            }
            ARG_PLL => {
                let idx = u32::from(self.read_u8(ptr)?);
                io.pll_write(idx, merged);
            }
            ARG_MC => {
                let idx = u32::from(self.read_u8(ptr)?);
                io.mc_write(idx, merged);
            }
            _ => {}
        }
        Ok(())
    }

    fn read_reg<IO: AtomIo>(&mut self, io: &mut IO, idx: u32) -> Result<u32, ExecError> {
        match self.io_mode {
            IO_MM => {
                self.stats.reg_reads = self.stats.reg_reads.saturating_add(1);
                io.reg_read(idx).map_err(ExecError::Io)
            }
            IO_PCI | IO_SYSIO => Ok(0),
            mode if (mode & IO_IIO_FLAG) != 0 => {
                let method = (mode & 0x7F) as u8;
                if let Some(base) = self.iio.entry(method) {
                    self.stats.iio_reads = self.stats.iio_reads.saturating_add(1);
                    self.execute_iio(io, base, idx, 0)
                } else {
                    Ok(0)
                }
            }
            _ => Ok(0),
        }
    }

    fn write_reg<IO: AtomIo>(&mut self, io: &mut IO, idx: u32, val: u32) -> Result<(), ExecError> {
        match self.io_mode {
            IO_MM => {
                self.stats.reg_writes = self.stats.reg_writes.saturating_add(1);
                // Linux atom.c: MM_INDEX (idx == 0) receives a DWORD index scaled to bytes.
                let out = if idx == 0 { val.wrapping_shl(2) } else { val };
                io.reg_write(idx, out).map_err(ExecError::Io)
            }
            IO_PCI | IO_SYSIO => Ok(()),
            mode if (mode & IO_IIO_FLAG) != 0 => {
                let method = (mode & 0xFF) as u8;
                if let Some(base) = self.iio.entry(method) {
                    self.stats.iio_writes = self.stats.iio_writes.saturating_add(1);
                    let _ = self.execute_iio(io, base, idx, val)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn execute_iio<IO: AtomIo>(
        &mut self,
        io: &mut IO,
        mut base: usize,
        index: u32,
        data: u32,
    ) -> Result<u32, ExecError> {
        let mut temp: u32 = 0xCDCD_CDCD;
        for _ in 0..MAX_IIO_STEPS {
            let op = self.rom_u8(base)?;
            match op {
                IIO_NOP => base += 1,
                IIO_READ => {
                    let reg = u32::from(self.rom_u16(base + 1)?);
                    self.stats.reg_reads = self.stats.reg_reads.saturating_add(1);
                    temp = io.reg_read(reg).map_err(ExecError::Io)?;
                    base += 3;
                }
                IIO_WRITE => {
                    let reg = u32::from(self.rom_u16(base + 1)?);
                    self.stats.reg_writes = self.stats.reg_writes.saturating_add(1);
                    io.reg_write(reg, temp).map_err(ExecError::Io)?;
                    base += 3;
                }
                IIO_CLEAR => {
                    let width = self.rom_u8(base + 1)?;
                    let shift = self.rom_u8(base + 2)?;
                    let mask = bit_mask(width).checked_shl(u32::from(shift)).unwrap_or(0);
                    temp &= !mask;
                    base += 3;
                }
                IIO_SET => {
                    let width = self.rom_u8(base + 1)?;
                    let shift = self.rom_u8(base + 2)?;
                    let mask = bit_mask(width).checked_shl(u32::from(shift)).unwrap_or(0);
                    temp |= mask;
                    base += 3;
                }
                IIO_MOVE_INDEX => {
                    let w = self.rom_u8(base + 1)?;
                    let ss = self.rom_u8(base + 2)?;
                    let ds = self.rom_u8(base + 3)?;
                    temp = iio_move_bits(temp, index, w, ss, ds);
                    base += 4;
                }
                IIO_MOVE_DATA => {
                    let w = self.rom_u8(base + 1)?;
                    let ss = self.rom_u8(base + 2)?;
                    let ds = self.rom_u8(base + 3)?;
                    temp = iio_move_bits(temp, data, w, ss, ds);
                    base += 4;
                }
                IIO_MOVE_ATTR => {
                    let w = self.rom_u8(base + 1)?;
                    let ss = self.rom_u8(base + 2)?;
                    let ds = self.rom_u8(base + 3)?;
                    temp = iio_move_bits(temp, u32::from(self.io_attr), w, ss, ds);
                    base += 4;
                }
                IIO_END => return Ok(temp),
                other => return Err(ExecError::InvalidIioOpcode(other)),
            }
        }
        Err(ExecError::IioStepLimitExceeded)
    }

    fn rom_u8(&self, offset: usize) -> Result<u8, ExecError> {
        self.rom.get(offset).copied().ok_or(ExecError::OutOfBounds)
    }

    fn rom_u16(&self, offset: usize) -> Result<u16, ExecError> {
        let end = offset.checked_add(2).ok_or(ExecError::OutOfBounds)?;
        let s = self.rom.get(offset..end).ok_or(ExecError::OutOfBounds)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn rom_u32_padded(&self, offset: usize) -> Result<u32, ExecError> {
        if offset >= self.rom.len() {
            return Err(ExecError::OutOfBounds);
        }
        let mut bytes = [0u8; 4];
        let avail = (self.rom.len() - offset).min(4);
        bytes[..avail].copy_from_slice(&self.rom[offset..offset + avail]);
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_u8(&self, ptr: &mut usize) -> Result<u8, ExecError> {
        let v = self.rom_u8(*ptr)?;
        *ptr += 1;
        Ok(v)
    }

    fn read_u16(&self, ptr: &mut usize) -> Result<u16, ExecError> {
        let v = self.rom_u16(*ptr)?;
        *ptr += 2;
        Ok(v)
    }

    fn read_u32(&self, ptr: &mut usize) -> Result<u32, ExecError> {
        let end = ptr.checked_add(4).ok_or(ExecError::OutOfBounds)?;
        let s = self.rom.get(*ptr..end).ok_or(ExecError::OutOfBounds)?;
        *ptr = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amdgpu_atombios;
    use alloc::collections::BTreeMap;

    #[derive(Default)]
    struct MockIo {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        delays_us: u64,
        delays_ms: u64,
        tables: Vec<usize>,
    }

    impl AtomIo for MockIo {
        fn reg_read(&mut self, reg: u32) -> Result<u32, &'static str> {
            Ok(self.regs.get(&reg).copied().unwrap_or(0))
        }

        fn reg_write(&mut self, reg: u32, val: u32) -> Result<(), &'static str> {
            self.regs.insert(reg, val);
            self.writes.push((reg, val));
            Ok(())
        }

        fn delay_us(&mut self, micros: u32) {
            self.delays_us += u64::from(micros);
        }

        fn delay_ms(&mut self, millis: u32) {
            self.delays_ms += u64::from(millis);
        }

        fn on_table_enter(&mut self, _depth: usize, index: usize, _offset: usize) {
            self.tables.push(index);
        }
    }

    fn build_rom_with_cmds(cmd0: &[u8], cmd1: &[u8], iio_body: &[u8]) -> Vec<u8> {
        let mut rom = vec![0u8; 4096];
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[2] = 8;
        rom[0x48..0x4a].copy_from_slice(&0x0100u16.to_le_bytes());

        // ATOM_ROM_HEADER at 0x0100
        rom[0x0100..0x0102].copy_from_slice(&36u16.to_le_bytes());
        rom[0x0102] = 1;
        rom[0x0103] = 1;
        rom[0x0104..0x0108].copy_from_slice(b"ATOM");
        rom[0x011e..0x0120].copy_from_slice(&0x0200u16.to_le_bytes()); // cmd master
        rom[0x0120..0x0122].copy_from_slice(&0x0240u16.to_le_bytes()); // data master

        // MasterCommandTable at 0x0200 (2 slots: cmd0 at 0x0600, cmd1 at 0x0800)
        rom[0x0200..0x0202].copy_from_slice(&8u16.to_le_bytes());
        rom[0x0202] = 1;
        rom[0x0203] = 1;
        rom[0x0204..0x0206].copy_from_slice(&0x0600u16.to_le_bytes());
        if !cmd1.is_empty() {
            rom[0x0206..0x0208].copy_from_slice(&0x0800u16.to_le_bytes());
        }

        // Write cmd0 header + body at 0x0600 (ws=4, ps=8 bytes)
        let len0 = (6 + cmd0.len()) as u16;
        rom[0x0600..0x0602].copy_from_slice(&len0.to_le_bytes());
        rom[0x0602] = 1;
        rom[0x0603] = 2;
        rom[0x0604] = 4; // ws
        rom[0x0605] = 8; // ps (2 dwords -> ps_shift = 2)
        rom[0x0606..0x0606 + cmd0.len()].copy_from_slice(cmd0);

        if !cmd1.is_empty() {
            let len1 = (6 + cmd1.len()) as u16;
            rom[0x0800..0x0802].copy_from_slice(&len1.to_le_bytes());
            rom[0x0802] = 1;
            rom[0x0803] = 1;
            rom[0x0804] = 2;
            rom[0x0805] = 4;
            rom[0x0806..0x0806 + cmd1.len()].copy_from_slice(cmd1);
        }

        // MasterDataTable at 0x0240 (30 slots)
        rom[0x0240..0x0242].copy_from_slice(&64u16.to_le_bytes());
        rom[0x0242] = 1;
        rom[0x0243] = 1;
        // Slot 4: FirmwareInfo at 0x0400
        rom[0x0240 + 4 + 4 * 2..0x0240 + 4 + 4 * 2 + 2].copy_from_slice(&0x0400u16.to_le_bytes());
        rom[0x0400..0x0402].copy_from_slice(&108u16.to_le_bytes());
        rom[0x0402] = 2;
        rom[0x0403] = 2;
        rom[0x0408..0x040c].copy_from_slice(&30_000u32.to_le_bytes());
        rom[0x040c..0x0410].copy_from_slice(&40_000u32.to_le_bytes());

        // Slot 23: IndirectIOAccess at 0x0a00
        if !iio_body.is_empty() {
            rom[0x0240 + 4 + 23 * 2..0x0240 + 4 + 23 * 2 + 2]
                .copy_from_slice(&0x0a00u16.to_le_bytes());
            let ilen = (4 + iio_body.len()) as u16;
            rom[0x0a00..0x0a02].copy_from_slice(&ilen.to_le_bytes());
            rom[0x0a02] = 1;
            rom[0x0a03] = 1;
            rom[0x0a04..0x0a04 + iio_body.len()].copy_from_slice(iio_body);
        }

        // Slot 28: VRAM_Info at 0x0500 (v2.2 header = 20B + 1 module = 56B -> 76B)
        rom[0x0240 + 4 + 28 * 2..0x0240 + 4 + 28 * 2 + 2].copy_from_slice(&0x0500u16.to_le_bytes());
        rom[0x0500..0x0502].copy_from_slice(&76u16.to_le_bytes());
        rom[0x0502] = 2;
        rom[0x0503] = 2;
        rom[0x0510] = 1; // 1 module
        rom[0x0511] = 8; // module_ver
        let m = 0x0514usize;
        rom[m + 4..m + 6].copy_from_slice(&56u16.to_le_bytes());
        rom[m + 8] = 0x50; // GDDR5
        rom[m + 9] = 0x86; // SK Hynix
        rom[m + 14..m + 16].copy_from_slice(&8192u16.to_le_bytes());

        rom
    }

    #[test]
    fn executes_alu_jumps_switch_calltable_and_mm_index_shift() {
        // Sub-table 1: MOVE REG[0x0020], PS[0] ; EOT
        let cmd1 = [
            1,      // MOVE_REG
            ARG_PS, // DWORD src=PS, dst=DWORD
            0x20,
            0x00, // REG[0x0020]
            0x00, // PS[0] (which is caller's PS[2] due to ps_shift=2!)
            ATOM_OP_EOT,
        ];
        // Main table 0:
        // 1. MOVE WS[0], PS[0] (30000)
        // 2. ADD WS[0], IMM 10000 -> 40000
        // 3. COMPARE WS[0], PS[1] (40000) -> equal
        // 4. JUMP_NOT_EQUAL -> skip (should NOT jump)
        // 5. MOVE PS[2], WS[0] -> 40000
        // 6. CALL_TABLE 1 -> writes REG[0x0020] = 40000
        // 7. MOVE REG[0x0000], IMM 0x10 -> MM_INDEX gets 0x10 << 2 = 0x40
        // 8. DELAY_US 5
        // 9. EOT
        let mut cmd0 = Vec::new();
        // MOVE WS[0], PS[0]
        cmd0.extend_from_slice(&[3, ARG_PS, 0, 0]);
        // ADD WS[0], IMM 10000
        cmd0.extend_from_slice(&[45, ARG_IMM, 0]);
        cmd0.extend_from_slice(&10_000u32.to_le_bytes());
        // COMPARE WS[0], PS[1]
        cmd0.extend_from_slice(&[62, ARG_PS, 0, 1]);
        // JUMP_NOT_EQUAL to EOT (placeholder, not taken)
        cmd0.extend_from_slice(&[73, 0x06, 0x00]);
        // MOVE PS[2], WS[0]
        cmd0.extend_from_slice(&[2, ARG_WS, 2, 0]);
        // CALL_TABLE 1
        cmd0.extend_from_slice(&[82, 1]);
        // MOVE REG[0], IMM 0x10
        cmd0.extend_from_slice(&[1, ARG_IMM, 0x00, 0x00]);
        cmd0.extend_from_slice(&0x10u32.to_le_bytes());
        // DELAY_US 5
        cmd0.extend_from_slice(&[81, 5]);
        // EOT
        cmd0.push(ATOM_OP_EOT);

        let rom = build_rom_with_cmds(&cmd0, &cmd1, &[]);
        let atom = amdgpu_atombios::parse(&rom).unwrap();
        let mut vm = AtomVm::new(&rom, &atom).unwrap();
        let mut io = MockIo::default();
        let stats = vm.execute_asic_init(&mut io).unwrap();

        assert_eq!(io.regs.get(&0x0020), Some(&40_000));
        assert_eq!(io.regs.get(&0x0000), Some(&0x40));
        assert_eq!(io.delays_us, 5);
        assert_eq!(io.tables, vec![0, 1]);
        assert_eq!(stats.tables_called, 2);
        assert_eq!(stats.max_depth, 2);
    }

    #[test]
    fn executes_iio_read_and_write_methods() {
        // IIO method 0x02 (read): MOVE_INDEX(32,0,0), WRITE reg 0x01ac, READ reg 0x01ad, END
        // IIO method 0x82 (write): MOVE_INDEX(32,0,0), WRITE reg 0x01ac, MOVE_DATA(32,0,0), WRITE reg 0x01ad, END
        let iio_body = [
            IIO_START,
            0x02,
            IIO_MOVE_INDEX,
            32,
            0,
            0,
            IIO_WRITE,
            0xac,
            0x01,
            IIO_READ,
            0xad,
            0x01,
            IIO_END,
            0x00,
            0x00,
            IIO_START,
            0x82,
            IIO_MOVE_INDEX,
            32,
            0,
            0,
            IIO_WRITE,
            0xac,
            0x01,
            IIO_MOVE_DATA,
            32,
            0,
            0,
            IIO_WRITE,
            0xad,
            0x01,
            IIO_END,
            0x00,
            0x00,
        ];
        // cmd0: SETPORT_ATI 2; MOVE REG[0x0042], IMM 0xdeadbeef; MOVE WS[0], REG[0x0042]; SETPORT_ATI 0; MOVE REG[0x0010], WS[0]; EOT
        let mut cmd0 = Vec::new();
        cmd0.extend_from_slice(&[55, 0x02, 0x00]); // SETPORT_ATI 2
        cmd0.extend_from_slice(&[1, ARG_IMM, 0x42, 0x00]);
        cmd0.extend_from_slice(&0xdead_beefu32.to_le_bytes());
        cmd0.extend_from_slice(&[3, ARG_REG, 0x00, 0x42, 0x00]); // MOVE WS[0], REG[0x0042]
        cmd0.extend_from_slice(&[55, 0x00, 0x00]); // SETPORT_ATI 0 (MM)
        cmd0.extend_from_slice(&[1, ARG_WS, 0x10, 0x00, 0x00]); // MOVE REG[0x0010], WS[0]
        cmd0.push(ATOM_OP_EOT);

        let rom = build_rom_with_cmds(&cmd0, &[], &iio_body);
        let atom = amdgpu_atombios::parse(&rom).unwrap();
        let mut vm = AtomVm::new(&rom, &atom).unwrap();
        assert_eq!(vm.iio_count(), 2);
        let mut io = MockIo::default();
        let stats = vm.execute_asic_init(&mut io).unwrap();

        assert_eq!(stats.iio_writes, 1);
        assert_eq!(stats.iio_reads, 1);
        assert_eq!(io.regs.get(&0x01ac), Some(&0x0042));
        assert_eq!(io.regs.get(&0x0010), Some(&0xdead_beef));
    }

    #[test]
    fn executes_mask_shifts_mul32_div32_switch_fb_and_datablock() {
        let mut cmd0 = Vec::new();
        // SETDATABLOCK 4 (FirmwareInfo at 0x0400)
        cmd0.extend_from_slice(&[102, 4]);
        // MOVE WS[0], ID[0x0008] -> default_sclk (30000)
        cmd0.extend_from_slice(&[3, ARG_ID, 0, 0x08, 0x00]);
        // MUL32 WS[0], IMM 100000 -> 3_000_000_000 (0xb2d0_5e00, hi=0)
        cmd0.extend_from_slice(&[124, ARG_IMM, 0]);
        cmd0.extend_from_slice(&100_000u32.to_le_bytes());
        // MOVE WS[1], WS[QUOTIENT]
        cmd0.extend_from_slice(&[3, ARG_WS, 1, WS_QUOTIENT]);
        // DIV32 WS[1], IMM 1000 -> 3_000_000
        cmd0.extend_from_slice(&[126, ARG_IMM, 1]);
        cmd0.extend_from_slice(&1000u32.to_le_bytes());
        // MOVE FB[2], WS[QUOTIENT]
        cmd0.extend_from_slice(&[4, ARG_WS, 2, WS_QUOTIENT]);
        // MASK WS[2], 0x0000_0000, FB[2] -> copies 3_000_000
        cmd0.extend_from_slice(&[94, ARG_FB, 2]);
        cmd0.extend_from_slice(&0u32.to_le_bytes());
        cmd0.push(2);
        // XOR WS[2], IMM 0x0000_00ff
        cmd0.extend_from_slice(&[105, ARG_IMM, 2]);
        cmd0.extend_from_slice(&0xffu32.to_le_bytes());
        // SHIFT_LEFT WS[2], 4
        cmd0.extend_from_slice(&[21, 0, 2, 4]);
        // SHIFT_RIGHT WS[2], 4
        cmd0.extend_from_slice(&[27, 0, 2, 4]);
        // PROCESSDS skip 3 bytes
        cmd0.extend_from_slice(&[122, 3, 0, 0xaa, 0xbb, 0xcc]);
        // SWITCH WS[2] (DWORD) with matching case jumping to REG write
        let expected = 3_000_000u32 ^ 0xff;
        cmd0.extend_from_slice(&[66, ARG_WS, 2]);
        cmd0.push(CASE_MAGIC);
        cmd0.extend_from_slice(&expected.to_le_bytes());
        // Target offset is computed after CASE_END + 1 byte Clear
        let target_placeholder = cmd0.len();
        cmd0.extend_from_slice(&[0, 0]);
        cmd0.extend_from_slice(&CASE_END.to_le_bytes());
        // Unreachable CLEAR WS[2] if switch failed
        cmd0.extend_from_slice(&[86, 0, 2]);
        // Target starts here (6 header bytes + current len)
        let target_off = (6 + cmd0.len()) as u16;
        cmd0[target_placeholder..target_placeholder + 2].copy_from_slice(&target_off.to_le_bytes());
        // MOVE REG[0x0030], WS[2]
        cmd0.extend_from_slice(&[1, ARG_WS, 0x30, 0x00, 2]);
        cmd0.push(ATOM_OP_EOT);

        let rom = build_rom_with_cmds(&cmd0, &[], &[]);
        let atom = amdgpu_atombios::parse(&rom).unwrap();
        let mut vm = AtomVm::new(&rom, &atom).unwrap();
        let mut io = MockIo::default();
        vm.execute_asic_init(&mut io).unwrap();

        assert_eq!(io.regs.get(&0x0030), Some(&expected));
    }

    #[test]
    fn enforces_step_limit_and_call_depth() {
        // Infinite loop: JUMP_ALWAYS back to offset 6
        let loop_cmd = [67, 0x06, 0x00];
        let rom = build_rom_with_cmds(&loop_cmd, &[], &[]);
        let atom = amdgpu_atombios::parse(&rom).unwrap();
        let mut vm = AtomVm::new(&rom, &atom).unwrap();
        vm.set_max_steps(32);
        let mut io = MockIo::default();
        assert_eq!(
            vm.execute_asic_init(&mut io),
            Err(ExecError::StepLimitExceeded)
        );

        // Infinite recursion: CALL_TABLE 0 ; EOT
        let rec_cmd = [82, 0, ATOM_OP_EOT];
        let rom2 = build_rom_with_cmds(&rec_cmd, &[], &[]);
        let atom2 = amdgpu_atombios::parse(&rom2).unwrap();
        let mut vm2 = AtomVm::new(&rom2, &atom2).unwrap();
        let mut io2 = MockIo::default();
        assert_eq!(
            vm2.execute_asic_init(&mut io2),
            Err(ExecError::CallDepthExceeded)
        );
    }
}
