//! Polaris10 GFX 8.0 CP_RB0 bring-up, PM4 ring, and CP EOP interrupt diagnostics.
//! Register sequences: Linux v6.12 gfx_v8_0.c, gfx_8_0_{d,sh_mask,enum}.h, and
//! amdgpu_rlc.c. Single producer, BAR5 WPTR (no doorbells), VMID0 only.
use super::{
    gart::{COMPUTE_DST, GFX_RING_OFF, INTERMEDIATE, Res, SHADER_OFF, Session},
    packets::*,
    pm4::{
        COMPUTE_SHADER, CommandBuf, GFX_ALIGN_WORDS, GFX_RING_WORDS, MAX_COMPUTE_WORDS, NOP_PAD,
        WORKGROUP_SIZE, compute_word, padded_span,
    },
    *,
};
use crate::mm::dma::DmaBuffer;
use pm4::draw::{self, Pass};
#[path = "render.rs"]
mod render;
pub(super) use render::{Capture, load_draw_bundle};

const GRBM_CNTL: u64 = 0x2000;
const GRBM_STATUS2: u64 = 0x2002;
const GRBM_STATUS: u64 = 0x2004;
const GRBM_SOFT_RESET: u64 = 0x2008;
const GRBM_GFX_INDEX: u64 = 0xc200;
const SRBM_GFX_CNTL: u64 = 0x391;

const CP_MEC_CNTL: u64 = 0x208d;
const CP_ME_CNTL: u64 = 0x21b6;
const CP_RB0_RPTR: u64 = 0x21c0;
const CP_RB_WPTR_DELAY: u64 = 0x21c1;
const CP_RB0_BASE: u64 = 0x3040;
const CP_RB0_CNTL: u64 = 0x3041;
const CP_RB0_RPTR_ADDR: u64 = 0x3043;
const CP_RB0_RPTR_ADDR_HI: u64 = 0x3044;
const CP_RB0_WPTR: u64 = 0x3045;
const CP_RB_WPTR_POLL_ADDR_LO: u64 = 0x3046;
const CP_RB_WPTR_POLL_ADDR_HI: u64 = 0x3047;
const CP_DEVICE_ID: u64 = 0x304b;
const CP_ENDIAN_SWAP: u64 = 0x3050;
const CP_RB_VMID: u64 = 0x3051;
const CP_RB_DOORBELL_CONTROL: u64 = 0x3059;
const CP_INT_CNTL_RING0: u64 = 0x306a;
const CP_MAX_CONTEXT: u64 = 0x30ae;
const CP_RB0_BASE_HI: u64 = 0x30b1;

const SCRATCH_REG0: u64 = 0xc040;

const RLC_CNTL: u64 = 0xec00;
const RLC_SAFE_MODE: u64 = 0xec05;
const RLC_GPM_STAT: u64 = 0xec40;
const RLC_SERDES_CU_MASTER_BUSY: u64 = 0xec61;
const RLC_SERDES_NONCU_MASTER_BUSY: u64 = 0xec62;

const GB_ADDR_CONFIG: u64 = 0x263e;
const HDP_ADDR_CONFIG: u64 = 0xbd2;
const DMIF_ADDR_CALC: u64 = 0x303;
const MC_ARB_RAMCFG: u64 = 0x9d8;
const SH_MEM_BASES: u64 = 0x230a;
const SH_MEM_APE1_BASE: u64 = 0x230b;
const SH_MEM_APE1_LIMIT: u64 = 0x230c;
const SH_MEM_CONFIG: u64 = 0x230d;
const SH_STATIC_MEM_CONFIG: u64 = 0x2581;
const PA_SC_FIFO_SIZE: u64 = 0x22f3;
const SPI_ARB_PRIORITY: u64 = 0x31c0;

const GRBM_BROADCAST: u32 = 0xe000_0000;
const CP_ME_HALT_ALL: u32 = 0x1500_0000;
const CP_MEC_HALT_ALL: u32 = 0x5000_0000;
const CP_INT_GUI_IDLE_MASK: u32 = 0x003c_0000;
const CP_INT_TIMESTAMP_MASK: u32 = 1 << 26;
const TONGA_GB_ADDR_CONFIG_GOLDEN: u32 = 0x2201_1003;
const POLARIS10_RASTER_CONFIG: u32 = 0x1600_0012;
const POLARIS10_RASTER_CONFIG_1: u32 = 0x0000_002a;
const IRQ_WRAP_SUBMISSIONS: u32 = 8;

/// Linux v6.12 golden_settings_polaris10_a11 and polaris10_golden_common_all.
const POLARIS10_GOLDEN: [(u64, u32, u32); 25] = [
    (0x0cd4, 0x000c_0fc0, 0x000c_0200), // ATC_MISC_CG
    (0x2684, 0x0001_f3cf, 0x0000_7208), // CB_HW_CONTROL
    (0x2686, 0x0f00_0000, 0x0f00_0000), // CB_HW_CONTROL_2
    (0x2683, 0x0000_01ff, 0x0000_0040), // CB_HW_CONTROL_3
    (0x260d, 0xf00f_ffff, 0x0000_0400), // DB_DEBUG2
    (0x22fc, 0xffff_ffff, 0x2000_0001), // PA_SC_ENHANCE
    (0xc281, 0x0000_ff0f, 0x0000_0000), // PA_SC_LINE_STIPPLE_STATE
    (0xa0d4, 0x3f3f_ffff, POLARIS10_RASTER_CONFIG),
    (0xa0d5, 0x0000_003f, POLARIS10_RASTER_CONFIG_1),
    (0xec49, 0x0000_0003, 0x0001_003c), // RLC_CGCG_CGLS_CTRL
    (0xec9d, 0xffff_ffff, 0x0001_003c), // RLC_CGCG_CGLS_CTRL_3D
    (0x2300, 0x07f8_0000, 0x0718_0000), // SQ_CONFIG
    (0x2542, 0x000f_000f, 0x000b_0000), // TA_CNTL_AUX
    (0x2b80, 0x0010_0000, 0xf31f_ff7f), // TCC_CTRL
    (0x2b05, 0x0000_03ff, 0x0000_00f7), // TCP_ADDR_CONFIG
    (0x2b04, 0xffff_ffff, 0x0000_0000), // TCP_CHAN_STEER_HI
    (0x2232, 0x0000_0004, 0x0000_0004), // VGT_RESET_DEBUG
    (GRBM_GFX_INDEX, 0xffff_ffff, GRBM_BROADCAST),
    (0xa0d4, 0xffff_ffff, POLARIS10_RASTER_CONFIG),
    (0xa0d5, 0xffff_ffff, POLARIS10_RASTER_CONFIG_1),
    (GB_ADDR_CONFIG, 0xffff_ffff, TONGA_GB_ADDR_CONFIG_GOLDEN),
    (0x31dc, 0xffff_ffff, 0x0000_0800), // SPI_RESOURCE_RESERVE_CU_0
    (0x31dd, 0xffff_ffff, 0x0000_0800), // SPI_RESOURCE_RESERVE_CU_1
    (0x31e6, 0xffff_ffff, 0x00ff_7fbf), // SPI_RESOURCE_RESERVE_EN_CU_0
    (0x31e7, 0xffff_ffff, 0x00ff_7faf), // SPI_RESOURCE_RESERVE_EN_CU_1
];

fn observe_u64(buf: &DmaBuffer, offset: usize) -> u64 {
    let lo = u64::from(sdma::observe(buf, offset));
    let hi = u64::from(sdma::observe(buf, offset + 4));
    lo | (hi << 32)
}

fn wait_gfx_idle(s: &Session<'_>) -> Res<()> {
    s.wait(GRBM_STATUS, 1 << 31, 0)?;
    s.wait(GRBM_STATUS2, 0xffff_ffff, 0x8)
}

fn wait_rlc_serdes(s: &Session<'_>) -> Res<()> {
    for se in 0u32..4 {
        s.write(GRBM_GFX_INDEX, (1 << 30) | (se << 16))?;
        s.wait(RLC_SERDES_CU_MASTER_BUSY, 0xffff_ffff, 0)?;
    }
    s.write(GRBM_GFX_INDEX, GRBM_BROADCAST)?;
    s.wait(RLC_SERDES_NONCU_MASTER_BUSY, 0x000d_ffff, 0)
}

fn rlc_stop(s: &Session<'_>) -> Res<()> {
    s.change(RLC_CNTL, 1, 0)?;
    s.change(CP_INT_CNTL_RING0, CP_INT_GUI_IDLE_MASK, 0)?;
    wait_rlc_serdes(s)
}

fn rlc_resume(s: &Session<'_>) -> Res<()> {
    rlc_stop(s)?;
    s.change(GRBM_SOFT_RESET, 0, 4)?;
    tsc::delay_us(50);
    s.change(GRBM_SOFT_RESET, 4, 0)?;
    tsc::delay_us(50);
    s.change(RLC_CNTL, 0, 1)?;
    tsc::delay_us(50);
    Ok(())
}

fn rlc_enter_safe_mode(s: &Session<'_>) -> Res<()> {
    if s.read(RLC_CNTL)? & 1 == 0 {
        return Ok(());
    }
    let data = (s.read(RLC_CNTL)? & !0x1e) | 3;
    s.write(RLC_SAFE_MODE, data)?;
    s.wait(RLC_GPM_STAT, 6, 6)?;
    s.wait(RLC_SAFE_MODE, 1, 0)
}

fn init_golden_and_constants(s: &Session<'_>) -> Res<()> {
    for (reg, mask, value) in POLARIS10_GOLDEN {
        if mask == 0xffff_ffff {
            s.write(reg, value)?;
        } else {
            s.change(reg, mask, value & mask)?;
        }
    }
    s.change(GRBM_CNTL, 0xff, 0xff)?;
    let cols = (s.read(MC_ARB_RAMCFG)? >> 6) & 3;
    let row_field = match (1u32 << cols).min(4) {
        2 => 1,
        4 => 2,
        _ => 0,
    };
    let gb_addr = (TONGA_GB_ADDR_CONFIG_GOLDEN & !0x3000_0000) | (row_field << 28);
    s.write(GB_ADDR_CONFIG, gb_addr)?;
    s.write(HDP_ADDR_CONFIG, gb_addr)?;
    if s.read(DMIF_ADDR_CALC)? != gb_addr {
        s.write(DMIF_ADDR_CALC, gb_addr)?;
    }

    s.write(SH_STATIC_MEM_CONFIG, 1 | (1 << 1) | (3 << 3))?;
    s.write(SRBM_GFX_CNTL, 0)?;
    // VMID0: MTYPE_UC (3) default & APE1, unaligned flat/shader memory mode (3).
    // Place LDS/scratch apertures at 0x6000<<48 so 40-bit VRAM/GART addresses
    // route to global GPUVM for FLAT load/store instructions.
    s.write(SH_MEM_CONFIG, (3 << 8) | (3 << 5) | (3 << 3))?;
    s.write(SH_MEM_BASES, 0x2000)?;
    s.write(SH_MEM_APE1_BASE, 1)?;
    s.write(SH_MEM_APE1_LIMIT, 0)?;

    s.write(GRBM_GFX_INDEX, GRBM_BROADCAST)?;
    s.write(
        PA_SC_FIFO_SIZE,
        0x20 | (0x100 << 6) | (0x30 << 15) | (0x130 << 23),
    )?;
    s.change(SPI_ARB_PRIORITY, 0xfff, (2 << 9) | (2 << 6) | (2 << 3) | 2)
}

struct GfxRing<'a, 'b> {
    s: &'a mut Session<'b>,
    wptr: usize,
    seq: u64,
    handler: Option<ih::Handler>,
}

impl GfxRing<'_, '_> {
    fn start(&mut self, mode: Mode) -> Res<()> {
        let s = &mut self.s;
        s.change(CP_ME_CNTL, 0, CP_ME_HALT_ALL)?;
        s.write(CP_MEC_CNTL, CP_MEC_HALT_ALL)?;
        tsc::delay_us(50);

        init_golden_and_constants(s)?;
        // Linux gfx_v8_0.c, CHIP_POLARIS10 modearray[8]. POST leaves a
        // non-linear entry. Program only our slot while the CP is halted.
        if matches!(
            mode,
            Mode::Draw(Pass::Solid | Pass::Rgb | Pass::Texture | Pass::Irq)
        ) {
            s.write(0x264c, (1 << 2) | (12 << 6))?;
        }
        rlc_resume(s)?;

        s.write(CP_INT_CNTL_RING0, 0)?;
        for i in 0..GFX_RING_WORDS {
            if !s.data.write32(GFX_RING_OFF + (i as u64) * 4, NOP_PAD) {
                return Err("short GFX0 ring VRAM window");
            }
        }
        if !scratch::sync(&s.regs) {
            return Err("GFX0 ring publish failed");
        }
        s.wb.sync_for_cpu();
        s.wb.as_mut_slice()[GFX_RPTR_OFF..GFX_FENCE_OFF + 8].fill(0);
        s.wb.sync_for_device();

        s.write(CP_RB_WPTR_DELAY, 0)?;
        s.write(CP_RB_VMID, 0)?;
        // 4 KiB ring = 512 qwords = 2^9 => RB_BUFSZ=9, RB_BLKSZ=7, MTYPE=3, MIN_IB_AVAILSZ=1.
        let rb_cntl = 9 | (7 << 8) | (3 << 15) | (1 << 22);
        s.write(CP_RB0_CNTL, rb_cntl)?;
        s.write(CP_RB0_CNTL, rb_cntl | (1 << 31))?;
        s.write(CP_RB0_WPTR, 0)?;
        let rptr_va = WB + GFX_RPTR_OFF as u64;
        s.write(CP_RB0_RPTR_ADDR, rptr_va as u32)?;
        s.write(CP_RB0_RPTR_ADDR_HI, ((rptr_va >> 32) as u32) & 0xff)?;
        let poll_va = WB + GFX_WPTR_POLL_OFF as u64;
        s.write(CP_RB_WPTR_POLL_ADDR_LO, poll_va as u32)?;
        s.write(CP_RB_WPTR_POLL_ADDR_HI, (poll_va >> 32) as u32)?;
        tsc::delay_us(1000);
        s.write(CP_RB0_CNTL, rb_cntl)?;

        let rb_base = (s.base + GFX_RING_OFF) >> 8;
        s.write(CP_RB0_BASE, rb_base as u32)?;
        s.write(CP_RB0_BASE_HI, (rb_base >> 32) as u32)?;
        s.change(CP_RB_DOORBELL_CONTROL, 1 << 30, 0)?;

        s.write(CP_MAX_CONTEXT, 7)?;
        s.write(CP_ENDIAN_SWAP, 0)?;
        s.write(CP_DEVICE_ID, 1)?;

        if s.read(CP_RB0_BASE)? != rb_base as u32 || s.read(CP_RB0_WPTR)? != 0 {
            return Err("GFX0 ring initialization mismatch");
        }
        s.master(true)?;
        s.change(CP_ME_CNTL, CP_ME_HALT_ALL, 0)?;
        tsc::delay_us(50);

        let mut preamble = CommandBuf::new();
        preamble.clear_state_preamble(POLARIS10_RASTER_CONFIG, POLARIS10_RASTER_CONFIG_1)?;
        self.submit(&mut preamble, false)
    }

    fn submit(&mut self, cmd: &mut CommandBuf, interrupt: bool) -> Res<()> {
        self.seq += 1;
        cmd.fence_eop(WB + GFX_FENCE_OFF as u64, self.seq, true, interrupt)?;
        let words = cmd.as_slice();
        let (end, next) = padded_span(self.wptr, words.len(), GFX_RING_WORDS, GFX_ALIGN_WORDS)?;
        for i in self.wptr..end {
            let j = i - self.wptr;
            let v = if j < words.len() { words[j] } else { NOP_PAD };
            let slot = (i & (GFX_RING_WORDS - 1)) as u64;
            if !self.s.data.write32(GFX_RING_OFF + slot * 4, v) {
                return Err("short GFX0 ring VRAM write");
            }
        }
        if !scratch::sync(&self.s.regs) {
            return Err("GFX0 ring flush failed");
        }
        self.wptr = next;
        let target = self.wptr as u32;
        self.s.write(CP_RB0_WPTR, target)?;
        let _ = self.s.read(CP_RB0_WPTR)?;

        if interrupt {
            let handler = self.handler.as_mut().ok_or("missing GFX IH handler")?;
            handler.wait_gfx_eop(self.s, self.seq)?;
        }
        for _ in 0..40000 {
            if observe_u64(&self.s.wb, GFX_FENCE_OFF) == self.seq
                && sdma::observe(&self.s.wb, GFX_RPTR_OFF) == target
            {
                self.s.wb.sync_for_cpu();
                if self.s.read(CP_RB0_RPTR)? != target {
                    return Err("GFX0 RPTR register mismatch");
                }
                if self.s.read(0x536)? & 255 != 0 {
                    return Err("GFX0 VM fault");
                }
                return Ok(());
            }
            tsc::delay_us(5);
        }
        crate::kerror!(
            "amdgpu: GFX0 timeout seq={} fence={:#x} rptr={} wb={} wptr={} grbm={:#x}/{:#x} fault={:#x} addr={:#x}",
            self.seq,
            observe_u64(&self.s.wb, GFX_FENCE_OFF),
            self.s.read(CP_RB0_RPTR)?,
            sdma::observe(&self.s.wb, GFX_RPTR_OFF),
            target,
            self.s.read(GRBM_STATUS)?,
            self.s.read(GRBM_STATUS2)?,
            self.s.read(0x536)?,
            self.s.read(0x53e)?
        );
        Err("GFX0 timeout")
    }

    fn test_ring(&mut self) -> Res<()> {
        let cookie = 0x5ae5_0000u32;
        self.s.write(SCRATCH_REG0, 0xcafe_dead)?;
        let mut cmd = CommandBuf::new();
        cmd.set_uconfig_reg(SCRATCH_REG0 as u32, &[0xdead_beef])?;
        cmd.write_data_mem(WB + GFX_MARKER_OFF as u64, cookie)?;
        self.submit(&mut cmd, false)?;
        let scratch = self.s.read(SCRATCH_REG0)?;
        let marker = sdma::observe(&self.s.wb, GFX_MARKER_OFF);
        if scratch != 0xdead_beef || marker != cookie {
            crate::kerror!(
                "amdgpu: GFX0 ring mismatch scratch={:#x} marker={:#x}",
                scratch,
                marker
            );
            return Err("GFX0 ring verification failed");
        }
        wait_gfx_idle(self.s)?;
        crate::kinfo!(
            "amdgpu: GFX0 ring scratch={:#x} marker={:#x} fence={} rptr={} bm=1",
            scratch,
            marker,
            self.seq,
            self.wptr
        );
        Ok(())
    }

    fn test_irq(&mut self) -> Res<()> {
        self.handler = Some(ih::Handler::start_gfx(self.s)?);
        let base_cookie = 0x5ae5_0100u32;
        for n in 1..=IRQ_WRAP_SUBMISSIONS {
            let cookie = base_cookie + n;
            let mut cmd = CommandBuf::new();
            cmd.write_data_mem(WB + GFX_MARKER_OFF as u64, cookie)?;
            self.submit(&mut cmd, true)?;
            if sdma::observe(&self.s.wb, GFX_MARKER_OFF) != cookie {
                return Err("GFX0 IRQ marker mismatch");
            }
        }
        wait_gfx_idle(self.s)?;
        crate::kinfo!(
            "amdgpu: GFX0 irq wrap=ok submissions={} fence={} rptr={}",
            IRQ_WRAP_SUBMISSIONS,
            self.seq,
            self.wptr
        );
        Ok(())
    }

    fn stage_shader(&self) -> Res<u64> {
        for (i, &word) in COMPUTE_SHADER.iter().enumerate() {
            if !self.s.data.write32(SHADER_OFF + (i as u64) * 4, word) {
                return Err("short compute shader VRAM window");
            }
        }
        if !scratch::sync(&self.s.regs) {
            return Err("compute shader publish failed");
        }
        for (i, &word) in COMPUTE_SHADER.iter().enumerate() {
            if self.s.data.read32(SHADER_OFF + (i as u64) * 4) != Some(word) {
                return Err("compute shader readback mismatch");
            }
        }
        Ok(self.s.base + SHADER_OFF)
    }

    fn test_compute(&mut self) -> Res<()> {
        let in_word = |i: u32| i.wrapping_mul(0x27d4_eb2d) ^ 0xa5a5_5a5a ^ (i << 13);
        let shader_va = self.stage_shader()?;
        let vram_a = self.s.base + INTERMEDIATE;
        let vram_b = self.s.base + COMPUTE_DST;
        self.handler = Some(ih::Handler::start_gfx(self.s)?);

        // Pass 1: SDMA0 host SRC -> VRAM A -> GCN4 compute shader -> VRAM B -> SDMA0 host DST.
        let vram_words = MAX_COMPUTE_WORDS;
        let vram_groups = vram_words / WORKGROUP_SIZE;
        let seed1 = 0x1357_9bdfu32;
        self.s.src.sync_for_cpu();
        self.s.dst.sync_for_cpu();
        for (i, chunk) in self
            .s
            .src
            .as_mut_slice()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            chunk.copy_from_slice(&in_word(i as u32).to_le_bytes());
        }
        self.s.dst.as_mut_slice().fill(0x6b);
        for off in (0..65536u64).step_by(4) {
            if !self.s.data.write32(INTERMEDIATE + off, 0xabab_abab)
                || !self.s.data.write32(COMPUTE_DST + off, 0xcdcd_cdcd)
            {
                return Err("short compute VRAM buffer");
            }
        }
        if !scratch::sync(&self.s.regs) {
            return Err("compute VRAM poison flush failed");
        }
        self.s.src.sync_for_device();
        self.s.dst.sync_for_device();

        sdma::copy_polled(self.s, SRC, vram_a, 65536)?;
        let mut cmd = CommandBuf::new();
        cmd.dispatch_compute(shader_va, vram_a, vram_b, seed1, vram_words)?;
        self.submit(&mut cmd, true)?;
        wait_gfx_idle(self.s)?;
        sdma::copy_polled(self.s, vram_b, DST, 65536)?;

        self.s.dst.sync_for_cpu();
        for (i, chunk) in self.s.dst.as_slice().as_chunks::<4>().0.iter().enumerate() {
            let got = u32::from_le_bytes(*chunk);
            let want = compute_word(in_word(i as u32), i as u32, seed1);
            if got != want {
                crate::kerror!(
                    "amdgpu: compute vram mismatch word={} got={:#x} want={:#x}",
                    i,
                    got,
                    want
                );
                return Err("compute VRAM verification failed");
            }
        }
        crate::kinfo!(
            "amdgpu: GFX0 compute pass=vram words={} groups={} seed={:#x} sdma=ok mismatches=0",
            vram_words,
            vram_groups,
            seed1
        );

        // Pass 2: Direct VRAM A (+256) -> VT-d Host GART DST (+256) with 0x6b guard bands.
        let guard_bytes = 256usize;
        let guard_words = (guard_bytes / 4) as u32;
        let gart_words = 16128u32;
        let gart_groups = gart_words / WORKGROUP_SIZE;
        let gart_bytes = (gart_words as usize) * 4;
        let seed2 = 0x2468_ace1u32;
        self.s.dst.sync_for_cpu();
        self.s.dst.as_mut_slice().fill(0x6b);
        self.s.dst.sync_for_device();

        let mut cmd = CommandBuf::new();
        cmd.dispatch_compute(
            shader_va,
            vram_a + guard_bytes as u64,
            DST + guard_bytes as u64,
            seed2,
            gart_words,
        )?;
        self.submit(&mut cmd, true)?;
        wait_gfx_idle(self.s)?;

        self.s.dst.sync_for_cpu();
        let dst = self.s.dst.as_slice();
        if dst[..guard_bytes].iter().any(|&b| b != 0x6b)
            || dst[guard_bytes + gart_bytes..].iter().any(|&b| b != 0x6b)
        {
            crate::kerror!("amdgpu: compute gart guard band corrupted");
            return Err("compute GART guard verification failed");
        }
        for (i, chunk) in dst[guard_bytes..guard_bytes + gart_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let got = u32::from_le_bytes(*chunk);
            let want = compute_word(in_word(guard_words + i as u32), i as u32, seed2);
            if got != want {
                crate::kerror!(
                    "amdgpu: compute gart mismatch word={} got={:#x} want={:#x}",
                    i,
                    got,
                    want
                );
                return Err("compute GART verification failed");
            }
        }
        crate::kinfo!(
            "amdgpu: GFX0 compute pass=gart words={} groups={} seed={:#x} guards=ok mismatches=0",
            gart_words,
            gart_groups,
            seed2
        );
        Ok(())
    }

    fn test(&mut self, mode: Mode) -> Res<()> {
        self.start(mode)?;
        self.test_ring()?;
        match mode {
            Mode::GfxIrq => self.test_irq()?,
            Mode::Compute => self.test_compute()?,
            Mode::Draw(pass) => self.render(pass)?,
            _ => {}
        }
        Ok(())
    }
}

pub(super) fn run(s: &mut Session<'_>, mode: Mode) -> Res<()> {
    let mut ring = GfxRing {
        s,
        wptr: 0,
        seq: 0,
        handler: None,
    };
    let result = ring.test(mode);
    let expected_submissions = if result.is_ok() {
        match mode {
            Mode::GfxIrq => Some(IRQ_WRAP_SUBMISSIONS),
            Mode::Compute => Some(2),
            Mode::Draw(Pass::Irq) => Some(IRQ_WRAP_SUBMISSIONS),
            _ => None,
        }
    } else {
        None
    };
    let s = ring.s;
    let stopped = match (ring.handler, expected_submissions) {
        (Some(h), Some(n)) => Some(h.stop_gfx(s, n)),
        (Some(_), None) => Some(ih::disable(s)),
        (None, _) => None,
    }
    .transpose();

    halt_gfx(s)?;
    stopped?;
    result
}

fn halt_gfx(s: &Session<'_>) -> Res<()> {
    s.change(
        CP_INT_CNTL_RING0,
        CP_INT_GUI_IDLE_MASK | CP_INT_TIMESTAMP_MASK,
        0,
    )?;
    rlc_enter_safe_mode(s)?;
    wait_gfx_idle(s)?;
    s.change(CP_ME_CNTL, 0, CP_ME_HALT_ALL)?;
    s.write(CP_MEC_CNTL, CP_MEC_HALT_ALL)?;
    tsc::delay_us(50);
    s.wait(GRBM_STATUS2, 0xffff_ffff, 0x8)?;
    rlc_stop(s)?;
    s.idle()
}

/// Program all 32 `GB_TILE_MODE0..31`, all 16 `GB_MACROTILE_MODE0..15`, and
/// per-VMID `SH_MEM_*` registers for user VMIDs `1..15` while CP is halted.
fn init_render_tile_and_vmids(s: &Session<'_>) -> Res<()> {
    for (i, &val) in drm_abi::POLARIS10_GB_TILE_MODE.iter().enumerate() {
        s.write(0x2644 + i as u64, val)?;
    }
    for (i, &val) in drm_abi::POLARIS10_GB_MACROTILE_MODE.iter().enumerate() {
        s.write(0x2664 + i as u64, val)?;
    }
    for vmid in 1u32..16 {
        s.write(SRBM_GFX_CNTL, vmid << 4)?;
        // User VMIDs: MTYPE_NC (0) default, APE1_MTYPE_UC (3), unaligned mode (3).
        s.write(SH_MEM_CONFIG, (3 << 8) | (3 << 3))?;
        s.write(SH_MEM_BASES, 0x2000)?;
        s.write(SH_MEM_APE1_BASE, 1)?;
        s.write(SH_MEM_APE1_LIMIT, 0)?;
    }
    s.write(SRBM_GFX_CNTL, 0)
}

#[path = "clearstate_vi.rs"]
mod clearstate_vi;

// Keep the larger clear-state table off the kernel stack. The render ring
// occupies 8 KiB within the reserved 64 KiB before SHADER_OFF.
const RENDER_RING_WORDS: usize = 2048;

/// Persistent GFX8 `CP_RB0` ring for `saeos.amdgpu=render`.
pub(super) struct PersistentGfxRing {
    wptr: usize,
    seq: u64,
}

impl PersistentGfxRing {
    pub fn start(s: &mut Session<'_>, base_seq: u64) -> Res<Self> {
        s.change(CP_ME_CNTL, 0, CP_ME_HALT_ALL)?;
        s.write(CP_MEC_CNTL, CP_MEC_HALT_ALL)?;
        tsc::delay_us(50);

        init_golden_and_constants(s)?;
        init_render_tile_and_vmids(s)?;
        rlc_resume(s)?;

        s.write(CP_INT_CNTL_RING0, 0)?;
        for i in 0..RENDER_RING_WORDS {
            if !s.data_write32(GFX_RING_OFF + (i as u64) * 4, NOP_PAD) {
                return Err("short GFX0 ring VRAM window");
            }
        }
        if !scratch::sync(&s.regs) {
            return Err("GFX0 ring publish failed");
        }
        s.wb.sync_for_cpu();
        s.wb.as_mut_slice()[GFX_RPTR_OFF..GFX_FENCE_OFF + 8].fill(0);
        s.wb.sync_for_device();

        s.write(CP_RB_WPTR_DELAY, 0)?;
        s.write(CP_RB_VMID, 0)?;
        let rb_cntl = 10 | (7 << 8) | (3 << 15) | (1 << 22);
        s.write(CP_RB0_CNTL, rb_cntl)?;
        s.write(CP_RB0_CNTL, rb_cntl | (1 << 31))?;
        s.write(CP_RB0_WPTR, 0)?;
        let rptr_va = WB + GFX_RPTR_OFF as u64;
        s.write(CP_RB0_RPTR_ADDR, rptr_va as u32)?;
        s.write(CP_RB0_RPTR_ADDR_HI, ((rptr_va >> 32) as u32) & 0xff)?;
        let poll_va = WB + GFX_WPTR_POLL_OFF as u64;
        s.write(CP_RB_WPTR_POLL_ADDR_LO, poll_va as u32)?;
        s.write(CP_RB_WPTR_POLL_ADDR_HI, (poll_va >> 32) as u32)?;
        tsc::delay_us(1000);
        s.write(CP_RB0_CNTL, rb_cntl)?;

        let rb_base = (s.base + GFX_RING_OFF) >> 8;
        s.write(CP_RB0_BASE, rb_base as u32)?;
        s.write(CP_RB0_BASE_HI, (rb_base >> 32) as u32)?;
        s.change(CP_RB_DOORBELL_CONTROL, 1 << 30, 0)?;

        s.write(CP_MAX_CONTEXT, 7)?;
        s.write(CP_ENDIAN_SWAP, 0)?;
        s.write(CP_DEVICE_ID, 1)?;

        if s.read(CP_RB0_BASE)? != rb_base as u32 || s.read(CP_RB0_WPTR)? != 0 {
            return Err("GFX0 render ring initialization mismatch");
        }
        s.master(true)?;
        s.change(CP_ME_CNTL, CP_ME_HALT_ALL, 0)?;
        tsc::delay_us(50);

        let seq = base_seq.saturating_add(1);
        let mut ring = Self { wptr: 0, seq };
        let mut preamble = CommandBuf::new();
        preamble.clear_state_preamble(POLARIS10_RASTER_CONFIG, POLARIS10_RASTER_CONFIG_1)?;
        preamble.fence_eop(WB + GFX_FENCE_OFF as u64, seq, true, false)?;
        let (begin, end) = preamble.as_slice().split_at(5);
        let mut words = alloc::vec::Vec::with_capacity(960);
        words.extend_from_slice(begin);
        for &(reg, count, values) in clearstate_vi::EXTENTS {
            words.push(0xc000_6900 | ((count as u32) << 16));
            words.push(reg - 0xa000);
            let base = words.len();
            words.resize(base + count, 0);
            for &(index, value) in values {
                words[base + index] = value;
            }
        }
        words.extend_from_slice(end);
        ring.submit_words(s, &words)?;
        for _ in 0..40000 {
            if Self::completed_seq(s) >= seq {
                return Ok(ring);
            }
            tsc::delay_us(5);
        }
        Err("GFX0 render preamble timeout")
    }

    pub fn completed_seq(s: &Session<'_>) -> u64 {
        observe_u64(&s.wb, GFX_FENCE_OFF)
    }

    pub fn enqueue(&mut self, s: &Session<'_>, cmd: &mut CommandBuf, interrupt: bool) -> Res<u64> {
        // Consume the number only once the job is on the ring. The next job may
        // wait for it, and a job that was never sent would not signal it.
        let seq = self.seq + 1;
        cmd.fence_eop(WB + GFX_FENCE_OFF as u64, seq, true, interrupt)?;
        self.submit_words(s, cmd.as_slice())?;
        self.seq = seq;
        Ok(seq)
    }

    /// Make a job wait for everything already on the ring.
    pub fn sync_pipeline(&self, cmd: &mut CommandBuf) -> Res<()> {
        cmd.emit_pipeline_sync(WB + GFX_FENCE_OFF as u64, self.seq)
    }

    fn submit_words(&mut self, s: &Session<'_>, words: &[u32]) -> Res<()> {
        let (end, next) = padded_span(self.wptr, words.len(), RENDER_RING_WORDS, GFX_ALIGN_WORDS)?;
        let padded = end - self.wptr;

        // Wait for enough free ring slots so we never overwrite unconsumed packets.
        for attempt in 0..40000 {
            let rptr = (sdma::observe(&s.wb, GFX_RPTR_OFF) as usize) & (RENDER_RING_WORDS - 1);
            let used = (self.wptr.wrapping_sub(rptr)) & (RENDER_RING_WORDS - 1);
            if RENDER_RING_WORDS - 1 - used >= padded {
                break;
            }
            if attempt == 39999 {
                return Err("gfx8 ring space timeout");
            }
            tsc::delay_us(5);
        }

        for i in self.wptr..end {
            let j = i - self.wptr;
            let v = if j < words.len() { words[j] } else { NOP_PAD };
            let slot = (i & (RENDER_RING_WORDS - 1)) as u64;
            if !s.data_write32(GFX_RING_OFF + slot * 4, v) {
                return Err("short GFX0 ring VRAM write");
            }
        }
        if !scratch::sync(&s.regs) {
            return Err("GFX0 ring flush failed");
        }
        self.wptr = next;
        let target = self.wptr as u32;
        s.write(CP_RB0_WPTR, target)?;
        let _ = s.read(CP_RB0_WPTR)?;
        Ok(())
    }

    pub fn halt(s: &Session<'_>) -> Res<()> {
        halt_gfx(s)
    }
}

/// Run Polaris10 GFX8 hardware rendering for Stage 7 (`hdmi-render` / `hdmi-hotplug`)
/// while reusing an active multiplexed display `ih::Handler`. Always halts GFX8
/// cleanly and returns the `ih::Handler` back to the caller.
pub(super) fn render_stage6_scene(
    s: &mut Session<'_>,
    ih_handler: ih::Handler,
    assets: &Firmware,
) -> (ih::Handler, Res<dce::GfxStage6Scene>) {
    s.gfx_active = true;
    let mut ring = GfxRing {
        s,
        wptr: 0,
        seq: 0,
        handler: Some(ih_handler),
    };
    let result = ring.start(Mode::Draw(Pass::Irq)).and_then(|()| {
        // Re-enable CP EOP timestamp interrupt after start() cleared CP_INT_CNTL_RING0.
        ring.s.change(CP_INT_CNTL_RING0, 0, CP_INT_TIMESTAMP_MASK)?;
        ring.render_stage6_panels(assets)
    });
    let s = ring.s;
    let ih_back = ring.handler.expect("IH handler present");
    let halt_res = halt_gfx(s);
    match (result, halt_res) {
        (Ok(scene), Ok(())) => (ih_back, Ok(scene)),
        (Err(e), _) => (ih_back, Err(e)),
        (Ok(_), Err(e)) => (ih_back, Err(e)),
    }
}
