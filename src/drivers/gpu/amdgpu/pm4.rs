//! GFX 8.0 PM4 Type-3 packet encoding and Polaris10 (gfx803) GCN4 compute shader.
//! Register layout and packet definitions: Linux v6.12 vid.h, gfx_v8_0.c,
//! gfx_8_0_d.h, gfx_8_0_sh_mask.h, and gfx_8_0_enum.h.
#![cfg_attr(any(test, kani), allow(dead_code))]

#[path = "draw.rs"]
pub mod draw;

pub const GFX_RING_WORDS: usize = 1024;
pub const GFX_ALIGN_WORDS: usize = 256;
pub const MAX_COMPUTE_WORDS: u32 = 16384;
pub const WORKGROUP_SIZE: u32 = 64;

const PACKET_TYPE3: u32 = 3;
const PACKET3_NOP: u8 = 0x10;
const PACKET3_SET_BASE: u8 = 0x11;
const PACKET3_CLEAR_STATE: u8 = 0x12;
const PACKET3_DISPATCH_DIRECT: u8 = 0x15;
const PACKET3_CONTEXT_CONTROL: u8 = 0x28;
const PACKET3_INDIRECT_BUFFER_CONST: u8 = 0x33;
const PACKET3_WRITE_DATA: u8 = 0x37;
const PACKET3_WAIT_REG_MEM: u8 = 0x3c;
const PACKET3_INDIRECT_BUFFER: u8 = 0x3f;
const PACKET3_PFP_SYNC_ME: u8 = 0x42;
const PACKET3_SURFACE_SYNC: u8 = 0x43;
const PACKET3_EVENT_WRITE: u8 = 0x46;
const PACKET3_EVENT_WRITE_EOP: u8 = 0x47;
const PACKET3_PREAMBLE_CNTL: u8 = 0x4a;
const PACKET3_SET_CONTEXT_REG: u8 = 0x69;
const PACKET3_SET_SH_REG: u8 = 0x76;
const PACKET3_SET_UCONFIG_REG: u8 = 0x79;

const SET_SH_REG_START: u32 = 0x2c00;
const SET_SH_REG_END: u32 = 0x3000;
const SET_CONTEXT_REG_START: u32 = 0xa000;
const SET_CONTEXT_REG_END: u32 = 0xa400;
const SET_UCONFIG_REG_START: u32 = 0xc000;
const SET_UCONFIG_REG_END: u32 = 0xc400;

const PREAMBLE_BEGIN_CLEAR_STATE: u32 = 2 << 28;
const PREAMBLE_END_CLEAR_STATE: u32 = 3 << 28;
const CE_PARTITION_BASE: u32 = 3;

const WRITE_DATA_DST_REG: u32 = 0;
const WRITE_DATA_DST_MEM_ASYNC: u32 = 5 << 8;
const WRITE_DATA_CONFIRM: u32 = 1 << 20;
const WRITE_DATA_ENGINE_PFP: u32 = 1 << 30;

const WAIT_REG_MEM_FUNC_ALWAYS: u32 = 0;
const WAIT_REG_MEM_FUNC_EQUAL: u32 = 3;
const WAIT_REG_MEM_OP_WR_WAIT_WR: u32 = 1 << 6;
const WAIT_REG_MEM_SPACE_MEM: u32 = 1 << 4;
const WAIT_REG_MEM_ENGINE_PFP: u32 = 1 << 8;

const GPU_HDP_FLUSH_REQ: u32 = 0x1537;
const GPU_HDP_FLUSH_DONE: u32 = 0x1538;
const VM_INVALIDATE_REQUEST: u32 = 0x051e;

const CS_PARTIAL_FLUSH: u32 = 0x7;
const CACHE_FLUSH_AND_INV_TS_EVENT: u32 = 0x14;

const EOP_TC_WB_ACTION_EN: u32 = 1 << 15;
const EOP_TCL1_ACTION_EN: u32 = 1 << 16;
const EOP_TC_ACTION_EN: u32 = 1 << 17;
const EOP_CACHE_FLUSH_EVENT: u32 = EOP_TCL1_ACTION_EN
    | EOP_TC_ACTION_EN
    | EOP_TC_WB_ACTION_EN
    | CACHE_FLUSH_AND_INV_TS_EVENT
    | (5 << 8);

const COHER_CNTL_COMPUTE_SYNC: u32 = (1 << 18) | (1 << 22) | (1 << 23) | (1 << 27) | (1 << 29);

const PA_SC_RASTER_CONFIG: u32 = 0xa0d4;
const COMPUTE_START_X: u32 = 0x2e04;
const COMPUTE_NUM_THREAD_X: u32 = 0x2e07;
const COMPUTE_PGM_LO: u32 = 0x2e0c;
const COMPUTE_PGM_RSRC1_REG: u32 = 0x2e12;
const COMPUTE_RESOURCE_LIMITS: u32 = 0x2e15;
const COMPUTE_USER_DATA_0: u32 = 0x2e40;

const COMPUTE_DISPATCH_EN: u32 = 1 | (1 << 2);

/// VGPRS=1 (8 VGPRs: v0..v6), SGPRS=2 (24 SGPRs: s0..s9 + vcc),
/// FLOAT_MODE=0xc0 (round-to-nearest), DX10_CLAMP=1.
pub const COMPUTE_PGM_RSRC1: u32 = 1 | (2 << 6) | (0xc0 << 12) | (1 << 21);

/// USER_SGPR=6 (s0..s5), TGID_X_EN=1 (s6 = workgroup x), TIDIG_COMP_CNT=0 (v0 = tid x).
pub const COMPUTE_PGM_RSRC2: u32 = (6 << 1) | (1 << 7);

/// Single-dword GFX8 Type-3 NOP used for ring clearing and submission padding.
pub const NOP_PAD: u32 = packet3(PACKET3_NOP, 0x3fff);

/// Polaris10 (gfx803) GCN4 compute kernel assembled and round-trip verified with
/// `llvm-mc -triple=amdgcn-- -mcpu=polaris10`.
///
/// Inputs via COMPUTE_USER_DATA_0..5:
///   s[0:1] = 64-bit GPU VA of input u32 buffer
///   s[2:3] = 64-bit GPU VA of output u32 buffer
///   s4     = 32-bit per-dispatch seed
///   s5     = 32-bit element count (words)
///   s6     = hardware workgroup ID (tgid_x)
///   v0     = hardware lane ID (tid_x, 0..63)
///
/// Per active lane (gid = tgid_x * 64 + tid_x < count):
///   out[gid] = in[gid].rotate_left(7) ^ gid.wrapping_mul(0x9e37_79b9) ^ seed
pub const COMPUTE_SHADER: [u32; 26] = [
    0x8e06_8606, // s_lshl_b32 s6, s6, 6
    0x3200_0006, // v_add_u32_e32 v0, vcc, s6, v0
    0x7d98_0005, // v_cmp_gt_u32_e32 vcc, s5, v0
    0xbe88_206a, // s_and_saveexec_b64 s[8:9], vcc
    0x2402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0x7e06_0201, // v_mov_b32_e32 v3, s1
    0x3204_0200, // v_add_u32_e32 v2, vcc, s0, v1
    0x3806_0680, // v_addc_u32_e32 v3, vcc, 0, v3, vcc
    0xdc51_0000, // flat_load_dword v4, v[2:3] glc (dw0)
    0x0400_0002, // flat_load_dword v4, v[2:3] glc (dw1)
    0xbe87_00ff, // s_mov_b32 s7, 0x9e3779b9 (dw0)
    0x9e37_79b9, // literal 0x9e3779b9 (dw1)
    0xd285_0006, // v_mul_lo_u32 v6, v0, s7 (dw0)
    0x0000_0f00, // v_mul_lo_u32 v6, v0, s7 (dw1)
    0xbf8c_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xd1ce_0005, // v_alignbit_b32 v5, v4, v4, 25 (dw0)
    0x0266_0904, // v_alignbit_b32 v5, v4, v4, 25 (dw1)
    0x2a0a_0b06, // v_xor_b32_e32 v5, v6, v5
    0x2a0a_0a04, // v_xor_b32_e32 v5, s4, v5
    0x7e06_0203, // v_mov_b32_e32 v3, s3
    0x3204_0202, // v_add_u32_e32 v2, vcc, s2, v1
    0x3806_0680, // v_addc_u32_e32 v3, vcc, 0, v3, vcc
    0xdc71_0000, // flat_store_dword v[2:3], v5 glc (dw0)
    0x0000_0502, // flat_store_dword v[2:3], v5 glc (dw1)
    0xbf8c_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xbf81_0000, // s_endpgm
];

pub const fn packet3(op: u8, count: u16) -> u32 {
    (PACKET_TYPE3 << 30) | (((count as u32) & 0x3fff) << 16) | ((op as u32) << 8)
}

pub const fn packet3_compute(op: u8, count: u16) -> u32 {
    packet3(op, count) | (1 << 1)
}

pub const fn compute_word(input: u32, global_id: u32, seed: u32) -> u32 {
    input.rotate_left(7) ^ global_id.wrapping_mul(0x9e37_79b9) ^ seed
}

/// Validates a ring submission length and computes the aligned end index and
/// next wrapped WPTR in dwords.
pub fn padded_span(
    wptr: usize,
    words: usize,
    ring_words: usize,
    align_words: usize,
) -> Result<(usize, usize), &'static str> {
    if ring_words == 0
        || align_words == 0
        || !ring_words.is_power_of_two()
        || !align_words.is_power_of_two()
        || align_words > ring_words
        || wptr >= ring_words
        || words == 0
    {
        return Err("invalid ring alignment");
    }
    let padded = words
        .checked_next_multiple_of(align_words)
        .ok_or("ring submission overflow")?;
    if padded >= ring_words {
        return Err("ring submission exceeds ring");
    }
    let end = wptr.checked_add(padded).ok_or("ring end overflow")?;
    Ok((end, end & (ring_words - 1)))
}

fn check_gpu_range(va: u64, bytes: u64, align: u64) -> Result<(), &'static str> {
    if bytes == 0
        || align == 0
        || !align.is_power_of_two()
        || va & (align - 1) != 0
        || va.checked_add(bytes).is_none_or(|end| end > 1u64 << 40)
    {
        return Err("invalid GPU address range");
    }
    Ok(())
}

/// Bounded, allocation-free PM4 command buffer sized for one aligned GFX0 submission.
pub struct CommandBuf {
    words: [u32; GFX_ALIGN_WORDS],
    len: usize,
}

impl CommandBuf {
    pub const fn new() -> Self {
        Self {
            words: [0; GFX_ALIGN_WORDS],
            len: 0,
        }
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }

    pub fn push(&mut self, word: u32) -> Result<(), &'static str> {
        let slot = self
            .words
            .get_mut(self.len)
            .ok_or("PM4 command buffer full")?;
        *slot = word;
        self.len += 1;
        Ok(())
    }

    pub fn push_slice(&mut self, words: &[u32]) -> Result<(), &'static str> {
        let end = self
            .len
            .checked_add(words.len())
            .filter(|&e| e <= self.words.len())
            .ok_or("PM4 command buffer full")?;
        self.words[self.len..end].copy_from_slice(words);
        self.len = end;
        Ok(())
    }

    fn emit_set_reg(
        &mut self,
        op: u8,
        compute: bool,
        start: u32,
        end: u32,
        reg: u32,
        values: &[u32],
    ) -> Result<(), &'static str> {
        if values.is_empty() || values.len() > 0x3ffe {
            return Err("invalid PM4 register count");
        }
        let last = reg
            .checked_add(values.len() as u32)
            .ok_or("PM4 register range overflow")?;
        if reg < start || last > end {
            return Err("PM4 register out of aperture");
        }
        let hdr = if compute {
            packet3_compute(op, values.len() as u16)
        } else {
            packet3(op, values.len() as u16)
        };
        self.push(hdr)?;
        self.push(reg - start)?;
        self.push_slice(values)
    }

    pub fn set_uconfig_reg(&mut self, reg: u32, values: &[u32]) -> Result<(), &'static str> {
        self.emit_set_reg(
            PACKET3_SET_UCONFIG_REG,
            false,
            SET_UCONFIG_REG_START,
            SET_UCONFIG_REG_END,
            reg,
            values,
        )
    }

    pub fn set_sh_reg(
        &mut self,
        reg: u32,
        values: &[u32],
        compute: bool,
    ) -> Result<(), &'static str> {
        self.emit_set_reg(
            PACKET3_SET_SH_REG,
            compute,
            SET_SH_REG_START,
            SET_SH_REG_END,
            reg,
            values,
        )
    }

    pub fn set_context_reg(&mut self, reg: u32, values: &[u32]) -> Result<(), &'static str> {
        self.emit_set_reg(
            PACKET3_SET_CONTEXT_REG,
            false,
            SET_CONTEXT_REG_START,
            SET_CONTEXT_REG_END,
            reg,
            values,
        )
    }

    /// Minimal CP_RB0 startup preamble matching Linux gfx_v8_0_cp_gfx_start:
    /// CONTEXT_CONTROL, PA_SC_RASTER_CONFIG{,_1}, CLEAR_STATE, and CE partition base.
    pub fn clear_state_preamble(
        &mut self,
        raster_config: u32,
        raster_config_1: u32,
    ) -> Result<(), &'static str> {
        self.push_slice(&[
            packet3(PACKET3_PREAMBLE_CNTL, 0),
            PREAMBLE_BEGIN_CLEAR_STATE,
            packet3(PACKET3_CONTEXT_CONTROL, 1),
            0x8000_0000,
            0x8000_0000,
        ])?;
        self.set_context_reg(PA_SC_RASTER_CONFIG, &[raster_config, raster_config_1])?;
        self.push_slice(&[
            packet3(PACKET3_PREAMBLE_CNTL, 0),
            PREAMBLE_END_CLEAR_STATE,
            packet3(PACKET3_CLEAR_STATE, 0),
            0,
            packet3(PACKET3_SET_BASE, 2),
            CE_PARTITION_BASE,
            0x8000,
            0x8000,
        ])
    }

    /// Linux v6.12 `gfx_v8_0_ring_emit_hdp_flush`.
    pub fn emit_hdp_flush(&mut self) -> Result<(), &'static str> {
        self.push_slice(&[
            packet3(PACKET3_WAIT_REG_MEM, 5),
            WAIT_REG_MEM_OP_WR_WAIT_WR | WAIT_REG_MEM_FUNC_EQUAL | WAIT_REG_MEM_ENGINE_PFP,
            GPU_HDP_FLUSH_REQ,
            GPU_HDP_FLUSH_DONE,
            1,
            1,
            0x20,
        ])
    }

    /// Wait until the job before this one, `seq`, has written its fence and so
    /// has flushed its caches. Linux v6.12 `gfx_v8_0_ring_emit_pipeline_sync`.
    pub fn emit_pipeline_sync(&mut self, fence_va: u64, seq: u64) -> Result<(), &'static str> {
        check_gpu_range(fence_va, 8, 8)?;
        self.push_slice(&[
            packet3(PACKET3_WAIT_REG_MEM, 5),
            WAIT_REG_MEM_SPACE_MEM | WAIT_REG_MEM_FUNC_EQUAL | WAIT_REG_MEM_ENGINE_PFP,
            fence_va as u32,
            (fence_va >> 32) as u32,
            seq as u32,
            0xffff_ffff,
            4,
        ])
    }

    /// Linux v6.12 `gfx_v8_0_ring_emit_vm_flush` for VMID `1..=15`.
    pub fn emit_vm_flush(&mut self, vmid: u32, pd_mc_addr: u64) -> Result<(), &'static str> {
        if !(1..=15).contains(&vmid) || (pd_mc_addr & 0xfff) != 0 || pd_mc_addr >= (1u64 << 40) {
            return Err("invalid GFX VM flush parameters");
        }
        let pd_reg = if vmid < 8 {
            0x054f + vmid
        } else {
            0x050e + (vmid - 8)
        };
        let pd_page = (pd_mc_addr >> 12) as u32;
        self.push_slice(&[
            // Write PD base register via PFP with confirmation.
            packet3(PACKET3_WRITE_DATA, 3),
            WRITE_DATA_DST_REG | WRITE_DATA_CONFIRM | WRITE_DATA_ENGINE_PFP,
            pd_reg,
            0,
            pd_page,
            // Request TLB invalidation for this VMID.
            packet3(PACKET3_WRITE_DATA, 3),
            WRITE_DATA_DST_REG | WRITE_DATA_CONFIRM | WRITE_DATA_ENGINE_PFP,
            VM_INVALIDATE_REQUEST,
            0,
            1u32 << vmid,
            // Wait for invalidation register readback (matches Linux wait_reg_mem).
            packet3(PACKET3_WAIT_REG_MEM, 5),
            WAIT_REG_MEM_FUNC_ALWAYS,
            VM_INVALIDATE_REQUEST,
            0,
            0,
            0,
            0x20,
            // Sync PFP to ME so subsequent IB fetch uses the updated VM tables.
            packet3(PACKET3_PFP_SYNC_ME, 0),
            0,
        ])
    }

    /// Emit `PACKET3_CONTEXT_CONTROL` before user IBs.
    pub fn emit_context_control(&mut self) -> Result<(), &'static str> {
        self.push_slice(&[
            packet3(PACKET3_CONTEXT_CONTROL, 1),
            0x8000_0000,
            0x8000_0000,
        ])
    }

    /// Emit a GFX8 indirect buffer packet for VMID `1..=15`.
    pub fn emit_ib(
        &mut self,
        gpu_va: u64,
        length_dw: u32,
        vmid: u32,
        ce: bool,
    ) -> Result<(), &'static str> {
        if !(1..=15).contains(&vmid) || length_dw == 0 || length_dw > 0x000f_ffff {
            return Err("invalid GFX IB parameters");
        }
        check_gpu_range(gpu_va, u64::from(length_dw) * 4, 4)?;
        let op = if ce {
            PACKET3_INDIRECT_BUFFER_CONST
        } else {
            PACKET3_INDIRECT_BUFFER
        };
        self.push_slice(&[
            packet3(op, 2),
            (gpu_va as u32) & !3,
            ((gpu_va >> 32) as u32) & 0xffff,
            length_dw | (vmid << 24),
        ])
    }

    pub fn write_data_mem(&mut self, gpu_va: u64, value: u32) -> Result<(), &'static str> {
        check_gpu_range(gpu_va, 4, 4)?;
        self.push_slice(&[
            packet3(PACKET3_WRITE_DATA, 3),
            WRITE_DATA_DST_MEM_ASYNC | WRITE_DATA_CONFIRM,
            gpu_va as u32,
            (gpu_va >> 32) as u32,
            value,
        ])
    }

    /// Invalidates SQ I$/K$ and TC L1/L2 caches on CP_RB0 prior to compute dispatch.
    pub fn surface_sync_compute(&mut self) -> Result<(), &'static str> {
        self.push_slice(&[
            packet3(PACKET3_SURFACE_SYNC, 3),
            COHER_CNTL_COMPUTE_SYNC,
            0xffff_ffff,
            0,
            0x0a,
        ])
    }

    pub fn cs_partial_flush(&mut self) -> Result<(), &'static str> {
        self.push_slice(&[packet3(PACKET3_EVENT_WRITE, 0), CS_PARTIAL_FLUSH | (4 << 8)])
    }

    /// Emits Linux v6.12 gfx_v8_0_ring_emit_fence_gfx double EVENT_WRITE_EOP
    /// workaround to ensure TC L1/L2 flush and global writeback visibility.
    pub fn fence_eop(
        &mut self,
        gpu_va: u64,
        seq: u64,
        write64: bool,
        interrupt: bool,
    ) -> Result<(), &'static str> {
        let align = if write64 { 8 } else { 4 };
        check_gpu_range(gpu_va, align, align)?;
        let addr_lo = (gpu_va as u32) & 0xffff_fffc;
        let addr_hi = ((gpu_va >> 32) as u32) & 0xffff;
        let dummy = seq.wrapping_sub(1);
        let real_data_sel = if write64 { 2u32 << 29 } else { 1u32 << 29 };
        let real_int_sel = if interrupt { 2u32 << 24 } else { 0 };
        self.push_slice(&[
            packet3(PACKET3_EVENT_WRITE_EOP, 4),
            EOP_CACHE_FLUSH_EVENT,
            addr_lo,
            addr_hi | (1u32 << 29),
            dummy as u32,
            (dummy >> 32) as u32,
            packet3(PACKET3_EVENT_WRITE_EOP, 4),
            EOP_CACHE_FLUSH_EVENT,
            addr_lo,
            addr_hi | real_data_sel | real_int_sel,
            seq as u32,
            (seq >> 32) as u32,
        ])
    }

    /// Programs all GFX8 compute SH registers and emits DISPATCH_DIRECT + CS_PARTIAL_FLUSH.
    pub fn dispatch_compute(
        &mut self,
        shader_va: u64,
        src_va: u64,
        dst_va: u64,
        seed: u32,
        count: u32,
    ) -> Result<(), &'static str> {
        if count == 0 || count > MAX_COMPUTE_WORDS {
            return Err("invalid compute element count");
        }
        let bytes = u64::from(count) * 4;
        check_gpu_range(shader_va, (COMPUTE_SHADER.len() * 4) as u64, 256)?;
        check_gpu_range(src_va, bytes, 4)?;
        check_gpu_range(dst_va, bytes, 4)?;
        if src_va.abs_diff(dst_va) < bytes {
            return Err("overlapping compute buffers");
        }
        let groups_x = count.div_ceil(WORKGROUP_SIZE);
        let pgm_addr = shader_va >> 8;

        self.surface_sync_compute()?;
        self.set_sh_reg(COMPUTE_START_X, &[0, 0, 0], true)?;
        self.set_sh_reg(COMPUTE_NUM_THREAD_X, &[WORKGROUP_SIZE, 1, 1, 0, 0], true)?;
        self.set_sh_reg(
            COMPUTE_PGM_LO,
            &[pgm_addr as u32, (pgm_addr >> 32) as u32],
            true,
        )?;
        self.set_sh_reg(
            COMPUTE_PGM_RSRC1_REG,
            &[COMPUTE_PGM_RSRC1, COMPUTE_PGM_RSRC2, 0],
            true,
        )?;
        self.set_sh_reg(
            COMPUTE_RESOURCE_LIMITS,
            &[
                0,
                0xffff_ffff,
                0xffff_ffff,
                0,
                0xffff_ffff,
                0xffff_ffff,
                0,
                0,
                0,
                0,
                0,
            ],
            true,
        )?;
        self.set_sh_reg(
            COMPUTE_USER_DATA_0,
            &[
                src_va as u32,
                (src_va >> 32) as u32,
                dst_va as u32,
                (dst_va >> 32) as u32,
                seed,
                count,
            ],
            true,
        )?;
        self.push_slice(&[
            packet3_compute(PACKET3_DISPATCH_DIRECT, 3),
            groups_x,
            1,
            1,
            COMPUTE_DISPATCH_EN,
        ])?;
        self.cs_partial_flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_headers_and_nop() {
        assert_eq!(NOP_PAD, 0xffff_1000);
        assert_eq!(packet3(PACKET3_SET_UCONFIG_REG, 1), 0xc001_7900);
        assert_eq!(packet3_compute(PACKET3_DISPATCH_DIRECT, 3), 0xc003_1502);
        assert_eq!(COMPUTE_PGM_RSRC1, 0x002c_0081);
        assert_eq!(COMPUTE_PGM_RSRC2, 0x0000_008c);
    }

    #[test]
    fn uconfig_and_fence_encoding() {
        let mut buf = CommandBuf::new();
        buf.set_uconfig_reg(0xc040, &[0xdead_beef]).unwrap();
        buf.write_data_mem(0x1_0000_1050, 0x5ae5_0001).unwrap();
        buf.fence_eop(0x1_0000_1060, 7, true, true).unwrap();
        let w = buf.as_slice();
        assert_eq!(&w[0..3], &[0xc001_7900, 0x40, 0xdead_beef]);
        assert_eq!(
            &w[3..8],
            &[0xc003_3700, 0x0010_0500, 0x1050, 1, 0x5ae5_0001]
        );
        // Dummy EOP: seq - 1 = 6, DATA_SEL(1), INT_SEL(0)
        assert_eq!(
            &w[8..14],
            &[0xc004_4700, 0x0003_8514, 0x1060, 0x2000_0001, 6, 0]
        );
        // Real EOP: seq = 7, DATA_SEL(2), INT_SEL(2)
        assert_eq!(
            &w[14..20],
            &[0xc004_4700, 0x0003_8514, 0x1060, 0x4200_0001, 7, 0]
        );
    }

    #[test]
    fn pipeline_sync_encoding() {
        let mut buf = CommandBuf::new();
        buf.emit_pipeline_sync(0x1_0000_1060, 0x7_0000_0009)
            .unwrap();
        assert_eq!(
            buf.as_slice(),
            &[0xc005_3c00, 0x113, 0x1060, 1, 9, 0xffff_ffff, 4]
        );
        assert!(buf.emit_pipeline_sync(0x1004, 1).is_err());
    }

    #[test]
    fn register_bounds_and_invalid_addresses_rejected() {
        let mut buf = CommandBuf::new();
        assert!(buf.set_uconfig_reg(0xbfff, &[1]).is_err());
        assert!(buf.set_uconfig_reg(0xc400, &[1]).is_err());
        assert!(buf.set_uconfig_reg(0xc040, &[]).is_err());
        assert!(buf.set_sh_reg(0x2bff, &[1], true).is_err());
        assert!(buf.set_sh_reg(0x3000, &[1], true).is_err());
        assert!(buf.write_data_mem(0x1001, 1).is_err());
        assert!(buf.write_data_mem(1u64 << 40, 1).is_err());
        assert!(buf.fence_eop(0x1004, 1, true, false).is_err());
        assert!(buf.fence_eop(0x1004, 1, false, false).is_ok());
    }

    #[test]
    fn compute_dispatch_and_shader_invariants() {
        let mut buf = CommandBuf::new();
        buf.dispatch_compute(
            0x2_0f44_0000,
            0x2_0f41_0000,
            0x2_0f42_0000,
            0x1234_5678,
            16384,
        )
        .unwrap();
        assert!(buf.as_slice().len() < GFX_ALIGN_WORDS);
        // Must end with DISPATCH_DIRECT (dim_x=256) + CS_PARTIAL_FLUSH.
        let w = buf.as_slice();
        let n = w.len();
        assert_eq!(w[n - 7], packet3_compute(PACKET3_DISPATCH_DIRECT, 3));
        assert_eq!(w[n - 6], 256);
        assert_eq!(w[n - 3], COMPUTE_DISPATCH_EN);
        assert_eq!(w[n - 2], packet3(PACKET3_EVENT_WRITE, 0));
        assert_eq!(w[n - 1], CS_PARTIAL_FLUSH | (4 << 8));

        // Reject misaligned shader, overlapping buffers, or bad counts.
        let mut bad = CommandBuf::new();
        assert!(
            bad.dispatch_compute(0x10080, 0x20000, 0x40000, 0, 64)
                .is_err()
        );
        assert!(
            bad.dispatch_compute(0x10000, 0x20000, 0x20080, 0, 64)
                .is_err()
        );
        assert!(
            bad.dispatch_compute(0x10000, 0x20000, 0x40000, 0, 0)
                .is_err()
        );
        assert!(
            bad.dispatch_compute(0x10000, 0x20000, 0x40000, 0, 16385)
                .is_err()
        );

        // Shader ends with s_waitcnt vmcnt(0) lgkmcnt(0); s_endpgm.
        assert_eq!(COMPUTE_SHADER[24], 0xbf8c_0070);
        assert_eq!(COMPUTE_SHADER[25], 0xbf81_0000);
        assert_eq!(
            compute_word(0x0123_4567, 5, 0xa5a5_5a5a),
            0x0123_4567u32.rotate_left(7) ^ 5u32.wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a
        );
    }

    #[test]
    fn padded_span_wraps_cleanly() {
        assert_eq!(padded_span(0, 12, 1024, 256), Ok((256, 256)));
        assert_eq!(padded_span(768, 48, 1024, 256), Ok((1024, 0)));
        assert_eq!(padded_span(768, 256, 1024, 256), Ok((1024, 0)));
        assert!(padded_span(0, 0, 1024, 256).is_err());
        assert!(padded_span(0, 1024, 1024, 256).is_err());
        assert!(padded_span(0, 1025, 1024, 256).is_err());
        assert!(padded_span(1024, 1, 1024, 256).is_err());
    }
}
