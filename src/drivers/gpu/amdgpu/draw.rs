//! Closed gfx803 graphics ABI. Register offsets are dwords, addresses are bytes.
//! Mesa 25.0.7 gfx8.json, ac_shader_util.c and addrlib addrtypes.h.
use super::CommandBuf;

pub const VS: u64 = 0x50000;
pub const PS: u64 = 0x51000;
pub const TEX_PS: u64 = 0x52000;
pub const VERTICES: u64 = 0x54000;
pub const IMAGE: u64 = 0x60000;
pub const TARGET: u64 = 0x80000;
pub const SIZE: usize = 128 * 96 * 4;
pub const STRIDE: usize = 256;
pub const GUARD: usize = 256;
pub const BACKGROUND: u32 = 0xff24_140c;
pub const VERTEX_START: usize = 16 + 3 * 260;
pub const IMAGE_START: usize = VERTEX_START + 3 * 96;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pass {
    Copy,
    Solid,
    Rgb,
    Texture,
    Irq,
}

pub fn valid_bundle(b: &[u8]) -> bool {
    if b.len() != IMAGE_START + 512 || &b[..16] != b"S6PM\x01\0\0\0\x23\x03\0\0\x03\0\0\0" {
        return false;
    }
    b[16..VERTEX_START].as_chunks::<260>().0.iter().all(|slot| {
        let n = u32::from_le_bytes(slot[..4].try_into().unwrap()) as usize;
        (4..=256).contains(&n) && n.is_multiple_of(4) && slot[n + 4..].iter().all(|v| *v == 0)
    })
}

pub fn check_base(base: u64) -> Result<(), &'static str> {
    super::check_gpu_range(base, 2 << 20, 65536)
}

/// Fixed layout excludes GART, SDMA, compute staging and CP_RB0. Each code
/// slot owns a full page including its instruction-prefetch tail.
pub fn commands(base: u64, textured: bool) -> Result<CommandBuf, &'static str> {
    check_base(base)?;
    let mut c = CommandBuf::new();
    c.surface_sync_compute()?;
    // Explicit single sample context. No depth, stencil, GS, streamout or blending.
    let br = 128 | 96 << 16;
    let no_offset = 1 << 31;
    let one = 0x3f80_0000;
    c.set_context_reg(0xa000, &[0])?;
    c.set_context_reg(0xa010, &[0, 0])?;
    c.set_context_reg(0xa00c, &[0, br])?;
    c.set_context_reg(0xa080, &[0, no_offset, br, 0xffff])?;
    c.set_context_reg(0xa08c, &[0xaa99_aaaa])?;
    c.set_context_reg(0xa08e, &[15, 15, no_offset, br])?;
    c.set_context_reg(0xa094, &[no_offset, br])?;
    c.set_context_reg(0xa0b4, &[0, one])?;
    c.set_context_reg(0xa100, &[2, 0, 0])?;
    // VPORT0 scale/offset pairs, positive Y points down in the capture.
    c.set_context_reg(
        0xa10f,
        &[0x42800000, 0x42800000, 0x42400000, 0x42400000, one, 0],
    )?;
    // One PARAM0 export, perspective center IJ, POS0 4COMP, MRT0 FP16_ABGR.
    c.set_context_reg(0xa191, &[0])?;
    c.set_context_reg(0xa1b1, &[0])?;
    c.set_context_reg(0xa1b3, &[2, 2, 0, 1])?;
    c.set_context_reg(0xa1b8, &[0])?;
    c.set_context_reg(0xa1c3, &[4, 0, 4])?;
    c.set_context_reg(0xa1e0, &[0])?;
    // DB_DEPTH_CONTROL through PA_CL_VS_OUT_CNTL. ROP3 copy, normal CB.
    c.set_context_reg(0xa200, &[0, 0, 0xcc0010, 0x810, 0x80000, 0x240, 0x3f, 0])?;
    c.set_context_reg(0xa295, &[128, 64, 2])?; // GS_PER_ES, ES_PER_GS, GS_PER_VS
    c.set_context_reg(0xa290, &[0])?;
    c.set_context_reg(0xa292, &[2, 0x06000000])?;
    c.set_context_reg(0xa2a1, &[0])?;
    c.set_context_reg(0xa2a5, &[0])?;
    c.set_context_reg(0xa2a8, &[1])?;
    // GFX7-8 select the IA/WD copy with index 1 in the offset word.
    // See RadeonSI si_state_draw.cpp and si_build_pm4.h.
    c.push_slice(&[
        super::packet3(super::PACKET3_SET_CONTEXT_REG, 1),
        (1 << 28) | (0xa2aa - super::SET_CONTEXT_REG_START),
        0x0012_007f,
    ])?;
    c.set_context_reg(0xa2d5, &[0])?;
    c.set_context_reg(0xa2e5, &[0, 0])?;
    c.set_context_reg(0xa2f7, &[0, 0, 5, one, one, one, one])?;
    c.set_context_reg(0xa30e, &[u32::MAX, u32::MAX])?;
    c.set_context_reg(0xa316, &[14, 16])?;
    // CB0: 256-byte units, pitch in 8-pixel groups, slice in 64-pixel
    // groups, UNORM8 RGBA, linear aligned index 8, no compression metadata.
    c.set_context_reg(
        0xa318,
        &[
            ((base + TARGET) >> 8) as u32,
            15,
            191,
            0,
            10 << 2 | 1 << 15,
            8,
        ],
    )?;
    let vertex = base + VERTICES;
    let resources = 1 | (2 << 6) | (0xc0 << 12) | (1 << 21);
    c.set_sh_reg(0x2c46, &[0x3f_ffff], false)?;
    c.set_sh_reg(
        0x2c48,
        &[
            ((base + VS) >> 8) as u32,
            0,
            resources,
            2 << 1,
            vertex as u32,
            (vertex >> 32) as u32,
        ],
        false,
    )?;
    let ps = base + if textured { TEX_PS } else { PS };
    c.set_sh_reg(
        0x2c07,
        &[0x3f_ffff, (ps >> 8) as u32, 0, resources, 12 << 1],
        false,
    )?;
    if textured {
        // SQ_IMG_RSRC: 8x8, 64 texels/row. SQ_IMG_SAMP: point, clamp last.
        c.set_sh_reg(
            0x2c0c,
            &[
                ((base + IMAGE) >> 8) as u32,
                10 << 20,
                7 | (7 << 14),
                (9 << 28) | (8 << 20) | 0xfac,
                63 << 13,
                0,
                0,
                0,
                0x92,
                0,
                0,
                0,
            ],
            false,
        )?;
    }
    // VGT_PRIMITIVE_TYPE, also indexed on GFX8.
    c.push_slice(&[
        super::packet3(super::PACKET3_SET_UCONFIG_REG, 1),
        (1 << 28) | (0xc242 - super::SET_UCONFIG_REG_START),
        4,
    ])?;
    c.push_slice(&[super::packet3(0x2f, 0), 1, super::packet3(0x2d, 1), 3, 2])?;
    Ok(c)
}

// Linux v6.12 clearstate_vi.h, VI context extents excluding raster config.
// The compute-only preamble leaves other context RAM undefined. Initialize
// it before enabling any graphics stage. Draw state overrides the defaults.
pub fn initialize_context(index: usize) -> Result<CommandBuf, &'static str> {
    let ranges: &[(u32, usize)] = match index {
        0 => &[(0xa000, 212)],
        1 => &[(0xa0d6, 200)],
        2 => &[(0xa19e, 74), (0xa1f5, 6), (0xa200, 130)],
        3 => &[(0xa282, 27), (0xa2a0, 2), (0xa2a3, 1), (0xa2a5, 180)],
        4 => &[(0xa359, 53)],
        _ => return Err("invalid context section"),
    };
    let mut c = CommandBuf::new();
    for &(base, n) in ranges {
        let mut words = [0u32; 233];
        for (i, w) in words[..n].iter_mut().enumerate() {
            *w = match base + i as u32 {
                0xa00d | 0xa082 | 0xa085 | 0xa087 | 0xa089 | 0xa08b | 0xa091 => 0x40004000,
                0xa081 | 0xa090 => 0x80000000,
                0xa083 => 65535,
                0xa08c => 0xaa99aaaa,
                0xa094..=0xa0b3 => {
                    if i % 2 == 0 {
                        0x80000000
                    } else {
                        0x40004000
                    }
                }
                0xa0b4..=0xa0d3 if i % 2 == 1 => 0x3f800000,
                0xa100 | 0xa30e | 0xa30f => u32::MAX,
                0xa1b6 | 0xa297 => 2,
                0xa204 => 0x90000,
                0xa205 => 4,
                0xa295 => 256,
                0xa296 => 128,
                0xa2aa => 255,
                0xa2f7 => 0x1000,
                0xa2f9 => 5,
                0xa2fa..=0xa2fd => 0x3f800000,
                0xa316 => 30,
                0xa317 => 32,
                _ => 0,
            };
        }
        c.set_context_reg(base, &words[..n])?;
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundle_bounds() {
        let mut blob = [0; IMAGE_START + 512];
        blob[..16].copy_from_slice(b"S6PM\x01\0\0\0\x23\x03\0\0\x03\0\0\0");
        for slot in blob[16..VERTEX_START].as_chunks_mut::<260>().0 {
            slot[0] = 4;
        }
        assert!(valid_bundle(&blob));
        assert!(!valid_bundle(&blob[..blob.len() - 1]));
        for (index, value) in [(0, 0), (8, 0), (12, 2), (16, 0), (16, 5), (17, 1), (24, 1)] {
            let mut bad = blob;
            bad[index] = value;
            assert!(!valid_bundle(&bad));
        }
    }
    #[test]
    fn draw_bounds() {
        for tex in [false, true] {
            let mut c = commands(0xf40f400000, tex).unwrap();
            c.fence_eop(0x100001060, 3, true, true).unwrap();
            assert!(c.as_slice().len() <= 256);
            let mut stream = c.as_slice();
            while !stream.is_empty() {
                let n = ((stream[0] >> 16) & 0x3fff) as usize + 2;
                assert_eq!(stream[0] >> 30, 3);
                stream = &stream[n..];
            }
        }
        assert!(commands(u64::MAX, false).is_err());
        assert!(commands(1 << 40, true).is_err());
        assert!(commands(1, false).is_err());
        assert!(!valid_bundle(&[0; 1596]));
    }

    #[test]
    fn context_writes_only_vi_extents() {
        let mut seen = [false; 1024];
        for section in 0..5 {
            let mut cmd = initialize_context(section).unwrap();
            let mut p = cmd.as_slice();
            while !p.is_empty() {
                let n = ((p[0] >> 16) & 0x3fff) as usize;
                assert_eq!(p[0], super::super::packet3(0x69, n as u16));
                let off = p[1] as usize;
                for flag in &mut seen[off..off + n] {
                    assert!(!*flag);
                    *flag = true;
                }
                p = &p[2 + n..];
            }
            cmd.fence_eop(0x100001060, 3 + section as u64, true, false)
                .unwrap();
            assert!(cmd.as_slice().len() <= 256);
        }
        for (off, written) in seen.into_iter().enumerate() {
            assert_eq!(
                written,
                matches!(off, 0..=0xd3 | 0xd6..=0x1e7 |
                0x1f5..=0x1fa | 0x200..=0x29c | 0x2a0..=0x2a1 |
                0x2a3 | 0x2a5..=0x38d)
            );
        }
        assert!(initialize_context(5).is_err());
    }
}
