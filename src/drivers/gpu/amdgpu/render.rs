//! RX 570 offscreen diagnostics. Only the driver constructs PM4 and descriptors.
use super::*;
use draw::*;
use saeos_crypto::Sha256;

pub(in super::super) struct Capture {
    assets: Firmware,
    frames: Vec<u8>,
}

pub(in super::super) fn load_draw_bundle(base: u64) -> Res<Firmware> {
    check_base(base)?;
    let assets =
        crate::firmware::request("saeos/polaris/draw.bin").map_err(|_| "missing draw bundle")?;
    // Pin the complete ABI, including stage order, resource limits and fixtures.
    let mut hash = Sha256::new();
    hash.update(assets.as_bytes());
    if !valid_bundle(assets.as_bytes())
        || hash.finish()
            != [
                0xa, 0x96, 0x82, 0x7c, 0xc7, 0x71, 0x52, 0x81, 0x83, 0x26, 0xde, 0xe2, 0x4b, 0x24,
                0xbe, 0x57, 0x2b, 0xfc, 0x1c, 0xec, 0xcc, 0x36, 0xf6, 0xfa, 0x30, 0x81, 0xe8, 0xe4,
                0xb5, 0x25, 0xaf, 0x37,
            ]
    {
        return Err("unreviewed gfx803 shader bundle");
    }
    Ok(assets)
}

impl Capture {
    pub(in super::super) fn prepare(mode: Mode, base: u64) -> Res<Option<Self>> {
        let Mode::Draw(pass) = mode else {
            return Ok(None);
        };
        let assets = load_draw_bundle(base)?;
        let count = match pass {
            Pass::Irq => IRQ_WRAP_SUBMISSIONS as usize,
            Pass::Texture => 2,
            _ => 1,
        };
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(count * SIZE)
            .map_err(|_| "frame allocation")?;
        Ok(Some(Self { assets, frames }))
    }
    pub(in super::super) fn export(self) {
        for (index, frame) in self.frames.as_chunks::<SIZE>().0.iter().enumerate() {
            let mut hash = Sha256::new();
            hash.update(frame);
            crate::serial_println!("S6 begin {} 128 96 512 rgba8 {}", index, SIZE);
            for (n, row) in frame.as_chunks::<512>().0.iter().enumerate() {
                crate::serial_println!("S6 row {} {} {}", index, n, Runs(row));
            }
            crate::serial_println!("S6 end {} {}", index, Hex(&hash.finish()));
        }
    }
}
// Bound the serial cost of repeated frames. Each run is one byte of
// length and the four original pixel bytes. Runs never span rows.
struct Runs<'a>(&'a [u8]);
impl core::fmt::Display for Runs<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut row = self.0;
        while !row.is_empty() {
            let pixel = &row[..4];
            let n = row
                .as_chunks::<4>()
                .0
                .iter()
                .take_while(|p| *p == pixel)
                .count();
            write!(f, "{n:02x}{}", Hex(pixel))?;
            row = &row[n * 4..];
        }
        Ok(())
    }
}
struct Hex<'a>(&'a [u8]);
impl core::fmt::Display for Hex<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

fn pattern(i: usize) -> u32 {
    (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a6a_1234
}

impl GfxRing<'_, '_> {
    fn fill_checked(&self, off: u64, len: usize, word: impl Fn(usize) -> u32) -> Res<()> {
        for i in 0..len / 4 {
            if !self.s.data.write32(off + 4 * i as u64, word(i)) {
                return Err("short draw aperture");
            }
        }
        if !scratch::sync(&self.s.regs) {
            return Err("draw HDP flush");
        }
        for i in 0..len / 4 {
            if self.s.data.read32(off + 4 * i as u64) != Some(word(i)) {
                return Err("draw upload mismatch");
            }
        }
        Ok(())
    }

    fn upload(&self, off: u64, bytes: &[u8]) -> Res<()> {
        self.fill_checked(off, bytes.len(), |i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        })
    }

    fn guards(&self, off: u64, len: usize, init: bool) -> Res<()> {
        for start in [off - GUARD as u64, off + len as u64] {
            if init {
                self.fill_checked(start, GUARD, pattern)?;
            }
            for i in 0..GUARD / 4 {
                if self.s.data.read32(start + 4 * i as u64) != Some(pattern(i)) {
                    return Err("draw guard changed");
                }
            }
        }
        Ok(())
    }

    fn read_frame(&mut self, control: Option<Pass>) -> Res<()> {
        let s = &mut *self.s;
        s.dst.sync_for_cpu();
        s.dst.as_mut_slice().fill(0x6b);
        s.dst.sync_for_device();
        sdma::copy_polled(s, s.base + TARGET, DST + GUARD as u64, SIZE)?;
        s.dst.sync_for_cpu();
        let b = s.dst.as_slice();
        if b[..GUARD]
            .iter()
            .chain(&b[GUARD + SIZE..])
            .any(|&v| v != 0x6b)
        {
            return Err("draw host guard changed");
        }
        let frame = &b[GUARD..GUARD + SIZE];
        if let Some(pass) = control {
            for (i, w) in frame.as_chunks::<4>().0.iter().enumerate() {
                let expected = if pass != Pass::Copy {
                    BACKGROUND
                } else {
                    pattern(i)
                };
                if *w != expected.to_le_bytes() {
                    return Err("no-draw control mismatch");
                }
            }
        }
        if matches!(control, None | Some(Pass::Copy)) {
            s.capture
                .as_mut()
                .ok_or("missing capture")?
                .frames
                .extend_from_slice(frame);
        }
        if !scratch::sync(&self.s.regs) {
            return Err("guard sync");
        }
        self.guards(TARGET, SIZE, false)
    }

    pub(super) fn render(&mut self, pass: Pass) -> Res<()> {
        let assets = self
            .s
            .capture
            .as_ref()
            .ok_or("missing assets")?
            .assets
            .clone();
        let b = assets.as_bytes();
        self.guards(TARGET, SIZE, true)?;
        if pass == Pass::Copy {
            self.fill_checked(TARGET, SIZE, pattern)?;
            self.read_frame(Some(Pass::Copy))?;
            crate::kinfo!("amdgpu: rt-copy bytes=49152 guards=ok mismatches=0");
            return Ok(());
        }
        let tile = self.s.read(0x264c)?;
        crate::kinfo!("amdgpu: GB_TILE_MODE8={:#x}", tile);
        if tile != 0x304 {
            return Err("expected linear aligned tile mode");
        }
        for (slot, addr) in b[16..VERTEX_START]
            .as_chunks::<260>()
            .0
            .iter()
            .zip([VS, PS, TEX_PS])
        {
            self.fill_checked(addr, 4096, |_| 0)?;
            self.upload(addr, &slot[4..])?;
        }
        self.fill_checked(TARGET, SIZE, |_| BACKGROUND)?;
        self.read_frame(Some(pass))?;
        crate::kinfo!("amdgpu: no-draw control=ok");
        for index in 0..5 {
            self.submit(&mut initialize_context(index)?, false)?;
        }
        let irq = pass == Pass::Irq;
        if irq {
            self.handler = Some(ih::Handler::start_gfx(self.s)?);
        }
        let count = match pass {
            Pass::Irq => IRQ_WRAP_SUBMISSIONS,
            Pass::Texture => 2,
            _ => 1,
        };
        for i in 0..count {
            let textured = pass == Pass::Texture || (irq && i % 2 == 1);
            let kind = if textured {
                2
            } else if pass == Pass::Solid {
                0
            } else {
                1
            };
            let start = VERTEX_START + kind * 96;
            self.upload(VERTICES, &b[start..start + 96])?;
            if textured {
                self.guards(IMAGE, 8 * STRIDE, true)?;
                let variant = if irq { (i / 2) % 2 } else { i };
                let start = IMAGE_START + variant as usize * 256;
                self.fill_checked(IMAGE, 8 * STRIDE, |_| 0)?;
                for (row, pixels) in b[start..start + 256].as_chunks::<32>().0.iter().enumerate() {
                    self.upload(IMAGE + (row * STRIDE) as u64, pixels)?;
                }
            }
            self.fill_checked(TARGET, SIZE, |_| BACKGROUND)?;
            let mut cmd = commands(self.s.base, textured)?;
            self.submit(&mut cmd, irq)?;
            wait_gfx_idle(self.s)?;
            self.read_frame(None)?;
            if textured {
                self.guards(IMAGE, 8 * STRIDE, false)?;
            }
            crate::kinfo!(
                "amdgpu: draw frame={} kind={} fence={} rptr={} guards=ok",
                i,
                kind,
                self.seq,
                self.wptr
            );
        }
        Ok(())
    }

    /// Render the Stage 6 RGB triangle and both textured triangle variants via
    /// real Polaris10 GFX8 hardware using the verified `saeos/polaris/draw.bin`
    /// shader bundle and multiplexed IH EOP interrupts.
    pub(super) fn render_stage6_panels(
        &mut self,
        assets: &Firmware,
    ) -> Res<super::super::dce::GfxStage6Scene> {
        let b = assets.as_bytes();
        self.guards(TARGET, SIZE, true)?;
        let tile = self.s.read(0x264c)?;
        if tile != 0x304 {
            return Err("expected linear aligned tile mode");
        }
        for (slot, addr) in b[16..VERTEX_START]
            .as_chunks::<260>()
            .0
            .iter()
            .zip([VS, PS, TEX_PS])
        {
            self.fill_checked(addr, 4096, |_| 0)?;
            self.upload(addr, &slot[4..])?;
        }
        for index in 0..5 {
            self.submit(&mut initialize_context(index)?, false)?;
        }

        let mut panels: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let specs = [
            (false, 1usize, 0usize), // RGB interpolated triangle
            (true, 2usize, 0usize),  // Textured triangle variant 0
            (true, 2usize, 1usize),  // Textured triangle variant 1
        ];
        for (idx, (textured, kind, variant)) in specs.into_iter().enumerate() {
            let vstart = VERTEX_START + kind * 96;
            self.upload(VERTICES, &b[vstart..vstart + 96])?;
            if textured {
                self.guards(IMAGE, 8 * STRIDE, true)?;
                let istart = IMAGE_START + variant * 256;
                self.fill_checked(IMAGE, 8 * STRIDE, |_| 0)?;
                for (row, pixels) in b[istart..istart + 256]
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .enumerate()
                {
                    self.upload(IMAGE + (row * STRIDE) as u64, pixels)?;
                }
            }
            self.fill_checked(TARGET, SIZE, |_| BACKGROUND)?;
            let mut cmd = commands(self.s.base, textured)?;
            self.submit(&mut cmd, true)?;
            wait_gfx_idle(self.s)?;

            // Read back via SDMA0 into host DST with 0x6b guard bands.
            self.s.dst.sync_for_cpu();
            self.s.dst.as_mut_slice().fill(0x6b);
            self.s.dst.sync_for_device();
            sdma::copy_polled(self.s, self.s.base + TARGET, DST + GUARD as u64, SIZE)?;
            self.s.dst.sync_for_cpu();
            let dst = self.s.dst.as_slice();
            if dst[..GUARD]
                .iter()
                .chain(&dst[GUARD + SIZE..])
                .any(|&v| v != 0x6b)
            {
                return Err("stage7 draw host guard changed");
            }
            let frame = &dst[GUARD..GUARD + SIZE];
            let non_bg = super::super::dce::validate_rendered_panel(frame, BACKGROUND)?;
            if !scratch::sync(&self.s.regs) {
                return Err("stage7 guard sync");
            }
            self.guards(TARGET, SIZE, false)?;
            if textured {
                self.guards(IMAGE, 8 * STRIDE, false)?;
            }
            let mut copy = Vec::new();
            copy.try_reserve_exact(SIZE)
                .map_err(|_| "stage7 panel alloc failed")?;
            copy.extend_from_slice(frame);
            panels[idx] = copy;
            crate::kinfo!(
                "amdgpu: HDMI GFX8 panel={} kind={} pixels={} fence={} guards=ok",
                idx,
                kind,
                non_bg,
                self.seq
            );
        }
        let [rgb, tex0, tex1] = panels;
        Ok(super::super::dce::GfxStage6Scene { rgb, tex0, tex1 })
    }
}
