//! One VMID0 page table, with all unused entries invalid. No user mappings.
//! Register layout: Linux v6.12 gmc_v8_0.c and gmc_8_1_{d,sh_mask}.h.
use super::{packets::*, *};
use crate::arch::x86_64::iommu;
use crate::mm::dma::{DmaAccess, DmaBuffer, DmaConstraints};
use paging::ReadWriteMmio;

pub(super) const PT_POOL_START: u64 = 228 << 20;
pub(super) const PT_POOL_SIZE: u64 = 16 << 20;
pub(super) const TABLE: u64 = 244 << 20;
pub(super) const INTERMEDIATE: u64 = 0x10000;
pub(super) const COMPUTE_DST: u64 = 0x20000;
pub(super) const GFX_RING_OFF: u64 = 0x30000;
pub(super) const SHADER_OFF: u64 = 0x40000;
pub(super) struct Session<'a> {
    pub device: alloc::borrow::Cow<'a, PciDevice>,
    pub regs: ReadWriteMmio,
    pub data: ReadWriteMmio,
    /// Offset within `data` where `TABLE` (`244 MiB`) begins (`0` for all
    /// non-render modes; `PT_POOL_SIZE` for `Mode::Render`).
    pub data_off: u64,
    pub base: u64,
    pub ring: DmaBuffer,
    pub wb: DmaBuffer,
    pub src: DmaBuffer,
    pub dst: DmaBuffer,
    pub capture: Option<gfx8::Capture>,
    pub gfx_active: bool,
    pub ih: Option<DmaBuffer>,
}

pub(super) type Res<T> = Result<T, &'static str>;

fn buffer(device: &PciDevice, len: usize, access: DmaAccess) -> Res<DmaBuffer> {
    let buf = DmaBuffer::new_for_device_with_access(
        device.address,
        len,
        DmaConstraints::below(1 << 39),
        access,
    )
    .map_err(|_| "cannot allocate Polaris DMA buffer")?;
    if !buf.is_translated() {
        return Err("refusing direct physical DMA");
    }
    Ok(buf)
}

impl Session<'_> {
    pub fn data_read32(&self, off: u64) -> Option<u32> {
        self.data.read32(self.data_off + off)
    }
    pub fn data_write32(&self, off: u64, v: u32) -> bool {
        self.data.write32(self.data_off + off, v)
    }
    pub fn read(&self, reg: u64) -> Res<u32> {
        match self.regs.read32(reg * 4) {
            Some(value) if value != u32::MAX => Ok(value),
            sample => {
                crate::kerror!("amdgpu: BAR5 read failed reg={reg:#x} sample={sample:#x?}");
                Err("GPU register unavailable")
            }
        }
    }
    pub fn write(&self, reg: u64, v: u32) -> Res<()> {
        self.regs
            .write32(reg * 4, v)
            .then_some(())
            .ok_or("unmapped GPU register")
    }
    pub fn change(&self, reg: u64, clear: u32, set: u32) -> Res<()> {
        self.write(reg, (self.read(reg)? & !clear) | set)
    }
    pub fn wait(&self, reg: u64, mask: u32, want: u32) -> Res<()> {
        for _ in 0..20000 {
            if self.read(reg)? & mask == want {
                return Ok(());
            }
            tsc::delay_us(5);
        }
        crate::kerror!(
            "amdgpu: wait failed reg={:#x} value={:#x} mask={:#x} want={:#x}",
            reg,
            self.read(reg)?,
            mask,
            want
        );
        Err("GPU timeout")
    }
    pub fn idle(&self) -> Res<()> {
        self.wait(0x340d, 1, 1)?;
        self.wait(0x360d, 1, 1)?;
        self.wait(0x393, 0x20, 0)?;
        self.wait(0x394, 0x1900, 0)
    }
    pub fn invalidate_mask(&self, mask: u32) -> Res<()> {
        self.write(0x51e, mask)?;
        self.wait(0x51f, mask, mask)
    }
    fn invalidate(&self) -> Res<()> {
        self.invalidate_mask(1)
    }
    pub(super) fn setup(&self, layout: &inventory::Layout) -> Res<()> {
        // Construct the whole table off-device. Compare every entry after
        // flushing, including the gaps that must remain inaccessible.
        let mut table = [0u64; 512];
        for (vaddr, buf, access) in [
            (RING, &self.ring, DmaAccess::READ_ONLY),
            (WB, &self.wb, DmaAccess::READ_WRITE),
            (SRC, &self.src, DmaAccess::READ_ONLY),
            (DST, &self.dst, DmaAccess::WRITE_ONLY),
        ] {
            for off in (0..buf.len() as u64).step_by(4096) {
                let index = ((vaddr - GART + off) >> 12) as usize;
                let entry = table.get_mut(index).ok_or("GART table overflow")?;
                if *entry != 0 {
                    return Err("overlapping GART mappings");
                }
                *entry = pte(buf.device_address().0 + off, access.read, access.write)?;
            }
            buf.sync_for_device();
        }
        for (index, &entry) in table.iter().enumerate() {
            let offset = index as u64 * 8;
            if !self.data_write32(offset, entry as u32)
                || !self.data_write32(offset + 4, (entry >> 32) as u32)
                || !self.data_write32(4096 + offset, 0)
                || !self.data_write32(4100 + offset, 0)
            {
                return Err("short GPU page table");
            }
        }
        if !scratch::sync(&self.regs) {
            return Err("GART publish failed");
        }
        for (index, &entry) in table.iter().enumerate() {
            let offset = index as u64 * 8;
            if self.data_read32(offset) != Some(entry as u32)
                || self.data_read32(offset + 4) != Some((entry >> 32) as u32)
            {
                return Err("GART readback mismatch");
            }
        }
        self.write(0x80d, (layout.gpu.start >> 12) as u32)?;
        self.write(0x80e, ((layout.gpu.end - 1) >> 12) as u32)?;
        self.write(0x80f, ((self.base + 4096) >> 12) as u32)?;
        self.write(0x80c, 0)?;
        self.write(0x80a, 0)?;
        self.write(0x80b, 0xffffff)?;
        // MC_VM_MX_L1_TLB_CNTL, VM_L2_CNTL{,2,4}. Route non-VRAM
        // system addresses through VMID0 and keep the page table local.
        self.change(0x819, 0x7b, 0x5b)?;
        self.change(0x500, 0x1b8000, 0xb8603)?;
        self.change(0x501, 0, 3)?;
        self.change(0x578, 0xfc0, 0)?;
        // VM_CONTEXT0_PAGE_TABLE_{START,END,BASE}_ADDR are in pages.
        self.write(0x557, (GART >> 12) as u32)?;
        self.write(0x55f, ((GART + (2 << 20) - 1) >> 12) as u32)?;
        self.write(0x54f, (self.base >> 12) as u32)?;
        self.write(0x546, ((self.base + 4096) >> 12) as u32)?;
        self.write(0x50c, 0)?;
        self.write(0x504, 1)?;
        self.invalidate()?;
        if self.read(0x54f)? != (self.base >> 12) as u32
            || self.read(0x504)? & 1 == 0
            || self.read(0x536)? & 255 != 0
        {
            return Err("VMID0 verification failed");
        }
        crate::kinfo!(
            "amdgpu: {} GART vmid=0 table={:#x} pages=34 translated=1 invalidate=ok bm=0",
            self.device.address,
            self.base
        );
        Ok(())
    }
    pub fn master(&self, enable: bool) -> Res<()> {
        let cfg = config_space();
        let addr = self.device.address;
        let cmd = cfg.read16(addr, COMMAND);
        if cmd == u16::MAX || cmd & 2 == 0 {
            return Err("PCI command unavailable");
        }
        let new = if enable {
            cmd | COMMAND_BUS_MASTER
        } else {
            cmd & !COMMAND_BUS_MASTER
        };
        if cmd != new {
            cfg.write16(addr, COMMAND, new);
        }
        if cfg.read16(addr, COMMAND) != new {
            return Err("PCI command readback mismatch");
        }
        Ok(())
    }
    pub(super) fn shutdown(&self) -> Res<()> {
        self.idle()?;
        if self.read(0x3480)? & 1 != 0 || self.read(0x3680)? & 1 != 0 {
            return Err("SDMA ring still enabled");
        }
        if self.gfx_active
            && (self.read(0x2004)? & (1 << 31) != 0
                || self.read(0x21b6)? & 0x1500_0000 != 0x1500_0000
                || self.read(0xec00)? & 1 != 0)
        {
            return Err("GFX CP or RLC still active");
        }
        if self.ih.is_some() {
            if self.read(0xe30)? & 0x20001 != 0 {
                ih::disable(self)?;
            }
            self.wait(0x394, 0x20000, 0)?;
        }
        if self.read(0x1b9c)? & 0x10001 != 0 {
            return Err("DCE CRTC0 still enabled");
        }
        self.write(0x504, 0)?;
        self.invalidate()?;
        self.change(0x819, 0x43, 0)?;
        self.change(0x500, 1, 0)?;
        self.idle()?;
        self.master(false)?;
        if self.read(0x504)? & 1 != 0 {
            return Err("VMID0 still enabled");
        }
        let cap = self
            .device
            .has_capability(0x10)
            .filter(|c| *c <= 0xf4)
            .ok_or("missing PCIe status")?;
        for _ in 0..20000 {
            if config_space().read16(self.device.address, cap + 10) & 0x20 == 0 {
                return Ok(());
            }
            tsc::delay_us(5);
        }
        Err("PCIe transactions pending")
    }
}

pub(super) fn prepare(
    device: &PciDevice,
    layout: &inventory::Layout,
    mode: Mode,
) -> Res<Session<'static>> {
    let cfg = config_space();
    let addr = device.address;
    if !iommu::translates_device(addr)
        || cfg.read16(addr, COMMAND) & COMMAND_BUS_MASTER != 0
        || layout.gpu.start < GART + (2 << 20)
    {
        return Err("unsafe GPU DMA environment");
    }
    let capture = gfx8::Capture::prepare(mode, layout.gpu.start + TABLE)?;
    let (reg, size) = pci::aperture(device, |off| cfg.read32(addr, off))?;
    let bar = inventory_profile(device)?;
    let (data_start, data_len, data_off) = if matches!(mode, Mode::Render | Mode::Desktop) {
        (PT_POOL_START, PT_POOL_SIZE + (2 << 20), PT_POOL_SIZE)
    } else {
        (TABLE, 2 << 20, 0)
    };
    // SAFETY: disjoint from the active SMU firmware region and the saved page.
    // Exclusive boot probe, all prior guards released, display excluded.
    let (regs, data) = unsafe {
        paging::map_mmio_pair(PhysAddr(reg), size, PhysAddr(bar + data_start), data_len)?
    };
    let session = Session {
        device: alloc::borrow::Cow::Owned(device.clone()),
        regs,
        data,
        data_off,
        base: layout.gpu.start + TABLE,
        ring: buffer(device, 4096, DmaAccess::READ_ONLY)?,
        wb: buffer(device, 4096, DmaAccess::READ_WRITE)?,
        src: buffer(device, 65536, DmaAccess::READ_ONLY)?,
        dst: buffer(device, 65536, DmaAccess::WRITE_ONLY)?,
        capture,
        gfx_active: matches!(
            mode,
            Mode::Draw(_)
                | Mode::GfxRing
                | Mode::GfxIrq
                | Mode::Compute
                | Mode::Render
                | Mode::Desktop
        ),
        ih: if matches!(
            mode,
            Mode::Draw(pm4::draw::Pass::Irq)
                | Mode::Display
                | Mode::Render
                | Mode::Desktop
                | Mode::Irq
                | Mode::GfxIrq
                | Mode::Compute
                | Mode::Hdmi(
                    hdmi::HdmiMode::Flip | hdmi::HdmiMode::Render | hdmi::HdmiMode::Hotplug
                )
        ) {
            Some(buffer(device, 8192, DmaAccess::READ_WRITE)?)
        } else {
            None
        },
    };
    session.idle()?;
    if session.read(0x504)? & 1 != 0
        || session.read(0xe30)? & 1 != 0
        || session.read(0x3480)? & 1 != 0
        || session.read(0x3680)? & 1 != 0
    {
        return Err("pre-existing GPU DMA client");
    }
    Ok(session)
}

pub(super) fn run(
    device: &PciDevice,
    layout: &inventory::Layout,
    rom: &[u8],
    atom: &atombios::AtomBios,
    mode: Mode,
) -> Res<()> {
    let mut session = prepare(device, layout, mode)?;
    iommu::poll_faults();
    let before = iommu::fault_count();
    let result = session.setup(layout).and_then(|()| match mode {
        Mode::Gart => Ok(()),
        Mode::Ring | Mode::Copy | Mode::Irq => sdma::run(&mut session, mode),
        Mode::Draw(_) | Mode::GfxRing | Mode::GfxIrq | Mode::Compute => {
            gfx8::run(&mut session, mode)
        }
        Mode::Hdmi(hm) => hdmi::run_session(&mut session, layout, rom, atom, hm),
        _ => Err("unsupported queue mode"),
    });
    if let Err(reason) = session.shutdown() {
        let _ = session.master(false);
        crate::kerror!("amdgpu: DMA quarantine: {}", reason);
        // Never recycle DMA-visible memory on uncertain quiescence.
        core::mem::forget(session);
        panic!("GPU quiescence unconfirmed; stop guest");
    }
    iommu::poll_faults();
    let faults = iommu::fault_count() - before;
    if faults != 0 || session.read(0x536)? & 255 != 0 {
        return Err("DMA translation fault");
    }
    let capture = session.capture.take();
    drop(session);
    crate::kinfo!(
        "amdgpu: {} GART disabled pending=0 faults=0 bm=0",
        device.address
    );
    result?;
    if let Some(c) = capture {
        c.export();
    }
    Ok(())
}
