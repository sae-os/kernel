//! Tonga IH (Linux v6.12 tonga_ih.c). The ring and WPTR take bus
//! addresses directly, unlike SDMA's VMID0 addresses. One trap at a time.
use super::{
    gart::{Res, Session},
    *,
};
use crate::drivers::pci::{Msi, enable_msi_on_cpu};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static DELIVERY: AtomicU32 = AtomicU32::new(0);
static WAKE_IO: AtomicBool = AtomicBool::new(false);

// Route to AP 1, which services interrupts while the BSP probes PCI.
// The handler never borrows the probe's mappings. The BSP drains the IV
// and rearms RPTR only after observing an actual MSI.
fn interrupt(_: u8) {
    DELIVERY.fetch_add(1, Ordering::Release);
    if WAKE_IO.load(Ordering::Acquire) {
        crate::scheduler::wake_io();
    }
}

pub(super) fn delivery_count() -> u32 {
    DELIVERY.load(Ordering::Acquire)
}

const CP_INT_CNTL_RING0: u64 = 0x306a;
const TIME_STAMP_INT_ENABLE: u32 = 1 << 26;
const LB_INTERRUPT_MASK: u64 = 0x1ac8;
const LB_VBLANK_STATUS: u64 = 0x1acb;
const GRPH_INTERRUPT_STATUS: u64 = 0x1a16;
const GRPH_INTERRUPT_CONTROL: u64 = 0x1a17;
const DC_HPD0_INT_CONTROL: u64 = 0x1899;

pub(super) const IV_SRC_CRTC0_VBLANK: u32 = 1;
pub(super) const IV_SRC_CRTC0_PFLIP: u32 = 8;
pub(super) const IV_SRC_HPD: u32 = 42;
pub(super) const IV_SRC_VM_FAULT_146: u32 = 146;
pub(super) const IV_SRC_VM_FAULT_147: u32 = 147;
pub(super) const IV_SRC_GFX_EOP: u32 = 181;
pub(super) const IV_SRC_SDMA_TRAP: u32 = 224;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RenderFault {
    pub vmid: u32,
    pub addr: u64,
    pub status: u32,
    pub src_id: u32,
}

#[derive(Debug, Default)]
pub(super) struct RenderDrain {
    pub gfx_eop: u32,
    pub sdma_trap: u32,
    pub faults: Vec<RenderFault>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct DisplayCounters {
    pub vblank: u32,
    pub pflip: u32,
    pub hpd: u32,
    pub gfx_eop: u32,
    pub hpd_pending: bool,
}

// Mask every DCE interrupt source (CRTC0 VBlank/PageFlip + all 6 HPD lines).
pub(super) fn mask_display_irqs(s: &Session<'_>) -> Res<()> {
    s.change(LB_INTERRUPT_MASK, 1, 0)?;
    s.write(LB_VBLANK_STATUS, 0x10)?;
    s.change(GRPH_INTERRUPT_CONTROL, 1, 0)?;
    s.write(GRPH_INTERRUPT_STATUS, 0x100)?;
    for hpd in 0u64..6 {
        let reg = DC_HPD0_INT_CONTROL + hpd * 8;
        let v = s.read(reg)?;
        s.write(reg, (v & !(1 << 16)) | 1)?;
    }
    Ok(())
}

// tonga_ih_disable_interrupts clears both pointers after masking the ring.
// Disabling only RB_ENABLE and ENABLE_INTR left IH_BUSY asserted on this board.
// Keep all mappings live until both the hardware drain and idle checks pass.
pub(super) fn disable(s: &Session<'_>) -> Res<()> {
    s.change(0x3404, 1, 0)?;
    s.change(CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 0)?;
    let _ = mask_display_irqs(s);
    s.change(0xe30, 0x20001, 0)?;
    s.write(0xe32, 0)?;
    s.write(0xe33, 0)?;
    tsc::delay_us(1000);
    s.wait(0xe30, 0x20001, 0)?;
    s.wait(0x394, 0x20000, 0)
}

pub(super) struct Handler {
    msi: Msi,
    consumed: u32,
    rptr: u32,
    iv_count: u32,
    display_hpd_index: Option<u8>,
    display: DisplayCounters,
}

impl Handler {
    fn arm(s: &Session<'_>) -> Res<Self> {
        let buf = s.ih.as_ref().ok_or("missing IH allocation")?;
        if crate::arch::x86_64::percpu::online_count() < 2 {
            return Err("IH requires an online AP");
        }
        DELIVERY.store(0, Ordering::Release);
        let msi = enable_msi_on_cpu(&s.device, "amdgpu", interrupt, 1)
            .map_err(|_| "cannot arm GPU MSI")?;
        if !msi.is_remapped() {
            return Err("GPU MSI requires interrupt remapping");
        }
        let addr = buf.device_address().0;
        let wptr = addr + 4096;
        buf.sync_for_device();
        s.write(0xe30, 0)?;
        s.write(0x151b, (s.wb.device_address().0 >> 8) as u32)?;
        s.change(0x151a, 9, 0)?;
        s.write(0xe31, (addr >> 8) as u32)?;
        s.write(0xe35, wptr as u32)?;
        s.write(0xe34, (wptr >> 32) as u32)?;
        s.write(0xe32, 0)?;
        s.write(0xe33, 0)?;
        s.change(0xe42, 1 << 28, 0)?;
        let control = 0x80200100 | (10 << 1);
        s.write(0xe30, control)?;
        s.write(0xe30, control | 0x20001)?;
        crate::kinfo!("amdgpu: IH vector={} remapped=1 target=1", msi.vector());
        Ok(Self {
            msi,
            consumed: 0,
            rptr: 0,
            iv_count: 0,
            display_hpd_index: None,
            display: DisplayCounters::default(),
        })
    }
    pub fn start(s: &Session<'_>) -> Res<Self> {
        let h = Self::arm(s)?;
        s.change(0x3404, 0, 1)?;
        Ok(h)
    }
    pub fn start_gfx(s: &Session<'_>) -> Res<Self> {
        let h = Self::arm(s)?;
        s.change(CP_INT_CNTL_RING0, 0, TIME_STAMP_INT_ENABLE)?;
        Ok(h)
    }
    pub fn start_display(s: &Session<'_>, hpd_index: u8, enable_gfx_eop: bool) -> Res<Self> {
        let mut h = Self::arm(s)?;
        h.display_hpd_index = Some(hpd_index);
        if enable_gfx_eop {
            s.change(CP_INT_CNTL_RING0, 0, TIME_STAMP_INT_ENABLE)?;
        }
        Ok(h)
    }
    pub fn display_counters(&self) -> DisplayCounters {
        self.display
    }
    pub fn take_hpd_pending(&mut self) -> bool {
        let p = self.display.hpd_pending;
        self.display.hpd_pending = false;
        p
    }
    pub fn wait(&mut self, s: &Session<'_>, seq: u32) -> Res<()> {
        let buf = s.ih.as_ref().ok_or("missing IH ring")?;
        for _ in 0..20000 {
            let count = DELIVERY.load(Ordering::Acquire);
            if count > self.consumed {
                if count != self.consumed + 1 {
                    return Err("unexpected IH interrupt count");
                }
                buf.sync_for_cpu();
                let off = (self.consumed as usize * 16) % 4096;
                let next = ((off + 16) % 4096) as u32;
                let wptr = sdma::observe(buf, 4096);
                let source = sdma::observe(buf, off) & 255;
                let context = sdma::observe(buf, off + 4) & 0xfffffff;
                let ring = sdma::observe(buf, off + 8) & 255;
                if wptr != next || source != 224 || context != seq || ring != 0 {
                    crate::kerror!(
                        "amdgpu: unexpected IV wptr={:#x} src={} context={} ring={}",
                        wptr,
                        source,
                        context,
                        ring
                    );
                    return Err("unexpected interrupt vector");
                }
                self.consumed = count;
                self.rptr = next;
                self.iv_count += 1;
                buf.sync_for_device();
                s.write(0xe32, next)?;
                return Ok(());
            }
            tsc::delay_us(5);
        }
        crate::kerror!(
            "amdgpu: IH timeout seq={} wptr={:#x} rptr={:#x} fence={}",
            seq,
            s.read(0xe33)?,
            s.read(0xe32)?,
            sdma::observe(&s.wb, 32)
        );
        Err("GPU interrupt timeout")
    }
    /// Drain any pending IVs in display+GFX multiplexed mode, acknowledging
    /// hardware DCE latches as each IV is consumed. Bounded against IRQ storms.
    pub fn drain_display(&mut self, s: &Session<'_>) -> Res<u32> {
        let hpd_target = self.display_hpd_index.ok_or("IH not in display mode")?;
        let buf = s.ih.as_ref().ok_or("missing IH ring")?;
        buf.sync_for_cpu();
        let wptr = sdma::observe(buf, 4096);
        if wptr >= 4096 || (wptr & 15) != 0 {
            crate::kerror!("amdgpu: invalid IH wptr={:#x}", wptr);
            return Err("invalid IH write pointer");
        }
        let mut drained = 0u32;
        while self.rptr != wptr {
            if drained >= 256 {
                let _ = mask_display_irqs(s);
                return Err("display interrupt storm");
            }
            let off = self.rptr as usize;
            let source = sdma::observe(buf, off) & 255;
            let context = sdma::observe(buf, off + 4) & 0xfffffff;
            let ring = sdma::observe(buf, off + 8) & 255;
            match source {
                IV_SRC_CRTC0_VBLANK if context == 0 => {
                    s.write(LB_VBLANK_STATUS, 0x10)?;
                    self.display.vblank = self.display.vblank.saturating_add(1);
                }
                IV_SRC_CRTC0_PFLIP => {
                    s.write(GRPH_INTERRUPT_STATUS, 0x100)?;
                    self.display.pflip = self.display.pflip.saturating_add(1);
                }
                IV_SRC_HPD if context == u32::from(hpd_target) => {
                    // Ack HPD latch and flip polarity based on DC_HPD_SENSE_DELAYED (bit 4),
                    // matching Linux irq_service_dce110.c hpd_ack().
                    let status_reg = (DC_HPD0_INT_CONTROL - 1) + u64::from(hpd_target) * 8;
                    let ctrl_reg = DC_HPD0_INT_CONTROL + u64::from(hpd_target) * 8;
                    let connected = (s.read(status_reg)? & (1 << 4)) != 0;
                    let mut v = s.read(ctrl_reg)?;
                    if connected {
                        v &= !(1 << 8);
                    } else {
                        v |= 1 << 8;
                    }
                    s.write(ctrl_reg, v | 1)?;
                    self.display.hpd = self.display.hpd.saturating_add(1);
                    self.display.hpd_pending = true;
                }
                IV_SRC_GFX_EOP if context == 0 && ring == 0 => {
                    self.display.gfx_eop = self.display.gfx_eop.saturating_add(1);
                }
                _ => {
                    crate::kerror!(
                        "amdgpu: unexpected display IV rptr={:#x} wptr={:#x} src={} context={} ring={}",
                        self.rptr,
                        wptr,
                        source,
                        context,
                        ring
                    );
                    return Err("unexpected display interrupt vector");
                }
            }
            self.rptr = (self.rptr + 16) & 4095;
            self.iv_count = self.iv_count.saturating_add(1);
            drained += 1;
        }
        if drained > 0 {
            buf.sync_for_device();
            s.write(0xe32, self.rptr)?;
            self.consumed = DELIVERY.load(Ordering::Acquire);
        }
        Ok(drained)
    }
    fn drain_gfx_ivs(&mut self, s: &Session<'_>) -> Res<u32> {
        if self.display_hpd_index.is_some() {
            let before = self.display.gfx_eop;
            let _ = self.drain_display(s)?;
            return Ok(self.display.gfx_eop - before);
        }
        let buf = s.ih.as_ref().ok_or("missing IH ring")?;
        buf.sync_for_cpu();
        let wptr = sdma::observe(buf, 4096);
        if wptr >= 4096 || (wptr & 15) != 0 {
            crate::kerror!("amdgpu: invalid IH wptr={:#x}", wptr);
            return Err("invalid IH write pointer");
        }
        let mut drained = 0u32;
        while self.rptr != wptr {
            let off = self.rptr as usize;
            let source = sdma::observe(buf, off) & 255;
            let context = sdma::observe(buf, off + 4) & 0xfffffff;
            let ring = sdma::observe(buf, off + 8) & 255;
            if source != IV_SRC_GFX_EOP || context != 0 || ring != 0 {
                crate::kerror!(
                    "amdgpu: unexpected GFX IV rptr={:#x} wptr={:#x} src={} context={} ring={}",
                    self.rptr,
                    wptr,
                    source,
                    context,
                    ring
                );
                return Err("unexpected interrupt vector");
            }
            self.rptr = (self.rptr + 16) & 4095;
            self.iv_count += 1;
            drained += 1;
        }
        if drained > 0 {
            buf.sync_for_device();
            s.write(0xe32, self.rptr)?;
        }
        Ok(drained)
    }
    pub fn wait_gfx_eop(&mut self, s: &Session<'_>, seq: u64) -> Res<()> {
        // An EOP can arrive between WPTR publication and entry to this wait.
        // Compare against the last consumed delivery, not a post-submit sample.
        let start_delivery = self.consumed;
        let mut got_iv = false;
        for _ in 0..40000 {
            let delivered = DELIVERY.load(Ordering::Acquire) > start_delivery;
            if (delivered || self.display_hpd_index.is_some()) && self.drain_gfx_ivs(s)? > 0 {
                got_iv = true;
            }
            let fence = u64::from(sdma::observe(&s.wb, packets::GFX_FENCE_OFF))
                | (u64::from(sdma::observe(&s.wb, packets::GFX_FENCE_OFF + 4)) << 32);
            if got_iv && fence == seq {
                // Drain any trailing EOP IV written concurrently with the final fence store.
                let _ = self.drain_gfx_ivs(s)?;
                self.consumed = DELIVERY.load(Ordering::Acquire);
                return Ok(());
            }
            tsc::delay_us(5);
        }
        crate::kerror!(
            "amdgpu: GFX IH timeout seq={} deliv={} ivs={} wptr={:#x} rptr={:#x}",
            seq,
            DELIVERY.load(Ordering::Acquire),
            self.iv_count,
            s.read(0xe33)?,
            s.read(0xe32)?
        );
        Err("GPU interrupt timeout")
    }
    pub fn stop(mut self, s: &Session<'_>) -> Res<()> {
        s.change(0x3404, 1, 0)?;
        s.idle()?;
        let final_ptr = (self.consumed * 16) & 4095;
        s.wait(0xe32, 0x3fffc, final_ptr)?;
        s.wait(0xe33, 0x3fffd, final_ptr)?;
        crate::kinfo!(
            "amdgpu: IH drained traps={} rptr={} wptr={}",
            self.consumed,
            final_ptr,
            final_ptr
        );
        disable(s)?;
        self.msi.quiesce();
        if DELIVERY.load(Ordering::Acquire) != self.consumed || self.consumed != 71 {
            return Err("IH completion count mismatch");
        }
        crate::kinfo!(
            "amdgpu: IH traps={} source=224 ring=0 ack=ok msi=off",
            self.consumed
        );
        Ok(())
    }
    pub fn stop_gfx(mut self, s: &Session<'_>, expected_submissions: u32) -> Res<()> {
        s.change(CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 0)?;
        s.wait(0x2004, 1 << 31, 0)?;
        s.idle()?;
        let _ = self.drain_gfx_ivs(s)?;
        let final_ptr = self.rptr;
        s.wait(0xe32, 0x3fffc, final_ptr)?;
        s.wait(0xe33, 0x3fffd, final_ptr)?;
        let msis_before = DELIVERY.load(Ordering::Acquire);
        crate::kinfo!(
            "amdgpu: IH drained traps={} msis={} rptr={} wptr={}",
            self.iv_count,
            msis_before,
            final_ptr,
            final_ptr
        );
        disable(s)?;
        self.msi.quiesce();
        let msis_after = DELIVERY.load(Ordering::Acquire);
        if msis_after != msis_before
            || msis_after < expected_submissions
            || self.iv_count < expected_submissions
        {
            return Err("IH completion count mismatch");
        }
        crate::kinfo!(
            "amdgpu: IH traps={} source=181 ring=0 ack=ok msi=off",
            self.iv_count
        );
        Ok(())
    }
    pub fn stop_display(mut self, s: &Session<'_>) -> Res<DisplayCounters> {
        mask_display_irqs(s)?;
        s.change(CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 0)?;
        tsc::delay_us(2000);
        let _ = self.drain_display(s)?;
        s.idle()?;
        let _ = self.drain_display(s)?;
        let final_ptr = self.rptr;
        s.wait(0xe32, 0x3fffc, final_ptr)?;
        s.wait(0xe33, 0x3fffd, final_ptr)?;
        let msis_before = DELIVERY.load(Ordering::Acquire);
        crate::kinfo!(
            "amdgpu: IH display drained ivs={} vblank={} pflip={} hpd={} gfx={} msis={} ptr={}",
            self.iv_count,
            self.display.vblank,
            self.display.pflip,
            self.display.hpd,
            self.display.gfx_eop,
            msis_before,
            final_ptr
        );
        disable(s)?;
        self.msi.quiesce();
        let msis_after = DELIVERY.load(Ordering::Acquire);
        if msis_after != msis_before {
            return Err("spurious display MSI after IH quiesce");
        }
        Ok(self.display)
    }
    pub fn start_render(s: &Session<'_>) -> Res<Self> {
        let h = Self::arm(s)?;
        WAKE_IO.store(true, Ordering::Release);
        s.change(CP_INT_CNTL_RING0, 0, TIME_STAMP_INT_ENABLE)?;
        s.change(0x3404, 0, 1)?;
        Ok(h)
    }
    pub fn start_desktop(s: &Session<'_>, hpd_index: u8) -> Res<Self> {
        let mut h = Self::arm(s)?;
        h.display_hpd_index = Some(hpd_index);
        WAKE_IO.store(true, Ordering::Release);
        s.change(CP_INT_CNTL_RING0, 0, TIME_STAMP_INT_ENABLE)?;
        s.change(0x3404, 0, 1)?;
        Ok(h)
    }
    pub fn drain_render(&mut self, s: &Session<'_>) -> Res<RenderDrain> {
        let buf = s.ih.as_ref().ok_or("missing IH ring")?;
        buf.sync_for_cpu();
        let wptr = sdma::observe(buf, 4096);
        if wptr >= 4096 || (wptr & 15) != 0 {
            crate::kerror!("amdgpu: invalid render IH wptr={:#x}", wptr);
            return Err("invalid IH write pointer");
        }
        let mut out = RenderDrain::default();
        let mut drained = 0u32;
        while self.rptr != wptr && drained < 256 {
            let off = self.rptr as usize;
            let source = sdma::observe(buf, off) & 255;
            let context = sdma::observe(buf, off + 4) & 0xfffffff;
            match source {
                IV_SRC_GFX_EOP => {
                    out.gfx_eop += 1;
                    if self.display_hpd_index.is_some() {
                        self.display.gfx_eop = self.display.gfx_eop.saturating_add(1);
                    }
                }
                IV_SRC_SDMA_TRAP => out.sdma_trap += 1,
                IV_SRC_VM_FAULT_146 | IV_SRC_VM_FAULT_147 => {
                    let status = s.read(0x537)?;
                    let addr_page = s.read(0x53f)?;
                    let vmid = (status >> 25) & 0xf;
                    // Acknowledge VM_CONTEXT1 fault (Linux gmc_v8_0_process_interrupt).
                    let _ = s.change(0x50d, 1, 1);
                    out.faults.push(RenderFault {
                        vmid,
                        addr: u64::from(addr_page) << 12,
                        status,
                        src_id: source,
                    });
                }
                IV_SRC_CRTC0_VBLANK if self.display_hpd_index.is_some() && context == 0 => {
                    s.write(LB_VBLANK_STATUS, 0x10)?;
                    self.display.vblank = self.display.vblank.saturating_add(1);
                }
                IV_SRC_CRTC0_PFLIP if self.display_hpd_index.is_some() => {
                    s.write(GRPH_INTERRUPT_STATUS, 0x100)?;
                    self.display.pflip = self.display.pflip.saturating_add(1);
                }
                IV_SRC_HPD
                    if self
                        .display_hpd_index
                        .is_some_and(|hpd_target| context == u32::from(hpd_target)) =>
                {
                    let hpd_target = self.display_hpd_index.unwrap();
                    let status_reg = (DC_HPD0_INT_CONTROL - 1) + u64::from(hpd_target) * 8;
                    let ctrl_reg = DC_HPD0_INT_CONTROL + u64::from(hpd_target) * 8;
                    let connected = (s.read(status_reg)? & (1 << 4)) != 0;
                    let mut v = s.read(ctrl_reg)?;
                    if connected {
                        v &= !(1 << 8);
                    } else {
                        v |= 1 << 8;
                    }
                    s.write(ctrl_reg, v | 1)?;
                    self.display.hpd = self.display.hpd.saturating_add(1);
                    self.display.hpd_pending = true;
                }
                other => {
                    crate::kwarn!(
                        "amdgpu: render IH unexpected src={} rptr={:#x}",
                        other,
                        self.rptr
                    );
                }
            }
            self.rptr = (self.rptr + 16) & 4095;
            self.iv_count = self.iv_count.saturating_add(1);
            drained += 1;
        }
        if drained > 0 {
            buf.sync_for_device();
            s.write(0xe32, self.rptr)?;
            self.consumed = DELIVERY.load(Ordering::Acquire);
        }
        Ok(out)
    }
    pub fn stop_render(mut self, s: &Session<'_>) -> Res<()> {
        WAKE_IO.store(false, Ordering::Release);
        if self.display_hpd_index.is_some() {
            let _ = mask_display_irqs(s);
        }
        s.change(0x3404, 1, 0)?;
        s.change(CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 0)?;
        tsc::delay_us(1000);
        let _ = self.drain_render(s)?;
        s.idle()?;
        let _ = self.drain_render(s)?;
        let final_ptr = self.rptr;
        s.wait(0xe32, 0x3fffc, final_ptr)?;
        s.wait(0xe33, 0x3fffd, final_ptr)?;
        disable(s)?;
        self.msi.quiesce();
        Ok(())
    }
}
