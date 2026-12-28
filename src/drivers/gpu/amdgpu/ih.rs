//! Tonga IH (Linux v6.12 tonga_ih.c). The ring and WPTR take bus
//! addresses directly, unlike SDMA's VMID0 addresses. One trap at a time.
use super::{
    gart::{Res, Session},
    *,
};
use crate::drivers::pci::{Msi, enable_msi_on_cpu};
use core::sync::atomic::{AtomicU32, Ordering};

static DELIVERY: AtomicU32 = AtomicU32::new(0);

// Route to AP 1, which services interrupts while the BSP probes PCI.
// The handler never borrows the probe's mappings. The BSP drains the IV
// and rearms RPTR only after observing an actual MSI.
fn interrupt(_: u8) {
    DELIVERY.fetch_add(1, Ordering::Release);
}

const CP_INT_CNTL_RING0: u64 = 0x306a;
const TIME_STAMP_INT_ENABLE: u32 = 1 << 26;

// tonga_ih_disable_interrupts clears both pointers after masking the ring.
// Disabling only RB_ENABLE and ENABLE_INTR left IH_BUSY asserted on this board.
// Keep all mappings live until both the hardware drain and idle checks pass.
pub(super) fn disable(s: &Session<'_>) -> Res<()> {
    s.change(0x3404, 1, 0)?;
    s.change(CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 0)?;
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
}

impl Handler {
    fn arm(s: &Session<'_>) -> Res<Self> {
        let buf = s.ih.as_ref().ok_or("missing IH allocation")?;
        if crate::arch::x86_64::percpu::online_count() < 2 {
            return Err("IH requires an online AP");
        }
        DELIVERY.store(0, Ordering::Release);
        let msi = enable_msi_on_cpu(s.device, "amdgpu", interrupt, 1)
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
    fn drain_gfx_ivs(&mut self, s: &Session<'_>) -> Res<u32> {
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
            if source != 181 || context != 0 || ring != 0 {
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
            if delivered && self.drain_gfx_ivs(s)? > 0 {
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
}
