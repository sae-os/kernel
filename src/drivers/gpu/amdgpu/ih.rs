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

// tonga_ih_disable_interrupts clears both pointers after masking the ring.
// Disabling only RB_ENABLE and ENABLE_INTR left IH_BUSY asserted on this board.
// Keep all mappings live until both the hardware drain and idle checks pass.
pub(super) fn disable(s: &Session<'_>) -> Res<()> {
    s.change(0x3404, 1, 0)?;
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
}

impl Handler {
    pub fn start(s: &Session<'_>) -> Res<Self> {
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
        s.change(0x3404, 0, 1)?;
        crate::kinfo!("amdgpu: IH vector={} remapped=1 target=1", msi.vector());
        Ok(Self { msi, consumed: 0 })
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
}
