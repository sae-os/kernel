//! SDMA v3, single producer with one submission outstanding. Only SDMA0
//! consumes a ring. No doorbells, IBs, automatic context switches or polling
//! of a host write pointer. See Linux v6.12 sdma_v3_0.c.
use super::{
    gart::{INTERMEDIATE, Res, Session},
    packets::*,
    *,
};
use crate::mm::dma::DmaBuffer;

pub(super) fn observe(buf: &DmaBuffer, offset: usize) -> u32 {
    assert!(offset.is_multiple_of(4) && offset + 4 <= buf.len());
    // SAFETY: aligned dedicated completion word. No CPU slice is live
    // during DMA. Observe device progress without caching the result.
    unsafe { buf.as_ptr().add(offset).cast::<u32>().read_volatile() }
}

struct Queue<'a, 'b> {
    s: &'a mut Session<'b>,
    wptr: usize,
    seq: u32,
    handler: Option<ih::Handler>,
}

impl Queue<'_, '_> {
    fn start(&self) -> Res<()> {
        let s = &self.s;
        for delta in [0, 0x200] {
            s.change(0x3404 + delta, 0x40001, 2)?;
            s.change(0x3412 + delta, 0, 1)?;
            s.change(0x3405 + delta, 0xfc910007, 0x00810007)?;
            s.change(0x3403 + delta, 0xff000fff, 0)?;
            for reg in [0x348a, 0x350a, 0x358a] {
                s.change(reg + delta, 0x800f0111, 0x100)?;
            }
        }
        s.write(0x3409, 0)?;
        s.write(0x3480, 10 << 1)?;
        for reg in [0x3483, 0x3484, 0x348b, 0x348c] {
            s.write(reg, 0)?;
        }
        s.write(0x3488, (WB >> 32) as u32)?;
        s.write(0x3489, WB as u32)?;
        s.write(0x3481, (RING >> 8) as u32)?;
        s.write(0x3482, (RING >> 40) as u32)?;
        s.change(0x3492, 1 << 28, 0)?;
        s.change(0x3485, 1, 0)?;
        if s.read(0x3481)? != (RING >> 8) as u32 || s.read(0x3483)? != 0 || s.read(0x3484)? != 0 {
            return Err("SDMA ring initialization mismatch");
        }
        s.master(true)?;
        s.write(0x3480, (10 << 1) | 0x1001)?;
        s.change(0x3412, 1, 0)?;
        Ok(())
    }
    fn submit(&mut self, packet: &[u32]) -> Res<()> {
        let s = &self.s;
        self.seq += 1;
        let end = (self.wptr + packet.len() + 4 + if self.handler.is_some() { 2 } else { 0 })
            .next_multiple_of(8);
        for i in self.wptr..end {
            let j = i - self.wptr;
            let v = if j < packet.len() {
                packet[j]
            } else {
                match j - packet.len() {
                    0..=3 => fence(self.seq)[j - packet.len()],
                    4 if self.handler.is_some() => 6,
                    5 if self.handler.is_some() => self.seq,
                    _ => 0,
                }
            };
            // SAFETY: the last submission drained through this pointer.
            // Only unpublished, bounded ring slots are written by the CPU.
            unsafe {
                s.ring
                    .as_ptr()
                    .cast::<u32>()
                    .add(i % RING_WORDS)
                    .write_volatile(v);
            }
        }
        self.wptr = end % RING_WORDS;
        s.ring.sync_for_device();
        let target = (self.wptr * 4) as u32;
        s.write(0x3484, target)?;
        if let Some(handler) = &mut self.handler {
            handler.wait(s, self.seq)?;
        }
        for _ in 0..20000 {
            if observe(&s.wb, 32) == self.seq && observe(&s.wb, 0) == target {
                s.wb.sync_for_cpu();
                if s.read(0x536)? & 255 != 0 {
                    return Err("SDMA VM fault");
                }
                return Ok(());
            }
            tsc::delay_us(5);
        }
        crate::kerror!(
            "amdgpu: SDMA timeout seq={} fence={} rptr={} wb={} wptr={} status={:#x} fault={:#x} addr={:#x}",
            self.seq,
            observe(&s.wb, 32),
            s.read(0x3483)?,
            observe(&s.wb, 0),
            target,
            s.read(0x340d)?,
            s.read(0x536)?,
            s.read(0x53e)?
        );
        Err("SDMA timeout")
    }
    fn round_trip(&mut self, off: usize, n: usize) -> Res<()> {
        let seed = self.seq.wrapping_mul(0x93);
        let pattern = |i: usize| ((i as u32).wrapping_mul(73) ^ (i as u32 >> 8) ^ seed) as u8;
        let source = |i: usize| {
            if (off..off + n).contains(&i) {
                pattern(i)
            } else {
                0xd2
            }
        };
        let mid = self.s.base + INTERMEDIATE;
        self.s.idle()?;
        self.s.src.sync_for_cpu();
        self.s.dst.sync_for_cpu();
        for (i, v) in self.s.src.as_mut_slice().iter_mut().enumerate() {
            *v = source(i);
        }
        self.s.dst.as_mut_slice().fill(0x6b);
        for i in (0..65536).step_by(4) {
            if !self.s.data.write32(INTERMEDIATE + i, 0xabababab) {
                return Err("short VRAM copy range");
            }
        }
        if !scratch::sync(&self.s.regs) {
            return Err("copy publish failed");
        }
        self.s.src.sync_for_device();
        self.s.dst.sync_for_device();
        let delta = off as u64;
        self.submit(&copy(SRC + delta, mid + delta, n)?)?;
        self.s.idle()?;
        if !scratch::sync(&self.s.regs) {
            return Err("VRAM visibility failed");
        }
        for i in (0..65536).step_by(4) {
            let v = self
                .s
                .data
                .read32(INTERMEDIATE + i as u64)
                .ok_or("short VRAM copy")?;
            for (j, b) in v.to_le_bytes().into_iter().enumerate() {
                let k = i + j;
                if b != if (off..off + n).contains(&k) {
                    pattern(k)
                } else {
                    0xab
                } {
                    crate::kerror!("amdgpu: VRAM mismatch at {}", k);
                    return Err("intermediate verification failed");
                }
            }
        }
        self.submit(&copy(mid + delta, DST + delta, n)?)?;
        self.s.idle()?;
        self.s.src.sync_for_cpu();
        self.s.dst.sync_for_cpu();
        for (i, (&a, &b)) in self
            .s
            .src
            .as_slice()
            .iter()
            .zip(self.s.dst.as_slice())
            .enumerate()
        {
            if a != source(i)
                || b != if (off..off + n).contains(&i) {
                    pattern(i)
                } else {
                    0x6b
                }
            {
                crate::kerror!("amdgpu: host mismatch at {}", i);
                return Err("host verification failed");
            }
        }
        crate::kinfo!(
            "amdgpu: SDMA copy offset={} bytes={} seed={} intermediate=ok guards=ok mismatches=0",
            off,
            n,
            seed
        );
        Ok(())
    }
    fn test(&mut self, mode: Mode) -> Res<()> {
        self.start()?;
        if mode == Mode::Irq {
            self.handler = Some(ih::Handler::start(self.s)?);
        }
        let cookie = 0x5ae00000 | self.seq;
        self.submit(&marker(cookie))?;
        if observe(&self.s.wb, 16) != cookie {
            return Err("SDMA marker mismatch");
        }
        crate::kinfo!(
            "amdgpu: SDMA0 marker={:#x} fence={} rptr={} bm=1",
            cookie,
            self.seq,
            self.wptr * 4
        );
        if matches!(mode, Mode::Copy | Mode::Irq) {
            self.round_trip(4096, 4096)?;
            self.round_trip(4080, 8192)?;
            for n in 1..=64 {
                self.submit(&marker(cookie + n))?;
                if observe(&self.s.wb, 16) != cookie + n {
                    return Err("ring wrap mismatch");
                }
            }
            self.round_trip(64, 65408)?;
            crate::kinfo!("amdgpu: SDMA0 wrap=ok fence={}", self.seq);
        }
        Ok(())
    }
}
fn halt(s: &Session<'_>) -> Res<()> {
    s.change(0x3480, 1, 0)?;
    s.change(0x348a, 1, 0)?;
    s.change(0x3412, 0, 1)?;
    s.wait(0x3412, 1, 1)?;
    s.idle()
}

pub(super) fn copy_polled(s: &mut Session<'_>, src: u64, dst: u64, bytes: usize) -> Res<()> {
    let packet = copy(src, dst, bytes)?;
    s.wb.sync_for_cpu();
    s.wb.as_mut_slice()[0..4].fill(0);
    s.wb.as_mut_slice()[32..36].fill(0);
    s.wb.sync_for_device();
    let mut q = Queue {
        s,
        wptr: 0,
        seq: 0,
        handler: None,
    };
    let result = q.start().and_then(|()| q.submit(&packet));
    let s = q.s;
    halt(s)?;
    result
}

pub(super) fn run(s: &mut Session<'_>, mode: Mode) -> Res<()> {
    let mut q = Queue {
        s,
        wptr: 0,
        seq: 0,
        handler: None,
    };
    let result = q.test(mode);
    // Halt the ring even when polling timed out. The outer shutdown holds
    // every mapping until both engines and the controller are idle.
    let s = q.s;
    let stopped = q.handler.map(|h| h.stop(s)).transpose();
    halt(s)?;
    stopped?;
    result
}

/// Persistent SDMA0 ring for `saeos.amdgpu=render`.
pub(super) struct PersistentSdmaRing {
    wptr: usize,
    hw_seq: u32,
    last_hw_done: u32,
    submitted: u64,
    completed: u64,
}

impl PersistentSdmaRing {
    pub fn start(s: &mut Session<'_>, base_seq: u64) -> Res<Self> {
        s.wb.sync_for_cpu();
        s.wb.as_mut_slice()[0..4].fill(0);
        s.wb.as_mut_slice()[32..36].fill(0);
        s.wb.sync_for_device();
        let q = Queue {
            s,
            wptr: 0,
            seq: 0,
            handler: None,
        };
        q.start()?;
        // Enable SDMA0 Indirect Buffer execution (mmSDMA0_GFX_IB_CNTL bit 0 = IB_ENABLE).
        s.change(0x348a, 0, 1)?;
        Ok(Self {
            wptr: 0,
            hw_seq: 0,
            last_hw_done: 0,
            submitted: base_seq,
            completed: base_seq,
        })
    }

    pub fn poll_completed(&mut self, s: &Session<'_>) -> u64 {
        let hw = observe(&s.wb, 32);
        let delta = hw.wrapping_sub(self.last_hw_done);
        if delta > 0 && delta < 0x8000_0000 {
            self.completed = self.completed.saturating_add(u64::from(delta));
            self.last_hw_done = hw;
        }
        self.completed
    }

    fn next_seq(&mut self) -> (u32, u64) {
        self.hw_seq = self.hw_seq.wrapping_add(1);
        self.submitted = self.submitted.saturating_add(1);
        (self.hw_seq, self.submitted)
    }

    /// Enqueue an SDMA3 render submission: HDP flush, optional VMID PD+TLB
    /// flush, one or more user IBs (padded so each 6-DW IB ends on an 8-DW
    /// boundary per Linux `sdma_v3_0_ring_emit_ib`), fence, and trap.
    pub fn enqueue_ibs(
        &mut self,
        s: &Session<'_>,
        vmid: u32,
        pd_mc_addr: u64,
        vm_flush: bool,
        ibs: &[(u64, u32)],
    ) -> Res<u64> {
        if !(1..=15).contains(&vmid) || ibs.is_empty() {
            return Err("invalid SDMA IB submission");
        }
        let mut words: alloc::vec::Vec<u32> = alloc::vec::Vec::with_capacity(64 + ibs.len() * 14);

        // 1. SDMA3 HDP flush (Linux sdma_v3_0_ring_emit_hdp_flush):
        //    OP_POLL_REGMEM (8) | HDP_FLUSH(1<<26) | FUNC_EQUAL(3<<28)
        words.extend_from_slice(&[
            8 | (1 << 26) | (3 << 28),
            0x1538 << 2,
            0x1537 << 2,
            0x400,
            0x400,
            (0xfff << 16) | 10,
        ]);

        // 2. Optional VM flush (Linux sdma_v3_0_ring_emit_vm_flush).
        if vm_flush {
            let pd_reg = if vmid < 8 {
                0x054f + vmid
            } else {
                0x050e + (vmid - 8)
            };
            // SDMA_OP_SRBM_WRITE (14) | byte_en (0xf << 28)
            words.extend_from_slice(&[
                14 | (0xf << 28),
                pd_reg,
                (pd_mc_addr >> 12) as u32,
                14 | (0xf << 28),
                0x051e,
                1u32 << vmid,
                // Poll VM_INVALIDATE_REQUEST (always pass, acts as sync).
                8,
                0x051e << 2,
                0,
                0,
                0,
                (0xfff << 16) | 10,
            ]);
        }

        // 3. Emit each SDMA3 Indirect Buffer (aligned so 6-DW IB ends on 8-DW boundary).
        for &(va, length_dw) in ibs {
            if length_dw == 0 || (va & 0x1f) != 0 {
                return Err("unaligned or empty SDMA IB");
            }
            let cur = (self.wptr + words.len()) & 7;
            let pad = (2usize.wrapping_sub(cur)) & 7;
            for _ in 0..pad {
                words.push(0);
            }
            words.extend_from_slice(&[
                4 | ((vmid & 0xf) << 16),
                (va as u32) & !0x1f,
                (va >> 32) as u32,
                length_dw,
                0,
                0,
            ]);
        }

        let (hw, seq64) = self.next_seq();
        words.extend_from_slice(&fence(hw));
        // SDMA_OP_TRAP (6) with ctx = hw
        words.extend_from_slice(&[6, hw]);
        while !words.len().is_multiple_of(8) {
            words.push(0);
        }
        if words.len() >= RING_WORDS {
            return Err("SDMA submission exceeds ring");
        }

        // Wait for free ring space.
        for attempt in 0..40000 {
            let rptr = ((observe(&s.wb, 0) as usize) / 4) & (RING_WORDS - 1);
            let used = (self.wptr.wrapping_sub(rptr)) & (RING_WORDS - 1);
            if RING_WORDS - 1 - used >= words.len() {
                break;
            }
            if attempt == 39999 {
                return Err("sdma ring space timeout");
            }
            tsc::delay_us(5);
        }

        for (j, &v) in words.iter().enumerate() {
            let slot = (self.wptr + j) % RING_WORDS;
            // SAFETY: bounded ring slot above rptr; single lock holder.
            unsafe {
                s.ring.as_ptr().cast::<u32>().add(slot).write_volatile(v);
            }
        }
        self.wptr = (self.wptr + words.len()) % RING_WORDS;
        s.ring.sync_for_device();
        let target = (self.wptr * 4) as u32;
        s.write(0x3484, target)?;
        Ok(seq64)
    }

    /// Zero a contiguous VRAM range `[mc_addr .. mc_addr + bytes)` in VMID0
    /// using SDMA v3 `SDMA_OP_CONST_FILL` (`0xb`) so newly allocated VRAM BOs
    /// never leak previous users' contents.
    pub fn zero_vram(&mut self, s: &Session<'_>, mut mc_addr: u64, mut bytes: u64) -> Res<()> {
        const CHUNK_MAX: u64 = 0x3f_0000; // < 4 MiB per packet, 64 KiB aligned
        while bytes > 0 {
            let mut words: alloc::vec::Vec<u32> = alloc::vec::Vec::with_capacity(64);
            let mut packets = 0usize;
            while bytes > 0 && packets < 16 {
                let n = bytes.min(CHUNK_MAX);
                words.extend_from_slice(&[
                    0xb | (2 << 30), // SDMA_OP_CONST_FILL, 32-bit fillsize=2
                    mc_addr as u32,
                    (mc_addr >> 32) as u32,
                    0,
                    n as u32,
                ]);
                mc_addr += n;
                bytes -= n;
                packets += 1;
            }
            let (hw, want64) = self.next_seq();
            words.extend_from_slice(&fence(hw));
            while !words.len().is_multiple_of(8) {
                words.push(0);
            }
            for attempt in 0..40000 {
                let rptr = ((observe(&s.wb, 0) as usize) / 4) & (RING_WORDS - 1);
                let used = (self.wptr.wrapping_sub(rptr)) & (RING_WORDS - 1);
                if RING_WORDS - 1 - used >= words.len() {
                    break;
                }
                if attempt == 39999 {
                    return Err("sdma ring space timeout");
                }
                tsc::delay_us(5);
            }
            for (j, &v) in words.iter().enumerate() {
                let slot = (self.wptr + j) % RING_WORDS;
                // SAFETY: bounded ring slot above rptr; single lock holder.
                unsafe {
                    s.ring.as_ptr().cast::<u32>().add(slot).write_volatile(v);
                }
            }
            self.wptr = (self.wptr + words.len()) % RING_WORDS;
            s.ring.sync_for_device();
            let target = (self.wptr * 4) as u32;
            s.write(0x3484, target)?;
            let mut ok = false;
            for _ in 0..40000 {
                if self.poll_completed(s) >= want64 {
                    ok = true;
                    break;
                }
                tsc::delay_us(5);
            }
            if !ok {
                return Err("SDMA VRAM zero timeout");
            }
        }
        Ok(())
    }

    /// Copy `len` bytes (`<= 65536`) in VMID0 from `src` to `dst` using the
    /// persistent SDMA0 ring (safe alongside concurrent user SDMA submissions).
    pub fn copy_vmid0(&mut self, s: &Session<'_>, src: u64, dst: u64, len: usize) -> Res<()> {
        if len == 0 || len > 65536 {
            return Err("invalid VMID0 SDMA copy length");
        }
        let mut words: alloc::vec::Vec<u32> = alloc::vec::Vec::with_capacity(24);
        words.extend_from_slice(&[
            1, // SDMA_OP_COPY linear
            len as u32,
            0,
            src as u32,
            (src >> 32) as u32,
            dst as u32,
            (dst >> 32) as u32,
        ]);
        let (hw, want64) = self.next_seq();
        words.extend_from_slice(&fence(hw));
        while !words.len().is_multiple_of(8) {
            words.push(0);
        }
        for attempt in 0..40000 {
            let rptr = ((observe(&s.wb, 0) as usize) / 4) & (RING_WORDS - 1);
            let used = (self.wptr.wrapping_sub(rptr)) & (RING_WORDS - 1);
            if RING_WORDS - 1 - used >= words.len() {
                break;
            }
            if attempt == 39999 {
                return Err("sdma ring space timeout");
            }
            tsc::delay_us(5);
        }
        for (j, &v) in words.iter().enumerate() {
            let slot = (self.wptr + j) % RING_WORDS;
            // SAFETY: bounded ring slot above rptr; single lock holder.
            unsafe {
                s.ring.as_ptr().cast::<u32>().add(slot).write_volatile(v);
            }
        }
        self.wptr = (self.wptr + words.len()) % RING_WORDS;
        s.ring.sync_for_device();
        let target = (self.wptr * 4) as u32;
        s.write(0x3484, target)?;
        for _ in 0..40000 {
            if self.poll_completed(s) >= want64 {
                return Ok(());
            }
            tsc::delay_us(5);
        }
        Err("SDMA VMID0 copy timeout")
    }

    pub fn halt(s: &Session<'_>) -> Res<()> {
        halt(s)
    }
}
