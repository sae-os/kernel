//! Polaris10 DRM render node (`/dev/dri/renderD128`) for `saeos.amdgpu=render`.
//!
//! Exposes upstream Linux AMDGPU render UAPI (`libdrm_amdgpu` + Mesa RadeonSI
//! ACO) over per-client isolated 2-level GPUVM address spaces (VMIDs 1..=15),
//! persistent GFX8 `CP_RB0` and SDMA0 rings, and Tonga IH interrupt handling.
//! Hardware remains quiescent (`bm=0`) when no render client is open and
//! auto-quiesces cleanly when the last client closes.

use super::{
    atombios::AtomBios,
    drm_abi,
    gart::{self, Res, Session},
    gfx8::PersistentGfxRing,
    ih, inventory, pm4, scratch,
    sdma::PersistentSdmaRing,
    smu::FwVersions,
    vm::{self, Backing, PtOp, VmMapping, VmPerms, VmTable, VmidAllocator},
    vram::{PtPool, VramAlloc, VramAllocator, VramPool},
    *,
};
use crate::arch::x86_64::iommu::{self, DmaAccess, DmaMapping};
use crate::drivers::pci::{config::Address, device::PciDevice};
use crate::fs::errno::{Errno, FsResult};
use crate::fs::inode::{DeviceMapping, Inode, InodeKind, Stat, UserIo};
use crate::fs::lock::Mutex;
use crate::mm::dma::DmaConstraints;
use crate::mm::frame::{self, PhysAddr, PhysFrame};
use crate::mm::paging::phys_to_virt;
use crate::sync::SpinMutex;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::ops::ControlFlow;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const MAX_BO_BYTES: u64 = 512 << 20;
const MAX_GTT_TOTAL_BYTES: u64 = 1024 << 20;
const MAX_CS_CHUNKS: usize = 64;
const MAX_CS_IBS: usize = 16;
const MAX_BO_LIST_ENTRIES: usize = 4096;
const MAX_WAIT_FENCES: usize = 64;
const MAX_SYNCOBJ_HANDLES: usize = 64;
const MAX_WAIT_NS: u64 = 5_000_000_000;

static RENDER_DEV: SpinMutex<Option<Arc<RenderDevice>>> = SpinMutex::new(None);

impl vm::PtAllocator for PtPool {
    fn alloc_pt(&mut self) -> Option<u64> {
        self.alloc_pages(1)
    }

    fn free_pt(&mut self, vram_offset: u64) {
        let _ = self.free_pages(vram_offset, 1);
    }
}

/// Hardware-independent identity and static capabilities captured at probe time.
struct StaticInfo {
    pci_addr: Address,
    device_id: u32,
    pci_rev: u32,
    bar0_phys: u64,
    layout: inventory::Layout,
    fw: FwVersions,
    max_sclk_khz: u64,
    max_mclk_khz: u64,
    min_sclk_khz: u64,
    min_mclk_khz: u64,
}

struct SyncObjState {
    signaled: AtomicBool,
    /// Pending GFX ring sequence (`0` = none) that will signal this syncobj.
    gfx_seq: AtomicU64,
    /// Pending SDMA monotonic sequence (`0` = none) that will signal this syncobj.
    sdma_seq: AtomicU64,
}

impl SyncObjState {
    fn new(signaled: bool) -> Arc<Self> {
        Arc::new(Self {
            signaled: AtomicBool::new(signaled),
            gfx_seq: AtomicU64::new(0),
            sdma_seq: AtomicU64::new(0),
        })
    }

    fn is_signaled(&self) -> bool {
        self.signaled.load(Ordering::Acquire)
    }

    fn signal_now(&self) {
        self.gfx_seq.store(0, Ordering::Release);
        self.sdma_seq.store(0, Ordering::Release);
        self.signaled.store(true, Ordering::Release);
    }

    fn reset(&self) {
        self.gfx_seq.store(0, Ordering::Release);
        self.sdma_seq.store(0, Ordering::Release);
        self.signaled.store(false, Ordering::Release);
    }

    fn arm_gfx(&self, seq: u64) {
        self.signaled.store(false, Ordering::Release);
        self.sdma_seq.store(0, Ordering::Release);
        self.gfx_seq.store(seq, Ordering::Release);
    }

    fn arm_sdma(&self, seq: u64) {
        self.signaled.store(false, Ordering::Release);
        self.gfx_seq.store(0, Ordering::Release);
        self.sdma_seq.store(seq, Ordering::Release);
    }
}

enum BoMemory {
    Vram {
        alloc: VramAlloc,
        dev: Arc<RenderDevice>,
    },
    Gtt {
        frames: Vec<PhysFrame>,
        mapping: Option<DmaMapping>,
        size: u64,
        dev: Arc<RenderDevice>,
    },
}

impl Drop for BoMemory {
    fn drop(&mut self) {
        match self {
            BoMemory::Vram { alloc, dev } => {
                let mut state = dev.memory.lock();
                if let Err(e) = state.vram.free(*alloc) {
                    crate::kerror!("amdgpu: VRAM BO free error: {}", e);
                }
            }
            BoMemory::Gtt {
                frames,
                mapping,
                size,
                dev,
            } => {
                // Always unmap IOMMU before returning frames to the physical allocator.
                if let Some(m) = mapping.take() {
                    iommu::unmap_dma(m);
                }
                for frame in frames.drain(..) {
                    frame::free_frame(frame);
                }
                let mut state = dev.memory.lock();
                state.gtt_used_bytes = state.gtt_used_bytes.saturating_sub(*size);
            }
        }
    }
}

struct BoBacking {
    bo_id: u64,
    size: u64,
    domains: u64,
    flags: u64,
    mmap_offset: u64,
    memory: BoMemory,
    metadata: Mutex<BoMetadata>,
    last_gfx_seq: AtomicU64,
    last_sdma_seq: AtomicU64,
}

#[derive(Clone)]
struct BoMetadata {
    flags: u64,
    tiling_info: u64,
    data_size_bytes: u32,
    data: [u32; 64],
}

impl Default for BoMetadata {
    fn default() -> Self {
        Self {
            flags: 0,
            tiling_info: 0,
            data_size_bytes: 0,
            data: [0; 64],
        }
    }
}

impl BoBacking {
    fn backing(&self) -> Backing {
        match &self.memory {
            BoMemory::Vram { alloc, .. } => Backing::Vram {
                vram_offset: alloc.offset,
            },
            BoMemory::Gtt { mapping, .. } => Backing::Gtt {
                iova_base: mapping.expect("GTT BO mapped in IOMMU").iova,
            },
        }
    }

    fn write_u64_direct(&self, byte_off: u64, value: u64) -> bool {
        let BoMemory::Gtt { frames, size, .. } = &self.memory else {
            return false;
        };
        if !byte_off.is_multiple_of(8) || byte_off.checked_add(8).is_none_or(|e| e > *size) {
            return false;
        }
        let page_idx = (byte_off / 4096) as usize;
        let in_page = (byte_off % 4096) as usize;
        let Some(&frame) = frames.get(page_idx) else {
            return false;
        };
        let ptr = (phys_to_virt(PhysAddr(frame.0)).0 + in_page as u64) as *mut u64;
        // SAFETY: `frame` is a live RAM page owned by this `BoBacking` and `in_page` is 8-byte aligned.
        unsafe {
            ptr.write_volatile(value);
        }
        true
    }
}

struct UserFenceTarget {
    bo: Arc<BoBacking>,
    offset: u64,
    value: u64,
}

struct PendingFence {
    ring_seq: u64,
    client_id: u64,
    user_fence: Option<UserFenceTarget>,
    syncobj_out: Vec<Arc<SyncObjState>>,
    _retained_bos: Vec<Arc<BoBacking>>,
}

#[derive(Default)]
struct ClientFaultInfo {
    guilty: bool,
    guilty_resets: u32,
    last_fault_addr: u64,
    last_fault_status: u32,
}

struct RenderState {
    session: Session<'static>,
    active_clients: usize,
    hw_running: bool,
    quarantined: bool,
    gfx: Option<PersistentGfxRing>,
    sdma: Option<PersistentSdmaRing>,
    ih: Option<ih::Handler>,
    pt_pool: PtPool,
    vmids: VmidAllocator,
    next_client_id: u64,
    next_bo_id: u64,
    next_mmap_page: u64,
    /// Monotonic 64-bit completed sequence for SDMA (from PersistentSdmaRing).
    sdma_completed_u64: u64,
    gfx_completed_u64: u64,
    in_flight_gfx: Vec<PendingFence>,
    in_flight_sdma: Vec<PendingFence>,
    client_faults: BTreeMap<u64, ClientFaultInfo>,
    total_faults: u64,
}

impl RenderState {
    fn write_pt_u64(&self, pt_vram_offset: u64, index: usize, value: u64) -> Res<()> {
        let win_base =
            PtPool::bar_window_offset(pt_vram_offset).ok_or("PT offset outside kernel PT pool")?;
        let off = win_base + (index as u64) * 8;
        if !self.session.data.write32(off, value as u32)
            || !self.session.data.write32(off + 4, (value >> 32) as u32)
        {
            return Err("PT window write out of bounds");
        }
        Ok(())
    }

    fn zero_pt_pages(&self, vram_offset: u64, pages: usize) -> Res<()> {
        let win_base =
            PtPool::bar_window_offset(vram_offset).ok_or("PT offset outside kernel PT pool")?;
        let bytes = (pages as u64) * vm::PAGE_SIZE;
        for off in (0..bytes).step_by(4) {
            if !self.session.data.write32(win_base + off, 0) {
                return Err("PT page zero out of bounds");
            }
        }
        Ok(())
    }

    fn apply_pt_ops(
        &mut self,
        pd_vram_offset: u64,
        vram_mc_base: u64,
        active_vmid: Option<u32>,
        ops: &[PtOp],
    ) -> Res<()> {
        let mut to_free: Vec<u64> = Vec::new();
        for &op in ops {
            match op {
                PtOp::InstallPt {
                    pde_idx,
                    pt_vram_offset,
                } => {
                    self.zero_pt_pages(pt_vram_offset, 1)?;
                    let pde = vm::encode_pde(vram_mc_base + pt_vram_offset)?;
                    self.write_pt_u64(pd_vram_offset, pde_idx, pde)?;
                }
                PtOp::WritePte {
                    pt_vram_offset,
                    pte_idx,
                    pte,
                } => {
                    self.write_pt_u64(pt_vram_offset, pte_idx, pte)?;
                }
                PtOp::RemovePt {
                    pde_idx,
                    pt_vram_offset,
                } => {
                    self.write_pt_u64(pd_vram_offset, pde_idx, 0)?;
                    to_free.push(pt_vram_offset);
                }
            }
        }
        if !ops.is_empty() && !scratch::sync(&self.session.regs) {
            return Err("PT HDP flush failed");
        }
        if !to_free.is_empty() {
            if let Some(vmid) = active_vmid
                && self.hw_running
            {
                let _ = self.session.invalidate_mask(1u32 << vmid);
            }
            for pt_off in to_free {
                self.pt_pool.free_pages(pt_off, 1)?;
            }
        }
        Ok(())
    }

    fn setup_vm_context1(&self) -> Res<()> {
        let s = &self.session;
        // VM_L2_CNTL3: BANK_SELECT=9, L2_CACHE_BIGK_FRAGMENT_SIZE=9, BIGK_ASSOCIATIVITY=1.
        s.write(0x502, (1 << 20) | (9 << 15) | 9)?;
        // VM_L2_CNTL4: clear VMC_TAP_PDE/PTE_REQUEST_SADDR (bits 17:6) so PDs/PTs live in VRAM.
        s.change(0x578, 0x0003_ffc0, 0)?;
        // Disable identity aperture for VM_CONTEXT1.
        s.write(0x575, 0)?;
        s.write(0x576, 0)?;
        s.write(0x577, 0)?;
        // 8 GiB user GPUVM aperture: pages [0 .. 0x1f_ffff].
        s.write(0x558, 0)?;
        s.write(0x560, ((vm::VA_MAX >> 12) - 1) as u32)?;
        // Redirect faulted accesses to the dummy VRAM page above VMID0 GART.
        s.write(0x547, ((s.base + 4096) >> 12) as u32)?;
        s.write(0x50d, 4)?;
        // Zero all 15 user VMID PD base registers (VMIDs 1..7 at 0x550..=0x556, 8..15 at 0x50e..=0x515).
        for vmid in 1u64..8 {
            s.write(0x54f + vmid, 0)?;
        }
        for vmid in 8u64..16 {
            s.write(0x50e + (vmid - 8), 0)?;
        }
        // Enable 2-level VM_CONTEXT1 with fault interrupts + dummy-page default redirection.
        let cntl = 1 | (1 << 1) | 0x0024_9248 | 0x0049_2490;
        s.write(0x505, cntl)?;
        s.invalidate_mask(0xffff)?;
        if s.read(0x505)? & 3 != 3 {
            return Err("VM_CONTEXT1 enable verification failed");
        }
        Ok(())
    }

    fn ensure_hw_started(&mut self, layout: &inventory::Layout) -> Res<()> {
        if self.quarantined {
            return Err("GPU render device quarantined");
        }
        if self.hw_running {
            return Ok(());
        }
        self.session.setup(layout)?;
        self.setup_vm_context1()?;
        let gfx = PersistentGfxRing::start(&mut self.session)?;
        let sdma = PersistentSdmaRing::start(&mut self.session)?;
        let ih_handler = ih::Handler::start_render(&self.session)?;
        self.gfx = Some(gfx);
        self.sdma = Some(sdma);
        self.ih = Some(ih_handler);
        self.sdma_completed_u64 = 0;
        self.gfx_completed_u64 = PersistentGfxRing::completed_seq(&self.session);
        self.hw_running = true;
        crate::kinfo!(
            "amdgpu: {} renderD128 active (GFX0 + SDMA0 + IH + VM_CONTEXT1, bm=1)",
            self.session.device.address
        );
        Ok(())
    }

    fn poll_and_retire(&mut self) {
        if !self.hw_running {
            return;
        }
        // Drain IH ring and process any VM_CONTEXT1 protection faults.
        if let Some(mut ih_handler) = self.ih.take() {
            match ih_handler.drain_render(&self.session) {
                Ok(drain) => {
                    for fault in drain.faults {
                        self.total_faults = self.total_faults.saturating_add(1);
                        crate::kwarn!(
                            "amdgpu: GPUVM fault vmid={} addr={:#x} status={:#x} src={}",
                            fault.vmid,
                            fault.addr,
                            fault.status,
                            fault.src_id
                        );
                        if let Some(cid) = self.vmids.client_for_vmid(fault.vmid) {
                            let entry = self.client_faults.entry(cid).or_default();
                            entry.guilty = true;
                            entry.guilty_resets = entry.guilty_resets.saturating_add(1);
                            entry.last_fault_addr = fault.addr;
                            entry.last_fault_status = fault.status;
                        }
                    }
                }
                Err(e) => {
                    crate::kerror!("amdgpu: render IH drain error: {}", e);
                }
            }
            self.ih = Some(ih_handler);
        }

        // Update GFX completed fence sequence.
        let gfx_done = PersistentGfxRing::completed_seq(&self.session);
        if gfx_done > self.gfx_completed_u64 {
            self.gfx_completed_u64 = gfx_done;
        }

        // Update monotonic SDMA completed sequence via PersistentSdmaRing.
        if let Some(mut sdma) = self.sdma.take() {
            let sdma_done = sdma.poll_completed(&self.session);
            self.sdma = Some(sdma);
            if sdma_done > self.sdma_completed_u64 {
                self.sdma_completed_u64 = sdma_done;
            }
        }

        // Retire completed GFX fences.
        let mut idx = 0;
        while idx < self.in_flight_gfx.len() {
            if self.in_flight_gfx[idx].ring_seq <= self.gfx_completed_u64 {
                let done = self.in_flight_gfx.remove(idx);
                if let Some(uf) = &done.user_fence {
                    let _ = uf.bo.write_u64_direct(uf.offset, uf.value);
                }
                for so in &done.syncobj_out {
                    if so.gfx_seq.load(Ordering::Acquire) == done.ring_seq {
                        so.signal_now();
                    }
                }
            } else {
                idx += 1;
            }
        }

        // Retire completed SDMA fences.
        let mut idx = 0;
        while idx < self.in_flight_sdma.len() {
            if self.in_flight_sdma[idx].ring_seq <= self.sdma_completed_u64 {
                let done = self.in_flight_sdma.remove(idx);
                if let Some(uf) = &done.user_fence {
                    let _ = uf.bo.write_u64_direct(uf.offset, uf.value);
                }
                for so in &done.syncobj_out {
                    if so.sdma_seq.load(Ordering::Acquire) == done.ring_seq {
                        so.signal_now();
                    }
                }
            } else {
                idx += 1;
            }
        }
    }

    fn wait_client_idle_locked(&mut self, client_id: u64) -> bool {
        for _ in 0..200_000 {
            self.poll_and_retire();
            let busy = self.in_flight_gfx.iter().any(|f| f.client_id == client_id)
                || self.in_flight_sdma.iter().any(|f| f.client_id == client_id);
            if !busy {
                return true;
            }
            tsc::delay_us(5);
        }
        crate::kwarn!(
            "amdgpu: timed out waiting for client {} in-flight GPU fences",
            client_id
        );
        false
    }

    fn quiesce_hw(&mut self, dev: &RenderDevice) {
        if !self.hw_running {
            return;
        }
        // Drain any remaining in-flight submissions briefly.
        for _ in 0..100_000 {
            self.poll_and_retire();
            if self.in_flight_gfx.is_empty() && self.in_flight_sdma.is_empty() {
                break;
            }
            tsc::delay_us(5);
        }

        let ih_res = self
            .ih
            .take()
            .map(|h| h.stop_render(&self.session))
            .transpose();
        let gfx_res = if self.gfx.take().is_some() {
            PersistentGfxRing::halt(&self.session)
        } else {
            Ok(())
        };
        let sdma_res = if self.sdma.take().is_some() {
            PersistentSdmaRing::halt(&self.session)
        } else {
            Ok(())
        };
        let _ = self.session.write(0x505, 0);
        let _ = self.session.invalidate_mask(0xffff);

        let shutdown_res = self.session.shutdown();
        if shutdown_res.is_ok() {
            self.in_flight_gfx.clear();
            self.in_flight_sdma.clear();
        }
        self.hw_running = false;
        if let Err(e) = shutdown_res {
            let _ = self.session.master(false);
            self.quarantined = true;
            crate::kerror!("amdgpu: renderD128 quiesce shutdown failed: {}", e);
        } else {
            crate::kinfo!(
                "amdgpu: {} renderD128 quiesced bm=0 pending=0 ih={:?} gfx={:?} sdma={:?} vram_used={} pt_used={} faults={}",
                self.session.device.address,
                ih_res,
                gfx_res,
                sdma_res,
                dev.memory.lock().vram.total_used(),
                self.pt_pool.used_bytes(),
                self.total_faults
            );
        }
    }
}

// Retiring a fence can release the last BO reference while the ring lock
// is held. Keep allocation accounting independent, ordered after the ring lock.
struct BoAccounting {
    vram: VramAllocator,
    gtt_used_bytes: u64,
}

struct RenderDevice {
    memory: Mutex<BoAccounting>,
    info: StaticInfo,
    state: Mutex<RenderState>,
}

impl RenderDevice {
    fn open_client(self: &Arc<Self>, stat: Stat) -> FsResult<Arc<dyn Inode>> {
        let mut st = self.state.lock();
        if st.quarantined {
            return Err(Errno::EIO);
        }
        // Never evict a VMID that a running IB may still be using.
        if st.active_clients >= 15 {
            return Err(Errno::EBUSY);
        }
        st.ensure_hw_started(&self.info.layout).map_err(|e| {
            crate::kerror!("amdgpu: renderD128 start failed: {}", e);
            Errno::EIO
        })?;
        let pd_vram_offset = st.pt_pool.alloc_pages(vm::PD_PAGES).ok_or(Errno::ENOMEM)?;
        if let Err(e) = st.zero_pt_pages(pd_vram_offset, vm::PD_PAGES) {
            let _ = st.pt_pool.free_pages(pd_vram_offset, vm::PD_PAGES);
            crate::kerror!("amdgpu: PD zero failed: {}", e);
            return Err(Errno::EIO);
        }
        if !scratch::sync(&st.session.regs) {
            let _ = st.pt_pool.free_pages(pd_vram_offset, vm::PD_PAGES);
            return Err(Errno::EIO);
        }
        let client_id = st.next_client_id;
        st.next_client_id += 1;
        st.active_clients += 1;
        st.client_faults
            .insert(client_id, ClientFaultInfo::default());
        drop(st);

        Ok(Arc::new(RenderClient {
            dev: self.clone(),
            stat,
            client_id,
            pd_vram_offset,
            pd_mc_addr: self.info.layout.gpu.start + pd_vram_offset,
            inner: Mutex::new(ClientInner::new()),
        }))
    }
}

struct CtxState {
    next_gfx_seq: u64,
    next_sdma_seq: u64,
    /// Map `(ip_type, ctx_seq)` -> ring monotonic sequence.
    gfx_fences: BTreeMap<u64, u64>,
    sdma_fences: BTreeMap<u64, u64>,
}

impl CtxState {
    fn new() -> Self {
        Self {
            next_gfx_seq: 1,
            next_sdma_seq: 1,
            gfx_fences: BTreeMap::new(),
            sdma_fences: BTreeMap::new(),
        }
    }
}

struct ClientInner {
    next_gem_handle: u32,
    next_ctx_id: u32,
    next_bo_list_id: u32,
    next_syncobj_handle: u32,
    bos: BTreeMap<u32, Arc<BoBacking>>,
    mmap_lookup: BTreeMap<u64, Arc<BoBacking>>,
    vm: VmTable,
    ctxs: BTreeMap<u32, CtxState>,
    bo_lists: BTreeMap<u32, Vec<u32>>,
    syncobjs: BTreeMap<u32, Arc<SyncObjState>>,
}

impl ClientInner {
    fn new() -> Self {
        Self {
            next_gem_handle: 1,
            next_ctx_id: 1,
            next_bo_list_id: 1,
            next_syncobj_handle: 1,
            bos: BTreeMap::new(),
            mmap_lookup: BTreeMap::new(),
            vm: VmTable::new(),
            ctxs: BTreeMap::new(),
            bo_lists: BTreeMap::new(),
            syncobjs: BTreeMap::new(),
        }
    }
}

struct RenderClient {
    dev: Arc<RenderDevice>,
    stat: Stat,
    client_id: u64,
    pd_vram_offset: u64,
    pd_mc_addr: u64,
    inner: Mutex<ClientInner>,
}

impl Drop for RenderClient {
    fn drop(&mut self) {
        // First wait for this client's in-flight GPU fences so no DMA or PT walk
        // can reference its BOs or page tables after teardown.
        let (pt_pages, bos_to_drop) = {
            let mut inner = self.inner.lock();
            let pts = inner.vm.destroy_all();
            let mut bos = Vec::new();
            for (_, bo) in core::mem::take(&mut inner.bos) {
                bos.push(bo);
            }
            inner.mmap_lookup.clear();
            inner.ctxs.clear();
            inner.bo_lists.clear();
            inner.syncobjs.clear();
            (pts, bos)
        };

        {
            let mut st = self.dev.state.lock();
            if !st.wait_client_idle_locked(self.client_id) {
                // Disable DMA before recycling mappings on a wedged queue.
                st.quarantined = true;
                st.quiesce_hw(&self.dev);
            }
            if let Some(vmid) = st.vmids.release_client(self.client_id)
                && st.hw_running
            {
                let pd_reg = if vmid < 8 {
                    0x54f + u64::from(vmid)
                } else {
                    0x50e + u64::from(vmid - 8)
                };
                let _ = st.session.write(pd_reg, 0);
                let _ = st.session.invalidate_mask(1u32 << vmid);
            }
            for pt_off in pt_pages {
                let _ = st.pt_pool.free_pages(pt_off, 1);
            }
            let _ = st.pt_pool.free_pages(self.pd_vram_offset, vm::PD_PAGES);
            st.client_faults.remove(&self.client_id);
        }

        // Release references before reporting final allocation totals.
        drop(bos_to_drop);

        // Decrement active_clients and auto-quiesce hardware if we were the last client.
        let mut st = self.dev.state.lock();
        st.active_clients = st.active_clients.saturating_sub(1);
        if st.active_clients == 0 {
            st.quiesce_hw(&self.dev);
        }
    }
}

fn wait_for_gpu_event(seen_delivery: u32, deadline_ns: Option<u64>) -> FsResult<bool> {
    crate::scheduler::wait_io(|| {
        if ih::delivery_count() != seen_delivery {
            return ControlFlow::Break(Ok(true));
        }
        if crate::scheduler::signal_pending() {
            return ControlFlow::Break(Err(Errno::EINTR));
        }
        let now = crate::time::now_ns();
        if let Some(d) = deadline_ns
            && now >= d
        {
            return ControlFlow::Break(Ok(false));
        }
        let tick = now.saturating_add(1_000_000);
        let next = match deadline_ns {
            Some(d) => d.min(tick),
            None => tick,
        };
        ControlFlow::Continue(Some(next))
    })
}

fn copy_str_to_user(io: &dyn UserIo, ptr: u64, cap: u64, text: &[u8]) -> FsResult<u64> {
    let full = text.len() as u64;
    if ptr != 0 && cap > 0 {
        let n = (cap as usize).min(text.len());
        io.write_user(ptr, &text[..n])?;
    }
    Ok(full)
}

impl RenderClient {
    fn ioctl_version(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_version (64 bytes on x86_64)
        let mut buf = [0u8; 64];
        io.read_user(arg, &mut buf)?;
        let name_len = drm_abi::read_u64(&buf, 16);
        let name_ptr = drm_abi::read_u64(&buf, 24);
        let date_len = drm_abi::read_u64(&buf, 32);
        let date_ptr = drm_abi::read_u64(&buf, 40);
        let desc_len = drm_abi::read_u64(&buf, 48);
        let desc_ptr = drm_abi::read_u64(&buf, 56);

        drm_abi::write_i32(&mut buf, 0, drm_abi::AMDGPU_DRM_MAJOR);
        drm_abi::write_i32(&mut buf, 4, drm_abi::AMDGPU_DRM_MINOR);
        drm_abi::write_i32(&mut buf, 8, drm_abi::AMDGPU_DRM_PATCH);
        drm_abi::write_u64(
            &mut buf,
            16,
            copy_str_to_user(io, name_ptr, name_len, drm_abi::AMDGPU_DRM_NAME)?,
        );
        drm_abi::write_u64(
            &mut buf,
            32,
            copy_str_to_user(io, date_ptr, date_len, drm_abi::AMDGPU_DRM_DATE)?,
        );
        drm_abi::write_u64(
            &mut buf,
            48,
            copy_str_to_user(io, desc_ptr, desc_len, drm_abi::AMDGPU_DRM_DESC)?,
        );
        io.write_user(arg, &buf)?;
        Ok(0)
    }

    fn ioctl_get_cap(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let cap = drm_abi::read_u64(&buf, 0);
        let val = match cap {
            drm_abi::DRM_CAP_PRIME => 0,
            drm_abi::DRM_CAP_SYNCOBJ => 1,
            drm_abi::DRM_CAP_SYNCOBJ_TIMELINE => 0,
            _ => 0,
        };
        drm_abi::write_u64(&mut buf, 8, val);
        io.write_user(arg, &buf)?;
        Ok(0)
    }

    fn ioctl_gem_close(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let (bo, pt_ops) = {
            let mut inner = self.inner.lock();
            let Some(bo) = inner.bos.remove(&handle) else {
                return Err(Errno::EINVAL);
            };
            inner.mmap_lookup.remove(&bo.mmap_offset);
            let ops = inner.vm.unmap_all_for_bo(bo.bo_id);
            (bo, ops)
        };
        if !pt_ops.is_empty() {
            let mut st = self.dev.state.lock();
            let vmid = (1u32..=15).find(|&v| st.vmids.client_for_vmid(v) == Some(self.client_id));
            if let Err(e) = st.apply_pt_ops(
                self.pd_vram_offset,
                self.dev.info.layout.gpu.start,
                vmid,
                &pt_ops,
            ) {
                crate::kerror!("amdgpu: GEM_CLOSE PT unmap failed: {}", e);
                return Err(Errno::EIO);
            }
        }
        drop(bo);
        Ok(0)
    }

    fn ioctl_syncobj_create(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let flags = drm_abi::read_u32(&buf, 4);
        let signaled = (flags & drm_abi::DRM_SYNCOBJ_CREATE_SIGNALED) != 0;
        let handle = {
            let mut inner = self.inner.lock();
            let h = inner.next_syncobj_handle;
            inner.next_syncobj_handle = inner.next_syncobj_handle.wrapping_add(1).max(1);
            inner.syncobjs.insert(h, SyncObjState::new(signaled));
            h
        };
        drm_abi::write_u32(&mut buf, 0, handle);
        io.write_user(arg, &buf)?;
        Ok(0)
    }

    fn ioctl_syncobj_destroy(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let removed = self.inner.lock().syncobjs.remove(&handle);
        if removed.is_none() {
            return Err(Errno::EINVAL);
        }
        Ok(0)
    }

    fn ioctl_syncobj_array_op(&self, arg: u64, io: &dyn UserIo, signal: bool) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let ptr = drm_abi::read_u64(&buf, 0);
        let count = drm_abi::read_u32(&buf, 8) as usize;
        if count == 0 || count > MAX_SYNCOBJ_HANDLES {
            return Err(Errno::EINVAL);
        }
        let mut raw = alloc::vec![0u8; count * 4];
        io.read_user(ptr, &mut raw)?;
        let inner = self.inner.lock();
        let mut objs = Vec::with_capacity(count);
        for i in 0..count {
            let h = drm_abi::read_u32(&raw, i * 4);
            let so = inner.syncobjs.get(&h).ok_or(Errno::ENOENT)?.clone();
            objs.push(so);
        }
        drop(inner);
        for so in objs {
            if signal {
                so.signal_now();
            } else {
                so.reset();
            }
        }
        if signal {
            crate::scheduler::wake_io();
        }
        Ok(0)
    }

    fn ioctl_syncobj_wait(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 40];
        io.read_user(arg, &mut buf)?;
        let handles_ptr = drm_abi::read_u64(&buf, 0);
        let timeout_nsec = drm_abi::read_i64(&buf, 8);
        let count = drm_abi::read_u32(&buf, 16) as usize;
        let flags = drm_abi::read_u32(&buf, 20);
        if count == 0 || count > MAX_SYNCOBJ_HANDLES {
            return Err(Errno::EINVAL);
        }
        let mut raw = alloc::vec![0u8; count * 4];
        io.read_user(handles_ptr, &mut raw)?;
        let objs: Vec<Arc<SyncObjState>> = {
            let inner = self.inner.lock();
            let mut v = Vec::with_capacity(count);
            for i in 0..count {
                let h = drm_abi::read_u32(&raw, i * 4);
                v.push(inner.syncobjs.get(&h).ok_or(Errno::ENOENT)?.clone());
            }
            v
        };
        let wait_all = (flags & drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0;
        let deadline = if timeout_nsec <= 0 {
            Some(0u64)
        } else {
            let now = crate::time::now_ns();
            let capped = now.saturating_add(MAX_WAIT_NS);
            Some((timeout_nsec as u64).min(capped))
        };

        loop {
            let seen = ih::delivery_count();
            self.dev.state.lock().poll_and_retire();
            if wait_all {
                if objs.iter().all(|s| s.is_signaled()) {
                    drm_abi::write_u32(&mut buf, 24, 0);
                    io.write_user(arg, &buf)?;
                    return Ok(0);
                }
            } else if let Some(pos) = objs.iter().position(|s| s.is_signaled()) {
                drm_abi::write_u32(&mut buf, 24, pos as u32);
                io.write_user(arg, &buf)?;
                return Ok(0);
            }
            if timeout_nsec <= 0 {
                return Err(Errno::ETIMEDOUT);
            }
            if !wait_for_gpu_event(seen, deadline)? {
                return Err(Errno::ETIMEDOUT);
            }
        }
    }

    fn ioctl_info(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        let ret_ptr = drm_abi::read_u64(&buf, 0);
        let ret_size = drm_abi::read_u32(&buf, 8) as usize;
        let query = drm_abi::read_u32(&buf, 12);
        let write_out = |data: &[u8]| -> FsResult<u64> {
            let n = ret_size.min(data.len());
            if n > 0 {
                io.write_user(ret_ptr, &data[..n])?;
            }
            Ok(0)
        };

        match query {
            drm_abi::AMDGPU_INFO_ACCEL_WORKING => write_out(&1u32.to_le_bytes()),
            drm_abi::AMDGPU_INFO_HW_IP_INFO => {
                let ip_type = drm_abi::read_u32(&buf, 16);
                let data = match ip_type {
                    drm_abi::AMDGPU_HW_IP_GFX => drm_abi::encode_hw_ip_info(8, 0, 32, 32, 1),
                    drm_abi::AMDGPU_HW_IP_DMA => drm_abi::encode_hw_ip_info(3, 1, 256, 4, 1),
                    _ => drm_abi::encode_hw_ip_info(0, 0, 0, 0, 0),
                };
                write_out(&data)
            }
            drm_abi::AMDGPU_INFO_HW_IP_COUNT => {
                let ip_type = drm_abi::read_u32(&buf, 16);
                let cnt: u32 = match ip_type {
                    drm_abi::AMDGPU_HW_IP_GFX | drm_abi::AMDGPU_HW_IP_DMA => 1,
                    _ => 0,
                };
                write_out(&cnt.to_le_bytes())
            }
            drm_abi::AMDGPU_INFO_TIMESTAMP => {
                // 25 MHz GPU reference counter derived from monotonic ns.
                let ticks = crate::time::now_ns() / 40;
                write_out(&ticks.to_le_bytes())
            }
            drm_abi::AMDGPU_INFO_FW_VERSION => {
                let fw_type = drm_abi::read_u32(&buf, 16);
                let fw = &self.dev.info.fw;
                let (ver, feat) = match fw_type {
                    drm_abi::AMDGPU_INFO_FW_GFX_ME => fw.me,
                    drm_abi::AMDGPU_INFO_FW_GFX_PFP => fw.pfp,
                    drm_abi::AMDGPU_INFO_FW_GFX_CE => fw.ce,
                    drm_abi::AMDGPU_INFO_FW_GFX_RLC => fw.rlc,
                    drm_abi::AMDGPU_INFO_FW_GFX_MEC => fw.mec,
                    drm_abi::AMDGPU_INFO_FW_SDMA => fw.sdma0,
                    drm_abi::AMDGPU_INFO_FW_GMC => fw.mc,
                    drm_abi::AMDGPU_INFO_FW_SMC => fw.smc,
                    _ => (0, 0),
                };
                let mut out = [0u8; 8];
                drm_abi::write_u32(&mut out, 0, ver);
                drm_abi::write_u32(&mut out, 4, feat);
                write_out(&out)
            }
            drm_abi::AMDGPU_INFO_NUM_BYTES_MOVED
            | drm_abi::AMDGPU_INFO_NUM_EVICTIONS
            | drm_abi::AMDGPU_INFO_NUM_VRAM_CPU_PAGE_FAULTS => write_out(&0u64.to_le_bytes()),
            drm_abi::AMDGPU_INFO_VRAM_LOST_COUNTER => {
                let cnt = self
                    .dev
                    .state
                    .lock()
                    .client_faults
                    .get(&self.client_id)
                    .map_or(0, |f| f.guilty_resets);
                write_out(&cnt.to_le_bytes())
            }
            drm_abi::AMDGPU_INFO_VRAM_USAGE => {
                let used = self.dev.memory.lock().vram.total_used();
                write_out(&used.to_le_bytes())
            }
            drm_abi::AMDGPU_INFO_VIS_VRAM_USAGE => {
                let used = self.dev.memory.lock().vram.visible_used();
                write_out(&used.to_le_bytes())
            }
            drm_abi::AMDGPU_INFO_GTT_USAGE => {
                let used = self.dev.memory.lock().gtt_used_bytes;
                write_out(&used.to_le_bytes())
            }
            drm_abi::AMDGPU_INFO_GDS_CONFIG => write_out(&drm_abi::encode_gds_info()),
            drm_abi::AMDGPU_INFO_VRAM_GTT => {
                let st = self.dev.memory.lock();
                let data = drm_abi::encode_vram_gtt(
                    st.vram.total_usable(),
                    st.vram.visible_total(),
                    MAX_GTT_TOTAL_BYTES,
                );
                drop(st);
                write_out(&data)
            }
            drm_abi::AMDGPU_INFO_MEMORY => {
                let st = self.dev.memory.lock();
                let vram = drm_abi::HeapInfo {
                    total: st.vram.total_usable(),
                    usable: st.vram.total_usable(),
                    usage: st.vram.total_used(),
                    max_alloc: st.vram.max_alloc().min(MAX_BO_BYTES),
                };
                let vis = drm_abi::HeapInfo {
                    total: st.vram.visible_total(),
                    usable: st.vram.visible_total(),
                    usage: st.vram.visible_used(),
                    max_alloc: st.vram.visible_max_alloc().min(MAX_BO_BYTES),
                };
                let gtt = drm_abi::HeapInfo {
                    total: MAX_GTT_TOTAL_BYTES,
                    usable: MAX_GTT_TOTAL_BYTES,
                    usage: st.gtt_used_bytes,
                    max_alloc: MAX_GTT_TOTAL_BYTES
                        .saturating_sub(st.gtt_used_bytes)
                        .min(MAX_BO_BYTES),
                };
                drop(st);
                write_out(&drm_abi::encode_memory_info(vram, vis, gtt))
            }
            drm_abi::AMDGPU_INFO_DEV_INFO => {
                let i = &self.dev.info;
                let data = drm_abi::encode_device_info(&drm_abi::DeviceInfoParams {
                    device_id: i.device_id,
                    pci_rev: i.pci_rev,
                    va_offset: vm::VA_MIN,
                    va_max: vm::VA_MAX,
                    max_sclk_khz: i.max_sclk_khz,
                    max_mclk_khz: i.max_mclk_khz,
                    min_sclk_khz: i.min_sclk_khz,
                    min_mclk_khz: i.min_mclk_khz,
                });
                write_out(&data)
            }
            drm_abi::AMDGPU_INFO_READ_MMR_REG => {
                let dword_off = drm_abi::read_u32(&buf, 16);
                let count = drm_abi::read_u32(&buf, 20);
                let instance = drm_abi::read_u32(&buf, 24);
                if !drm_abi::is_allowed_mmr_range(dword_off, count) {
                    return Err(Errno::EINVAL);
                }
                let mut vals = Vec::with_capacity(count as usize);
                {
                    let st = self.dev.state.lock();
                    let indexed = drm_abi::is_indexed_mmr(dword_off) && instance != 0xffff_ffff;
                    if indexed {
                        let se = instance & 0xff;
                        let sh = (instance >> 8) & 0xff;
                        let mut grbm = 1u32 << 30; // INSTANCE_BROADCAST_WRITES
                        if se == 0xff {
                            grbm |= 1 << 31;
                        } else {
                            grbm |= (se & 0xff) << 16;
                        }
                        if sh == 0xff {
                            grbm |= 1 << 29;
                        } else {
                            grbm |= (sh & 0xff) << 8;
                        }
                        st.session.write(0xc200, grbm).map_err(|_| Errno::EIO)?;
                    }
                    let read_res = (0..count).try_for_each(|i| {
                        let v = st
                            .session
                            .read(u64::from(dword_off + i))
                            .map_err(|_| Errno::EIO)?;
                        vals.push(v);
                        Ok(())
                    });
                    if indexed {
                        let _ = st.session.write(0xc200, 0xe000_0000);
                    }
                    read_res?;
                }
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                write_out(&out)
            }
            drm_abi::AMDGPU_INFO_MAX_IBS => {
                let mut arr = [0u32; drm_abi::AMDGPU_HW_IP_NUM];
                arr[drm_abi::AMDGPU_HW_IP_GFX as usize] = MAX_CS_IBS as u32;
                arr[drm_abi::AMDGPU_HW_IP_DMA as usize] = MAX_CS_IBS as u32;
                let mut out = [0u8; drm_abi::AMDGPU_HW_IP_NUM * 4];
                for (idx, v) in arr.iter().enumerate() {
                    drm_abi::write_u32(&mut out, idx * 4, *v);
                }
                write_out(&out)
            }
            _ => Err(Errno::EINVAL),
        }
    }

    fn ioctl_gem_create(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        let req_size = drm_abi::read_u64(&buf, 0);
        let req_align = drm_abi::read_u64(&buf, 8);
        let domains = drm_abi::read_u64(&buf, 16);
        let flags = drm_abi::read_u64(&buf, 24);

        if req_size == 0 || req_size > MAX_BO_BYTES {
            return Err(Errno::EINVAL);
        }
        if (flags & drm_abi::AMDGPU_GEM_CREATE_ENCRYPTED) != 0 {
            return Err(Errno::EOPNOTSUPP);
        }
        if (domains
            & (drm_abi::AMDGPU_GEM_DOMAIN_GDS
                | drm_abi::AMDGPU_GEM_DOMAIN_GWS
                | drm_abi::AMDGPU_GEM_DOMAIN_OA))
            != 0
        {
            return Err(Errno::EOPNOTSUPP);
        }
        let size = req_size
            .checked_next_multiple_of(vm::PAGE_SIZE)
            .ok_or(Errno::EINVAL)?;
        if size > MAX_BO_BYTES {
            return Err(Errno::EINVAL);
        }
        let align = if req_align == 0 {
            vm::PAGE_SIZE
        } else if req_align.is_power_of_two() && req_align <= (2 << 20) {
            req_align.max(vm::PAGE_SIZE)
        } else {
            return Err(Errno::EINVAL);
        };

        let want_vram = (domains & drm_abi::AMDGPU_GEM_DOMAIN_VRAM) != 0;
        let want_gtt =
            (domains & (drm_abi::AMDGPU_GEM_DOMAIN_GTT | drm_abi::AMDGPU_GEM_DOMAIN_CPU)) != 0;
        if !want_vram && !want_gtt {
            return Err(Errno::EINVAL);
        }
        let cpu_required = (flags & drm_abi::AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED) != 0;
        let no_cpu = (flags & drm_abi::AMDGPU_GEM_CREATE_NO_CPU_ACCESS) != 0;

        // Try VRAM when requested (fallback to GTT if caller allowed both and visible VRAM is full).
        let (memory, actual_domain) = if want_vram {
            let vram_alloc = {
                let mut st = self.dev.state.lock();
                st.poll_and_retire();
                let need_visible = cpu_required || !no_cpu;
                let a = self.dev.memory.lock().vram.alloc(size, align, need_visible);
                if let Some(alloc) = a {
                    // Always zero VRAM BOs via SDMA0 CONSTANT_FILL to prevent cross-user data leaks.
                    let mc_addr = self.dev.info.layout.gpu.start + alloc.offset;
                    if let Some(mut sdma) = st.sdma.take() {
                        let res = sdma.zero_vram(&st.session, mc_addr, size);
                        st.sdma = Some(sdma);
                        if let Err(e) = res {
                            let _ = self.dev.memory.lock().vram.free(alloc);
                            crate::kerror!("amdgpu: VRAM BO zeroing failed: {}", e);
                            return Err(Errno::EIO);
                        }
                    }
                }
                a
            };
            if let Some(alloc) = vram_alloc {
                (
                    BoMemory::Vram {
                        alloc,
                        dev: self.dev.clone(),
                    },
                    drm_abi::AMDGPU_GEM_DOMAIN_VRAM,
                )
            } else if want_gtt {
                (self.alloc_gtt_memory(size)?, drm_abi::AMDGPU_GEM_DOMAIN_GTT)
            } else {
                return Err(Errno::ENOMEM);
            }
        } else {
            (self.alloc_gtt_memory(size)?, drm_abi::AMDGPU_GEM_DOMAIN_GTT)
        };

        let (bo_id, mmap_offset) = {
            let mut st = self.dev.state.lock();
            let id = st.next_bo_id;
            st.next_bo_id += 1;
            let pages = size / vm::PAGE_SIZE;
            let off = st.next_mmap_page * vm::PAGE_SIZE;
            st.next_mmap_page = st
                .next_mmap_page
                .checked_add(pages + 1)
                .ok_or(Errno::ENOMEM)?;
            (id, off)
        };

        let bo = Arc::new(BoBacking {
            bo_id,
            size,
            domains: actual_domain,
            flags,
            mmap_offset,
            memory,
            metadata: Mutex::new(BoMetadata::default()),
            last_gfx_seq: AtomicU64::new(0),
            last_sdma_seq: AtomicU64::new(0),
        });

        let handle = {
            let mut inner = self.inner.lock();
            let h = inner.next_gem_handle;
            inner.next_gem_handle = inner.next_gem_handle.wrapping_add(1).max(1);
            inner.mmap_lookup.insert(mmap_offset, bo.clone());
            inner.bos.insert(h, bo);
            h
        };

        drm_abi::write_u32(&mut buf, 0, handle);
        drm_abi::write_u32(&mut buf, 4, 0);
        io.write_user(arg, &buf[..8])?;
        Ok(0)
    }

    fn alloc_gtt_memory(&self, size: u64) -> FsResult<BoMemory> {
        {
            let mut st = self.dev.memory.lock();
            if st.gtt_used_bytes.saturating_add(size) > MAX_GTT_TOTAL_BYTES {
                return Err(Errno::ENOMEM);
            }
            st.gtt_used_bytes += size;
        }
        let pages = (size / vm::PAGE_SIZE) as usize;
        let mut frames = Vec::new();
        if frames.try_reserve_exact(pages).is_err() {
            let mut st = self.dev.memory.lock();
            st.gtt_used_bytes = st.gtt_used_bytes.saturating_sub(size);
            return Err(Errno::ENOMEM);
        }
        for _ in 0..pages {
            let Some(frame) = frame::alloc_frame_zeroed() else {
                for f in frames {
                    frame::free_frame(f);
                }
                let mut st = self.dev.memory.lock();
                st.gtt_used_bytes = st.gtt_used_bytes.saturating_sub(size);
                return Err(Errno::ENOMEM);
            };
            frames.push(frame);
        }
        let mapping = match iommu::map_dma_scatter(
            self.dev.info.pci_addr,
            &frames,
            DmaConstraints::below(1 << 39),
            DmaAccess::READ_WRITE,
        ) {
            Ok(Some(m)) => m,
            _ => {
                for f in frames {
                    frame::free_frame(f);
                }
                let mut st = self.dev.memory.lock();
                st.gtt_used_bytes = st.gtt_used_bytes.saturating_sub(size);
                return Err(Errno::ENOMEM);
            }
        };
        Ok(BoMemory::Gtt {
            frames,
            mapping: Some(mapping),
            size,
            dev: self.dev.clone(),
        })
    }

    fn ioctl_gem_mmap(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let bo = self
            .inner
            .lock()
            .bos
            .get(&handle)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        if let BoMemory::Vram { alloc, .. } = &bo.memory
            && alloc.pool != VramPool::Visible
        {
            return Err(Errno::EPERM);
        }
        drm_abi::write_u64(&mut buf, 0, bo.mmap_offset);
        io.write_user(arg, &buf)?;
        Ok(0)
    }

    fn ioctl_gem_va(&self, arg: u64, io: &dyn UserIo, extended: bool) -> FsResult<u64> {
        let mut buf = [0u8; 64];
        io.read_user(arg, &mut buf[..if extended { 64 } else { 40 }])?;
        // Page-table updates are synchronous. Never silently discard timeline fences.
        if buf[40..].iter().any(|&byte| byte != 0) {
            return Err(Errno::EOPNOTSUPP);
        }
        let handle = drm_abi::read_u32(&buf, 0);
        let op = drm_abi::read_u32(&buf, 8);
        let flags = drm_abi::read_u32(&buf, 12);
        let va_address = drm_abi::read_u64(&buf, 16);
        let offset_in_bo = drm_abi::read_u64(&buf, 24);
        let map_size = drm_abi::read_u64(&buf, 32);

        if (flags & drm_abi::AMDGPU_VM_PAGE_PRT) != 0 {
            return Err(Errno::EOPNOTSUPP);
        }

        let perms = VmPerms {
            read: (flags & drm_abi::AMDGPU_VM_PAGE_READABLE) != 0,
            write: (flags & drm_abi::AMDGPU_VM_PAGE_WRITEABLE) != 0,
            exec: (flags & drm_abi::AMDGPU_VM_PAGE_EXECUTABLE) != 0,
        };

        let mut inner = self.inner.lock();
        let mut st = self.dev.state.lock();
        st.poll_and_retire();
        let vmid = (1u32..=15).find(|&v| st.vmids.client_for_vmid(v) == Some(self.client_id));

        let pt_ops = match op {
            drm_abi::AMDGPU_VA_OP_MAP | drm_abi::AMDGPU_VA_OP_REPLACE => {
                let bo = inner.bos.get(&handle).ok_or(Errno::ENOENT)?.clone();
                if !offset_in_bo.is_multiple_of(vm::PAGE_SIZE)
                    || offset_in_bo
                        .checked_add(map_size)
                        .is_none_or(|end| end > bo.size)
                {
                    return Err(Errno::EINVAL);
                }
                let mapping = VmMapping {
                    va_start: va_address,
                    size: map_size,
                    bo_id: bo.bo_id,
                    bo_offset: offset_in_bo,
                    backing: bo.backing(),
                    perms,
                };
                let res = if op == drm_abi::AMDGPU_VA_OP_MAP {
                    inner.vm.map(mapping, &mut st.pt_pool)
                } else {
                    inner
                        .vm
                        .replace(mapping, &mut st.pt_pool)
                        .map(|(ops, _)| ops)
                };
                res.map_err(|_| Errno::EINVAL)?
            }
            drm_abi::AMDGPU_VA_OP_UNMAP => {
                let bo_id = inner.bos.get(&handle).ok_or(Errno::ENOENT)?.bo_id;
                inner
                    .vm
                    .unmap(bo_id, va_address, map_size)
                    .map_err(|_| Errno::EINVAL)?
                    .0
            }
            drm_abi::AMDGPU_VA_OP_CLEAR => {
                inner
                    .vm
                    .clear(va_address, map_size)
                    .map_err(|_| Errno::EINVAL)?
                    .0
            }
            _ => return Err(Errno::EINVAL),
        };

        st.apply_pt_ops(
            self.pd_vram_offset,
            self.dev.info.layout.gpu.start,
            vmid,
            &pt_ops,
        )
        .map_err(|e| {
            crate::kerror!("amdgpu: GEM_VA PT apply failed: {}", e);
            Errno::EIO
        })?;
        Ok(0)
    }

    fn ioctl_gem_metadata(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_amdgpu_gem_metadata (288 bytes: handle@0, op@4, flags@8, tiling_info@16, data_size@24, data[64]@28)
        let mut buf = [0u8; 288];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let op = drm_abi::read_u32(&buf, 4);
        let bo = self
            .inner
            .lock()
            .bos
            .get(&handle)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        let mut meta = bo.metadata.lock();
        match op {
            drm_abi::AMDGPU_GEM_METADATA_OP_SET_METADATA => {
                let size_bytes = drm_abi::read_u32(&buf, 24);
                if size_bytes > 256 {
                    return Err(Errno::EINVAL);
                }
                meta.flags = drm_abi::read_u64(&buf, 8);
                meta.tiling_info = drm_abi::read_u64(&buf, 16);
                meta.data_size_bytes = size_bytes;
                for i in 0..64 {
                    meta.data[i] = drm_abi::read_u32(&buf, 28 + i * 4);
                }
                Ok(0)
            }
            drm_abi::AMDGPU_GEM_METADATA_OP_GET_METADATA => {
                drm_abi::write_u64(&mut buf, 8, meta.flags);
                drm_abi::write_u64(&mut buf, 16, meta.tiling_info);
                drm_abi::write_u32(&mut buf, 24, meta.data_size_bytes);
                for i in 0..64 {
                    drm_abi::write_u32(&mut buf, 28 + i * 4, meta.data[i]);
                }
                io.write_user(arg, &buf)?;
                Ok(0)
            }
            _ => Err(Errno::EINVAL),
        }
    }

    fn ioctl_gem_op(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let op = drm_abi::read_u32(&buf, 4);
        let value = drm_abi::read_u64(&buf, 8);
        let bo = self
            .inner
            .lock()
            .bos
            .get(&handle)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        match op {
            drm_abi::AMDGPU_GEM_OP_GET_GEM_CREATE_INFO => {
                let mut info = [0u8; 32];
                drm_abi::write_u64(&mut info, 0, bo.size);
                drm_abi::write_u64(&mut info, 8, vm::PAGE_SIZE);
                drm_abi::write_u64(&mut info, 16, bo.domains);
                drm_abi::write_u64(&mut info, 24, bo.flags);
                io.write_user(value, &info)?;
                Ok(0)
            }
            drm_abi::AMDGPU_GEM_OP_SET_PLACEMENT => Ok(0),
            _ => Err(Errno::EINVAL),
        }
    }

    fn ioctl_gem_wait_idle(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let timeout_ns = drm_abi::read_u64(&buf, 8);
        let bo = self
            .inner
            .lock()
            .bos
            .get(&handle)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        let deadline = Some(timeout_ns.min(crate::time::now_ns().saturating_add(MAX_WAIT_NS)));

        loop {
            let seen = ih::delivery_count();
            let busy = {
                let mut st = self.dev.state.lock();
                st.poll_and_retire();
                bo.last_gfx_seq.load(Ordering::Acquire) > st.gfx_completed_u64
                    || bo.last_sdma_seq.load(Ordering::Acquire) > st.sdma_completed_u64
            };
            if !busy {
                drm_abi::write_u32(&mut buf, 0, 0);
                drm_abi::write_u32(&mut buf, 4, 0);
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
            if timeout_ns == 0 {
                drm_abi::write_u32(&mut buf, 0, 1);
                drm_abi::write_u32(&mut buf, 4, 0);
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
            if !wait_for_gpu_event(seen, deadline)? {
                drm_abi::write_u32(&mut buf, 0, 1);
                drm_abi::write_u32(&mut buf, 4, 0);
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
        }
    }

    fn ioctl_ctx(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let op = drm_abi::read_u32(&buf, 0);
        let ctx_id = drm_abi::read_u32(&buf, 8);
        match op {
            drm_abi::AMDGPU_CTX_OP_ALLOC_CTX => {
                let id = {
                    let mut inner = self.inner.lock();
                    let id = inner.next_ctx_id;
                    inner.next_ctx_id = inner.next_ctx_id.wrapping_add(1).max(1);
                    inner.ctxs.insert(id, CtxState::new());
                    id
                };
                buf.fill(0);
                drm_abi::write_u32(&mut buf, 0, id);
                io.write_user(arg, &buf)?;
                Ok(0)
            }
            drm_abi::AMDGPU_CTX_OP_FREE_CTX => {
                self.inner.lock().ctxs.remove(&ctx_id);
                buf.fill(0);
                io.write_user(arg, &buf)?;
                Ok(0)
            }
            drm_abi::AMDGPU_CTX_OP_QUERY_STATE => {
                let (guilty, resets) = {
                    let mut st = self.dev.state.lock();
                    st.poll_and_retire();
                    st.client_faults
                        .get(&self.client_id)
                        .map_or((false, 0), |f| (f.guilty, f.guilty_resets))
                };
                buf.fill(0);
                let status = if guilty {
                    drm_abi::AMDGPU_CTX_GUILTY_RESET
                } else {
                    drm_abi::AMDGPU_CTX_NO_RESET
                };
                drm_abi::write_u64(&mut buf, 0, u64::from(status));
                drm_abi::write_u32(&mut buf, 8, resets);
                io.write_user(arg, &buf)?;
                Ok(0)
            }
            drm_abi::AMDGPU_CTX_OP_QUERY_STATE2 => {
                let guilty = {
                    let mut st = self.dev.state.lock();
                    st.poll_and_retire();
                    st.client_faults
                        .get(&self.client_id)
                        .is_some_and(|f| f.guilty)
                };
                buf.fill(0);
                let flags = if guilty {
                    drm_abi::AMDGPU_CTX_QUERY2_FLAGS_RESET | drm_abi::AMDGPU_CTX_QUERY2_FLAGS_GUILTY
                } else {
                    0
                };
                drm_abi::write_u64(&mut buf, 0, flags);
                io.write_user(arg, &buf)?;
                Ok(0)
            }
            _ => Err(Errno::EINVAL),
        }
    }

    fn read_bo_list_entries(
        io: &dyn UserIo,
        bo_number: u32,
        bo_info_size: u32,
        bo_info_ptr: u64,
    ) -> FsResult<Vec<u32>> {
        let count = bo_number as usize;
        if count > MAX_BO_LIST_ENTRIES {
            return Err(Errno::EINVAL);
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let stride = (bo_info_size as usize).max(8);
        if stride > 64 {
            return Err(Errno::EINVAL);
        }
        let mut raw = alloc::vec![0u8; count * stride];
        io.read_user(bo_info_ptr, &mut raw)?;
        let mut handles = Vec::with_capacity(count);
        for i in 0..count {
            handles.push(drm_abi::read_u32(&raw, i * stride));
        }
        Ok(handles)
    }

    fn ioctl_bo_list(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let op = drm_abi::read_u32(&buf, 0);
        let list_handle = drm_abi::read_u32(&buf, 4);
        let bo_number = drm_abi::read_u32(&buf, 8);
        let bo_info_size = drm_abi::read_u32(&buf, 12);
        let bo_info_ptr = drm_abi::read_u64(&buf, 16);

        match op {
            drm_abi::AMDGPU_BO_LIST_OP_CREATE => {
                let handles = Self::read_bo_list_entries(io, bo_number, bo_info_size, bo_info_ptr)?;
                let mut inner = self.inner.lock();
                for &h in &handles {
                    if !inner.bos.contains_key(&h) {
                        return Err(Errno::ENOENT);
                    }
                }
                let id = inner.next_bo_list_id;
                inner.next_bo_list_id = inner.next_bo_list_id.wrapping_add(1).max(1);
                inner.bo_lists.insert(id, handles);
                buf.fill(0);
                drm_abi::write_u32(&mut buf, 0, id);
                io.write_user(arg, &buf[..8])?;
                Ok(0)
            }
            drm_abi::AMDGPU_BO_LIST_OP_DESTROY => {
                self.inner.lock().bo_lists.remove(&list_handle);
                buf.fill(0);
                io.write_user(arg, &buf[..8])?;
                Ok(0)
            }
            drm_abi::AMDGPU_BO_LIST_OP_UPDATE => {
                let handles = Self::read_bo_list_entries(io, bo_number, bo_info_size, bo_info_ptr)?;
                let mut inner = self.inner.lock();
                for &h in &handles {
                    if !inner.bos.contains_key(&h) {
                        return Err(Errno::ENOENT);
                    }
                }
                let entry = inner.bo_lists.get_mut(&list_handle).ok_or(Errno::ENOENT)?;
                *entry = handles;
                buf.fill(0);
                drm_abi::write_u32(&mut buf, 0, list_handle);
                io.write_user(arg, &buf[..8])?;
                Ok(0)
            }
            _ => Err(Errno::EINVAL),
        }
    }

    fn ioctl_cs(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let ctx_id = drm_abi::read_u32(&buf, 0);
        let bo_list_handle = drm_abi::read_u32(&buf, 4);
        let num_chunks = drm_abi::read_u32(&buf, 8) as usize;
        let chunks_ptr = drm_abi::read_u64(&buf, 16);

        if num_chunks == 0 || num_chunks > MAX_CS_CHUNKS {
            return Err(Errno::EINVAL);
        }

        // Read array of user pointers to drm_amdgpu_cs_chunk.
        let mut ptr_raw = alloc::vec![0u8; num_chunks * 8];
        io.read_user(chunks_ptr, &mut ptr_raw)?;

        struct IbSpec {
            ip_type: u32,
            va_start: u64,
            ib_bytes: u32,
            flags: u32,
        }

        let mut ibs: Vec<IbSpec> = Vec::new();
        let mut user_fence_spec: Option<(u32, u32)> = None;
        let mut syncobj_in_handles: Vec<u32> = Vec::new();
        let mut syncobj_out_handles: Vec<u32> = Vec::new();
        let mut dependencies = Vec::new();
        let mut inline_bo_handles: Option<Vec<u32>> = None;

        for i in 0..num_chunks {
            let chunk_ptr = drm_abi::read_u64(&ptr_raw, i * 8);
            let mut ch = [0u8; 16];
            io.read_user(chunk_ptr, &mut ch)?;
            let chunk_id = drm_abi::read_u32(&ch, 0);
            let length_dw = drm_abi::read_u32(&ch, 4) as usize;
            let chunk_data = drm_abi::read_u64(&ch, 8);

            match chunk_id {
                drm_abi::AMDGPU_CHUNK_ID_IB => {
                    if ibs.len() >= MAX_CS_IBS || length_dw < 8 {
                        return Err(Errno::EINVAL);
                    }
                    let mut ib_raw = [0u8; 32];
                    io.read_user(chunk_data, &mut ib_raw)?;
                    let drm_abi::IbChunk {
                        flags,
                        va_start,
                        ib_bytes,
                        ip_type,
                        ip_instance,
                        ring,
                    } = drm_abi::IbChunk::decode(&ib_raw);
                    if ip_instance != 0
                        || ring != 0
                        || (flags & drm_abi::AMDGPU_IB_FLAGS_SECURE) != 0
                    {
                        return Err(Errno::EINVAL);
                    }
                    if ip_type != drm_abi::AMDGPU_HW_IP_GFX && ip_type != drm_abi::AMDGPU_HW_IP_DMA
                    {
                        return Err(Errno::EINVAL);
                    }
                    if ib_bytes == 0 || !ib_bytes.is_multiple_of(4) {
                        return Err(Errno::EINVAL);
                    }
                    ibs.push(IbSpec {
                        ip_type,
                        va_start,
                        ib_bytes,
                        flags,
                    });
                }
                drm_abi::AMDGPU_CHUNK_ID_FENCE => {
                    if length_dw < 2 {
                        return Err(Errno::EINVAL);
                    }
                    let mut f_raw = [0u8; 8];
                    io.read_user(chunk_data, &mut f_raw)?;
                    user_fence_spec =
                        Some((drm_abi::read_u32(&f_raw, 0), drm_abi::read_u32(&f_raw, 4)));
                }
                drm_abi::AMDGPU_CHUNK_ID_SYNCOBJ_IN | drm_abi::AMDGPU_CHUNK_ID_SYNCOBJ_OUT => {
                    let count = length_dw;
                    if count > MAX_SYNCOBJ_HANDLES {
                        return Err(Errno::EINVAL);
                    }
                    let mut raw = alloc::vec![0u8; count * 4];
                    io.read_user(chunk_data, &mut raw)?;
                    let dst = if chunk_id == drm_abi::AMDGPU_CHUNK_ID_SYNCOBJ_IN {
                        &mut syncobj_in_handles
                    } else {
                        &mut syncobj_out_handles
                    };
                    for j in 0..count {
                        dst.push(drm_abi::read_u32(&raw, j * 4));
                    }
                }
                drm_abi::AMDGPU_CHUNK_ID_BO_HANDLES => {
                    let mut bl = [0u8; 24];
                    io.read_user(chunk_data, &mut bl)?;
                    let bo_number = drm_abi::read_u32(&bl, 8);
                    let bo_info_size = drm_abi::read_u32(&bl, 12);
                    let bo_info_ptr = drm_abi::read_u64(&bl, 16);
                    inline_bo_handles = Some(Self::read_bo_list_entries(
                        io,
                        bo_number,
                        bo_info_size,
                        bo_info_ptr,
                    )?);
                }
                drm_abi::AMDGPU_CHUNK_ID_DEPENDENCIES
                | drm_abi::AMDGPU_CHUNK_ID_SCHEDULED_DEPENDENCIES => {
                    // GFX and SDMA execute independently. A completed dependency
                    // also satisfies the weaker scheduled-fence contract.
                    if !length_dw.is_multiple_of(6)
                        || length_dw / 6 > MAX_WAIT_FENCES - dependencies.len()
                    {
                        return Err(Errno::EINVAL);
                    }
                    let mut raw = alloc::vec![0; length_dw * 4];
                    io.read_user(chunk_data, &mut raw)?;
                    for dep in raw.chunks_exact(24) {
                        if drm_abi::read_u32(dep, 4) != 0 || drm_abi::read_u32(dep, 8) != 0 {
                            return Err(Errno::EINVAL);
                        }
                        dependencies.push(self.resolve_fence(
                            drm_abi::read_u32(dep, 12),
                            drm_abi::read_u32(dep, 0),
                            drm_abi::read_u64(dep, 16),
                        )?);
                    }
                }
                _ => return Err(Errno::EINVAL),
            }
        }

        if ibs.is_empty() {
            return Err(Errno::EINVAL);
        }
        let target_ip = ibs[0].ip_type;
        if ibs.iter().any(|ib| ib.ip_type != target_ip) {
            return Err(Errno::EINVAL);
        }

        // Wait for any input syncobjs before enqueueing.
        if !syncobj_in_handles.is_empty() || !dependencies.is_empty() {
            let in_objs: Vec<Arc<SyncObjState>> = {
                let inner = self.inner.lock();
                let mut v = Vec::with_capacity(syncobj_in_handles.len());
                for &h in &syncobj_in_handles {
                    v.push(inner.syncobjs.get(&h).ok_or(Errno::ENOENT)?.clone());
                }
                v
            };
            let deadline = Some(crate::time::now_ns().saturating_add(MAX_WAIT_NS));
            loop {
                let seen = ih::delivery_count();
                let ready = {
                    let mut st = self.dev.state.lock();
                    st.poll_and_retire();
                    dependencies
                        .iter()
                        .all(|&(ip, seq)| Self::is_ring_fence_done(&st, ip, seq))
                };
                if ready && in_objs.iter().all(|s| s.is_signaled()) {
                    break;
                }
                if !wait_for_gpu_event(seen, deadline)? {
                    return Err(Errno::ETIMEDOUT);
                }
            }
        }

        // Validate client context, BOs, IB GPUVA mappings, user fence, and output syncobjs.
        let (vm_gen, ctx_seq, retained_bos, user_fence, syncobj_out) = {
            let mut inner = self.inner.lock();
            if !inner.ctxs.contains_key(&ctx_id) {
                return Err(Errno::EINVAL);
            }
            // Validate every IB GPUVA range is mapped in this client's VM (note: we still allow
            // fault tests to submit an IB whose *contents* reference an unmapped GPUVA, while
            // ensuring the IB itself is within [VA_MIN..VA_MAX) and mapped).
            for ib in &ibs {
                if !inner
                    .vm
                    .is_range_mapped(ib.va_start, u64::from(ib.ib_bytes))
                {
                    return Err(Errno::EINVAL);
                }
            }

            let mut retained: Vec<Arc<BoBacking>> = Vec::new();
            let bo_handles: Vec<u32> = if let Some(h) = inline_bo_handles {
                h
            } else if bo_list_handle != 0 {
                inner
                    .bo_lists
                    .get(&bo_list_handle)
                    .ok_or(Errno::ENOENT)?
                    .clone()
            } else {
                // Retain all currently owned BOs if no explicit BO list was provided.
                inner.bos.keys().copied().collect()
            };
            for h in bo_handles {
                let bo = inner.bos.get(&h).ok_or(Errno::ENOENT)?.clone();
                retained.push(bo);
            }

            let mut out_syncs = Vec::with_capacity(syncobj_out_handles.len());
            for &h in &syncobj_out_handles {
                out_syncs.push(inner.syncobjs.get(&h).ok_or(Errno::ENOENT)?.clone());
            }

            let ctx = inner.ctxs.get_mut(&ctx_id).unwrap();
            let cseq = if target_ip == drm_abi::AMDGPU_HW_IP_GFX {
                let s = ctx.next_gfx_seq;
                ctx.next_gfx_seq += 1;
                s
            } else {
                let s = ctx.next_sdma_seq;
                ctx.next_sdma_seq += 1;
                s
            };

            let uf = if let Some((fh, foff)) = user_fence_spec {
                let fbo = inner.bos.get(&fh).ok_or(Errno::ENOENT)?.clone();
                let off_bytes = u64::from(foff);
                if !off_bytes.is_multiple_of(8) || !matches!(fbo.memory, BoMemory::Gtt { .. }) {
                    return Err(Errno::EINVAL);
                }
                if off_bytes.checked_add(8).is_none_or(|e| e > fbo.size) {
                    return Err(Errno::EINVAL);
                }
                retained.push(fbo.clone());
                Some(UserFenceTarget {
                    bo: fbo,
                    offset: off_bytes,
                    value: cseq,
                })
            } else {
                None
            };

            (inner.vm.generation(), cseq, retained, uf, out_syncs)
        };

        // Enqueue onto hardware ring under RenderState lock.
        let ring_seq = {
            let mut st = self.dev.state.lock();
            st.poll_and_retire();
            if st.quarantined {
                return Err(Errno::EIO);
            }
            if st
                .client_faults
                .get(&self.client_id)
                .is_some_and(|f| f.guilty)
            {
                return Err(Errno::EIO);
            }
            let bind = st.vmids.acquire(self.client_id, self.pd_mc_addr, vm_gen);
            if target_ip == drm_abi::AMDGPU_HW_IP_GFX {
                let mut cmd = pm4::CommandBuf::new();
                cmd.emit_hdp_flush().map_err(|_| Errno::EIO)?;
                if bind.needs_flush {
                    cmd.emit_vm_flush(bind.vmid, self.pd_mc_addr)
                        .map_err(|_| Errno::EIO)?;
                }
                cmd.emit_context_control().map_err(|_| Errno::EIO)?;
                for ib in &ibs {
                    let ce = (ib.flags & drm_abi::AMDGPU_IB_FLAG_CE) != 0;
                    cmd.emit_ib(ib.va_start, ib.ib_bytes / 4, bind.vmid, ce)
                        .map_err(|_| Errno::EINVAL)?;
                }
                let mut gfx = st.gfx.take().ok_or(Errno::EIO)?;
                let seq_res = gfx.enqueue(&st.session, &mut cmd, true);
                st.gfx = Some(gfx);
                let seq = seq_res.map_err(|e| {
                    crate::kerror!("amdgpu: GFX0 CS enqueue failed: {}", e);
                    Errno::EIO
                })?;
                for bo in &retained_bos {
                    bo.last_gfx_seq.store(seq, Ordering::Release);
                }
                for so in &syncobj_out {
                    so.arm_gfx(seq);
                }
                st.in_flight_gfx.push(PendingFence {
                    ring_seq: seq,
                    client_id: self.client_id,
                    user_fence,
                    syncobj_out,
                    _retained_bos: retained_bos,
                });
                seq
            } else {
                let pairs: Vec<(u64, u32)> = ibs
                    .iter()
                    .map(|ib| (ib.va_start, ib.ib_bytes / 4))
                    .collect();
                let mut sdma = st.sdma.take().ok_or(Errno::EIO)?;
                let seq_res =
                    sdma.enqueue_ibs(&st.session, bind.vmid, self.pd_mc_addr, true, &pairs);
                st.sdma = Some(sdma);
                let seq = seq_res.map_err(|e| {
                    crate::kerror!("amdgpu: SDMA0 CS enqueue failed: {}", e);
                    Errno::EINVAL
                })?;
                for bo in &retained_bos {
                    bo.last_sdma_seq.store(seq, Ordering::Release);
                }
                for so in &syncobj_out {
                    so.arm_sdma(seq);
                }
                st.in_flight_sdma.push(PendingFence {
                    ring_seq: seq,
                    client_id: self.client_id,
                    user_fence,
                    syncobj_out,
                    _retained_bos: retained_bos,
                });
                seq
            }
        };

        // Record ctx_seq -> ring_seq mapping for WAIT_CS / WAIT_FENCES / FENCE_TO_HANDLE.
        {
            let mut inner = self.inner.lock();
            if let Some(ctx) = inner.ctxs.get_mut(&ctx_id) {
                let map = if target_ip == drm_abi::AMDGPU_HW_IP_GFX {
                    &mut ctx.gfx_fences
                } else {
                    &mut ctx.sdma_fences
                };
                map.insert(ctx_seq, ring_seq);
                while map.len() > 256 {
                    if let Some(&oldest) = map.keys().next() {
                        map.remove(&oldest);
                    }
                }
            }
        }

        buf.fill(0);
        drm_abi::write_u64(&mut buf, 0, ctx_seq);
        io.write_user(arg, &buf[..8])?;
        Ok(0)
    }

    fn resolve_fence(&self, ctx_id: u32, ip_type: u32, ctx_seq: u64) -> FsResult<(u32, u64)> {
        let inner = self.inner.lock();
        let ctx = inner.ctxs.get(&ctx_id).ok_or(Errno::ENOENT)?;
        let map = match ip_type {
            drm_abi::AMDGPU_HW_IP_GFX => &ctx.gfx_fences,
            drm_abi::AMDGPU_HW_IP_DMA => &ctx.sdma_fences,
            _ => return Err(Errno::EINVAL),
        };
        let ring_seq = match map.get(&ctx_seq) {
            Some(&seq) => seq,
            None if ctx_seq == 0
                || map
                    .first_key_value()
                    .is_some_and(|(&first, _)| ctx_seq < first) =>
            {
                0
            }
            None => return Err(Errno::EINVAL),
        };
        Ok((ip_type, ring_seq))
    }

    fn is_ring_fence_done(st: &RenderState, ip_type: u32, ring_seq: u64) -> bool {
        if ring_seq == 0 {
            return true;
        }
        match ip_type {
            drm_abi::AMDGPU_HW_IP_GFX => st.gfx_completed_u64 >= ring_seq,
            drm_abi::AMDGPU_HW_IP_DMA => st.sdma_completed_u64 >= ring_seq,
            _ => true,
        }
    }

    fn ioctl_wait_cs(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u64(&buf, 0);
        let timeout = drm_abi::read_u64(&buf, 8);
        let ip_type = drm_abi::read_u32(&buf, 16);
        let ctx_id = drm_abi::read_u32(&buf, 28);
        let (ip, ring_seq) = self.resolve_fence(ctx_id, ip_type, handle)?;

        let deadline = Some(timeout.min(crate::time::now_ns().saturating_add(MAX_WAIT_NS)));

        loop {
            let seen = ih::delivery_count();
            let done = {
                let mut st = self.dev.state.lock();
                st.poll_and_retire();
                Self::is_ring_fence_done(&st, ip, ring_seq)
            };
            if done {
                buf.fill(0);
                drm_abi::write_u64(&mut buf, 0, 0); // status = 0 (idle)
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
            if timeout == 0 {
                buf.fill(0);
                drm_abi::write_u64(&mut buf, 0, 1); // status = 1 (busy)
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
            if !wait_for_gpu_event(seen, deadline)? {
                buf.fill(0);
                drm_abi::write_u64(&mut buf, 0, 1); // status = 1 (busy/timed out)
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
        }
    }

    fn ioctl_wait_fences(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let fences_ptr = drm_abi::read_u64(&buf, 0);
        let fence_count = drm_abi::read_u32(&buf, 8) as usize;
        let wait_all = drm_abi::read_u32(&buf, 12) != 0;
        let timeout_ns = drm_abi::read_u64(&buf, 16);
        if fence_count == 0 || fence_count > MAX_WAIT_FENCES {
            return Err(Errno::EINVAL);
        }
        // struct drm_amdgpu_fence (24 bytes): ctx_id@0, ip_type@4, ip_instance@8, ring@12, seq_no@16
        let mut raw = alloc::vec![0u8; fence_count * 24];
        io.read_user(fences_ptr, &mut raw)?;
        let mut resolved = Vec::with_capacity(fence_count);
        for i in 0..fence_count {
            let base = i * 24;
            let ctx_id = drm_abi::read_u32(&raw, base);
            let ip_type = drm_abi::read_u32(&raw, base + 4);
            let seq_no = drm_abi::read_u64(&raw, base + 16);
            resolved.push(self.resolve_fence(ctx_id, ip_type, seq_no)?);
        }
        let deadline = Some(timeout_ns.min(crate::time::now_ns().saturating_add(MAX_WAIT_NS)));
        loop {
            let seen = ih::delivery_count();
            let hit = {
                let mut st = self.dev.state.lock();
                st.poll_and_retire();
                if wait_all {
                    if resolved
                        .iter()
                        .all(|&(ip, seq)| Self::is_ring_fence_done(&st, ip, seq))
                    {
                        Some(0u32)
                    } else {
                        None
                    }
                } else {
                    resolved
                        .iter()
                        .position(|&(ip, seq)| Self::is_ring_fence_done(&st, ip, seq))
                        .map(|p| p as u32)
                }
            };
            if let Some(first) = hit {
                buf.fill(0);
                drm_abi::write_u32(&mut buf, 0, 1); // status = 1 (signaled)
                drm_abi::write_u32(&mut buf, 4, first);
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
            if timeout_ns == 0 || !wait_for_gpu_event(seen, deadline)? {
                buf.fill(0);
                drm_abi::write_u32(&mut buf, 0, 0); // status = 0 (not signaled)
                io.write_user(arg, &buf[..8])?;
                return Ok(0);
            }
        }
    }

    fn ioctl_vm(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let op = drm_abi::read_u32(&buf, 0);
        match op {
            drm_abi::AMDGPU_VM_OP_RESERVE_VMID | drm_abi::AMDGPU_VM_OP_UNRESERVE_VMID => Ok(0),
            _ => Err(Errno::EINVAL),
        }
    }

    fn ioctl_fence_to_handle(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        let ctx_id = drm_abi::read_u32(&buf, 0);
        let ip_type = drm_abi::read_u32(&buf, 4);
        let seq_no = drm_abi::read_u64(&buf, 16);
        let what = drm_abi::read_u32(&buf, 24);
        if what != drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ {
            return Err(Errno::EOPNOTSUPP);
        }
        let (ip, ring_seq) = self.resolve_fence(ctx_id, ip_type, seq_no)?;
        let done = {
            let mut st = self.dev.state.lock();
            st.poll_and_retire();
            Self::is_ring_fence_done(&st, ip, ring_seq)
        };
        let so = SyncObjState::new(done);
        if !done {
            let mut st = self.dev.state.lock();
            if ip == drm_abi::AMDGPU_HW_IP_GFX {
                so.arm_gfx(ring_seq);
                if let Some(f) = st.in_flight_gfx.iter_mut().find(|f| f.ring_seq == ring_seq) {
                    f.syncobj_out.push(so.clone());
                } else {
                    so.signal_now();
                }
            } else {
                so.arm_sdma(ring_seq);
                if let Some(f) = st
                    .in_flight_sdma
                    .iter_mut()
                    .find(|f| f.ring_seq == ring_seq)
                {
                    f.syncobj_out.push(so.clone());
                } else {
                    so.signal_now();
                }
            }
        }
        let handle = {
            let mut inner = self.inner.lock();
            let h = inner.next_syncobj_handle;
            inner.next_syncobj_handle = inner.next_syncobj_handle.wrapping_add(1).max(1);
            inner.syncobjs.insert(h, so);
            h
        };
        drm_abi::write_u32(&mut buf, 0, handle);
        io.write_user(arg, &buf[..4])?;
        Ok(0)
    }
}

impl Inode for RenderClient {
    fn stat(&self) -> Stat {
        self.stat
    }

    fn kind(&self) -> InodeKind {
        InodeKind::CharDevice
    }

    fn ioctl_user(&self, request: u64, arg: u64, io: &dyn UserIo) -> FsResult<Option<u64>> {
        let res = match request {
            drm_abi::DRM_IOCTL_VERSION => self.ioctl_version(arg, io),
            drm_abi::DRM_IOCTL_GET_CAP => self.ioctl_get_cap(arg, io),
            drm_abi::DRM_IOCTL_GEM_CLOSE => self.ioctl_gem_close(arg, io),
            drm_abi::DRM_IOCTL_SYNCOBJ_CREATE => self.ioctl_syncobj_create(arg, io),
            drm_abi::DRM_IOCTL_SYNCOBJ_DESTROY => self.ioctl_syncobj_destroy(arg, io),
            drm_abi::DRM_IOCTL_SYNCOBJ_WAIT => self.ioctl_syncobj_wait(arg, io),
            drm_abi::DRM_IOCTL_SYNCOBJ_RESET => self.ioctl_syncobj_array_op(arg, io, false),
            drm_abi::DRM_IOCTL_SYNCOBJ_SIGNAL => self.ioctl_syncobj_array_op(arg, io, true),
            drm_abi::DRM_IOCTL_AMDGPU_INFO => self.ioctl_info(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_GEM_CREATE => self.ioctl_gem_create(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_GEM_MMAP => self.ioctl_gem_mmap(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_GEM_VA | drm_abi::DRM_IOCTL_AMDGPU_GEM_VA_WR => {
                self.ioctl_gem_va(arg, io, false)
            }
            drm_abi::DRM_IOCTL_AMDGPU_GEM_VA_EXT | drm_abi::DRM_IOCTL_AMDGPU_GEM_VA_EXT_WR => {
                self.ioctl_gem_va(arg, io, true)
            }
            drm_abi::DRM_IOCTL_AMDGPU_GEM_METADATA => self.ioctl_gem_metadata(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_GEM_OP => self.ioctl_gem_op(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE => self.ioctl_gem_wait_idle(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_CTX => self.ioctl_ctx(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_BO_LIST => self.ioctl_bo_list(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_CS => self.ioctl_cs(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_WAIT_CS => self.ioctl_wait_cs(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_WAIT_FENCES => self.ioctl_wait_fences(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_VM => self.ioctl_vm(arg, io),
            drm_abi::DRM_IOCTL_AMDGPU_FENCE_TO_HANDLE => self.ioctl_fence_to_handle(arg, io),
            _ => Err(Errno::ENOTTY),
        };
        res.map(Some)
    }

    fn mmap(&self, offset: u64, length: u64) -> FsResult<DeviceMapping> {
        if length == 0
            || !offset.is_multiple_of(vm::PAGE_SIZE)
            || !length.is_multiple_of(vm::PAGE_SIZE)
        {
            return Err(Errno::EINVAL);
        }
        let bo = self
            .inner
            .lock()
            .mmap_lookup
            .get(&offset)
            .cloned()
            .ok_or(Errno::EINVAL)?;
        if length > bo.size {
            return Err(Errno::EINVAL);
        }
        let owner: Arc<dyn Send + Sync> = bo.clone();
        match &bo.memory {
            BoMemory::Vram { alloc, .. } => {
                if alloc.pool != VramPool::Visible {
                    return Err(Errno::EPERM);
                }
                let phys = self
                    .dev
                    .info
                    .bar0_phys
                    .checked_add(alloc.offset)
                    .ok_or(Errno::EINVAL)?;
                Ok(DeviceMapping {
                    physical: phys,
                    frames: None,
                    write_combining: true,
                    uncacheable: false,
                    dontfork: true,
                    owner: Some(owner),
                })
            }
            BoMemory::Gtt { frames, .. } => {
                let pages = (length / vm::PAGE_SIZE) as usize;
                let mut frame_addrs = Vec::new();
                frame_addrs
                    .try_reserve_exact(pages)
                    .map_err(|_| Errno::ENOMEM)?;
                for f in frames.iter().take(pages) {
                    frame_addrs.push(f.0);
                }
                Ok(DeviceMapping {
                    physical: frame_addrs[0],
                    frames: Some(frame_addrs),
                    write_combining: false,
                    uncacheable: false,
                    dontfork: true,
                    owner: Some(owner),
                })
            }
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(super) fn register(
    device: &PciDevice,
    layout: inventory::Layout,
    atom: AtomBios,
    fw: FwVersions,
) -> Res<()> {
    let bar0_phys = inventory_profile(device)?;
    let session = gart::prepare(device, &layout, Mode::Render)?;
    let total_vram = layout.gpu.end - layout.gpu.start;
    let driver_start = layout.driver.start;
    let vram = VramAllocator::new(total_vram, driver_start)?;
    let max_sclk_khz = {
        let v = u64::from(atom.firmware_info.default_sclk_10khz) * 10;
        if v == 0 { 1_244_000 } else { v }
    };
    let max_mclk_khz = {
        let v = u64::from(atom.firmware_info.default_mclk_10khz) * 10;
        if v == 0 { 1_750_000 } else { v }
    };
    let dev = Arc::new(RenderDevice {
        info: StaticInfo {
            pci_addr: device.address,
            device_id: u32::from(device.device_id),
            pci_rev: u32::from(device.revision),
            bar0_phys,
            layout,
            fw,
            max_sclk_khz,
            max_mclk_khz,
            min_sclk_khz: 300_000,
            min_mclk_khz: 300_000,
        },
        memory: Mutex::new(BoAccounting {
            vram,
            gtt_used_bytes: 0,
        }),
        state: Mutex::new(RenderState {
            session,
            active_clients: 0,
            hw_running: false,
            quarantined: false,
            gfx: None,
            sdma: None,
            ih: None,
            pt_pool: PtPool::new(),
            vmids: VmidAllocator::new(),
            next_client_id: 1,
            next_bo_id: 1,
            next_mmap_page: 1,
            sdma_completed_u64: 0,
            gfx_completed_u64: 0,
            in_flight_gfx: Vec::new(),
            in_flight_sdma: Vec::new(),
            client_faults: BTreeMap::new(),
            total_faults: 0,
        }),
    });
    *RENDER_DEV.lock() = Some(dev);
    crate::kinfo!(
        "amdgpu: {} DRM renderD128 registered (quiescent bm=0)",
        device.address
    );
    Ok(())
}

pub fn available() -> bool {
    RENDER_DEV.lock().is_some()
}

pub fn pci_address() -> Option<Address> {
    RENDER_DEV.lock().as_ref().map(|d| d.info.pci_addr)
}

pub fn open(stat: Stat) -> FsResult<Arc<dyn Inode>> {
    let dev = RENDER_DEV.lock().clone().ok_or(Errno::ENODEV)?;
    dev.open_client(stat)
}
