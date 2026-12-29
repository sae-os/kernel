#![cfg(kani)]

extern crate alloc;

#[path = "../../src/drivers/gpu/amdgpu/vram.rs"]
mod vram;

#[path = "../../src/drivers/gpu/amdgpu/vm.rs"]
mod vm;

use vm::{
    MAX_GPU_MC_ADDR, MAX_IOMMU_IOVA, MAX_VRAM_OFFSET, PAGE_SIZE as VM_PAGE_SIZE, PTE_EXECUTABLE,
    PTE_READABLE, PTE_SNOOPED, PTE_SYSTEM, PTE_VALID, PTE_WRITEABLE, VA_MAX, VA_MIN, VmTable,
    VmidAllocator, encode_gtt_pte, encode_pde, encode_vram_pte,
};
use vram::{
    KERNEL_RESERVED_END, KERNEL_RESERVED_START, PAGE_SIZE, PT_POOL_END, PT_POOL_START, PtPool,
    VISIBLE_START, VramAlloc, VramAllocator, VramPool,
};

#[kani::proof]
fn vram_safe_user_range_excludes_all_reservations() {
    let total_vram: u64 = 8 << 30;
    let driver_start: u64 = kani::any();
    if let Ok(alloc) = VramAllocator::new(total_vram, driver_start) {
        assert!(driver_start > KERNEL_RESERVED_END);
        assert!(driver_start <= total_vram);
        assert_eq!(driver_start % PAGE_SIZE, 0);

        let offset: u64 = kani::any();
        let size: u64 = kani::any();
        let pool = if kani::any() {
            VramPool::Visible
        } else {
            VramPool::Invisible
        };
        let req = VramAlloc { offset, size, pool };
        if alloc.is_safe_user_range(req) {
            let end = offset.checked_add(size).unwrap();
            assert!(size > 0);
            // Disjoint from VBIOS shadow [0 .. 64 KiB)
            assert!(offset >= VISIBLE_START);
            // Disjoint from PT pool + kernel GART/ring/SMU/scratch [228 .. 256 MiB)
            assert!(end <= PT_POOL_START || offset >= KERNEL_RESERVED_END);
            // Disjoint from AtomBIOS driver/firmware reservation [driver_start .. 8 GiB)
            assert!(end <= driver_start);
            match pool {
                VramPool::Visible => assert!(end <= PT_POOL_START),
                VramPool::Invisible => assert!(offset >= KERNEL_RESERVED_END),
            }
        }
    }
}

#[kani::proof]
#[kani::unwind(3)]
fn vram_allocator_alloc_is_aligned_safe_and_reclaimable() {
    let mut alloc = VramAllocator::new(8 << 30, 0x1_ffff_0000).unwrap();
    let pages: u8 = kani::any();
    let align_shift: u8 = kani::any();
    let cpu_accessible: bool = kani::any();
    kani::assume(align_shift <= 21);

    let size = u64::from(pages) * PAGE_SIZE;
    let align = 1u64 << align_shift;

    if let Some(r) = alloc.alloc(size, align, cpu_accessible) {
        assert!(alloc.is_safe_user_range(r));
        assert_eq!(r.size, size);
        assert_eq!(r.offset % align.max(PAGE_SIZE), 0);
        if cpu_accessible {
            assert_eq!(r.pool, VramPool::Visible);
        }
        assert_eq!(alloc.total_used(), size);
        assert!(alloc.free(r).is_ok());
        assert_eq!(alloc.total_used(), 0);
        assert_eq!(alloc.visible_used(), 0);
    }
}

#[kani::proof]
#[kani::unwind(3)]
fn pt_pool_stays_inside_kernel_only_window_and_reclaims() {
    let mut pt = PtPool::new();
    let pages: usize = kani::any();
    kani::assume(pages <= 16);

    if let Some(off) = pt.alloc_pages(pages) {
        let len = (pages as u64) * PAGE_SIZE;
        assert!(off >= PT_POOL_START);
        assert!(off + len <= PT_POOL_END);
        assert!(off + len <= KERNEL_RESERVED_START);
        assert_eq!(PtPool::bar_window_offset(off), Some(off - PT_POOL_START));
        assert_eq!(pt.used_bytes(), len);
        assert!(pt.free_pages(off, pages).is_ok());
        assert_eq!(pt.used_bytes(), 0);
    }

    let probe: u64 = kani::any();
    match PtPool::bar_window_offset(probe) {
        Some(rel) => {
            assert!(probe >= PT_POOL_START && probe < PT_POOL_END);
            assert_eq!(rel, probe - PT_POOL_START);
        }
        None => {
            assert!(probe < PT_POOL_START || probe >= PT_POOL_END);
        }
    }
}

#[kani::proof]
fn pde_and_pte_encoding_enforces_alignment_and_address_limits() {
    let addr: u64 = kani::any();
    let read: bool = kani::any();
    let write: bool = kani::any();
    let exec: bool = kani::any();

    match encode_pde(addr) {
        Ok(pde) => {
            assert_eq!(addr & (VM_PAGE_SIZE - 1), 0);
            assert!(addr < MAX_GPU_MC_ADDR);
            assert_eq!(pde & PTE_VALID, PTE_VALID);
            assert_eq!(pde & !(VM_PAGE_SIZE - 1), addr);
        }
        Err(_) => {
            assert!((addr & (VM_PAGE_SIZE - 1) != 0) || addr >= MAX_GPU_MC_ADDR);
        }
    }

    match encode_vram_pte(addr, read, write, exec) {
        Ok(pte) => {
            assert_eq!(addr & (VM_PAGE_SIZE - 1), 0);
            assert!(addr < MAX_VRAM_OFFSET);
            assert_eq!(pte & PTE_VALID, PTE_VALID);
            assert_eq!(pte & (PTE_SYSTEM | PTE_SNOOPED), 0);
            assert_eq!((pte & PTE_READABLE) != 0, read);
            assert_eq!((pte & PTE_WRITEABLE) != 0, write);
            assert_eq!((pte & PTE_EXECUTABLE) != 0, exec);
            assert_eq!(pte & !(VM_PAGE_SIZE - 1), addr);
        }
        Err(_) => {
            assert!((addr & (VM_PAGE_SIZE - 1) != 0) || addr >= MAX_VRAM_OFFSET);
        }
    }

    match encode_gtt_pte(addr, read, write, exec) {
        Ok(pte) => {
            assert_eq!(addr & (VM_PAGE_SIZE - 1), 0);
            assert!(addr < MAX_IOMMU_IOVA);
            assert_eq!(
                pte & (PTE_VALID | PTE_SYSTEM | PTE_SNOOPED),
                PTE_VALID | PTE_SYSTEM | PTE_SNOOPED
            );
            assert_eq!((pte & PTE_READABLE) != 0, read);
            assert_eq!((pte & PTE_WRITEABLE) != 0, write);
            assert_eq!((pte & PTE_EXECUTABLE) != 0, exec);
            assert_eq!(pte & !(VM_PAGE_SIZE - 1), addr);
        }
        Err(_) => {
            assert!((addr & (VM_PAGE_SIZE - 1) != 0) || addr >= MAX_IOMMU_IOVA);
        }
    }
}

#[kani::proof]
fn va_range_validation_and_vmid_isolation() {
    let va_start: u64 = kani::any();
    let size: u64 = kani::any();
    match VmTable::validate_va_range(va_start, size) {
        Ok(va_end) => {
            assert!(size > 0);
            assert_eq!(va_start % VM_PAGE_SIZE, 0);
            assert_eq!(size % VM_PAGE_SIZE, 0);
            assert_eq!(va_start.checked_add(size), Some(va_end));
            assert!(va_start >= VA_MIN && va_end <= VA_MAX);
        }
        Err(_) => {
            let invalid = size == 0
                || va_start % VM_PAGE_SIZE != 0
                || size % VM_PAGE_SIZE != 0
                || va_start
                    .checked_add(size)
                    .is_none_or(|e| va_start < VA_MIN || e > VA_MAX);
            assert!(invalid);
        }
    }

    let mut alloc = VmidAllocator::new();
    let c1: u64 = kani::any();
    let c2: u64 = kani::any();
    kani::assume(c1 != c2);
    let b1 = alloc.acquire(c1, 0xf4_0e40_0000, 1);
    let b2 = alloc.acquire(c2, 0xf4_0e40_8000, 1);
    assert!((1..=15).contains(&b1.vmid));
    assert!((1..=15).contains(&b2.vmid));
    assert_ne!(b1.vmid, b2.vmid);
    assert!(b1.needs_flush && b2.needs_flush);
    assert_eq!(alloc.client_for_vmid(0), None);
    assert_eq!(alloc.client_for_vmid(b1.vmid), Some(c1));
    assert_eq!(alloc.client_for_vmid(b2.vmid), Some(c2));
    let b1_same = alloc.acquire(c1, 0xf4_0e40_0000, 1);
    assert_eq!(b1_same.vmid, b1.vmid);
    assert!(!b1_same.needs_flush);
    let b1_bumped = alloc.acquire(c1, 0xf4_0e40_0000, 2);
    assert_eq!(b1_bumped.vmid, b1.vmid);
    assert!(b1_bumped.needs_flush);
}
