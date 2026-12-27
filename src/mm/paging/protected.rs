//! A single boot-time device aperture. Installation precedes user address spaces.
//! Lock order: KERNEL_MAP_LOCK, then WINDOW. Never allocate heap memory under either.
use super::*;
use core::ops::Range;
use core::sync::atomic::AtomicUsize;

static WINDOW: IrqSpinMutex<Option<Range<u64>>> = IrqSpinMutex::new(None);
pub(super) static ROOTS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn conflicts(va: VirtAddr, pa: Option<u64>) -> bool {
    WINDOW.lock().as_ref().is_some_and(|r| {
        r.contains(&va.0.wrapping_sub(KERNEL_VIRT_BASE))
            || pa.is_some_and(|p| r.contains(&(p & ADDRESS_MASK)))
    })
}

#[must_use]
pub struct ReadOnlyMmio {
    start: u64,
    // Previous translations normalized to 4 KiB leaves. Splits remain on release.
    saved: Vec<Option<PageFlags>>,
}

impl ReadOnlyMmio {
    pub fn base(&self) -> VirtAddr {
        phys_to_virt(PhysAddr(self.start))
    }
}

/// # Safety
/// The caller must exclusively own a page-aligned device BAR with no active
/// accessors. The mapping must outlive all register accesses.
pub unsafe fn map_read_only_mmio(base: PhysAddr, len: u64) -> Result<ReadOnlyMmio, &'static str> {
    let pages = mapping_model::mmio_pages(base.0, len, layout::DIRECT_MAP_LIMIT)?;
    if pages.start != base.0 || len != pages.end - pages.start || pages.start == 0 {
        return Err("expected whole device pages");
    }
    let map = frame::memory_map();
    if map.regions[..map.count].iter().any(|r| {
        use crate::boot::PhysicalMemoryKind::{Mmio, Reserved};
        r.start < pages.end && pages.start < r.end() && !matches!(r.kind, Mmio | Reserved)
    }) {
        return Err("device aperture overlaps system memory");
    }
    install(pages, PageFlags::MMIO_READ_ONLY)
}

// Scan kernel leaves, including huge mappings. Only the matching direct-map
// translation may already exist. Caller holds KERNEL_MAP_LOCK.
fn alias(table: PhysFrame, shift: u32, prefix: u64, pages: &Range<u64>) -> bool {
    for i in 0..512 {
        let entry = unsafe { (*table_ptr(table)).0[i] };
        if entry & PRESENT == 0 {
            continue;
        }
        let va = prefix | ((i as u64) << shift);
        if shift == 12 || entry & HUGE != 0 {
            let size = 1u64 << shift;
            let pa = entry & ADDRESS_MASK & !(size - 1);
            if pa < pages.end && pages.start < pa + size && va != KERNEL_VIRT_BASE + pa {
                return true;
            }
        } else if alias(PhysFrame(entry & ADDRESS_MASK), shift - 9, va, pages) {
            return true;
        }
    }
    false
}

fn previous(pa: u64, target: PageFlags) -> Result<Option<PageFlags>, &'static str> {
    let (entries, n) = walk_entries(page_table_frame(), phys_to_virt(PhysAddr(pa)));
    let leaf = entries[n - 1];
    if leaf & PRESENT == 0 {
        return Ok(None);
    }
    let mask = match n {
        2 => PHYS_MASK_1G,
        3 => PHYS_MASK_2M,
        4 => PHYS_MASK_4K,
        _ => return Err("unexpected direct-map leaf"),
    };
    let flags = if n == 4 {
        leaf & !ADDRESS_MASK
    } else {
        inherited_leaf_flags(leaf, true)
    };
    if (leaf ^ pa) & mask != 0 || (flags ^ target.0) & (PCD | PWT | PAT_4K) != 0 {
        return Err("incompatible direct-map translation");
    }
    Ok(Some(PageFlags(flags)))
}

fn install(pages: Range<u64>, target: PageFlags) -> Result<ReadOnlyMmio, &'static str> {
    if !LOWER_HALF_DROPPED.load(Ordering::Acquire) {
        return Err("identity map still active");
    }
    let cr0: u64;
    unsafe {
        core::arch::asm!("mov {}, cr0", out(reg) cr0, options(nostack, preserves_flags));
    }
    if cr0 & (1 << 16) == 0 {
        return Err("supervisor write protection disabled");
    }
    let mut saved = Vec::new();
    saved
        .try_reserve_exact(((pages.end - pages.start) / PAGE_SIZE) as usize)
        .map_err(|_| "cannot allocate MMIO undo log")?;
    let result = {
        let _lock = KERNEL_MAP_LOCK.lock();
        if ROOTS.load(Ordering::Acquire) != 0 || WINDOW.lock().is_some() {
            return Err("protected MMIO requires exclusive early boot access");
        }
        if alias(page_table_frame(), 39, 0xffff_0000_0000_0000, &pages) {
            return Err("device aperture already aliased");
        }
        let result = pages
            .clone()
            .step_by(PAGE_SIZE as usize)
            .try_for_each(|pa| {
                let old = previous(pa, target)?;
                let phys = PhysAddr(pa);
                unsafe { map_page_locked(phys_to_virt(phys), phys, target, Overwrite::Replace) }
                    .0?;
                saved.push(old);
                Ok(())
            });
        if result.is_err() {
            restore(pages.start, &saved);
        } else {
            *WINDOW.lock() = Some(pages.clone());
        }
        result
    };
    // Splitting a huge leaf can change translations even on allocation failure.
    perform_kernel_flush(KernelTlbFlush::All);
    result?;
    Ok(ReadOnlyMmio {
        start: pages.start,
        saved,
    })
}

// Existing 4 KiB slots cannot disappear while the window is held. Restoration
// needs no frame allocations, including for pages originally covered by huge leaves.
fn restore(start: u64, saved: &[Option<PageFlags>]) {
    for (i, old) in saved.iter().enumerate() {
        let phys = PhysAddr(start + i as u64 * PAGE_SIZE);
        let va = phys_to_virt(phys);
        unsafe {
            match old {
                Some(flags) => map_page_locked(va, phys, *flags, Overwrite::Replace)
                    .0
                    .unwrap(),
                None => {
                    unmap_kernel_leaf_locked(va).unwrap();
                }
            }
        }
    }
}

impl Drop for ReadOnlyMmio {
    fn drop(&mut self) {
        {
            let _lock = KERNEL_MAP_LOCK.lock();
            restore(self.start, &self.saved);
            *WINDOW.lock() = None;
        }
        perform_kernel_flush(KernelTlbFlush::All);
    }
}

#[cfg(feature = "boot-test")]
pub(crate) mod test {
    use super::*;

    core::arch::global_asm!(
        ".text",
        ".global saeos_wp_store",
        "saeos_wp_store:",
        "mov byte ptr [rdi], 42",
        "xor eax, eax",
        "ret",
        ".global saeos_wp_recover",
        "saeos_wp_recover:",
        "mov eax, 1",
        "ret",
    );
    unsafe extern "sysv64" {
        fn saeos_wp_store(address: u64) -> u64;
        fn saeos_wp_recover();
    }
    static SCRATCH: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn fixup(ip: u64, address: u64) -> Option<u64> {
        (ip == saeos_wp_store as *const () as u64
            && address != 0
            && SCRATCH.load(Ordering::Acquire) == address)
            .then_some(saeos_wp_recover as *const () as u64)
    }

    pub(crate) fn run() {
        // Keep test RAM write-back throughout. Never point the store at device memory.
        let order = frame::AllocationOrder(2);
        let block = frame::alloc_contiguous(order, None).unwrap();
        let pa = PhysAddr(block.0);
        let va = phys_to_virt(pa);
        let second = VirtAddr(va.0 + PAGE_SIZE);
        let third = PhysAddr(pa.0 + 2 * PAGE_SIZE);
        let pages = pa.0..third.0;
        let read_only = PageFlags::READ_ONLY;
        let ptr = va.0 as *mut u8;
        unsafe { ptr.write_volatile(17) };
        // An alias elsewhere in the kernel must prevent installation.
        remap_page(second, pa, PageFlags::WRITABLE).unwrap();
        assert!(install(pa.0..pa.0 + PAGE_SIZE, read_only).is_err());
        // An incompatible second translation forces rollback of the first.
        remap_page(second, third, PageFlags::WRITABLE).unwrap();
        assert!(install(pages.clone(), read_only).is_err());
        assert!(previous(pa.0, read_only).unwrap().unwrap().is_writable());
        remap_page(second, PhysAddr(pa.0 + PAGE_SIZE), PageFlags::WRITABLE).unwrap();
        let window = install(pages, read_only).unwrap();
        assert_eq!(window.base().0, va.0);
        assert!(remap_page(va, third, PageFlags::WRITABLE).is_err());
        assert!(remap_page(phys_to_virt(third), pa, PageFlags::WRITABLE).is_err());
        assert!(unmap_page(va).is_err());
        let space = AddressSpace::new().unwrap();
        assert!(
            space
                .map(VirtAddr(0x400000), block, PageFlags::USER_READ_WRITE)
                .is_err()
        );
        drop(space);
        SCRATCH.store(va.0, Ordering::Release);
        assert_eq!(unsafe { saeos_wp_store(va.0) }, 1);
        SCRATCH.store(0, Ordering::Release);
        assert_eq!(unsafe { ptr.read_volatile() }, 17);
        drop(window);
        unsafe { ptr.write_volatile(42) };
        assert_eq!(unsafe { ptr.read_volatile() }, 42);
        frame::release_contiguous(block, order);
        crate::kinfo!("boot-test: MMIO write protection, aliases and rollback passed");
    }
}
