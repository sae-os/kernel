//! One boot-time device claim with up to two disjoint apertures. Installation precedes user address spaces.
//! Lock order: KERNEL_MAP_LOCK, then WINDOW. Never allocate heap memory under either.
use super::*;
use core::ops::Range;
use core::sync::atomic::AtomicUsize;

static WINDOW: IrqSpinMutex<[Option<Range<u64>>; 2]> = IrqSpinMutex::new([None, None]);
pub(super) static ROOTS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn conflicts(va: VirtAddr, pa: Option<u64>) -> bool {
    WINDOW.lock().iter().flatten().any(|r| {
        r.contains(&va.0.wrapping_sub(KERNEL_VIRT_BASE))
            || pa.is_some_and(|p| r.contains(&(p & ADDRESS_MASK)))
    })
}

struct MmioWindow {
    start: u64,
    len: u64,
    // Previous translations normalized to 4 KiB leaves. Splits remain on release.
    saved: Vec<Option<PageFlags>>,
}

impl MmioWindow {
    fn base(&self) -> VirtAddr {
        phys_to_virt(PhysAddr(self.start))
    }

    fn read32(&self, offset: u64) -> Option<u32> {
        if offset & 3 != 0 || offset.checked_add(4)? > self.len {
            return None;
        }
        // SAFETY: the window exclusively owns `[start, start + len)` for its lifetime.
        Some(unsafe { core::ptr::read_volatile((self.base().0 + offset) as *const u32) })
    }
}

impl Drop for MmioWindow {
    fn drop(&mut self) {
        {
            let _lock = KERNEL_MAP_LOCK.lock();
            restore(self.start, &self.saved);
            let mut slots = WINDOW.lock();
            let slot = slots
                .iter_mut()
                .find(|r| r.as_ref().is_some_and(|span| span.start == self.start))
                .expect("lost protected window");
            *slot = None;
        }
        perform_kernel_flush(KernelTlbFlush::All);
    }
}

#[must_use]
pub struct ReadOnlyMmio(MmioWindow);

impl ReadOnlyMmio {
    pub fn base(&self) -> VirtAddr {
        self.0.base()
    }

    pub fn len(&self) -> u64 {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    pub fn read32(&self, offset: u64) -> Option<u32> {
        self.0.read32(offset)
    }
}

#[must_use]
pub struct ReadWriteMmio(MmioWindow);

impl ReadWriteMmio {
    pub fn base(&self) -> VirtAddr {
        self.0.base()
    }

    pub fn len(&self) -> u64 {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    pub fn read32(&self, offset: u64) -> Option<u32> {
        self.0.read32(offset)
    }

    pub fn write32(&self, offset: u64, value: u32) -> bool {
        if offset & 3 != 0 || offset.checked_add(4).is_none_or(|end| end > self.0.len) {
            return false;
        }
        // SAFETY: `ReadWriteMmio` maps `[start, start + len)` writable and uncacheable.
        unsafe {
            core::ptr::write_volatile((self.base().0 + offset) as *mut u32, value);
        }
        true
    }
}

fn validate_mmio_span(base: PhysAddr, len: u64) -> Result<Range<u64>, &'static str> {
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
    Ok(pages)
}

/// # Safety
/// The caller must exclusively own a page-aligned device BAR with no active
/// accessors. The mapping must outlive all register accesses.
pub unsafe fn map_read_only_mmio(base: PhysAddr, len: u64) -> Result<ReadOnlyMmio, &'static str> {
    let pages = validate_mmio_span(base, len)?;
    install(pages, PageFlags::MMIO_READ_ONLY).map(ReadOnlyMmio)
}

/// # Safety
/// The caller must exclusively own a page-aligned device BAR with no active
/// accessors and ensure writes target only reviewed registers. The mapping
/// must outlive all register accesses.
pub unsafe fn map_read_write_mmio(base: PhysAddr, len: u64) -> Result<ReadWriteMmio, &'static str> {
    let pages = validate_mmio_span(base, len)?;
    install(pages, PageFlags::MMIO).map(ReadWriteMmio)
}

/// Atomically protect a register BAR and a bounded slice of device memory.
/// Dropping either guard keeps the other protected.
///
/// # Safety
/// Both ranges must be exclusively owned, page-aligned device memory with
/// no live accessors. The caller must enforce device-specific write ordering.
pub unsafe fn map_mmio_pair(
    registers: PhysAddr,
    register_bytes: u64,
    memory: PhysAddr,
    memory_bytes: u64,
) -> Result<(ReadWriteMmio, ReadWriteMmio), &'static str> {
    let [regs, data] = install_set(
        [
            validate_mmio_span(registers, register_bytes)?,
            validate_mmio_span(memory, memory_bytes)?,
        ],
        PageFlags::MMIO,
    )?;
    Ok((ReadWriteMmio(regs), ReadWriteMmio(data)))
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

fn install(pages: Range<u64>, target: PageFlags) -> Result<MmioWindow, &'static str> {
    let [window] = install_set([pages], target)?;
    Ok(window)
}

fn install_set<const N: usize>(
    ranges: [Range<u64>; N],
    target: PageFlags,
) -> Result<[MmioWindow; N], &'static str> {
    if !(1..=2).contains(&N)
        || (N == 2 && ranges[0].start < ranges[1].end && ranges[1].start < ranges[0].end)
    {
        return Err("invalid or overlapping MMIO windows");
    }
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
    // Allocate every undo log before taking the map lock. No Drop guard
    // exists until the entire transaction has committed.
    let mut logs: [Vec<Option<PageFlags>>; N] = core::array::from_fn(|_| Vec::new());
    for (pages, log) in ranges.iter().zip(&mut logs) {
        log.try_reserve_exact(((pages.end - pages.start) / PAGE_SIZE) as usize)
            .map_err(|_| "cannot allocate MMIO undo log")?;
    }
    let result = {
        let _lock = KERNEL_MAP_LOCK.lock();
        if ROOTS.load(Ordering::Acquire) != 0 || WINDOW.lock().iter().any(Option::is_some) {
            return Err("protected MMIO requires exclusive early boot access");
        }
        if ranges
            .iter()
            .any(|pages| alias(page_table_frame(), 39, 0xffff_0000_0000_0000, pages))
        {
            return Err("device aperture already aliased");
        }
        let result = ranges.iter().zip(&mut logs).try_for_each(|(pages, saved)| {
            for pa in pages.clone().step_by(PAGE_SIZE as usize) {
                let old = previous(pa, target)?;
                let phys = PhysAddr(pa);
                unsafe { map_page_locked(phys_to_virt(phys), phys, target, Overwrite::Replace) }
                    .0?;
                saved.push(old);
            }
            Ok::<(), &'static str>(())
        });
        if result.is_err() {
            for (pages, log) in ranges.iter().zip(&logs).rev() {
                restore(pages.start, log);
            }
        } else {
            for (slot, pages) in WINDOW.lock().iter_mut().zip(&ranges) {
                *slot = Some(pages.clone());
            }
        }
        result
    };
    // Splitting a huge leaf can change translations even on allocation failure.
    perform_kernel_flush(KernelTlbFlush::All);
    result?;
    let mut logs = logs.into_iter();
    Ok(ranges.map(|pages| MmioWindow {
        start: pages.start,
        len: pages.end - pages.start,
        saved: logs.next().unwrap(),
    }))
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
        let pair = [pa.0..pa.0 + PAGE_SIZE, pa.0 + PAGE_SIZE..third.0];
        assert!(install_set(pair.clone(), read_only).is_err());
        assert!(previous(pa.0, read_only).unwrap().unwrap().is_writable());
        remap_page(second, PhysAddr(pa.0 + PAGE_SIZE), PageFlags::WRITABLE).unwrap();
        assert!(install_set([pages.clone(), pair[1].clone()], read_only).is_err());
        let space = AddressSpace::new().unwrap();
        assert!(install_set(pair.clone(), read_only).is_err());
        drop(space);
        let [a, b] = install_set(pair, read_only).unwrap();
        assert!(unmap_page(va).is_err());
        assert!(unmap_page(second).is_err());
        drop(a);
        assert!(previous(pa.0, read_only).unwrap().unwrap().is_writable());
        assert!(install(pa.0..pa.0 + PAGE_SIZE, read_only).is_err());
        assert!(remap_page(va, PhysAddr(pa.0 + PAGE_SIZE), PageFlags::WRITABLE).is_err());
        assert!(unmap_page(second).is_err());
        drop(b);
        crate::kinfo!("boot-test: paired MMIO rollback and independent release passed");
        let window = ReadOnlyMmio(install(pages.clone(), read_only).unwrap());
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
        // Exercise bounded read-write guard on the same disposable write-back pages.
        let rw = ReadWriteMmio(install(pages, PageFlags::WRITABLE).unwrap());
        assert_eq!(rw.len(), 2 * PAGE_SIZE);
        assert!(rw.write32(0, 0x1234_5678));
        assert_eq!(rw.read32(0), Some(0x1234_5678));
        assert!(!rw.write32(2, 0));
        assert!(!rw.write32(2 * PAGE_SIZE, 0));
        assert!(remap_page(va, third, PageFlags::WRITABLE).is_err());
        assert!(unmap_page(va).is_err());
        drop(rw);
        unsafe { ptr.write_volatile(42) };
        assert_eq!(unsafe { ptr.read_volatile() }, 42);
        frame::release_contiguous(block, order);
        crate::kinfo!("boot-test: MMIO write protection, RW guard, aliases and rollback passed");
    }
}
