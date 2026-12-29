//! Checked Polaris10 VRAM region allocator and kernel-only GPUVM page-table pool.
//!
//! Layout on the 8 GiB RX 570 (offsets from VRAM start `0`, GPU MC base `0xf4_0000_0000`):
//! - `[0 .. 64 KiB)`: reserved VBIOS shadow (never allocated)
//! - `[64 KiB .. 228 MiB)`: CPU-visible BAR0 VRAM pool (user BOs)
//! - `[228 MiB .. 244 MiB)`: kernel-only GPUVM PD/PT pool (4096 x 4 KiB pages,
//!   mapped inside protected `ReadWriteMmio` so userspace can never `mmap` it)
//! - `[244 MiB .. 256 MiB)`: reserved VMID0 GART, GFX0 ring, SMU staging, scratch
//! - `[256 MiB .. driver_start)`: invisible GPU-only VRAM pool (~7.75 GiB)
//! - `[driver_start .. 8 GiB)`: AtomBIOS driver/firmware reservations (never allocated)
#![cfg_attr(any(test, kani), allow(dead_code))]
#![allow(dead_code)]

use alloc::vec::Vec;
use core::ops::Range;

pub const PAGE_SIZE: u64 = 4096;
pub const VISIBLE_START: u64 = 64 << 10;
pub const PT_POOL_START: u64 = 228 << 20;
pub const PT_POOL_SIZE: u64 = 16 << 20;
pub const PT_POOL_END: u64 = PT_POOL_START + PT_POOL_SIZE; // 244 MiB
pub const KERNEL_RESERVED_START: u64 = PT_POOL_END; // 244 MiB
pub const KERNEL_RESERVED_END: u64 = 256 << 20; // 256 MiB
pub const PT_POOL_PAGES: usize = (PT_POOL_SIZE / PAGE_SIZE) as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramPool {
    Visible,
    Invisible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramAlloc {
    pub offset: u64,
    pub size: u64,
    pub pool: VramPool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    start: u64,
    end: u64,
}

/// Coalescing page-aligned allocator over a single contiguous VRAM range.
#[derive(Debug, Clone)]
struct RegionPool {
    bounds: Range<u64>,
    free: Vec<Span>,
    used: u64,
}

impl RegionPool {
    fn new(bounds: Range<u64>) -> Result<Self, &'static str> {
        if bounds.start >= bounds.end
            || !bounds.start.is_multiple_of(PAGE_SIZE)
            || !bounds.end.is_multiple_of(PAGE_SIZE)
        {
            return Err("invalid VRAM pool bounds");
        }
        let mut free = Vec::new();
        free.push(Span {
            start: bounds.start,
            end: bounds.end,
        });
        Ok(Self {
            bounds,
            free,
            used: 0,
        })
    }

    fn total(&self) -> u64 {
        self.bounds.end - self.bounds.start
    }

    fn used(&self) -> u64 {
        self.used
    }

    fn max_free(&self) -> u64 {
        self.free.iter().map(|s| s.end - s.start).max().unwrap_or(0)
    }

    fn alloc(&mut self, size: u64, alignment: u64) -> Option<u64> {
        if size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return None;
        }
        let align = alignment.max(PAGE_SIZE);
        if !align.is_power_of_two() {
            return None;
        }
        for idx in 0..self.free.len() {
            let span = self.free[idx];
            let aligned = span.start.checked_next_multiple_of(align)?;
            let end = aligned.checked_add(size)?;
            if end <= span.end {
                let prefix = aligned > span.start;
                let suffix = end < span.end;
                match (prefix, suffix) {
                    (false, false) => {
                        self.free.remove(idx);
                    }
                    (false, true) => {
                        self.free[idx].start = end;
                    }
                    (true, false) => {
                        self.free[idx].end = aligned;
                    }
                    (true, true) => {
                        self.free[idx].end = aligned;
                        self.free.insert(
                            idx + 1,
                            Span {
                                start: end,
                                end: span.end,
                            },
                        );
                    }
                }
                self.used = self.used.checked_add(size)?;
                return Some(aligned);
            }
        }
        None
    }

    fn free(&mut self, offset: u64, size: u64) -> Result<(), &'static str> {
        if size == 0 || !offset.is_multiple_of(PAGE_SIZE) || !size.is_multiple_of(PAGE_SIZE) {
            return Err("invalid VRAM free alignment");
        }
        let end = offset.checked_add(size).ok_or("VRAM free overflow")?;
        if offset < self.bounds.start || end > self.bounds.end {
            return Err("VRAM free outside pool bounds");
        }
        let pos = self.free.partition_point(|s| s.start < offset);
        if pos > 0 && self.free[pos - 1].end > offset {
            return Err("VRAM double free (left overlap)");
        }
        if pos < self.free.len() && end > self.free[pos].start {
            return Err("VRAM double free (right overlap)");
        }
        self.used = self
            .used
            .checked_sub(size)
            .ok_or("VRAM used accounting underflow")?;
        self.free.insert(pos, Span { start: offset, end });
        if pos + 1 < self.free.len() && self.free[pos].end == self.free[pos + 1].start {
            self.free[pos].end = self.free[pos + 1].end;
            self.free.remove(pos + 1);
        }
        if pos > 0 && self.free[pos - 1].end == self.free[pos].start {
            self.free[pos - 1].end = self.free[pos].end;
            self.free.remove(pos);
        }
        Ok(())
    }

    fn contains(&self, offset: u64, size: u64) -> bool {
        offset >= self.bounds.start
            && offset
                .checked_add(size)
                .is_some_and(|end| end <= self.bounds.end)
    }
}

/// Disjoint visible + invisible VRAM allocator excluding all firmware, kernel,
/// GART, PT-pool, and AtomBIOS reservations.
#[derive(Debug, Clone)]
pub struct VramAllocator {
    visible: RegionPool,
    invisible: RegionPool,
    reserved_top: u64,
}

impl VramAllocator {
    /// Construct from verified VRAM inventory parameters.
    /// `driver_reservation_start` is the lowest offset reserved at the top of VRAM
    /// (on RX 570: `0x1_ffff_0000`).
    pub fn new(total_vram: u64, driver_reservation_start: u64) -> Result<Self, &'static str> {
        if driver_reservation_start <= KERNEL_RESERVED_END
            || driver_reservation_start > total_vram
            || !driver_reservation_start.is_multiple_of(PAGE_SIZE)
        {
            return Err("invalid VRAM top reservation");
        }
        let visible = RegionPool::new(VISIBLE_START..PT_POOL_START)?;
        let invisible = RegionPool::new(KERNEL_RESERVED_END..driver_reservation_start)?;
        Ok(Self {
            visible,
            invisible,
            reserved_top: driver_reservation_start,
        })
    }

    pub fn alloc(
        &mut self,
        size: u64,
        alignment: u64,
        cpu_accessible: bool,
    ) -> Option<VramAlloc> {
        if cpu_accessible {
            let offset = self.visible.alloc(size, alignment)?;
            Some(VramAlloc {
                offset,
                size,
                pool: VramPool::Visible,
            })
        } else if let Some(offset) = self.invisible.alloc(size, alignment) {
            Some(VramAlloc {
                offset,
                size,
                pool: VramPool::Invisible,
            })
        } else {
            let offset = self.visible.alloc(size, alignment)?;
            Some(VramAlloc {
                offset,
                size,
                pool: VramPool::Visible,
            })
        }
    }

    pub fn free(&mut self, alloc: VramAlloc) -> Result<(), &'static str> {
        match alloc.pool {
            VramPool::Visible => self.visible.free(alloc.offset, alloc.size),
            VramPool::Invisible => self.invisible.free(alloc.offset, alloc.size),
        }
    }

    pub fn visible_total(&self) -> u64 {
        self.visible.total()
    }

    pub fn visible_used(&self) -> u64 {
        self.visible.used()
    }

    pub fn visible_max_alloc(&self) -> u64 {
        self.visible.max_free()
    }

    pub fn total_usable(&self) -> u64 {
        self.visible.total() + self.invisible.total()
    }

    pub fn total_used(&self) -> u64 {
        self.visible.used() + self.invisible.used()
    }

    pub fn max_alloc(&self) -> u64 {
        self.invisible.max_free().max(self.visible.max_free())
    }

    pub fn is_safe_user_range(&self, alloc: VramAlloc) -> bool {
        let end = match alloc.offset.checked_add(alloc.size) {
            Some(e) if alloc.size > 0 => e,
            _ => return false,
        };
        // Disjoint from VBIOS shadow [0..64 KiB), PT pool + kernel [228..256 MiB),
        // and AtomBIOS top reservation [reserved_top..).
        let disjoint_reserved = alloc.offset >= VISIBLE_START
            && (end <= PT_POOL_START || alloc.offset >= KERNEL_RESERVED_END)
            && end <= self.reserved_top;
        let in_pool = match alloc.pool {
            VramPool::Visible => self.visible.contains(alloc.offset, alloc.size),
            VramPool::Invisible => self.invisible.contains(alloc.offset, alloc.size),
        };
        disjoint_reserved && in_pool
    }
}

/// Kernel-only page-table VRAM pool (`[228 MiB .. 244 MiB)`, 4096 x 4 KiB pages).
/// Allocates single 4 KiB PT pages and contiguous multi-page root PDs (e.g. 8 pages = 32 KiB).
#[derive(Debug, Clone)]
pub struct PtPool {
    pool: RegionPool,
}

impl PtPool {
    pub fn new() -> Self {
        Self {
            pool: RegionPool::new(PT_POOL_START..PT_POOL_END).expect("valid PT pool bounds"),
        }
    }

    /// Allocate `pages` contiguous 4 KiB pages. Returns the VRAM offset from VRAM start (`0`).
    pub fn alloc_pages(&mut self, pages: usize) -> Option<u64> {
        let size = (pages as u64).checked_mul(PAGE_SIZE)?;
        self.pool.alloc(size, PAGE_SIZE)
    }

    pub fn free_pages(&mut self, vram_offset: u64, pages: usize) -> Result<(), &'static str> {
        let size = (pages as u64)
            .checked_mul(PAGE_SIZE)
            .ok_or("PT pool free overflow")?;
        self.pool.free(vram_offset, size)
    }

    /// Byte offset inside the 18 MiB kernel BAR0 window starting at `PT_POOL_START`.
    pub fn bar_window_offset(vram_offset: u64) -> Option<u64> {
        if vram_offset >= PT_POOL_START && vram_offset < PT_POOL_END {
            Some(vram_offset - PT_POOL_START)
        } else {
            None
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.pool.used()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_and_invisible_disjoint_from_reservations() {
        let mut alloc = VramAllocator::new(8 << 30, 0x1_ffff_0000).unwrap();
        let a = alloc.alloc(65536, 4096, true).unwrap();
        let b = alloc.alloc(1 << 20, 65536, false).unwrap();
        let c = alloc.alloc(4096, 4096, true).unwrap();
        assert_eq!(a.pool, VramPool::Visible);
        assert_eq!(b.pool, VramPool::Invisible);
        assert_eq!(c.pool, VramPool::Visible);
        assert!(alloc.is_safe_user_range(a));
        assert!(alloc.is_safe_user_range(b));
        assert!(alloc.is_safe_user_range(c));
        assert_eq!(a.offset, VISIBLE_START);
        assert_eq!(b.offset, KERNEL_RESERVED_END);
        assert_eq!(b.offset % 65536, 0);
        assert_eq!(alloc.visible_used(), 65536 + 4096);
        assert_eq!(alloc.total_used(), 65536 + 4096 + (1 << 20));

        // Double free rejected, coalescing restores full span.
        alloc.free(a).unwrap();
        assert!(alloc.free(a).is_err());
        alloc.free(c).unwrap();
        alloc.free(b).unwrap();
        assert_eq!(alloc.visible_used(), 0);
        assert_eq!(alloc.total_used(), 0);
        assert_eq!(alloc.visible_max_alloc(), alloc.visible_total());
    }

    #[test]
    fn alignment_splits_and_coalesces() {
        let mut alloc = VramAllocator::new(8 << 30, 0x1_ffff_0000).unwrap();
        let a = alloc.alloc(4096, 4096, true).unwrap();
        let b = alloc.alloc(4096, 2 << 20, true).unwrap();
        assert_eq!(b.offset % (2 << 20), 0);
        assert!(b.offset > a.offset + a.size);
        let c = alloc.alloc(4096, 4096, true).unwrap();
        assert_eq!(c.offset, a.offset + a.size);
        alloc.free(b).unwrap();
        alloc.free(a).unwrap();
        alloc.free(c).unwrap();
        assert_eq!(alloc.visible_used(), 0);
        assert_eq!(alloc.visible_max_alloc(), alloc.visible_total());
    }

    #[test]
    fn pt_pool_alloc_and_reclaim() {
        let mut pt = PtPool::new();
        let pd = pt.alloc_pages(8).unwrap();
        let t0 = pt.alloc_pages(1).unwrap();
        let t1 = pt.alloc_pages(1).unwrap();
        assert_eq!(PtPool::bar_window_offset(pd), Some(0));
        assert_eq!(PtPool::bar_window_offset(t0), Some(8 * PAGE_SIZE));
        assert_eq!(pt.used_bytes(), 10 * PAGE_SIZE);
        pt.free_pages(t0, 1).unwrap();
        pt.free_pages(pd, 8).unwrap();
        pt.free_pages(t1, 1).unwrap();
        assert_eq!(pt.used_bytes(), 0);
        assert!(PtPool::bar_window_offset(VISIBLE_START).is_none());
        assert!(PtPool::bar_window_offset(KERNEL_RESERVED_START).is_none());
    }
}
