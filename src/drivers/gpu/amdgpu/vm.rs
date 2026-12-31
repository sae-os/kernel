//! Pure 2-level Polaris10 (GMC 8.1) per-client GPUVM model and VMID 1..15 allocator.
//!
//! Hardware geometry (`VM_CONTEXT1_CNTL`: `PAGE_TABLE_DEPTH = 1`, `PAGE_TABLE_BLOCK_SIZE = 0`):
//! - GPUVA range: `[VA_MIN .. VA_MAX)` = `[64 KiB .. 8 GiB)` (`0x1_0000 .. 0x2_0000_0000`).
//! - Page size: 4 KiB (`2^12`).
//! - Page Table (PT): 4 KiB = 512 PTEs covering 2 MiB (`2^21`).
//! - Page Directory (PD): 32 KiB (8 contiguous 4 KiB pages) = 4096 PDEs covering 8 GiB (`2^33`).
//! - Root PD base (`VM_CONTEXTn_PAGE_TABLE_BASE_ADDR`) and PDEs hold GPU MC VRAM addresses
//!   (`vram_mc_base + vram_offset`, e.g. `0xf4_0000_0000 + vram_offset`).
//! - VRAM PTEs (`SYSTEM = 0`) hold 0-based physical VRAM addresses (`vram_offset`).
//! - GTT PTEs (`SYSTEM = 1, SNOOPED = 1`) hold Intel vIOMMU IOVA addresses (`< 2^39`).
#![cfg_attr(any(test, kani), allow(dead_code))]
#![allow(dead_code)]

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

pub const PAGE_SIZE: u64 = 4096;
pub const PAGE_SHIFT: u32 = 12;
pub const PT_ENTRIES: usize = 512;
pub const PDE_SPAN_BYTES: u64 = (PT_ENTRIES as u64) * PAGE_SIZE; // 2 MiB
pub const PDE_SHIFT: u32 = 21;
pub const PD_ENTRIES: usize = 4096; // 8 GiB VA space
pub const PD_PAGES: usize = (PD_ENTRIES * 8) / (PAGE_SIZE as usize); // 8 pages = 32 KiB

pub const VA_MIN: u64 = 0x1_0000; // 64 KiB
pub const VA_MAX: u64 = (PD_ENTRIES as u64) * PDE_SPAN_BYTES; // 8 GiB (0x2_0000_0000)

pub const PTE_VALID: u64 = 1 << 0;
pub const PTE_SYSTEM: u64 = 1 << 1;
pub const PTE_SNOOPED: u64 = 1 << 2;
pub const PTE_EXECUTABLE: u64 = 1 << 4;
pub const PTE_READABLE: u64 = 1 << 5;
pub const PTE_WRITEABLE: u64 = 1 << 6;

pub const MAX_IOMMU_IOVA: u64 = 1 << 39;
pub const MAX_GPU_MC_ADDR: u64 = 1 << 40;
pub const MAX_VRAM_OFFSET: u64 = 8 << 30;

/// Encode a Polaris10 PDE pointing to a 4 KiB page table at GPU MC address `pt_mc_addr`.
pub fn encode_pde(pt_mc_addr: u64) -> Result<u64, &'static str> {
    if pt_mc_addr & (PAGE_SIZE - 1) != 0 || pt_mc_addr >= MAX_GPU_MC_ADDR {
        return Err("invalid PDE page-table address");
    }
    Ok(pt_mc_addr | PTE_VALID)
}

/// Encode a Polaris10 VRAM PTE for 0-based physical VRAM offset `vram_offset`.
pub fn encode_vram_pte(
    vram_offset: u64,
    read: bool,
    write: bool,
    exec: bool,
) -> Result<u64, &'static str> {
    if vram_offset & (PAGE_SIZE - 1) != 0 || vram_offset >= MAX_VRAM_OFFSET {
        return Err("invalid VRAM PTE offset");
    }
    let mut flags = PTE_VALID;
    if read {
        flags |= PTE_READABLE;
    }
    if write {
        flags |= PTE_WRITEABLE;
    }
    if exec {
        flags |= PTE_EXECUTABLE;
    }
    Ok(vram_offset | flags)
}

/// Encode a Polaris10 GTT PTE for an Intel vIOMMU-translated IOVA.
pub fn encode_gtt_pte(iova: u64, read: bool, write: bool, exec: bool) -> Result<u64, &'static str> {
    if iova & (PAGE_SIZE - 1) != 0 || iova >= MAX_IOMMU_IOVA {
        return Err("invalid GTT PTE IOVA");
    }
    let mut flags = PTE_VALID | PTE_SYSTEM | PTE_SNOOPED;
    if read {
        flags |= PTE_READABLE;
    }
    if write {
        flags |= PTE_WRITEABLE;
    }
    if exec {
        flags |= PTE_EXECUTABLE;
    }
    Ok(iova | flags)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmPerms {
    pub read: bool,
    pub write: bool,
    pub exec: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backing {
    /// Contiguous VRAM allocation at 0-based `vram_offset`.
    Vram { vram_offset: u64 },
    /// Contiguous IOMMU IOVA range starting at `iova_base`.
    Gtt { iova_base: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmMapping {
    pub va_start: u64,
    pub size: u64,
    pub bo_id: u64,
    pub bo_offset: u64,
    pub backing: Backing,
    pub perms: VmPerms,
}

impl VmMapping {
    pub fn va_end(&self) -> u64 {
        self.va_start + self.size
    }

    /// Encode the hardware PTE for the 4 KiB page at `va` inside this mapping.
    pub fn pte_for(&self, va: u64) -> Result<u64, &'static str> {
        debug_assert!(va >= self.va_start && va < self.va_end());
        let delta = va - self.va_start;
        match self.backing {
            Backing::Vram { vram_offset } => encode_vram_pte(
                vram_offset + self.bo_offset + delta,
                self.perms.read,
                self.perms.write,
                self.perms.exec,
            ),
            Backing::Gtt { iova_base } => encode_gtt_pte(
                iova_base + self.bo_offset + delta,
                self.perms.read,
                self.perms.write,
                self.perms.exec,
            ),
        }
    }
}

/// Hardware page-table mutation emitted by `VmTable` operations so the caller
/// can apply them to the kernel-only `PtPool` BAR0 window and HDP-flush.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtOp {
    /// Zero a newly allocated PT page at `pt_vram_offset` and write PDE `pde_idx`.
    InstallPt { pde_idx: usize, pt_vram_offset: u64 },
    /// Write `pte` at `(pt_vram_offset, pte_idx)`.
    WritePte {
        pt_vram_offset: u64,
        pte_idx: usize,
        pte: u64,
    },
    /// Clear PDE `pde_idx` to 0 and release `pt_vram_offset` back to `PtPool`.
    RemovePt { pde_idx: usize, pt_vram_offset: u64 },
}

#[derive(Debug, Clone)]
struct PtSlot {
    vram_offset: u64,
    valid_count: u16,
}

/// Per-client non-overlapping GPUVA interval table and demand-allocated PT state.
#[derive(Debug, Clone)]
pub struct VmTable {
    mappings: BTreeMap<u64, VmMapping>,
    pts: BTreeMap<usize, PtSlot>,
    generation: u64,
}

impl VmTable {
    pub fn new() -> Self {
        Self {
            mappings: BTreeMap::new(),
            pts: BTreeMap::new(),
            generation: 1,
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn active_pt_count(&self) -> usize {
        self.pts.len()
    }

    pub fn mapping_count(&self) -> usize {
        self.mappings.len()
    }

    /// Returns true if the entire `[va_start .. va_start + size)` range is mapped.
    pub fn is_range_mapped(&self, va_start: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let Some(va_end) = va_start.checked_add(size) else {
            return false;
        };
        if va_start < VA_MIN || va_end > VA_MAX {
            return false;
        }
        let mut cursor = va_start;
        // Start from the mapping whose va_start <= cursor (if any).
        let start_key = self.mappings.range(..=cursor).next_back().map(|(&k, _)| k);
        if let Some(k) = start_key {
            let m = self.mappings[&k];
            if m.va_end() > cursor {
                cursor = m.va_end();
                if cursor >= va_end {
                    return true;
                }
            }
        }
        for (&_, m) in self.mappings.range(cursor..va_end) {
            if m.va_start > cursor {
                return false;
            }
            if m.va_end() > cursor {
                cursor = m.va_end();
                if cursor >= va_end {
                    return true;
                }
            }
        }
        cursor >= va_end
    }

    /// Validate a VA range request against `[VA_MIN .. VA_MAX)` and page alignment.
    pub fn validate_va_range(va_start: u64, size: u64) -> Result<u64, &'static str> {
        if size == 0 || !va_start.is_multiple_of(PAGE_SIZE) || !size.is_multiple_of(PAGE_SIZE) {
            return Err("unaligned or empty VA range");
        }
        let va_end = va_start.checked_add(size).ok_or("VA range overflow")?;
        if va_start < VA_MIN || va_end > VA_MAX {
            return Err("VA range outside GPUVM aperture");
        }
        Ok(va_end)
    }

    fn has_overlap(&self, va_start: u64, va_end: u64) -> bool {
        if let Some((_, prev)) = self.mappings.range(..va_end).next_back()
            && prev.va_end() > va_start
        {
            return true;
        }
        false
    }
}

/// Allocator for 4 KiB GPUVM leaf page tables (with rollback on partial OOM).
pub trait PtAllocator {
    fn alloc_pt(&mut self) -> Option<u64>;
    fn free_pt(&mut self, vram_offset: u64);
}

impl VmTable {
    /// `AMDGPU_VA_OP_MAP`: fails with an error if any existing mapping overlaps.
    pub fn map<P: PtAllocator>(
        &mut self,
        mapping: VmMapping,
        pts: &mut P,
    ) -> Result<Vec<PtOp>, &'static str> {
        let va_end = Self::validate_va_range(mapping.va_start, mapping.size)?;
        if self.has_overlap(mapping.va_start, va_end) {
            return Err("overlapping GPUVA mapping");
        }
        self.install_mapping(mapping, pts)
    }

    /// `AMDGPU_VA_OP_UNMAP`: removes mappings belonging to `bo_id` within `[va_start .. va_start + size)`.
    pub fn unmap(
        &mut self,
        bo_id: u64,
        va_start: u64,
        size: u64,
    ) -> Result<(Vec<PtOp>, Vec<u64>), &'static str> {
        let va_end = Self::validate_va_range(va_start, size)?;
        self.remove_range(Some(bo_id), va_start, va_end)
    }

    /// `AMDGPU_VA_OP_CLEAR`: clears any mappings overlapping `[va_start .. va_start + size)`.
    pub fn clear(
        &mut self,
        va_start: u64,
        size: u64,
    ) -> Result<(Vec<PtOp>, Vec<u64>), &'static str> {
        let va_end = Self::validate_va_range(va_start, size)?;
        self.remove_range(None, va_start, va_end)
    }

    /// `AMDGPU_VA_OP_REPLACE`: clears `[va_start .. va_start + size)` and installs `mapping`.
    pub fn replace<P: PtAllocator>(
        &mut self,
        mapping: VmMapping,
        pts: &mut P,
    ) -> Result<(Vec<PtOp>, Vec<u64>), &'static str> {
        let va_end = Self::validate_va_range(mapping.va_start, mapping.size)?;
        let (mut ops, removed_bos) = self.remove_range(None, mapping.va_start, va_end)?;
        let add_ops = self.install_mapping(mapping, pts)?;
        ops.extend(add_ops);
        Ok((ops, removed_bos))
    }

    /// Remove all mappings referencing `bo_id` (used on `GEM_CLOSE` or BO destroy).
    pub fn unmap_all_for_bo(&mut self, bo_id: u64) -> Vec<PtOp> {
        let keys: Vec<(u64, u64)> = self
            .mappings
            .values()
            .filter(|m| m.bo_id == bo_id)
            .map(|m| (m.va_start, m.va_end()))
            .collect();
        let mut ops = Vec::new();
        for (start, end) in keys {
            if let Ok((sub_ops, _)) = self.remove_range(Some(bo_id), start, end) {
                ops.extend(sub_ops);
            }
        }
        ops
    }

    /// Drain all mappings and return all allocated PT VRAM offsets for teardown.
    pub fn destroy_all(&mut self) -> Vec<u64> {
        self.mappings.clear();
        let pts: Vec<u64> = self.pts.values().map(|s| s.vram_offset).collect();
        self.pts.clear();
        self.generation = self.generation.wrapping_add(1);
        pts
    }

    fn install_mapping<P: PtAllocator>(
        &mut self,
        mapping: VmMapping,
        pts: &mut P,
    ) -> Result<Vec<PtOp>, &'static str> {
        let va_end = mapping.va_end();
        // Pre-validate every PTE before mutating any state.
        let mut va = mapping.va_start;
        while va < va_end {
            let _ = mapping.pte_for(va)?;
            va += PAGE_SIZE;
        }
        // Pre-allocate any missing PT pages so we never fail mid-install.
        let first_pde = (mapping.va_start >> PDE_SHIFT) as usize;
        let last_pde = ((va_end - 1) >> PDE_SHIFT) as usize;
        let mut newly_allocated: Vec<(usize, u64)> = Vec::new();
        for pde in first_pde..=last_pde {
            if !self.pts.contains_key(&pde) {
                let Some(pt_off) = pts.alloc_pt() else {
                    for (_, off) in newly_allocated {
                        pts.free_pt(off);
                    }
                    return Err("PT pool exhausted");
                };
                newly_allocated.push((pde, pt_off));
            }
        }

        let mut ops = Vec::new();
        for (pde_idx, pt_vram_offset) in newly_allocated {
            self.pts.insert(
                pde_idx,
                PtSlot {
                    vram_offset: pt_vram_offset,
                    valid_count: 0,
                },
            );
            ops.push(PtOp::InstallPt {
                pde_idx,
                pt_vram_offset,
            });
        }

        let mut va = mapping.va_start;
        while va < va_end {
            let pde_idx = (va >> PDE_SHIFT) as usize;
            let pte_idx = ((va >> PAGE_SHIFT) as usize) & (PT_ENTRIES - 1);
            let pte = mapping.pte_for(va)?;
            let slot = self.pts.get_mut(&pde_idx).expect("PT slot present");
            slot.valid_count += 1;
            ops.push(PtOp::WritePte {
                pt_vram_offset: slot.vram_offset,
                pte_idx,
                pte,
            });
            va += PAGE_SIZE;
        }

        self.mappings.insert(mapping.va_start, mapping);
        self.generation = self.generation.wrapping_add(1);
        Ok(ops)
    }

    fn remove_range(
        &mut self,
        filter_bo: Option<u64>,
        va_start: u64,
        va_end: u64,
    ) -> Result<(Vec<PtOp>, Vec<u64>), &'static str> {
        let overlapping: Vec<VmMapping> = self
            .mappings
            .range(..va_end)
            .rev()
            .take_while(|(_, m)| m.va_end() > va_start)
            .map(|(_, &m)| m)
            .filter(|m| filter_bo.is_none_or(|id| m.bo_id == id))
            .collect();

        let mut ops = Vec::new();
        let mut removed_bos = Vec::new();
        if overlapping.is_empty() {
            return Ok((ops, removed_bos));
        }

        for m in overlapping {
            self.mappings.remove(&m.va_start);
            let cut_start = m.va_start.max(va_start);
            let cut_end = m.va_end().min(va_end);

            // Re-insert surviving left/right sub-intervals if partially unmapped.
            if m.va_start < cut_start {
                let mut left = m;
                left.size = cut_start - m.va_start;
                self.mappings.insert(left.va_start, left);
            }
            if cut_end < m.va_end() {
                let mut right = m;
                let shift = cut_end - m.va_start;
                right.va_start = cut_end;
                right.size = m.va_end() - cut_end;
                right.bo_offset += shift;
                self.mappings.insert(right.va_start, right);
            }
            if m.va_start >= cut_start && m.va_end() <= cut_end {
                removed_bos.push(m.bo_id);
            }

            let mut va = cut_start;
            while va < cut_end {
                let pde_idx = (va >> PDE_SHIFT) as usize;
                let pte_idx = ((va >> PAGE_SHIFT) as usize) & (PT_ENTRIES - 1);
                let remove_pt = if let Some(slot) = self.pts.get_mut(&pde_idx) {
                    ops.push(PtOp::WritePte {
                        pt_vram_offset: slot.vram_offset,
                        pte_idx,
                        pte: 0,
                    });
                    slot.valid_count = slot.valid_count.saturating_sub(1);
                    slot.valid_count == 0
                } else {
                    false
                };
                if remove_pt {
                    let slot = self.pts.remove(&pde_idx).unwrap();
                    ops.push(PtOp::RemovePt {
                        pde_idx,
                        pt_vram_offset: slot.vram_offset,
                    });
                }
                va += PAGE_SIZE;
            }
        }
        self.generation = self.generation.wrapping_add(1);
        Ok((ops, removed_bos))
    }
}

/// Hardware VMID allocator for user VMIDs `1..=15` (VMID 0 is kernel-only GART).
#[derive(Debug, Clone)]
pub struct VmidAllocator {
    slots: [Option<VmidSlot>; 15],
    tick: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VmidSlot {
    client_id: u64,
    pd_mc_addr: u64,
    generation: u64,
    last_used: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmidBinding {
    pub vmid: u32,
    pub needs_flush: bool,
}

impl VmidAllocator {
    pub const fn new() -> Self {
        Self {
            slots: [None; 15],
            tick: 0,
        }
    }

    /// Bind `client_id` (with root PD `pd_mc_addr` and `generation`) to a VMID in `1..=15`.
    /// Never returns VMID 0. Reuses the client's existing VMID when present; otherwise
    /// claims a free slot or evicts the least-recently-used VMID.
    pub fn acquire(&mut self, client_id: u64, pd_mc_addr: u64, generation: u64) -> VmidBinding {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;

        // Fast path: client already owns a VMID.
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(s) = slot
                && s.client_id == client_id
            {
                let needs_flush = s.pd_mc_addr != pd_mc_addr || s.generation != generation;
                s.pd_mc_addr = pd_mc_addr;
                s.generation = generation;
                s.last_used = now;
                return VmidBinding {
                    vmid: (i + 1) as u32,
                    needs_flush,
                };
            }
        }

        // Claim first free VMID.
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(VmidSlot {
                    client_id,
                    pd_mc_addr,
                    generation,
                    last_used: now,
                });
                return VmidBinding {
                    vmid: (i + 1) as u32,
                    needs_flush: true,
                };
            }
        }

        // Evict LRU VMID.
        let mut victim = 0usize;
        let mut oldest = u64::MAX;
        for (i, slot) in self.slots.iter().enumerate() {
            let t = slot.unwrap().last_used;
            if t < oldest {
                oldest = t;
                victim = i;
            }
        }
        self.slots[victim] = Some(VmidSlot {
            client_id,
            pd_mc_addr,
            generation,
            last_used: now,
        });
        VmidBinding {
            vmid: (victim + 1) as u32,
            needs_flush: true,
        }
    }

    /// Release any VMID bound to `client_id` on client close.
    pub fn release_client(&mut self, client_id: u64) -> Option<u32> {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_some_and(|s| s.client_id == client_id) {
                *slot = None;
                return Some((i + 1) as u32);
            }
        }
        None
    }

    pub fn client_for_vmid(&self, vmid: u32) -> Option<u64> {
        if !(1..=15).contains(&vmid) {
            return None;
        }
        self.slots[(vmid - 1) as usize].map(|s| s.client_id)
    }

    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pde_and_pte_encoding_invariants() {
        // PDE: GPU MC VRAM address | VALID(1)
        assert_eq!(encode_pde(0xf4_0e40_0000), Ok(0xf4_0e40_0001));
        assert!(encode_pde(0xf4_0e40_0004).is_err());
        assert!(encode_pde(1 << 40).is_err());

        // VRAM PTE: 0-based VRAM offset, SYSTEM=0, SNOOPED=0
        let vram = encode_vram_pte(0x1_0000, true, true, true).unwrap();
        assert_eq!(
            vram,
            0x1_0000 | PTE_VALID | PTE_READABLE | PTE_WRITEABLE | PTE_EXECUTABLE
        );
        assert_eq!(vram & (PTE_SYSTEM | PTE_SNOOPED), 0);
        assert!(encode_vram_pte(8 << 30, true, false, false).is_err());

        // GTT PTE: IOVA < 2^39, SYSTEM=1, SNOOPED=1
        let gtt = encode_gtt_pte(0x20_0000, true, false, false).unwrap();
        assert_eq!(
            gtt,
            0x20_0000 | PTE_VALID | PTE_SYSTEM | PTE_SNOOPED | PTE_READABLE
        );
        assert!(encode_gtt_pte(1 << 39, true, false, false).is_err());
    }

    struct TestPts(u64);
    impl PtAllocator for TestPts {
        fn alloc_pt(&mut self) -> Option<u64> {
            let p = self.0;
            self.0 += PAGE_SIZE;
            Some(p)
        }
        fn free_pt(&mut self, _vram_offset: u64) {}
    }

    #[test]
    fn vm_map_replace_unmap_reclaims_pts() {
        let mut vm = VmTable::new();
        let mut pts = TestPts(0x0e40_8000);
        let perms = VmPerms {
            read: true,
            write: true,
            exec: false,
        };
        let m1 = VmMapping {
            va_start: 0x0020_0000,
            size: 8192,
            bo_id: 1,
            bo_offset: 0,
            backing: Backing::Vram {
                vram_offset: 0x10000,
            },
            perms,
        };
        let ops = vm.map(m1, &mut pts).unwrap();
        assert_eq!(vm.active_pt_count(), 1);
        assert!(vm.is_range_mapped(0x0020_0000, 8192));
        assert!(!vm.is_range_mapped(0x0020_0000, 12288));
        assert!(
            ops.iter()
                .any(|op| matches!(op, PtOp::InstallPt { pde_idx: 1, .. }))
        );

        // Overlapping MAP must fail cleanly without mutating state.
        assert!(vm.map(m1, &mut pts).is_err());

        // REPLACE half of m1 with a GTT BO, then CLEAR the whole span -> PT reclaimed!
        let m2 = VmMapping {
            va_start: 0x0020_1000,
            size: 4096,
            bo_id: 2,
            bo_offset: 0,
            backing: Backing::Gtt {
                iova_base: 0x40_0000,
            },
            perms,
        };
        let (_, _) = vm.replace(m2, &mut pts).unwrap();
        assert_eq!(vm.mapping_count(), 2);
        assert_eq!(vm.active_pt_count(), 1);

        let (clear_ops, _) = vm.clear(0x0020_0000, 8192).unwrap();
        assert_eq!(vm.mapping_count(), 0);
        assert_eq!(vm.active_pt_count(), 0);
        assert!(
            clear_ops
                .iter()
                .any(|op| matches!(op, PtOp::RemovePt { pde_idx: 1, .. }))
        );
    }

    #[test]
    fn vmid_allocator_isolates_clients_and_lru_evicts() {
        let mut alloc = VmidAllocator::new();
        let a = alloc.acquire(100, 0xf4_0e40_0000, 1);
        let b = alloc.acquire(200, 0xf4_0e40_8000, 1);
        assert_eq!(
            a,
            VmidBinding {
                vmid: 1,
                needs_flush: true
            }
        );
        assert_eq!(
            b,
            VmidBinding {
                vmid: 2,
                needs_flush: true
            }
        );

        // Same generation -> no flush needed.
        assert_eq!(
            alloc.acquire(100, 0xf4_0e40_0000, 1),
            VmidBinding {
                vmid: 1,
                needs_flush: false
            }
        );
        // Generation bump -> flush required, same VMID.
        assert_eq!(
            alloc.acquire(100, 0xf4_0e40_0000, 2),
            VmidBinding {
                vmid: 1,
                needs_flush: true
            }
        );

        // Fill remaining 13 VMIDs (3..=15), then acquire 16th client -> evicts LRU (client 200 on VMID 2).
        for cid in 300..313 {
            let bind = alloc.acquire(cid, 0xf4_0e41_0000 + cid * 4096, 1);
            assert!((3..=15).contains(&bind.vmid));
        }
        let evicted = alloc.acquire(999, 0xf4_0e50_0000, 1);
        assert_eq!(
            evicted,
            VmidBinding {
                vmid: 2,
                needs_flush: true
            }
        );
        assert_eq!(alloc.client_for_vmid(2), Some(999));
        assert_eq!(alloc.release_client(999), Some(2));
        assert_eq!(alloc.active_count(), 14);
    }
}
