//! Single-slot, polled AHCI PACKET commands for firmware-initialized optical
//! drives. Never reset the host or reprogram ports with ATA disks attached.
use super::{
    pci::{self, Enable, MappedBar, device::PciDevice},
    scsi,
};
use crate::{
    fs::{Errno, FsResult},
    mm::dma::{DmaBuffer, DmaConstraints},
    sync::SleepMutex,
    time,
};
use core::{
    mem::ManuallyDrop,
    ptr::{read_volatile, write_volatile},
};

const CMD: usize = 0x18;
const IS: usize = 0x10;
const TFD: usize = 0x20;
const SERR: usize = 0x30;
const CI: usize = 0x38;
const ST: u32 = 1;
const FRE: u32 = 1 << 4;
const FR: u32 = 1 << 14;
const CR: u32 = 1 << 15;
const TABLE: usize = 0x500;
const FIS: usize = 0x400;
const DATA: usize = 0x1000;
/// Task file, host bus, interface and overflow errors in PxIS.
const ERRORS: u32 = 0x7d00_0000;
const LIMIT: usize = 32768;

#[derive(Clone, Copy)]
struct Registers(usize);
impl Registers {
    fn get(self, offset: usize) -> u32 {
        // SAFETY: discovery checks the mapped BAR spans each register window.
        unsafe { read_volatile((self.0 + offset) as *const u32) }
    }
    fn set(self, offset: usize, value: u32) {
        // SAFETY: all offsets are aligned register constants within the window.
        unsafe { write_volatile((self.0 + offset) as *mut u32, value) }
    }
    fn idle(self, reg: usize, mask: u32) -> bool {
        self.wait(|r| r.get(reg) & mask == 0)
    }
    fn wait(self, done: impl Fn(Self) -> bool) -> bool {
        let deadline = time::ticks().saturating_add(3000);
        for _ in 0..20_000_000 {
            if done(self) {
                return true;
            }
            if time::ticks() >= deadline {
                break;
            }
            core::hint::spin_loop();
        }
        false
    }
    fn stop(self) -> bool {
        self.set(CMD, self.get(CMD) & !ST);
        if !self.idle(CMD, CR) {
            return false;
        }
        self.set(CMD, self.get(CMD) & !FRE);
        self.idle(CMD, FR)
    }
    fn start(self) {
        self.set(SERR, u32::MAX);
        self.set(IS, u32::MAX);
        self.set(CMD, self.get(CMD) | FRE | (1 << 24)); // ATAPI
        self.set(CMD, self.get(CMD) | ST);
    }
}

pub(super) struct Drive(SleepMutex<Port>);
struct Port {
    regs: Registers,
    dma: ManuallyDrop<DmaBuffer>,
    failed: bool,
}
impl Drop for Port {
    fn drop(&mut self) {
        if self.regs.stop() {
            // SAFETY: neither engine can touch the buffers after CR and FR clear.
            unsafe { ManuallyDrop::drop(&mut self.dma) };
        } else {
            crate::kerror!("ahci: stop timed out, keeping DMA allocation");
        }
    }
}
impl Port {
    fn open(regs: Registers, device: &PciDevice) -> Option<Self> {
        if regs.get(CI) != 0 || regs.get(0x34) != 0 {
            return None;
        }
        let dma = DmaBuffer::new_for_device(device.address, DATA + LIMIT, DmaConstraints::BELOW_4G)
            .ok()?;
        let base = dma.device_address().0;
        if base & 1023 != 0 || !regs.stop() {
            return None;
        }
        regs.set(0x14, 0); // No port interrupts.
        regs.set(0, base as u32);
        regs.set(4, 0);
        regs.set(8, (base + FIS as u64) as u32);
        regs.set(12, 0);
        dma.sync_for_device();
        regs.start();
        Some(Self {
            regs,
            dma: ManuallyDrop::new(dma),
            failed: false,
        })
    }
    fn packet(&mut self, cdb: &[u8], out: &mut [u8]) -> FsResult<()> {
        if self.failed || cdb.len() > 12 || out.is_empty() || out.len() > LIMIT {
            return Err(Errno::EIO);
        }
        let r = self.regs;
        if !r.idle(TFD, 0x88) || r.get(CI) != 0 {
            self.failed = true;
            return Err(Errno::ETIME);
        }
        let base = self.dma.device_address().0;
        // One command header, a register H2D FIS, a padded ATAPI command,
        // and one PRD. The controller owns the received-FIS area at 0x400.
        let len = out.len();
        let bytes = self.dma.as_ptr();
        // SAFETY: slot zero is idle. These regions are disjoint from received FIS
        // memory and fit the allocation, including the single PRD at table+128.
        unsafe {
            let header = core::slice::from_raw_parts_mut(bytes, 32);
            header.fill(0);
            header[..4].copy_from_slice(&((1u32 << 16) | (1 << 5) | 5).to_le_bytes());
            header[8..16].copy_from_slice(&(base + TABLE as u64).to_le_bytes());
            let table = core::slice::from_raw_parts_mut(bytes.add(TABLE), 144);
            table.fill(0);
            table[..4].copy_from_slice(&[0x27, 0x80, 0xa0, 1]);
            table[5..7].copy_from_slice(&(len as u16).to_le_bytes());
            table[64..64 + cdb.len()].copy_from_slice(cdb);
            table[128..136].copy_from_slice(&(base + DATA as u64).to_le_bytes());
            table[140..144].copy_from_slice(&(len as u32 - 1).to_le_bytes());
        }
        r.set(IS, u32::MAX);
        self.dma.sync_for_device();
        r.set(CI, 1);
        if !r.wait(|r| r.get(CI) & 1 == 0 || r.get(IS) & ERRORS != 0) {
            self.failed = true;
            return Err(Errno::ETIME);
        }
        if r.get(IS) & ERRORS != 0 || r.get(TFD) & 1 != 0 {
            // An error halts the port and leaves CI set (AHCI 6.2.2.1).
            // Restart it so that the caller can request the sense data.
            if r.stop() {
                r.start();
            } else {
                self.failed = true;
            }
            return Err(Errno::EIO);
        }
        self.dma.sync_for_cpu();
        // SAFETY: CI cleared and CPU ownership of the command and data is restored.
        unsafe {
            if read_volatile(bytes.add(4).cast::<u32>()) != len as u32 {
                return Err(Errno::EIO);
            }
            out.copy_from_slice(core::slice::from_raw_parts(bytes.add(DATA), len));
        }
        Ok(())
    }
}
impl scsi::Transport for Drive {
    fn data_in(&self, cdb: &[u8], data: &mut [u8]) -> FsResult<()> {
        self.0.lock().packet(cdb, data)
    }
    fn pause(&self) {
        crate::scheduler::sleep_ms(100);
    }
}

pub(super) fn discover(device: &PciDevice, mut found: impl FnMut(Drive)) {
    let Ok(MappedBar::Memory { address, size }) = pci::map_bar(device, 5) else {
        return;
    };
    if size < 0x180 {
        return;
    }
    pci::enable(
        device,
        Enable {
            memory: true,
            ..Enable::default()
        },
    );
    let hba = Registers(address as usize);
    if hba.get(4) & (1 << 31) == 0 {
        return;
    }
    if hba.get(0x24) & 1 != 0 {
        hba.set(0x28, hba.get(0x28) | 2);
        if !hba.idle(0x28, 0x11) {
            return;
        }
    }
    let ports = hba.get(12);
    for i in 0..32 {
        let offset = 0x100 + 0x80 * i;
        if ports & (1 << i) == 0 || offset + 0x80 > size as usize {
            continue;
        }
        let regs = Registers(hba.0 + offset);
        if regs.get(0x28) & 15 != 3 || regs.get(0x24) != 0xeb140101 {
            continue;
        }
        pci::enable(
            device,
            Enable {
                memory: true,
                bus_master: true,
                ..Enable::default()
            },
        );
        if let Some(port) = Port::open(regs, device) {
            crate::kinfo!("ahci: optical drive on port {}", i);
            found(Drive(SleepMutex::new(port)));
        }
    }
}
