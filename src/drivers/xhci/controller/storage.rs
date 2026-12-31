//! USB mass storage, SCSI transparent command set, bulk-only transport.
//! The controller lock serializes command/data/status and port removal.
use super::*;
use crate::{
    drivers::scsi,
    fs::{
        Errno, FsResult,
        block::{BlockDevice, new_device_id, register_device},
    },
};
use alloc::{format, sync::Weak};

use super::protocol::BulkPair as Pair;

const STALL: u32 = 6;
const STALLED: &str = "USB bulk endpoint stalled";
/// Flash media can pause for longer than a control request may take.
const BULK_TIMEOUT_MS: u64 = 5_000;

pub(super) struct Bulk {
    id: u64,
    endpoints: Pair,
    rx: Ring,
    tx: Ring,
    tag: u32,
    published: bool,
    failed: bool,
}

impl Bulk {
    pub(super) fn detach(&self) {
        if self.published {
            crate::fs::block::unregister_device(self.id);
        }
    }
}

impl Controller {
    pub(super) fn configure_bulk(&mut self, port: u8, speed: u32, endpoints: Pair) -> Result<()> {
        let rx = Ring::new(self.pci_address, true)?;
        let tx = Ring::new(self.pci_address, true)?;
        let size = self.regs.context_size;
        let config = endpoints.config;
        let slot = self.input_context(1 | (1 << endpoints.input) | (1 << endpoints.output));
        slot_context(
            &mut slot.input,
            size,
            port,
            speed,
            endpoints.input.max(endpoints.output),
        );
        for (dci, kind, base) in [
            (endpoints.input, 6, rx.base()),
            (endpoints.output, 2, tx.base()),
        ] {
            endpoint_context(
                &mut slot.input,
                (usize::from(dci) + 1) * size,
                kind,
                0,
                endpoints.packet,
                base,
                1024,
            );
        }
        slot.bulk = Some(Bulk {
            id: new_device_id(),
            endpoints,
            rx,
            tx,
            tag: 0,
            published: false,
            failed: false,
        });
        self.context_command(12)?;
        self.control_out(0, 9, config.into(), 0)
    }

    fn bulk_transfer(&mut self, index: usize, input: bool, data: &mut [u8]) -> Result<usize> {
        let slot = &mut self.memory.active[index].1;
        let bulk = slot.bulk.as_mut().unwrap();
        let (ring, dci) = if input {
            (&mut bulk.rx, bulk.endpoints.input)
        } else {
            (&mut bulk.tx, bulk.endpoints.output)
        };
        let id = slot.id;
        if !input {
            slot.transfer.as_mut_slice()[..data.len()].copy_from_slice(data);
        }
        slot.transfer.sync_for_device();
        let [addr] = ring.submit([Trb::new(
            1,
            slot.transfer.device_address().0,
            data.len() as u32,
            IOC | ISP,
        )]);
        self.regs.ring(id, dci);
        let event = self.await_event(deadline(BULK_TIMEOUT_MS), |e| {
            e.kind() == TRANSFER_EVENT
                && e.slot() == id
                && (e.control >> 16) & 31 == u32::from(dci)
                && e.parameter == addr
        })?;
        match event.completion() {
            SUCCESS | SHORT_PACKET => {}
            STALL => return Err(STALLED),
            _ => return Err("USB bulk endpoint failed"),
        }
        let actual = data
            .len()
            .checked_sub((event.status & 0xffffff) as usize)
            .ok_or("USB bulk residual")?;
        if input {
            let buffer = &self.memory.active[index].1.transfer;
            buffer.sync_for_cpu();
            data[..actual].copy_from_slice(&buffer.as_slice()[..actual]);
        }
        Ok(actual)
    }

    /// Resume the bulk IN endpoint on both sides after a stall. Devices
    /// stall it to end the data phase of a command that they reject.
    fn clear_stall(&mut self, index: usize) -> Result<()> {
        let slot = &self.memory.active[index].1;
        let bulk = slot.bulk.as_ref().unwrap();
        let dci = bulk.endpoints.input;
        let target = (u32::from(slot.id) << 24) | (u32::from(dci) << 16);
        let dequeue = bulk.rx.resume_address();
        self.command(Trb::new(14, 0, 0, target))?; // Reset Endpoint.
        self.command(Trb::new(16, dequeue, 0, target))?; // Set TR Dequeue Pointer.
        let slot = &mut self.memory.active[index].1;
        // CLEAR_FEATURE(ENDPOINT_HALT) also resets the data toggle.
        let request = submit_control_out(&self.regs, slot, 2, 1, 0, u16::from(dci / 2) | 0x80);
        self.finish_control_out(request)
    }

    fn bulk_status(&mut self, index: usize, csw: &mut [u8]) -> Result<usize> {
        match self.bulk_transfer(index, true, csw) {
            Err(STALLED) => {
                self.clear_stall(index)?;
                self.bulk_transfer(index, true, csw)
            }
            result => result,
        }
    }

    fn bot(&mut self, index: usize, cdb: &[u8], data: &mut [u8]) -> Result<bool> {
        let bulk = self.memory.active[index].1.bulk.as_mut().unwrap();
        bulk.tag = bulk.tag.wrapping_add(1);
        let tag = bulk.tag.to_le_bytes();
        let mut cbw = [0; 31];
        cbw[..4].copy_from_slice(b"USBC");
        cbw[4..8].copy_from_slice(&tag);
        cbw[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        cbw[12] = 128;
        cbw[14] = cdb.len() as u8;
        cbw[15..15 + cdb.len()].copy_from_slice(cdb);
        if self.bulk_transfer(index, false, &mut cbw)? != 31 {
            return Err("short USB command");
        }
        let mut received = 0;
        for page in data.chunks_mut(PAGE) {
            let n = match self.bulk_transfer(index, true, page) {
                Err(STALLED) => {
                    self.clear_stall(index)?;
                    break;
                }
                result => result?,
            };
            received += n;
            if n != page.len() {
                break;
            }
        }
        let mut csw = [0; 13];
        if self.bulk_status(index, &mut csw)? != 13
            || &csw[..4] != b"USBS"
            || csw[4..8] != tag
            || csw[12] > 1
        {
            return Err("invalid USB command status");
        }
        Ok(csw[12] == 0 && csw[8..12] == [0; 4] && received == data.len())
    }
}

struct Disk {
    id: u64,
    controller: Weak<SleepMutex<Controller>>,
    blocks: u64,
    size: usize,
}
impl scsi::Transport for Disk {
    fn data_in(&self, cdb: &[u8], data: &mut [u8]) -> FsResult<()> {
        let shared = self.controller.upgrade().ok_or(Errno::ENODEV)?;
        let mut ctrl = shared.lock();
        let index = ctrl
            .memory
            .active
            .iter()
            .position(|(_, s)| {
                s.bulk
                    .as_ref()
                    .is_some_and(|b| b.id == self.id && !b.failed)
            })
            .ok_or(Errno::ENODEV)?;
        match ctrl.bot(index, cdb, data) {
            Ok(true) => Ok(()),
            Ok(false) => Err(Errno::EIO),
            Err(e) => {
                // Don't reuse DMA after a transport timeout. Re-enumeration gets a fresh ID.
                ctrl.memory.active[index].1.bulk.as_mut().unwrap().failed = true;
                crate::kerror!("usb-storage: {}", e);
                Err(Errno::EIO)
            }
        }
    }
    fn pause(&self) {
        scheduler::sleep_ms(100);
    }
}
impl BlockDevice for Disk {
    fn device_id(&self) -> u64 {
        self.id
    }
    fn block_count(&self) -> u64 {
        self.blocks
    }
    fn block_size(&self) -> usize {
        self.size
    }
    fn is_read_only(&self) -> bool {
        true
    }
    fn write_blocks(&self, _: u64, _: &[u8]) -> FsResult<()> {
        Err(Errno::EROFS)
    }
    fn read_blocks(&self, mut start: u64, data: &mut [u8]) -> FsResult<()> {
        if data.is_empty()
            || !data.len().is_multiple_of(self.size)
            || start
                .checked_add((data.len() / self.size) as u64)
                .is_none_or(|end| end > self.blocks)
        {
            return Err(Errno::EIO);
        }
        for chunk in data.chunks_mut(32768) {
            scsi::read(self, start, self.size, chunk)?;
            start += (chunk.len() / self.size) as u64;
        }
        Ok(())
    }
}

pub(super) fn publish(shared: &Arc<SleepMutex<Controller>>) {
    loop {
        let id = shared
            .lock()
            .memory
            .active
            .iter_mut()
            .filter_map(|(_, s)| s.bulk.as_mut())
            .find(|b| !b.published)
            .map(|b| {
                b.published = true;
                b.id
            });
        let Some(id) = id else {
            return;
        };
        let mut disk = Disk {
            id,
            controller: Arc::downgrade(shared),
            blocks: 0,
            size: 0,
        };
        // QEMU stalls a read without a command. Recover as from a real drive
        // that stalls on the unit attention after a reset.
        #[cfg(feature = "user-test")]
        {
            let mut ctrl = shared.lock();
            let index = ctrl
                .memory
                .active
                .iter()
                .position(|(_, s)| s.bulk.as_ref().is_some_and(|b| b.id == id))
                .unwrap();
            assert_eq!(ctrl.bulk_transfer(index, true, &mut [0; 13]), Err(STALLED));
            ctrl.clear_stall(index).unwrap();
            crate::kinfo!("usb-storage: recovered from a stall");
        }
        if let Ok((blocks, size)) = scsi::capacity(&disk) {
            disk.blocks = blocks;
            disk.size = size;
            if register_device(format!("usb{id}"), Arc::new(disk)).is_ok() {
                crate::kinfo!(
                    "usb-storage: usb{} ({} blocks of {} bytes)",
                    id,
                    blocks,
                    size
                );
            }
        } else {
            crate::kerror!("usb-storage: capacity unavailable");
        }
    }
}
