//! Polled PIO ATAPI on compatibility-mode IDE channels for live optical media.
use super::scsi;
use crate::fs::{
    Errno, FsResult,
    block::{BlockDevice, new_device_id, register_device},
};
#[cfg(feature = "atapi")]
use crate::{
    arch::x86_64::cpu::{inb, inw, outb, outw},
    sync::SleepMutex,
    time,
};
use alloc::{format, sync::Arc};

#[cfg(feature = "atapi")]
static BUS: SleepMutex<()> = SleepMutex::new(());
#[cfg(feature = "atapi")]
struct Drive {
    base: u16,
    slave: bool,
}
#[cfg(feature = "atapi")]
impl Drive {
    // SAFETY: discovery admits only PCI IDE compatibility channels. The bus
    // mutex serializes drive selection, command and every PIO data phase.
    fn get(&self, reg: u16) -> u8 {
        unsafe { inb(self.base + reg) }
    }
    fn set(&self, reg: u16, value: u8) {
        unsafe { outb(self.base + reg, value) }
    }
    fn settle(&self) {
        for _ in 0..4 {
            self.get(0x206);
        }
    }
    fn wait(&self) -> FsResult<u8> {
        let started = time::uptime_ms();
        self.settle();
        for _ in 0..2_000_000 {
            let s = self.get(7);
            if s == 0xff {
                return Err(Errno::ENODEV);
            }
            if s & 0x80 == 0 {
                return Ok(s);
            }
            if let (Some(a), Some(b)) = (started, time::uptime_ms())
                && b.saturating_sub(a) > 3000
            {
                break;
            }
            core::hint::spin_loop();
        }
        Err(Errno::ETIME)
    }
    fn select(&self) -> FsResult<()> {
        self.set(6, if self.slave { 0xb0 } else { 0xa0 });
        self.wait()?;
        self.set(0x206, 2);
        Ok(())
    }
    fn identify(&self) -> FsResult<()> {
        let _guard = BUS.lock();
        self.select()?;
        self.set(7, 0xa1);
        if self.wait()? & 0x29 != 8 {
            return Err(Errno::ENODEV);
        }
        // SAFETY: IDENTIFY PACKET returns 256 words at the selected data port.
        let flags = unsafe { inw(self.base) };
        for _ in 1..256 {
            unsafe { inw(self.base) };
        }
        self.wait()?;
        if flags & 0x1f03 != 0x0500 {
            return Err(Errno::ENODEV);
        }
        Ok(())
    }
}
#[cfg(feature = "atapi")]
impl scsi::Transport for Drive {
    fn data_in(&self, cdb: &[u8], data: &mut [u8]) -> FsResult<()> {
        if cdb.len() > 12 || data.len() > 0xfffe {
            return Err(Errno::EINVAL);
        }
        let _guard = BUS.lock();
        self.select()?;
        self.set(1, 0);
        self.set(4, data.len() as u8);
        self.set(5, (data.len() >> 8) as u8);
        self.set(7, 0xa0);
        if self.wait()? & 0x29 != 8 || self.get(2) & 3 != 1 {
            return Err(Errno::EIO);
        }
        let mut packet = [0; 12];
        packet[..cdb.len()].copy_from_slice(cdb);
        for p in packet.as_chunks::<2>().0 {
            // SAFETY: the device requested a 12-byte command packet.
            unsafe { outw(self.base, u16::from_le_bytes([p[0], p[1]])) };
        }
        let mut done = 0;
        loop {
            let status = self.wait()?;
            if status & 0x21 != 0 {
                return Err(Errno::EIO);
            }
            if status & 8 == 0 {
                return if done == data.len() {
                    Ok(())
                } else {
                    Err(Errno::EIO)
                };
            }
            let n = usize::from(u16::from_le_bytes([self.get(4), self.get(5)]));
            if self.get(2) & 3 != 2 || n == 0 || n % 2 != 0 || n > data.len() - done {
                return Err(Errno::EIO);
            }
            for word in data[done..done + n].as_chunks_mut::<2>().0 {
                // SAFETY: bounded by the device's data-in byte count.
                word.copy_from_slice(&unsafe { inw(self.base) }.to_le_bytes());
            }
            done += n;
        }
    }
    fn pause(&self) {
        crate::scheduler::sleep_ms(100);
    }
}
struct Optical<T> {
    transport: T,
    blocks: u64,
    id: u64,
}

impl<T: scsi::Transport + Send + Sync> BlockDevice for Optical<T> {
    fn device_id(&self) -> u64 {
        self.id
    }
    fn block_count(&self) -> u64 {
        self.blocks
    }
    fn block_size(&self) -> usize {
        2048
    }
    fn is_read_only(&self) -> bool {
        true
    }
    fn write_blocks(&self, _: u64, _: &[u8]) -> FsResult<()> {
        Err(Errno::EROFS)
    }
    fn read_blocks(&self, mut start: u64, out: &mut [u8]) -> FsResult<()> {
        if out.is_empty()
            || !out.len().is_multiple_of(2048)
            || start
                .checked_add((out.len() / 2048) as u64)
                .is_none_or(|end| end > self.blocks)
        {
            return Err(Errno::EIO);
        }
        for chunk in out.chunks_mut(32768) {
            scsi::read(&self.transport, start, 2048, chunk)?;
            start += (chunk.len() / 2048) as u64;
        }
        Ok(())
    }
}

fn publish<T: scsi::Transport + Send + Sync + 'static>(transport: T, index: &mut usize) {
    // The drive must keep working after it rejects a command.
    #[cfg(feature = "user-test")]
    assert!(transport.data_in(&[0xff; 10], &mut [0; 8]).is_err());
    if let Ok((blocks, 2048)) = scsi::capacity(&transport) {
        let disk = Optical {
            transport,
            blocks,
            id: new_device_id(),
        };
        if register_device(format!("sr{index}"), Arc::new(disk)).is_ok() {
            crate::kinfo!("atapi: sr{} ({} sectors)", index, blocks);
            *index += 1;
        }
    }
}

pub fn discover() {
    let devices = super::pci::devices();
    let mut index = 0;
    #[cfg(feature = "atapi")]
    for (base, mode) in [(0x1f0, 1), (0x170, 4)] {
        if !devices
            .iter()
            .any(|p| p.class == 1 && p.subclass == 1 && p.prog_if & mode == 0)
        {
            continue;
        }
        for slave in [false, true] {
            let drive = Drive { base, slave };
            if drive.identify().is_ok() {
                publish(drive, &mut index);
            }
        }
    }
    #[cfg(feature = "ahci-atapi")]
    for device in &devices {
        if (device.class, device.subclass, device.prog_if) == (1, 6, 1) {
            super::ahci::discover(device, |drive| publish(drive, &mut index));
        }
    }
}
