//! Read-only SCSI commands shared by removable storage transports.
use crate::fs::{Errno, FsResult};

pub trait Transport {
    fn data_in(&self, cdb: &[u8], data: &mut [u8]) -> FsResult<()>;
    /// Wait about 100 ms for a drive that is becoming ready.
    fn pause(&self);
}

const NOT_READY: u8 = 2;
const UNIT_ATTENTION: u8 = 6;
const NO_MEDIUM: u8 = 0x3a;

/// Read the block count and size. Every reset raises a unit attention, and
/// physical media may need seconds to spin up, so retry both.
pub fn capacity(device: &impl Transport) -> FsResult<(u64, usize)> {
    let mut reply = [0; 8];
    for _ in 0..50 {
        if device
            .data_in(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], &mut reply)
            .is_ok()
        {
            let last = u32::from_be_bytes(reply[..4].try_into().unwrap());
            let size = u32::from_be_bytes(reply[4..].try_into().unwrap());
            if last == u32::MAX || !matches!(size, 512 | 1024 | 2048 | 4096) {
                return Err(Errno::EINVAL);
            }
            return Ok((u64::from(last) + 1, size as usize));
        }
        let mut sense = [0; 18];
        device.data_in(&[3, 0, 0, 0, 18, 0], &mut sense)?;
        match sense[2] & 15 {
            UNIT_ATTENTION => {}
            NOT_READY if sense[12] != NO_MEDIUM => device.pause(),
            _ => break,
        }
    }
    Err(Errno::EIO)
}

pub fn read(
    device: &impl Transport,
    start: u64,
    block_size: usize,
    out: &mut [u8],
) -> FsResult<()> {
    if out.is_empty() || !out.len().is_multiple_of(block_size) {
        return Err(Errno::EINVAL);
    }
    let mut cdb = [0; 10];
    cdb[0] = 0x28;
    cdb[2..6].copy_from_slice(&u32::try_from(start).map_err(|_| Errno::EIO)?.to_be_bytes());
    cdb[7..9].copy_from_slice(
        &u16::try_from(out.len() / block_size)
            .map_err(|_| Errno::EINVAL)?
            .to_be_bytes(),
    );
    device.data_in(&cdb, out)
}
