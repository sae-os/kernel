//! The kernel log as files, both as in Linux:
//!
//! - `/dev/kmsg` ([`DevKmsg`]): each read returns one record with its
//!   metadata, each open has its own position, and writing adds a message.
//! - `/proc/kmsg` ([`ProcKmsg`]): reading takes messages out of one shared
//!   queue, which `syslog(2)` also reads.

use super::credentials::Credentials;
use super::errno::{Errno, FsResult};
use super::file::{OpenFlags, Whence};
use super::inode::{Inode, Stat};
use super::readiness::*;
use crate::klog::{self, Cursor, Read, Record, Text};
use crate::sync::IrqSpinMutex;
use alloc::string::String;
use alloc::sync::Arc;
use core::any::Any;

/// Most bytes one read of `/proc/kmsg` returns.
pub const MAX_CONSUME: usize = 8192;
/// Longest message one write may carry.
const MAX_WRITE: usize = 1024;

/// One open of `/dev/kmsg`.
pub struct DevKmsg {
    stat: Stat,
    next: IrqSpinMutex<Cursor>,
}

impl DevKmsg {
    /// The file mode decides who may write. Reading is open to everyone
    /// unless `kernel.dmesg_restrict` is set, whatever the mode says.
    pub fn open(
        stat: Stat,
        flags: OpenFlags,
        credentials: &Credentials,
    ) -> FsResult<Arc<dyn Inode>> {
        if flags.contains(OpenFlags::READ) && klog::restricted() && !credentials.can_syslog() {
            return Err(Errno::EPERM);
        }
        Ok(Arc::new(Self {
            stat,
            next: IrqSpinMutex::new(klog::oldest()),
        }))
    }
}

impl Inode for DevKmsg {
    fn stat(&self) -> Stat {
        self.stat
    }

    fn is_stream(&self) -> bool {
        true
    }

    fn supports_nonblocking(&self) -> bool {
        true
    }

    fn read_stream(&self, buffer: &mut [u8], nonblocking: bool) -> FsResult<usize> {
        let mut text = Text::new();
        let (seq, meta) = super::local::wait(nonblocking, || {
            klog::expect_reader();
            match klog::read(&mut self.next.lock(), &mut text) {
                Read::Empty => Ok(None),
                // Reported once: the position is now the oldest record left.
                Read::Overrun => Err(Errno::EPIPE),
                Read::Record { seq, meta } => Ok(Some((seq, meta))),
            }
        })?;
        let mut line = String::new();
        let _ = Record {
            seq,
            meta,
            text: text.as_str(),
        }
        .write_extended(&mut line);
        // The record is skipped then, as in Linux.
        let out = buffer.get_mut(..line.len()).ok_or(Errno::EINVAL)?;
        out.copy_from_slice(line.as_bytes());
        Ok(line.len())
    }

    fn write_stream(&self, bytes: &[u8], _nonblocking: bool) -> FsResult<usize> {
        if bytes.len() > MAX_WRITE {
            return Err(Errno::EINVAL);
        }
        klog::log_from_program(&String::from_utf8_lossy(bytes));
        Ok(bytes.len())
    }

    fn seek(&self, offset: i64, whence: Whence) -> Option<FsResult<u64>> {
        Some(match (offset, whence) {
            (_, Whence::Current) => Err(Errno::EINVAL),
            (0, Whence::Set) => Ok(klog::oldest()),
            (0, Whence::End) => Ok(klog::end()),
            (0, Whence::Data) => Ok(klog::since_clear()),
            _ => Err(Errno::ESPIPE),
        })
        .map(|cursor| {
            cursor.map(|cursor| {
                *self.next.lock() = cursor;
                0
            })
        })
    }

    fn poll_events(&self) -> i16 {
        klog::expect_reader();
        let next = self.next.lock().seq;
        if next < klog::oldest().seq {
            POLLIN | POLLERR | POLLPRI
        } else if next < klog::end().seq {
            POLLIN
        } else {
            0
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `/proc/kmsg`. Every open shares the one position.
#[cfg(feature = "procfs")]
pub struct ProcKmsg(pub Stat);

#[cfg(feature = "procfs")]
impl Inode for ProcKmsg {
    fn stat(&self) -> Stat {
        self.0
    }

    fn open(&self, _: OpenFlags, credentials: &Credentials) -> FsResult<Option<Arc<dyn Inode>>> {
        if credentials.can_syslog() {
            Ok(None)
        } else {
            Err(Errno::EPERM)
        }
    }

    fn is_stream(&self) -> bool {
        true
    }

    fn seekable(&self) -> bool {
        false
    }

    fn supports_nonblocking(&self) -> bool {
        true
    }

    fn read_stream(&self, buffer: &mut [u8], nonblocking: bool) -> FsResult<usize> {
        consume(buffer, nonblocking)
    }

    fn write_stream(&self, _bytes: &[u8], _nonblocking: bool) -> FsResult<usize> {
        Err(Errno::EIO)
    }

    fn poll_events(&self) -> i16 {
        klog::expect_reader();
        if klog::has_unread() { POLLIN } else { 0 }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Take messages from the shared queue, waiting for the first one.
pub fn consume(buffer: &mut [u8], nonblocking: bool) -> FsResult<usize> {
    if buffer.is_empty() {
        return Ok(0);
    }
    // Interrupts are off while messages are taken.
    let length = buffer.len().min(MAX_CONSUME);
    let buffer = &mut buffer[..length];
    super::local::wait(nonblocking, || {
        klog::expect_reader();
        Ok(Some(klog::consume(buffer)).filter(|count| *count != 0))
    })
}
