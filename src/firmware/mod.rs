//! Device firmware. Requests use relative names, never process file descriptors.
//! Call synchronously from boot or task context, never from interrupts.
use crate::fs::{Errno, InodeKind, ramfs::RamFile, vfs::Vfs};
use alloc::{format, sync::Arc, vec::Vec};

mod cache;
mod worker;
pub use cache::Pin;
#[cfg(not(host_model))]
pub(crate) use worker::start;
pub use worker::{Ticket, request_async};

const MAX_FILE: usize = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidName,
    Missing,
    Untrusted,
    Empty,
    TooLarge,
    ShortRead,
    NoMemory,
    Budget,
    QueueFull,
    Cancelled,
    Io(Errno),
}

impl From<Errno> for Error {
    fn from(e: Errno) -> Self {
        if e == Errno::ENOENT {
            Self::Missing
        } else {
            Self::Io(e)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Firmware(Arc<Vec<u8>>);

impl Firmware {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

fn validate(name: &str) -> Result<(), Error> {
    if name.len() > 255
        || name.split('/').any(|s| {
            matches!(s, "" | "." | "..")
                || !s
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        })
    {
        return Err(Error::InvalidName);
    }
    Ok(())
}

fn read_exact(
    size: u64,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<usize, Errno>,
) -> Result<Firmware, Error> {
    if size == 0 {
        return Err(Error::Empty);
    }
    if size > MAX_FILE as u64 {
        return Err(Error::TooLarge);
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size as usize)
        .map_err(|_| Error::NoMemory)?;
    bytes.resize(size as usize, 0);
    let mut done = 0;
    while done < bytes.len() {
        let n = read(done as u64, &mut bytes[done..])?;
        if n == 0 || n > bytes.len() - done {
            return Err(Error::ShortRead);
        }
        done += n;
    }
    Ok(Firmware(Arc::new(bytes)))
}

fn load(vfs: &Vfs, root: &str, name: &str, early: bool) -> Result<Firmware, Error> {
    validate(name)?;
    let path = format!("{root}/{name}");
    // Only traverse root-controlled directories. Reject symlinks at every level.
    for end in path
        .match_indices('/')
        .skip(1)
        .map(|(i, _)| i)
        .chain([path.len()])
    {
        let stat = vfs.lstat(&path[..end])?;
        let kind = if end == path.len() {
            InodeKind::File
        } else {
            InodeKind::Directory
        };
        if stat.kind != kind || stat.permissions.uid != 0 || stat.permissions.mode & 0o022 != 0 {
            return Err(Error::Untrusted);
        }
    }
    let inode = vfs.lookup(&path)?;
    if early {
        let ram = inode
            .as_any()
            .downcast_ref::<RamFile>()
            .ok_or(Error::Untrusted)?;
        let image = ram.snapshot();
        return read_exact(image.bytes().len() as u64, |_, dst| {
            dst.copy_from_slice(image.bytes());
            Ok(dst.len())
        });
    }
    read_exact(inode.stat().size, |offset, dst| inode.read_at(offset, dst))
}

#[cfg(not(host_model))]
pub fn request(name: &str) -> Result<Firmware, Error> {
    static CACHE: cache::Cache = cache::Cache::new();
    CACHE.get(name, || {
        cache::providers(&crate::fs::VFS, name, crate::scheduler::current().is_some())
    })
}

#[cfg(test)]
mod tests;

#[cfg(feature = "firmware-test")]
pub fn early_test() {
    let fw = request("test/early.bin").expect("early firmware");
    assert_eq!(fw.as_bytes(), b"saeos-fw-test");
    crate::kinfo!("firmware: early fixture PASS");
    let ticket = request_async("test/early.bin", |result| {
        assert!(matches!(result, Err(Error::Cancelled)));
        crate::kinfo!("firmware: cancellation PASS");
    })
    .unwrap();
    assert!(ticket.cancel());
    request_async("test/early.bin", move |result| {
        assert!(Arc::ptr_eq(&fw.0, &result.unwrap().0));
        crate::kinfo!("firmware: deferred fixture PASS");
        crate::arch::x86_64::qemu::exit(true);
    })
    .unwrap();
}
