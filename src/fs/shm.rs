//! Memory that processes share through a descriptor: `memfd_create`, and the
//! files of `/dev/shm`, which `shm_open` uses. Unlike the pages of a ramfs
//! file, these can be mapped shared and writable.

use super::credentials::{Credentials, Permissions};
use super::inode::{DeviceMapping, InodeKind};
use super::lock::Mutex;
use super::{Errno, FsResult, Inode, Stat};
use crate::mm::dma::{DmaBuffer, DmaConstraints};
use alloc::string::String;
use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicUsize, Ordering};

pub(super) const SHM_BUDGET: usize = 128 * 1024 * 1024;
pub(crate) const SHM_MAX: usize = 32 * 1024 * 1024;
static CHARGED: AtomicUsize = AtomicUsize::new(0);

struct Charge(usize);

impl Drop for Charge {
    fn drop(&mut self) {
        CHARGED.fetch_sub(self.0, Ordering::Release);
    }
}

struct Backing {
    data: DmaBuffer,
    _charge: Charge,
}

impl Backing {
    fn allocate(length: usize) -> FsResult<Arc<Self>> {
        if !(1..=SHM_MAX).contains(&length) {
            return Err(Errno::EINVAL);
        }
        let charge = length.next_multiple_of(4096);
        CHARGED
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |used| {
                used.checked_add(charge)
                    .filter(|&total| total <= SHM_BUDGET)
            })
            .map_err(|_| Errno::ENOSPC)?;
        let charge = Charge(charge);
        let data = DmaBuffer::new_scatter(length, DmaConstraints::below(1 << 47))
            .map_err(|_| Errno::ENOMEM)?;
        Ok(Arc::new(Self {
            data,
            _charge: charge,
        }))
    }
}

struct ShmInner {
    backing: Option<Arc<Backing>>,
    length: usize,
}

impl ShmInner {
    const EMPTY: Self = Self {
        backing: None,
        length: 0,
    };
}

pub(crate) struct SharedMemory {
    /// What `/proc` shows for memory without a path.
    name: Option<String>,
    ino: u64,
    fs_id: u64,
    mtime_ns: u64,
    inner: Mutex<ShmInner>,
    permissions: Mutex<Permissions>,
}

impl SharedMemory {
    /// `memfd_create`: memory that only its descriptors can reach.
    pub fn anonymous(name: String, owner: &Credentials) -> Arc<Self> {
        Arc::new(Self {
            name: Some(name),
            ino: 0,
            fs_id: 0,
            mtime_ns: 0,
            inner: Mutex::new(ShmInner::EMPTY),
            permissions: Mutex::new(Permissions::new(owner.uid, owner.gid, 0o600)),
        })
    }

    /// A file in `/dev/shm`.
    pub fn file(fs_id: u64, ino: u64, mtime_ns: u64, permissions: Permissions) -> Arc<Self> {
        Arc::new(Self {
            name: None,
            ino,
            fs_id,
            mtime_ns,
            inner: Mutex::new(ShmInner::EMPTY),
            permissions: Mutex::new(permissions),
        })
    }

    fn resize_locked(inner: &mut ShmInner, new_length: usize) -> FsResult<()> {
        if new_length > SHM_MAX {
            return Err(Errno::EINVAL);
        }
        if new_length == 0 {
            inner.backing = None;
            inner.length = 0;
            return Ok(());
        }
        let need_alloc = inner
            .backing
            .as_ref()
            .is_none_or(|b| b.data.len() < new_length);
        if need_alloc {
            let new_backing = Backing::allocate(new_length)?;
            if let Some(old) = &inner.backing {
                let copy_len = inner.length.min(new_length);
                if copy_len != 0 {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            old.data.as_ptr(),
                            new_backing.data.as_ptr(),
                            copy_len,
                        );
                    }
                }
            }
            inner.backing = Some(new_backing);
        } else if new_length > inner.length
            && let Some(backing) = &inner.backing
        {
            unsafe {
                core::ptr::write_bytes(
                    backing.data.as_ptr().add(inner.length),
                    0,
                    new_length - inner.length,
                );
            }
        }
        inner.length = new_length;
        Ok(())
    }
}

impl Inode for SharedMemory {
    fn label(&self) -> String {
        match &self.name {
            Some(name) => alloc::format!("/memfd:{name} (deleted)"),
            None => String::from("/dev/shm/ (deleted)"),
        }
    }

    fn stat(&self) -> Stat {
        let length = self.inner.lock().length;
        Stat {
            ino: self.ino,
            fs_id: self.fs_id,
            kind: InodeKind::File,
            size: length as u64,
            nlink: self.name.is_none().into(),
            mtime_ns: self.mtime_ns,
            rdev: 0,
            permissions: self.permissions(),
        }
    }

    fn permissions(&self) -> Permissions {
        *self.permissions.lock()
    }

    fn update_permissions(
        &self,
        change: &dyn Fn(&mut Permissions) -> FsResult<()>,
    ) -> FsResult<()> {
        change(&mut self.permissions.lock())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> FsResult<usize> {
        let inner = self.inner.lock();
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= inner.length || buf.is_empty() {
            return Ok(0);
        }
        let Some(backing) = &inner.backing else {
            return Ok(0);
        };
        let count = buf.len().min(inner.length - off);
        unsafe {
            core::ptr::copy_nonoverlapping(backing.data.as_ptr().add(off), buf.as_mut_ptr(), count);
        }
        Ok(count)
    }

    fn write_at(&self, offset: u64, buf: &[u8]) -> FsResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let off = usize::try_from(offset).map_err(|_| Errno::EINVAL)?;
        let end = off.checked_add(buf.len()).ok_or(Errno::EINVAL)?;
        let mut inner = self.inner.lock();
        if end > inner.length {
            Self::resize_locked(&mut inner, end)?;
        }
        let backing = inner.backing.as_ref().ok_or(Errno::EIO)?;
        unsafe {
            core::ptr::copy_nonoverlapping(buf.as_ptr(), backing.data.as_ptr().add(off), buf.len());
        }
        Ok(buf.len())
    }

    fn truncate(&self, size: u64) -> FsResult<()> {
        let new_length = usize::try_from(size).map_err(|_| Errno::EINVAL)?;
        let mut inner = self.inner.lock();
        Self::resize_locked(&mut inner, new_length)
    }

    fn mmap(&self, offset: u64, length: u64) -> FsResult<DeviceMapping> {
        const PAGE: usize = 4096;
        let inner = self.inner.lock();
        let end = offset.checked_add(length).ok_or(Errno::EINVAL)?;
        if inner.length == 0 || end > inner.length.next_multiple_of(PAGE) as u64 {
            return Err(Errno::EINVAL);
        }
        let backing = inner.backing.as_ref().ok_or(Errno::EINVAL)?;
        let first = offset as usize / PAGE;
        let count = (length as usize).div_ceil(PAGE);
        let frames = backing.data.scattered_frames().ok_or(Errno::EIO)?;
        Ok(DeviceMapping {
            physical: 0,
            frames: Some(
                frames[first..first + count]
                    .iter()
                    .map(|frame| frame.0)
                    .collect(),
            ),
            write_combining: false,
            uncacheable: false,
            dontfork: false,
            owner: Some(backing.clone()),
        })
    }
}
