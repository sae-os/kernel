//! `cwd`, `exe` and `fd/`: links to what a process uses. Following one gives
//! the object itself, so a deleted file that is still open can be opened.
//! Only the same user and root may do so, see [`accessible`].

use super::files::{Target, copy_from};
use super::format::{self, Mapping};
use crate::fs::credentials::{Credentials, Permissions};
use crate::fs::file::{Fd, FileTable, OpenFile, OpenFlags};
use crate::fs::inode::{DirEntry, Inode, InodeKind, NamedInode, Stat};
use crate::fs::kernel::VFS;
use crate::fs::{Errno, FsResult};
use crate::mm::vma::RegionKind;
use crate::process::ProcessControlBlock;
use crate::sync::SleepMutex;
use crate::task::AddressSpaceId;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;

/// Distinguishes the inode numbers of descriptors from those of the files.
const DESCRIPTOR: u64 = 1 << 22;

impl Target {
    /// Run `read` on the process if the reader may look into it: itself, root,
    /// or the user whose program it runs, unless it has or had privileges that
    /// the user lacks (`ptrace_may_access` of Linux).
    fn inspect<T>(
        self,
        reader: &Credentials,
        read: impl FnOnce(&mut ProcessControlBlock) -> T,
    ) -> FsResult<T> {
        // Takes the scheduler lock, so before that of the process table.
        let own = self.is_current();
        self.with(|process| {
            let owner = &process.credentials;
            let same_user = [owner.real_uid, owner.uid, owner.saved_uid] == [reader.uid; 3]
                && owner.gid == reader.gid;
            if own || reader.uid == 0 || (same_user && !process.private) {
                Ok(read(process))
            } else {
                Err(Errno::EACCES)
            }
        })?
    }

    fn open_file(self, reader: &Credentials, fd: Fd) -> FsResult<Arc<OpenFile>> {
        self.inspect(reader, |process| process.files.clone())?
            .get_any(fd)
            .map_err(|_| Errno::ENOENT)
    }

    fn descriptors(self) -> FsResult<Arc<FileTable>> {
        self.with(|process| process.files.clone())
            .map_err(|_| Errno::ENOENT)
    }
}

/// What a link shows: the path, if the object is still there.
fn text(inode: &Arc<dyn Inode>, path: Option<&str>) -> String {
    match path {
        None => inode.label(),
        Some(path) if VFS.is_at(&**inode, path) => path.to_string(),
        Some(path) => alloc::format!("{path} (deleted)"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Link {
    Cwd,
    Exe,
    Descriptor(Fd),
}

pub(super) struct ProcessLink {
    pub fs_id: u64,
    pub target: Target,
    pub link: Link,
    pub ino: u64,
}

impl ProcessLink {
    fn object(&self, reader: &Credentials) -> FsResult<(Arc<dyn Inode>, Option<String>)> {
        match self.link {
            Link::Cwd => {
                let path = self.working_directory(reader)?;
                Ok((VFS.at(&path)?, Some(path)))
            }
            Link::Exe => {
                let program = self
                    .target
                    .inspect(reader, |process| process.program.clone())?
                    .ok_or(Errno::ENOENT)?;
                let path = (!program.path.is_empty()).then(|| program.path.clone());
                Ok((program.file.0.clone(), path))
            }
            Link::Descriptor(fd) => {
                let file = self.target.open_file(reader, fd)?;
                Ok((file.node().clone(), file.path.clone()))
            }
        }
    }

    fn working_directory(&self, reader: &Credentials) -> FsResult<String> {
        self.target
            .inspect(reader, |process| {
                process.exit_status.is_none().then(|| process.cwd.clone())
            })?
            .ok_or(Errno::ENOENT)
    }
}

impl Inode for ProcessLink {
    fn stat(&self) -> Stat {
        let mode = match self.link {
            Link::Cwd | Link::Exe => 0o777,
            // How the file is open.
            Link::Descriptor(fd) => {
                let flags = self
                    .target
                    .descriptors()
                    .and_then(|files| files.get_any(fd))
                    .map(|file| file.flags);
                let access = |flag, mode| match flags {
                    Ok(flags) if flags.contains(flag) => mode,
                    _ => 0,
                };
                access(OpenFlags::READ, 0o500) | access(OpenFlags::WRITE, 0o300)
            }
        };
        Stat {
            size: 64,
            ..self
                .target
                .stat(self.fs_id, self.ino, InodeKind::Symlink, mode)
        }
    }

    fn readlink_as(&self, reader: &Credentials) -> FsResult<String> {
        if self.link == Link::Cwd {
            // Only its path is known, not the directory itself.
            let path = self.working_directory(reader)?;
            return Ok(match VFS.at(&path) {
                Ok(_) => path,
                Err(_) => alloc::format!("{path} (deleted)"),
            });
        }
        let (inode, path) = self.object(reader)?;
        Ok(text(&inode, path.as_deref()))
    }

    fn follow(&self, reader: &Credentials) -> FsResult<Option<NamedInode>> {
        self.object(reader).map(Some)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `/proc/<pid>/fd`.
pub(super) struct Descriptors {
    pub fs_id: u64,
    pub target: Target,
    pub ino: u64,
}

impl Inode for Descriptors {
    fn stat(&self) -> Stat {
        let mut stat = self
            .target
            .stat(self.fs_id, self.ino, InodeKind::Directory, 0o500);
        // A process always gets at its own.
        if self.target.is_current()
            && let Ok((uid, gid)) = self
                .target
                .with(|process| (process.credentials.uid, process.credentials.gid))
        {
            stat.permissions = Permissions::new(uid, gid, 0o500);
        }
        stat
    }

    fn lookup(&self, name: &str) -> FsResult<Arc<dyn Inode>> {
        let fd: Fd = name
            .parse()
            .ok()
            .filter(|fd: &Fd| fd.to_string() == name)
            .ok_or(Errno::ENOENT)?;
        self.target
            .descriptors()?
            .get_any(fd)
            .map_err(|_| Errno::ENOENT)?;
        Ok(Arc::new(ProcessLink {
            fs_id: self.fs_id,
            target: self.target,
            link: Link::Descriptor(fd),
            ino: DESCRIPTOR | u64::from(fd),
        }))
    }

    fn entries_from(&self, position: u64) -> FsResult<Vec<(u64, DirEntry)>> {
        Ok(self
            .target
            .descriptors()?
            .numbers()
            .into_iter()
            .filter(|&fd| u64::from(fd) >= position)
            .map(|fd| {
                let entry = DirEntry {
                    name: fd.to_string(),
                    ino: self.target.ino(DESCRIPTOR | u64::from(fd)),
                    kind: InodeKind::Symlink,
                };
                (u64::from(fd) + 1, entry)
            })
            .collect())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `/proc/<pid>/maps`.
pub(super) struct Maps {
    pub fs_id: u64,
    pub target: Target,
    pub ino: u64,
    /// Of an open file: the address space it was opened for, which access was
    /// checked for. After `execve` there is nothing more to read.
    pub opened: Option<(Option<AddressSpaceId>, SleepMutex<Vec<u8>>)>,
}

impl Maps {
    fn generate(&self, space: Option<AddressSpaceId>) -> FsResult<Vec<u8>> {
        self.target.with(|_| ())?;
        let Some(space) = space else {
            return Ok(Vec::new());
        };
        // Names are only cloned references here, with interrupts off.
        let regions = crate::mm::address_space::with_owned_mut(space, |owned| {
            owned
                .map
                .regions()
                .iter()
                .map(|region| {
                    let image = match region.kind {
                        RegionKind::Image(index) => owned.space.image(index),
                        _ => None,
                    };
                    (*region, image)
                })
                .collect::<Vec<_>>()
        });
        let mut contents = Vec::new();
        for (region, image) in regions.unwrap_or_default() {
            let mut mapping = Mapping {
                start: region.start,
                end: region.end,
                read: region.protection.read,
                write: region.protection.write,
                execute: region.protection.execute,
                shared: matches!(region.kind, RegionKind::Device { .. }),
                ..Mapping::default()
            };
            match region.kind {
                RegionKind::Heap => mapping.name = "[heap]".into(),
                RegionKind::Stack => mapping.name = "[stack]".into(),
                RegionKind::Vvar => mapping.name = "[vvar]".into(),
                RegionKind::Vdso => mapping.name = "[vdso]".into(),
                RegionKind::Image(_) | RegionKind::Anonymous | RegionKind::Device { .. } => {}
            }
            if let Some(image) = image
                && let Some(offset) = image.file_offset(region.start)
            {
                mapping.shared = image.shared;
                mapping.offset = offset;
                let stat = image.file.inode.stat();
                (mapping.device, mapping.ino) = (stat.fs_id, stat.ino);
                mapping.name = text(&image.file.inode, image.file.path.as_deref());
            }
            contents.extend(format::mapping(&mapping));
        }
        Ok(contents)
    }
}

impl Inode for Maps {
    fn stat(&self) -> Stat {
        self.target
            .stat(self.fs_id, self.ino, InodeKind::File, 0o444)
    }

    fn open(&self, _: OpenFlags, reader: &Credentials) -> FsResult<Option<Arc<dyn Inode>>> {
        let space = self.target.inspect(reader, |process| {
            process
                .address_space
                .filter(|_| process.exit_status.is_none())
        })?;
        Ok(Some(Arc::new(Self {
            fs_id: self.fs_id,
            target: self.target,
            ino: self.ino,
            opened: Some((space, SleepMutex::new(Vec::new()))),
        })))
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> FsResult<usize> {
        let (space, contents) = self.opened.as_ref().ok_or(Errno::EACCES)?;
        let mut contents = contents.lock();
        if offset == 0 {
            *contents = self.generate(*space)?;
        }
        Ok(copy_from(&contents, offset, buffer))
    }

    fn write_at(&self, _: u64, _: &[u8]) -> FsResult<usize> {
        Err(Errno::EINVAL)
    }

    fn truncate(&self, _: u64) -> FsResult<()> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
