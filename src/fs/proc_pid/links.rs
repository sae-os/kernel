//! `cwd`, `exe` and `fd/`: links to what a process uses. Following one gives
//! the object itself, so a deleted file that is still open can be opened.
//! Only the same user and root may do so, see [`accessible`].

use super::files::Target;
use crate::fs::credentials::{Credentials, Permissions};
use crate::fs::file::{Fd, FileTable, OpenFile, OpenFlags};
use crate::fs::inode::{DirEntry, Inode, InodeKind, NamedInode, Stat};
use crate::fs::kernel::VFS;
use crate::fs::{Errno, FsResult};
use crate::process::ProcessControlBlock;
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
            .get(fd)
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
                    .and_then(|files| files.get(fd))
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
            .get(fd)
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
