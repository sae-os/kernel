use super::format::{self, Memory, State, Task};
use super::links::{Descriptors, Link, Maps, ProcessLink};
use crate::fs::credentials::{Credentials, Permissions};
use crate::fs::file::OpenFlags;
use crate::fs::inode::{DirEntry, Inode, InodeKind, Stat};
use crate::fs::procfs::Dynamic;
use crate::fs::{Errno, FsResult};
use crate::mm::vma::{PAGE_SIZE, RegionKind};
use crate::process::{ProcessControlBlock, ProcessTable};
use crate::scheduler::{PROCESSES, with_scheduler};
use crate::sync::SleepMutex;
use crate::task::{AddressSpaceId, ModeTicks, ProcessId, Scheduler, TaskId, TaskState};
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;

/// Which process or thread an inode is about.
#[derive(Clone, Copy)]
pub(super) struct Target {
    process: ProcessId,
    /// Tells the process from a later one with the same number.
    serial: TaskId,
    number: u64,
    /// The thread called `number`, unless that is the first one. The first
    /// may be replaced (`execve`) or have exited, and stays the target.
    thread: Option<TaskId>,
    /// The whole process, not just the thread.
    group: bool,
}

impl Target {
    /// What `number` means at present.
    fn find(processes: &ProcessTable, number: u64, group: bool) -> Option<Self> {
        let first = processes.process(ProcessId(number));
        let process = first.or_else(|| {
            processes
                .iter()
                .find(|process| process.thread(number).is_some())
        })?;
        Some(Self {
            process: process.id,
            serial: process.serial,
            number,
            thread: first.is_none().then(|| process.thread(number)).flatten(),
            group,
        })
    }

    fn process(self, processes: &mut ProcessTable) -> FsResult<&mut ProcessControlBlock> {
        processes
            .process_mut(self.process)
            .filter(|process| {
                process.serial == self.serial
                    && (self.thread.is_none() || process.thread(self.number) == self.thread)
            })
            .ok_or(Errno::ESRCH)
    }

    /// Run `read` on the process, if it still exists.
    pub(super) fn with<T>(self, read: impl FnOnce(&mut ProcessControlBlock) -> T) -> FsResult<T> {
        self.process(&mut PROCESSES.lock()).map(read)
    }

    /// An inode number no other target or file has.
    pub(super) fn ino(self, file: u64) -> u64 {
        let task = self.thread.unwrap_or(self.serial).0;
        task << 24 | u64::from(self.group) << 23 | file
    }

    pub(super) fn is_current(self) -> bool {
        crate::scheduler::current_process() == Some(self.process)
    }

    /// Root owns the files of a private process, except the directories that
    /// anyone may read.
    pub(super) fn stat(self, fs_id: u64, file: u64, kind: InodeKind, mode: u16) -> Stat {
        let open = kind == InodeKind::Directory && mode == 0o555;
        let (uid, gid) = self
            .with(|process| {
                if process.private && !open {
                    (0, 0)
                } else {
                    (process.credentials.uid, process.credentials.gid)
                }
            })
            .unwrap_or_default();
        Stat {
            ino: self.ino(file),
            fs_id,
            kind,
            size: 0,
            nlink: if kind == InodeKind::Directory { 2 } else { 1 },
            mtime_ns: 0,
            rdev: 0,
            permissions: Permissions::new(uid, gid, mode),
        }
    }

    fn describe(self) -> FsResult<Task> {
        let (mut task, space) = with_scheduler(|scheduler| {
            let mut processes = PROCESSES.lock();
            let process = self.process(&mut processes)?;
            Ok((self.copy(scheduler, process), space_of(process)))
        })?;
        if !task.kernel
            && let Some((terminal, foreground)) =
                crate::fs::pty::controlling_terminal(ProcessId(task.session))
        {
            task.terminal = terminal;
            task.foreground = foreground.map(|group| group.0);
        }
        task.memory = space.and_then(measure);
        Ok(task)
    }

    fn copy(self, scheduler: &mut Scheduler, process: &mut ProcessControlBlock) -> Task {
        let now = crate::time::now_ns();
        let thread = process.thread(self.number);
        let record = thread.and_then(|thread| scheduler.task(thread));
        let exited = process.exit_status.is_some();
        let state = match record.map(|task| task.state()) {
            _ if exited => State::Zombie,
            None | Some(TaskState::Exited) => State::Zombie,
            Some(TaskState::Blocked) if process.stopped => State::Stopped,
            Some(TaskState::Blocked) => State::Sleeping,
            Some(TaskState::New | TaskState::Ready | TaskState::Running) => State::Running,
        };
        let kernel = process.name.is_none();
        let name = match (&process.name, record) {
            (Some(name), _) => name.to_string(),
            (None, Some(task)) => task.name.to_string(),
            (None, None) => String::new(),
        };
        let nice = record.map_or(0, |task| task.scheduler_entity.nice);
        let cpu = record.map_or(0, |task| task.last_cpu);
        let pending = record.map_or(0, |task| task.pending_signals);
        let blocked = record.map_or(0, |task| task.signal_mask);
        let (time, started_at) = if self.group {
            let mut runtime = 0u64;
            let mut ticks = ModeTicks::default();
            for task in process.threads.iter().filter_map(|&id| scheduler.task(id)) {
                runtime = runtime.saturating_add(task.cpu_time_ns(now));
                ticks.add(task.mode_ticks);
            }
            (process.cpu_time(runtime, ticks), process.started_at)
        } else {
            thread
                .and_then(|thread| scheduler.task_mut(thread))
                .map(|task| (task.cpu_time(now), task.started_at))
                .unwrap_or((Default::default(), process.started_at))
        };
        let (ignored, caught) = process.signals.dispositions();
        let credentials = &process.credentials;
        let of_job = |id: ProcessId| if kernel { 0 } else { id.0 };
        Task {
            number: self.number,
            group: self.group,
            process: process.id.0,
            name,
            state,
            kernel,
            executed: process.has_execed,
            parent: process.parent.map_or(0, |parent| parent.0),
            process_group: of_job(process.job.group),
            session: of_job(process.job.session),
            terminal: 0,
            foreground: None,
            real_uid: credentials.real_uid,
            uid: credentials.uid,
            saved_uid: credentials.saved_uid,
            gid: credentials.gid,
            groups: credentials.groups.clone(),
            umask: process.file_creation_mask,
            descriptors: if exited { 0 } else { process.files.capacity() },
            threads: process.threads.len().max(1),
            nice,
            cpu,
            started_at,
            time,
            children_time: process.children_time,
            pending,
            process_pending: process.signals.pending(),
            blocked,
            ignored,
            caught,
            memory: None,
        }
    }
}

/// The address space, until exit.
fn space_of(process: &ProcessControlBlock) -> Option<AddressSpaceId> {
    process
        .address_space
        .filter(|_| process.exit_status.is_none())
}

fn measure(space: AddressSpaceId) -> Option<Memory> {
    crate::mm::address_space::with_owned_mut(space, |owned| {
        let mut memory = Memory::default();
        for region in owned.map.regions() {
            let pages = (region.end - region.start) / PAGE_SIZE;
            let resident = owned.space.resident_pages(region.start, region.end);
            let protection = region.protection;
            memory.size += pages;
            match region.kind {
                RegionKind::Vvar | RegionKind::Vdso | RegionKind::Device { .. } => continue,
                RegionKind::Stack => memory.stack += pages,
                RegionKind::Image(0) if protection.execute => memory.text += pages,
                _ if protection.execute => memory.library += pages,
                _ if protection.write => memory.data += pages,
                _ => {}
            }
            memory.resident += resident;
            if matches!(region.kind, RegionKind::Image(_)) && !protection.write {
                memory.resident_file += resident;
            }
        }
        memory
    })
    .ok()
}

/// The numbers under which the current task sees itself.
fn current() -> FsResult<(u64, u64)> {
    let process = crate::scheduler::current_process().ok_or(Errno::ENOENT)?;
    Ok((process.0, crate::scheduler::current_number()))
}

/// The entries of `/proc` that come and go.
pub struct Processes;

const SELF: u64 = 0;
const THREAD_SELF: u64 = 1;

impl Dynamic for Processes {
    fn lookup(&self, fs_id: u64, name: &str) -> FsResult<Arc<dyn Inode>> {
        match name {
            "self" => return Ok(Arc::new(SelfLink { fs_id, key: SELF })),
            "thread-self" => {
                return Ok(Arc::new(SelfLink {
                    fs_id,
                    key: THREAD_SELF,
                }));
            }
            _ => {}
        }
        let number = parse_number(name)?;
        let target = Target::find(&PROCESSES.lock(), number, true).ok_or(Errno::ENOENT)?;
        Ok(Arc::new(PidDirectory { fs_id, target }))
    }

    fn entries(&self) -> Vec<(u64, DirEntry)> {
        let link = |name: &str, key| {
            let entry = DirEntry {
                name: name.to_string(),
                ino: key + 1,
                kind: InodeKind::Symlink,
            };
            (key, entry)
        };
        let mut entries = alloc::vec![link("self", SELF), link("thread-self", THREAD_SELF)];
        let mut targets: Vec<Target> = {
            let processes = PROCESSES.lock();
            processes
                .iter()
                .filter_map(|process| Target::find(&processes, process.id.0, true))
                .collect()
        };
        targets.sort_unstable_by_key(|target| target.number);
        // Every number is at least 1.
        entries.extend(
            targets
                .iter()
                .map(|target| (THREAD_SELF + target.number, target.directory_entry())),
        );
        entries
    }
}

impl Target {
    fn directory_entry(self) -> DirEntry {
        DirEntry {
            name: self.number.to_string(),
            ino: self.ino(File::Directory as u64),
            kind: InodeKind::Directory,
        }
    }
}

/// A number as a file name: no sign and no leading zero.
fn parse_number(name: &str) -> FsResult<u64> {
    name.parse()
        .ok()
        .filter(|number: &u64| *number > 0 && number.to_string() == name)
        .ok_or(Errno::ENOENT)
}

/// `/proc/self` and `/proc/thread-self`.
struct SelfLink {
    fs_id: u64,
    key: u64,
}

impl Inode for SelfLink {
    fn stat(&self) -> Stat {
        Stat {
            ino: self.key + 1,
            fs_id: self.fs_id,
            kind: InodeKind::Symlink,
            size: 0,
            nlink: 1,
            mtime_ns: 0,
            rdev: 0,
            permissions: Permissions::root(0o777),
        }
    }

    fn readlink(&self) -> FsResult<String> {
        let (process, thread) = current()?;
        Ok(if self.key == SELF {
            process.to_string()
        } else {
            alloc::format!("{process}/task/{thread}")
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum File {
    Directory,
    Tasks,
    Cmdline,
    Comm,
    Stat,
    Statm,
    Status,
    Cwd,
    Exe,
    Descriptors,
    Maps,
}

/// The files of a process and of each of its threads.
const FILES: [(&str, File); 5] = [
    ("cmdline", File::Cmdline),
    ("comm", File::Comm),
    ("stat", File::Stat),
    ("statm", File::Statm),
    ("status", File::Status),
];

/// `/proc/<pid>` or `/proc/<pid>/task/<tid>`.
struct PidDirectory {
    fs_id: u64,
    target: Target,
}

impl Inode for PidDirectory {
    fn stat(&self) -> Stat {
        self.target.stat(
            self.fs_id,
            File::Directory as u64,
            InodeKind::Directory,
            0o555,
        )
    }

    fn lookup(&self, name: &str) -> FsResult<Arc<dyn Inode>> {
        let Self { fs_id, target } = *self;
        target.with(|_| ()).map_err(|_| Errno::ENOENT)?;
        if name == "task" && target.group {
            return Ok(Arc::new(TaskDirectory { fs_id, target }));
        }
        let link = |link, file| {
            Ok(Arc::new(ProcessLink {
                fs_id,
                target,
                link,
                ino: file as u64,
            }) as Arc<dyn Inode>)
        };
        match name {
            "cwd" => return link(Link::Cwd, File::Cwd),
            "exe" => return link(Link::Exe, File::Exe),
            "fd" => {
                return Ok(Arc::new(Descriptors {
                    fs_id,
                    target,
                    ino: File::Descriptors as u64,
                }));
            }
            "maps" => {
                return Ok(Arc::new(Maps {
                    fs_id,
                    target,
                    ino: File::Maps as u64,
                    opened: None,
                }));
            }
            _ => {}
        }
        let (_, file) = FILES
            .into_iter()
            .find(|(own, _)| *own == name)
            .ok_or(Errno::ENOENT)?;
        Ok(Arc::new(PidFile {
            fs_id,
            target,
            file,
            contents: None,
        }))
    }

    fn entries(&self) -> FsResult<Vec<DirEntry>> {
        self.target.with(|_| ()).map_err(|_| Errno::ENOENT)?;
        let entry = |name: &str, file, kind| DirEntry {
            name: name.to_string(),
            ino: self.target.ino(file as u64),
            kind,
        };
        let mut entries: Vec<DirEntry> = FILES
            .into_iter()
            .map(|(name, file)| entry(name, file, InodeKind::File))
            .collect();
        entries.extend([
            entry("cwd", File::Cwd, InodeKind::Symlink),
            entry("exe", File::Exe, InodeKind::Symlink),
            entry("fd", File::Descriptors, InodeKind::Directory),
            entry("maps", File::Maps, InodeKind::File),
        ]);
        if self.target.group {
            entries.push(entry("task", File::Tasks, InodeKind::Directory));
        }
        Ok(entries)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `/proc/<pid>/task`.
struct TaskDirectory {
    fs_id: u64,
    target: Target,
}

impl TaskDirectory {
    fn thread(&self, number: u64) -> Option<Target> {
        self.target
            .with(|process| {
                let first = number == process.id.0;
                let thread = process.thread(number);
                (first || thread.is_some()).then_some(Target {
                    process: process.id,
                    serial: process.serial,
                    number,
                    thread: thread.filter(|_| !first),
                    group: false,
                })
            })
            .ok()
            .flatten()
    }
}

impl Inode for TaskDirectory {
    fn stat(&self) -> Stat {
        self.target
            .stat(self.fs_id, File::Tasks as u64, InodeKind::Directory, 0o555)
    }

    fn lookup(&self, name: &str) -> FsResult<Arc<dyn Inode>> {
        let target = self.thread(parse_number(name)?).ok_or(Errno::ENOENT)?;
        Ok(Arc::new(PidDirectory {
            fs_id: self.fs_id,
            target,
        }))
    }

    fn entries_from(&self, position: u64) -> FsResult<Vec<(u64, DirEntry)>> {
        let mut numbers = self
            .target
            .with(|process| {
                // The first thread stays listed after its exit, as a zombie.
                let mut numbers = alloc::vec![process.id.0];
                numbers.extend(process.thread_numbers().filter(|&n| n != process.id.0));
                numbers
            })
            .map_err(|_| Errno::ENOENT)?;
        numbers.sort_unstable();
        Ok(numbers
            .into_iter()
            .filter(|&number| number >= position)
            .filter_map(|number| Some((number + 1, self.thread(number)?.directory_entry())))
            .collect())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct PidFile {
    fs_id: u64,
    target: Target,
    file: File,
    /// Of an open file: what reading from the start returned, so that a
    /// reader with a small buffer sees one consistent text.
    contents: Option<SleepMutex<Vec<u8>>>,
}

impl PidFile {
    fn generate(&self) -> FsResult<Vec<u8>> {
        let target = self.target;
        Ok(match self.file {
            File::Stat => format::stat(&target.describe()?),
            File::Statm => format::statm(&target.describe()?),
            File::Status => format::status(&target.describe()?),
            File::Comm => alloc::format!("{}\n", target.describe()?.name).into_bytes(),
            File::Cmdline => target
                .with(|process| process.program.clone())?
                .map_or_else(Vec::new, |program| program.arguments.clone()),
            _ => return Err(Errno::EINVAL),
        })
    }
}

pub(super) fn copy_from(contents: &[u8], offset: u64, buffer: &mut [u8]) -> usize {
    let start = usize::try_from(offset).map_or(contents.len(), |offset| offset.min(contents.len()));
    let count = buffer.len().min(contents.len() - start);
    buffer[..count].copy_from_slice(&contents[start..start + count]);
    count
}

impl Inode for PidFile {
    fn stat(&self) -> Stat {
        self.target
            .stat(self.fs_id, self.file as u64, InodeKind::File, 0o444)
    }

    fn open(&self, _: OpenFlags, _: &Credentials) -> FsResult<Option<Arc<dyn Inode>>> {
        Ok(Some(Arc::new(Self {
            fs_id: self.fs_id,
            target: self.target,
            file: self.file,
            contents: Some(SleepMutex::new(Vec::new())),
        })))
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> FsResult<usize> {
        let Some(contents) = &self.contents else {
            return Ok(copy_from(&self.generate()?, offset, buffer));
        };
        let mut contents = contents.lock();
        if offset == 0 {
            *contents = self.generate()?;
        }
        Ok(copy_from(&contents, offset, buffer))
    }

    /// Root may open the file for writing, but there is nothing to write.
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
