//! Process ownership foundations.
//!
//! Scheduling remains attached to TCBs. This module owns only process-wide
//! identity, address-space association, children, exit status, and the list
//! of threads belonging to a process. User-mode creation is intentionally not
//! part of this layer yet.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::fs::{Errno, FileTable};
use crate::pid::PidAllocator;
use crate::task::{AddressSpaceId, CpuTime, ExitStatus, ModeTicks, ProcessId, TaskId};

/// The process init runs in.
pub const INIT_PID: ProcessId = ProcessId(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub session: ProcessId,
    pub group: ProcessId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessError {
    UnknownProcess,
    DuplicateThread,
    AlreadyExited,
    NotExited,
    DuplicateWaiter,
    UnknownWaiter,
    /// Every number below `kernel.pid_max` is in use.
    NoFreeNumber,
}

#[path = "process/signals.rs"]
pub mod signals;
use signals::{SIGCHLD, SIGCONT, SIGHUP, SIGINT, SIGKILL, SIGWINCH, Signals, is_stop_signal};

#[cfg(not(host_model))]
#[derive(Clone)]
pub(crate) struct SavedSignal {
    pub frame: crate::arch::x86_64::syscall::UserFrame,
    pub fpu: crate::task::FpuState,
    pub mask: u64,
}

#[cfg(not(host_model))]
impl core::fmt::Debug for SavedSignal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SavedSignal").finish_non_exhaustive()
    }
}

/// What `execve` was given.
#[derive(Debug)]
pub struct Program {
    /// Where the file was found, without symbolic links.
    pub path: String,
    pub file: ProgramFile,
    /// The arguments, each followed by a NUL byte.
    pub arguments: Vec<u8>,
}

pub struct ProgramFile(pub Arc<dyn crate::fs::Inode>);

impl core::fmt::Debug for ProgramFile {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("ProgramFile")
    }
}

/// The name a process gets from executing `path`: its last component, cut to
/// 15 bytes as in Linux.
pub fn program_name(path: &str) -> &str {
    let name = path.trim_end_matches('/');
    let name = name.rsplit('/').next().unwrap_or(name);
    let mut end = name.len().min(15);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    &name[..end]
}

#[derive(Debug)]
pub struct ProcessControlBlock {
    pub id: ProcessId,
    /// The task that was its first thread. Unlike `id`, never used again.
    pub serial: TaskId,
    pub parent: Option<ProcessId>,
    pub address_space: Option<AddressSpaceId>,
    pub children: Vec<ProcessId>,
    pub exit_status: Option<ExitStatus>,
    /// Set by `exit_group` or a fatal signal so all sibling threads terminate.
    pub group_exit_status: Option<ExitStatus>,
    /// Set while `execve` is tearing down all sibling threads except this leader.
    pub exec_leader: Option<TaskId>,
    /// Threads currently attached to this process (removed when reaped).
    pub threads: Vec<TaskId>,
    /// What userspace calls each of `threads` (`gettid`), in the same order.
    numbers: Vec<u64>,
    pub retired_cpu_ns: u64,
    pub retired_ticks: ModeTicks,
    /// The last result of [`cpu_time`](Self::cpu_time).
    reported_time: CpuTime,
    /// CPU time of the children it has waited for, and of theirs.
    pub children_time: CpuTime,
    /// When the process was created, in time since boot.
    pub started_at: u64,
    /// The name of the program (`comm`), at most 15 bytes, kept after exit.
    /// `None` for kernel tasks, which go by the name of the task.
    pub name: Option<Arc<str>>,
    /// The program it runs, until exit. `None` for kernel tasks.
    pub program: Option<Arc<Program>>,
    /// Live threads that have not yet entered `exit_thread`. Process-wide
    /// teardown (closing files, marking zombie, waking parent) runs when this
    /// transitions `1 -> 0`.
    pub live_threads: usize,
    pub child_waiters: Vec<TaskId>,
    pub references: usize,
    /// Open files. Shared through `Arc` so file I/O happens outside the
    /// (interrupt-disabling) process-table lock.
    pub files: Arc<FileTable>,
    /// Current directory, an absolute path normalized by the VFS.
    pub cwd: String,
    pub credentials: crate::fs::credentials::Credentials,
    pub file_creation_mask: u16,
    pub job: Job,
    pub has_execed: bool,
    /// Only root may look into it, because it has or had privileges that its
    /// user lacks (not `dumpable` in Linux).
    pub private: bool,
    pub signals: Signals,
    /// True while the process is stopped by a job-control stop signal.
    pub stopped: bool,
    /// Unreported stop signal for `wait4(..., WUNTRACED)`.
    pub stop_signal: Option<i32>,
    /// Unreported continue event for `wait4(..., WCONTINUED)`.
    pub continued: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessSnapshot {
    pub id: ProcessId,
    pub address_space: Option<AddressSpaceId>,
    pub child_count: usize,
    pub thread_count: usize,
    pub exit_status: Option<ExitStatus>,
    pub parent: Option<ProcessId>,
    pub waiter_count: usize,
}

impl ProcessControlBlock {
    fn new(
        id: ProcessId,
        parent: Option<ProcessId>,
        address_space: Option<AddressSpaceId>,
        thread: TaskId,
    ) -> Self {
        Self {
            id,
            serial: thread,
            parent,
            address_space,
            children: Vec::new(),
            exit_status: None,
            group_exit_status: None,
            exec_leader: None,
            threads: alloc::vec![thread],
            numbers: alloc::vec![id.0],
            retired_cpu_ns: 0,
            retired_ticks: ModeTicks::default(),
            reported_time: CpuTime::default(),
            children_time: CpuTime::default(),
            started_at: crate::task::boot_time(),
            name: None,
            program: None,
            live_threads: 1,
            child_waiters: Vec::new(),
            references: 0,
            files: Arc::new(FileTable::new()),
            cwd: String::from("/"),
            credentials: crate::fs::credentials::Credentials::ROOT,
            file_creation_mask: 0,
            job: Job {
                session: id,
                group: id,
            },
            has_execed: false,
            private: false,
            signals: Signals::default(),
            stopped: false,
            stop_signal: None,
            continued: false,
        }
    }

    /// The thread userspace calls `number`.
    pub fn thread(&self, number: u64) -> Option<TaskId> {
        let index = self.numbers.iter().position(|&own| own == number)?;
        Some(self.threads[index])
    }

    pub fn thread_numbers(&self) -> impl Iterator<Item = u64> + '_ {
        self.numbers.iter().copied()
    }

    /// Give `thread`, the only one left, the number of the process, as
    /// `execve` does.
    pub fn make_leader(&mut self, thread: TaskId) {
        debug_assert_eq!(self.threads, [thread]);
        self.numbers = alloc::vec![self.id.0];
    }

    /// Take over the CPU time of a thread that exited.
    pub fn retire(&mut self, runtime: u64, ticks: ModeTicks) {
        self.retired_cpu_ns = self.retired_cpu_ns.saturating_add(runtime);
        self.retired_ticks.add(ticks);
    }

    /// CPU time of the process, given what its present threads used.
    pub fn cpu_time(&mut self, runtime: u64, mut ticks: ModeTicks) -> CpuTime {
        ticks.add(self.retired_ticks);
        ticks.split(
            self.retired_cpu_ns.saturating_add(runtime),
            &mut self.reported_time,
        )
    }

    /// Decrement `live_threads` when a thread enters exit. Returns `true` if
    /// this was the final live thread of the process.
    pub fn mark_thread_exiting(&mut self) -> bool {
        self.live_threads = self.live_threads.saturating_sub(1);
        self.live_threads == 0
    }

    pub fn termination_pending_for(&self, thread_pending: u64, blocked: u64) -> Option<i32> {
        self.signals
            .next_pending_for(thread_pending, blocked)
            .filter(|&signal| {
                let action = self.signals.action(signal);
                action.handler == 0 && !action.ignores(signal) && !is_stop_signal(signal)
            })
    }

    pub fn termination_pending(&self) -> Option<i32> {
        self.signals.next_pending().filter(|&signal| {
            let action = self.signals.action(signal);
            action.handler == 0 && !action.ignores(signal) && !is_stop_signal(signal)
        })
    }
}

/// Target selector for `wait4(pid, ...)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitTarget {
    Any,
    Pid(ProcessId),
    Pgid(ProcessId),
}

/// Options for `wait4(..., options, ...)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitOptions {
    pub no_hang: bool,
    pub untraced: bool,
    pub continued: bool,
}

/// Event returned by `wait4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitEvent {
    Exited(ProcessId, ExitStatus),
    Stopped(ProcessId, i32),
    Continued(ProcessId),
}

pub struct ProcessTable {
    processes: Vec<ProcessControlBlock>,
    pids: PidAllocator,
    /// Address spaces of reaped processes, for the caller to free once the
    /// table lock is released (page-table teardown takes the frame lock).
    released_spaces: Vec<AddressSpaceId>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_targets_only_foreground_groups_with_installed_handlers() {
        let mut table = ProcessTable::new();
        let leader = table.create(None, TaskId(2)).unwrap();
        let background = table.create_child(leader, None, TaskId(3)).unwrap();
        table.set_group(leader, background, background).unwrap();
        let foreground = table.create_child(leader, None, TaskId(4)).unwrap();
        let job = table.process(leader).unwrap().job;
        assert!(table.resize_group(job).is_empty());
        for pid in [foreground, background] {
            table.process_mut(pid).unwrap().signals.set_action(
                SIGWINCH,
                signals::SignalAction {
                    handler: 5,
                    ..Default::default()
                },
            );
        }
        assert_eq!(table.resize_group(job), [TaskId(4)]);
        assert_eq!(
            table.process(foreground).unwrap().signals.next_pending(),
            Some(SIGWINCH)
        );
        assert_eq!(
            table.process(background).unwrap().signals.next_pending(),
            None
        );
    }

    #[test]
    fn sessions_and_groups_are_inherited_and_enforce_membership() {
        let mut table = ProcessTable::new();
        let init = table.create_init(TaskId(1)).unwrap();
        let shell = table.create_child(init, None, TaskId(2)).unwrap();
        assert_eq!(table.create_session(init), Err(Errno::EPERM));
        assert_eq!(table.create_session(shell), Ok(shell));
        let shell_job = Job {
            session: shell,
            group: shell,
        };
        let command = table.create_child(shell, None, TaskId(3)).unwrap();
        assert_eq!(table.process(command).unwrap().job, shell_job);
        assert_eq!(table.set_group(init, shell, shell), Err(Errno::EPERM));
        assert_eq!(table.set_group(command, command, init), Err(Errno::EPERM));
        assert_eq!(table.set_group(shell, command, command), Ok(()));
        let command_job = Job {
            session: shell,
            group: command,
        };
        let descendant = table.create_child(command, None, TaskId(4)).unwrap();
        assert_eq!(table.process(descendant).unwrap().job, command_job);
        table.process_mut(command).unwrap().has_execed = true;
        assert_eq!(table.set_group(shell, command, shell), Err(Errno::EACCES));
        assert_eq!(table.create_session(command), Err(Errno::EPERM));
        assert_eq!(table.interrupt_group(command_job), [TaskId(3), TaskId(4)]);
        assert_eq!(table.process(shell).unwrap().signals.next_pending(), None);
        assert_eq!(
            table.process(descendant).unwrap().signals.next_pending(),
            Some(SIGINT)
        );
        let later = table.create_child(command, None, TaskId(5)).unwrap();
        assert_eq!(table.process(later).unwrap().signals.next_pending(), None);
        table.process_mut(shell).unwrap().signals.set_action(
            SIGINT,
            signals::SignalAction {
                handler: 1,
                ..Default::default()
            },
        );
        let ignored = table.create_child(shell, None, TaskId(6)).unwrap();
        assert_eq!(
            table
                .process(ignored)
                .unwrap()
                .signals
                .action(SIGINT)
                .handler,
            1
        );
        assert!(table.interrupt_group(shell_job).is_empty());
        assert_eq!(
            table.hangup_terminal(command_job),
            [TaskId(2), TaskId(3), TaskId(4), TaskId(5)]
        );
        assert_eq!(table.process(shell).unwrap().termination_pending(), Some(1));
        assert_eq!(table.process(ignored).unwrap().termination_pending(), None);
        assert_eq!(table.process(init).unwrap().termination_pending(), None);
    }

    #[test]
    fn children_inherit_independent_credentials() {
        use crate::fs::credentials::Credentials;

        let mut table = ProcessTable::new();
        let parent = table.create_init(TaskId(1)).unwrap();
        assert_eq!(
            table.process(parent).unwrap().credentials,
            Credentials::ROOT
        );
        let login = table.create_child(parent, None, TaskId(2)).unwrap();
        let account = Credentials::new(1000, 1000, vec![29, 44]);
        table.process_mut(login).unwrap().credentials = account.clone();
        let command = table.create_child(login, None, TaskId(3)).unwrap();
        assert_eq!(table.process(command).unwrap().credentials, account);
        table.process_mut(login).unwrap().credentials.groups.clear();
        assert_eq!(table.process(command).unwrap().credentials, account);
        assert_eq!(
            table.process(parent).unwrap().credentials,
            Credentials::ROOT
        );
    }

    #[test]
    fn process_keeps_resources_separate_from_threads() {
        let mut table = ProcessTable::new();
        let process = table.create(Some(AddressSpaceId(7)), TaskId(1)).unwrap();
        let number = table.reserve_number().unwrap();
        table.add_thread(process, TaskId(2), number).unwrap();
        table.exit(process, ExitStatus(3)).unwrap();
        let record = table.process(process).unwrap();
        assert_eq!(record.address_space, Some(AddressSpaceId(7)));
        assert_eq!(record.threads, [TaskId(1), TaskId(2)]);
        assert_eq!(record.exit_status, Some(ExitStatus(3)));
    }

    #[test]
    fn child_process_is_unlinked_after_final_thread_reaped() {
        let mut table = ProcessTable::new();
        let parent = table.create(None, TaskId(1)).unwrap();
        let child = table.create_child(parent, None, TaskId(2)).unwrap();
        table.exit(child, ExitStatus(0)).unwrap();
        assert_eq!(table.remove_thread(child, TaskId(2)).unwrap(), true);
        assert!(!table.reap_if_empty(child));
        assert_eq!(table.wait_child(parent, child), Ok(ExitStatus(0)));
        assert!(table.process(child).is_none());
        assert!(table.process(parent).unwrap().children.is_empty());
    }

    #[test]
    fn child_status_waits_for_parent_collection_and_references() {
        let mut table = ProcessTable::new();
        let parent = table.create(None, TaskId(1)).unwrap();
        let child = table.create_child(parent, None, TaskId(2)).unwrap();
        table.retain(child).unwrap();
        table.add_child_waiter(child, TaskId(1)).unwrap();
        table.exit(child, ExitStatus(17)).unwrap();
        table.remove_thread(child, TaskId(2)).unwrap();
        assert!(!table.reap_if_empty(child));
        assert_eq!(table.wait_child(parent, child), Ok(ExitStatus(17)));
        assert!(table.process(child).is_some());
        table.remove_child_waiter(child, TaskId(1)).unwrap();
        assert!(!table.reap_if_empty(child));
        table.release(child).unwrap();
        assert!(table.reap_if_empty(child));
    }

    #[test]
    fn reaping_releases_the_address_space_exactly_once() {
        let mut table = ProcessTable::new();
        let parent = table.create(None, TaskId(1)).unwrap();
        let child = table
            .create_child(parent, Some(AddressSpaceId(42)), TaskId(2))
            .unwrap();
        table.exit(child, ExitStatus(7)).unwrap();
        table.remove_thread(child, TaskId(2)).unwrap();
        assert!(
            table.take_released_spaces().is_empty(),
            "parent has not collected it"
        );
        assert_eq!(table.wait_child(parent, child), Ok(ExitStatus(7)));
        assert_eq!(table.take_released_spaces(), [AddressSpaceId(42)]);
        assert!(table.take_released_spaces().is_empty());
        assert!(!table.reap_if_empty(child), "already gone");
        assert!(table.take_released_spaces().is_empty());
        // A process without its own space releases nothing.
        let kernel = table.create(None, TaskId(3)).unwrap();
        table.exit(kernel, ExitStatus(0)).unwrap();
        table.remove_thread(kernel, TaskId(3)).unwrap();
        assert!(table.reap_if_empty(kernel));
        assert!(table.take_released_spaces().is_empty());
    }

    #[test]
    fn init_is_pid_one_whatever_the_creation_order() {
        let mut table = ProcessTable::new();
        let idle = table.create(None, TaskId(1)).unwrap();
        let init = table.create_init(TaskId(2)).unwrap();
        let other = table.create(None, TaskId(3)).unwrap();
        assert_eq!(init, INIT_PID);
        assert!(idle.0 > 1 && other.0 > 1 && idle != other);
        assert!(table.create_init(TaskId(4)).is_err(), "only one init");
    }

    #[test]
    fn threads_and_processes_share_one_sequence_of_numbers() {
        let mut table = ProcessTable::new();
        let first = table.create(None, TaskId(1)).unwrap();
        let number = table.reserve_number().unwrap();
        // A number is taken from the moment it is reserved.
        let second = table.create(None, TaskId(2)).unwrap();
        assert_eq!((first.0, number, second.0), (2, 3, 4));

        table.add_thread(first, TaskId(3), number).unwrap();
        let process = table.process(first).unwrap();
        assert_eq!(process.thread(2), Some(TaskId(1)));
        assert_eq!(process.thread(3), Some(TaskId(3)));
        assert_eq!(process.thread(4), None, "a thread of another process");

        // `execve` in the second thread: it becomes the process's thread.
        table.remove_thread(first, TaskId(1)).unwrap();
        let process = table.process_mut(first).unwrap();
        assert_eq!(process.thread(2), None);
        process.make_leader(TaskId(3));
        assert_eq!(process.thread(2), Some(TaskId(3)));
        assert_eq!(process.thread(3), None);
    }

    #[test]
    fn a_number_stays_in_use_while_a_group_or_session_has_it() {
        let mut table = ProcessTable::new();
        let init = table.create_init(TaskId(1)).unwrap();
        let leader = table.create_child(init, None, TaskId(2)).unwrap();
        table.create_session(leader).unwrap();
        let member = table.create_child(leader, None, TaskId(3)).unwrap();
        table.exit(leader, ExitStatus(0)).unwrap();
        table.remove_thread(leader, TaskId(2)).unwrap();
        table.reparent_children(leader, init);
        table.wait_child(init, leader).unwrap();
        assert!(table.process(leader).is_none());

        table.pids = PidAllocator::new();
        let next = table.create(None, TaskId(4)).unwrap();
        assert!(next != leader && next != member);
    }

    #[test]
    fn a_program_name_is_the_short_last_component() {
        assert_eq!(program_name("/bin/hello"), "hello");
        assert_eq!(program_name("hello"), "hello");
        assert_eq!(program_name("/a/exactly15bytes_x"), "exactly15bytes_");
        assert_eq!(
            program_name("/a/fourteen_bytesé"),
            "fourteen_bytesé".get(..14).unwrap()
        );
    }

    #[test]
    fn a_parent_collects_the_cpu_time_of_its_descendants() {
        let mut table = ProcessTable::new();
        let init = table.create_init(TaskId(1)).unwrap();
        let parent = table.create_child(init, None, TaskId(2)).unwrap();
        let child = table.create_child(parent, None, TaskId(3)).unwrap();
        for (process, task, user) in [(child, 3, 1), (parent, 2, 0)] {
            let record = table.process_mut(process).unwrap();
            let ticks = ModeTicks { user, system: 1 };
            record.retire(100, ticks);
            table.exit(process, ExitStatus(0)).unwrap();
            table.remove_thread(process, TaskId(task)).unwrap();
            let waiting = table.process(process).unwrap().parent.unwrap();
            table.wait_child(waiting, process).unwrap();
        }
        let time = table.process(init).unwrap().children_time;
        assert_eq!((time.user, time.system), (50, 150));
    }

    #[test]
    fn exited_children_are_found_oldest_first() {
        let mut table = ProcessTable::new();
        let parent = table.create(None, TaskId(1)).unwrap();
        let first = table.create_child(parent, None, TaskId(2)).unwrap();
        let second = table.create_child(parent, None, TaskId(3)).unwrap();
        assert!(table.has_children(parent));
        assert_eq!(table.exited_child(parent), None);
        // The second exits first: it is the one wait4(-1) gets.
        table.exit(second, ExitStatus(2)).unwrap();
        assert_eq!(
            table.exited_child(parent),
            None,
            "its thread is not retired yet"
        );
        table.remove_thread(second, TaskId(3)).unwrap();
        assert_eq!(table.exited_child(parent), Some(second));
        table.exit(first, ExitStatus(1)).unwrap();
        table.remove_thread(first, TaskId(2)).unwrap();
        assert_eq!(
            table.exited_child(parent),
            Some(first),
            "creation order among exited"
        );
        assert_eq!(table.wait_child(parent, first), Ok(ExitStatus(1)));
        assert_eq!(table.exited_child(parent), Some(second));
        assert_eq!(table.wait_child(parent, second), Ok(ExitStatus(2)));
        assert!(!table.has_children(parent));
        assert_eq!(table.exited_child(parent), None);
    }

    #[test]
    fn orphans_go_to_init_and_can_be_collected_there() {
        let mut table = ProcessTable::new();
        let init = table.create_init(TaskId(1)).unwrap();
        let parent = table.create_child(init, None, TaskId(2)).unwrap();
        let running = table.create_child(parent, None, TaskId(3)).unwrap();
        let zombie = table.create_child(parent, None, TaskId(4)).unwrap();
        table.exit(zombie, ExitStatus(9)).unwrap();
        table.remove_thread(zombie, TaskId(4)).unwrap();
        table.reparent_children(parent, init);
        assert!(!table.has_children(parent));
        assert_eq!(table.process(running).unwrap().parent, Some(init));
        assert_eq!(table.exited_child(init), Some(zombie));
        assert_eq!(table.wait_child(init, zombie), Ok(ExitStatus(9)));
        assert_eq!(table.process(init).unwrap().children, [parent, running]);
        table.reparent_children(init, init);
        assert_eq!(
            table.process(init).unwrap().children.len(),
            2,
            "init keeps its own"
        );
    }

    #[test]
    fn terminal_signals_stop_only_groups_that_can_be_continued() {
        use crate::process::signals::{SIGSTOP, SIGTSTP, SIGTTIN, SIGTTOU};
        let mut table = ProcessTable::new();
        let init = table.create_init(TaskId(1)).unwrap();
        let shell = table.create_child(init, None, TaskId(2)).unwrap();
        let command = table.create_child(shell, None, TaskId(3)).unwrap();
        for (pid, group) in [(shell, shell), (command, command)] {
            table.process_mut(pid).unwrap().job = Job {
                session: shell,
                group,
            };
        }
        for signal in [SIGTSTP, SIGTTIN, SIGTTOU] {
            // Nothing in its session could continue the login shell.
            assert!(table.stop(shell, signal).is_empty());
            assert!(!table.process(shell).unwrap().stopped);
            table.stop(command, signal);
            let process = table.process_mut(command).unwrap();
            assert!(process.stopped);
            process.stopped = false;
        }
        table.stop(shell, SIGSTOP);
        assert!(table.process(shell).unwrap().stopped);
    }

    #[test]
    fn child_waiter_registration_rejects_duplicates_and_unknown_removal() {
        let mut table = ProcessTable::new();
        let parent = table.create(None, TaskId(1)).unwrap();
        let child = table.create_child(parent, None, TaskId(2)).unwrap();
        assert_eq!(table.add_child_waiter(child, TaskId(1)), Ok(()));
        assert_eq!(
            table.add_child_waiter(child, TaskId(1)),
            Err(ProcessError::DuplicateWaiter)
        );
        assert_eq!(
            table.remove_child_waiter(child, TaskId(99)),
            Err(ProcessError::UnknownWaiter)
        );
        assert_eq!(table.remove_child_waiter(child, TaskId(1)), Ok(()));
    }
}

impl Default for ProcessTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessTable {
    pub const fn new() -> Self {
        Self {
            processes: Vec::new(),
            pids: PidAllocator::new(),
            released_spaces: Vec::new(),
        }
    }

    /// Create the initial one-process/one-thread kernel process.
    pub fn create(
        &mut self,
        address_space: Option<AddressSpaceId>,
        thread: TaskId,
    ) -> Result<ProcessId, ProcessError> {
        let id = ProcessId(self.allocate_number().ok_or(ProcessError::NoFreeNumber)?);
        self.processes
            .push(ProcessControlBlock::new(id, None, address_space, thread));
        Ok(id)
    }

    /// A number no thread, process, group or session has.
    fn allocate_number(&mut self) -> Option<u64> {
        let processes = &self.processes;
        self.pids.allocate(crate::pid::max(), || {
            processes.iter().flat_map(|process| {
                [process.id, process.job.group, process.job.session]
                    .into_iter()
                    .map(|id| id.0)
                    .chain(process.numbers.iter().copied())
            })
        })
    }

    /// Take a number for a thread about to be added with
    /// [`add_thread`](Self::add_thread). Give it back with
    /// [`release_number`](Self::release_number) if that does not happen.
    pub fn reserve_number(&mut self) -> Option<u64> {
        let number = self.allocate_number()?;
        self.pids.hold(number);
        Some(number)
    }

    pub fn release_number(&mut self, number: u64) {
        self.pids.release(number);
    }

    /// Create PID 1, the process init runs in, whatever the creation order.
    pub fn create_init(&mut self, thread: TaskId) -> Result<ProcessId, ProcessError> {
        if self.process(INIT_PID).is_some() {
            return Err(ProcessError::DuplicateThread);
        }
        self.processes
            .push(ProcessControlBlock::new(INIT_PID, None, None, thread));
        Ok(INIT_PID)
    }

    pub fn create_child(
        &mut self,
        parent: ProcessId,
        address_space: Option<AddressSpaceId>,
        thread: TaskId,
    ) -> Result<ProcessId, ProcessError> {
        let parent_record = self.process(parent).ok_or(ProcessError::UnknownProcess)?;
        let credentials = parent_record.credentials.clone();
        let file_creation_mask = parent_record.file_creation_mask;
        let job = parent_record.job;
        let signals = parent_record.signals.fork();
        let name = parent_record.name.clone();
        let program = parent_record.program.clone();
        let private = parent_record.private;
        let child = self.create(address_space, thread)?;
        let record = self.process_mut(child).expect("new process exists");
        record.parent = Some(parent);
        record.credentials = credentials;
        record.file_creation_mask = file_creation_mask;
        record.job = job;
        record.signals = signals;
        record.name = name;
        record.program = program;
        record.private = private;
        self.process_mut(parent)
            .ok_or(ProcessError::UnknownProcess)?
            .children
            .push(child);
        Ok(child)
    }

    pub fn process(&self, id: ProcessId) -> Option<&ProcessControlBlock> {
        self.processes.iter().find(|process| process.id == id)
    }

    pub fn process_mut(&mut self, id: ProcessId) -> Option<&mut ProcessControlBlock> {
        self.processes.iter_mut().find(|process| process.id == id)
    }

    pub fn create_session(&mut self, pid: ProcessId) -> Result<ProcessId, Errno> {
        if self
            .processes
            .iter()
            .any(|process| process.job.group == pid)
        {
            return Err(Errno::EPERM);
        }
        self.process_mut(pid).ok_or(Errno::ESRCH)?.job = Job {
            session: pid,
            group: pid,
        };
        Ok(pid)
    }

    pub fn has_group(&self, job: Job) -> bool {
        self.processes
            .iter()
            .any(|process| process.job == job && process.exit_status.is_none())
    }

    pub fn set_group(
        &mut self,
        caller: ProcessId,
        target: ProcessId,
        group: ProcessId,
    ) -> Result<(), Errno> {
        let session = self.process(caller).ok_or(Errno::ESRCH)?.job.session;
        let process = self
            .process(target)
            .filter(|process| process.exit_status.is_none())
            .ok_or(Errno::ESRCH)?;
        if target != caller && process.parent != Some(caller) {
            return Err(Errno::ESRCH);
        }
        if process.job.session != session || process.job.session == target {
            return Err(Errno::EPERM);
        }
        if target != caller && process.has_execed {
            return Err(Errno::EACCES);
        }
        let job = Job { session, group };
        if group != target && !self.has_group(job) {
            return Err(Errno::EPERM);
        }
        self.process_mut(target).ok_or(Errno::ESRCH)?.job = job;
        Ok(())
    }

    pub fn interrupt_group(&mut self, job: Job) -> Vec<TaskId> {
        self.signal_matching(SIGINT, |process| process.job == job)
    }

    pub fn signal_group(&mut self, job: Job, signal: i32) -> Vec<TaskId> {
        self.signal_matching(signal, |process| process.job == job)
    }

    pub fn resize_group(&mut self, job: Job) -> Vec<TaskId> {
        self.signal_matching(SIGWINCH, |process| process.job == job)
    }

    /// Hang up the attached session's leader and its foreground group.
    pub fn hangup_terminal(&mut self, job: Job) -> Vec<TaskId> {
        self.signal_matching(SIGHUP, |process| {
            process.id == job.session || process.job == job
        })
    }

    /// POSIX orphaned process group check: a group is orphaned iff no member
    /// has a parent in a different group of the same session.
    pub fn is_orphaned_group(&self, job: Job) -> bool {
        !self.processes.iter().any(|process| {
            process.exit_status.is_none()
                && process.job == job
                && process.parent.is_some_and(|parent_id| {
                    self.process(parent_id).is_some_and(|parent| {
                        parent.exit_status.is_none()
                            && parent.job.session == job.session
                            && parent.job.group != job.group
                    })
                })
        })
    }

    /// Take the default action of a stop signal. Nothing can continue an
    /// orphaned group, so POSIX lets only `SIGSTOP` stop one.
    pub fn stop(&mut self, pid: ProcessId, signal: i32) -> Vec<TaskId> {
        if signal != crate::process::signals::SIGSTOP
            && self
                .process(pid)
                .is_some_and(|process| self.is_orphaned_group(process.job))
        {
            return Vec::new();
        }
        self.mark_stopped(pid, signal)
    }

    /// Mark `pid` stopped by `signal`, queueing `SIGCHLD` to its parent.
    pub fn mark_stopped(&mut self, pid: ProcessId, signal: i32) -> Vec<TaskId> {
        let (parent, siblings) = match self.process_mut(pid) {
            Some(process) if process.exit_status.is_none() && pid != INIT_PID => {
                process.stopped = true;
                process.stop_signal = Some(signal);
                process.continued = false;
                (process.parent, process.threads.clone())
            }
            _ => return Vec::new(),
        };
        let mut wake = siblings;
        if let Some(parent_id) = parent
            && let Some(parent_proc) = self.process_mut(parent_id)
            && parent_proc.exit_status.is_none()
            && parent_proc.signals.queue_process(SIGCHLD)
        {
            wake.extend_from_slice(&parent_proc.threads);
        }
        wake
    }

    /// Queue `signal` to `process` (handling `SIGCONT` immediate resume and `SIGKILL` resume).
    pub fn queue_signal_to(&mut self, pid: ProcessId, signal: i32) -> Vec<TaskId> {
        let mut wake = Vec::new();
        let mut notify_parent = None;
        if let Some(process) = self.process_mut(pid) {
            if process.exit_status.is_some() {
                return wake;
            }
            if process.id == INIT_PID
                && (signal == SIGKILL
                    || (process.signals.action(signal).handler == 0
                        && !process.signals.action(signal).ignores(signal)))
            {
                return wake;
            }
            if signal == SIGCONT && process.stopped {
                process.stopped = false;
                process.stop_signal = None;
                process.continued = true;
                notify_parent = process.parent;
                wake.extend_from_slice(&process.threads);
            } else if signal == SIGKILL && process.stopped {
                process.stopped = false;
                process.stop_signal = None;
                wake.extend_from_slice(&process.threads);
            }
            if process.signals.queue_process(signal) {
                for &tid in &process.threads {
                    if !wake.contains(&tid) {
                        wake.push(tid);
                    }
                }
            }
        }
        if let Some(parent_id) = notify_parent
            && let Some(parent_proc) = self.process_mut(parent_id)
            && parent_proc.exit_status.is_none()
            && parent_proc.signals.queue_process(SIGCHLD)
        {
            wake.extend_from_slice(&parent_proc.threads);
        }
        wake
    }

    fn signal_matching(
        &mut self,
        signal: i32,
        matches: impl Fn(&ProcessControlBlock) -> bool,
    ) -> Vec<TaskId> {
        let targets: Vec<ProcessId> = self
            .processes
            .iter()
            .filter(|process| process.exit_status.is_none() && matches(process))
            .map(|process| process.id)
            .collect();
        let mut tasks = Vec::new();
        for pid in targets {
            tasks.extend(self.queue_signal_to(pid, signal));
        }
        tasks
    }

    pub fn add_child(&mut self, parent: ProcessId, child: ProcessId) -> Result<(), ProcessError> {
        let process = self
            .process_mut(parent)
            .ok_or(ProcessError::UnknownProcess)?;
        process.children.push(child);
        Ok(())
    }

    pub fn set_address_space(
        &mut self,
        process: ProcessId,
        address_space: Option<AddressSpaceId>,
    ) -> Result<(), ProcessError> {
        self.process_mut(process)
            .ok_or(ProcessError::UnknownProcess)?
            .address_space = address_space;
        Ok(())
    }

    /// Add a thread with a number from [`reserve_number`](Self::reserve_number).
    pub fn add_thread(
        &mut self,
        process: ProcessId,
        thread: TaskId,
        number: u64,
    ) -> Result<(), ProcessError> {
        let process = self
            .process_mut(process)
            .ok_or(ProcessError::UnknownProcess)?;
        if process.threads.contains(&thread) {
            return Err(ProcessError::DuplicateThread);
        }
        process.threads.push(thread);
        process.numbers.push(number);
        process.live_threads = process.live_threads.saturating_add(1);
        self.pids.release(number);
        Ok(())
    }

    pub fn exit(&mut self, process: ProcessId, status: ExitStatus) -> Result<(), ProcessError> {
        let process = self
            .process_mut(process)
            .ok_or(ProcessError::UnknownProcess)?;
        if process.exit_status.is_some() {
            return Err(ProcessError::AlreadyExited);
        }
        process.exit_status = Some(status);
        Ok(())
    }

    pub fn remove_thread(
        &mut self,
        process: ProcessId,
        thread: TaskId,
    ) -> Result<bool, ProcessError> {
        let process = self
            .process_mut(process)
            .ok_or(ProcessError::UnknownProcess)?;
        let Some(index) = process.threads.iter().position(|id| *id == thread) else {
            return Err(ProcessError::UnknownProcess);
        };
        process.threads.swap_remove(index);
        process.numbers.swap_remove(index);
        Ok(process.threads.is_empty())
    }

    pub fn reap_if_empty(&mut self, process: ProcessId) -> bool {
        let can_reap = self.process(process).is_some_and(|record| {
            record.parent.is_none()
                && record.threads.is_empty()
                && record.exit_status.is_some()
                && record.references == 0
                && record.child_waiters.is_empty()
        });
        if !can_reap {
            return false;
        }
        if let Some(index) = self
            .processes
            .iter()
            .position(|record| record.id == process)
        {
            let record = self.processes.swap_remove(index);
            if let Some(space) = record.address_space {
                self.released_spaces.push(space);
            }
            for parent in &mut self.processes {
                parent.children.retain(|child| *child != process);
            }
            return true;
        }
        false
    }

    /// Consume a completed child status and release the parent's ownership.
    pub fn wait_child(
        &mut self,
        parent: ProcessId,
        child: ProcessId,
    ) -> Result<ExitStatus, ProcessError> {
        let record = self.process(child).ok_or(ProcessError::UnknownProcess)?;
        if record.parent != Some(parent) || !record.threads.is_empty() {
            return Err(ProcessError::UnknownProcess);
        }
        let status = record.exit_status.ok_or(ProcessError::NotExited)?;
        let child_record = self.process_mut(child).expect("found above");
        let mut time = child_record.cpu_time(0, ModeTicks::default());
        time.add(child_record.children_time);
        let parent_record = self
            .process_mut(parent)
            .ok_or(ProcessError::UnknownProcess)?;
        parent_record.children_time.add(time);
        parent_record.children.retain(|id| *id != child);
        self.process_mut(child)
            .ok_or(ProcessError::UnknownProcess)?
            .parent = None;
        // External references belong to their holders. Collecting the child
        // status releases only the parent's ownership; outstanding references
        // continue to keep the record alive.
        self.reap_if_empty(child);
        Ok(status)
    }

    /// Drop the status of an exited child whose parent does not want it.
    pub fn disown(&mut self, parent: ProcessId, child: ProcessId) {
        if let Some(parent) = self.process_mut(parent) {
            parent.children.retain(|id| *id != child);
        }
        if let Some(child) = self.process_mut(child) {
            child.parent = None;
        }
    }

    /// A child of `parent` that has exited and whose last thread is gone
    /// (ready for `wait4`), the oldest first.
    pub fn exited_child(&self, parent: ProcessId) -> Option<ProcessId> {
        let record = self.process(parent)?;
        record.children.iter().copied().find(|&child| {
            self.process(child)
                .is_some_and(|child| child.exit_status.is_some() && child.threads.is_empty())
        })
    }

    pub fn has_children(&self, parent: ProcessId) -> bool {
        self.process(parent)
            .is_some_and(|record| !record.children.is_empty())
    }

    /// Check whether `parent` has any child matching `target`.
    pub fn has_matching_child(&self, parent: ProcessId, target: WaitTarget) -> bool {
        let Some(record) = self.process(parent) else {
            return false;
        };
        record.children.iter().copied().any(|child| {
            self.process(child).is_some_and(|c| match target {
                WaitTarget::Any => true,
                WaitTarget::Pid(pid) => c.id == pid,
                WaitTarget::Pgid(pgid) => c.job.group == pgid,
            })
        })
    }

    /// Inspect and consume a ready child event matching `(target, options)`.
    /// Exited children are returned as `WaitEvent::Exited` (caller still calls
    /// `collect_child_status` to reap); stopped/continued events are consumed here.
    pub fn poll_wait_event(
        &mut self,
        parent: ProcessId,
        target: WaitTarget,
        options: WaitOptions,
    ) -> Result<Option<WaitEvent>, ProcessError> {
        let children = self
            .process(parent)
            .ok_or(ProcessError::UnknownProcess)?
            .children
            .clone();
        let mut matched_any = false;
        for child in children {
            let Some(record) = self.process_mut(child) else {
                continue;
            };
            let matches = match target {
                WaitTarget::Any => true,
                WaitTarget::Pid(pid) => record.id == pid,
                WaitTarget::Pgid(pgid) => record.job.group == pgid,
            };
            if !matches {
                continue;
            }
            matched_any = true;
            if let Some(status) = record.exit_status
                && record.threads.is_empty()
            {
                return Ok(Some(WaitEvent::Exited(child, status)));
            }
            if options.untraced
                && let Some(sig) = record.stop_signal.take()
            {
                return Ok(Some(WaitEvent::Stopped(child, sig)));
            }
            if options.continued && record.continued {
                record.continued = false;
                return Ok(Some(WaitEvent::Continued(child)));
            }
        }
        if !matched_any {
            return Err(ProcessError::UnknownProcess);
        }
        Ok(None)
    }

    /// Hand `process`'s children to `new_parent` (init), as Linux does when
    /// a parent exits, so someone is left to collect them.
    pub fn reparent_children(&mut self, process: ProcessId, new_parent: ProcessId) {
        if process == new_parent {
            return;
        }
        let children = match self.process_mut(process) {
            Some(record) => core::mem::take(&mut record.children),
            None => return,
        };
        for &child in &children {
            if let Some(record) = self.process_mut(child) {
                record.parent = Some(new_parent);
            }
        }
        if let Some(parent) = self.process_mut(new_parent) {
            parent.children.extend(children);
        }
    }

    /// Address spaces whose processes were reaped since the last call. Each
    /// is returned exactly once; the caller frees it outside the lock.
    pub fn take_released_spaces(&mut self) -> Vec<AddressSpaceId> {
        core::mem::take(&mut self.released_spaces)
    }

    pub fn retain(&mut self, process: ProcessId) -> Result<(), ProcessError> {
        let record = self
            .process_mut(process)
            .ok_or(ProcessError::UnknownProcess)?;
        record.references = record.references.saturating_add(1);
        Ok(())
    }

    pub fn release(&mut self, process: ProcessId) -> Result<(), ProcessError> {
        let record = self
            .process_mut(process)
            .ok_or(ProcessError::UnknownProcess)?;
        if record.references == 0 {
            return Err(ProcessError::UnknownProcess);
        }
        record.references -= 1;
        Ok(())
    }

    pub fn add_child_waiter(
        &mut self,
        child: ProcessId,
        waiter: TaskId,
    ) -> Result<(), ProcessError> {
        let record = self
            .process_mut(child)
            .ok_or(ProcessError::UnknownProcess)?;
        if record.child_waiters.contains(&waiter) {
            return Err(ProcessError::DuplicateWaiter);
        }
        record.child_waiters.push(waiter);
        Ok(())
    }

    pub fn remove_child_waiter(
        &mut self,
        child: ProcessId,
        waiter: TaskId,
    ) -> Result<(), ProcessError> {
        let record = self
            .process_mut(child)
            .ok_or(ProcessError::UnknownProcess)?;
        let Some(index) = record.child_waiters.iter().position(|id| *id == waiter) else {
            return Err(ProcessError::UnknownWaiter);
        };
        record.child_waiters.swap_remove(index);
        Ok(())
    }

    pub fn last_number(&self) -> u64 {
        self.pids.last()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ProcessControlBlock> {
        self.processes.iter()
    }

    pub fn snapshots(&self) -> Vec<ProcessSnapshot> {
        self.processes
            .iter()
            .map(|process| ProcessSnapshot {
                id: process.id,
                address_space: process.address_space,
                child_count: process.children.len(),
                thread_count: process.threads.len(),
                exit_status: process.exit_status,
                parent: process.parent,
                waiter_count: process.child_waiters.len(),
            })
            .collect()
    }
}
