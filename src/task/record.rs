use super::{
    AddressSpaceId, BlockReason, CpuTime, EevdfEntity, ExitStatus, FpuState, KernelStack,
    ModeTicks, Nanos, ProcessId, ResumeKind, StackStorage, SwitchTarget, TaskEntry, TaskId,
    TaskState, VirtualTime, VoluntaryContext,
};
use core::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    UnknownTask,
    InvalidTransition,
    AlreadyQueued,
    NotBlocked,
    CannotReapCurrent,
    InvalidAddressSpace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskSnapshot {
    pub task_id: TaskId,
    pub number: u64,
    pub name: &'static str,
    pub process_id: Option<ProcessId>,
    pub state: TaskState,
    pub virtual_runtime: VirtualTime,
    pub virtual_deadline: VirtualTime,
    pub exec_runtime: Nanos,
    pub nice: i8,
    pub address_space: Option<AddressSpaceId>,
    pub is_idle: bool,
    pub resume_kind: ResumeKind,
    pub block_reason: Option<BlockReason>,
    pub exit_status: Option<ExitStatus>,
    pub enqueue_time: Nanos,
    pub eligible: bool,
    pub lag: VirtualTime,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub context_switches: u64,
    pub timer_preemptions: u64,
    pub voluntary_yields: u64,
    pub tasks_woken: u64,
    pub tasks_reaped: u64,
    /// Timer ticks on which the idle task (or no task) held the CPU.
    pub idle_ticks: u64,
}

pub struct TaskControlBlock {
    pub task_id: TaskId,
    /// What userspace calls this thread (`gettid`); 0 for idle tasks. See
    /// [`crate::pid`].
    pub number: u64,
    pub process_id: Option<ProcessId>,
    pub(super) state: TaskState,
    pub block_reason: Option<BlockReason>,
    pub exit_status: Option<ExitStatus>,
    pub wait_link: Option<u64>,
    pub cpu_context: VoluntaryContext,
    /// Points at the saved register frame on this task's kernel stack.
    pub interrupt_stack_pointer: u64,
    pub resume_kind: ResumeKind,
    pub kernel_stack: KernelStack,
    pub stack_storage: Option<StackStorage>,
    pub entry: Option<TaskEntry>,
    pub address_space: Option<AddressSpaceId>,
    pub scheduler_entity: EevdfEntity,
    /// Time up to which this task's CPU use has been charged.
    pub dispatched_at: Nanos,
    /// When the task was last dispatched (round-robin slices).
    pub slice_start: Nanos,
    /// When the task was created, in time since boot.
    pub started_at: Nanos,
    pub mode_ticks: ModeTicks,
    /// The last result of [`cpu_time`](Self::cpu_time).
    reported_time: CpuTime,
    pub is_idle: bool,
    pub name: &'static str,
    /// x87/SSE registers while the task is not running.
    pub fpu: FpuState,
    /// User thread-pointer register (FS base, set with `arch_prctl`).
    pub fs_base: u64,
    /// User address registered by `CLONE_CHILD_CLEARTID` or `set_tid_address`;
    /// zeroed and futex-woken on thread exit.
    pub clear_child_tid: Option<u64>,
    /// Per-thread blocked signal bitmask (`rt_sigprocmask`).
    pub signal_mask: u64,
    /// The mask restored when a temporary pselect mask leaves the kernel.
    #[cfg(not(host_model))]
    pub(crate) saved_wait_mask: Option<u64>,
    /// When the last timed wait ends; `None` waits forever.
    pub(crate) wait_deadline: Option<u64>,
    /// The next timed wait continues the last one, with its deadline.
    pub(crate) wait_resumes: bool,
    /// A wait ended early because of a signal. Another thread may take it.
    pub(crate) wait_interrupted: bool,
    /// Per-thread directed pending signals (`tgkill`).
    pub pending_signals: u64,
    /// Where handlers with `SA_ONSTACK` run (`sigaltstack`).
    pub signal_stack: crate::process::signal_frame::HandlerStack,
    /// True while a CPU is actively executing on this task's kernel stack.
    /// Set under `SCHEDULER.lock()` when dispatched and cleared by assembly
    /// `finish_task_switch` immediately after `mov rsp, next_rsp`.
    pub on_cpu: AtomicBool,
    /// Last logical CPU index that ran this task.
    pub last_cpu: usize,
}

/// Now, for the start time of a task or process.
pub(crate) fn boot_time() -> Nanos {
    #[cfg(not(host_model))]
    return crate::time::now_ns();
    #[cfg(host_model)]
    0
}

impl TaskControlBlock {
    pub fn cpu_time_ns(&self, now: Nanos) -> Nanos {
        let running = if self.state == TaskState::Running {
            now.saturating_sub(self.dispatched_at)
        } else {
            0
        };
        self.scheduler_entity.exec_runtime.saturating_add(running)
    }

    /// The same time, split into user and system time.
    pub fn cpu_time(&mut self, now: Nanos) -> CpuTime {
        let runtime = self.cpu_time_ns(now);
        self.mode_ticks.split(runtime, &mut self.reported_time)
    }
}

impl TaskControlBlock {
    pub fn new(task_id: TaskId, kernel_stack: KernelStack, name: &'static str) -> Self {
        Self {
            task_id,
            number: 0,
            process_id: None,
            state: TaskState::New,
            block_reason: None,
            exit_status: None,
            wait_link: None,
            cpu_context: VoluntaryContext::ZERO,
            interrupt_stack_pointer: 0,
            resume_kind: ResumeKind::Voluntary,
            kernel_stack,
            stack_storage: None,
            entry: None,
            address_space: None,
            scheduler_entity: EevdfEntity::default(),
            dispatched_at: 0,
            slice_start: 0,
            started_at: boot_time(),
            mode_ticks: ModeTicks::default(),
            reported_time: CpuTime::default(),
            is_idle: false,
            name,
            fpu: FpuState::INITIAL,
            fs_base: 0,
            clear_child_tid: None,
            signal_mask: 0,
            #[cfg(not(host_model))]
            saved_wait_mask: None,
            wait_deadline: None,
            wait_resumes: false,
            wait_interrupted: false,
            pending_signals: 0,
            signal_stack: Default::default(),
            on_cpu: AtomicBool::new(false),
            last_cpu: 0,
        }
    }

    /// Make this task the first thread of `process`, with the same number.
    pub fn lead(&mut self, process: ProcessId) {
        self.process_id = Some(process);
        self.number = process.0;
    }

    /// Pointer to this task's `on_cpu` flag, stored in `PerCpu.pending_on_cpu_release`
    /// (`gs:[24]`) so assembly `finish_task_switch` can clear it after switching stacks.
    #[inline]
    pub fn on_cpu_ptr(&self) -> *const AtomicBool {
        &self.on_cpu as *const AtomicBool
    }

    /// What the CPU must load to run this task (see [`SwitchTarget`]).
    pub fn switch_target(&self) -> SwitchTarget {
        SwitchTarget {
            task: self.task_id,
            number: self.number,
            address_space: self.address_space,
            kernel_stack_top: self.kernel_stack.top,
            fpu: &self.fpu,
            fs_base: self.fs_base,
        }
    }

    #[inline]
    pub fn state(&self) -> TaskState {
        self.state
    }

    pub(super) fn transition(&mut self, next: TaskState) -> Result<(), SchedulerError> {
        if !self.state.can_transition(next) {
            return Err(SchedulerError::InvalidTransition);
        }
        self.state = next;
        Ok(())
    }
}
