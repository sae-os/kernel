//! Running signal handlers on the way back to user mode.

use super::lifecycle::{is_timed_wait, keep_wait_mask, wake_signaled};
use super::*;
use crate::arch::x86_64::cpu::{cli, sti};
use crate::arch::x86_64::gdt::{USER_CODE, USER_DATA};
use crate::arch::x86_64::{fpu, syscall::UserFrame, syscall::from_user};
use crate::mm::uaccess::{copy_from_user, copy_to_user};
use crate::process::signal_frame::{
    HandlerStack, SI_KERNEL, SignalFrame, SignalInfo, UserContext, fpu_valid,
};
use crate::process::signals::{
    SA_ONSTACK, SA_RESTART, SIGSEGV, SignalAction, is_stop_signal, sanitize_mask,
};
use crate::syscall::numbers::{CLOCK_NANOSLEEP, NANOSLEEP};

/// Something a thread did that raises a signal at once, in the same thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fault {
    pub signal: i32,
    /// `si_code` and `si_addr`.
    pub code: i32,
    pub address: u64,
    /// The exception, its error code, and `CR2` of a page fault.
    pub trap: u64,
    pub error: u64,
    pub fault_address: u64,
    /// For the log, if this ends the process.
    pub name: &'static str,
}

impl Fault {
    const fn bad_frame(name: &'static str) -> Self {
        Self {
            signal: SIGSEGV,
            code: SI_KERNEL,
            address: 0,
            trap: 0,
            error: 0,
            fault_address: 0,
            name,
        }
    }

    /// End the process, as on Linux. The kernel carries on.
    fn kill(self, rip: u64) -> ! {
        const PAGE_FAULT: u64 = 14;
        let (pid, task) = with_scheduler(|scheduler| {
            scheduler
                .current()
                .and_then(|task| scheduler.task(task))
                .map_or((0, "?"), |task| {
                    (task.process_id.map_or(0, |pid| pid.0), task.name)
                })
        });
        let signal = crate::init::signal_name(self.signal);
        let name = self.name;
        if self.trap == PAGE_FAULT {
            let address = self.fault_address;
            crate::kerror!(
                "[pid {pid} '{task}'] killed by {signal}: {name} at {address:#x}, rip={rip:#x}"
            );
        } else {
            crate::kerror!("[pid {pid} '{task}'] killed by {signal}: {name}, rip={rip:#x}");
        }
        exit_group(ExitStatus::killed(self.signal))
    }
}

enum UserReturnAction {
    /// With whether a signal interrupted the system call.
    Continue(bool),
    ExitThread(ExitStatus),
    ParkStopped(ProcessId),
    Kill(Fault),
    Signal(Delivery),
}

struct Delivery {
    process: ProcessId,
    signal: i32,
    action: SignalAction,
    /// The mask for the handler, and the one after it.
    handler_mask: u64,
    mask: u64,
    fault: Option<Fault>,
}

/// Run with the selected task's address space and FPU live, on its kernel stack,
/// before the assembly return to user mode. Kernel resume frames are ignored.
#[unsafe(no_mangle)]
extern "sysv64" fn saeos_prepare_user_return(frame: &mut UserFrame) {
    prepare_user_return(frame, None, None);
}

/// Deliver `fault` and the pending signals, or end the thread. Call this with
/// interrupts off and no locks held. It can sleep, and returns with interrupts
/// off and nothing left to do before `IRET`.
pub fn prepare_user_return(
    frame: &mut UserFrame,
    mut restart_syscall: Option<u64>,
    mut fault: Option<Fault>,
) {
    if !from_user(frame.cs) {
        return;
    }
    // A signal that only stopped the process, was discarded, or went to another
    // thread does not end the interrupted call. Only a signal ends a sleep early.
    let mut resumed = matches!(restart_syscall, Some(NANOSLEEP | CLOCK_NANOSLEEP));
    loop {
        let delivery = match next_action(fault) {
            UserReturnAction::Continue(interrupted) => {
                if (resumed || interrupted)
                    && let Some(number) = restart_syscall
                {
                    set_wait_resumes(is_timed_wait(number));
                    frame.rip -= 2;
                    frame.rax = number;
                }
                return;
            }
            UserReturnAction::ExitThread(status) => exit_thread(status),
            UserReturnAction::ParkStopped(pid) => {
                wait_event(&JOB_STOP_WAIT, || {
                    PROCESSES.lock().process(pid).is_none_or(|p| {
                        !p.stopped || p.group_exit_status.is_some() || p.exit_status.is_some()
                    })
                });
                resumed = true;
                continue;
            }
            UserReturnAction::Kill(fault) => fault.kill(frame.rip),
            UserReturnAction::Signal(delivery) => delivery,
        };
        fault = None;
        let Delivery { signal, action, .. } = delivery;
        if action.ignores(signal) {
            keep_wait_mask(delivery.mask);
            resumed = true;
            continue;
        }
        if action.handler == 0 {
            if is_stop_signal(signal) {
                let wake = PROCESSES.lock().stop(delivery.process, signal);
                wake_signaled(&wake);
                keep_wait_mask(delivery.mask);
                resumed = true;
                continue;
            }
            exit_group(ExitStatus::killed(signal));
        }
        if start_handler(frame, restart_syscall, &delivery) {
            // The call ended, or runs again when the handler returns.
            restart_syscall = None;
            continue;
        }
        // There is no room for the handler. Only SIGSEGV can still help, if it
        // was not the one that failed.
        let failed = Fault::bad_frame("NO STACK FOR A SIGNAL HANDLER");
        if signal == SIGSEGV {
            delivery.fault.unwrap_or(failed).kill(frame.rip);
        }
        keep_wait_mask(delivery.mask);
        fault = Some(failed);
    }
}

fn next_action(fault: Option<Fault>) -> UserReturnAction {
    with_scheduler(|scheduler| {
        let Some(current) = scheduler.current() else {
            return UserReturnAction::Continue(false);
        };
        let Some(task) = scheduler.task_mut(current) else {
            return UserReturnAction::Continue(false);
        };
        let Some(pid) = task.process_id else {
            return UserReturnAction::Continue(false);
        };
        let mut processes = PROCESSES.lock();
        let Some(process) = processes.process_mut(pid) else {
            return UserReturnAction::Continue(false);
        };
        if let Some(status) = process.group_exit_status {
            return UserReturnAction::ExitThread(status);
        }
        if process.exec_leader.is_some_and(|leader| leader != current) {
            return UserReturnAction::ExitThread(ExitStatus(0));
        }
        if process.stopped {
            return UserReturnAction::ParkStopped(pid);
        }
        let interrupted = core::mem::take(&mut task.wait_interrupted);
        let blocked = task.signal_mask;
        let taken = match fault {
            Some(fault) => match process.signals.force(fault.signal, blocked) {
                Some((action, mask)) => Some((fault.signal, action, mask)),
                None => return UserReturnAction::Kill(fault),
            },
            None => process
                .signals
                .take_pending_for(&mut task.pending_signals, blocked),
        };
        let mask = task.saved_wait_mask.take().unwrap_or(blocked);
        let Some((signal, action, handler_mask)) = taken else {
            task.signal_mask = mask;
            return UserReturnAction::Continue(interrupted);
        };
        UserReturnAction::Signal(Delivery {
            process: pid,
            signal,
            action,
            handler_mask,
            mask,
            fault,
        })
    })
}

/// The stack of the current thread for handlers.
pub fn signal_stack() -> HandlerStack {
    with_scheduler(|scheduler| {
        scheduler
            .current()
            .and_then(|current| scheduler.task(current))
            .map_or(HandlerStack::default(), |task| task.signal_stack)
    })
}

pub fn set_signal_stack(stack: HandlerStack) {
    with_scheduler(|scheduler| {
        if let Some(task) = scheduler
            .current()
            .and_then(|current| scheduler.task_mut(current))
        {
            task.signal_stack = stack;
        }
    });
}

fn set_wait_resumes(resumes: bool) {
    with_scheduler(|scheduler| {
        if let Some(task) = scheduler
            .current()
            .and_then(|current| scheduler.task_mut(current))
        {
            task.wait_resumes = resumes;
        }
    });
}

/// Save the state of the program on its own stack and point it at the handler.
/// Changes nothing if there is no room.
fn start_handler(frame: &mut UserFrame, restart_syscall: Option<u64>, delivery: &Delivery) -> bool {
    let Delivery { signal, action, .. } = *delivery;
    let stack = signal_stack();
    let Some(address) = SignalFrame::place(frame.rsp, stack, action.flags & SA_ONSTACK != 0) else {
        return false;
    };
    let mut interrupted = *frame;
    if action.flags & SA_RESTART != 0
        && let Some(number) = restart_syscall
        && !is_timed_wait(number)
    {
        // SYSCALL is two bytes. Replay it after the handler, with the
        // original arguments still in the saved registers.
        interrupted.rip -= 2;
        interrupted.rax = number;
    }
    let mut live = FpuState::INITIAL;
    // The kernel never uses FPU/SSE registers except to save/restore user state.
    unsafe { fpu::save(&mut live) };
    let fault = delivery.fault.unwrap_or_default();
    let image = SignalFrame {
        restorer: action.restorer,
        context: UserContext {
            stack_base: stack.base,
            stack_flags: stack.flags(frame.rsp).into(),
            stack_size: stack.size,
            r8: interrupted.r8,
            r9: interrupted.r9,
            r10: interrupted.r10,
            r11: interrupted.r11,
            r12: interrupted.r12,
            r13: interrupted.r13,
            r14: interrupted.r14,
            r15: interrupted.r15,
            rdi: interrupted.rdi,
            rsi: interrupted.rsi,
            rbp: interrupted.rbp,
            rbx: interrupted.rbx,
            rdx: interrupted.rdx,
            rax: interrupted.rax,
            rcx: interrupted.rcx,
            rsp: interrupted.rsp,
            rip: interrupted.rip,
            rflags: interrupted.rflags,
            cs: USER_CODE,
            ss: USER_DATA,
            error: fault.error,
            trap: fault.trap,
            old_mask: delivery.mask,
            fault_address: fault.fault_address,
            fpu: SignalFrame::fpu_address(address),
            mask: delivery.mask,
            ..Default::default()
        },
        info: SignalInfo {
            signal,
            code: fault.code,
            address: fault.address,
            ..Default::default()
        },
        fpu: live.0,
    };
    // The stack can be on a disk or shared after a fork. This holds no lock, so
    // it can sleep. The caller looks at the process again afterwards.
    sti();
    let written = copy_to_user(address, image.as_bytes()).is_ok();
    cli();
    if !written {
        return false;
    }
    with_scheduler(|scheduler| {
        if let Some(task) = scheduler
            .current()
            .and_then(|current| scheduler.task_mut(current))
        {
            task.wait_resumes = false;
            task.signal_mask = delivery.handler_mask;
        }
    });
    unsafe { fpu::restore(&FpuState::INITIAL) };
    frame.rip = action.handler;
    frame.rsp = address;
    frame.rax = 0;
    frame.rdi = signal as u64;
    frame.rsi = SignalFrame::info_address(address);
    frame.rdx = SignalFrame::context_address(address);
    // The direction, single-step and resume flags belong to the interrupted
    // code. Enter the handler with the normal SysV direction flag.
    frame.rflags &= !((1 << 8) | (1 << 10) | (1 << 16));
    true
}

/// `rt_sigreturn`: continue with the state at the stack pointer. The handler
/// has removed the return address. A program can put anything there, so a state
/// that it could not have reached itself ends it.
pub fn return_from_signal(frame: &mut UserFrame) -> Result<(), Fault> {
    const BAD: Fault = Fault::bad_frame("BAD SIGNAL FRAME");
    let mut context = UserContext::default();
    copy_from_user(context.as_bytes_mut(), frame.rsp).map_err(|_| BAD)?;
    let mut state = FpuState::INITIAL;
    if context.fpu != 0 {
        copy_from_user(&mut state.0, context.fpu).map_err(|_| BAD)?;
    }
    let mut live = FpuState::INITIAL;
    unsafe { fpu::save(&mut live) };
    if !context.addresses_valid() || !fpu_valid(&state, &live) {
        return Err(BAD);
    }
    with_scheduler(|scheduler| {
        if let Some(task) = scheduler
            .current()
            .and_then(|current| scheduler.task_mut(current))
        {
            task.signal_mask = sanitize_mask(context.mask);
        }
    });
    unsafe { fpu::restore(&state) };
    *frame = UserFrame {
        r15: context.r15,
        r14: context.r14,
        r13: context.r13,
        r12: context.r12,
        r11: context.r11,
        r10: context.r10,
        r9: context.r9,
        r8: context.r8,
        rdi: context.rdi,
        rsi: context.rsi,
        rbp: context.rbp,
        rdx: context.rdx,
        rcx: context.rcx,
        rbx: context.rbx,
        rax: context.rax,
        rip: context.rip,
        cs: USER_CODE.into(),
        rflags: context.user_flags(),
        rsp: context.rsp,
        ss: USER_DATA.into(),
    };
    Ok(())
}
