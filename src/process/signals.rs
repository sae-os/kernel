//! Coalesced process signals and their default or installed dispositions.

pub const SIGHUP: i32 = 1;
pub const SIGINT: i32 = 2;
pub const SIGQUIT: i32 = 3;
pub const SIGILL: i32 = 4;
pub const SIGTRAP: i32 = 5;
pub const SIGABRT: i32 = 6;
pub const SIGBUS: i32 = 7;
pub const SIGFPE: i32 = 8;
pub const SIGKILL: i32 = 9;
pub const SIGUSR1: i32 = 10;
pub const SIGSEGV: i32 = 11;
pub const SIGUSR2: i32 = 12;
pub const SIGPIPE: i32 = 13;
pub const SIGTERM: i32 = 15;
pub const SIGCHLD: i32 = 17;
pub const SIGCONT: i32 = 18;
pub const SIGSTOP: i32 = 19;
pub const SIGTSTP: i32 = 20;
pub const SIGTTIN: i32 = 21;
pub const SIGTTOU: i32 = 22;
pub const SIGURG: i32 = 23;
pub const SIGWINCH: i32 = 28;
pub const SA_NOCLDSTOP: u64 = 1;
pub const SA_SIGINFO: u64 = 0x0000_0004;
pub const SA_RESTORER: u64 = 0x0400_0000;
pub const SA_NOCLDWAIT: u64 = 2;
pub const SA_ONSTACK: u64 = 0x0800_0000;
pub const SA_RESTART: u64 = 0x1000_0000;
pub const SA_NODEFER: u64 = 0x4000_0000;
pub const SA_RESETHAND: u64 = 0x8000_0000;
/// Signals 1 to 31. The realtime signals above them need queues.
const SUPPORTED: u64 = (1 << 31) - 1;
const CATCHABLE: u64 = SUPPORTED & !(bit(SIGKILL) | bit(SIGSTOP));
const STOP_MASK: u64 = bit(SIGSTOP) | bit(SIGTSTP) | bit(SIGTTIN) | bit(SIGTTOU);
/// Signals that do nothing unless a program asks for them.
const DEFAULT_IGNORED: u64 = bit(SIGCHLD) | bit(SIGCONT) | bit(SIGURG) | bit(SIGWINCH);

pub const fn is_stop_signal(signal: i32) -> bool {
    matches!(signal, SIGSTOP | SIGTSTP | SIGTTIN | SIGTTOU)
}

pub const fn is_supported_kill_signal(signal: i32) -> bool {
    signal >= 1 && signal <= 64 && (SUPPORTED & bit(signal) != 0)
}

pub const fn bit(signal: i32) -> u64 {
    1 << (signal - 1)
}

/// Mask out signals that POSIX forbids blocking (`SIGKILL = 9`, `SIGSTOP = 19`).
pub const fn sanitize_mask(blocked: u64) -> u64 {
    const UNBLOCKABLE: u64 = bit(9) | bit(19);
    blocked & !UNBLOCKABLE
}

pub const fn supported(signal: i32) -> bool {
    (signal >= 1 && signal <= 64) && CATCHABLE & bit(signal) != 0
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SignalAction {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: u64,
}

impl SignalAction {
    pub fn ignores(self, signal: i32) -> bool {
        if matches!(signal, SIGKILL | SIGSTOP) {
            return false;
        }
        self.handler == 1 || (self.handler == 0 && DEFAULT_IGNORED & bit(signal) != 0)
    }
}

#[derive(Debug, Default)]
pub struct Signals {
    actions: [SignalAction; SUPPORTED.count_ones() as usize],
    /// Signals set to `SIG_IGN`.
    ignored: u64,
    /// Signals with a handler.
    caught: u64,
    pending: u64,
    blocked: u64,
}

impl Signals {
    fn index(signal: i32) -> usize {
        debug_assert!(supported(signal));
        signal as usize - 1
    }

    pub fn action(&self, signal: i32) -> SignalAction {
        if matches!(signal, SIGKILL | SIGSTOP) {
            return SignalAction::default();
        }
        self.actions[Self::index(signal)]
    }

    pub fn set_action(&mut self, signal: i32, action: SignalAction) {
        self.actions[Self::index(signal)] = action;
        self.ignored &= !bit(signal);
        self.caught &= !bit(signal);
        match action.handler {
            0 => {}
            1 => self.ignored |= bit(signal),
            _ => self.caught |= bit(signal),
        }
        if action.ignores(signal) {
            self.pending &= !bit(signal);
        }
    }

    pub fn blocked(&self) -> u64 {
        self.blocked
    }

    pub fn set_blocked(&mut self, blocked: u64) {
        self.blocked = sanitize_mask(blocked);
    }

    fn apply_job_control_cancellation(&mut self, signal: i32) {
        if signal == SIGCONT {
            self.pending &= !STOP_MASK;
        } else if is_stop_signal(signal) {
            self.pending &= !bit(SIGCONT);
        }
    }

    pub fn queue(&mut self, signal: i32) -> bool {
        self.apply_job_control_cancellation(signal);
        if self.action(signal).ignores(signal) {
            return false;
        }
        self.pending |= bit(signal);
        self.blocked & bit(signal) == 0
    }

    /// Queue a process-wide signal regardless of any single thread's mask,
    /// returning `true` if the signal is not ignored by the process's action.
    pub fn queue_process(&mut self, signal: i32) -> bool {
        self.apply_job_control_cancellation(signal);
        if self.action(signal).ignores(signal) {
            return false;
        }
        self.pending |= bit(signal);
        true
    }

    /// Bitmask of supported signals whose current disposition ignores them
    /// (`SIG_IGN`, or `SIG_DFL` if that does nothing; never `SIGKILL`/`SIGSTOP`).
    pub fn ignored_mask(&self) -> u64 {
        self.ignored | (DEFAULT_IGNORED & !self.caught)
    }

    /// The signals set to `SIG_IGN`, and those with a handler.
    pub fn dispositions(&self) -> (u64, u64) {
        (self.ignored, self.caught)
    }

    /// Children leave no status to wait for.
    pub fn discards_children(&self) -> bool {
        let action = self.action(SIGCHLD);
        action.handler == 1 || action.flags & SA_NOCLDWAIT != 0
    }

    /// Queue `SIGCHLD` because a child stopped or continued.
    pub fn queue_child_stop(&mut self) -> bool {
        self.action(SIGCHLD).flags & SA_NOCLDSTOP == 0 && self.queue_process(SIGCHLD)
    }

    /// Queued for the whole process.
    pub fn pending(&self) -> u64 {
        self.pending
    }

    /// Next unmasked, non-ignored pending signal considering both a thread's
    /// directed `thread_pending` mask and the process's shared `pending` mask
    /// against `blocked`. `SIGKILL` always takes priority over lower signals.
    pub fn next_pending_for(&self, thread_pending: u64, blocked: u64) -> Option<i32> {
        let deliverable = (thread_pending | self.pending)
            & !sanitize_mask(blocked)
            & SUPPORTED
            & !self.ignored_mask();
        if deliverable & bit(SIGKILL) != 0 {
            return Some(SIGKILL);
        }
        (deliverable != 0).then(|| deliverable.trailing_zeros() as i32 + 1)
    }

    /// Dequeue one deliverable signal for a thread with `(thread_pending, blocked)`.
    /// Scrubs ignored bits, prioritizes `SIGKILL`, and prefers thread-directed
    /// signals over process-wide ones, returning `(signal, action, new_blocked_mask)`.
    pub fn take_pending_for(
        &mut self,
        thread_pending: &mut u64,
        blocked: u64,
    ) -> Option<(i32, SignalAction, u64)> {
        let ignored = self.ignored_mask();
        *thread_pending &= !ignored;
        self.pending &= !ignored;

        let masked = sanitize_mask(blocked);
        if (*thread_pending | self.pending) & bit(SIGKILL) != 0 {
            *thread_pending &= !bit(SIGKILL);
            self.pending &= !bit(SIGKILL);
            return Some((SIGKILL, SignalAction::default(), masked));
        }

        let thread_avail = *thread_pending & !masked & SUPPORTED;
        let signal = if thread_avail != 0 {
            let sig = thread_avail.trailing_zeros() as i32 + 1;
            *thread_pending &= !bit(sig);
            sig
        } else {
            let proc_avail = self.pending & !masked & SUPPORTED;
            if proc_avail == 0 {
                return None;
            }
            let sig = proc_avail.trailing_zeros() as i32 + 1;
            self.pending &= !bit(sig);
            sig
        };
        let (action, new_mask) = self.start_handler(signal, masked);
        Some((signal, action, new_mask))
    }

    /// The action and the mask for a signal that the thread caused itself and
    /// that can not wait, or `None` if it has to end the process.
    pub fn force(&mut self, signal: i32, blocked: u64) -> Option<(SignalAction, u64)> {
        (self.caught & !blocked & bit(signal) != 0).then(|| self.start_handler(signal, blocked))
    }

    /// The action of `signal` and the mask its handler runs with. A one-shot
    /// handler is gone afterwards.
    fn start_handler(&mut self, signal: i32, blocked: u64) -> (SignalAction, u64) {
        let action = self.action(signal);
        if action.handler <= 1 {
            return (action, blocked);
        }
        let mut mask = blocked | action.mask;
        if action.flags & SA_NODEFER == 0 {
            mask |= bit(signal);
        }
        if action.flags & SA_RESETHAND != 0 {
            self.set_action(
                signal,
                SignalAction {
                    handler: 0,
                    ..action
                },
            );
        }
        (action, sanitize_mask(mask))
    }

    pub fn next_pending(&self) -> Option<i32> {
        self.next_pending_for(0, self.blocked)
    }

    /// Whether any pending signal (thread or process) matches `mask`,
    /// regardless of whether it is blocked. Used by `signalfd4`.
    pub fn pending_matching(&self, thread_pending: u64, mask: u64) -> bool {
        let masked = sanitize_mask(mask);
        ((thread_pending | self.pending) & masked & SUPPORTED & !self.ignored_mask()) != 0
    }

    /// Dequeue one pending signal matching `mask`, preferring thread-directed
    /// signals over process-wide ones. Used by `signalfd4`.
    pub fn take_matching(&mut self, thread_pending: &mut u64, mask: u64) -> Option<i32> {
        let ignored = self.ignored_mask();
        *thread_pending &= !ignored;
        self.pending &= !ignored;
        let masked = sanitize_mask(mask);
        let thread_avail = *thread_pending & masked & SUPPORTED;
        if thread_avail != 0 {
            let sig = thread_avail.trailing_zeros() as i32 + 1;
            *thread_pending &= !bit(sig);
            return Some(sig);
        }
        let proc_avail = self.pending & masked & SUPPORTED;
        if proc_avail != 0 {
            let sig = proc_avail.trailing_zeros() as i32 + 1;
            self.pending &= !bit(sig);
            return Some(sig);
        }
        None
    }

    pub fn take_pending(&mut self) -> Option<(i32, SignalAction, u64)> {
        let old_mask = self.blocked;
        let mut none = 0u64;
        let (signal, action, new_mask) = self.take_pending_for(&mut none, old_mask)?;
        self.blocked = new_mask;
        Some((signal, action, old_mask))
    }

    pub fn fork(&self) -> Self {
        Self {
            actions: self.actions,
            ignored: self.ignored,
            caught: self.caught,
            pending: 0,
            blocked: self.blocked,
        }
    }

    pub fn reset_for_exec(&mut self) {
        for signal in (1..=31).filter(|&signal| supported(signal)) {
            // Flags such as SA_NOCLDWAIT are not for the new program.
            let action = SignalAction {
                handler: u64::from(self.ignored & bit(signal) != 0),
                ..Default::default()
            };
            self.set_action(signal, action);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_signals_coalesce_and_mask_is_restored() {
        let mut signals = Signals::default();
        assert!(!signals.queue(SIGWINCH));
        signals.set_action(
            SIGWINCH,
            SignalAction {
                handler: 100,
                mask: bit(SIGHUP),
                ..Default::default()
            },
        );
        signals.set_blocked(bit(SIGWINCH));
        assert!(!signals.queue(SIGWINCH));
        assert!(!signals.queue(SIGWINCH));
        assert_eq!(signals.next_pending(), None);
        assert_eq!(signals.fork().next_pending(), None);
        signals.set_blocked(0);
        let (signal, action, prior) = signals.take_pending().unwrap();
        assert_eq!(signal, SIGWINCH);
        assert_eq!(action.handler, 100);
        assert_eq!(prior, 0);
        assert_eq!(signals.blocked(), bit(SIGHUP) | bit(SIGWINCH));
        assert!(!signals.queue(SIGHUP));
        signals.set_blocked(prior);
        assert_eq!(signals.take_pending().map(|item| item.0), Some(SIGHUP));
        assert_eq!(signals.next_pending(), None);
        signals.reset_for_exec();
        assert_eq!(signals.action(SIGWINCH), SignalAction::default());
    }

    #[test]
    fn exec_keeps_only_ignored_signals() {
        let mut signals = Signals::default();
        let discard = SignalAction {
            flags: SA_NOCLDWAIT,
            ..Default::default()
        };
        signals.set_action(SIGCHLD, discard);
        signals.set_action(
            SIGPIPE,
            SignalAction {
                handler: 1,
                ..Default::default()
            },
        );
        assert!(signals.discards_children());
        assert!(signals.fork().discards_children());
        signals.reset_for_exec();
        assert!(!signals.discards_children());
        assert_eq!(signals.action(SIGCHLD), SignalAction::default());
        assert!(signals.action(SIGPIPE).ignores(SIGPIPE));
    }

    fn handler(flags: u64) -> SignalAction {
        SignalAction {
            handler: 100,
            flags,
            ..Default::default()
        }
    }

    #[test]
    fn default_actions() {
        let mut signals = Signals::default();
        let ignored = [17, 18, 23, 28];
        for signal in 1..=31 {
            assert!(is_supported_kill_signal(signal));
            assert_eq!(supported(signal), signal != SIGKILL && signal != SIGSTOP);
            assert_eq!(
                signals.action(signal).ignores(signal),
                ignored.contains(&signal)
            );
            assert_eq!(signals.queue(signal), !ignored.contains(&signal));
        }
        for signal in [-1, 0, 32, 34, 64, 65] {
            assert!(!is_supported_kill_signal(signal));
            assert!(!supported(signal));
        }
        assert_eq!(
            signals.ignored_mask(),
            ignored.iter().fold(0, |mask, &signal| mask | bit(signal))
        );
    }

    #[test]
    fn dispositions_follow_every_change() {
        let mut signals = Signals::default();
        let ignore = SignalAction {
            handler: 1,
            ..Default::default()
        };
        signals.set_action(SIGCHLD, handler(0));
        signals.set_action(SIGSEGV, ignore);
        assert_eq!(signals.dispositions(), (bit(SIGSEGV), bit(SIGCHLD)));
        assert_eq!(signals.fork().dispositions(), signals.dispositions());
        assert_eq!(signals.ignored_mask() & bit(SIGCHLD), 0);
        signals.set_action(SIGSEGV, handler(0));
        signals.set_action(SIGCHLD, SignalAction::default());
        assert_eq!(signals.dispositions(), (0, bit(SIGSEGV)));
        assert_ne!(signals.ignored_mask() & bit(SIGCHLD), 0);
    }

    #[test]
    fn nodefer_leaves_the_signal_unblocked() {
        let mut signals = Signals::default();
        for (flags, blocked) in [(0, bit(SIGUSR2)), (SA_NODEFER, 0)] {
            signals.set_action(SIGUSR2, handler(flags));
            signals.queue(SIGUSR2);
            assert_eq!(
                signals.take_pending_for(&mut 0, 0),
                Some((SIGUSR2, handler(flags), blocked))
            );
        }
        // The mask of the action still counts.
        let masked = SignalAction {
            mask: bit(SIGUSR2) | bit(SIGKILL),
            ..handler(SA_NODEFER)
        };
        signals.set_action(SIGUSR2, masked);
        signals.queue(SIGUSR2);
        let taken = signals.take_pending_for(&mut 0, bit(SIGHUP));
        assert_eq!(taken, Some((SIGUSR2, masked, bit(SIGUSR2) | bit(SIGHUP))));
    }

    #[test]
    fn resethand_runs_the_handler_once() {
        let mut signals = Signals::default();
        signals.set_action(SIGSEGV, handler(SA_RESETHAND));
        signals.queue(SIGSEGV);
        let (_, action, mask) = signals.take_pending_for(&mut 0, 0).unwrap();
        assert_eq!((action.handler, mask), (100, bit(SIGSEGV)));
        assert_eq!(signals.action(SIGSEGV).handler, 0);
        assert_eq!(signals.dispositions(), (0, 0));
        signals.queue(SIGSEGV);
        let (_, action, mask) = signals.take_pending_for(&mut 0, 0).unwrap();
        assert_eq!((action.handler, mask), (0, 0));
    }

    #[test]
    fn forced_signals_need_a_handler_that_can_run() {
        let mut signals = Signals::default();
        assert_eq!(signals.force(SIGSEGV, 0), None);
        signals.set_action(
            SIGSEGV,
            SignalAction {
                handler: 1,
                ..Default::default()
            },
        );
        assert_eq!(signals.force(SIGSEGV, 0), None);
        signals.set_action(SIGSEGV, handler(0));
        assert_eq!(signals.force(SIGSEGV, bit(SIGSEGV)), None);
        assert_eq!(
            signals.force(SIGSEGV, bit(SIGHUP)),
            Some((handler(0), bit(SIGSEGV) | bit(SIGHUP)))
        );
        assert_eq!(signals.pending(), 0);
    }

    #[test]
    fn nocldstop_hides_stops_but_not_exits() {
        let mut signals = Signals::default();
        signals.set_action(SIGCHLD, handler(0));
        assert!(signals.queue_child_stop());
        signals.set_action(SIGCHLD, handler(SA_NOCLDSTOP));
        signals.take_pending_for(&mut 0, 0);
        assert!(!signals.queue_child_stop());
        assert_eq!(signals.pending(), 0);
        assert!(signals.queue_process(SIGCHLD));
    }

    #[test]
    fn abort_can_be_caught_and_ignored() {
        let mut signals = Signals::default();
        assert!(!SignalAction::default().ignores(SIGABRT));
        let caught = SignalAction {
            handler: 100,
            ..Default::default()
        };
        signals.set_action(SIGABRT, caught);
        // Its neighbours in the action table keep their own entries.
        assert_eq!(signals.action(SIGABRT), caught);
        assert_eq!(signals.action(SIGQUIT), SignalAction::default());
        assert_eq!(signals.action(SIGBUS), SignalAction::default());
        signals.queue(SIGABRT);
        assert_eq!(signals.take_pending().map(|item| item.0), Some(SIGABRT));
    }
}
