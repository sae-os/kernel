//! PID allocation, as in Linux.
//!
//! One sequence of numbers serves threads, processes, process groups and
//! sessions: a process has the number of its first thread. Numbers count up
//! and start over at [`RESERVED`] once they reach `kernel.pid_max`, skipping
//! those still in use.
//!
//! A number is only what userspace calls a task. Inside the kernel a task is
//! its [`TaskId`](crate::task::TaskId), which is never used again.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

/// After the first pass, numbers below this are left alone. They mostly
/// belong to tasks that run forever.
pub const RESERVED: u64 = 300;
/// The first number handed out; 1 is init.
const FIRST: u64 = 2;
/// Limits of `kernel.pid_max` on a 64-bit Linux.
#[cfg(feature = "sysctl")]
const MAX_RANGE: core::ops::RangeInclusive<u64> = RESERVED + 1..=4 * 1024 * 1024;

/// `kernel.pid_max`: every number is below this.
static MAX: AtomicU64 = AtomicU64::new(32768);

pub fn max() -> u64 {
    MAX.load(Ordering::Relaxed)
}

/// `kernel.pid_max`.
#[cfg(feature = "sysctl")]
pub fn register_settings(registry: &mut crate::sysctl::Registry) {
    use crate::fs::Errno;
    use alloc::sync::Arc;

    registry
        .register(crate::sysctl::Setting {
            name: "kernel.pid_max",
            kind: crate::sysctl::ValueType::Text,
            read: Arc::new(|| alloc::format!("{}\n", max()).into_bytes()),
            write: Arc::new(|bytes| {
                let value = core::str::from_utf8(bytes)
                    .ok()
                    .and_then(|text| text.trim_ascii().parse().ok())
                    .filter(|value| MAX_RANGE.contains(value))
                    .ok_or(Errno::EINVAL)?;
                MAX.store(value, Ordering::Relaxed);
                Ok(())
            }),
        })
        .expect("unique pid settings");
}

#[derive(Debug)]
pub struct PidAllocator {
    next: u64,
    /// Handed out to a thread that is not in the process table yet.
    pending: Vec<u64>,
}

impl Default for PidAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl PidAllocator {
    pub const fn new() -> Self {
        Self {
            next: FIRST,
            pending: Vec::new(),
        }
    }

    /// The next free number below `max`. `in_use` lists the numbers in use,
    /// in any order and with repeats. `None` if all are taken.
    pub fn allocate<I: Iterator<Item = u64>>(
        &mut self,
        max: u64,
        in_use: impl Fn() -> I,
    ) -> Option<u64> {
        let first = if self.next > RESERVED {
            RESERVED
        } else {
            FIRST
        };
        let start = if self.next < max { self.next } else { first };
        let taken = |number| self.pending.contains(&number) || in_use().any(|used| used == number);
        let number = if taken(start) {
            // Collect the numbers once instead of searching for each try.
            let used: BTreeSet<u64> = in_use().chain(self.pending.iter().copied()).collect();
            (start..max)
                .chain(first..start)
                .find(|number| !used.contains(number))?
        } else {
            start
        };
        self.next = number + 1;
        Some(number)
    }

    /// The number handed out most recently.
    pub fn last(&self) -> u64 {
        self.next - 1
    }

    /// Keep `number` in use until [`release`](Self::release).
    pub fn hold(&mut self, number: u64) {
        self.pending.push(number);
    }

    pub fn release(&mut self, number: u64) {
        self.pending.retain(|&pending| pending != number);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next(pids: &mut PidAllocator, max: u64, used: &[u64]) -> Option<u64> {
        pids.allocate(max, || used.iter().copied())
    }

    #[test]
    fn numbers_count_up_and_are_not_reused_at_once() {
        let mut pids = PidAllocator::new();
        assert_eq!(next(&mut pids, 1000, &[1]), Some(2));
        assert_eq!(next(&mut pids, 1000, &[1]), Some(3));
        assert_eq!(next(&mut pids, 1000, &[1, 4, 5, 5]), Some(6));
    }

    #[test]
    fn after_wrapping_the_reserved_numbers_are_skipped() {
        let mut pids = PidAllocator::new();
        for expected in 2..310 {
            assert_eq!(next(&mut pids, 310, &[1]), Some(expected));
        }
        assert_eq!(next(&mut pids, 310, &[1, 300, 301]), Some(302));
    }

    #[test]
    fn a_full_range_fails_until_a_number_is_free() {
        let mut pids = PidAllocator::new();
        pids.next = 305;
        let used: Vec<u64> = (300..310).collect();
        assert_eq!(next(&mut pids, 310, &used), None);
        assert_eq!(next(&mut pids, 310, &used[..9]), Some(309));
        assert_eq!(next(&mut pids, 310, &used[1..]), Some(300));
    }

    #[test]
    fn a_lower_limit_applies_to_the_next_number() {
        let mut pids = PidAllocator::new();
        pids.next = 5000;
        assert_eq!(next(&mut pids, 400, &[]), Some(300));
    }

    #[test]
    fn a_held_number_is_in_use() {
        let mut pids = PidAllocator::new();
        pids.hold(2);
        assert_eq!(next(&mut pids, 1000, &[]), Some(3));
        pids.release(2);
        pids.next = 2;
        assert_eq!(next(&mut pids, 1000, &[]), Some(2));
    }
}
