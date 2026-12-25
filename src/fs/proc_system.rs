//! `/proc/loadavg`, `/proc/stat` and `/proc/uptime`, in the format of Linux.

use super::proc_pid::format::{CLOCK_TICKS, clock_ticks};
use crate::scheduler::{PROCESSES, with_scheduler};
use crate::task::CpuTicks;
use crate::time::{TICK_HZ, now_ns, realtime_ns};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// Timer ticks in the unit userspace expects.
fn clock(ticks: u64) -> u64 {
    ticks * CLOCK_TICKS / u64::from(TICK_HZ)
}

/// The load averages, runnable and existing threads, and the newest PID.
pub fn loadavg() -> Vec<u8> {
    let (averages, runnable, tasks, last) = with_scheduler(|scheduler| {
        (
            scheduler.load.hundredths(),
            scheduler.runnable_count(),
            scheduler.task_count(),
            PROCESSES.lock().last_number(),
        )
    });
    let mut text = String::new();
    for average in averages {
        let _ = write!(text, "{}.{:02} ", average / 100, average % 100);
    }
    let _ = writeln!(text, "{runnable}/{tasks} {last}");
    text.into_bytes()
}

/// Seconds since boot, and those spent idle, summed over all CPUs.
pub fn uptime() -> Vec<u8> {
    let idle = with_scheduler(|scheduler| {
        let ticks = scheduler.cpu_ticks().iter();
        ticks.map(|ticks| ticks.idle).sum()
    });
    let mut text = String::new();
    for (time, end) in [(clock_ticks(now_ns()), ' '), (clock(idle), '\n')] {
        let _ = write!(
            text,
            "{}.{:02}{end}",
            time / CLOCK_TICKS,
            time % CLOCK_TICKS
        );
    }
    text.into_bytes()
}

/// What the CPUs did since boot. Without the lines SaeOS has no data for.
pub fn stat() -> Vec<u8> {
    let (cpus, switches, created, runnable) = with_scheduler(|scheduler| {
        (
            scheduler.cpu_ticks().to_vec(),
            scheduler.stats().context_switches,
            scheduler.created_count(),
            scheduler.runnable_count(),
        )
    });
    let mut text = String::new();
    // The rest is waiting for disks, interrupts and virtualization.
    let mut line = |name: &str, ticks: CpuTicks| {
        let CpuTicks {
            user,
            nice,
            system,
            idle,
        } = ticks;
        let [user, nice, system, idle] = [user, nice, system, idle].map(clock);
        let _ = writeln!(text, "{name} {user} {nice} {system} {idle} 0 0 0 0 0 0");
    };
    let total = cpus.iter().fold(CpuTicks::default(), |sum, cpu| CpuTicks {
        user: sum.user + cpu.user,
        nice: sum.nice + cpu.nice,
        system: sum.system + cpu.system,
        idle: sum.idle + cpu.idle,
    });
    // Two spaces, so that the columns line up with those of each CPU.
    line("cpu ", total);
    for (index, cpu) in cpus.into_iter().enumerate() {
        line(&alloc::format!("cpu{index}"), cpu);
    }
    let _ = writeln!(text, "ctxt {switches}");
    // Without a clock, time starts at boot.
    let boot = realtime_ns().map_or(0, |now| now.saturating_sub(now_ns()) / NANOS_PER_SECOND);
    let _ = writeln!(text, "btime {boot}");
    let _ = writeln!(text, "processes {created}");
    let _ = writeln!(text, "procs_running {runnable}\nprocs_blocked 0");
    text.into_bytes()
}
