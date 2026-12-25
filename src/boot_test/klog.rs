//! Kernel log checks: what is logged, `/dev/kmsg`, `/proc/kmsg`, and logging
//! from awkward places.

use crate::fs::{self, Errno, Fd, OpenFlags, Whence};
use crate::klog::{self, Caller};
use crate::task::ExitStatus;
use crate::{kinfo, scheduler, serial_println};
use alloc::string::String;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

type Check = Result<bool, Errno>;

pub fn klog_test() -> bool {
    let console_level = klog::console_level();
    let mut passed = true;
    for (name, test) in [
        ("records", records as fn() -> Check),
        ("under the scheduler lock", under_scheduler_lock),
        ("/dev/kmsg", dev_kmsg),
        ("/proc/kmsg", proc_kmsg),
        ("blocking reader", blocking_reader),
        ("overrun", overrun),
    ] {
        let result = test();
        klog::set_console_level(console_level);
        if result != Ok(true) {
            serial_println!("boot-test: klog: {} FAILED ({:?})", name, result);
            passed = false;
        }
    }
    // Later tests compare free memory: let the tasks used here finish.
    passed &= wait_until(|| {
        klog::screen_idle()
            && !scheduler::snapshots()
                .iter()
                .any(|task| ["klog-reader", "klog-writer"].contains(&task.name))
    });
    serial_println!(
        "boot-test: kernel log {}",
        if passed { "PASS" } else { "FAIL" }
    );
    passed
}

/// Leveled messages are logged with the running task's id; plain console
/// output is not logged.
fn records() -> Check {
    let task = scheduler::current().map_or(0, |task| task.0);
    let logged = klog::find("boot-test: starting.")
        .is_some_and(|meta| meta.level == 6 && meta.caller == Caller::Task(task));
    serial_println!("boot-test: plain serial output.");
    Ok(logged && task != 0 && klog::find("plain serial output").is_none())
}

fn under_scheduler_lock() -> Check {
    scheduler::with_scheduler(|_| kinfo!("boot-test: logged under the scheduler lock"));
    Ok(klog::find("logged under the scheduler lock").is_some())
}

fn open_kmsg() -> Result<Fd, Errno> {
    let fd = fs::open("/dev/kmsg", OpenFlags::READ | OpenFlags::NONBLOCK)?;
    fs::lseek(fd, 0, Whence::End)?;
    Ok(fd)
}

fn read_line(fd: Fd) -> Result<String, Errno> {
    let mut buffer = [0; 512];
    let count = fs::read(fd, &mut buffer)?;
    Ok(String::from_utf8_lossy(&buffer[..count]).into_owned())
}

fn dev_kmsg() -> Check {
    let [first, second] = [open_kmsg()?, open_kmsg()?];
    let idle = read_line(first) == Err(Errno::EAGAIN);
    let writer = fs::open("/dev/kmsg", OpenFlags::WRITE)?;
    fs::write(writer, b"<5>boot-test: kmsg one\n")?;
    fs::write(writer, b"boot-test: kmsg two\n")?;
    let too_long = fs::write(writer, &[b'x'; 2000]) == Err(Errno::EINVAL);
    fs::close(writer)?;
    // User facility (1 << 3) with level 5, then with the default level 4.
    let mut lines = true;
    for fd in [first, second] {
        let (one, two) = (read_line(fd)?, read_line(fd)?);
        lines &= one.starts_with("13,") && one.ends_with(";boot-test: kmsg one\n");
        lines &= two.starts_with("12,") && two.contains(",-,caller=T");
        lines &= read_line(fd) == Err(Errno::EAGAIN);
    }
    // A record that does not fit is an error and is skipped.
    kinfo!("boot-test: kmsg three");
    let short = fs::read(first, &mut [0; 8]) == Err(Errno::EINVAL)
        && read_line(first) == Err(Errno::EAGAIN);
    let seek = fs::lseek(first, 0, Whence::Current) == Err(Errno::EINVAL)
        && fs::lseek(first, 5, Whence::Set) == Err(Errno::ESPIPE)
        && fs::lseek(first, 0, Whence::Set)? == 0
        && read_line(first)?.contains(",0,0,-,caller=T0;")
        && fs::lseek(second, 0, Whence::Data)? == 0
        && read_line(second).is_ok();
    fs::close(first)?;
    fs::close(second)?;
    Ok(idle && too_long && lines && short && seek)
}

fn proc_kmsg() -> Check {
    let fd = fs::open("/proc/kmsg", OpenFlags::READ | OpenFlags::NONBLOCK)?;
    let mut started = false;
    let mut buffer = [0; 100];
    // Messages longer than the buffer arrive in parts.
    while let Ok(count) = fs::read(fd, &mut buffer) {
        started |= buffer[..count].starts_with(b"<6>[ ");
    }
    klog::log_from_program("<3>boot-test: consumed once");
    let line = read_line(fd)?;
    let taken = line.starts_with("<11>[") && line.ends_with("] boot-test: consumed once\n");
    let empty = read_line(fd) == Err(Errno::EAGAIN);
    fs::close(fd)?;

    kinfo!("boot-test: newest one");
    kinfo!("boot-test: newest two");
    let size = klog::newest(usize::MAX, false).len();
    // One byte short: whole messages are dropped from the start.
    let shorter = klog::newest(size - 1, false);
    let newest = shorter.len() < size
        && shorter.starts_with(b"<6>[")
        && shorter.ends_with(b"newest two\n")
        && klog::unread_bytes() > 0
        && klog::newest(usize::MAX, true).len() >= size
        && klog::newest(usize::MAX, false).len() < size;
    Ok(started && taken && empty && newest)
}

const WRITERS: u64 = 4;
const MESSAGES: u64 = 200;
static WRITERS_STARTED: AtomicU64 = AtomicU64::new(0);
static READER_SAW: AtomicU64 = AtomicU64::new(0);
static READER_READY: AtomicUsize = AtomicUsize::new(0);
/// 0 while running, then 1 for success or 2 for failure.
static READER_RESULT: AtomicUsize = AtomicUsize::new(0);

/// Reads with blocking reads until every message of every writer was seen,
/// each writer's in order.
fn reader_task() -> ! {
    let result = (|| -> Check {
        let fd = fs::open("/dev/kmsg", OpenFlags::READ)?;
        fs::lseek(fd, 0, Whence::End)?;
        READER_READY.store(1, Ordering::Release);
        let mut next = [0; WRITERS as usize];
        while next.iter().sum::<u64>() < WRITERS * MESSAGES {
            let line = read_line(fd)?;
            let Some((_, tail)) = line.split_once(";klog-writer ") else {
                continue;
            };
            let mut numbers = tail.split_whitespace().flat_map(str::parse::<u64>);
            let (Some(writer), Some(index)) = (numbers.next(), numbers.next()) else {
                return Ok(false);
            };
            if next[writer as usize] != index {
                return Ok(false);
            }
            next[writer as usize] += 1;
            READER_SAW.fetch_add(1, Ordering::Relaxed);
        }
        fs::close(fd)?;
        Ok(true)
    })();
    READER_RESULT.store(if result == Ok(true) { 1 } else { 2 }, Ordering::Release);
    scheduler::exit(ExitStatus(0))
}

fn writer_task() -> ! {
    let writer = WRITERS_STARTED.fetch_add(1, Ordering::Relaxed);
    for index in 0..MESSAGES {
        kinfo!("klog-writer {} {}", writer, index);
        if index % 16 == 0 {
            scheduler::yield_now();
        }
    }
    scheduler::exit(ExitStatus(0))
}

fn wait_until(mut done: impl FnMut() -> bool) -> bool {
    let deadline = crate::time::now_ns() + 10_000_000_000;
    while !done() {
        if crate::time::now_ns() > deadline {
            return false;
        }
        scheduler::sleep_ms(1);
    }
    true
}

fn blocking_reader() -> Check {
    klog::set_console_level(4);
    scheduler::spawn_kernel_task(reader_task, "klog-reader");
    if !wait_until(|| READER_READY.load(Ordering::Acquire) == 1) {
        return Ok(false);
    }
    // Long enough for the reader to block: only a wakeup lets it finish.
    scheduler::sleep_ms(20);
    for _ in 0..WRITERS {
        scheduler::spawn_kernel_task(writer_task, "klog-writer");
    }
    let finished = wait_until(|| READER_RESULT.load(Ordering::Acquire) != 0);
    if !finished {
        serial_println!(
            "boot-test: klog: reader stuck after {} messages",
            READER_SAW.load(Ordering::Relaxed)
        );
    }
    Ok(READER_RESULT.load(Ordering::Acquire) == 1)
}

/// A reader that falls behind is told once, then continues with the oldest
/// message that is left. Last, because it pushes everything else out.
fn overrun() -> Check {
    klog::set_console_level(4);
    let fd = open_kmsg()?;
    for index in 0..klog::CAPACITY / 64 {
        kinfo!("boot-test: filling the log, message number {:08}", index);
    }
    let told = read_line(fd) == Err(Errno::EPIPE);
    let continues = read_line(fd)?.contains("message number") && read_line(fd).is_ok();
    fs::close(fd)?;
    Ok(told && continues)
}
