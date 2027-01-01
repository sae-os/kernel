//! Kernel log: the leveled macros (`kerror!` through `ktrace!`) store each
//! message as a record in a ring, with its time, severity and caller, and
//! print it on the console (the serial port and the screen) if it is below
//! the console level.
//!
//! `println!` and `serial_println!` talk to a person or a test and are not
//! logged.
//!
//! Messages may come from anywhere: interrupt handlers, the fatal path, and
//! code that holds the scheduler lock. So the ring never allocates, its lock
//! is a leaf (nothing else is taken or called while it is held), and the
//! caller's id comes from per-CPU state, not from the scheduler.
//!
//! The serial port is written at once. The screen has locks that the caller
//! may hold and is slow, so once the scheduler runs, a task draws on it. It
//! cannot be woken from here either (that takes the scheduler lock): a
//! message only sets [`PENDING`], and the next timer tick wakes the task.

use crate::arch::x86_64::{irq, percpu};
pub use crate::klog_ring::{Caller, Cursor, Read, Record, Text};
use crate::klog_ring::{FACILITY_KERNEL, Meta, Ring, parse_priority};
use crate::scheduler::KLOG_WAIT;
use crate::sync::IrqSpinMutex;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

pub const CAPACITY: usize = crate::limits::LOG_KIB * 1024;

static LOG: IrqSpinMutex<Ring<CAPACITY>> = IrqSpinMutex::new(Ring::new());

/// Severities, numbered as in Linux.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Error,
    Warn,
    Info,
    Debug,
    /// Frequent events. Linux has no such level; stored as debug.
    Trace,
}

impl Level {
    const fn number(self) -> u8 {
        match self {
            Level::Error => 3,
            Level::Warn => 4,
            Level::Info => 6,
            Level::Debug | Level::Trace => 7,
        }
    }
}

const EMERGENCY: u8 = 0;
/// Level of messages written by programs without one.
static DEFAULT_MESSAGE_LEVEL: AtomicU8 = AtomicU8::new(4);
/// `kernel.dmesg_restrict`: reading the log takes `can_syslog`.
static RESTRICTED: AtomicBool = AtomicBool::new(false);

/// Console level that shows info and everything more severe.
pub const DEFAULT_CONSOLE_LEVEL: u8 = 7;
/// Console level that shows (and starts storing) debug messages.
const DEBUG_CONSOLE_LEVEL: u8 = 8;

/// Messages below this level are printed on the console.
static CONSOLE_LEVEL: AtomicU8 = AtomicU8::new(if cfg!(feature = "scheduler-debug") {
    DEBUG_CONSOLE_LEVEL
} else {
    DEFAULT_CONSOLE_LEVEL
});
static TRACE: AtomicBool = AtomicBool::new(false);

pub fn console_level() -> u8 {
    CONSOLE_LEVEL.load(Ordering::Relaxed)
}

pub fn set_console_level(level: u8) {
    CONSOLE_LEVEL.store(level, Ordering::Relaxed);
    SILENCED_LEVEL.store(0, Ordering::Relaxed);
}

/// The console level before [`silence_console`]; 0 if it is not silenced.
static SILENCED_LEVEL: AtomicU8 = AtomicU8::new(0);

/// Show only emergencies, until [`restore_console`] or a new level.
pub fn silence_console() {
    let level = CONSOLE_LEVEL.swap(MINIMUM_CONSOLE_LEVEL, Ordering::Relaxed);
    let _ = SILENCED_LEVEL.compare_exchange(0, level, Ordering::Relaxed, Ordering::Relaxed);
}

pub fn restore_console() {
    let level = SILENCED_LEVEL.swap(0, Ordering::Relaxed);
    if level != 0 {
        CONSOLE_LEVEL.store(level, Ordering::Relaxed);
    }
}

pub fn restricted() -> bool {
    RESTRICTED.load(Ordering::Relaxed)
}

pub fn set_restricted(restricted: bool) {
    RESTRICTED.store(restricted, Ordering::Relaxed);
}

/// Console level below which nothing can be hidden: emergencies always show.
const MINIMUM_CONSOLE_LEVEL: u8 = 1;

/// `kernel.dmesg_restrict` and `kernel.printk`. The latter is, as in Linux,
/// the console level, the level of messages without one, and the minimum and
/// default console level; only the first two can change.
#[cfg(feature = "sysctl")]
pub fn register_settings(registry: &mut crate::sysctl::Registry) {
    use crate::fs::Errno;
    use crate::sysctl::{Setting, ValueType};
    use alloc::sync::Arc;

    let settings = [
        Setting {
            name: "kernel.dmesg_restrict",
            kind: ValueType::Boolean,
            read: Arc::new(|| alloc::format!("{}\n", u8::from(restricted())).into_bytes()),
            write: Arc::new(|bytes| {
                set_restricted(bytes.trim_ascii() == b"1");
                Ok(())
            }),
        },
        Setting {
            name: "kernel.printk",
            kind: ValueType::Text,
            read: Arc::new(|| {
                alloc::format!(
                    "{}\t{}\t{}\t{}\n",
                    console_level(),
                    DEFAULT_MESSAGE_LEVEL.load(Ordering::Relaxed),
                    MINIMUM_CONSOLE_LEVEL,
                    DEFAULT_CONSOLE_LEVEL
                )
                .into_bytes()
            }),
            write: Arc::new(|bytes| {
                let text = core::str::from_utf8(bytes).map_err(|_| Errno::EINVAL)?;
                let mut values = [
                    console_level(),
                    DEFAULT_MESSAGE_LEVEL.load(Ordering::Relaxed),
                    MINIMUM_CONSOLE_LEVEL,
                    DEFAULT_CONSOLE_LEVEL,
                ];
                let mut words = text.split_ascii_whitespace();
                for (value, word) in values.iter_mut().zip(&mut words) {
                    *value = word.parse().map_err(|_| Errno::EINVAL)?;
                }
                let [console, message, minimum, default] = values;
                if words.next().is_some()
                    || message > 7
                    || minimum != MINIMUM_CONSOLE_LEVEL
                    || default != DEFAULT_CONSOLE_LEVEL
                {
                    return Err(Errno::EINVAL);
                }
                set_console_level(console.max(MINIMUM_CONSOLE_LEVEL));
                DEFAULT_MESSAGE_LEVEL.store(message, Ordering::Relaxed);
                Ok(())
            }),
        },
    ];
    for setting in settings {
        registry.register(setting).expect("unique kernel settings");
    }
}

/// Whether to store trace messages.
pub fn set_trace(enabled: bool) {
    TRACE.store(enabled, Ordering::Relaxed);
}

/// Whether messages of `level` are stored. Info and above always are, so
/// `quiet` only hides them; debug and trace would crowd out the rest.
fn enabled(level: Level) -> bool {
    match level {
        Level::Error | Level::Warn | Level::Info => true,
        Level::Debug => console_level() >= DEBUG_CONSOLE_LEVEL,
        Level::Trace => TRACE.load(Ordering::Relaxed),
    }
}

/// Log a message (the macros below).
pub fn log(level: Level, args: fmt::Arguments) {
    if enabled(level) {
        emit(level.number(), FACILITY_KERNEL, args);
    }
}

fn emit(level: u8, facility: u8, args: fmt::Arguments) {
    // Format first: a `Display` implementation may itself log.
    let mut text = Text::new();
    let _ = text.write_fmt(args);
    let (seq, meta) = store(level, facility, &text);
    PENDING.store(true, Ordering::Release);
    if level < console_level() {
        let record = Record {
            seq,
            meta,
            text: text.as_str(),
        };
        crate::drivers::console::write_serial(format_args!("{record}"));
        if DRAW_DIRECTLY.load(Ordering::Acquire) {
            draw_directly();
        }
    }
}

fn store(level: u8, facility: u8, text: &Text) -> (u64, Meta) {
    let mut log = LOG.lock();
    // Under the lock: interrupts are off, so the CPU cannot change, and
    // times are in the order of the records.
    let caller = if irq::in_interrupt() {
        Caller::Cpu(percpu::current().cpu_index)
    } else {
        Caller::Task(percpu::current().current_number.load(Ordering::Relaxed))
    };
    let meta = Meta {
        time_ns: crate::time::now_ns(),
        level,
        facility,
        caller,
    };
    let seq = log.end().seq;
    log.push(meta, text);
    (seq, meta)
}

/// Messages were logged since the last timer tick.
static PENDING: AtomicBool = AtomicBool::new(false);
/// Between console setup and the start of the scheduler.
static DRAW_DIRECTLY: AtomicBool = AtomicBool::new(false);
/// The next record to draw on the screen.
static SCREEN: IrqSpinMutex<Cursor> = IrqSpinMutex::new(Cursor::START);

/// The console can draw: show what was logged so far, and from now on each
/// message as it comes.
pub fn start_early_screen() {
    DRAW_DIRECTLY.store(true, Ordering::Release);
    draw_directly();
}

/// The console moved to an empty screen: draw the log again.
#[cfg(all(
    feature = "framebuffer",
    any(feature = "virtio-gpu", all(feature = "amdgpu", feature = "iommu"))
))]
pub fn redraw_early_screen() {
    *SCREEN.lock() = LOG.lock().oldest();
    draw_directly();
}

/// Draw every new record that fits the console level, unless the screen is
/// busy: then a later message or [`start_screen_task`] draws them.
fn draw_directly() {
    let Some(mut cursor) = SCREEN.try_lock() else {
        return;
    };
    loop {
        let mut next = *cursor;
        let mut text = Text::new();
        match read(&mut next, &mut text) {
            Read::Empty => return,
            Read::Overrun => {}
            Read::Record { seq, meta } if meta.level < console_level() => {
                let record = Record {
                    seq,
                    meta,
                    text: text.as_str(),
                };
                if !crate::drivers::console::try_write_display(format_args!("{record}")) {
                    return;
                }
            }
            Read::Record { .. } => {}
        }
        *cursor = next;
    }
}

/// Hand the screen to a task, just before the scheduler starts. Terminals
/// keep their own copy of the screen, so the log is drawn again into the
/// visible one, where it also becomes part of the scrollback.
pub fn start_screen_task() {
    DRAW_DIRECTLY.store(false, Ordering::Release);
    if !terminal_owns_screen() {
        draw_directly();
    } else {
        crate::drivers::console::clear_screen();
        *SCREEN.lock() = LOG.lock().oldest();
        draw_pending();
    }
    crate::scheduler::spawn_kernel_task(screen_task, "klog-screen");
}

fn screen_task() -> ! {
    loop {
        crate::scheduler::wait_event(&KLOG_WAIT, || {
            let drawn = SCREEN.lock().seq;
            LOG.lock().end().seq > drawn
        });
        draw_pending();
    }
}

/// Whether the screen task has nothing to do and holds no memory.
#[cfg(feature = "boot-test")]
pub fn screen_idle() -> bool {
    let drawn = SCREEN.lock().seq;
    LOG.lock().end().seq == drawn
}

/// The kernel shell prints straight to the screen, not to a terminal.
fn terminal_owns_screen() -> bool {
    !(cfg!(feature = "kernel-shell") && crate::cmdline::params().flag("saeos.kshell"))
}

/// Draw new records in batches: drawing each one alone would redraw the
/// whole screen per line while it scrolls. Task context only.
fn draw_pending() {
    const BATCH: usize = 4096;
    let mut cursor = *SCREEN.lock();
    let mut more = true;
    while more {
        let mut batch = String::new();
        let mut text = Text::new();
        while batch.len() < BATCH {
            match read(&mut cursor, &mut text) {
                Read::Empty => {
                    more = false;
                    break;
                }
                Read::Overrun => {}
                Read::Record { seq, meta } if meta.level < console_level() => {
                    let record = Record {
                        seq,
                        meta,
                        text: text.as_str(),
                    };
                    let _ = write!(batch, "{record}");
                }
                Read::Record { .. } => {}
            }
        }
        if !batch.is_empty()
            && !(terminal_owns_screen() && crate::fs::physical_tty::write_kernel_log(&batch))
        {
            crate::drivers::console::write_display(format_args!("{batch}"));
        }
        drop(batch);
        *SCREEN.lock() = cursor;
    }
}

/// Timer interrupt: wake whoever waits for new messages.
pub fn on_timer_tick() {
    if PENDING.swap(false, Ordering::AcqRel) {
        crate::scheduler::wake_all(&KLOG_WAIT);
        if READERS.swap(false, Ordering::AcqRel) {
            crate::scheduler::wake_io();
        }
    }
}

/// A program may be waiting for new messages in `read` or `poll`. They share
/// one wait queue with all other I/O, so it is only woken when needed.
static READERS: AtomicBool = AtomicBool::new(false);

/// Call before looking for a record that a program will wait for.
pub fn expect_reader() {
    READERS.store(true, Ordering::Release);
}

/// Log a message written to `/dev/kmsg`, with an optional `<N>` priority.
pub fn log_from_program(message: &str) {
    let message = message.strip_suffix('\n').unwrap_or(message);
    let (level, facility, text) =
        parse_priority(message, DEFAULT_MESSAGE_LEVEL.load(Ordering::Relaxed));
    emit(level, facility, format_args!("{text}"));
}

pub fn oldest() -> Cursor {
    LOG.lock().oldest()
}

pub fn end() -> Cursor {
    LOG.lock().end()
}

pub fn since_clear() -> Cursor {
    LOG.lock().since_clear()
}

/// The queue behind `/proc/kmsg` and `syslog(2)`.
struct Queue {
    next: Cursor,
    /// Bytes of the next record's text form that were already handed out.
    taken: usize,
}

static QUEUE: IrqSpinMutex<Queue> = IrqSpinMutex::new(Queue {
    next: Cursor::START,
    taken: 0,
});

/// Copies the part of the text written to it that starts after `skip` bytes
/// and fits in `out`, and counts all of it. Formatting into this needs no
/// memory, so it can be done with interrupts off.
struct Window<'a> {
    out: &'a mut [u8],
    skip: usize,
    total: usize,
}

impl Write for Window<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for &byte in text.as_bytes() {
            if let Some(slot) = self
                .total
                .checked_sub(self.skip)
                .and_then(|index| self.out.get_mut(index))
            {
                *slot = byte;
            }
            self.total += 1;
        }
        Ok(())
    }
}

/// Write the text form of the record at `cursor` to `out` without its first
/// `skip` bytes, and advance. Returns its whole length, even if it did not
/// fit; `None` at the end. Overwritten records are skipped.
fn next_text(cursor: &mut Cursor, out: &mut [u8], skip: usize) -> Option<usize> {
    let mut text = Text::new();
    loop {
        match read(cursor, &mut text) {
            Read::Empty => return None,
            Read::Overrun => {}
            Read::Record { seq, meta } => {
                let mut window = Window {
                    out,
                    skip,
                    total: 0,
                };
                let _ = Record {
                    seq,
                    meta,
                    text: text.as_str(),
                }
                .write_text(&mut window, true);
                return Some(window.total);
            }
        }
    }
}

/// Take as many whole messages as fit out of the queue, or part of one that
/// does not fit alone. Returns 0 if there are none.
pub fn consume(out: &mut [u8]) -> usize {
    let mut queue = QUEUE.lock();
    let mut written = 0;
    while written < out.len() {
        if queue.next.seq < oldest().seq {
            // The record that was partly read is gone.
            queue.taken = 0;
        }
        let mut next = queue.next;
        let space = out.len() - written;
        let Some(length) = next_text(&mut next, &mut out[written..], queue.taken) else {
            break;
        };
        let rest = length.saturating_sub(queue.taken);
        if rest > space {
            if written == 0 {
                queue.taken += space;
                written = space;
            }
            break;
        }
        written += rest;
        *queue = Queue { next, taken: 0 };
    }
    written
}

/// Whether [`consume`] has something to return.
pub fn has_unread() -> bool {
    let next = QUEUE.lock().next.seq;
    next < end().seq
}

/// Hide everything logged so far from [`newest`] and `SEEK_DATA`.
pub fn clear() {
    LOG.lock().clear();
}

/// The text form of the newest whole messages since the last [`clear`] that
/// fit in `max` bytes together. With `clear`, clears up to the last of them.
pub fn newest(max: usize, clear: bool) -> Vec<u8> {
    let (start, end) = {
        let mut log = LOG.lock();
        let range = (log.since_clear(), log.end());
        if clear {
            log.clear();
        }
        range
    };
    let mut total = 0;
    let mut cursor = start;
    while cursor.seq < end.seq
        && let Some(length) = next_text(&mut cursor, &mut [], 0)
    {
        total += length;
    }
    let mut out = alloc::vec![0; total.min(max)];
    let mut written = 0;
    let mut cursor = start;
    while cursor.seq < end.seq
        && let Some(length) = next_text(&mut cursor, &mut out[written..], 0)
    {
        // Skip from the start until the rest fits.
        if total <= max && written + length <= out.len() {
            written += length;
        }
        total = total.saturating_sub(length);
    }
    out.truncate(written);
    out
}

/// Bytes [`consume`] would return in total.
pub fn unread_bytes() -> usize {
    let (mut next, taken) = {
        let queue = QUEUE.lock();
        (queue.next, queue.taken)
    };
    let mut total = 0;
    while let Some(length) = next_text(&mut next, &mut [], 0) {
        total += length;
    }
    total.saturating_sub(taken)
}

/// Keep part of a fatal report. The fatal path prints it itself.
pub fn store_emergency(args: fmt::Arguments) {
    let mut text = Text::new();
    let _ = text.write_fmt(args);
    store(EMERGENCY, FACILITY_KERNEL, &text);
}

/// Copy out the record at `cursor` and advance it.
pub fn read(cursor: &mut Cursor, text: &mut Text) -> Read {
    LOG.lock().read(cursor, text)
}

/// Call `visit` with each stored record, oldest first, until it returns
/// true. The lock is not held during the call.
fn any(mut visit: impl FnMut(&Record) -> bool) -> bool {
    let mut cursor = LOG.lock().oldest();
    // Messages logged by `visit` must not extend the walk.
    let end = LOG.lock().end().seq;
    let mut text = Text::new();
    while cursor.seq < end {
        match read(&mut cursor, &mut text) {
            Read::Empty => break,
            Read::Overrun => {}
            Read::Record { seq, meta } => {
                let record = Record {
                    seq,
                    meta,
                    text: text.as_str(),
                };
                if visit(&record) {
                    return true;
                }
            }
        }
    }
    false
}

/// Print the whole log (the kernel shell's `dmesg`).
pub fn replay(print: impl Fn(&Record)) {
    any(|record| {
        print(record);
        false
    });
}

/// The metadata of the first record containing `needle`.
#[cfg(feature = "boot-test")]
pub fn find(needle: &str) -> Option<Meta> {
    let mut found = None;
    any(|record| {
        found = record.text.contains(needle).then_some(record.meta);
        found.is_some()
    });
    found
}

impl fmt::Display for Record<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_text(f, false)
    }
}

#[macro_export]
macro_rules! kerror {
    ($($arg:tt)*) => ($crate::klog::log($crate::klog::Level::Error, format_args!($($arg)*)));
}

#[macro_export]
macro_rules! kwarn {
    ($($arg:tt)*) => ($crate::klog::log($crate::klog::Level::Warn, format_args!($($arg)*)));
}

#[macro_export]
macro_rules! kinfo {
    ($($arg:tt)*) => ($crate::klog::log($crate::klog::Level::Info, format_args!($($arg)*)));
}

#[macro_export]
macro_rules! kdebug {
    ($($arg:tt)*) => ($crate::klog::log($crate::klog::Level::Debug, format_args!($($arg)*)));
}

#[macro_export]
macro_rules! ktrace {
    ($($arg:tt)*) => ($crate::klog::log($crate::klog::Level::Trace, format_args!($($arg)*)));
}
