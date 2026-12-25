//! The text of the files in `/proc/<pid>`, byte for byte as in Linux.
//!
//! Lines of `status` and fields of `stat` that SaeOS has no value for are
//! left out and 0, respectively.

use crate::task::CpuTime;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

/// Units of the times in `stat` per second (`sysconf(_SC_CLK_TCK)`).
pub const CLOCK_TICKS: u64 = 100;
const PAGE_KIB: u64 = 4;
/// `PF_KTHREAD` and `PF_FORKNOEXEC` of Linux.
const FLAG_KERNEL: u32 = 0x0020_0000;
const FLAG_NOT_EXECUTED: u32 = 0x40;
const SIGCHLD: i32 = 17;

/// Nanoseconds in clock ticks.
pub fn clock_ticks(ns: u64) -> u64 {
    ns / (1_000_000_000 / CLOCK_TICKS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Running,
    Sleeping,
    Stopped,
    Zombie,
}

impl State {
    fn text(self) -> &'static str {
        match self {
            Self::Running => "R (running)",
            Self::Sleeping => "S (sleeping)",
            Self::Stopped => "T (stopped)",
            Self::Zombie => "Z (zombie)",
        }
    }
}

/// Sizes of an address space, in pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub size: u64,
    pub resident: u64,
    /// Resident pages that belong to a file.
    pub resident_file: u64,
    /// Private writable memory other than the stack.
    pub data: u64,
    pub stack: u64,
    /// Code of the program itself, and of everything else.
    pub text: u64,
    pub library: u64,
}

/// A process, or one thread of it.
#[derive(Clone, Debug)]
pub struct Task {
    pub number: u64,
    /// Whether this describes the whole process.
    pub group: bool,
    pub process: u64,
    pub name: String,
    pub state: State,
    pub kernel: bool,
    pub executed: bool,
    pub parent: u64,
    pub process_group: u64,
    pub session: u64,
    /// The controlling terminal, 0 for none.
    pub terminal: u64,
    /// The foreground process group of that terminal.
    pub foreground: Option<u64>,
    pub real_uid: u32,
    pub uid: u32,
    pub saved_uid: u32,
    pub gid: u32,
    pub groups: Vec<u32>,
    pub umask: u16,
    pub descriptors: usize,
    pub threads: usize,
    pub nice: i8,
    pub cpu: usize,
    /// Since boot, in nanoseconds.
    pub started_at: u64,
    pub time: CpuTime,
    pub children_time: CpuTime,
    pub pending: u64,
    pub process_pending: u64,
    pub blocked: u64,
    pub ignored: u64,
    pub caught: u64,
    /// `None` for kernel tasks and zombies.
    pub memory: Option<Memory>,
}

pub fn stat(task: &Task) -> Vec<u8> {
    let memory = task.memory.unwrap_or_default();
    let mut flags = 0;
    if task.kernel {
        flags |= FLAG_KERNEL;
    }
    if !task.executed {
        flags |= FLAG_NOT_EXECUTED;
    }
    // The format is older than realtime signals.
    let signals = |mask: u64| mask & 0x7fff_ffff;
    let mut text = String::new();
    let mut put = |value: core::fmt::Arguments| {
        let _ = write!(text, " {value}");
    };
    put(format_args!("{}", &task.state.text()[..1]));
    put(format_args!(
        "{} {} {} {} {} {flags}",
        task.parent,
        task.process_group,
        task.session,
        task.terminal,
        task.foreground.map_or(-1, |group| group as i64),
    ));
    // Page faults: minor, major, and those of children.
    put(format_args!("0 0 0 0"));
    put(format_args!(
        "{} {} {} {}",
        clock_ticks(task.time.user),
        clock_ticks(task.time.system),
        clock_ticks(task.children_time.user),
        clock_ticks(task.children_time.system),
    ));
    let nice = i32::from(task.nice);
    put(format_args!("{} {nice} {} 0", 20 + nice, task.threads));
    put(format_args!("{}", clock_ticks(task.started_at)));
    put(format_args!(
        "{} {} {}",
        memory.size * PAGE_KIB * 1024,
        memory.resident,
        u64::MAX
    ));
    // Code and stack addresses, ESP and EIP: Linux hides them, too.
    put(format_args!("0 0 0 0 0"));
    put(format_args!(
        "{} {} {} {}",
        signals(task.pending),
        signals(task.blocked),
        signals(task.ignored),
        signals(task.caught)
    ));
    // Wait channel and swap.
    put(format_args!("0 0 0"));
    put(format_args!(
        "{} {}",
        if task.group { SIGCHLD } else { -1 },
        task.cpu
    ));
    // Realtime priority and policy, I/O and guest time, then addresses of
    // data, arguments and environment, and the exit code.
    put(format_args!("0 0 0 0 0 0 0 0 0 0 0 0 0"));
    alloc::format!("{} ({}){text}\n", task.number, task.name).into_bytes()
}

/// Total, resident, shared, code, library (always 0), data, dirty (always 0).
pub fn statm(task: &Task) -> Vec<u8> {
    let memory = task.memory.unwrap_or_default();
    alloc::format!(
        "{} {} {} {} 0 {} 0\n",
        memory.size,
        memory.resident,
        memory.resident_file,
        memory.text,
        memory.data + memory.stack
    )
    .into_bytes()
}

pub fn status(task: &Task) -> Vec<u8> {
    let mut text = String::from("Name:\t");
    // One line whatever the name is.
    for character in task.name.chars() {
        match character {
            '\n' => text.push_str("\\n"),
            '\\' => text.push_str("\\\\"),
            _ => text.push(character),
        }
    }
    text.push('\n');
    let mut line = |name: &str, value: core::fmt::Arguments| {
        let _ = writeln!(text, "{name}:\t{value}");
    };
    line("Umask", format_args!("{:04o}", task.umask));
    line("State", format_args!("{}", task.state.text()));
    line("Tgid", format_args!("{}", task.process));
    line("Pid", format_args!("{}", task.number));
    line("PPid", format_args!("{}", task.parent));
    line("TracerPid", format_args!("0"));
    line(
        "Uid",
        format_args!(
            "{}\t{}\t{}\t{}",
            task.real_uid, task.uid, task.saved_uid, task.uid
        ),
    );
    let gid = task.gid;
    line("Gid", format_args!("{gid}\t{gid}\t{gid}\t{gid}"));
    line("FDSize", format_args!("{}", task.descriptors));
    let mut groups = String::new();
    for group in &task.groups {
        let _ = write!(groups, "{group} ");
    }
    line("Groups", format_args!("{groups}"));
    line("Kthread", format_args!("{}", u8::from(task.kernel)));
    if let Some(memory) = task.memory {
        for (name, pages) in [
            ("VmSize", memory.size),
            ("VmRSS", memory.resident),
            ("VmData", memory.data),
            ("VmStk", memory.stack),
            ("VmExe", memory.text),
            ("VmLib", memory.library),
        ] {
            line(name, format_args!("{:8} kB", pages * PAGE_KIB));
        }
    }
    line("Threads", format_args!("{}", task.threads));
    for (name, mask) in [
        ("SigPnd", task.pending),
        ("ShdPnd", task.process_pending),
        ("SigBlk", task.blocked),
        ("SigIgn", task.ignored),
        ("SigCgt", task.caught),
    ] {
        line(name, format_args!("{mask:016x}"));
    }
    text.into_bytes()
}

/// A line of `maps`.
#[derive(Clone, Debug, Default)]
pub struct Mapping {
    pub start: u64,
    pub end: u64,
    pub read: bool,
    pub write: bool,
    pub execute: bool,
    pub shared: bool,
    pub offset: u64,
    /// `st_dev` and `st_ino` of the file, or 0.
    pub device: u64,
    pub ino: u64,
    pub name: String,
}

pub fn mapping(mapping: &Mapping) -> Vec<u8> {
    let flag = |set, character| if set { character } else { '-' };
    let device = mapping.device;
    let mut line = alloc::format!(
        "{:08x}-{:08x} {}{}{}{} {:08x} {:02x}:{:02x} {} ",
        mapping.start,
        mapping.end,
        flag(mapping.read, 'r'),
        flag(mapping.write, 'w'),
        flag(mapping.execute, 'x'),
        if mapping.shared { 's' } else { 'p' },
        mapping.offset,
        (device >> 8) & 0xfff | (device >> 32) & !0xfff,
        device & 0xff | (device >> 12) & 0xffff_ff00,
        mapping.ino,
    );
    if !mapping.name.is_empty() {
        while line.len() < 73 {
            line.push(' ');
        }
        // One line whatever the name is.
        line.push_str(&mapping.name.replace('\n', "\\012"));
    }
    line.push('\n');
    line.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> Task {
        Task {
            number: 57,
            group: true,
            process: 57,
            name: "a) R 1 (b".into(),
            state: State::Sleeping,
            kernel: false,
            executed: true,
            parent: 1,
            process_group: 57,
            session: 42,
            terminal: 0x8803,
            foreground: Some(58),
            real_uid: 1000,
            uid: 0,
            saved_uid: 0,
            gid: 100,
            groups: alloc::vec![100, 998],
            umask: 0o22,
            descriptors: 64,
            threads: 3,
            nice: -5,
            cpu: 2,
            started_at: 12_345_678_901,
            time: CpuTime {
                user: 1_239_999_999,
                system: 20_000_000,
            },
            children_time: CpuTime {
                user: 0,
                system: 10_000_000,
            },
            pending: 1 << 33,
            process_pending: 1 << 14,
            blocked: 1 << 1,
            ignored: 1 << 12,
            caught: 1 << 27 | 1,
            memory: Some(Memory {
                size: 2000,
                resident: 300,
                resident_file: 200,
                data: 150,
                stack: 33,
                text: 40,
                library: 400,
            }),
        }
    }

    #[test]
    fn stat_has_the_fields_of_linux() {
        let text = String::from_utf8(stat(&task())).unwrap();
        assert_eq!(
            text,
            "57 (a) R 1 (b) S 1 57 42 34819 58 0 0 0 0 0 123 2 0 1 15 -5 3 0 1234 \
             8192000 300 18446744073709551615 0 0 0 0 0 0 2 4096 134217729 0 0 0 17 2 \
             0 0 0 0 0 0 0 0 0 0 0 0 0\n"
        );
        // Readers look for the last parenthesis. 52 fields in total.
        let (_, fields) = text.rsplit_once(") ").unwrap();
        assert_eq!(fields.split_whitespace().count(), 50);
    }

    #[test]
    fn stat_of_a_thread_a_kernel_task_and_a_zombie() {
        let mut thread = task();
        thread.number = 59;
        thread.group = false;
        thread.name = "x".into();
        let text = String::from_utf8(stat(&thread)).unwrap();
        assert!(text.starts_with("59 (x) S 1 57 42 "));
        assert_eq!(text.split(' ').nth(37), Some("-1"));

        let mut kernel = task();
        kernel.name = "net".into();
        kernel.kernel = true;
        kernel.executed = false;
        kernel.foreground = None;
        kernel.terminal = 0;
        kernel.memory = None;
        let text = String::from_utf8(stat(&kernel)).unwrap();
        assert!(text.starts_with("57 (net) S 1 57 42 0 -1 2097216 "));
        assert_eq!(statm(&kernel), b"0 0 0 0 0 0 0\n");

        let mut zombie = thread;
        zombie.state = State::Zombie;
        assert!(stat(&zombie).starts_with(b"59 (x) Z "));
    }

    #[test]
    fn statm_and_status_match_linux() {
        assert_eq!(statm(&task()), b"2000 300 200 40 0 183 0\n");
        let mut task = task();
        task.name = "a\nb\\".into();
        assert_eq!(
            String::from_utf8(status(&task)).unwrap(),
            "Name:\ta\\nb\\\\\n\
             Umask:\t0022\n\
             State:\tS (sleeping)\n\
             Tgid:\t57\n\
             Pid:\t57\n\
             PPid:\t1\n\
             TracerPid:\t0\n\
             Uid:\t1000\t0\t0\t0\n\
             Gid:\t100\t100\t100\t100\n\
             FDSize:\t64\n\
             Groups:\t100 998 \n\
             Kthread:\t0\n\
             VmSize:\t    8000 kB\n\
             VmRSS:\t    1200 kB\n\
             VmData:\t     600 kB\n\
             VmStk:\t     132 kB\n\
             VmExe:\t     160 kB\n\
             VmLib:\t    1600 kB\n\
             Threads:\t3\n\
             SigPnd:\t0000000200000000\n\
             ShdPnd:\t0000000000004000\n\
             SigBlk:\t0000000000000002\n\
             SigIgn:\t0000000000001000\n\
             SigCgt:\t0000000008000001\n"
        );
        task.memory = None;
        assert!(!String::from_utf8(status(&task)).unwrap().contains("Vm"));
    }

    #[test]
    fn maps_lines_match_linux() {
        let mut file = Mapping {
            start: 0x55d5_59c6_b000,
            end: 0x55d5_59c7_3000,
            read: true,
            execute: true,
            offset: 0x2000,
            device: 0x1f,
            ino: 66_663_895,
            name: "/usr/bin/he\nad".into(),
            ..Mapping::default()
        };
        assert_eq!(
            mapping(&file),
            b"55d559c6b000-55d559c73000 r-xp 00002000 00:1f 66663895                   \
              /usr/bin/he\\012ad\n"
        );
        file = Mapping {
            start: 0x40_0000,
            end: 0x40_1000,
            read: true,
            write: true,
            shared: true,
            ..Mapping::default()
        };
        assert_eq!(
            mapping(&file),
            b"00400000-00401000 rw-s 00000000 00:00 0 \n"
        );
    }
}
