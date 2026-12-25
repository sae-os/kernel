//! Fixed-capacity ring of kernel log records, and their text formats.
//! Dependency free, so the host model (`tools/host-tests`) can test it
//! directly.
//!
//! Records are stored back to back in a byte array: a fixed header, then the
//! text. Positions are absolute byte counts that never wrap back, so a
//! [`Cursor`] stays meaningful after its record is overwritten: it is then
//! simply older than the oldest record.

use core::fmt::{self, Write};

/// Facility of messages from the kernel itself (`LOG_KERN`).
pub const FACILITY_KERNEL: u8 = 0;
/// Default facility of messages written by programs (`LOG_USER`).
pub const FACILITY_USER: u8 = 1;

/// Longest text kept in one record; more is cut off.
pub const MAX_TEXT: usize = 1000;

const HEADER: usize = 20;
const CPU_FLAG: u64 = 1 << 63;

/// Who logged a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Caller {
    /// A task, by thread id (0 before the scheduler runs).
    Task(u64),
    /// An interrupt handler, by CPU index.
    Cpu(u32),
}

impl fmt::Display for Caller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Caller::Task(id) => write!(f, "T{id}"),
            Caller::Cpu(index) => write!(f, "C{index}"),
        }
    }
}

/// Everything about a record but its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meta {
    /// Nanoseconds since boot.
    pub time_ns: u64,
    /// Severity, `0` (emergency) to `7` (debug), as in Linux.
    pub level: u8,
    pub facility: u8,
    pub caller: Caller,
}

/// A place in the log: the record a reader wants next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cursor {
    pub seq: u64,
    position: u64,
}

impl Cursor {
    /// The first record ever logged.
    pub const START: Self = Self {
        seq: 0,
        position: 0,
    };
}

/// The text of one record, copied out of the ring.
pub struct Text {
    bytes: [u8; MAX_TEXT],
    len: usize,
}

impl Default for Text {
    fn default() -> Self {
        Self::new()
    }
}

impl Text {
    pub const fn new() -> Self {
        Self {
            bytes: [0; MAX_TEXT],
            len: 0,
        }
    }

    pub fn as_str(&self) -> &str {
        // `write_str` only stores whole characters.
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

impl Write for Text {
    /// Keeps what fits, up to a character boundary, and drops the rest.
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let mut count = text.len().min(MAX_TEXT - self.len);
        while !text.is_char_boundary(count) {
            count -= 1;
        }
        self.bytes[self.len..self.len + count].copy_from_slice(&text.as_bytes()[..count]);
        self.len += count;
        if count < text.len() {
            // Later fragments must not appear after the cut.
            return Err(fmt::Error);
        }
        Ok(())
    }
}

/// One record as read back.
#[derive(Clone, Copy)]
pub struct Record<'a> {
    pub seq: u64,
    pub meta: Meta,
    pub text: &'a str,
}

/// Outcome of [`Ring::read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Read {
    /// No record at the cursor yet.
    Empty,
    /// The record was overwritten; the cursor now names the oldest one left.
    Overrun,
    /// The text was copied out and the cursor moved on.
    Record { seq: u64, meta: Meta },
}

pub struct Ring<const CAPACITY: usize> {
    bytes: [u8; CAPACITY],
    oldest: Cursor,
    next: Cursor,
    /// Where `SYSLOG_ACTION_CLEAR` last put the start of the visible log.
    cleared: Cursor,
}

impl<const CAPACITY: usize> Default for Ring<CAPACITY> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAPACITY: usize> Ring<CAPACITY> {
    pub const fn new() -> Self {
        assert!(CAPACITY >= HEADER + MAX_TEXT, "a full record must fit");
        Self {
            bytes: [0; CAPACITY],
            oldest: Cursor::START,
            next: Cursor::START,
            cleared: Cursor::START,
        }
    }

    fn store(&mut self, position: u64, data: &[u8]) {
        let start = (position % CAPACITY as u64) as usize;
        let first = data.len().min(CAPACITY - start);
        self.bytes[start..start + first].copy_from_slice(&data[..first]);
        self.bytes[..data.len() - first].copy_from_slice(&data[first..]);
    }

    fn load(&self, position: u64, out: &mut [u8]) {
        let start = (position % CAPACITY as u64) as usize;
        let first = out.len().min(CAPACITY - start);
        let rest = out.len() - first;
        out[..first].copy_from_slice(&self.bytes[start..start + first]);
        out[first..].copy_from_slice(&self.bytes[..rest]);
    }

    fn header(&self, position: u64) -> (Meta, usize) {
        let mut header = [0; HEADER];
        self.load(position, &mut header);
        let word =
            |start: usize| u64::from_le_bytes(core::array::from_fn(|index| header[start + index]));
        let caller = word(8);
        let meta = Meta {
            time_ns: word(0),
            level: header[16],
            facility: header[17],
            caller: if caller & CPU_FLAG != 0 {
                Caller::Cpu(caller as u32)
            } else {
                Caller::Task(caller)
            },
        };
        (
            meta,
            usize::from(u16::from_le_bytes([header[18], header[19]])),
        )
    }

    fn after(&self, cursor: Cursor, text_len: usize) -> Cursor {
        Cursor {
            seq: cursor.seq + 1,
            position: cursor.position + (HEADER + text_len) as u64,
        }
    }

    /// Append a record, dropping as many of the oldest as it needs.
    pub fn push(&mut self, meta: Meta, text: &Text) {
        let end = self.after(self.next, text.len);
        while end.position - self.oldest.position > CAPACITY as u64 {
            let (_, len) = self.header(self.oldest.position);
            self.oldest = self.after(self.oldest, len);
        }
        let caller = match meta.caller {
            Caller::Task(id) => id & !CPU_FLAG,
            Caller::Cpu(index) => CPU_FLAG | u64::from(index),
        };
        let mut header = [0; HEADER];
        header[..8].copy_from_slice(&meta.time_ns.to_le_bytes());
        header[8..16].copy_from_slice(&caller.to_le_bytes());
        header[16] = meta.level;
        header[17] = meta.facility;
        header[18..].copy_from_slice(&(text.len as u16).to_le_bytes());
        self.store(self.next.position, &header);
        self.store(self.next.position + HEADER as u64, &text.bytes[..text.len]);
        self.next = end;
    }

    /// The oldest record still stored.
    pub fn oldest(&self) -> Cursor {
        self.oldest
    }

    /// Where the next record will go.
    pub fn end(&self) -> Cursor {
        self.next
    }

    /// Hide everything logged so far from [`Self::since_clear`].
    pub fn clear(&mut self) {
        self.cleared = self.next;
    }

    /// The first record after the last [`Self::clear`] that is still stored.
    pub fn since_clear(&self) -> Cursor {
        if self.cleared.seq < self.oldest.seq {
            self.oldest
        } else {
            self.cleared
        }
    }

    /// Copy out the record at `cursor` and advance it.
    pub fn read(&self, cursor: &mut Cursor, text: &mut Text) -> Read {
        if cursor.seq < self.oldest.seq {
            *cursor = self.oldest;
            return Read::Overrun;
        }
        if cursor.seq >= self.next.seq {
            return Read::Empty;
        }
        let (meta, len) = self.header(cursor.position);
        self.load(cursor.position + HEADER as u64, &mut text.bytes[..len]);
        text.len = len;
        let seq = cursor.seq;
        *cursor = self.after(*cursor, len);
        Read::Record { seq, meta }
    }
}

impl Record<'_> {
    /// `[    5.140900] [     T42] text`, one line per line of text, each
    /// preceded by `<priority>` when `priority` is set, as the kernel log
    /// reads through `/proc/kmsg` and `syslog(2)`. Control characters become
    /// `?`: a message must not send escape sequences to a terminal.
    pub fn write_text(&self, out: &mut impl Write, priority: bool) -> fmt::Result {
        let micros = self.meta.time_ns / 1_000;
        for line in self.text.split('\n') {
            if priority {
                write!(out, "<{}>", self.priority())?;
            }
            // `Formatter::pad` needs the caller as one string.
            let mut caller = Text::new();
            write!(caller, "{}", self.meta.caller)?;
            write!(
                out,
                "[{:5}.{:06}] [{:>8}] ",
                micros / 1_000_000,
                micros % 1_000_000,
                caller.as_str(),
            )?;
            for (index, part) in line
                .split(|character: char| character.is_control() && character != '\t')
                .enumerate()
            {
                if index != 0 {
                    out.write_char('?')?;
                }
                out.write_str(part)?;
            }
            out.write_char('\n')?;
        }
        Ok(())
    }

    /// `6,339,5140900,-,caller=T42;text`, the `/dev/kmsg` record format.
    /// Unprintable bytes and backslashes in the text become `\xNN`.
    pub fn write_extended(&self, out: &mut impl Write) -> fmt::Result {
        write!(
            out,
            "{},{},{},-,caller={};",
            self.priority(),
            self.seq,
            self.meta.time_ns / 1_000,
            self.meta.caller
        )?;
        for byte in self.text.bytes() {
            if (b' '..0x7f).contains(&byte) && byte != b'\\' {
                out.write_char(char::from(byte))?;
            } else {
                write!(out, "\\x{byte:02x}")?;
            }
        }
        out.write_char('\n')
    }

    fn priority(&self) -> u32 {
        u32::from(self.meta.facility) << 3 | u32::from(self.meta.level)
    }
}

/// Split the optional `<N>` prefix off a message written to `/dev/kmsg`.
/// Returns level, facility and text. Programs cannot log as the kernel.
pub fn parse_priority(message: &str, default_level: u8) -> (u8, u8, &str) {
    let parsed = message
        .strip_prefix('<')
        .and_then(|rest| rest.split_once('>'))
        .and_then(|(number, text)| Some((number.parse::<u32>().ok()?, text)));
    match parsed {
        Some((priority, text)) => {
            let facility = match (priority >> 3) as u8 {
                FACILITY_KERNEL => FACILITY_USER,
                facility => facility,
            };
            ((priority & 7) as u8, facility, text)
        }
        None => (default_level, FACILITY_USER, message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const META: Meta = Meta {
        time_ns: 5_140_900_123,
        level: 6,
        facility: FACILITY_KERNEL,
        caller: Caller::Task(42),
    };
    const SMALL: usize = HEADER + MAX_TEXT;

    fn text(content: &str) -> Text {
        let mut text = Text::new();
        let _ = text.write_str(content);
        text
    }

    fn read_all<const N: usize>(ring: &Ring<N>, mut cursor: Cursor) -> Vec<(u64, String)> {
        let mut out = Vec::new();
        let mut text = Text::new();
        while let Read::Record { seq, .. } = ring.read(&mut cursor, &mut text) {
            out.push((seq, text.as_str().to_string()));
        }
        out
    }

    #[test]
    fn records_come_back_with_their_metadata() {
        let mut ring = Ring::<SMALL>::new();
        let from_irq = Meta {
            level: 3,
            facility: 9,
            caller: Caller::Cpu(63),
            ..META
        };
        ring.push(META, &text("first"));
        ring.push(from_irq, &text(""));
        let mut cursor = ring.oldest();
        let mut out = Text::new();
        assert_eq!(
            ring.read(&mut cursor, &mut out),
            Read::Record { seq: 0, meta: META }
        );
        assert_eq!(out.as_str(), "first");
        assert_eq!(
            ring.read(&mut cursor, &mut out),
            Read::Record {
                seq: 1,
                meta: from_irq
            }
        );
        assert_eq!(out.as_str(), "");
        assert_eq!(ring.read(&mut cursor, &mut out), Read::Empty);
        assert_eq!(cursor, ring.end());
    }

    #[test]
    fn whole_records_are_evicted_and_slow_readers_told_once() {
        let mut ring = Ring::<SMALL>::new();
        let mut slow = ring.end();
        for index in 0..200 {
            ring.push(META, &text(&format!("message number {index}")));
        }
        let mut out = Text::new();
        assert_eq!(ring.read(&mut slow, &mut out), Read::Overrun);
        assert_eq!(slow, ring.oldest());
        let kept = read_all(&ring, slow);
        assert_eq!(kept.last().unwrap(), &(199, "message number 199".into()));
        for (seq, line) in &kept {
            assert_eq!(line, &format!("message number {seq}"));
        }
        assert_eq!(kept.len() as u64, 200 - ring.oldest().seq);
    }

    #[test]
    fn random_sizes_match_a_model() {
        let mut ring = Ring::<{ SMALL + 77 }>::new();
        let mut model: Vec<String> = Vec::new();
        for step in 0..600usize {
            let line = "abcdefghij".repeat(step * 7 % 90) + &step.to_string();
            ring.push(META, &text(&line));
            model.push(line);
            let kept = read_all(&ring, ring.oldest());
            let first = model.len() - kept.len();
            let mut used = 0;
            for (offset, (seq, line)) in kept.iter().enumerate() {
                assert_eq!(*seq as usize, first + offset, "step {step}");
                assert_eq!(line, &model[first + offset], "step {step}");
                used += HEADER + line.len();
            }
            assert!(used <= SMALL + 77);
            // Nothing was dropped that would still have fit.
            if first > 0 {
                assert!(used + HEADER + model[first - 1].len() > SMALL + 77);
            }
        }
    }

    #[test]
    fn long_text_is_cut_at_a_character_boundary() {
        let mut long = Text::new();
        assert!(write!(long, "{}{}", "x".repeat(MAX_TEXT - 1), "é tail").is_err());
        assert_eq!(long.as_str(), "x".repeat(MAX_TEXT - 1));
        let mut ring = Ring::<SMALL>::new();
        ring.push(META, &text("gone"));
        ring.push(META, &text(&"y".repeat(5_000)));
        assert_eq!(read_all(&ring, ring.oldest()), [(1, "y".repeat(MAX_TEXT))]);
    }

    #[test]
    fn clear_hides_old_records_without_removing_them() {
        let mut ring = Ring::<SMALL>::new();
        ring.push(META, &text("old"));
        ring.clear();
        assert_eq!(ring.since_clear(), ring.end());
        ring.push(META, &text("new"));
        assert_eq!(read_all(&ring, ring.since_clear()), [(1, "new".into())]);
        assert_eq!(read_all(&ring, ring.oldest()).len(), 2);
        for _ in 0..200 {
            ring.push(META, &text("filler text"));
        }
        assert_eq!(ring.since_clear(), ring.oldest());
    }

    #[test]
    fn text_formats_follow_linux() {
        let record = Record {
            seq: 339,
            meta: META,
            text: "usb 5-1: Pixel\\\nsecond é",
        };
        let mut out = String::new();
        record.write_text(&mut out, false).unwrap();
        assert_eq!(
            out,
            "[    5.140900] [     T42] usb 5-1: Pixel\\\n[    5.140900] [     T42] second é\n"
        );
        out.clear();
        let escape = Record {
            text: "red \x1b[31m\ttab\r",
            ..record
        };
        escape.write_text(&mut out, false).unwrap();
        assert!(out.ends_with("] red ?[31m\ttab?\n"), "{out:?}");
        out.clear();
        record.write_extended(&mut out).unwrap();
        assert_eq!(
            out,
            "6,339,5140900,-,caller=T42;usb 5-1: Pixel\\x5c\\x0asecond \\xc3\\xa9\n"
        );
        out.clear();
        let from_program = Record {
            meta: Meta {
                facility: FACILITY_USER,
                level: 4,
                caller: Caller::Cpu(3),
                time_ns: 0,
            },
            text: "hi",
            ..record
        };
        from_program.write_text(&mut out, true).unwrap();
        assert_eq!(out, "<12>[    0.000000] [      C3] hi\n");
    }

    #[test]
    fn written_priorities_never_claim_to_be_the_kernel() {
        assert_eq!(parse_priority("plain", 4), (4, 1, "plain"));
        assert_eq!(parse_priority("<3>bad", 4), (3, 1, "bad"));
        assert_eq!(parse_priority("<30>daemon", 4), (6, 3, "daemon"));
        assert_eq!(parse_priority("<x>odd", 4), (4, 1, "<x>odd"));
        assert_eq!(parse_priority("<3 no end", 4), (4, 1, "<3 no end"));
        // 2048 >> 3 is 256: the facility must not wrap to the kernel's.
        assert_eq!(parse_priority("<2048>wrap", 4), (0, 1, "wrap"));
    }
}
