//! HID report descriptors of mice, shared with the host tests. Many wireless
//! receivers send this format even when asked for the boot protocol. The tablet
//! of QEMU is a mouse with absolute axes.
#[cfg(host_model)]
use super::mouse_packet::{Motion, Position};
#[cfg(not(host_model))]
use crate::drivers::mouse_packet::{Motion, Position};
use alloc::vec::Vec;

const GENERIC_DESKTOP: u32 = 1 << 16;
const POINTER: u32 = GENERIC_DESKTOP | 1;
const MOUSE: u32 = GENERIC_DESKTOP | 2;
const X: u32 = GENERIC_DESKTOP | 0x30;
const Y: u32 = GENERIC_DESKTOP | 0x31;
const BUTTONS: u32 = 9 << 16;
const MAX_REPORT_BITS: u32 = 64 * 8;

/// Where a value starts in a report, after the ID, and its size in bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Field {
    start: u32,
    size: u32,
}

/// The fields of one input report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    id: Option<u8>,
    bits: u32,
    x: Option<Field>,
    y: Option<Field>,
    /// Absolute X and Y, and their largest value.
    at: [Option<Field>; 2],
    maximum: u32,
    /// Left, right and middle, as in the boot protocol.
    buttons: [Option<Field>; 3],
}

#[derive(Clone, Copy, Default)]
struct Globals {
    page: u32,
    size: u32,
    count: u32,
    id: Option<u8>,
    minimum: u32,
    maximum: u32,
}

impl Layout {
    /// The first report with relative X and Y axes, or else with absolute ones.
    /// Those must belong to a mouse, as joysticks and touchscreens have them too.
    pub fn parse(descriptor: &[u8]) -> Option<Self> {
        let mut reports: Vec<Self> = Vec::new();
        let mut globals = Globals::default();
        let mut stack = Vec::new();
        let mut usages = Vec::new();
        let mut minimum = 0;
        let mut mouse = false;
        let mut rest = descriptor;
        while let [prefix, after @ ..] = rest {
            let length = [0, 1, 2, 4][usize::from(prefix & 3)];
            let Some((data, next)) = after.split_at_checked(length) else {
                break;
            };
            rest = next;
            let value = data
                .iter()
                .rev()
                .fold(0, |value, byte| value << 8 | u32::from(*byte));
            // A usage of four bytes contains its page.
            let usage = if length == 4 {
                value
            } else {
                globals.page | value
            };
            match prefix & 0xfc {
                0x04 => globals.page = value << 16,
                0x14 => globals.minimum = value,
                0x24 => globals.maximum = value,
                0x74 => globals.size = value,
                0x94 => globals.count = value,
                0x84 => globals.id = Some(value as u8),
                0xa4 if stack.len() < 8 => stack.push(globals),
                0xb4 => globals = stack.pop()?,
                0x08 if usages.len() < 64 => usages.push(usage),
                0x18 => minimum = usage,
                0x28 => {
                    let room = 64 - usages.len();
                    usages.extend((minimum..=usage).take(room));
                }
                0xa0 if value == 1 => {
                    mouse = matches!(usages.last(), Some(&POINTER | &MOUSE));
                }
                0x80 => {
                    let index = reports.iter().position(|r| r.id == globals.id);
                    let index = index.unwrap_or_else(|| {
                        reports.push(Self {
                            id: globals.id,
                            ..Self::default()
                        });
                        reports.len() - 1
                    });
                    reports[index].input(globals, value, &usages, mouse)?;
                }
                _ => {}
            }
            // Main items end the local ones.
            if prefix & 0x0c == 0 {
                usages.clear();
                minimum = 0;
            }
        }
        let relative = reports.iter().position(|r| r.x.is_some() && r.y.is_some());
        let index = relative.or_else(|| {
            let absolute = |r: &Self| r.at.iter().all(Option::is_some);
            reports.iter().position(absolute)
        })?;
        Some(reports.swap_remove(index))
    }

    /// Add the fields of an input item.
    fn input(&mut self, globals: Globals, flags: u32, usages: &[u32], mouse: bool) -> Option<()> {
        let (constant, relative) = (flags & 1 != 0, flags & 4 != 0);
        let start = self.bits;
        self.bits = globals
            .size
            .checked_mul(globals.count)?
            .checked_add(start)
            .filter(|bits| *bits <= MAX_REPORT_BITS)?;
        if constant || !(1..=32).contains(&globals.size) {
            return Some(());
        }
        let absolute = mouse && !relative && globals.minimum == 0 && globals.maximum != 0;
        for index in 0..globals.count {
            // The last usage applies to all remaining fields.
            let Some(usage) = usages.get(index as usize).or(usages.last()) else {
                break;
            };
            let slot = match *usage {
                X if relative => &mut self.x,
                Y if relative => &mut self.y,
                X | Y if absolute => {
                    self.maximum = globals.maximum;
                    &mut self.at[(*usage - X) as usize]
                }
                usage if (BUTTONS + 1..=BUTTONS + 3).contains(&usage) => {
                    &mut self.buttons[(usage - BUTTONS - 1) as usize]
                }
                _ => continue,
            };
            slot.get_or_insert(Field {
                start: start + index * globals.size,
                size: globals.size,
            });
        }
        Some(())
    }

    /// `None` for another report or one that is too short.
    pub fn motion(&self, report: &[u8]) -> Option<Motion> {
        let data = self.data(report)?;
        let axis = |field: Option<Field>| {
            let field = field?;
            let shift = 32 - field.size;
            let value = (field.read(data)? << shift) as i32 >> shift;
            Some(value.clamp(i16::MIN.into(), i16::MAX.into()) as i16)
        };
        Some(Motion {
            dx: axis(self.x)?,
            dy: axis(self.y)?,
            buttons: self.pressed(data)?,
        })
    }

    /// Like [`Self::motion`], for absolute axes.
    pub fn position(&self, report: &[u8]) -> Option<Position> {
        let data = self.data(report)?;
        let axis = |field: Option<Field>| {
            let value = u64::from(field?.read(data)?.min(self.maximum));
            Some((value * 65535 / u64::from(self.maximum)) as u16)
        };
        Some(Position {
            x: axis(self.at[0])?,
            y: axis(self.at[1])?,
            buttons: self.pressed(data)?,
        })
    }

    /// The report without its ID, if it is this one.
    fn data<'a>(&self, report: &'a [u8]) -> Option<&'a [u8]> {
        match self.id {
            Some(id) => report.strip_prefix(&[id]),
            None => Some(report),
        }
    }

    fn pressed(&self, data: &[u8]) -> Option<u8> {
        let mut buttons = 0;
        for (index, field) in self.buttons.iter().enumerate() {
            if let Some(field) = field {
                buttons |= u8::from(field.read(data)? != 0) << index;
            }
        }
        Some(buttons)
    }
}

impl Field {
    fn read(self, data: &[u8]) -> Option<u32> {
        (0..self.size).try_fold(0, |value, index| {
            let bit = self.start + index;
            let byte = *data.get((bit / 8) as usize)?;
            Some(value | u32::from(byte >> (bit % 8) & 1) << index)
        })
    }
}
