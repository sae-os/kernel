//! USB boot HID descriptors and keyboard input, shared with the host tests.

#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
use super::super::keymap;
use alloc::vec::Vec;

pub(super) const CONFIGURATION: u8 = 2;
pub(super) const CONFIG_HEADER: usize = 9;

pub(super) fn configuration_size(header: &[u8]) -> Option<usize> {
    let [9, CONFIGURATION, lo, hi, ..] = header else {
        return None;
    };
    let size = u16::from_le_bytes([*lo, *hi]) as usize;
    (header.len() >= CONFIG_HEADER && size >= CONFIG_HEADER).then_some(size)
}

/// Whether the descriptors fill the configuration and start with an interface
/// or an association of interfaces.
pub(super) fn well_formed(config: &[u8]) -> bool {
    if configuration_size(config) != Some(config.len())
        || !matches!(config.get(CONFIG_HEADER + 1), Some(4 | 11))
    {
        return false;
    }
    let mut rest = config;
    while let [length, ..] = *rest
        && length >= 2
        && let Some(next) = rest.get(length.into()..)
    {
        rest = next;
    }
    rest.is_empty()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Keyboard,
    Mouse,
}

impl Kind {
    #[cfg(not(host_model))]
    pub fn name(self) -> &'static str {
        match self {
            Self::Keyboard => "keyboard",
            Self::Mouse => "mouse",
        }
    }

    pub fn report_size(self) -> u8 {
        match self {
            Self::Keyboard => 8,
            Self::Mouse => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Interface {
    pub kind: Kind,
    /// It has the boot protocol. A mouse without it needs its report descriptor.
    pub boot: bool,
    pub number: u8,
    pub endpoint: u8,
    pub packet_size: u8,
    pub interval: u8,
    /// Size of the report descriptor, or 0.
    pub report: u16,
}

/// The first boot keyboard, the first boot mouse and every HID interface that
/// can be another mouse. Like other systems, use what comes before damage, as
/// the descriptors of some receivers are shorter than they claim.
pub(super) fn interfaces(
    config: &[u8],
    low_speed: bool,
    enabled: impl Fn(Kind) -> bool,
) -> Option<Vec<Interface>> {
    let size = configuration_size(config)?;
    if config[5] == 0 {
        return None;
    }
    let mut descriptors = &config[CONFIG_HEADER..size.min(config.len())];
    let mut current = None;
    let mut report = 0;
    let mut found: Vec<Interface> = Vec::new();
    while let [length, ..] = *descriptors
        && length >= 2
    {
        let Some((descriptor, remaining)) = descriptors.split_at_checked(length.into()) else {
            break;
        };
        descriptors = remaining;
        match descriptor {
            [_, 4, number, 0, _, 3, subclass, protocol, _, ..] => {
                let (kind, boot) = match (subclass, protocol) {
                    (1, 1) => (Kind::Keyboard, true),
                    (1, 2) => (Kind::Mouse, true),
                    _ => (Kind::Mouse, false),
                };
                current = enabled(kind).then_some((*number, kind, boot));
                report = 0;
            }
            [_, 4, ..] => current = None,
            // The HID descriptor can also follow the endpoint.
            [_, 0x21, _, _, _, _, 0x22, lo, hi, ..] => {
                report = u16::from_le_bytes([*lo, *hi]);
                if let (Some((number, ..)), Some(last)) = (current, found.last_mut())
                    && last.number == number
                {
                    last.report = report;
                }
            }
            [_, 5, address, attributes, packet, 0, interval, ..]
                if address & 0xf0 == 0x80
                    && address & 0x0f != 0
                    && attributes & 3 == 3
                    && *interval != 0 =>
            {
                if let Some((number, kind, boot)) = current
                    && (kind.report_size()..=if low_speed { 8 } else { 64 }).contains(packet)
                    && found.iter().all(|other| {
                        other.number != number
                            && other.endpoint != address & 0xf
                            && !(boot && other.boot && other.kind == kind)
                    })
                {
                    found.push(Interface {
                        kind,
                        boot,
                        number,
                        endpoint: address & 0xf,
                        packet_size: *packet,
                        // xHCI stores the service interval as log2(microframes).
                        interval: interval.ilog2() as u8 + 3,
                        report,
                    });
                }
            }
            _ => {}
        }
    }
    Some(found)
}

/// Whether the only report of a keyboard is the one of the boot protocol: eight
/// modifier bits, a reserved byte and six keys.
pub(super) fn is_boot_keyboard(descriptor: &[u8]) -> bool {
    let (mut page, mut minimum, mut size, mut count) = (0, 0, 0, 0);
    let mut inputs = 0;
    let mut rest = descriptor;
    while let [prefix, after @ ..] = rest {
        let length = [0, 1, 2, 4][usize::from(prefix & 3)];
        let Some((data, next)) = after.split_at_checked(length) else {
            return false;
        };
        rest = next;
        let value = data
            .iter()
            .rev()
            .fold(0u32, |value, byte| value << 8 | u32::from(*byte));
        match prefix & 0xfc {
            0x04 => page = value,
            0x18 => minimum = value,
            0x74 => size = value,
            0x94 => count = value,
            0x80 => {
                // Bit 0 is a constant and bit 1 separates bits from an array.
                let expected = match inputs {
                    0 => (page, minimum, size, count, value & 3) == (7, 0xe0, 1, 8, 2),
                    1 => size.checked_mul(count) == Some(8) && value & 1 != 0,
                    2 => (page, minimum, size, count, value & 3) == (7, 0, 8, 6, 0),
                    _ => false,
                };
                if !expected {
                    return false;
                }
                inputs += 1;
            }
            // Report IDs, push and pop.
            0x84 | 0xa4 | 0xb4 => return false,
            _ => {}
        }
        if prefix & 0x0c == 0 {
            minimum = 0;
        }
    }
    inputs == 3
}

// HID usages 0x04..=0x38 mapped to the shared US layout's Set 1 indices.
#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
const HID_TO_SET1: [u8; 53] = [
    0x1e, 0x30, 0x2e, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19,
    0x10, 0x13, 0x1f, 0x14, 0x16, 0x2f, 0x11, 0x2d, 0x15, 0x2c, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0a, 0x0b, 0x1c, 0x01, 0x0e, 0x0f, 0x39, 0x0c, 0x0d, 0x1a, 0x1b, 0x2b, 0, 0x27,
    0x28, 0x29, 0x33, 0x34, 0x35,
];
#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
const CAPS_LOCK: u8 = 0x39;
#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
const NUM_LOCK: u8 = 0x53;
#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
const REPEAT_DELAY_MS: u64 = 250;
#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
const REPEAT_INTERVAL_MS: u64 = 33;

#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
fn hid_to_set1(key: u8) -> Option<u16> {
    match key {
        0x39 => Some(0x3a),
        0x3a..=0x43 => Some(u16::from(key - 0x3a + 0x3b)),
        0x44..=0x45 => Some(u16::from(key - 0x44 + 0x57)),
        0x49 => Some(0x152), // Insert
        0x4a => Some(0x147), // Home
        0x4b => Some(0x149), // PageUp
        0x4c => Some(0x153), // Delete
        0x4d => Some(0x14f), // End
        0x4e => Some(0x151), // PageDown
        0x4f => Some(0x14d), // Right
        0x50 => Some(0x14b), // Left
        0x51 => Some(0x150), // Down
        0x52 => Some(0x148), // Up
        0x53 => Some(0x45),  // NumLock
        0x54 => Some(0x135), // KP /
        0x55 => Some(0x37),  // KP *
        0x56 => Some(0x4a),  // KP -
        0x57 => Some(0x4e),  // KP +
        0x58 => Some(0x11c), // KP Enter
        0x59 => Some(0x4f),  // KP 1
        0x5a => Some(0x50),  // KP 2
        0x5b => Some(0x51),  // KP 3
        0x5c => Some(0x4b),  // KP 4
        0x5d => Some(0x4c),  // KP 5
        0x5e => Some(0x4d),  // KP 6
        0x5f => Some(0x47),  // KP 7
        0x60 => Some(0x48),  // KP 8
        0x61 => Some(0x49),  // KP 9
        0x62 => Some(0x52),  // KP 0
        0x63 => Some(0x53),  // KP .
        _ => HID_TO_SET1
            .get(usize::from(key.wrapping_sub(4)))
            .copied()
            .filter(|&code| code != 0)
            .map(u16::from),
    }
}

#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
pub(super) struct Keys {
    pressed: [u8; 6],
    caps_lock: bool,
    num_lock: bool,
    modifiers: u8,
    repeat: Option<(u8, u16)>,
    next_repeat_ms: u64,
}

#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
impl Default for Keys {
    fn default() -> Self {
        Self {
            pressed: [0; 6],
            caps_lock: false,
            num_lock: true,
            modifiers: 0,
            repeat: None,
            next_repeat_ms: 0,
        }
    }
}

#[cfg_attr(not(host_model), cfg(feature = "usb-keyboard"))]
impl Keys {
    fn current_modifiers(&self) -> keymap::Modifiers {
        keymap::Modifiers {
            shift: self.modifiers & 0x22 != 0,
            ctrl: self.modifiers & 0x11 != 0,
            alt: self.modifiers & 0x44 != 0,
            caps_lock: self.caps_lock,
            num_lock: self.num_lock,
        }
    }

    #[cfg(host_model)]
    pub fn report(&mut self, report: &[u8], mut emit: impl FnMut(u8)) {
        self.report_at(report, 0, keymap::KeyModes::default(), |bytes| {
            for &b in bytes {
                emit(b);
            }
        });
    }

    pub fn report_at(
        &mut self,
        report: &[u8],
        now_ms: u64,
        modes: keymap::KeyModes,
        mut emit: impl FnMut(&[u8]),
    ) {
        let [modifiers, 0, keys @ ..] = report else {
            return;
        };
        let Ok(keys) = <[u8; 6]>::try_from(keys) else {
            return;
        };
        if keys.iter().any(|key| (1..=3).contains(key)) {
            return;
        }
        #[cfg(not(host_model))]
        let captured = {
            let mut captured = false;
            let special = [0x1d, 0x2a, 0x38, 0x15b, 0x11d, 0x36, 0x138, 0x15c];
            for (index, code) in special.into_iter().enumerate() {
                let bit = 1 << index;
                if (*modifiers ^ self.modifiers) & bit != 0 {
                    captured |= crate::drivers::seat::key(code, *modifiers & bit != 0);
                }
            }
            for &key in &self.pressed {
                if !keys.contains(&key)
                    && let Some(code) = hid_to_set1(key)
                {
                    captured |= crate::drivers::seat::key(code, false);
                }
            }
            for (index, &key) in keys.iter().enumerate() {
                if !self.pressed.contains(&key)
                    && !keys[..index].contains(&key)
                    && let Some(code) = hid_to_set1(key)
                {
                    captured |= crate::drivers::seat::key(code, true);
                }
            }
            captured
        };
        #[cfg(host_model)]
        let captured = false;
        self.modifiers = *modifiers;
        if keys.contains(&CAPS_LOCK) && !self.pressed.contains(&CAPS_LOCK) {
            self.caps_lock = !self.caps_lock;
        }
        if keys.contains(&NUM_LOCK) && !self.pressed.contains(&NUM_LOCK) {
            self.num_lock = !self.num_lock;
        }
        if captured || self.repeat.is_some_and(|(k, _)| !keys.contains(&k)) {
            self.repeat = None;
        }
        let mods = self.current_modifiers();
        for (index, &key) in keys.iter().enumerate() {
            if captured || self.pressed.contains(&key) || keys[..index].contains(&key) {
                continue;
            }
            if matches!(key, CAPS_LOCK | NUM_LOCK) {
                continue;
            }
            let Some(code) = hid_to_set1(key) else {
                continue;
            };
            #[cfg(not(host_model))]
            if mods.shift && !mods.ctrl && !mods.alt {
                match code {
                    0x149 => {
                        crate::fs::physical_tty::scroll_active_vt(12);
                        continue;
                    }
                    0x151 => {
                        crate::fs::physical_tty::scroll_active_vt(-12);
                        continue;
                    }
                    _ => {}
                }
            }
            if let Some(output) = keymap::translate(code, mods, modes) {
                emit(output.as_slice());
                self.repeat = Some((key, code));
                self.next_repeat_ms = now_ms.saturating_add(REPEAT_DELAY_MS);
            }
        }
        self.pressed = keys;
    }

    pub fn tick(&mut self, now_ms: u64, modes: keymap::KeyModes, mut emit: impl FnMut(&[u8])) {
        let Some((_, code)) = self.repeat else {
            return;
        };
        if now_ms < self.next_repeat_ms {
            return;
        }
        self.next_repeat_ms = now_ms.saturating_add(REPEAT_INTERVAL_MS);
        let mods = self.current_modifiers();
        if let Some(output) = keymap::translate(code, mods, modes) {
            emit(output.as_slice());
        }
    }
}

/// The next descriptor and its ownership bit. Producer rings reserve the last
/// slot for a Link TRB. Event rings use the whole segment.
pub(super) struct Cursor {
    pub index: usize,
    pub cycle: bool,
    end: usize,
}

impl Cursor {
    pub const fn new(end: usize) -> Self {
        Self {
            index: 0,
            cycle: true,
            end,
        }
    }

    /// Return the old cycle when crossing the ring boundary.
    pub fn advance(&mut self) -> Option<bool> {
        self.index += 1;
        if self.index == self.end {
            self.index = 0;
            self.cycle = !self.cycle;
            return Some(!self.cycle);
        }
        None
    }
}

/// Endpoint context indices and maximum packet size for SCSI bulk-only storage.
pub(super) struct BulkPair {
    pub config: u8,
    pub input: u8,
    pub output: u8,
    pub packet: u16,
}
pub(super) fn bulk_pair(config: &[u8], speed: u32) -> Option<BulkPair> {
    if configuration_size(config)? != config.len() || config[5] == 0 {
        return None;
    }
    let mut pair = BulkPair {
        config: config[5],
        input: 0,
        output: 0,
        packet: 0,
    };
    let mut active = false;
    let mut rest = config;
    while !rest.is_empty() {
        let n = *rest.first()? as usize;
        if n < 2 {
            return None;
        }
        let d = rest.get(..n)?;
        rest = &rest[n..];
        match d[1] {
            4 if active => break,
            4 => active = d.len() >= 9 && d[3] == 0 && d[4] == 2 && d[5..8] == [8, 6, 0x50],
            5 if active && n >= 7 && d[3] & 3 == 2 => {
                let addr = d[2];
                let packet = u16::from_le_bytes([d[4], d[5]]);
                if addr & 0x70 != 0
                    || addr & 15 == 0
                    || !matches!(
                        (speed, packet),
                        (1, 8 | 16 | 32 | 64) | (3, 512) | (4 | 5, 1024)
                    )
                    || (pair.packet != 0 && pair.packet != packet)
                {
                    return None;
                }
                pair.packet = packet;
                let input = addr & 128 != 0;
                let dci = if input {
                    &mut pair.input
                } else {
                    &mut pair.output
                };
                if *dci != 0 {
                    return None;
                }
                *dci = (addr & 15) * 2 + u8::from(input);
            }
            _ => {}
        }
    }
    (pair.input != 0 && pair.output != 0 && pair.config != 0).then_some(pair)
}
