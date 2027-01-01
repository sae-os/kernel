#[path = "../src/drivers/xhci/hid.rs"]
mod hid;
#[path = "../src/drivers/mouse_packet.rs"]
mod mouse_packet;
#[path = "../src/drivers/text_mouse.rs"]
mod text_mouse;
use crate::tty;

use mouse_packet::{LEFT, MIDDLE, Microsoft, Motion, Position, Ps2};
use text_mouse::{Screen, TextMouse};

#[test]
fn devices_normalize_motion_and_buttons() {
    let motion = Motion {
        dx: -31,
        dy: 42,
        buttons: LEFT | MIDDLE,
    };
    let mut ps2 = Ps2::default();
    assert_eq!(ps2.feed(0), None);
    assert_eq!(ps2.feed(0x3d), None);
    assert_eq!(ps2.feed(225), None);
    assert_eq!(ps2.feed(214), Some(motion));
    let mut serial = Microsoft::default();
    assert_eq!(serial.feed(0x40), None);
    assert_eq!(serial.feed(0x73), None); // A new header resynchronizes.
    assert_eq!(serial.feed(33), None);
    assert_eq!(serial.feed(42), Some(motion));
    assert_eq!(mouse_packet::usb(&[5, 225, 42, 100]), Some(motion));
    assert_eq!(mouse_packet::usb(&[5, 225]), None);
}

#[test]
fn hid_mice_describe_their_reports() {
    let motion = |dx, dy, buttons| Some(Motion { dx, dy, buttons });
    // Three buttons and 8-bit axes with a wheel, like the boot protocol.
    let simple = [
        5, 1, 9, 2, 0xa1, 1, 9, 1, 0xa1, 0, 5, 9, 0x19, 1, 0x29, 3, 0x15, 0, 0x25, 1, 0x95, 3,
        0x75, 1, 0x81, 2, 0x95, 1, 0x75, 5, 0x81, 1, 5, 1, 9, 0x30, 9, 0x31, 9, 0x38, 0x15, 0x81,
        0x25, 0x7f, 0x75, 8, 0x95, 3, 0x81, 6, 0xc0, 0xc0,
    ];
    let layout = hid::Layout::parse(&simple).unwrap();
    assert_eq!(layout.motion(&[5, 225, 42, 1]), motion(-31, 42, 5));
    assert_eq!(layout.motion(&[5, 225]), None);

    // A receiver: media keys as report 1, then the mouse as report 2 with five
    // buttons, 12-bit axes and a wheel.
    let receiver = [
        5, 0x0c, 9, 1, 0xa1, 1, 0x85, 1, 0x19, 0, 0x2a, 0x3c, 2, 0x15, 0, 0x26, 0x3c, 2, 0x95, 1,
        0x75, 16, 0x81, 0, 0xc0, 5, 1, 9, 2, 0xa1, 1, 0x85, 2, 9, 1, 0xa1, 0, 5, 9, 0x19, 1, 0x29,
        5, 0x15, 0, 0x25, 1, 0x95, 5, 0x75, 1, 0x81, 2, 0x95, 1, 0x75, 3, 0x81, 1, 5, 1, 9, 0x30,
        9, 0x31, 0x16, 1, 0xf8, 0x26, 0xff, 7, 0x75, 12, 0x95, 2, 0x81, 6, 9, 0x38, 0x15, 0x81,
        0x25, 0x7f, 0x75, 8, 0x95, 1, 0x81, 6, 0xc0, 0xc0,
    ];
    let layout = hid::Layout::parse(&receiver).unwrap();
    // X is -2 and Y is 300, or 0x12c.
    assert_eq!(
        layout.motion(&[2, 1, 0xfe, 0xcf, 0x12, 0]),
        motion(-2, 300, 1)
    );
    assert_eq!(layout.motion(&[1, 0xe9, 0]), None);
    assert_eq!(layout.motion(&[]), None);

    // The tablet of QEMU: absolute axes up to 0x7fff, then a relative wheel.
    let tablet = [
        5, 1, 9, 2, 0xa1, 1, 9, 1, 0xa1, 0, 5, 9, 0x19, 1, 0x29, 3, 0x15, 0, 0x25, 1, 0x95, 3,
        0x75, 1, 0x81, 2, 0x95, 1, 0x75, 5, 0x81, 1, 5, 1, 9, 0x30, 9, 0x31, 0x15, 0, 0x26, 0xff,
        0x7f, 0x35, 0, 0x46, 0xff, 0x7f, 0x75, 16, 0x95, 2, 0x81, 2, 5, 1, 9, 0x38, 0x15, 0x81,
        0x25, 0x7f, 0x35, 0, 0x45, 0, 0x75, 8, 0x95, 1, 0x81, 6, 0xc0, 0xc0,
    ];
    let layout = hid::Layout::parse(&tablet).unwrap();
    let report = [1, 0xff, 0x7f, 0, 0x40, 0];
    assert_eq!(layout.motion(&report), None);
    assert_eq!(
        layout.position(&report),
        Some(Position {
            x: 65535,
            y: 32768,
            buttons: LEFT
        })
    );
    // A joystick has such axes too, and a mouse does not start below zero.
    let mut joystick = tablet;
    joystick[3] = 4;
    assert_eq!(hid::Layout::parse(&joystick), None);
    let mut signed = simple;
    signed[49] = 2;
    assert_eq!(hid::Layout::parse(&signed), None);
    // Damage never panics.
    for descriptor in [&simple[..], &receiver, &tablet] {
        for index in 0..descriptor.len() {
            let _ = hid::Layout::parse(&descriptor[..index]);
            for value in 0..=255 {
                let mut bad = descriptor.to_vec();
                bad[index] = value;
                if let Some(layout) = hid::Layout::parse(&bad) {
                    let _ = layout.motion(&[2; 64]);
                    let _ = layout.position(&[2; 64]);
                }
            }
        }
    }
}

struct TestScreen {
    flipped: [bool; 8],
}

impl Screen for TestScreen {
    fn size(&self) -> (usize, usize) {
        (4, 2)
    }

    fn byte(&self, cell: usize) -> u8 {
        b"abc defg"[cell]
    }

    fn invert(&mut self, cell: usize) {
        self.flipped[cell] ^= true;
    }
}

#[test]
fn reverse_drag_copies_rows_and_middle_click_requests_one_paste() {
    let mut screen = TestScreen {
        flipped: [false; 8],
    };
    let mut mouse = TextMouse::new();
    let mut clipboard = Vec::new();
    let mut report = |dx, dy, buttons, previous| {
        mouse.motion(
            &mut screen,
            Motion { dx, dy, buttons },
            0,
            previous,
            &mut clipboard,
        )
    };
    assert!(!report(0, 0, LEFT, 0));
    assert!(!report(-8, -16, LEFT, LEFT));
    assert!(!report(0, 0, 0, LEFT));
    assert!(report(0, 0, MIDDLE, 0));
    assert!(!report(0, 0, MIDDLE, MIDDLE));
    assert_eq!(clipboard, b"bc\ndef");
    assert_eq!(
        screen.flipped,
        [false, true, true, true, true, true, true, false]
    );
    mouse.overlay(&mut screen);
    assert_eq!(screen.flipped, [false; 8]);
    mouse.clear_selection();
    mouse.overlay(&mut screen);
    mouse.motion(
        &mut screen,
        Motion {
            dx: 0,
            dy: 0,
            buttons: LEFT,
        },
        1,
        0,
        &mut clipboard,
    );
    mouse.disconnect(&mut screen, 1);
    assert_eq!(
        screen.flipped,
        [false, true, false, false, false, false, false, false]
    );
    let corner = Position {
        x: 65535,
        y: 65535,
        buttons: 0,
    };
    let event = mouse.toward(&screen, corner);
    mouse.motion(&mut screen, event, 1, 0, &mut clipboard);
    assert_eq!(screen.flipped, [false, false, false, false, false, false, false, true]);
    assert_eq!(clipboard, b"bc\ndef");
}
