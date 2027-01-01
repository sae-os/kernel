//! Polled xHCI driver for directly attached HID and storage devices.

mod controller;
#[cfg(feature = "usb-mouse")]
mod hid;
mod protocol;
mod quirks;
mod ring;

use alloc::vec::Vec;

use crate::drivers::pci::device::PciDevice;
#[cfg(feature = "usb-keyboard")]
use crate::fs::physical_tty::{self, Backend};
use crate::mm::dma::{DmaBuffer, DmaConstraints};
use crate::scheduler;
use crate::sync::IrqSpinMutex;
use crate::task::ExitStatus;
use crate::time;

use controller::Controller;

type Result<T> = core::result::Result<T, &'static str>;

static DEVICES: IrqSpinMutex<Vec<PciDevice>> = IrqSpinMutex::new(Vec::new());

pub fn matches(device: &PciDevice) -> bool {
    (device.class, device.subclass, device.prog_if) == (0x0c, 0x03, 0x30)
}

pub fn probe(device: &PciDevice) -> Result<()> {
    DEVICES.lock().push(device.clone());
    Ok(())
}

use core::sync::atomic::{AtomicUsize, Ordering};
static SCANNING: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "usb-storage")]
pub fn wait_for_storage() -> bool {
    wait(15000, || SCANNING.load(Ordering::Acquire) == 0)
}

pub fn start() {
    let count = DEVICES.lock().len();
    SCANNING.store(count, Ordering::Release);
    for _ in 0..count {
        scheduler::spawn_kernel_task(worker, "xhci");
    }
}

fn worker() -> ! {
    let device = DEVICES.lock().pop().expect("xHCI worker has a controller");
    let ready = Controller::new(&device).and_then(Controller::initialize);
    SCANNING.fetch_sub(1, Ordering::AcqRel);
    if let Err(error) = ready.and_then(Controller::run) {
        crate::kinfo!("xhci: {}: {}", device.address, error);
    }
    drop(device);
    scheduler::exit_current(ExitStatus(0));
}

enum Input {
    #[cfg(not(any(feature = "usb-keyboard", feature = "usb-mouse")))]
    #[allow(dead_code)]
    Disabled,
    #[cfg(feature = "usb-keyboard")]
    Keyboard(protocol::Keys),
    #[cfg(feature = "usb-mouse")]
    Mouse(crate::drivers::mouse::Input, Option<hid::Layout>),
}

impl Input {
    fn new(kind: protocol::Kind) -> Option<Self> {
        match kind {
            #[cfg(feature = "usb-keyboard")]
            protocol::Kind::Keyboard => Some(Self::Keyboard(protocol::Keys::default())),
            #[cfg(feature = "usb-mouse")]
            protocol::Kind::Mouse => Some(Self::Mouse(crate::drivers::mouse::Input::new(), None)),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Use the report descriptor of a mouse instead of the boot protocol.
    fn set_layout(&mut self, descriptor: &[u8]) -> bool {
        match self {
            #[cfg(feature = "usb-mouse")]
            Self::Mouse(_, layout) => {
                *layout = hid::Layout::parse(descriptor);
                layout.is_some()
            }
            #[allow(unreachable_patterns)]
            _ => {
                let _ = descriptor;
                false
            }
        }
    }

    fn report(&mut self, report: &[u8]) {
        match self {
            #[cfg(not(any(feature = "usb-keyboard", feature = "usb-mouse")))]
            Self::Disabled => {
                let _ = report;
            }
            #[cfg(feature = "usb-keyboard")]
            Self::Keyboard(keys) => {
                let modes = physical_tty::active_vt_key_modes();
                keys.report_at(&report[..8], time::ticks(), modes, |bytes| {
                    physical_tty::push_input_slice(Backend::Display(0), bytes);
                });
            }
            #[cfg(feature = "usb-mouse")]
            Self::Mouse(mouse, layout) => {
                let motion = match layout {
                    Some(layout) => layout.motion(report),
                    None => crate::drivers::mouse_packet::usb(report),
                };
                if let Some(motion) = motion {
                    mouse.report(motion);
                } else if let Some(at) = layout.as_ref().and_then(|l| l.position(report)) {
                    mouse.point(at);
                }
            }
        }
    }

    fn tick(&mut self, now_ms: u64) {
        match self {
            #[cfg(not(any(feature = "usb-keyboard", feature = "usb-mouse")))]
            Self::Disabled => {
                let _ = now_ms;
            }
            #[cfg(feature = "usb-keyboard")]
            Self::Keyboard(keys) => {
                let modes = physical_tty::active_vt_key_modes();
                keys.tick(now_ms, modes, |bytes| {
                    physical_tty::push_input_slice(Backend::Display(0), bytes);
                });
            }
            #[cfg(feature = "usb-mouse")]
            Self::Mouse(..) => {
                let _ = now_ms;
            }
        }
    }
}

fn dma(device: crate::drivers::pci::config::Address, length: usize) -> Result<DmaBuffer> {
    DmaBuffer::new_for_device(device, length, DmaConstraints::BELOW_4G)
        .map_err(|_| "DMA allocation failed")
}

fn deadline(ms: u64) -> u64 {
    time::ticks().saturating_add(ms)
}

fn wait(ms: u64, mut ready: impl FnMut() -> bool) -> bool {
    let until = deadline(ms);
    loop {
        if ready() {
            return true;
        }
        if time::ticks() >= until {
            return false;
        }
        scheduler::sleep_ms(1);
    }
}
