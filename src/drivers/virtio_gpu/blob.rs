//! Memory of the host that programs can map. The device has a window of physical
//! addresses for it, and the kernel says which memory the host shows where.
//!
//! A part of the window goes back in a fixed order: programs unmap it and all
//! CPUs forget it, the host stops to show the memory and says so, and only then
//! the part gets another use. If the host refuses, the part is lost.

use super::queue::Answer;
use super::window::Window;
use crate::drivers::virtio_pci::SharedMemory;
use crate::fs::inode::DeviceMapping;
use crate::sync::{IrqSpinMutex, SpinMutex};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// A part of the window.
#[derive(Clone, Copy)]
pub(super) struct Part {
    pub start: u64,
    pub length: u64,
}

pub(super) struct HostMemory {
    shared: SharedMemory,
    window: SpinMutex<Window>,
    /// Parts that the host was asked to give back.
    leaving: IrqSpinMutex<Vec<(Arc<Answer>, Part)>>,
    /// How many parts no program uses anymore, but that are not free yet.
    returning: AtomicUsize,
}

impl HostMemory {
    pub(super) fn new(shared: SharedMemory) -> Self {
        Self {
            shared,
            window: SpinMutex::new(Window::new(shared.length)),
            leaving: IrqSpinMutex::new(Vec::new()),
            returning: AtomicUsize::new(0),
        }
    }

    /// What one client can have at a time, to leave something for the others.
    pub(super) fn share(&self) -> u64 {
        self.shared.length / 4 * 3
    }

    pub(super) fn take(&self, length: u64) -> Option<Part> {
        let start = self.window.lock().take(length)?;
        Some(Part { start, length })
    }

    /// Return a part that the host never knew.
    pub(super) fn give(&self, part: Part) {
        self.window.lock().give(part.start, part.length);
    }

    /// No program can reach a part anymore.
    pub(super) fn retire(&self) {
        self.returning.fetch_add(1, Ordering::SeqCst);
    }

    /// The host was asked to stop showing a retired part.
    pub(super) fn leave(&self, answer: Arc<Answer>, part: Part) {
        self.leaving.lock().push((answer, part));
    }

    /// Whether retired parts may still become free.
    pub(super) fn is_returning(&self) -> bool {
        self.returning.load(Ordering::SeqCst) != 0
    }

    /// Whether it is worth to call [`Self::reclaim`].
    pub(super) fn has_answers(&self) -> bool {
        let leaving = self.leaving.lock();
        leaving
            .iter()
            .any(|(answer, _)| answer.accepted().is_some())
    }

    /// Reuse the parts that the host gave back.
    pub(super) fn reclaim(&self) {
        loop {
            let (answer, part) = {
                let mut leaving = self.leaving.lock();
                let answered = leaving
                    .iter()
                    .position(|(answer, _)| answer.accepted().is_some());
                let Some(index) = answered else { return };
                leaving.swap_remove(index)
            };
            if answer.accepted() == Some(true) {
                self.give(part);
            } else {
                crate::kwarn!("virgl: the host keeps {} KiB", part.length / 1024);
            }
            self.returning.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Map bytes of a part. They must be inside of it.
    pub(super) fn mapping(
        &self,
        part: Part,
        cache: Cache,
        offset: u64,
        owner: Arc<dyn Send + Sync>,
    ) -> DeviceMapping {
        DeviceMapping {
            physical: self.shared.address + part.start + offset,
            frames: None,
            write_combining: cache == Cache::WriteCombining,
            uncacheable: cache == Cache::Uncached,
            dontfork: true,
            owner: Some(owner),
        }
    }
}

/// How CPUs must access memory of the host.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Cache {
    WriteBack,
    WriteCombining,
    Uncached,
}

impl Cache {
    /// From `VIRTIO_GPU_MAP_CACHE_*`.
    pub(super) fn from_host(info: u32) -> Self {
        match info & 0xf {
            1 => Self::WriteBack,
            2 => Self::Uncached,
            _ => Self::WriteCombining,
        }
    }
}

/// Host memory that counts for a client until nobody uses it.
pub(super) struct Share {
    used: Arc<AtomicU64>,
    bytes: u64,
}

impl Share {
    pub(super) fn take(used: &Arc<AtomicU64>, bytes: u64, limit: u64) -> Option<Self> {
        used.try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
            used.checked_add(bytes).filter(|&used| used <= limit)
        })
        .ok()?;
        Some(Self {
            used: used.clone(),
            bytes,
        })
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
