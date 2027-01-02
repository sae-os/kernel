//! The control queue of an adapter, shared by its display and its render node.
//!
//! Any number of requests can be under way. The device answers through an
//! interrupt, or through polling where a caller cannot sleep: early in the boot,
//! in a panic, and with interrupts off.

#![cfg_attr(not(feature = "virtio-gpu-virgl"), allow(dead_code))]

use super::protocol::{Completion, FENCE, HEADER_SIZE, RING_IDX, Response};
use super::ring::{Fences, InFlight, Layout};
use super::{CONTROL_QUEUE, OK_NODATA};
use crate::arch::x86_64::cpu;
use crate::drivers::drm::sync::Fence;
use crate::drivers::drm::syncobj::Progress;
use crate::drivers::pci::{self, device::PciDevice};
use crate::drivers::virtio_pci::{SharedMemory, Transport, read, shared_memory, write};
use crate::mm::dma::{DmaBuffer, DmaConstraints};
use crate::scheduler::{wait_io, wake_io};
use crate::sync::{IrqSpinMutex, SleepMutex};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::ControlFlow;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

pub(super) const F_VIRGL: u32 = 1 << 0;
const F_RESOURCE_BLOB: u32 = 1 << 3;
const F_CONTEXT_INIT: u32 = 1 << 4;
/// The shared memory for blobs.
const HOST_VISIBLE: u8 = 1;
const MAX_ENTRIES: u16 = 256;
/// Descriptors that rendering leaves for the display.
pub(super) const DISPLAY_RESERVE: usize = 16;
const DESC_NEXT: u16 = 1;
const DESC_WRITE: u16 = 2;
const PAGE: usize = 4096;
/// What the device can reach. QEMU has no limit.
pub(super) const ANYWHERE: DmaConstraints = DmaConstraints::below(1 << 46);

/// A sleeping caller looks again after this time, in case an interrupt got lost.
pub(super) const TICK_NS: u64 = 20_000_000;
/// The device hangs if it is silent for so many ticks. They are counted because
/// the clock goes on while the virtual machine is paused.
pub(super) const HANG_TICKS: u32 = 500;

/// Whether tasks run, so that callers may sleep.
static RUNNING: AtomicBool = AtomicBool::new(false);

pub(super) fn set_running() {
    RUNNING.store(true, Ordering::Release);
}

pub(super) fn can_sleep() -> bool {
    RUNNING.load(Ordering::Acquire) && cpu::interrupts_enabled()
}

/// The fence of a ring can also end requests with fences of the device, if those
/// have lower numbers (`virtio_gpu_virgl_async_fence_bh` in QEMU 11.2). So rings
/// stay below this, and the device above.
const FIRST_FENCE: u64 = 1 << 30;
/// Fences that can be under way on a ring.
const MAX_RING_FENCES: usize = 16;

/// A ring of a context: a queue of its GPU work. Others do not wait for it.
pub(super) struct Ring {
    index: u8,
    fences: IrqSpinMutex<Fences>,
    pub(super) progress: Arc<Progress>,
    /// Held from the check for room to the submission.
    pub(super) turn: SleepMutex<()>,
}

impl Ring {
    pub(super) fn new(index: u8) -> Arc<Self> {
        Arc::new(Self {
            index,
            fences: IrqSpinMutex::new(Fences::new(MAX_RING_FENCES, 0)),
            progress: Progress::new("virtio_gpu"),
            turn: SleepMutex::new(()),
        })
    }

    pub(super) fn is_idle(&self) -> bool {
        self.fences.lock().pending() == 0
    }

    /// End all waits for work that the host forgot.
    pub(super) fn give_up(&self) {
        let newest = super::gpu_fence(self.fences.lock().newest());
        self.progress.publish(newest, false);
    }

    fn finish(&self, fence: u64) {
        let mut fences = self.fences.lock();
        fences.finish(fence);
        let completed = super::gpu_fence(fences.completed());
        self.progress.publish(completed, false);
    }
}

const MAX_ADAPTERS: usize = 4;
static ADAPTERS: [IrqSpinMutex<Option<Arc<ControlQueue>>>; MAX_ADAPTERS] =
    [const { IrqSpinMutex::new(None) }; MAX_ADAPTERS];

fn interrupt<const INDEX: usize>(_vector: u8) {
    let queue = ADAPTERS[INDEX].lock().clone();
    if let Some(queue) = queue {
        queue.drain();
    }
}

const HANDLERS: [fn(u8); MAX_ADAPTERS] = [
    interrupt::<0>,
    interrupt::<1>,
    interrupt::<2>,
    interrupt::<3>,
];

/// The answer to a request, for a caller that wants it.
pub(super) struct Answer {
    /// Whether the caller reads the answer. It costs the memory of the request.
    keep: bool,
    state: IrqSpinMutex<AnswerState>,
}

#[derive(Default)]
enum AnswerState {
    #[default]
    Pending,
    /// The length of the answer, and the memory of the request with it at the end.
    Done(usize, Option<DmaBuffer>),
    Failed(&'static str),
}

impl Answer {
    pub(super) const fn new(keep: bool) -> Self {
        Self {
            keep,
            state: IrqSpinMutex::new(AnswerState::Pending),
        }
    }

    /// Whether the device did what it was asked, or `None` if that is not known.
    pub(super) fn accepted(&self) -> Option<bool> {
        match *self.state.lock() {
            AnswerState::Pending => None,
            AnswerState::Done(..) => Some(true),
            AnswerState::Failed(_) => Some(false),
        }
    }
}

/// A command for the device.
pub(super) struct Command<'a> {
    pub kind: u32,
    pub context: u32,
    pub data: &'a [u32],
    /// What follows `data`.
    pub bulk: Vec<DmaBuffer>,
    /// Memory that the device stops using with this command.
    pub retired: Vec<DmaBuffer>,
    pub response: Response,
    /// Answer once the GPU finished all earlier work.
    pub fenced: bool,
    /// Whose work the fence is about, or nothing for the whole device.
    pub ring: Option<Arc<Ring>>,
    pub answer: Option<Arc<Answer>>,
}

impl<'a> Command<'a> {
    pub(super) fn new(kind: u32, context: u32, data: &'a [u32]) -> Self {
        Self {
            kind,
            context,
            data,
            bulk: Vec::new(),
            retired: Vec::new(),
            response: OK_NODATA,
            fenced: false,
            ring: None,
            answer: None,
        }
    }
}

struct Request {
    /// The header, the inline data, and the space for the answer.
    memory: Option<DmaBuffer>,
    answer_at: usize,
    kind: u32,
    context: u32,
    fence: u64,
    ring: Option<Arc<Ring>>,
    response: Response,
    answer: Option<Arc<Answer>>,
    truncate: bool,
    bulk: Vec<DmaBuffer>,
    _retired: Vec<DmaBuffer>,
}

/// Why a command was not sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SendError {
    Memory,
    Device,
}

struct State {
    ring: DmaBuffer,
    layout: Layout,
    requests: InFlight<Request>,
    /// How many of them wait for a ring.
    on_rings: usize,
    available: u16,
    used: u16,
    /// Finished requests. Interrupt handlers must not free memory.
    finished: Vec<Request>,
    broken: Option<&'static str>,
    /// Command and answer of a request that nobody waits for.
    refused: Option<(u32, u32)>,
}

pub(super) struct ControlQueue {
    pub(super) transport: Transport,
    features: u32,
    /// Where the host can show its memory. QEMU has it only if it is told to.
    pub(super) host_memory: Option<SharedMemory>,
    notify: u64,
    state: IrqSpinMutex<State>,
    completed: AtomicU64,
    /// Counts finished fences of rings.
    rings_done: AtomicU32,
    /// Set once the adapter is given up, with whether the reset worked.
    stopped: IrqSpinMutex<Option<bool>>,
    dead: AtomicBool,
    interrupts: bool,
    slot: Option<usize>,
    _msix: Option<pci::Msix>,
    #[cfg(feature = "user-test")]
    truncate_next: AtomicBool,
}

impl ControlQueue {
    pub(super) fn start(device: &PciDevice) -> Result<Arc<Self>, &'static str> {
        let mut transport = Transport::open(device)?;
        let optional = if cfg!(feature = "virtio-gpu-virgl") {
            F_VIRGL | F_RESOURCE_BLOB | F_CONTEXT_INIT
        } else {
            0
        };
        let accepted = transport
            .negotiate_features(optional)
            .inspect_err(|_| transport.mark_failed())?;
        let blobs = F_VIRGL | F_RESOURCE_BLOB | F_CONTEXT_INIT;
        let host_memory = if accepted & blobs == blobs {
            shared_memory(pci::config_space(), device, HOST_VISIBLE)?
        } else {
            None
        };
        let entries = transport.queue_max_size(CONTROL_QUEUE)?.min(MAX_ENTRIES);
        let layout = Layout::new(1 << entries.ilog2());
        let ring = transport
            .alloc_dma(layout.bytes, ANYWHERE)
            .map_err(|_| "could not allocate VirtIO GPU queue")?;

        let first_fence = host_memory.map_or(0, |_| FIRST_FENCE);
        let slot = ADAPTERS.iter().position(|slot| slot.lock().is_none());
        let msix = slot
            .and_then(|slot| pci::enable_msix(device, &[("virtio-gpu", HANDLERS[slot])]).ok())
            .filter(|_| {
                let _ = transport.set_msix_config_vector(0xffff);
                transport.set_queue_msix_vector(CONTROL_QUEUE, 0).is_ok()
            });
        let notify = transport
            .select_queue(device, CONTROL_QUEUE, layout.size)
            .inspect_err(|_| transport.mark_failed())?;
        if msix.is_none() {
            write(ring.as_ptr() as u64, layout.avail, 1u16); // VRING_AVAIL_F_NO_INTERRUPT
        }
        ring.sync_for_device();
        let base = ring.device_address().0;
        transport.enable_queue(base, base + layout.avail, base + layout.used);
        transport.start();

        let queue = Arc::new(Self {
            transport,
            features: accepted,
            host_memory,
            notify,
            state: IrqSpinMutex::new(State {
                ring,
                layout,
                requests: InFlight::new(layout.size, first_fence),
                on_rings: 0,
                available: 0,
                used: 0,
                finished: Vec::with_capacity(usize::from(layout.size)),
                broken: None,
                refused: None,
            }),
            completed: AtomicU64::new(first_fence),
            rings_done: AtomicU32::new(0),
            stopped: IrqSpinMutex::new(None),
            dead: AtomicBool::new(false),
            interrupts: msix.is_some(),
            slot: msix.as_ref().and(slot),
            _msix: msix,
            #[cfg(feature = "user-test")]
            truncate_next: AtomicBool::new(false),
        });
        if let Some(slot) = queue.slot {
            *ADAPTERS[slot].lock() = Some(queue.clone());
        }
        Ok(queue)
    }

    pub(super) fn has(&self, feature: u32) -> bool {
        self.features & feature != 0
    }

    /// Spoil the length of the next answer.
    #[cfg(feature = "user-test")]
    pub(super) fn truncate_next(&self) {
        self.truncate_next.store(true, Ordering::Relaxed);
    }

    /// Whether the adapter was given up, or should be.
    pub(super) fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Acquire)
    }

    /// All rendering up to this fence is done.
    pub(super) fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    /// Changes when a fence of a ring is done.
    pub(super) fn rings_done(&self) -> u32 {
        self.rings_done.load(Ordering::Acquire)
    }

    /// How far the device is, or `None` if it has nothing to do. Work on rings
    /// can take as long as it wants to.
    pub(super) fn position(&self) -> Option<u32> {
        let state = self.state.lock();
        let busy = state.requests.len() != state.on_rings;
        busy.then(|| u32::from(state.used).wrapping_sub(self.rings_done()))
    }

    /// Whether a ring may get more work. Stuck rings must leave room for others.
    pub(super) fn has_room(&self, ring: &Ring) -> bool {
        let state = self.state.lock();
        state.requests.free() > usize::from(state.layout.size) / 2
            && ring.fences.lock().pending() < MAX_RING_FENCES
    }

    /// Whether it is worth to call [`Self::reap`].
    pub(super) fn has_garbage(&self) -> bool {
        let state = self.state.lock();
        let few = if state.requests.len() == 0 { 0 } else { 32 };
        state.finished.len() > few
    }

    pub(super) fn take_refused(&self) -> Option<(u32, u32)> {
        self.state.lock().refused.take()
    }

    pub(super) fn broken(&self) -> Option<&'static str> {
        self.state.lock().broken
    }

    /// Collect the answers of the device. Runs in the interrupt handler too.
    pub(super) fn drain(&self) {
        let mut state = self.state.lock();
        let before = state.finished.len();
        if state.broken.is_none()
            && let Err(error) = state.collect(&self.rings_done)
        {
            state.broken = Some(error);
            self.dead.store(true, Ordering::Release);
        }
        self.completed
            .store(state.requests.completed(), Ordering::Release);
        let wake = state.finished.len() != before || state.broken.is_some();
        drop(state);
        if wake && RUNNING.load(Ordering::Acquire) {
            wake_io();
        }
    }

    /// Free what the device is done with.
    pub(super) fn reap(&self) {
        loop {
            let request = self.state.lock().finished.pop();
            if request.is_none() {
                return;
            }
        }
    }

    /// Wait until `done` returns a value. Returns `None` if the device is silent
    /// for too long or broken.
    fn wait<T>(&self, mut done: impl FnMut() -> Option<T>) -> Option<T> {
        if can_sleep() {
            let (ticks, length) = if self.interrupts {
                (HANG_TICKS, TICK_NS)
            } else {
                (HANG_TICKS * 20, TICK_NS / 20)
            };
            for _ in 0..ticks {
                let tick = crate::time::now_ns().saturating_add(length);
                let result = wait_io(|| {
                    self.drain();
                    if let Some(value) = done() {
                        return ControlFlow::Break(Some(value));
                    }
                    if self.is_dead() || crate::time::now_ns() >= tick {
                        return ControlFlow::Break(None);
                    }
                    ControlFlow::Continue(Some(tick))
                });
                if result.is_some() || self.is_dead() {
                    return result;
                }
            }
            return None;
        }
        // A 3D backend can take a while, such as to compile shaders.
        let (timeout, polls) = if self.has(F_VIRGL) {
            (5_000_000_000, 160_000_000)
        } else {
            (100_000_000, 1_000_000)
        };
        let deadline = crate::time::now_ns().saturating_add(timeout);
        // Also bound polling when timekeeping has no advancing interrupt source.
        for _ in 0..polls {
            self.drain();
            let result = done();
            if result.is_some() || self.is_dead() || crate::time::now_ns() >= deadline {
                return result;
            }
            core::hint::spin_loop();
        }
        None
    }

    /// Queue a command and return its fence, or zero if it has none. Commands
    /// run in order. A command that was not sent keeps its memory.
    pub(super) fn send(&self, command: &mut Command<'_>, reserve: usize) -> Result<u64, SendError> {
        let inline = HEADER_SIZE as usize + command.data.len() * 4;
        let answer_at = inline.next_multiple_of(8);
        let memory = self
            .transport
            .alloc_dma(answer_at + command.response.size as usize, ANYWHERE)
            .map_err(|_| SendError::Memory)?;
        let base = memory.as_ptr() as u64;
        write(base, 0, command.kind);
        write(base, 16, command.context);
        for (i, &word) in command.data.iter().enumerate() {
            write(base, u64::from(HEADER_SIZE) + i as u64 * 4, word);
        }
        let mut memory = Some(memory);
        let descriptors = command.bulk.len() + 2;
        if descriptors + reserve > usize::from(self.state.lock().layout.size) {
            return Err(SendError::Memory);
        }
        loop {
            self.reap();
            let sent = self.wait(|| {
                let mut state = self.state.lock();
                if state.broken.is_some() {
                    return Some(Err(SendError::Device));
                }
                // Each request needs room in the list when it is finished.
                if state.requests.free() < descriptors + reserve
                    || state.finished.len() + state.requests.len() >= state.finished.capacity()
                {
                    return (!state.finished.is_empty()).then_some(Ok(None));
                }
                let request = Request {
                    memory: memory.take(),
                    answer_at,
                    kind: command.kind,
                    context: command.context,
                    fence: 0,
                    ring: command.ring.take(),
                    response: command.response,
                    answer: command.answer.take(),
                    #[cfg(feature = "user-test")]
                    truncate: self.truncate_next.swap(false, Ordering::Relaxed),
                    #[cfg(not(feature = "user-test"))]
                    truncate: false,
                    bulk: core::mem::take(&mut command.bulk),
                    _retired: core::mem::take(&mut command.retired),
                };
                Some(Ok(Some(state.push(request, inline, command.fenced))))
            });
            match sent {
                Some(Ok(Some(fence))) => {
                    write(self.notify, 0, CONTROL_QUEUE);
                    return Ok(fence);
                }
                // Make room first.
                Some(Ok(None)) => {}
                _ => {
                    self.dead.store(true, Ordering::Release);
                    return Err(SendError::Device);
                }
            }
        }
    }

    /// Send a rendering command, which nobody waits for right away.
    pub(super) fn submit(&self, mut command: Command<'_>) -> Result<u64, SendError> {
        self.send(&mut command, DISPLAY_RESERVE)
    }

    /// Send a command and wait for its answer, without the header.
    pub(super) fn request(
        &self,
        kind: u32,
        context: u32,
        data: &[u32],
        response: Response,
    ) -> Result<Vec<u8>, &'static str> {
        let mut command = Command::new(kind, context, data);
        command.response = response;
        self.ask(command, 0)
    }

    /// Like [`Self::request`], for any command.
    pub(super) fn ask(
        &self,
        mut command: Command<'_>,
        reserve: usize,
    ) -> Result<Vec<u8>, &'static str> {
        let response = command.response;
        if !self.transport.ready() {
            return Err("VirtIO GPU is no longer ready");
        }
        let answer = Arc::new(Answer::new(true));
        command.answer = Some(answer.clone());
        self.send(&mut command, reserve)
            .map_err(|error| match error {
                SendError::Memory => "out of memory for a VirtIO GPU command",
                SendError::Device => "VirtIO GPU control request timed out or device stopped",
            })?;
        let result = self.wait(|| match &mut *answer.state.lock() {
            AnswerState::Pending => None,
            state => Some(core::mem::take(state)),
        });
        self.reap();
        match result {
            Some(AnswerState::Done(length, Some(memory))) => {
                let start = memory.len() - response.size as usize;
                Ok(memory.as_slice()[start..][HEADER_SIZE as usize..length].to_vec())
            }
            Some(AnswerState::Failed(error)) => Err(error),
            _ => Err(self
                .broken()
                .unwrap_or("VirtIO GPU control request timed out or device stopped")),
        }
    }

    pub(super) fn command(&self, command: u32, data: &[u32]) -> Result<(), &'static str> {
        self.request(command, 0, data, OK_NODATA).map(|_| ())
    }

    /// Wait for a fence. `Err` means that the device is dead or silent.
    pub(super) fn wait_fence(&self, fence: u64) -> Result<(), ()> {
        self.wait(|| (self.completed() >= fence).then_some(()))
            .ok_or(())
    }

    /// Wait until something is done, or for as long as the device can be silent.
    #[cfg(feature = "virtio-gpu-virgl")]
    pub(super) fn wait_for(&self, done: impl Fn() -> bool) {
        self.wait(|| done().then_some(()));
    }

    /// Give the adapter up. Returns whether the device stopped using memory.
    pub(super) fn shut_down(&self) -> bool {
        self.dead.store(true, Ordering::Release);
        let mut stopped = self.stopped.lock();
        if let Some(stopped) = *stopped {
            return stopped;
        }
        let reset = self.transport.stop();
        *stopped = Some(reset);
        drop(stopped);
        if let Some(slot) = self.slot {
            *ADAPTERS[slot].lock() = None;
        }
        {
            let mut state = self.state.lock();
            state.broken.get_or_insert("VirtIO GPU was reset");
        }
        loop {
            let request = self.state.lock().requests.abandon();
            let Some(request) = request else { break };
            if let Some(answer) = &request.answer {
                *answer.state.lock() = AnswerState::Failed("VirtIO GPU was reset");
            }
            if let Some(ring) = &request.ring {
                ring.progress.publish(Fence::DONE, true);
            }
            if !reset {
                // The device may still write to its memory.
                core::mem::forget(request);
            }
        }
        if RUNNING.load(Ordering::Acquire) {
            wake_io();
        }
        reset
    }

    /// Whether memory that the device knew can be freed without telling it.
    pub(super) fn was_reset(&self) -> Option<bool> {
        *self.stopped.lock()
    }
}

impl Drop for ControlQueue {
    fn drop(&mut self) {
        if !self.shut_down() {
            // The device may still use the ring.
            let empty = DmaBuffer::new(1, ANYWHERE);
            if let Ok(empty) = empty {
                core::mem::forget(core::mem::replace(&mut self.state.lock().ring, empty));
            }
        }
    }
}

impl State {
    fn push(&mut self, mut request: Request, inline: usize, fenced: bool) -> u64 {
        let memory = request.memory.as_ref().expect("request memory");
        let base = memory.as_ptr() as u64;
        let (fence_id, flags) = match &request.ring {
            Some(ring) if fenced => {
                self.on_rings += 1;
                write(base, 20, ring.index);
                (ring.fences.lock().start(), FENCE | RING_IDX)
            }
            _ if fenced => (self.requests.next_fence(), FENCE),
            _ => (0, 0),
        };
        let fenced = fenced && request.ring.is_none();
        request.fence = fence_id;
        write(base, 4, flags);
        write(base, 8, fence_id);
        memory.sync_for_device();

        let start = memory.device_address().0;
        let mut parts = Vec::with_capacity(request.bulk.len() + 2);
        parts.push((start, inline as u32, 0));
        for part in &request.bulk {
            parts.push((part.device_address().0, part.len() as u32, 0));
        }
        let answer = start + request.answer_at as u64;
        parts.push((answer, request.response.size, DESC_WRITE));

        let Ok(chain) = self.requests.start(parts.len(), fenced, request) else {
            unreachable!("checked for room")
        };
        let ring = self.ring.as_ptr() as u64;
        for (i, &(address, length, flags)) in parts.iter().enumerate() {
            let at = u64::from(chain[i]) * 16;
            let next = chain.get(i + 1);
            write(ring, at, address);
            write(ring, at + 8, length);
            write(ring, at + 12, flags | next.map_or(0, |_| DESC_NEXT));
            write(ring, at + 14, next.copied().unwrap_or(0));
        }
        let Layout { size, avail, .. } = self.layout;
        let index = u64::from(self.available % size);
        write(ring, avail + 4 + index * 2, chain[0]);
        fence(Ordering::SeqCst);
        self.available = self.available.wrapping_add(1);
        write(ring, avail + 2, self.available);
        fence(Ordering::SeqCst);
        fence_id
    }

    fn collect(&mut self, rings_done: &AtomicU32) -> Result<(), &'static str> {
        let Layout { size, used, .. } = self.layout;
        let ring = self.ring.as_ptr() as u64;
        loop {
            let reported = read::<u16>(ring, used + 2);
            if reported == self.used {
                return Ok(());
            }
            if usize::from(reported.wrapping_sub(self.used)) > self.requests.len() {
                return Err("invalid VirtIO GPU used index");
            }
            self.ring.sync_for_cpu();
            let entry = used + 4 + u64::from(self.used % size) * 8;
            self.used = self.used.wrapping_add(1);
            let head = read::<u32>(ring, entry);
            let length = read::<u32>(ring, entry + 4);
            let request = self
                .requests
                .finish(head)
                .ok_or("invalid VirtIO GPU completion descriptor or length")?;
            if let Some(ring) = &request.ring
                && request.fence != 0
            {
                self.on_rings -= 1;
                ring.finish(request.fence);
                rings_done.fetch_add(1, Ordering::AcqRel);
            }
            self.finish(request, length)?;
        }
    }

    /// An error means that the device does not follow the protocol.
    fn finish(&mut self, mut request: Request, length: u32) -> Result<(), &'static str> {
        let memory = request.memory.as_ref().expect("request memory");
        let base = memory.as_ptr() as u64 + request.answer_at as u64;
        let completion = Completion {
            len: if request.truncate {
                HEADER_SIZE - 1
            } else {
                length
            },
            kind: read(base, 0),
            flags: read(base, 4),
            fence: read(base, 8),
            context: read(base, 16),
        };
        let valid = completion.validate(request.response, request.fence, request.context);
        let accepted = valid.and_then(|()| completion.accept(request.response));
        match &request.answer {
            Some(answer) => {
                *answer.state.lock() = match accepted {
                    Ok(()) => {
                        let memory = answer.keep.then(|| request.memory.take()).flatten();
                        AnswerState::Done(completion.len as usize, memory)
                    }
                    Err(error) => AnswerState::Failed(error),
                };
            }
            None if accepted.is_err() => self.refused = Some((request.kind, completion.kind)),
            None => {}
        }
        self.finished.push(request);
        valid
    }
}

/// Memory for the device in pieces of at most 64 KiB. Large blocks may be hard
/// to find, so pieces can get smaller, down to `smallest`.
pub(super) fn alloc_pieces(
    transport: Transport,
    length: usize,
    smallest: usize,
) -> Option<Vec<DmaBuffer>> {
    let mut pieces = Vec::new();
    let mut left = length.max(1).next_multiple_of(PAGE);
    let mut size = 64 * 1024;
    while left != 0 {
        size = size.min(1 << left.ilog2());
        match transport.alloc_dma(size, ANYWHERE) {
            Ok(piece) => {
                pieces.try_reserve(1).ok()?;
                pieces.push(piece);
                left -= size;
            }
            Err(_) if size > smallest.max(PAGE) => size /= 2,
            Err(_) => return None,
        }
    }
    Some(pieces)
}
