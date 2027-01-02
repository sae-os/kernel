//! The render node: Linux's `virtio_gpu` interface, for Mesa's VirGL driver.
//!
//! Each open file is a client with its own context on the host. Its buffers have
//! guest memory, which the host copies from and to only if a client asks for it.
//! Commands run in order, so most of them need no answer. A fence tells when the
//! GPU of the host finished everything before it. Only fences of a ring are just
//! about the work on this ring.
//!
//! If QEMU is told to offer it, the same node serves Mesa's Vulkan driver, Venus.
//! It writes its commands to memory of the host, which `blob.rs` is about. Or it
//! serves the driver that the host itself would use, such as RADV. Such a driver
//! makes the commands for the GPU, and the host's kernel runs them.

use super::blob::{Cache, HostMemory, Part, Share};
use super::protocol::Response;
use super::queue::{
    Answer, Command, ControlQueue, DISPLAY_RESERVE, Ring, SendError, TICK_NS, alloc_pieces,
};
use super::{
    BlobLayout, GET_DISPLAY_INFO, OK_DISPLAY_INFO, RESOURCE_ATTACH_BACKING, RESOURCE_UNREF,
    gpu_fence as fence, virgl,
};
use crate::drivers::drm::abi::{self, read_i32, read_u32, read_u64, write_u32};
use crate::drivers::drm::sync::{Fence, Work};
use crate::drivers::drm::syncobj::{
    self, FenceSource, Fences, Progress, SyncFile, SyncObj, SyncObjects, SyncRef,
};
use crate::drivers::drm::{self, RenderNode};
use crate::drivers::pci::config::Address;
use crate::fs::credentials::Permissions;
use crate::fs::inode::{DeviceMapping, UserIo};
use crate::fs::readiness::{POLLIN, POLLOUT};
use crate::fs::{Errno, FsResult, Inode, InodeKind, Stat};
use crate::mm::dma::DmaBuffer;
use crate::scheduler::{signal_pending, wait_io, wake_io};
use crate::sync::{IrqSpinMutex, SleepMutex, SpinMutex};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::ops::ControlFlow;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const CTX_CREATE: u32 = 0x0200;
const CTX_DESTROY: u32 = 0x0201;
const CTX_ATTACH_RESOURCE: u32 = 0x0202;
const CTX_DETACH_RESOURCE: u32 = 0x0203;
const RESOURCE_CREATE_3D: u32 = 0x0204;
const TRANSFER_TO_HOST_3D: u32 = 0x0205;
const TRANSFER_FROM_HOST_3D: u32 = 0x0206;
const SUBMIT_3D: u32 = 0x0207;
const RESOURCE_CREATE_BLOB: u32 = 0x010c;
const RESOURCE_MAP_BLOB: u32 = 0x0208;
const RESOURCE_UNMAP_BLOB: u32 = 0x0209;
const OK_MAP_INFO: Response = Response::new(0x1106, 8);

// Linux's virtgpu_drm.h. The numbers follow DRM_COMMAND_BASE.
const VIRTGPU_MAP: u8 = 0x41;
const VIRTGPU_EXECBUFFER: u8 = 0x42;
const VIRTGPU_GETPARAM: u8 = 0x43;
const VIRTGPU_RESOURCE_CREATE: u8 = 0x44;
const VIRTGPU_RESOURCE_INFO: u8 = 0x45;
const VIRTGPU_TRANSFER_FROM_HOST: u8 = 0x46;
const VIRTGPU_TRANSFER_TO_HOST: u8 = 0x47;
const VIRTGPU_WAIT: u8 = 0x48;
const VIRTGPU_GET_CAPS: u8 = 0x49;
const VIRTGPU_RESOURCE_CREATE_BLOB: u8 = 0x4a;
const VIRTGPU_CONTEXT_INIT: u8 = 0x4b;
const PARAM_3D_FEATURES: u64 = 1;
const PARAM_CAPSET_QUERY_FIX: u64 = 2;
const PARAM_RESOURCE_BLOB: u64 = 3;
const PARAM_HOST_VISIBLE: u64 = 4;
const PARAM_CROSS_DEVICE: u64 = 5;
const PARAM_CONTEXT_INIT: u64 = 6;
const PARAM_SUPPORTED_CAPSETS: u64 = 7;
const WAIT_NOWAIT: u32 = 1;
const CONTEXT_PARAM_CAPSET_ID: u64 = 1;
const CONTEXT_PARAM_NUM_RINGS: u64 = 2;
const CONTEXT_PARAM_POLL_RINGS_MASK: u64 = 3;
const MAX_RINGS: u64 = 64;
const BLOB_MEM_HOST3D: u32 = 2;
const BLOB_MAPPABLE: u32 = 1;
const BLOB_SHAREABLE: u32 = 2;

// From virglrenderer's virgl_hw.h.
const TEXTURE_2D: u32 = 2;
const B8G8R8A8_UNORM: u32 = 1;
const B8G8R8X8_UNORM: u32 = 2;
const BIND_SCANOUT: u32 = 1 << 18;

const PAGE: u64 = 4096;
/// Guest memory for the buffers of all clients.
const MAX_MEMORY: u64 = 1 << 30;
const MAX_BUFFER: u64 = MAX_MEMORY / 2;
/// The limit of QEMU for the pieces of a buffer.
const MAX_PIECES: usize = 16384;
const MAX_COMMANDS: usize = 512 * 1024;
const MAX_HANDLES: usize = 16384;
/// What one client can have: buffers, and host memory that it cannot map.
const MAX_BUFFERS: usize = 65536;
const MAX_HIDDEN: u64 = 16 << 30;
/// `VIRTGPU_EXECBUF_FENCE_FD_IN` and `_OUT`.
const FENCE_IN: u32 = 1;
const FENCE_OUT: u32 = 2;
/// `VIRTGPU_EXECBUF_RING_IDX`.
const ON_RING: u32 = 4;
/// `VIRTGPU_EXECBUF_SYNCOBJ_RESET`.
const RESET_AFTER: u32 = 1;
const WAIT_NS: u64 = 15_000_000_000;
/// QEMU never answers requests on rings of a destroyed context, so a context
/// stays until they are done, or for this long.
const LINGER_NS: u64 = 10_000_000_000;

// Lower numbers belong to the kernel's own context and buffers.
const FIRST_CONTEXT: u32 = 16;
const FIRST_RESOURCE: u32 = 0x1_0000;

/// Names of things on the host. An old one comes back as late as possible.
struct Names {
    next: u32,
    first: u32,
    used: BTreeSet<u32>,
}

impl Names {
    const fn new(first: u32) -> Self {
        Self {
            next: first,
            first,
            used: BTreeSet::new(),
        }
    }

    fn take(&mut self) -> u32 {
        loop {
            let name = self.next;
            self.next = name.checked_add(1).unwrap_or(self.first);
            if self.used.insert(name) {
                return name;
            }
        }
    }
}

/// What the host must forget.
enum Dead {
    /// With its rings, and when to stop waiting for them.
    Context(u32, Vec<Arc<Ring>>, u64),
    /// Its guest memory, and its part of the window for host memory.
    Buffer(u32, Vec<DmaBuffer>, Option<Part>),
}

impl Dead {
    fn is_ready(&self) -> bool {
        match self {
            Self::Context(_, rings, deadline) => {
                rings.iter().all(|ring| ring.is_idle()) || crate::time::now_ns() >= *deadline
            }
            Self::Buffer(..) => true,
        }
    }
}

/// Answers about capability sets, by ID and version.
type Caps = BTreeMap<(u32, u32), Arc<[u8]>>;

pub(super) struct Device {
    queue: Arc<ControlQueue>,
    address: Address,
    capsets: Vec<virgl::Capset>,
    caps: SpinMutex<Caps>,
    contexts: IrqSpinMutex<Names>,
    resources: IrqSpinMutex<Names>,
    /// Buffers can go away where nobody may sleep, so the worker buries them.
    dead: IrqSpinMutex<Vec<Dead>>,
    memory: AtomicU64,
    host: Option<HostMemory>,
    progress: Arc<Progress>,
}

static DEVICES: SpinMutex<Vec<Arc<Device>>> = SpinMutex::new(Vec::new());

impl Device {
    pub(super) fn new(
        queue: Arc<ControlQueue>,
        address: Address,
        capsets: Vec<virgl::Capset>,
    ) -> Arc<Self> {
        Arc::new(Self {
            host: queue.host_memory.map(HostMemory::new),
            queue,
            address,
            capsets,
            caps: SpinMutex::new(BTreeMap::new()),
            contexts: IrqSpinMutex::new(Names::new(FIRST_CONTEXT)),
            resources: IrqSpinMutex::new(Names::new(FIRST_RESOURCE)),
            dead: IrqSpinMutex::new(Vec::new()),
            memory: AtomicU64::new(0),
            progress: Progress::new("virtio_gpu"),
        })
    }

    pub(super) fn register(self: &Arc<Self>) {
        DEVICES.lock().push(self.clone());
        drm::register(self.clone());
    }

    fn submit(&self, command: Command<'_>) -> FsResult<u64> {
        self.queue.submit(command).map_err(|error| match error {
            SendError::Memory => Errno::ENOMEM,
            SendError::Device => Errno::EIO,
        })
    }

    /// Send a command and wait for the answer.
    fn ask(&self, command: Command<'_>) -> FsResult<Vec<u8>> {
        self.queue.ask(command, DISPLAY_RESERVE).map_err(|_| {
            if self.queue.is_dead() {
                Errno::EIO
            } else {
                Errno::EINVAL
            }
        })
    }

    /// Wait until the GPU is done with something. Returns whether it is.
    fn wait(&self, done: impl Fn() -> bool, deadline: u64) -> FsResult<bool> {
        wait_io(|| {
            self.queue.drain();
            if done() {
                return ControlFlow::Break(Ok(true));
            }
            if self.queue.is_dead() {
                return ControlFlow::Break(Err(Errno::EIO));
            }
            let now = crate::time::now_ns();
            if now >= deadline {
                return ControlFlow::Break(Ok(false));
            }
            if signal_pending() {
                return ControlFlow::Break(Err(Errno::EINTR));
            }
            ControlFlow::Continue(Some(deadline.min(now.saturating_add(TICK_NS))))
        })
    }

    fn caps(&self, id: u32, version: u32) -> FsResult<Arc<[u8]>> {
        let capset = self
            .capsets
            .iter()
            .find(|capset| capset.id == id && version <= capset.version)
            .ok_or(Errno::EINVAL)?;
        if let Some(caps) = self.caps.lock().get(&(id, version)) {
            return Ok(caps.clone());
        }
        let caps: Arc<[u8]> = capset
            .fetch(&self.queue, version)
            .map_err(|_| Errno::EIO)?
            .into();
        self.caps.lock().insert((id, version), caps.clone());
        Ok(caps)
    }

    /// Copy bytes to memory that the host can read.
    fn bulk(&self, bytes: &[u8]) -> FsResult<Vec<DmaBuffer>> {
        let mut pieces =
            alloc_pieces(self.queue.transport, bytes.len(), 16 * 1024).ok_or(Errno::ENOMEM)?;
        let mut left = bytes;
        for piece in &mut pieces {
            let (now, later) = left.split_at(left.len().min(piece.len()));
            piece.as_mut_slice()[..now.len()].copy_from_slice(now);
            left = later;
        }
        Ok(pieces)
    }

    /// Memory for a buffer, as part of [`MAX_MEMORY`] until the host forgets it.
    fn allocate(&self, bytes: u64) -> FsResult<Vec<DmaBuffer>> {
        self.memory
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|&used| used <= MAX_MEMORY)
            })
            .map_err(|_| Errno::ENOMEM)?;
        alloc_pieces(self.queue.transport, bytes as usize, 0)
            .filter(|pages| pages.len() <= MAX_PIECES)
            .ok_or_else(|| {
                self.memory.fetch_sub(bytes, Ordering::Relaxed);
                Errno::ENOMEM
            })
    }

    /// A part of the window for host memory.
    fn take_part(&self, host: &HostMemory, length: u64) -> FsResult<Part> {
        let deadline = crate::time::now_ns().saturating_add(1_000_000_000);
        loop {
            if let Some(part) = host.take(length) {
                return Ok(part);
            }
            // Closed buffers may still have theirs, until the host answers.
            self.bury();
            if !host.is_returning() || self.queue.is_dead() || crate::time::now_ns() >= deadline {
                return host.take(length).ok_or(Errno::ENOMEM);
            }
            let tick = crate::time::now_ns().saturating_add(TICK_NS);
            wait_io(|| {
                self.queue.drain();
                if host.has_answers() || crate::time::now_ns() >= tick {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(Some(tick))
                }
            });
            host.reclaim();
        }
    }

    fn bury_later(&self, dead: Dead) {
        if let (Dead::Buffer(.., Some(_)), Some(host)) = (&dead, &self.host) {
            host.retire();
        }
        self.dead.lock().push(dead);
        wake_io();
    }

    /// Ask the host to stop showing its memory. Returns whether it got the command.
    fn hide(&self, dead: &mut Dead) -> bool {
        if let (Dead::Buffer(name, _, place), Some(host)) = (dead, &self.host)
            && let Some(part) = *place
        {
            let data = [*name, 0];
            let answer = Arc::new(Answer::new(false));
            let mut command = Command::new(RESOURCE_UNMAP_BLOB, 0, &data);
            command.answer = Some(answer.clone());
            if self.queue.submit(command).is_err() {
                return false;
            }
            host.leave(answer, part);
            *place = None;
        }
        true
    }

    /// Tell the host about everything that is gone. Returns whether it worked.
    fn bury(&self) -> bool {
        loop {
            let mut dead = {
                let mut dead = self.dead.lock();
                match dead.iter().rposition(Dead::is_ready) {
                    Some(index) => dead.remove(index),
                    None => return dead.is_empty(),
                }
            };
            if let Some(reset) = self.queue.was_reset() {
                if !reset {
                    // The host may still use the memory.
                    core::mem::forget(dead);
                }
                continue;
            }
            if !self.hide(&mut dead) {
                self.dead.lock().push(dead);
                return false;
            }
            let (resource, context);
            let mut command = match &mut dead {
                Dead::Context(name, ..) => {
                    context = *name;
                    Command::new(CTX_DESTROY, context, &[])
                }
                Dead::Buffer(name, pages, _) => {
                    resource = [*name, 0];
                    let mut command = Command::new(RESOURCE_UNREF, 0, &resource);
                    command.retired = core::mem::take(pages);
                    command
                }
            };
            let bytes: usize = command.retired.iter().map(DmaBuffer::len).sum();
            match self.queue.send(&mut command, DISPLAY_RESERVE) {
                Ok(_) => {
                    self.memory.fetch_sub(bytes as u64, Ordering::Relaxed);
                    match dead {
                        Dead::Context(name, rings, _) => {
                            for ring in rings {
                                ring.give_up();
                            }
                            syncobj::notify();
                            self.contexts.lock().used.remove(&name)
                        }
                        Dead::Buffer(name, ..) => self.resources.lock().used.remove(&name),
                    };
                }
                Err(error) => {
                    if let Dead::Buffer(_, pages, _) = &mut dead {
                        *pages = core::mem::take(&mut command.retired);
                    }
                    self.dead.lock().push(dead);
                    if error == SendError::Memory {
                        return false;
                    }
                    self.queue.shut_down();
                }
            }
        }
    }
}

impl FenceSource for Device {
    fn progress(&self) -> &Arc<Progress> {
        &self.progress
    }

    fn refresh(&self) -> (Fence, bool) {
        self.queue.drain();
        let news = (fence(self.queue.completed()), self.queue.is_dead());
        self.progress.publish(news.0, news.1);
        news
    }

    fn interrupts(&self) -> u32 {
        (self.queue.completed() as u32)
            .wrapping_add(self.queue.rings_done())
            .wrapping_add(self.queue.is_dead().into())
    }
}

impl RenderNode for Device {
    fn driver(&self) -> &'static str {
        "virtio_gpu"
    }

    fn address(&self) -> Address {
        self.address
    }

    fn open(&self, stat: Stat) -> FsResult<Arc<dyn Inode>> {
        if self.queue.is_dead() {
            return Err(Errno::EIO);
        }
        let device = DEVICES
            .lock()
            .iter()
            .find(|device| core::ptr::eq(Arc::as_ptr(device), self))
            .cloned()
            .ok_or(Errno::ENODEV)?;
        Ok(Arc::new(Client {
            syncobjs: SyncObjects::new(device.clone()),
            device,
            stat,
            context: SleepMutex::new(None),
            buffers: SpinMutex::new(Handles::default()),
            hosted: Arc::new(AtomicU64::new(0)),
            hidden: Arc::new(AtomicU64::new(0)),
        }))
    }
}

/// What a client asked for when it created a buffer.
#[derive(Clone, Copy, Default)]
struct Shape {
    target: u32,
    format: u32,
    bind: u32,
    width: u32,
    height: u32,
}

/// A buffer in memory of the host.
struct Blob {
    /// Where programs can map it.
    place: Option<(Part, Cache)>,
    /// Whether the host can show it, or give it to others.
    shareable: bool,
    _share: Share,
}

pub(super) struct Buffer {
    device: Arc<Device>,
    pub(super) resource: u32,
    size: u64,
    shape: Shape,
    pages: Vec<DmaBuffer>,
    blob: Option<Blob>,
    created: Arc<Answer>,
    /// The newest command that uses it.
    last: AtomicU64,
    /// Work on rings that uses it.
    on_rings: SpinMutex<Fences>,
}

impl Buffer {
    fn used_by(&self, fence: u64) {
        self.last.fetch_max(fence, Ordering::SeqCst);
    }

    pub(super) fn last(&self) -> u64 {
        self.last.load(Ordering::SeqCst)
    }

    /// Like [`Self::used_by`], for any work.
    fn used_by_all(&self, work: &Fences) {
        if let Some(fence) = work.on(&self.device.progress) {
            self.used_by(fence.gfx);
        } else {
            let mut known = self.on_rings.lock();
            *known = core::mem::take(&mut *known).and(work);
        }
    }

    /// Everything that uses it.
    fn work(&self) -> Fences {
        Fences::of(&self.device.progress, fence(self.last())).and(&self.on_rings.lock())
    }

    fn is_done(&self) -> bool {
        self.device.queue.completed() >= self.last() && self.on_rings.lock().is_done()
    }

    pub(super) fn is_idle(&self) -> bool {
        self.is_done() || self.device.queue.is_dead()
    }

    fn mapping(self: &Arc<Self>, offset: u64, length: u64) -> FsResult<DeviceMapping> {
        let length = length.checked_next_multiple_of(PAGE).ok_or(Errno::EINVAL)?;
        if length == 0
            || !offset.is_multiple_of(PAGE)
            || offset.checked_add(length).is_none_or(|end| end > self.size)
        {
            return Err(Errno::EINVAL);
        }
        if let Some(blob) = &self.blob {
            let (part, cache) = blob.place.ok_or(Errno::EINVAL)?;
            let host = self.device.host.as_ref().ok_or(Errno::EINVAL)?;
            return Ok(host.mapping(part, cache, offset, self.clone()));
        }
        let pages = (length / PAGE) as usize;
        let mut frames = Vec::new();
        frames.try_reserve_exact(pages).map_err(|_| Errno::ENOMEM)?;
        frames.extend(
            self.pages
                .iter()
                .flat_map(|piece| {
                    let base = piece.physical_address().0;
                    (0..piece.len() as u64 / PAGE).map(move |page| base + page * PAGE)
                })
                .skip((offset / PAGE) as usize)
                .take(pages),
        );
        Ok(DeviceMapping {
            physical: frames[0],
            frames: Some(frames),
            write_combining: false,
            uncacheable: false,
            dontfork: true,
            owner: Some(self.clone()),
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let pages = core::mem::take(&mut self.pages);
        let place = self.blob.as_ref().and_then(|blob| blob.place);
        let part = place.map(|(part, _)| part);
        self.device
            .bury_later(Dead::Buffer(self.resource, pages, part));
    }
}

/// The buffers of a client. As on Linux, it gets low handles, and closed ones
/// come back.
#[derive(Default)]
struct Handles {
    buffers: Vec<Option<Arc<Buffer>>>,
    free: Vec<u32>,
}

impl Handles {
    fn get(&self, handle: u32) -> FsResult<Arc<Buffer>> {
        let index = (handle as usize).checked_sub(1).ok_or(Errno::ENOENT)?;
        self.buffers
            .get(index)
            .and_then(|buffer| buffer.clone())
            .ok_or(Errno::ENOENT)
    }

    fn find(&self, buffer: &Arc<Buffer>) -> Option<u32> {
        self.buffers
            .iter()
            .position(|known| {
                known
                    .as_ref()
                    .is_some_and(|known| Arc::ptr_eq(known, buffer))
            })
            .map(|index| index as u32 + 1)
    }

    fn add(&mut self, buffer: Arc<Buffer>) -> FsResult<u32> {
        if let Some(handle) = self.free.pop() {
            self.buffers[handle as usize - 1] = Some(buffer);
            return Ok(handle);
        }
        if self.buffers.len() >= MAX_BUFFERS {
            return Err(Errno::ENOMEM);
        }
        self.buffers.push(Some(buffer));
        Ok(self.buffers.len() as u32)
    }

    fn close(&mut self, handle: u32) -> Option<Arc<Buffer>> {
        let index = (handle as usize).checked_sub(1)?;
        let buffer = self.buffers.get_mut(index)?.take()?;
        self.free.push(handle);
        Some(buffer)
    }
}

struct Context {
    name: u32,
    /// How many rings it may use, and those it did.
    rings: u32,
    used: BTreeMap<u32, Arc<Ring>>,
}

/// An open file of the render node.
struct Client {
    device: Arc<Device>,
    stat: Stat,
    /// The context on the host. Programs that only look around need none.
    context: SleepMutex<Option<Context>>,
    buffers: SpinMutex<Handles>,
    /// How much memory of the host it has, in the window and outside of it.
    hosted: Arc<AtomicU64>,
    hidden: Arc<AtomicU64>,
    syncobjs: SyncObjects,
}

impl Drop for Client {
    fn drop(&mut self) {
        if let Some(context) = self.context.get_mut().take() {
            let rings = context.used.into_values().collect();
            let deadline = crate::time::now_ns().saturating_add(LINGER_NS);
            self.device
                .bury_later(Dead::Context(context.name, rings, deadline));
        }
    }
}

impl Client {
    fn context(&self) -> FsResult<u32> {
        let mut context = self.context.lock();
        if let Some(context) = &*context {
            return Ok(context.name);
        }
        let name = self.create_context(0)?;
        *context = Some(Context {
            name,
            rings: 0,
            used: BTreeMap::new(),
        });
        Ok(name)
    }

    fn ring(&self, index: u32) -> FsResult<Arc<Ring>> {
        let mut context = self.context.lock();
        let context = context
            .as_mut()
            .filter(|context| index < context.rings)
            .ok_or(Errno::EINVAL)?;
        let ring = context.used.entry(index);
        Ok(ring.or_insert_with(|| Ring::new(index as u8)).clone())
    }

    /// `kind` is a capability set, or zero for the one of OpenGL.
    fn create_context(&self, kind: u32) -> FsResult<u32> {
        let name = self.device.contexts.lock().take();
        let mut data = [0; 18];
        data[0] = 5;
        data[1] = kind;
        data[2] = u32::from_le_bytes(*b"saeo");
        data[3] = u32::from_le_bytes(*b"s\0\0\0");
        let command = Command::new(CTX_CREATE, name, &data);
        let created = if kind == 0 {
            self.device.submit(command).map(|_| ())
        } else {
            self.device.ask(command).map(|_| ())
        };
        if let Err(error) = created {
            self.device.contexts.lock().used.remove(&name);
            return Err(error);
        }
        Ok(name)
    }

    fn ioctl_context_init(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_context_init: num_params@0, pad@4, pointer@8
        // struct drm_virtgpu_context_set_param: param@0, value@8
        let request = drm::read::<16>(io, arg)?;
        let count = read_u32(&request, 0) as usize;
        let mut params = [[0u8; 16]; 3];
        if self.device.host.is_none() || count > params.len() || read_u32(&request, 4) != 0 {
            return Err(Errno::EINVAL);
        }
        let params = &mut params[..count];
        io.read_user(read_u64(&request, 8), params.as_flattened_mut())?;
        let (mut kind, mut rings) = (None, None);
        for param in params {
            let value = read_u64(param, 8);
            let (slot, valid) = match read_u64(param, 0) {
                CONTEXT_PARAM_CAPSET_ID => {
                    let mut known = self.device.capsets.iter();
                    (&mut kind, known.any(|capset| u64::from(capset.id) == value))
                }
                CONTEXT_PARAM_NUM_RINGS => (&mut rings, value <= MAX_RINGS),
                // Fences of these rings would become events of the file.
                CONTEXT_PARAM_POLL_RINGS_MASK if value == 0 => continue,
                _ => return Err(Errno::EINVAL),
            };
            if !valid || slot.replace(value as u32).is_some() {
                return Err(Errno::EINVAL);
            }
        }
        let mut context = self.context.lock();
        if context.is_some() {
            return Err(Errno::EEXIST);
        }
        *context = Some(Context {
            name: self.create_context(kind.unwrap_or(0))?,
            rings: rings.unwrap_or(0),
            used: BTreeMap::new(),
        });
        Ok(())
    }

    fn buffer(&self, handle: u32) -> FsResult<Arc<Buffer>> {
        self.buffers.lock().get(handle)
    }

    fn ioctl_get_cap(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        let value = match read_u64(&drm::read::<16>(io, arg)?, 0) {
            abi::DRM_CAP_PRIME => abi::DRM_PRIME_CAP_IMPORT | abi::DRM_PRIME_CAP_EXPORT,
            abi::DRM_CAP_SYNCOBJ | abi::DRM_CAP_SYNCOBJ_TIMELINE => 1,
            _ => 0,
        };
        io.write_user(arg + 8, &value.to_ne_bytes())
    }

    fn ioctl_getparam(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_getparam: param@0, a pointer to an int@8
        let request = drm::read::<16>(io, arg)?;
        let value = match read_u64(&request, 0) {
            PARAM_3D_FEATURES | PARAM_CAPSET_QUERY_FIX => 1,
            PARAM_RESOURCE_BLOB | PARAM_HOST_VISIBLE | PARAM_CONTEXT_INIT => {
                self.device.host.is_some().into()
            }
            PARAM_CROSS_DEVICE => 0,
            PARAM_SUPPORTED_CAPSETS => self
                .device
                .capsets
                .iter()
                .fold(0, |mask, capset| mask | (1u32 << capset.id)),
            _ => return Err(Errno::EINVAL),
        };
        io.write_user(read_u64(&request, 8), &value.to_ne_bytes())
    }

    fn ioctl_get_caps(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_get_caps: id@0, version@4, pointer@8, size@16
        let request = drm::read::<24>(io, arg)?;
        let caps = self
            .device
            .caps(read_u32(&request, 0), read_u32(&request, 4))?;
        let length = caps.len().min(read_u32(&request, 16) as usize);
        io.write_user(read_u64(&request, 8), &caps[..length])
    }

    fn ioctl_resource_create(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_resource_create: target@0, format@4, bind@8,
        // width@12, height@16, depth@20, array_size@24, last_level@28,
        // nr_samples@32, flags@36, bo_handle@40, res_handle@44, size@48, stride@52
        let request = drm::read::<56>(io, arg)?;
        let size = u64::from(read_u32(&request, 48))
            .max(1)
            .next_multiple_of(PAGE);
        if size > MAX_BUFFER {
            return Err(Errno::ENOMEM);
        }
        let context = self.context()?;
        let device = &self.device;
        let pages = device.allocate(size).or_else(|_| {
            // Closed buffers may still have their memory, until the host answers.
            device.bury();
            let _ = device
                .queue
                .request(GET_DISPLAY_INFO, 0, &[], OK_DISPLAY_INFO);
            device.allocate(size)
        })?;

        let resource = device.resources.lock().take();
        let mut words = [0; 12];
        words[0] = resource;
        for (i, word) in words[1..11].iter_mut().enumerate() {
            *word = read_u32(&request, i * 4);
        }
        let buffer = Arc::new(Buffer {
            device: device.clone(),
            resource,
            size,
            shape: Shape {
                target: words[1],
                format: words[2],
                bind: words[3],
                width: words[4],
                height: words[5],
            },
            pages,
            blob: None,
            created: Arc::new(Answer::new(false)),
            last: AtomicU64::new(0),
            on_rings: SpinMutex::new(Fences::default()),
        });
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(buffer.pages.len() * 16)
            .map_err(|_| Errno::ENOMEM)?;
        for piece in &buffer.pages {
            entries.extend_from_slice(&piece.device_address().0.to_le_bytes());
            entries.extend_from_slice(&(piece.len() as u64).to_le_bytes());
        }
        let entries = device.bulk(&entries)?;

        let mut create = Command::new(RESOURCE_CREATE_3D, 0, &words);
        create.answer = Some(buffer.created.clone());
        device.submit(create)?;
        // Mesa takes a new buffer for a fence if the device has no others: the
        // buffer is busy until the GPU finished everything before it.
        let data = [resource, buffer.pages.len() as u32];
        let mut attach = Command::new(RESOURCE_ATTACH_BACKING, 0, &data);
        attach.bulk = entries;
        attach.fenced = true;
        buffer.used_by(device.submit(attach)?);
        device.submit(Command::new(CTX_ATTACH_RESOURCE, context, &[resource, 0]))?;

        self.add_buffer(buffer, arg + 40, io)
    }

    /// Tell a program the handle of a new buffer, and its name on the host.
    fn add_buffer(&self, buffer: Arc<Buffer>, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        let mut names = [0; 8];
        write_u32(&mut names, 4, buffer.resource);
        let handle = self.buffers.lock().add(buffer)?;
        write_u32(&mut names, 0, handle);
        io.write_user(arg, &names).inspect_err(|_| {
            let _ = self.close(handle);
        })
    }

    fn ioctl_resource_create_blob(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_resource_create_blob: blob_mem@0, blob_flags@4,
        // bo_handle@8, res_handle@12, size@16, pad@24, cmd_size@28, cmd@32, blob_id@40
        let request = drm::read::<48>(io, arg)?;
        let device = &self.device;
        let host = device.host.as_ref().ok_or(Errno::EINVAL)?;
        let (kind, flags) = (read_u32(&request, 0), read_u32(&request, 4));
        // RADV asks for odd sizes too.
        let size = read_u64(&request, 16).checked_next_multiple_of(PAGE);
        let size = size.ok_or(Errno::ENOMEM)?;
        let length = read_u32(&request, 28) as usize;
        if kind != BLOB_MEM_HOST3D
            || flags & !(BLOB_MAPPABLE | BLOB_SHAREABLE) != 0
            || size == 0
            || !length.is_multiple_of(4)
            || length > MAX_COMMANDS
        {
            return Err(Errno::EINVAL);
        }
        // This also keeps offsets of mappings below 4 GiB.
        if size > u64::from(u32::MAX) {
            return Err(Errno::ENOMEM);
        }
        let mappable = flags & BLOB_MAPPABLE != 0;
        let (used, limit) = if mappable {
            (&self.hosted, host.share())
        } else {
            (&self.hidden, MAX_HIDDEN)
        };
        let share = Share::take(used, size, limit).ok_or(Errno::ENOMEM)?;
        let context = self.context()?;
        let bulk = self.commands(read_u64(&request, 32), length, io)?;
        // First, as the host would keep what the commands make if this fails.
        let part = if mappable {
            Some(device.take_part(host, size)?)
        } else {
            None
        };
        if length != 0 {
            // The commands make what the blob stands for. The host runs them
            // before the next request, so they need no fence.
            let data = [length as u32, 0];
            let mut command = Command::new(SUBMIT_3D, context, &data);
            command.bulk = bulk;
            device.submit(command).inspect_err(|_| {
                if let Some(part) = part {
                    host.give(part);
                }
            })?;
        }

        let resource = device.resources.lock().take();
        let id = read_u64(&request, 40);
        let data = [
            resource,
            kind,
            flags,
            0,
            id as u32,
            (id >> 32) as u32,
            size as u32,
            (size >> 32) as u32,
        ];
        let created = device.ask(Command::new(RESOURCE_CREATE_BLOB, context, &data));
        if let Err(error) = created {
            device.resources.lock().used.remove(&resource);
            if let Some(part) = part {
                host.give(part);
            }
            return Err(error);
        }
        let forget = || device.bury_later(Dead::Buffer(resource, Vec::new(), part));
        let data = [resource, 0];
        device
            .submit(Command::new(CTX_ATTACH_RESOURCE, context, &data))
            .inspect_err(|_| forget())?;
        let mut place = None;
        if let Some(part) = part {
            let at = part.start;
            let data = [resource, 0, at as u32, (at >> 32) as u32];
            let mut command = Command::new(RESOURCE_MAP_BLOB, 0, &data);
            command.response = OK_MAP_INFO;
            let answer = device.ask(command).inspect_err(|_| forget())?;
            place = Some((part, Cache::from_host(read_u32(&answer, 0))));
        }
        let buffer = Arc::new(Buffer {
            device: device.clone(),
            resource,
            size,
            shape: Shape::default(),
            pages: Vec::new(),
            blob: Some(Blob {
                place,
                shareable: flags & BLOB_SHAREABLE != 0,
                _share: share,
            }),
            created: Arc::new(Answer::new(false)),
            last: AtomicU64::new(0),
            on_rings: SpinMutex::new(Fences::default()),
        });
        self.add_buffer(buffer, arg + 8, io)
    }

    fn ioctl_resource_info(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_resource_info: bo_handle@0, res_handle@4, size@8, blob@12
        let mut reply = drm::read::<16>(io, arg)?;
        let buffer = self.buffer(read_u32(&reply, 0))?;
        write_u32(&mut reply, 4, buffer.resource);
        write_u32(&mut reply, 8, buffer.size as u32);
        let kind = buffer.blob.as_ref().map_or(0, |_| BLOB_MEM_HOST3D);
        write_u32(&mut reply, 12, kind);
        io.write_user(arg, &reply)
    }

    fn ioctl_map(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_map: offset@0, handle@8, pad@12
        let handle = read_u32(&drm::read::<16>(io, arg)?, 8);
        self.buffer(handle)?;
        // The upper half of an offset is the handle.
        io.write_user(arg, &(u64::from(handle) << 32).to_ne_bytes())
    }

    /// Copy commands to memory that the host can read.
    fn commands(&self, from: u64, length: usize, io: &dyn UserIo) -> FsResult<Vec<DmaBuffer>> {
        if length == 0 {
            return Ok(Vec::new());
        }
        let transport = self.device.queue.transport;
        let mut bulk = alloc_pieces(transport, length, 16 * 1024).ok_or(Errno::ENOMEM)?;
        let mut done = 0;
        for piece in &mut bulk {
            let part = (length - done).min(piece.len());
            let from = from.checked_add(done as u64).ok_or(Errno::EFAULT)?;
            io.read_user(from, &mut piece.as_mut_slice()[..part])?;
            done += part;
        }
        Ok(bulk)
    }

    /// Sync objects of a submission, with their points.
    fn sync_list(
        &self,
        io: &dyn UserIo,
        pointer: u64,
        count: u32,
        stride: u32,
    ) -> FsResult<Vec<(SyncRef, Arc<SyncObj>)>> {
        // struct drm_virtgpu_execbuffer_syncobj: handle@0, flags@4, point@8
        const SIZE: u32 = 16;
        if count == 0 {
            return Ok(Vec::new());
        }
        if count as usize > syncobj::MAX_HANDLES || stride < SIZE {
            return Err(Errno::EINVAL);
        }
        let mut list = Vec::with_capacity(count as usize);
        for i in 0..u64::from(count) {
            let from = pointer.checked_add(i * u64::from(stride));
            let entry = drm::read::<{ SIZE as usize }>(io, from.ok_or(Errno::EFAULT)?)?;
            let at = SyncRef {
                handle: read_u32(&entry, 0),
                flags: read_u32(&entry, 4),
                point: read_u64(&entry, 8),
            };
            let object = self.syncobjs.get(at.handle)?;
            list.push((at, object));
        }
        Ok(list)
    }

    fn ioctl_execbuffer(&self, request: u64, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_execbuffer: flags@0, size@4, command@8,
        // bo_handles@16, num_bo_handles@24, fence_fd@28, ring_idx@32,
        // syncobj_stride@36, num_in_syncobjs@40, num_out_syncobjs@44,
        // in_syncobjs@48, out_syncobjs@56
        let request = drm::read_grown::<64>(io, arg, request, 32)?;
        let length = read_u32(&request, 4) as usize;
        let count = read_u32(&request, 24) as usize;
        let flags = read_u32(&request, 0);
        let on_ring = flags & ON_RING != 0;
        if flags & !(FENCE_IN | FENCE_OUT | ON_RING) != 0
            || (!on_ring && read_u32(&request, 32) != 0)
            || length > MAX_COMMANDS
            || count > MAX_HANDLES
        {
            return Err(Errno::EINVAL);
        }
        let mut handles = alloc::vec![[0u8; 4]; count];
        io.read_user(read_u64(&request, 16), handles.as_flattened_mut())?;
        let buffers = {
            let known = self.buffers.lock();
            handles
                .iter()
                .map(|&handle| known.get(u32::from_ne_bytes(handle)))
                .collect::<FsResult<Vec<_>>>()?
        };
        let ring = if on_ring {
            Some(self.ring(read_u32(&request, 32))?)
        } else {
            None
        };
        let progress = ring
            .as_ref()
            .map_or(&self.device.progress, |ring| &ring.progress);
        let stride = read_u32(&request, 36);
        let list = |count, at| {
            let pointer = read_u64(&request, at);
            self.sync_list(io, pointer, read_u32(&request, count), stride)
        };
        let (before, after) = (list(40, 48)?, list(44, 56)?);
        if before.iter().any(|(at, _)| at.flags & !RESET_AFTER != 0)
            || after.iter().any(|(at, _)| at.flags != 0)
        {
            return Err(Errno::EINVAL);
        }
        let points = before.iter().map(|(at, _)| SyncRef { flags: 0, ..*at });
        let mut first = self
            .syncobjs
            .submitted_fences(&points.collect::<Vec<_>>())?;
        if flags & FENCE_IN != 0 {
            let file = SyncFile::open(io, read_i32(&request, 28)).map_err(|_| Errno::EINVAL)?;
            first = first.and(&file);
        }
        // The host runs work in order, but only within a ring, or else outside of
        // them. It cannot be told to wait for anything else.
        if first.on(progress).is_none() {
            self.device.wait(|| first.is_over(), u64::MAX)?;
        }
        let reset = || {
            for (_, object) in before.iter().filter(|(at, _)| at.flags != 0) {
                object.reset();
            }
        };
        if length == 0 && flags & FENCE_OUT == 0 && after.is_empty() {
            reset();
            return Ok(());
        }
        let context = self.context()?;
        let bulk = self.commands(read_u64(&request, 8), length, io)?;
        let data = [length as u32, 0];
        let mut command = Command::new(SUBMIT_3D, context, &data);
        command.bulk = bulk;
        // Vulkan programs do most of their work without asking for a fence.
        command.fenced =
            ring.is_none() || flags & FENCE_OUT != 0 || count != 0 || !after.is_empty();
        let _turn = match &ring {
            Some(ring) if command.fenced => {
                let turn = ring.turn.lock();
                let room = || self.device.queue.has_room(ring);
                self.device.wait(room, u64::MAX)?;
                Some(turn)
            }
            _ => None,
        };
        command.ring = ring.clone();
        let work = Fences::of(progress, fence(self.device.submit(command)?));
        for buffer in &buffers {
            buffer.used_by_all(&work);
        }
        reset();
        for (at, object) in &after {
            // The worker tells eventfds, for all rings.
            object.set(&self.device.progress, at.point, work.clone());
        }
        if flags & FENCE_OUT != 0 {
            let file = SyncFile::create(work);
            let fd = io.insert_fd(file, true, true)?;
            io.write_user(arg + 28, &fd.to_ne_bytes())?;
        }
        Ok(())
    }

    fn ioctl_transfer(&self, request: u64, arg: u64, io: &dyn UserIo, kind: u32) -> FsResult<()> {
        // struct drm_virtgpu_3d_transfer: bo_handle@0, box@4, level@28, offset@32,
        // stride@36, layer_stride@40
        let request = drm::read_grown::<44>(io, arg, request, 36)?;
        let word = |at| read_u32(&request, at);
        let buffer = self.buffer(word(0))?;
        let data = [
            word(4),
            word(8),
            word(12),
            word(16),
            word(20),
            word(24),
            word(32),
            0,
            buffer.resource,
            word(28),
            word(36),
            word(40),
        ];
        let mut command = Command::new(kind, self.context()?, &data);
        command.fenced = true;
        buffer.used_by(self.device.submit(command)?);
        Ok(())
    }

    fn ioctl_wait(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_virtgpu_3d_wait: handle@0, flags@4
        let request = drm::read::<8>(io, arg)?;
        let buffer = self.buffer(read_u32(&request, 0))?;
        let deadline = if read_u32(&request, 4) & WAIT_NOWAIT != 0 {
            0
        } else {
            crate::time::now_ns().saturating_add(WAIT_NS)
        };
        if self.device.wait(|| buffer.is_done(), deadline)? {
            Ok(())
        } else {
            Err(Errno::EBUSY)
        }
    }

    fn close(&self, handle: u32) -> FsResult<()> {
        let buffer = self.buffers.lock().close(handle).ok_or(Errno::EINVAL)?;
        if let Some(context) = &*self.context.lock() {
            let data = [buffer.resource, 0];
            self.device
                .submit(Command::new(CTX_DETACH_RESOURCE, context.name, &data))?;
        }
        Ok(())
    }

    fn ioctl_prime_to_fd(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        let request = drm::PrimeExport::read(io, arg)?;
        let buffer = self.buffer(request.handle)?;
        request.finish(io, Arc::new(DmaBufFile::new(buffer)))
    }

    fn ioctl_prime_from_fd(&self, arg: u64, io: &dyn UserIo) -> FsResult<()> {
        // struct drm_prime_handle: handle@0, flags@4, fd@8
        let fd = read_i32(&drm::read::<12>(io, arg)?, 8);
        let inode = io.get_fd_inode(u32::try_from(fd).map_err(|_| Errno::EBADF)?)?;
        let buffer = DmaBufFile::buffer(&inode, &self.device)?;
        // The host names the buffers of each context by themselves.
        let context = self.context()?;
        let (handle, new) = {
            let mut buffers = self.buffers.lock();
            match buffers.find(&buffer) {
                Some(handle) => (handle, false),
                None => (buffers.add(buffer.clone())?, true),
            }
        };
        if new {
            let data = [buffer.resource, 0];
            self.device
                .submit(Command::new(CTX_ATTACH_RESOURCE, context, &data))?;
        }
        io.write_user(arg, &handle.to_ne_bytes())
    }
}

impl Inode for Client {
    fn stat(&self) -> Stat {
        self.stat
    }

    fn ioctl_user(&self, request: u64, arg: u64, io: &dyn UserIo) -> FsResult<Option<u64>> {
        if let Some(result) = self.syncobjs.ioctl(request, arg, io) {
            return result.map(Some);
        }
        let (number, size) = (request as u8, (request >> 16) as usize & 0x3fff);
        let sized = |expected: usize| {
            if size == expected {
                Ok(())
            } else {
                Err(Errno::EINVAL)
            }
        };
        match request {
            abi::DRM_IOCTL_VERSION => {
                drm::version(arg, io, [0, 1, 0], b"virtio_gpu", b"0", b"virtio GPU")
            }
            abi::DRM_IOCTL_GET_CAP => self.ioctl_get_cap(arg, io),
            // This is how libdrm asks for a master, which a render node never is.
            abi::DRM_IOCTL_AUTH_MAGIC => Err(Errno::EACCES),
            abi::DRM_IOCTL_GEM_CLOSE => {
                drm::read::<8>(io, arg).and_then(|request| self.close(read_u32(&request, 0)))
            }
            abi::DRM_IOCTL_PRIME_HANDLE_TO_FD => self.ioctl_prime_to_fd(arg, io),
            abi::DRM_IOCTL_PRIME_FD_TO_HANDLE => self.ioctl_prime_from_fd(arg, io),
            _ if (request >> 8) as u8 != b'd' => Err(Errno::ENOTTY),
            _ => match number {
                VIRTGPU_MAP => sized(16).and_then(|()| self.ioctl_map(arg, io)),
                VIRTGPU_EXECBUFFER => self.ioctl_execbuffer(request, arg, io),
                VIRTGPU_GETPARAM => sized(16).and_then(|()| self.ioctl_getparam(arg, io)),
                VIRTGPU_RESOURCE_CREATE => {
                    sized(56).and_then(|()| self.ioctl_resource_create(arg, io))
                }
                VIRTGPU_RESOURCE_INFO => sized(16).and_then(|()| self.ioctl_resource_info(arg, io)),
                VIRTGPU_TRANSFER_FROM_HOST => {
                    self.ioctl_transfer(request, arg, io, TRANSFER_FROM_HOST_3D)
                }
                VIRTGPU_TRANSFER_TO_HOST => {
                    self.ioctl_transfer(request, arg, io, TRANSFER_TO_HOST_3D)
                }
                VIRTGPU_WAIT => sized(8).and_then(|()| self.ioctl_wait(arg, io)),
                VIRTGPU_RESOURCE_CREATE_BLOB => {
                    sized(48).and_then(|()| self.ioctl_resource_create_blob(arg, io))
                }
                VIRTGPU_CONTEXT_INIT => sized(16).and_then(|()| self.ioctl_context_init(arg, io)),
                VIRTGPU_GET_CAPS => sized(24).and_then(|()| self.ioctl_get_caps(arg, io)),
                _ => Err(Errno::ENOTTY),
            },
        }
        .map(|()| Some(0))
    }

    fn mmap(&self, offset: u64, length: u64) -> FsResult<DeviceMapping> {
        let buffer = self
            .buffer((offset >> 32) as u32)
            .map_err(|_| Errno::EINVAL)?;
        buffer.mapping(offset & 0xffff_ffff, length)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A buffer that other clients and the display can open.
struct DmaBufFile {
    buffer: Arc<Buffer>,
}

impl DmaBufFile {
    fn new(buffer: Arc<Buffer>) -> Self {
        Self { buffer }
    }

    fn buffer(inode: &Arc<dyn Inode>, device: &Arc<Device>) -> FsResult<Arc<Buffer>> {
        inode
            .as_any()
            .downcast_ref::<Self>()
            .filter(|file| Arc::ptr_eq(&file.buffer.device, device))
            .map(|file| file.buffer.clone())
            .ok_or(Errno::EINVAL)
    }
}

impl Inode for DmaBufFile {
    fn stat(&self) -> Stat {
        Stat {
            ino: self.buffer.resource.into(),
            fs_id: 0x646d_6162,
            kind: InodeKind::File,
            size: self.buffer.size,
            nlink: 1,
            mtime_ns: 0,
            rdev: 0,
            permissions: Permissions::new(0, 0, 0o600),
        }
    }

    fn seekable(&self) -> bool {
        true
    }

    fn poll_events(&self) -> i16 {
        if self.buffer.is_idle() {
            POLLIN | POLLOUT
        } else {
            0
        }
    }

    fn ioctl_user(&self, request: u64, arg: u64, io: &dyn UserIo) -> FsResult<Option<u64>> {
        match request {
            abi::DMA_BUF_IOCTL_SYNC => {
                let flags = read_u64(&drm::read::<8>(io, arg)?, 0);
                if flags & !(abi::DMA_BUF_SYNC_RW as u64 | abi::DMA_BUF_SYNC_END) != 0 {
                    return Err(Errno::EINVAL);
                }
                if flags & abi::DMA_BUF_SYNC_END == 0 {
                    let deadline = crate::time::now_ns().saturating_add(WAIT_NS);
                    let done = || self.buffer.is_done();
                    if !self.buffer.device.wait(done, deadline)? {
                        return Err(Errno::EBUSY);
                    }
                }
                Ok(Some(0))
            }
            abi::DMA_BUF_SET_NAME_A | abi::DMA_BUF_SET_NAME_B => Ok(Some(0)),
            abi::DMA_BUF_IOCTL_EXPORT_SYNC_FILE => {
                syncobj::export_sync_file(|| self.buffer.work(), arg, io).map(Some)
            }
            abi::DMA_BUF_IOCTL_IMPORT_SYNC_FILE => {
                let work = syncobj::import_sync_file(arg, io)?;
                self.buffer.used_by_all(&work);
                Ok(Some(0))
            }
            _ => Err(Errno::ENOTTY),
        }
    }

    fn mmap(&self, offset: u64, length: u64) -> FsResult<DeviceMapping> {
        self.buffer.mapping(offset, length)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The buffer behind a file if the host can show it like this, and whether it is
/// a blob.
pub(super) fn open_for_scanout(
    device: &Arc<Device>,
    inode: &Arc<dyn Inode>,
    (width, height): (u32, u32),
    BlobLayout { stride, offset }: BlobLayout,
) -> FsResult<(Arc<Buffer>, bool)> {
    let buffer = DmaBufFile::buffer(inode, device)?;
    if let Some(blob) = &buffer.blob {
        let end = u64::from(offset) + u64::from(stride) * u64::from(height);
        if !blob.shareable
            || stride < width * 4
            || !stride.is_multiple_of(4)
            || !offset.is_multiple_of(4)
            || end > buffer.size
        {
            return Err(Errno::EINVAL);
        }
        return Ok((buffer, true));
    }
    let shape = buffer.shape;
    // The host looks at a texture itself and takes no layout.
    if (stride, offset) != (width * 4, 0)
        || shape.target != TEXTURE_2D
        || !matches!(shape.format, B8G8R8A8_UNORM | B8G8R8X8_UNORM)
        || shape.bind & BIND_SCANOUT == 0
        || (shape.width, shape.height) != (width, height)
        || buffer.created.accepted() == Some(false)
    {
        return Err(Errno::EINVAL);
    }
    Ok((buffer, false))
}

/// One for each adapter.
pub(super) fn start_workers() {
    let count = DEVICES.lock().len();
    for _ in 0..count {
        crate::scheduler::spawn_kernel_task(worker, "virgl");
    }
}

/// Frees what the host is done with, and gives up on a host that hangs.
fn worker() -> ! {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let device = DEVICES.lock()[NEXT.fetch_add(1, Ordering::Relaxed)].clone();
    let queue = device.queue.clone();
    let mut position = None;
    let mut ticks = 0;
    let mut reports = 0u32;
    let mut reported = (Fence::DONE, false);
    loop {
        let rings_done = queue.rings_done();
        let (completed, _) = device.refresh();
        device.progress.report(&mut reported);
        queue.reap();
        let buried = device.bury();
        if let Some(host) = &device.host {
            host.reclaim();
        }
        if let Some((command, answer)) = queue.take_refused()
            && reports < 20
        {
            reports += 1;
            crate::kwarn!("virgl: the host refused command {command:#x}: {answer:#x}");
        }
        let now = queue.position();
        ticks = if now.is_some() && now == position {
            ticks + 1
        } else {
            0
        };
        position = now;
        if ticks >= super::queue::HANG_TICKS && !queue.is_dead() {
            crate::kerror!("virgl: the host does not answer, giving up on the GPU");
            queue.shut_down();
        }
        if queue.is_dead() && queue.was_reset().is_none() {
            crate::kerror!(
                "virgl: {}",
                queue.broken().unwrap_or("the host does not answer")
            );
            queue.shut_down();
        }
        let tick = crate::time::now_ns().saturating_add(TICK_NS);
        let wait = now.is_some() || !buried;
        wait_io(|| {
            let work = (buried && !device.dead.lock().is_empty())
                || (now.is_none() && queue.position().is_some())
                || queue.has_garbage()
                || device.host.as_ref().is_some_and(HostMemory::has_answers)
                || queue.completed() != completed.gfx
                || queue.rings_done() != rings_done;
            if work || (wait && crate::time::now_ns() >= tick) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(wait.then_some(tick))
            }
        });
    }
}
