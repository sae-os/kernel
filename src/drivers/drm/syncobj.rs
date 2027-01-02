//! Fences outside of a client: DRM sync objects and sync files, and how finished
//! jobs reach `poll` and eventfds.

use super::abi;
use super::sync::{self, Fence, Work};
use crate::fs::credentials::Permissions;
use crate::fs::event_fds::EventFdInode;
use crate::fs::inode::UserIo;
use crate::fs::readiness::POLLIN;
use crate::fs::{Errno, FsResult, Inode, InodeKind, Stat};
use crate::sync::SpinMutex;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::ops::ControlFlow;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// What a sync object holds.
pub(crate) type Payload = sync::Payload<Fences>;

const MAX_EVENTS: usize = 4096;
/// The most sync objects that one request can name.
pub(crate) const MAX_HANDLES: usize = 1024;
const MAX_WAIT_NS: u64 = 5_000_000_000;

/// A GPU whose jobs fences stand for.
pub(crate) trait FenceSource: Send + Sync {
    fn progress(&self) -> &Arc<Progress>;
    /// Ask the GPU what it finished, and whether it is dead. This also updates
    /// fences that do not count as its own progress.
    fn refresh(&self) -> (Fence, bool);
    /// Changes whenever a job may have finished.
    fn interrupts(&self) -> u32;
}

/// Signals from the CPU. They raise no interrupt, so waiters watch these too.
static SOFT_SIGNALS: AtomicU32 = AtomicU32::new(0);

/// Wake up everyone who waits for a fence.
pub(crate) fn notify() {
    SOFT_SIGNALS.fetch_add(1, Ordering::SeqCst);
    crate::scheduler::wake_io();
}

/// Snapshot before checking a wait condition, then pass to [`wait_for_event`].
pub(crate) fn event_count(interrupts: u32) -> u32 {
    interrupts.wrapping_add(SOFT_SIGNALS.load(Ordering::Acquire))
}

/// Returns whether to check again, or `false` after the deadline.
pub(crate) fn wait_for_event(
    interrupts: impl Fn() -> u32,
    seen: u32,
    deadline_ns: Option<u64>,
) -> FsResult<bool> {
    // Check again after a while, in case an interrupt got lost.
    let tick = crate::time::now_ns().saturating_add(1_000_000);
    crate::scheduler::wait_io(|| {
        if event_count(interrupts()) != seen {
            return ControlFlow::Break(Ok(true));
        }
        if crate::scheduler::signal_pending() {
            return ControlFlow::Break(Err(Errno::EINTR));
        }
        let now = crate::time::now_ns();
        if deadline_ns.is_some_and(|deadline| now >= deadline) {
            return ControlFlow::Break(Ok(false));
        }
        if now >= tick {
            return ControlFlow::Break(Ok(true));
        }
        ControlFlow::Continue(Some(
            deadline_ns.map_or(tick, |deadline| deadline.min(tick)),
        ))
    })
}

/// Threads that wait for a job to be submitted.
static SUBMIT_WAITERS: AtomicU32 = AtomicU32::new(0);

/// Finished work, readable without the locks of the driver.
pub(crate) struct Progress {
    driver: &'static str,
    gfx: AtomicU64,
    sdma: AtomicU64,
    dead: AtomicBool,
    /// Whether `poll` saw unfinished work since the worker last looked.
    polled: AtomicBool,
    events: SpinMutex<Vec<(Fences, Arc<dyn Inode>)>>,
}

impl Progress {
    pub(crate) fn new(driver: &'static str) -> Arc<Self> {
        Arc::new(Self {
            driver,
            gfx: AtomicU64::new(0),
            sdma: AtomicU64::new(0),
            dead: AtomicBool::new(false),
            polled: AtomicBool::new(false),
            events: SpinMutex::new(Vec::new()),
        })
    }

    pub(crate) fn publish(&self, completed: Fence, dead: bool) {
        self.gfx.fetch_max(completed.gfx, Ordering::SeqCst);
        self.sdma.fetch_max(completed.sdma, Ordering::SeqCst);
        self.dead.fetch_or(dead, Ordering::SeqCst);
    }

    fn completed(&self) -> Fence {
        Fence {
            gfx: self.gfx.load(Ordering::SeqCst),
            sdma: self.sdma.load(Ordering::SeqCst),
        }
    }

    fn is_dead(&self) -> bool {
        self.dead.load(Ordering::SeqCst)
    }

    /// For `poll`. A dead GPU ends all waits.
    pub(crate) fn poll(&self, fence: Fence) -> bool {
        let ready = || fence.is_done(self.completed()) || self.is_dead();
        ready() || {
            self.polled.store(true, Ordering::SeqCst);
            ready()
        }
    }

    /// Tell eventfds and `poll` about news, from the worker of the driver.
    /// `reported` is what it told them before.
    pub(crate) fn report(&self, reported: &mut (Fence, bool)) {
        self.fire_events();
        let news = (self.completed(), self.is_dead());
        if news != *reported {
            *reported = news;
            if news.1 {
                notify();
            } else if self.polled.swap(false, Ordering::SeqCst) {
                crate::scheduler::wake_io();
            }
        }
    }

    fn fire_events(&self) {
        let dead = self.is_dead();
        let mut ready = Vec::new();
        self.events.lock().retain(|(fences, event)| {
            let pending = !dead && !fences.is_over();
            if !pending {
                ready.push(event.clone());
            }
            pending
        });
        for event in ready {
            signal_event(&event);
        }
    }
}

/// Work that may be on several GPU queues, each of which finishes its work in
/// order. An empty list is done.
#[derive(Clone, Default)]
pub(crate) struct Fences(Vec<(Arc<Progress>, Fence)>);

impl Fences {
    pub(crate) fn of(progress: &Arc<Progress>, fence: Fence) -> Self {
        Self(alloc::vec![(progress.clone(), fence)])
    }

    pub(crate) fn is_done(&self) -> bool {
        let mut queues = self.0.iter();
        queues.all(|(progress, fence)| fence.is_done(progress.completed()))
    }

    /// Whether everything is done, or will never be.
    pub(crate) fn is_over(&self) -> bool {
        let mut queues = self.0.iter();
        queues.all(|(progress, fence)| fence.is_done(progress.completed()) || progress.is_dead())
    }

    fn poll(&self) -> bool {
        self.0.iter().all(|(progress, fence)| progress.poll(*fence))
    }

    /// The fence, if all unfinished work is on one queue.
    pub(crate) fn on(&self, progress: &Arc<Progress>) -> Option<Fence> {
        let mut only = Fence::DONE;
        for (queue, fence) in &self.0 {
            if Arc::ptr_eq(queue, progress) {
                only = only.merge(*fence);
            } else if !fence.is_done(queue.completed()) {
                return None;
            }
        }
        Some(only)
    }

    /// For a caller whose GPU has just one queue.
    #[cfg(feature = "amdgpu")]
    pub(crate) fn only(&self, progress: &Arc<Progress>) -> FsResult<Fence> {
        self.on(progress).ok_or(Errno::EINVAL)
    }

    fn driver(&self) -> &'static str {
        self.0.first().map_or("", |(progress, _)| progress.driver)
    }
}

impl PartialEq for Fences {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(&other.0)
                .all(|((a, x), (b, y))| Arc::ptr_eq(a, b) && x == y)
    }
}

impl Work for Fences {
    fn and(mut self, other: &Self) -> Self {
        for (progress, fence) in &other.0 {
            match self
                .0
                .iter_mut()
                .find(|(known, _)| Arc::ptr_eq(known, progress))
            {
                Some((_, known)) => *known = known.merge(*fence),
                None => self.0.push((progress.clone(), *fence)),
            }
        }
        // Finished work would pile up. One entry still tells whose it was.
        let mut removed = 0;
        let count = self.0.len();
        self.0.retain(|(progress, fence)| {
            let keep = removed + 1 == count || !fence.is_done(progress.completed());
            removed += usize::from(!keep);
            keep
        });
        self
    }
}

fn signal_event(event: &Arc<dyn Inode>) {
    // A full counter is readable already.
    let _ = event.write_stream(&1u64.to_ne_bytes(), true);
}

struct EventWait {
    point: u64,
    /// Fire once the point was submitted, not when it is done.
    available: bool,
    event: Arc<dyn Inode>,
}

struct SyncState {
    payload: Payload,
    /// Eventfds of points that were not submitted yet.
    events: Vec<EventWait>,
}

pub(crate) struct SyncObj {
    state: SpinMutex<SyncState>,
}

impl SyncObj {
    pub(crate) fn with(payload: Payload) -> Arc<Self> {
        Arc::new(Self {
            state: SpinMutex::new(SyncState {
                payload,
                events: Vec::new(),
            }),
        })
    }

    fn find(&self, point: u64) -> Option<Fences> {
        self.state.lock().payload.find(point)
    }

    /// Set a point, or with zero the whole object.
    pub(crate) fn set(&self, progress: &Progress, point: u64, fences: Fences) {
        let mut ready = Vec::new();
        {
            let mut state = self.state.lock();
            let SyncState { payload, events } = &mut *state;
            payload.set(point, fences, Fences::is_done);
            events.retain(|wait| match payload.find(wait.point) {
                Some(fences) => {
                    let fences = if wait.available {
                        Fences::default()
                    } else {
                        fences
                    };
                    ready.push((fences, wait.event.clone()));
                    false
                }
                None => true,
            });
        }
        let wake = !ready.is_empty() || SUBMIT_WAITERS.load(Ordering::SeqCst) != 0;
        if !ready.is_empty() {
            progress.events.lock().append(&mut ready);
        }
        if wake {
            notify();
        }
    }

    pub(crate) fn reset(&self) {
        self.state.lock().payload = Payload::Empty;
    }
}

struct SubmitWaiter;

impl SubmitWaiter {
    fn new() -> Self {
        SUBMIT_WAITERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for SubmitWaiter {
    fn drop(&mut self) {
        SUBMIT_WAITERS.fetch_sub(1, Ordering::SeqCst);
    }
}

fn fence_stat() -> Stat {
    Stat {
        ino: 0,
        fs_id: 0x7379_6e63,
        kind: InodeKind::CharDevice,
        size: 0,
        nlink: 0,
        mtime_ns: 0,
        rdev: 0,
        permissions: Permissions::new(0, 0, 0o600),
    }
}

/// A sync object that another client can open.
pub(crate) struct SyncObjFile {
    pub progress: Arc<Progress>,
    pub object: Arc<SyncObj>,
}

impl Inode for SyncObjFile {
    fn stat(&self) -> Stat {
        fence_stat()
    }

    fn label(&self) -> alloc::string::String {
        "anon_inode:syncobj_file".into()
    }

    fn passable(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Linux's `sync_file`: fences that never change.
pub(crate) struct SyncFile {
    fences: Fences,
    /// When they were first seen done.
    done_ns: AtomicU64,
}

impl SyncFile {
    pub(crate) fn create(fences: Fences) -> Arc<dyn Inode> {
        Arc::new(Self {
            fences,
            done_ns: AtomicU64::new(0),
        })
    }

    /// The fences behind a file descriptor.
    pub(crate) fn open(io: &dyn UserIo, fd: i32) -> FsResult<Fences> {
        let inode = io.get_fd_inode(u32::try_from(fd).map_err(|_| Errno::EBADF)?)?;
        let file = inode.as_any().downcast_ref::<Self>().ok_or(Errno::EINVAL)?;
        Ok(file.fences.clone())
    }

    fn poll(&self) -> bool {
        let ready = self.fences.poll();
        if ready {
            let _ = self.done_ns.compare_exchange(
                0,
                crate::time::now_ns(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        ready
    }

    fn ioctl_merge(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct sync_merge_data: name[32], fd2@32, fence@36, flags@40, pad@44
        let mut buf = [0u8; 48];
        io.read_user(arg, &mut buf)?;
        if abi::read_u64(&buf, 40) != 0 {
            return Err(Errno::EINVAL);
        }
        let other = Self::open(io, abi::read_i32(&buf, 32))?;
        let merged = Self::create(self.fences.clone().and(&other));
        let fd = io.insert_fd(merged, true, true)?;
        io.write_user(arg + 36, &fd.to_ne_bytes())?;
        Ok(0)
    }

    fn ioctl_info(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct sync_file_info: name[32], status@32, flags@36, num_fences@40,
        // pad@44, sync_fence_info@48
        let mut buf = [0u8; 56];
        io.read_user(arg, &mut buf)?;
        if abi::read_u32(&buf, 36) != 0 || abi::read_u32(&buf, 44) != 0 {
            return Err(Errno::EINVAL);
        }
        let status = |over: bool, done: bool| match (over, done) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => -Errno::EIO.code(),
        };
        let all = status(self.poll(), self.fences.is_done());
        let count = self.fences.0.len();
        let room = abi::read_u32(&buf, 40) as usize;
        if room != 0 {
            if room < count {
                return Err(Errno::EINVAL);
            }
            // struct sync_fence_info: obj_name[32], driver_name[32],
            // status@64, flags@68, timestamp_ns@72
            let mut infos = alloc::vec![[0u8; 80]; count];
            for (info, (progress, fence)) in infos.iter_mut().zip(&self.fences.0) {
                let name = progress.driver.as_bytes();
                info[..name.len()].copy_from_slice(name);
                info[32..32 + name.len()].copy_from_slice(name);
                let done = fence.is_done(progress.completed());
                let one = status(done || progress.is_dead(), done);
                abi::write_i32(info, 64, one);
                if one != 0 {
                    abi::write_u64(info, 72, self.done_ns.load(Ordering::Relaxed));
                }
            }
            io.write_user(abi::read_u64(&buf, 48), infos.as_flattened())?;
        }
        let name = self.fences.driver().as_bytes();
        buf[..32].fill(0);
        buf[..name.len()].copy_from_slice(name);
        abi::write_i32(&mut buf, 32, all);
        abi::write_u32(&mut buf, 40, count as u32);
        io.write_user(arg, &buf)?;
        Ok(0)
    }
}

impl Inode for SyncFile {
    fn stat(&self) -> Stat {
        fence_stat()
    }

    fn label(&self) -> alloc::string::String {
        "anon_inode:sync_file".into()
    }

    fn passable(&self) -> bool {
        true
    }

    fn poll_events(&self) -> i16 {
        if self.poll() { POLLIN } else { 0 }
    }

    fn ioctl_user(&self, request: u64, arg: u64, io: &dyn UserIo) -> FsResult<Option<u64>> {
        match request {
            abi::SYNC_IOC_MERGE => self.ioctl_merge(arg, io),
            abi::SYNC_IOC_FILE_INFO => self.ioctl_info(arg, io),
            _ => Err(Errno::ENOTTY),
        }
        .map(Some)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Turn the jobs that use a buffer into a sync file.
pub(crate) fn export_sync_file(
    fences: impl FnOnce() -> Fences,
    arg: u64,
    io: &dyn UserIo,
) -> FsResult<u64> {
    // struct dma_buf_export_sync_file: flags@0, fd@4
    let flags = abi::read_u32(&super::read::<8>(io, arg)?, 0);
    if flags == 0 || flags & !abi::DMA_BUF_SYNC_RW != 0 {
        return Err(Errno::EINVAL);
    }
    // Every job may write, so readers wait for all of them too.
    let fd = io.insert_fd(SyncFile::create(fences()), true, true)?;
    io.write_user(arg + 4, &fd.to_ne_bytes())?;
    Ok(0)
}

/// The fences that a buffer gets from a sync file.
pub(crate) fn import_sync_file(arg: u64, io: &dyn UserIo) -> FsResult<Fences> {
    // struct dma_buf_import_sync_file: flags@0, fd@4
    let request = super::read::<8>(io, arg)?;
    let flags = abi::read_u32(&request, 0);
    if flags == 0 || flags & !abi::DMA_BUF_SYNC_RW != 0 {
        return Err(Errno::EINVAL);
    }
    SyncFile::open(io, abi::read_i32(&request, 4))
}

/// A sync object, a point (or zero), and `DRM_SYNCOBJ_WAIT_FLAGS_*`.
#[derive(Clone, Copy)]
pub(crate) struct SyncRef {
    pub handle: u32,
    pub point: u64,
    pub flags: u32,
}

/// The sync objects of a client.
pub(crate) struct SyncObjects {
    gpu: Arc<dyn FenceSource>,
    objects: SpinMutex<BTreeMap<u32, Arc<SyncObj>>>,
    next: AtomicU32,
}

impl SyncObjects {
    pub(crate) fn new(gpu: Arc<dyn FenceSource>) -> Self {
        Self {
            gpu,
            objects: SpinMutex::new(BTreeMap::new()),
            next: AtomicU32::new(1),
        }
    }

    pub(crate) fn get(&self, handle: u32) -> FsResult<Arc<SyncObj>> {
        let objects = self.objects.lock();
        objects.get(&handle).cloned().ok_or(Errno::ENOENT)
    }

    pub(crate) fn add(&self, object: Arc<SyncObj>) -> u32 {
        let mut objects = self.objects.lock();
        loop {
            let handle = self.next.fetch_add(1, Ordering::Relaxed);
            if handle != 0 && !objects.contains_key(&handle) {
                objects.insert(handle, object);
                return handle;
            }
        }
    }

    /// A signal from the CPU.
    fn done(&self) -> Fences {
        Fences::of(self.gpu.progress(), Fence::DONE)
    }

    /// Returns whether the GPU is dead.
    fn refresh(&self) -> bool {
        let (completed, dead) = self.gpu.refresh();
        self.gpu.progress().publish(completed, dead);
        dead
    }

    /// Returns `None` if the request is not about sync objects.
    pub(crate) fn ioctl(&self, request: u64, arg: u64, io: &dyn UserIo) -> Option<FsResult<u64>> {
        Some(match request {
            abi::DRM_IOCTL_SYNCOBJ_CREATE => self.create(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_DESTROY => self.destroy(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD => self.to_fd(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE => self.open_fd(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_WAIT | abi::DRM_IOCTL_SYNCOBJ_WAIT_OLD => {
                self.wait(arg, io, false)
            }
            abi::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT | abi::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT_OLD => {
                self.wait(arg, io, true)
            }
            abi::DRM_IOCTL_SYNCOBJ_RESET => self.reset_or_signal(arg, io, false),
            abi::DRM_IOCTL_SYNCOBJ_SIGNAL => self.reset_or_signal(arg, io, true),
            abi::DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL => self.timeline_signal(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_QUERY => self.query(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_TRANSFER => self.transfer(arg, io),
            abi::DRM_IOCTL_SYNCOBJ_EVENTFD => self.eventfd(arg, io),
            _ => return None,
        })
    }

    fn read_array<const N: usize>(
        io: &dyn UserIo,
        pointer: u64,
        count: u32,
    ) -> FsResult<Vec<[u8; N]>> {
        let count = count as usize;
        if count == 0 || count > MAX_HANDLES {
            return Err(Errno::EINVAL);
        }
        let mut raw = alloc::vec![[0u8; N]; count];
        io.read_user(pointer, raw.as_flattened_mut())?;
        Ok(raw)
    }

    fn read_objects(
        &self,
        io: &dyn UserIo,
        pointer: u64,
        count: u32,
    ) -> FsResult<Vec<Arc<SyncObj>>> {
        Self::read_array::<4>(io, pointer, count)?
            .into_iter()
            .map(|handle| self.get(u32::from_ne_bytes(handle)))
            .collect()
    }

    fn read_points(io: &dyn UserIo, pointer: u64, count: u32) -> FsResult<Vec<u64>> {
        let raw = Self::read_array::<8>(io, pointer, count)?;
        Ok(raw.into_iter().map(u64::from_ne_bytes).collect())
    }

    fn create(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let flags = abi::read_u32(&buf, 4);
        if flags & !abi::DRM_SYNCOBJ_CREATE_SIGNALED != 0 {
            return Err(Errno::EINVAL);
        }
        let payload = if flags == 0 {
            Payload::Empty
        } else {
            Payload::Binary(self.done())
        };
        let handle = self.add(SyncObj::with(payload));
        io.write_user(arg, &handle.to_ne_bytes())?;
        Ok(0)
    }

    fn destroy(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let handle = abi::read_u32(&buf, 0);
        let removed = self.objects.lock().remove(&handle);
        removed.map(|_| 0).ok_or(Errno::EINVAL)
    }

    fn to_fd(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_handle: handle@0, flags@4, fd@8, pad@12
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let object = self.get(abi::read_u32(&buf, 0))?;
        let progress = self.gpu.progress().clone();
        let file: Arc<dyn Inode> = match abi::read_u32(&buf, 4) {
            0 => Arc::new(SyncObjFile { progress, object }),
            abi::DRM_SYNCOBJ_FD_SYNC_FILE => SyncFile::create(object.find(0).ok_or(Errno::EINVAL)?),
            _ => return Err(Errno::EINVAL),
        };
        if abi::read_u32(&buf, 12) != 0 {
            return Err(Errno::EINVAL);
        }
        let fd = io.insert_fd(file, true, true)?;
        io.write_user(arg + 8, &fd.to_ne_bytes())?;
        Ok(0)
    }

    fn open_fd(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        if abi::read_u32(&buf, 12) != 0 {
            return Err(Errno::EINVAL);
        }
        let progress = self.gpu.progress();
        let fd = abi::read_i32(&buf, 8);
        match abi::read_u32(&buf, 4) {
            0 => {
                let inode = io.get_fd_inode(u32::try_from(fd).map_err(|_| Errno::EBADF)?)?;
                let file = inode
                    .as_any()
                    .downcast_ref::<SyncObjFile>()
                    .filter(|file| Arc::ptr_eq(&file.progress, progress))
                    .ok_or(Errno::EINVAL)?;
                let handle = self.add(file.object.clone());
                io.write_user(arg, &handle.to_ne_bytes())?;
            }
            // This one replaces what an existing object holds.
            abi::DRM_SYNCOBJ_FD_SYNC_FILE => {
                let fences = SyncFile::open(io, fd)?;
                self.get(abi::read_u32(&buf, 0))?.set(progress, 0, fences);
            }
            _ => return Err(Errno::EINVAL),
        }
        Ok(0)
    }

    fn reset_or_signal(&self, arg: u64, io: &dyn UserIo, signal: bool) -> FsResult<u64> {
        // struct drm_syncobj_array: handles@0, count_handles@8, pad@12
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        if abi::read_u32(&buf, 12) != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, abi::read_u64(&buf, 0), abi::read_u32(&buf, 8))?;
        for object in &objects {
            if signal {
                object.set(self.gpu.progress(), 0, self.done());
            } else {
                object.reset();
            }
        }
        Ok(0)
    }

    fn timeline_signal(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_timeline_array: handles@0, points@8,
        // count_handles@16, flags@20
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let count = abi::read_u32(&buf, 16);
        if abi::read_u32(&buf, 20) != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, abi::read_u64(&buf, 0), count)?;
        let points = match abi::read_u64(&buf, 8) {
            0 => alloc::vec![0; objects.len()],
            pointer => Self::read_points(io, pointer, count)?,
        };
        for (object, point) in objects.iter().zip(points) {
            object.set(self.gpu.progress(), point, self.done());
        }
        Ok(0)
    }

    fn query(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let count = abi::read_u32(&buf, 16);
        let flags = abi::read_u32(&buf, 20);
        if flags & !abi::DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, abi::read_u64(&buf, 0), count)?;
        self.refresh();
        let points: Vec<[u8; 8]> = objects
            .iter()
            .map(|object| {
                let payload = &mut object.state.lock().payload;
                let point = if flags == 0 {
                    payload.signaled(Fences::is_done)
                } else {
                    payload.submitted()
                };
                point.to_ne_bytes()
            })
            .collect();
        io.write_user(abi::read_u64(&buf, 8), points.as_flattened())?;
        Ok(0)
    }

    fn transfer(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_transfer: src_handle@0, dst_handle@4, src_point@8,
        // dst_point@16, flags@24, pad@28
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        if abi::read_u32(&buf, 28) != 0 {
            return Err(Errno::EINVAL);
        }
        let to = self.get(abi::read_u32(&buf, 4))?;
        let from = SyncRef {
            handle: abi::read_u32(&buf, 0),
            point: abi::read_u64(&buf, 8),
            flags: abi::read_u32(&buf, 24),
        };
        let fences = self.submitted_fences(&[from])?;
        to.set(self.gpu.progress(), abi::read_u64(&buf, 16), fences);
        Ok(0)
    }

    fn eventfd(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_eventfd: handle@0, flags@4, point@8, fd@16, pad@20
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let flags = abi::read_u32(&buf, 4);
        if flags & !abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE != 0 || abi::read_u32(&buf, 20) != 0
        {
            return Err(Errno::EINVAL);
        }
        let object = self.get(abi::read_u32(&buf, 0))?;
        let fd = u32::try_from(abi::read_i32(&buf, 16)).map_err(|_| Errno::EBADF)?;
        let event = io.get_fd_inode(fd)?;
        if !event.as_any().is::<EventFdInode>() {
            return Err(Errno::EINVAL);
        }
        let point = abi::read_u64(&buf, 8);
        let available = flags != 0;
        let fences = {
            let mut state = object.state.lock();
            let Some(fences) = state.payload.find(point) else {
                if state.events.len() >= MAX_EVENTS {
                    return Err(Errno::ENOSPC);
                }
                state.events.push(EventWait {
                    point,
                    available,
                    event,
                });
                return Ok(0);
            };
            if available { Fences::default() } else { fences }
        };
        {
            let mut events = self.gpu.progress().events.lock();
            if events.len() >= MAX_EVENTS {
                return Err(Errno::ENOSPC);
            }
            events.push((fences, event));
        }
        notify();
        Ok(0)
    }

    fn wait(&self, arg: u64, io: &dyn UserIo, timeline: bool) -> FsResult<u64> {
        // struct drm_syncobj_wait: handles@0, timeout_nsec@8, count_handles@16,
        // flags@20, first_signaled@24. The timeline variant has points@8, which
        // moves the rest. A deadline hint follows, which nothing here needs.
        let shift = if timeline { 8 } else { 0 };
        let mut buf = [0u8; 40];
        io.read_user(arg, &mut buf[..32 + shift])?;
        let count = abi::read_u32(&buf, 16 + shift);
        let flags = abi::read_u32(&buf, 20 + shift);
        let known = abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL
            | abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT
            | abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE
            | if timeline {
                abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE
            } else {
                0
            };
        if flags & !known != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, abi::read_u64(&buf, 0), count)?;
        let points = if timeline {
            Self::read_points(io, abi::read_u64(&buf, 8), count)?
        } else {
            alloc::vec![0; objects.len()]
        };
        let deadline = u64::try_from(abi::read_i64(&buf, 8 + shift)).unwrap_or(0);
        let first = self.wait_for_points(&objects, &points, flags, deadline)?;
        io.write_user(arg + 24 + shift as u64, &(first as u32).to_ne_bytes())?;
        Ok(0)
    }

    /// Wait until an absolute time. Returns the first object that is ready.
    fn wait_for_points(
        &self,
        objects: &[Arc<SyncObj>],
        points: &[u64],
        flags: u32,
        deadline: u64,
    ) -> FsResult<usize> {
        let available = flags & abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE != 0;
        let for_submit = available || flags & abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT != 0;
        let _waiter = for_submit.then(SubmitWaiter::new);
        let mut fences: Vec<Option<Fences>> = alloc::vec![None; objects.len()];
        loop {
            let seen = event_count(self.gpu.interrupts());
            let dead = self.refresh();
            // A fence that was found stays, even if the object changes later.
            for ((fence, object), &point) in fences.iter_mut().zip(objects).zip(points) {
                if fence.is_none() {
                    *fence = object.find(point);
                }
                if fence.is_none() && !for_submit {
                    return Err(Errno::EINVAL);
                }
            }
            let ready = |fences: &Option<Fences>| {
                let fences = fences.as_ref();
                fences.is_some_and(|fences| available || fences.is_done())
            };
            if flags & abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL != 0 {
                if fences.iter().all(ready) {
                    return Ok(0);
                }
            } else if let Some(first) = fences.iter().position(ready) {
                return Ok(first);
            }
            if dead {
                return Err(Errno::EIO);
            }
            if crate::time::now_ns() >= deadline {
                // Mesa maps ETIME, and only ETIME, to VK_TIMEOUT.
                return Err(Errno::ETIME);
            }
            let _ = wait_for_event(|| self.gpu.interrupts(), seen, Some(deadline))?;
        }
    }

    /// The fences of points that must be submitted, or will be soon if their
    /// flags say so.
    pub(crate) fn submitted_fences(&self, points: &[SyncRef]) -> FsResult<Fences> {
        let mut all = self.done();
        for at in points {
            if at.flags & !abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT != 0 {
                return Err(Errno::EINVAL);
            }
            let object = self.get(at.handle)?;
            let fence = match object.find(at.point) {
                Some(fence) => fence,
                None if at.flags != 0 => {
                    let deadline = crate::time::now_ns().saturating_add(MAX_WAIT_NS);
                    let flags = abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
                    self.wait_for_points(
                        core::slice::from_ref(&object),
                        &[at.point],
                        flags,
                        deadline,
                    )?;
                    object.find(at.point).ok_or(Errno::EINVAL)?
                }
                None => return Err(Errno::EINVAL),
            };
            all = all.and(&fence);
        }
        Ok(all)
    }
}
