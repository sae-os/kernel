//! Fences outside of a client: DRM sync objects, sync files, and the worker that
//! reports finished jobs to `poll` and eventfds.

use super::*;
use crate::drivers::gpu::amdgpu::sync::{Fence, Payload};
use crate::fs::event_fds::EventFdInode;
use crate::fs::readiness::{POLLIN, POLLOUT};

/// How long a ring may take to finish its next job, as on Linux.
const HANG_NS: u64 = 10_000_000_000;
/// The worker looks again after this time, in case an interrupt got lost.
const WORKER_TICK_NS: u64 = 10_000_000;
const MAX_EVENTS: usize = 4096;

/// Threads that wait for a job to be submitted.
static SUBMIT_WAITERS: AtomicU32 = AtomicU32::new(0);

/// Finished work, readable without the render lock.
pub(super) struct Progress {
    gfx: AtomicU64,
    sdma: AtomicU64,
    dead: AtomicBool,
    /// Whether `poll` saw unfinished work since the worker last looked.
    polled: AtomicBool,
    events: SpinMutex<Vec<(Fence, Arc<dyn Inode>)>>,
}

impl Progress {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            gfx: AtomicU64::new(0),
            sdma: AtomicU64::new(0),
            dead: AtomicBool::new(false),
            polled: AtomicBool::new(false),
            events: SpinMutex::new(Vec::new()),
        })
    }

    pub(super) fn publish(&self, completed: Fence, dead: bool) {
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
    fn poll(&self, fence: Fence) -> bool {
        let ready = || fence.is_done(self.completed()) || self.is_dead();
        ready() || {
            self.polled.store(true, Ordering::SeqCst);
            ready()
        }
    }

    fn fire_events(&self) {
        let (completed, dead) = (self.completed(), self.is_dead());
        let mut ready = Vec::new();
        self.events.lock().retain(|(fence, event)| {
            let pending = !dead && !fence.is_done(completed);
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

fn signal_event(event: &Arc<dyn Inode>) {
    // A full counter is readable already.
    let _ = event.write_stream(&1u64.to_ne_bytes(), true);
}

/// Wake up everyone who watches [`gpu_event_count`].
pub(super) fn notify() {
    SOFT_SIGNALS.fetch_add(1, Ordering::SeqCst);
    crate::scheduler::wake_io();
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

pub(super) struct SyncObj {
    state: SpinMutex<SyncState>,
}

impl SyncObj {
    pub(super) fn with(payload: Payload) -> Arc<Self> {
        Arc::new(Self {
            state: SpinMutex::new(SyncState {
                payload,
                events: Vec::new(),
            }),
        })
    }

    fn find(&self, point: u64) -> Option<Fence> {
        self.state.lock().payload.find(point)
    }

    /// Set a point, or with zero the whole object.
    pub(super) fn set(&self, progress: &Progress, point: u64, fence: Fence) {
        let mut ready = Vec::new();
        {
            let mut state = self.state.lock();
            let SyncState { payload, events } = &mut *state;
            payload.set(point, fence, progress.completed());
            events.retain(|wait| match payload.find(wait.point) {
                Some(fence) => {
                    let fence = if wait.available { Fence::DONE } else { fence };
                    ready.push((fence, wait.event.clone()));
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

    fn reset(&self) {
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
struct SyncObjFile {
    progress: Arc<Progress>,
    object: Arc<SyncObj>,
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

/// Linux's `sync_file`: one fence that never changes.
pub(super) struct SyncFile {
    progress: Arc<Progress>,
    fence: Fence,
    /// When the fence was first seen done.
    done_ns: AtomicU64,
}

impl SyncFile {
    pub(super) fn new(progress: &Arc<Progress>, fence: Fence) -> Arc<dyn Inode> {
        Arc::new(Self {
            progress: progress.clone(),
            fence,
            done_ns: AtomicU64::new(0),
        })
    }

    /// The fence behind a file descriptor of this GPU.
    pub(super) fn open(io: &dyn UserIo, progress: &Arc<Progress>, fd: i32) -> FsResult<Fence> {
        let inode = io.get_fd_inode(u32::try_from(fd).map_err(|_| Errno::EBADF)?)?;
        let file = inode.as_any().downcast_ref::<Self>().ok_or(Errno::EINVAL)?;
        if !Arc::ptr_eq(&file.progress, progress) {
            return Err(Errno::EINVAL);
        }
        Ok(file.fence)
    }

    fn poll(&self) -> bool {
        let ready = self.progress.poll(self.fence);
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
        if drm_abi::read_u64(&buf, 40) != 0 {
            return Err(Errno::EINVAL);
        }
        let other = Self::open(io, &self.progress, drm_abi::read_i32(&buf, 32))?;
        let merged = Self::new(&self.progress, self.fence.merge(other));
        let fd = io.insert_fd(merged, true, true)?;
        io.write_user(arg + 36, &fd.to_ne_bytes())?;
        Ok(0)
    }

    fn ioctl_info(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct sync_file_info: name[32], status@32, flags@36, num_fences@40,
        // pad@44, sync_fence_info@48
        let mut buf = [0u8; 56];
        io.read_user(arg, &mut buf)?;
        if drm_abi::read_u32(&buf, 36) != 0 || drm_abi::read_u32(&buf, 44) != 0 {
            return Err(Errno::EINVAL);
        }
        let status = if !self.poll() {
            0
        } else if self.fence.is_done(self.progress.completed()) {
            1
        } else {
            -Errno::EIO.code()
        };
        if drm_abi::read_u32(&buf, 40) != 0 {
            // struct sync_fence_info: obj_name[32], driver_name[32],
            // status@64, flags@68, timestamp_ns@72
            let mut info = [0u8; 80];
            info[..6].copy_from_slice(b"amdgpu");
            info[32..38].copy_from_slice(b"amdgpu");
            drm_abi::write_i32(&mut info, 64, status);
            drm_abi::write_u64(&mut info, 72, self.done_ns.load(Ordering::Relaxed));
            io.write_user(drm_abi::read_u64(&buf, 48), &info)?;
        }
        buf[..32].fill(0);
        buf[..6].copy_from_slice(b"amdgpu");
        drm_abi::write_i32(&mut buf, 32, status);
        drm_abi::write_u32(&mut buf, 40, 1);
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
            drm_abi::SYNC_IOC_MERGE => self.ioctl_merge(arg, io),
            drm_abi::SYNC_IOC_FILE_INFO => self.ioctl_info(arg, io),
            _ => Err(Errno::ENOTTY),
        }
        .map(Some)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl DmaBufFile {
    /// `poll` waits for the jobs that use the buffer.
    pub(super) fn poll_jobs(&self) -> i16 {
        let fence = self.bo.uses.lock().fence();
        if self.dev.progress.poll(fence) {
            POLLIN | POLLOUT
        } else {
            0
        }
    }

    pub(super) fn ioctl_export_sync_file(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct dma_buf_export_sync_file: flags@0, fd@4
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let flags = drm_abi::read_u32(&buf, 0);
        if flags == 0 || flags & !drm_abi::DMA_BUF_SYNC_RW != 0 {
            return Err(Errno::EINVAL);
        }
        // Every job may write, so readers wait for all of them too.
        let fence = self.bo.uses.lock().fence();
        let fd = io.insert_fd(SyncFile::new(&self.dev.progress, fence), true, true)?;
        io.write_user(arg + 4, &fd.to_ne_bytes())?;
        Ok(0)
    }

    pub(super) fn ioctl_import_sync_file(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct dma_buf_import_sync_file: flags@0, fd@4
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let flags = drm_abi::read_u32(&buf, 0);
        if flags == 0 || flags & !drm_abi::DMA_BUF_SYNC_RW != 0 {
            return Err(Errno::EINVAL);
        }
        let fence = SyncFile::open(io, &self.dev.progress, drm_abi::read_i32(&buf, 4))?;
        self.bo.uses.lock().import(fence);
        Ok(0)
    }
}

/// A sync object, a point (or zero), and `DRM_SYNCOBJ_WAIT_FLAGS_*`.
#[derive(Clone, Copy)]
pub(super) struct SyncRef {
    pub handle: u32,
    pub point: u64,
    pub flags: u32,
}

impl RenderClient {
    pub(super) fn syncobj(&self, handle: u32) -> FsResult<Arc<SyncObj>> {
        let inner = self.inner.lock();
        inner.syncobjs.get(&handle).cloned().ok_or(Errno::ENOENT)
    }

    pub(super) fn add_syncobj(&self, object: Arc<SyncObj>) -> u32 {
        let mut inner = self.inner.lock();
        let handle = inner.next_syncobj_handle;
        inner.next_syncobj_handle = inner.next_syncobj_handle.wrapping_add(1).max(1);
        inner.syncobjs.insert(handle, object);
        handle
    }

    fn read_array<const N: usize>(
        io: &dyn UserIo,
        pointer: u64,
        count: u32,
    ) -> FsResult<Vec<[u8; N]>> {
        let count = count as usize;
        if count == 0 || count > MAX_SYNCOBJ_HANDLES {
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
            .map(|handle| self.syncobj(u32::from_ne_bytes(handle)))
            .collect()
    }

    fn read_points(io: &dyn UserIo, pointer: u64, count: u32) -> FsResult<Vec<u64>> {
        let raw = Self::read_array::<8>(io, pointer, count)?;
        Ok(raw.into_iter().map(u64::from_ne_bytes).collect())
    }

    pub(super) fn ioctl_syncobj_create(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let flags = drm_abi::read_u32(&buf, 4);
        if flags & !drm_abi::DRM_SYNCOBJ_CREATE_SIGNALED != 0 {
            return Err(Errno::EINVAL);
        }
        let payload = if flags == 0 {
            Payload::Empty
        } else {
            Payload::Binary(Fence::DONE)
        };
        let handle = self.add_syncobj(SyncObj::with(payload));
        io.write_user(arg, &handle.to_ne_bytes())?;
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_destroy(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 8];
        io.read_user(arg, &mut buf)?;
        let handle = drm_abi::read_u32(&buf, 0);
        let removed = self.inner.lock().syncobjs.remove(&handle);
        removed.map(|_| 0).ok_or(Errno::EINVAL)
    }

    pub(super) fn ioctl_syncobj_to_fd(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_handle: handle@0, flags@4, fd@8, pad@12
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        let object = self.syncobj(drm_abi::read_u32(&buf, 0))?;
        let progress = self.dev.progress.clone();
        let file: Arc<dyn Inode> = match drm_abi::read_u32(&buf, 4) {
            0 => Arc::new(SyncObjFile { progress, object }),
            drm_abi::DRM_SYNCOBJ_FD_SYNC_FILE => {
                SyncFile::new(&progress, object.find(0).ok_or(Errno::EINVAL)?)
            }
            _ => return Err(Errno::EINVAL),
        };
        if drm_abi::read_u32(&buf, 12) != 0 {
            return Err(Errno::EINVAL);
        }
        let fd = io.insert_fd(file, true, true)?;
        io.write_user(arg + 8, &fd.to_ne_bytes())?;
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_from_fd(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        if drm_abi::read_u32(&buf, 12) != 0 {
            return Err(Errno::EINVAL);
        }
        let progress = &self.dev.progress;
        let fd = drm_abi::read_i32(&buf, 8);
        match drm_abi::read_u32(&buf, 4) {
            0 => {
                let inode = io.get_fd_inode(u32::try_from(fd).map_err(|_| Errno::EBADF)?)?;
                let file = inode
                    .as_any()
                    .downcast_ref::<SyncObjFile>()
                    .filter(|file| Arc::ptr_eq(&file.progress, progress))
                    .ok_or(Errno::EINVAL)?;
                let handle = self.add_syncobj(file.object.clone());
                io.write_user(arg, &handle.to_ne_bytes())?;
            }
            // This one replaces what an existing object holds.
            drm_abi::DRM_SYNCOBJ_FD_SYNC_FILE => {
                let fence = SyncFile::open(io, progress, fd)?;
                self.syncobj(drm_abi::read_u32(&buf, 0))?
                    .set(progress, 0, fence);
            }
            _ => return Err(Errno::EINVAL),
        }
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_array(
        &self,
        arg: u64,
        io: &dyn UserIo,
        signal: bool,
    ) -> FsResult<u64> {
        // struct drm_syncobj_array: handles@0, count_handles@8, pad@12
        let mut buf = [0u8; 16];
        io.read_user(arg, &mut buf)?;
        if drm_abi::read_u32(&buf, 12) != 0 {
            return Err(Errno::EINVAL);
        }
        let objects =
            self.read_objects(io, drm_abi::read_u64(&buf, 0), drm_abi::read_u32(&buf, 8))?;
        for object in &objects {
            if signal {
                object.set(&self.dev.progress, 0, Fence::DONE);
            } else {
                object.reset();
            }
        }
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_timeline_signal(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_timeline_array: handles@0, points@8,
        // count_handles@16, flags@20
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let count = drm_abi::read_u32(&buf, 16);
        if drm_abi::read_u32(&buf, 20) != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, drm_abi::read_u64(&buf, 0), count)?;
        let points = match drm_abi::read_u64(&buf, 8) {
            0 => alloc::vec![0; objects.len()],
            pointer => Self::read_points(io, pointer, count)?,
        };
        for (object, point) in objects.iter().zip(points) {
            object.set(&self.dev.progress, point, Fence::DONE);
        }
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_query(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let count = drm_abi::read_u32(&buf, 16);
        let flags = drm_abi::read_u32(&buf, 20);
        if flags & !drm_abi::DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, drm_abi::read_u64(&buf, 0), count)?;
        let completed = {
            let mut st = self.dev.state.lock();
            st.poll_and_retire();
            st.completed()
        };
        let points: Vec<[u8; 8]> = objects
            .iter()
            .map(|object| {
                let payload = &mut object.state.lock().payload;
                let point = if flags == 0 {
                    payload.signaled(completed)
                } else {
                    payload.submitted()
                };
                point.to_ne_bytes()
            })
            .collect();
        io.write_user(drm_abi::read_u64(&buf, 8), points.as_flattened())?;
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_transfer(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_transfer: src_handle@0, dst_handle@4, src_point@8,
        // dst_point@16, flags@24, pad@28
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        if drm_abi::read_u32(&buf, 28) != 0 {
            return Err(Errno::EINVAL);
        }
        let to = self.syncobj(drm_abi::read_u32(&buf, 4))?;
        let from = SyncRef {
            handle: drm_abi::read_u32(&buf, 0),
            point: drm_abi::read_u64(&buf, 8),
            flags: drm_abi::read_u32(&buf, 24),
        };
        let fence = self.submitted_fence(&[from])?;
        to.set(&self.dev.progress, drm_abi::read_u64(&buf, 16), fence);
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_eventfd(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // struct drm_syncobj_eventfd: handle@0, flags@4, point@8, fd@16, pad@20
        let mut buf = [0u8; 24];
        io.read_user(arg, &mut buf)?;
        let flags = drm_abi::read_u32(&buf, 4);
        if flags & !drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE != 0
            || drm_abi::read_u32(&buf, 20) != 0
        {
            return Err(Errno::EINVAL);
        }
        let object = self.syncobj(drm_abi::read_u32(&buf, 0))?;
        let fd = u32::try_from(drm_abi::read_i32(&buf, 16)).map_err(|_| Errno::EBADF)?;
        let event = io.get_fd_inode(fd)?;
        if !event.as_any().is::<EventFdInode>() {
            return Err(Errno::EINVAL);
        }
        let point = drm_abi::read_u64(&buf, 8);
        let available = flags != 0;
        let fence = {
            let mut state = object.state.lock();
            let Some(fence) = state.payload.find(point) else {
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
            if available { Fence::DONE } else { fence }
        };
        {
            let mut events = self.dev.progress.events.lock();
            if events.len() >= MAX_EVENTS {
                return Err(Errno::ENOSPC);
            }
            events.push((fence, event));
        }
        notify();
        Ok(0)
    }

    pub(super) fn ioctl_syncobj_wait(
        &self,
        arg: u64,
        io: &dyn UserIo,
        timeline: bool,
    ) -> FsResult<u64> {
        // struct drm_syncobj_wait: handles@0, timeout_nsec@8, count_handles@16,
        // flags@20, first_signaled@24. The timeline variant has points@8, which
        // moves the rest. A deadline hint follows, which nothing here needs.
        let shift = if timeline { 8 } else { 0 };
        let mut buf = [0u8; 40];
        io.read_user(arg, &mut buf[..32 + shift])?;
        let count = drm_abi::read_u32(&buf, 16 + shift);
        let flags = drm_abi::read_u32(&buf, 20 + shift);
        let known = drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL
            | drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT
            | drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE
            | if timeline {
                drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE
            } else {
                0
            };
        if flags & !known != 0 {
            return Err(Errno::EINVAL);
        }
        let objects = self.read_objects(io, drm_abi::read_u64(&buf, 0), count)?;
        let points = if timeline {
            Self::read_points(io, drm_abi::read_u64(&buf, 8), count)?
        } else {
            alloc::vec![0; objects.len()]
        };
        let deadline = u64::try_from(drm_abi::read_i64(&buf, 8 + shift)).unwrap_or(0);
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
        let available = flags & drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE != 0;
        let for_submit = available || flags & drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT != 0;
        let _waiter = for_submit.then(SubmitWaiter::new);
        let mut fences = alloc::vec![None; objects.len()];
        loop {
            let seen = gpu_event_count();
            let (completed, dead) = {
                let mut st = self.dev.state.lock();
                st.poll_and_retire();
                (st.completed(), st.quarantined)
            };
            // A fence that was found stays, even if the object changes later.
            for ((fence, object), &point) in fences.iter_mut().zip(objects).zip(points) {
                if fence.is_none() {
                    *fence = object.find(point);
                }
                if fence.is_none() && !for_submit {
                    return Err(Errno::EINVAL);
                }
            }
            let ready = |fence: &Option<Fence>| {
                fence.is_some_and(|fence| available || fence.is_done(completed))
            };
            if flags & drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL != 0 {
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
            let _ = wait_for_gpu_event(seen, Some(deadline))?;
        }
    }

    /// The fence of points that must be submitted, or will be soon if their
    /// flags say so.
    pub(super) fn submitted_fence(&self, points: &[SyncRef]) -> FsResult<Fence> {
        let mut all = Fence::DONE;
        for at in points {
            if at.flags & !drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT != 0 {
                return Err(Errno::EINVAL);
            }
            let object = self.syncobj(at.handle)?;
            let fence = match object.find(at.point) {
                Some(fence) => fence,
                None if at.flags != 0 => {
                    let deadline = crate::time::now_ns().saturating_add(MAX_WAIT_NS);
                    let flags = drm_abi::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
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
            all = all.merge(fence);
        }
        Ok(all)
    }

    pub(super) fn ioctl_fence_to_handle(&self, arg: u64, io: &dyn UserIo) -> FsResult<u64> {
        // union drm_amdgpu_fence_to_handle: ctx_id@0, ip_type@4, seq_no@16, what@24
        let mut buf = [0u8; 32];
        io.read_user(arg, &mut buf)?;
        let fence = self.resolve_fence(
            drm_abi::read_u32(&buf, 0),
            drm_abi::read_u32(&buf, 4),
            drm_abi::read_u64(&buf, 16),
        )?;
        let progress = &self.dev.progress;
        let object = || SyncObj::with(Payload::Binary(fence));
        let handle = match drm_abi::read_u32(&buf, 24) {
            drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ => self.add_syncobj(object()),
            drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ_FD => {
                let file = SyncObjFile {
                    progress: progress.clone(),
                    object: object(),
                };
                io.insert_fd(Arc::new(file), true, true)?
            }
            drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNC_FILE_FD => {
                io.insert_fd(SyncFile::new(progress, fence), true, true)?
            }
            _ => return Err(Errno::EINVAL),
        };
        io.write_user(arg, &handle.to_ne_bytes())?;
        Ok(0)
    }
}

/// Since when a ring has not finished a job.
#[derive(Default)]
struct Stall {
    completed: u64,
    since: u64,
}

impl Stall {
    fn is_hung(&mut self, busy: bool, completed: u64, now: u64) -> bool {
        if !busy || completed != self.completed {
            (self.completed, self.since) = (completed, now);
        }
        busy && now.saturating_sub(self.since) >= HANG_NS
    }
}

pub(super) fn start_worker() {
    if RENDER_DEV.lock().is_some() {
        crate::scheduler::spawn_kernel_task(worker, "gpu-fence");
    }
}

/// Retire jobs when the GPU reports them, so that `poll` and eventfds see them
/// without a client that waits in an ioctl.
fn worker() -> ! {
    let dev = RENDER_DEV.lock().clone().expect("render device");
    let progress = dev.progress.clone();
    let (mut gfx, mut sdma) = (Stall::default(), Stall::default());
    let mut reported = Fence::DONE;
    let mut reported_dead = false;
    loop {
        let seen = gpu_event_count();
        let busy = {
            let mut st = dev.state.lock();
            st.poll_and_retire();
            let now = crate::time::now_ns();
            let gfx_busy = st.hw_running && !st.in_flight_gfx.is_empty();
            let sdma_busy = st.hw_running && !st.in_flight_sdma.is_empty();
            let hung = gfx.is_hung(gfx_busy, st.gfx_completed_u64, now)
                | sdma.is_hung(sdma_busy, st.sdma_completed_u64, now);
            if hung && !st.quarantined {
                crate::kerror!(
                    "amdgpu: no job finished for {} s, giving up on the GPU (gfx={} sdma={})",
                    HANG_NS / 1_000_000_000,
                    st.gfx_completed_u64,
                    st.sdma_completed_u64
                );
                st.quarantined = true;
            }
            progress.publish(st.completed(), st.quarantined);
            (gfx_busy || sdma_busy) && !st.quarantined
        };
        progress.fire_events();
        let (completed, dead) = (progress.completed(), progress.is_dead());
        if (completed, dead) != (reported, reported_dead) {
            (reported, reported_dead) = (completed, dead);
            if dead {
                notify();
            } else if progress.polled.swap(false, Ordering::SeqCst) {
                crate::scheduler::wake_io();
            }
        }
        let next = crate::time::now_ns().saturating_add(WORKER_TICK_NS);
        crate::scheduler::wait_io(|| {
            if gpu_event_count() != seen || (busy && crate::time::now_ns() >= next) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(busy.then_some(next))
            }
        });
    }
}
