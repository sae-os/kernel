//! The fences of this GPU, and the worker that reports finished jobs.

use super::*;
use crate::drivers::drm::syncobj::{FenceSource, Payload, SyncFile, SyncObj, SyncObjFile};

/// How long a ring may take to finish its next job, as on Linux.
const HANG_NS: u64 = 10_000_000_000;
/// The worker looks again after this time, in case an interrupt got lost.
const WORKER_TICK_NS: u64 = 10_000_000;

impl FenceSource for RenderDevice {
    fn progress(&self) -> &Arc<Progress> {
        &self.progress
    }

    fn refresh(&self) -> (Fence, bool) {
        let mut st = self.state.lock();
        st.poll_and_retire();
        (st.completed(), st.quarantined)
    }

    fn interrupts(&self) -> u32 {
        ih::delivery_count()
    }
}

/// Snapshot before checking a wait condition, then pass to [`wait_for_gpu_event`].
pub(super) fn gpu_event_count() -> u32 {
    syncobj::event_count(ih::delivery_count())
}

/// Returns whether to check again, or `false` after the deadline.
pub(super) fn wait_for_gpu_event(seen_events: u32, deadline_ns: Option<u64>) -> FsResult<bool> {
    syncobj::wait_for_event(ih::delivery_count, seen_events, deadline_ns)
}

impl RenderClient {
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
        let fences = Fences::of(progress, fence);
        let object = || SyncObj::with(Payload::Binary(fences.clone()));
        let handle = match drm_abi::read_u32(&buf, 24) {
            drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ => self.syncobjs.add(object()),
            drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ_FD => {
                let file = SyncObjFile {
                    progress: progress.clone(),
                    object: object(),
                };
                io.insert_fd(Arc::new(file), true, true)?
            }
            drm_abi::AMDGPU_FENCE_TO_HANDLE_GET_SYNC_FILE_FD => {
                io.insert_fd(SyncFile::create(fences), true, true)?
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
    let mut reported = (Fence::DONE, false);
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
        progress.report(&mut reported);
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
