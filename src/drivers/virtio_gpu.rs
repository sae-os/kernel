//! Scanouts on a modern VirtIO-GPU PCI adapter, sharing one control queue.

#[cfg(feature = "virtio-gpu-virgl")]
mod blob;
mod protocol;
mod queue;
#[cfg(feature = "virtio-gpu-virgl")]
mod render;
mod ring;
#[cfg(feature = "virtio-gpu-virgl")]
mod virgl;
#[cfg(feature = "virtio-gpu-virgl")]
mod window;

#[cfg(feature = "virtio-gpu-virgl")]
use super::drm::abi;
use super::drm::sync::Fence;
use super::fb::{self, GpuDriver, Mode, PixelOrder, Rect, ScanoutUpdate};
#[cfg(feature = "framebuffer")]
use super::pci::device::Bar;
use super::pci::device::PciDevice;
use super::virtio_pci::{Transport, read, write};
#[cfg(feature = "virtio-gpu-virgl")]
use crate::fs::Inode;
use crate::fs::{Errno, FsResult};
use crate::mm::dma::{DmaBuffer, DmaConstraints};
#[cfg(feature = "framebuffer")]
use crate::sync::IrqSpinMutex;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
#[cfg(feature = "framebuffer")]
use core::sync::atomic::Ordering;
use protocol::Response;
use queue::ControlQueue;

const CONTROL_QUEUE: u16 = 0;

const GET_DISPLAY_INFO: u32 = 0x0100;
const RESOURCE_CREATE_2D: u32 = 0x0101;
const RESOURCE_UNREF: u32 = 0x0102;
const SET_SCANOUT: u32 = 0x0103;
const SET_SCANOUT_BLOB: u32 = 0x010d;
const RESOURCE_FLUSH: u32 = 0x0104;
const TRANSFER_TO_HOST_2D: u32 = 0x0105;
const RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const RESOURCE_DETACH_BACKING: u32 = 0x0107;
const OK_NODATA: Response = Response::new(0x1100, 0);
const OK_DISPLAY_INFO: Response = Response::new(0x1101, 16 * 24);
const NUM_SCANOUTS: u32 = 8;
const MAX_SCANOUTS: u32 = 16;
// ID 2 is reserved for the kernel's VirGL smoke test.
const FIRST_NATIVE_RESOURCE: u32 = 3;
const B8G8R8X8_UNORM: u32 = 2;
/// What the text console draws on.
const CONSOLE_RESOURCE: u32 = 0xffff;
const MAX_PIXELS: usize = 4096 * 4096;

/// Where a picture is in a blob.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BlobLayout {
    stride: u32,
    offset: u32,
}

/// The shared fences have several numbers for other GPUs.
fn gpu_fence(seq: u64) -> Fence {
    Fence { gfx: seq, sdma: 0 }
}

/// Display commands. They have no fence: the device answers once it ran them.
impl ControlQueue {
    fn attach_backing(&self, resource: u32, backing: &DmaBuffer) -> Result<(), &'static str> {
        let address = backing.device_address().0;
        backing.sync_for_device();
        self.command(
            RESOURCE_ATTACH_BACKING,
            &[
                resource,
                1,
                address as u32,
                (address >> 32) as u32,
                backing.len() as u32,
                0,
            ],
        )
    }

    fn create_2d(
        &self,
        resource: u32,
        width: u32,
        height: u32,
        backing: &DmaBuffer,
    ) -> Result<(), &'static str> {
        self.command(
            RESOURCE_CREATE_2D,
            &[resource, B8G8R8X8_UNORM, width, height],
        )?;
        self.attach_backing(resource, backing)
    }

    /// A layout is for memory of the host's GPU. Of other resources, the host
    /// knows it.
    fn set_scanout(
        &self,
        head: u32,
        resource: u32,
        (width, height): (u32, u32),
        layout: Option<BlobLayout>,
    ) -> Result<(), &'static str> {
        let Some(BlobLayout { stride, offset }) = layout else {
            return self.command(SET_SCANOUT, &[0, 0, width, height, head, resource]);
        };
        let format = B8G8R8X8_UNORM;
        let mut data = [0; 18];
        data[2..9].copy_from_slice(&[width, height, head, resource, width, height, format]);
        data[10] = stride;
        data[14] = offset;
        self.command(SET_SCANOUT_BLOB, &data)
    }

    fn transfer(
        &self,
        resource: u32,
        rect: Rect,
        start: u64,
        backing: &DmaBuffer,
    ) -> Result<(), &'static str> {
        backing.sync_for_device();
        self.command(
            TRANSFER_TO_HOST_2D,
            &[
                rect.x as u32,
                rect.y as u32,
                rect.width as u32,
                rect.height as u32,
                start as u32,
                (start >> 32) as u32,
                resource,
                0,
            ],
        )?;
        backing.sync_for_cpu();
        Ok(())
    }

    fn flush(&self, resource: u32, rect: Rect) -> Result<(), &'static str> {
        self.command(
            RESOURCE_FLUSH,
            &[
                rect.x as u32,
                rect.y as u32,
                rect.width as u32,
                rect.height as u32,
                resource,
                0,
            ],
        )
    }

    fn destroy_2d(&self, resource: u32) -> Result<(), &'static str> {
        self.command(RESOURCE_DETACH_BACKING, &[resource, 0])?;
        self.command(RESOURCE_UNREF, &[resource, 0])
    }

    fn scanouts(&self, count: u32) -> Result<fb::HostOutputs, &'static str> {
        if !(1..=MAX_SCANOUTS).contains(&count) {
            return Err("invalid VirtIO GPU scanout count");
        }
        let display = self.request(GET_DISPLAY_INFO, 0, &[], OK_DISPLAY_INFO)?;
        let mut modes: fb::HostOutputs = Default::default();
        for (head, entry) in display
            .as_chunks::<24>()
            .0
            .iter()
            .take(count as usize)
            .enumerate()
        {
            let word = |offset| u32::from_le_bytes(entry[offset..offset + 4].try_into().unwrap());
            let width = word(8) as usize;
            let height = word(12) as usize;
            if word(16) == 0 || width == 0 || height == 0 {
                continue;
            }
            if width
                .checked_mul(height)
                .is_none_or(|pixels| pixels > MAX_PIXELS)
            {
                return Err("VirtIO GPU scanout is too large");
            }
            modes[head] = Some((width as u32, height as u32));
        }
        Ok(modes)
    }
}

struct LegacyScanout {
    head: u32,
    id: u32,
    // Staging stays pinned for the boot, independently of DMA reset and fd close.
    staging: DmaBuffer,
    backing: Option<DmaBuffer>,
    mode: Mode,
}

impl LegacyScanout {
    fn new(
        transport: Transport,
        head: u32,
        id: u32,
        (width, height): (usize, usize),
    ) -> Result<Self, &'static str> {
        let size = width * height * 4;
        let staging = DmaBuffer::new_scatter(size, DmaConstraints::BELOW_4G)
            .map_err(|_| "could not allocate VirtIO GPU staging pixels")?;
        let backing = transport
            .alloc_dma_scatter(size, DmaConstraints::BELOW_4G)
            .map_err(|_| "could not allocate VirtIO GPU resource backing")?;
        let mode = Mode {
            physical: staging.physical_address().0,
            mapped: staging.as_ptr() as u64,
            width,
            height,
            stride: width * 4,
            order: PixelOrder::Bgrx,
            write_combining: false,
        };
        Ok(Self {
            head,
            id,
            staging,
            backing: Some(backing),
            mode,
        })
    }

    fn rect(&self) -> Rect {
        Rect {
            x: 0,
            y: 0,
            width: self.mode.width,
            height: self.mode.height,
        }
    }

    fn restore(&self, queue: &ControlQueue) -> Result<(), &'static str> {
        queue.set_scanout(
            self.head,
            self.id,
            (self.mode.width as u32, self.mode.height as u32),
            None,
        )?;
        queue.flush(self.id, self.rect())
    }

    fn submit(&mut self, queue: &ControlQueue, rect: Rect) -> Result<(), &'static str> {
        let backing = self.backing.as_mut().unwrap();
        let start = rect.y * self.mode.stride + rect.x * 4;
        let row_bytes = rect.width * 4;
        for row in 0..rect.height {
            let offset = start + row * self.mode.stride;
            // The legacy staging mapping is shared with userspace.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.staging.as_ptr().add(offset),
                    backing.as_ptr().add(offset),
                    row_bytes,
                );
            }
        }
        queue.transfer(self.id, rect, start as u64, backing)?;
        queue.flush(self.id, rect)
    }
}

struct ScanoutResource {
    head: u32,
    handle: u32,
    id: u32,
    width: u32,
    height: u32,
    backing: DmaBuffer,
}

struct Gpu {
    control: Option<Arc<ControlQueue>>,
    legacy: Vec<LegacyScanout>,
    /// The text console, if it was on the VGA of this adapter.
    console: Option<LegacyScanout>,
    native: Vec<ScanoutResource>,
    disabled: u32,
    active_resources: [u32; MAX_SCANOUTS as usize],
    layouts: [Option<BlobLayout>; MAX_SCANOUTS as usize],
    host: fb::HostOutputs,
    scanout_count: u32,
    events_read: u64,
    events_clear: u64,
    /// The device for VirGL, if the host has it.
    #[cfg(feature = "virtio-gpu-virgl")]
    render: Option<Arc<render::Device>>,
    /// Buffers of programs that the host shows.
    #[cfg(feature = "virtio-gpu-virgl")]
    shown: [Option<Arc<render::Buffer>>; MAX_SCANOUTS as usize],
    #[cfg(feature = "user-test")]
    truncate_on_head: Option<u32>,
    #[cfg(feature = "user-test")]
    fail_batch_reserve: bool,
    #[cfg(feature = "user-test")]
    delay_async: bool,
}

impl Gpu {
    fn initialize(device: &PciDevice) -> Result<Self, &'static str> {
        // The queue is live. Make Gpu::drop responsible for stopping it
        // before issuing any further fallible configuration or control requests.
        let mut gpu = Self {
            control: Some(ControlQueue::start(device)?),
            host: Default::default(),
            scanout_count: 0,
            events_read: 0,
            events_clear: 0,
            legacy: Vec::new(),
            console: None,
            native: Vec::new(),
            disabled: 0,
            active_resources: [0; MAX_SCANOUTS as usize],
            layouts: [None; MAX_SCANOUTS as usize],
            #[cfg(feature = "virtio-gpu-virgl")]
            render: None,
            #[cfg(feature = "virtio-gpu-virgl")]
            shown: [const { None }; MAX_SCANOUTS as usize],
            #[cfg(feature = "user-test")]
            truncate_on_head: None,
            #[cfg(feature = "user-test")]
            fail_batch_reserve: false,
            #[cfg(feature = "user-test")]
            delay_async: false,
        };
        let queue = gpu.control.clone().unwrap();
        let queue = &*queue;
        let transport = queue.transport;
        gpu.events_read = transport.config_u32_address(device, 0)?;
        gpu.events_clear = transport.config_u32_address(device, 4)?;
        gpu.scanout_count = transport.read_config_u32(device, NUM_SCANOUTS)?;
        gpu.host = queue.scanouts(gpu.scanout_count)?;
        for head in 0..gpu.scanout_count {
            let (width, height) = gpu.host[head as usize].unwrap_or((1024, 768));
            let size = (width as usize, height as usize);
            let id = if head == 0 { 1 } else { head + 2 };
            gpu.legacy
                .push(LegacyScanout::new(transport, head, id, size)?);
            if head == 0 && console_screen(device).is_some() {
                let console = LegacyScanout::new(transport, head, CONSOLE_RESOURCE, size)?;
                gpu.console = Some(console);
            }
        }
        for output in gpu.legacy.iter_mut().chain(&mut gpu.console) {
            queue.create_2d(
                output.id,
                output.mode.width as u32,
                output.mode.height as u32,
                output.backing.as_ref().unwrap(),
            )?;
            // The firmware's picture stays until the console can be shown.
            let firmware = output.head == 0 && console_screen(device).is_some();
            if gpu.host[output.head as usize].is_some() && !firmware {
                output.restore(queue)?;
                gpu.active_resources[output.head as usize] = output.id;
                output.submit(queue, output.rect())?;
            }
        }
        #[cfg(feature = "virtio-gpu-virgl")]
        {
            let capsets = if queue.has(queue::F_VIRGL) {
                virgl::discover(queue, device)?
            } else {
                Vec::new()
            };
            let control = gpu.control.clone().unwrap();
            gpu.render = (!capsets.is_empty())
                .then(|| render::Device::new(control, device.address, capsets));
            if let Some(memory) = queue.host_memory {
                crate::serial_println!(
                    "virgl: {} window for {} MiB of host memory",
                    device.address,
                    memory.length >> 20
                );
            }
        }
        Ok(gpu)
    }

    fn reserve_batch(&mut self, updates: &[ScanoutUpdate<'_>]) -> FsResult<()> {
        let missing = |resources: &[ScanoutResource], update: &ScanoutUpdate<'_>| {
            !update.pixels.is_vram()
                && resources.iter().all(|resource| {
                    (resource.head, resource.handle) != (update.head, update.handle)
                })
        };
        let count = updates
            .iter()
            .filter(|update| missing(&self.native, update))
            .count();
        self.native.try_reserve(count).map_err(|_| Errno::ENOMEM)?;
        let mut resources: Vec<ScanoutResource> = Vec::new();
        resources
            .try_reserve_exact(count)
            .map_err(|_| Errno::ENOMEM)?;
        for update in updates
            .iter()
            .filter(|update| missing(&self.native, update))
        {
            #[cfg(feature = "user-test")]
            if update.head == 1 && core::mem::take(&mut self.fail_batch_reserve) {
                return Err(Errno::ENOMEM);
            }
            let id = (FIRST_NATIVE_RESOURCE..)
                .find(|id| {
                    self.legacy.iter().all(|output| output.id != *id)
                        && self
                            .native
                            .iter()
                            .chain(&resources)
                            .all(|resource| resource.id != *id)
                })
                .unwrap();
            let backing = self
                .control
                .as_ref()
                .ok_or(Errno::EIO)?
                .transport
                .alloc_dma_scatter(update.mode.size(), DmaConstraints::BELOW_4G)
                .map_err(|_| Errno::ENOMEM)?;
            resources.push(ScanoutResource {
                head: update.head,
                handle: update.handle,
                id,
                width: update.mode.width,
                height: update.mode.height,
                backing,
            });
        }
        // Every backing is owned by the adapter before a device command can
        // see it. A failed reservation drops just its local allocations.
        self.native.extend(resources);
        Ok(())
    }

    /// Returns whether the host took all buffers of programs. It may refuse one,
    /// and the adapter still works.
    fn submit_batch(
        &mut self,
        updates: &[ScanoutUpdate<'_>],
        first_new: usize,
    ) -> Result<bool, &'static str> {
        let queue = self.control.as_deref().unwrap();
        for resource in &self.native[first_new..] {
            queue.create_2d(
                resource.id,
                resource.width,
                resource.height,
                &resource.backing,
            )?;
        }
        let mut targets = [(0, 0, 0, 0, full_rect(0, 0)); MAX_SCANOUTS as usize];
        for (update, target) in updates.iter().zip(&mut targets) {
            #[cfg(feature = "virtio-gpu-virgl")]
            if let Some(SharedScanout { buffer, .. }) = shared_scanout(update) {
                // The host would show what the GPU has drawn so far.
                queue
                    .wait_fence(buffer.last())
                    .map_err(|()| "the GPU did not finish a frame")?;
                // A program can get its own ring stuck. Then show what is there.
                queue.wait_for(|| buffer.is_idle());
                let (width, height) = (update.mode.width, update.mode.height);
                let rect = update.damage.unwrap_or_else(|| full_rect(width, height));
                *target = (update.head, buffer.resource, width, height, rect);
                continue;
            }
            let index = self
                .native
                .iter()
                .position(|resource| {
                    (resource.head, resource.handle) == (update.head, update.handle)
                })
                .unwrap();
            let resource = &mut self.native[index];
            let rect = update
                .damage
                .filter(|_| index < first_new)
                .unwrap_or_else(|| full_rect(resource.width, resource.height));
            let stride = update.mode.stride as usize;
            update.pixels.copy_rect(&mut resource.backing, stride, rect);
            let offset = (rect.y * stride + rect.x * 4) as u64;
            queue.transfer(resource.id, rect, offset, &resource.backing)?;
            *target = (
                update.head,
                resource.id,
                resource.width,
                resource.height,
                rect,
            );
        }
        let mut accepted = true;
        for (update, &(head, id, width, height, damage)) in updates.iter().zip(&targets) {
            #[cfg(feature = "user-test")]
            if self.truncate_on_head == Some(head) {
                self.truncate_on_head = None;
                queue.truncate_next();
            }
            let index = head as usize;
            let layout = blob_layout(update);
            let flush = if self.active_resources[index] == id && self.layouts[index] == layout {
                damage
            } else {
                let size = (width, height);
                match queue.set_scanout(head, id, size, layout) {
                    Err(_) if layout.is_some() && !queue.is_dead() => {
                        accepted = false;
                        continue;
                    }
                    result => result?,
                }
                self.active_resources[index] = id;
                self.layouts[index] = layout;
                full_rect(width, height)
            };
            queue.flush(id, flush)?;
            self.disabled &= !(1 << head);
            // The host does not need the last one anymore.
            #[cfg(feature = "virtio-gpu-virgl")]
            {
                self.shown[index] = shared_scanout(update).map(|shared| shared.buffer.clone());
            }
        }
        Ok(accepted)
    }

    fn restore_legacy(&mut self, head: u32) -> Result<(), &'static str> {
        let queue = self.control.as_deref().unwrap();
        #[cfg(feature = "virtio-gpu-virgl")]
        let shared = self.shown[head as usize].is_some();
        #[cfg(not(feature = "virtio-gpu-virgl"))]
        let shared = false;
        if self.disabled & (1 << head) == 0
            && !shared
            && self.native.iter().all(|resource| resource.head != head)
        {
            return Ok(());
        }
        if self.host[head as usize].is_some() {
            let legacy = self
                .console
                .iter()
                .chain(&self.legacy)
                .find(|output| output.head == head)
                .unwrap();
            legacy.restore(queue)?;
            self.active_resources[head as usize] = legacy.id;
        } else {
            if shared {
                queue.set_scanout(head, 0, (0, 0), None)?;
            }
            self.active_resources[head as usize] = 0;
        }
        #[cfg(feature = "virtio-gpu-virgl")]
        {
            self.shown[head as usize] = None;
        }
        self.disabled &= !(1 << head);
        while let Some(index) = self
            .native
            .iter()
            .position(|resource| resource.head == head)
        {
            queue.destroy_2d(self.native[index].id)?;
            self.native.swap_remove(index);
        }
        Ok(())
    }

    fn finish_runtime<T>(&mut self, result: Result<T, &'static str>) -> FsResult<T> {
        result.map_err(|error| {
            self.stop_adapter();
            crate::kwarn!("{error}");
            Errno::EIO
        })
    }

    fn stop_adapter(&mut self) -> bool {
        let Some(control) = self.control.take() else {
            return true;
        };
        let stopped = control.shut_down();
        if !stopped {
            core::mem::forget(core::mem::take(&mut self.native));
        } else {
            self.native.clear();
        }
        #[cfg(feature = "framebuffer")]
        if self.console.is_some() && stopped {
            // The reset turned the adapter into a VGA card again.
            *VGA.lock() = None;
            super::console::back_to_firmware();
        }
        for output in self.legacy.iter_mut().chain(&mut self.console) {
            let backing = output.backing.take();
            if !stopped {
                core::mem::forget(backing);
            }
        }
        stopped
    }
}

/// A buffer of the render node, as opposed to memory that the host must copy.
#[cfg(feature = "virtio-gpu-virgl")]
struct SharedScanout {
    buffer: Arc<render::Buffer>,
    layout: Option<BlobLayout>,
}

#[cfg(feature = "virtio-gpu-virgl")]
impl fb::VramScanout for SharedScanout {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

#[cfg(feature = "virtio-gpu-virgl")]
fn shared_scanout<'a>(update: &ScanoutUpdate<'a>) -> Option<&'a SharedScanout> {
    update.pixels.vram()?.as_any().downcast_ref()
}

#[cfg(feature = "virtio-gpu-virgl")]
fn blob_layout(update: &ScanoutUpdate<'_>) -> Option<BlobLayout> {
    shared_scanout(update)?.layout
}

#[cfg(not(feature = "virtio-gpu-virgl"))]
fn blob_layout(_update: &ScanoutUpdate<'_>) -> Option<BlobLayout> {
    None
}

fn full_rect(width: u32, height: u32) -> Rect {
    Rect {
        x: 0,
        y: 0,
        width: width as usize,
        height: height as usize,
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.stop_adapter();
    }
}

impl GpuDriver for Gpu {
    #[cfg(feature = "virtio-gpu-virgl")]
    fn render_driver(&self) -> Option<&'static str> {
        (self.render.is_some() && !self.failed()).then_some("VirGL")
    }

    #[cfg(feature = "virtio-gpu-virgl")]
    fn supports_dmabuf(&self) -> bool {
        self.render.is_some() && !self.failed()
    }

    #[cfg(feature = "virtio-gpu-virgl")]
    fn import_dmabuf(
        &mut self,
        inode: &Arc<dyn Inode>,
        mode: fb::ScanoutMode,
        stride: u32,
        offset: u32,
        format: u32,
        modifier: u64,
    ) -> FsResult<Arc<dyn fb::VramScanout>> {
        let device = self.render.as_ref().ok_or(Errno::EOPNOTSUPP)?;
        let known = [abi::DRM_FORMAT_XRGB8888, abi::DRM_FORMAT_ARGB8888];
        if !known.contains(&format) || modifier != abi::DRM_FORMAT_MOD_LINEAR {
            return Err(Errno::EINVAL);
        }
        let layout = BlobLayout { stride, offset };
        let (buffer, blob) =
            render::open_for_scanout(device, inode, (mode.width, mode.height), layout)?;
        let layout = blob.then_some(layout);
        Ok(Arc::new(SharedScanout { buffer, layout }))
    }

    fn failed(&self) -> bool {
        self.control.as_ref().is_none_or(|queue| queue.is_dead())
    }

    fn enabled_heads(&self) -> u32 {
        if self.failed() {
            return 0;
        }
        self.active_resources
            .iter()
            .enumerate()
            .fold(0, |mask, (head, resource)| {
                let used = *resource != 0 && *resource != CONSOLE_RESOURCE;
                mask | (u32::from(used) << head)
            })
    }

    #[cfg(feature = "user-test")]
    fn delay_async(&mut self) {
        if core::mem::take(&mut self.delay_async) {
            crate::scheduler::sleep_ms(250);
        }
    }

    fn topology(&mut self) -> FsResult<Option<fb::HostOutputs>> {
        if self.failed() || read::<u32>(self.events_read, 0) & 1 == 0 {
            return Ok(None);
        }
        write(self.events_clear, 0, 1u32);
        let queue = self.control.as_deref().unwrap();
        let changed = queue.scanouts(self.scanout_count).and_then(|host| {
            for (head, size) in host.iter().enumerate() {
                if size.is_none() && self.active_resources[head] != 0 {
                    queue.set_scanout(head as u32, 0, (0, 0), None)?;
                    self.active_resources[head] = 0;
                    #[cfg(feature = "virtio-gpu-virgl")]
                    {
                        self.shown[head] = None;
                    }
                }
            }
            self.host = host;
            Ok(host)
        });
        match changed {
            Ok(host) => Ok(Some(host)),
            Err(error) => self.finish_runtime(Err(error)).map(|()| None),
        }
    }

    fn apply(&mut self, updates: &[ScanoutUpdate<'_>], disabled: &[u32]) -> FsResult<()> {
        if self.failed() {
            return Err(Errno::EIO);
        }
        let first_new = self.native.len();
        self.reserve_batch(updates)?;
        let result = self.submit_batch(updates, first_new).and_then(|accepted| {
            for &head in disabled {
                self.control
                    .as_ref()
                    .unwrap()
                    .set_scanout(head, 0, (0, 0), None)?;
                self.disabled |= 1 << head;
                self.active_resources[head as usize] = 0;
                #[cfg(feature = "virtio-gpu-virgl")]
                {
                    self.shown[head as usize] = None;
                }
            }
            Ok(accepted)
        });
        if self.finish_runtime(result)? {
            Ok(())
        } else {
            Err(Errno::EINVAL)
        }
    }

    #[cfg(feature = "framebuffer")]
    fn show_console(&mut self) -> FsResult<bool> {
        let (Some(console), Some(queue)) = (&mut self.console, self.control.clone()) else {
            return Ok(false);
        };
        if queue.is_dead() || self.host[0].is_none() {
            return Ok(false);
        }
        let active = self.active_resources[0] == CONSOLE_RESOURCE;
        // Cleared first: what is drawn during the copy comes with the next one.
        if !super::framebuffer::CHANGED.swap(false, Ordering::AcqRel) && active {
            return Ok(true);
        }
        let result = console.submit(&queue, console.rect()).and_then(|()| {
            if !active {
                console.restore(&queue)?;
                self.active_resources[0] = CONSOLE_RESOURCE;
            }
            Ok(())
        });
        self.finish_runtime(result).map(|()| true)
    }

    fn destroy_scanout(&mut self, head: u32, handle: u32) -> FsResult<()> {
        let queue = self.control.clone().ok_or(Errno::EIO)?;
        if let Some(index) = self
            .native
            .iter()
            .position(|resource| (resource.head, resource.handle) == (head, handle))
        {
            let result = queue.destroy_2d(self.native[index].id);
            self.finish_runtime(result)?;
            self.native.swap_remove(index);
        }
        Ok(())
    }

    fn release_scanout(&mut self, head: u32) -> FsResult<()> {
        if self.failed() {
            return Err(Errno::EIO);
        }
        let result = self.restore_legacy(head);
        self.finish_runtime(result)
    }

    fn present(&mut self, head: u32, rect: Rect) -> FsResult<()> {
        let queue = self.control.clone().ok_or(Errno::EIO)?;
        let output = self
            .legacy
            .iter_mut()
            .find(|output| output.head == head)
            .ok_or(Errno::EINVAL)?;
        let result = output.submit(&queue, rect).and_then(|()| {
            let index = head as usize;
            if self.host[index].is_some() && self.active_resources[index] != output.id {
                output.restore(&queue)?;
                self.active_resources[index] = output.id;
            }
            Ok(())
        });
        self.finish_runtime(result)
    }
}

/// Tasks run now, so waiting for an adapter no longer blocks the processor.
pub fn start_workers() {
    queue::set_running();
    #[cfg(feature = "virtio-gpu-virgl")]
    render::start_workers();
}

pub fn matches(device: &PciDevice) -> bool {
    device.vendor == 0x1af4
        && device.device_id == 0x1050
        && device.class == 0x03
        // One with VGA has the text console, which can only move to pixels.
        && (device.subclass == 0x80 || cfg!(feature = "framebuffer") && device.subclass == 0)
}

/// Where the firmware's screen can be, if the text console is on this adapter.
#[cfg(feature = "framebuffer")]
fn console_screen(device: &PciDevice) -> Option<core::ops::Range<u64>> {
    let Some(Bar::Memory { address, size, .. }) = device.bars[0] else {
        return None;
    };
    let end = address.checked_add(size)?;
    // Without a framebuffer the console is VGA text.
    (device.subclass == 0 && (fb::console_inside(address, end) || !fb::has_console()))
        .then_some(address..end)
}

#[cfg(not(feature = "framebuffer"))]
fn console_screen(_device: &PciDevice) -> Option<core::ops::Range<u64>> {
    None
}

/// The adapter that the text console is on.
#[cfg(feature = "framebuffer")]
static VGA: IrqSpinMutex<Option<Transport>> = IrqSpinMutex::new(None);

/// Move the text console from the VGA of the adapter to its first scanout.
#[cfg(feature = "framebuffer")]
fn move_console(screen: core::ops::Range<u64>, transport: Transport, mode: Mode) {
    use crate::boot::boot_info::{FramebufferInfo, PixelFormat};
    fb::console_left(screen.start, screen.end);
    *VGA.lock() = Some(transport);
    let info = FramebufferInfo {
        firmware_gop: false,
        base_addr: mode.physical,
        size: mode.size(),
        width: mode.width,
        height: mode.height,
        stride: mode.width,
        pixel_format: PixelFormat::Bgr,
    };
    super::console::attach_memory(info, mode.mapped);
    crate::kinfo!("virtio-gpu: text console on {}x{}", mode.width, mode.height);
}

/// The fatal path: a reset turns the adapter into a VGA card again. That needs
/// no request, which could wait for a lock or for memory.
#[cfg(feature = "framebuffer")]
pub fn show_console_for_panic() {
    if let Some(transport) = VGA.try_lock().and_then(|mut vga| vga.take())
        && transport.stop()
    {
        super::console::back_to_firmware();
    }
}

pub fn probe(device: &PciDevice) -> Result<(), &'static str> {
    #[cfg(feature = "framebuffer")]
    let screen = console_screen(device);
    #[cfg(feature = "framebuffer")]
    if screen.is_some() && crate::cmdline::params().get("saeos.console") == Some("boot") {
        return Err("the text console stays on this adapter");
    }
    let gpu = Gpu::initialize(device)?;
    #[cfg(feature = "user-test")]
    let gpu = {
        let mut gpu = gpu;
        let params = crate::cmdline::params();
        #[cfg(feature = "virtio-gpu-virgl")]
        if params.flag("saeos.test.virgl") && gpu.render.is_some() {
            virgl::check_offscreen(&mut gpu)?;
            crate::serial_println!("virgl: {} red and green readbacks PASS", device.address);
        }
        if params.get("saeos.test.fb-fail").and_then(fb::parse_address) == Some(device.address) {
            gpu.control.as_ref().unwrap().truncate_next();
        }
        if params
            .get("saeos.test.gpu-fail")
            .and_then(fb::parse_address)
            == Some(device.address)
        {
            gpu.truncate_on_head = Some(1);
        }
        gpu.delay_async = params
            .get("saeos.test.gpu-delay")
            .and_then(fb::parse_address)
            == Some(device.address);
        gpu.fail_batch_reserve = params
            .get("saeos.test.gpu-reserve-fail")
            .and_then(fb::parse_address)
            == Some(device.address);
        gpu
    };
    let modes: Vec<_> = gpu
        .legacy
        .iter()
        .map(|output| {
            let frames = output.staging.scattered_frames().map(|frames| {
                let addrs: Vec<u64> = frames.iter().map(|f| f.0).collect();
                alloc::sync::Arc::<[u64]>::from(addrs)
            });
            (output.head, output.mode, frames)
        })
        .collect();
    let host = gpu.host;
    #[cfg(feature = "framebuffer")]
    let console = screen
        .zip(gpu.control.as_ref().map(|queue| queue.transport))
        .zip(gpu.console.as_ref().map(|console| console.mode));
    #[cfg(feature = "virtio-gpu-virgl")]
    let render = gpu.render.clone();
    let registered = fb::register_gpu(
        device.address,
        "VirtIO GPU",
        &modes,
        &[(1024, 768), (1280, 720)],
        Box::new(gpu),
        host,
    );
    if !registered {
        return Err("duplicate VirtIO GPU display");
    }
    #[cfg(feature = "framebuffer")]
    if let Some(((screen, transport), mode)) = console {
        move_console(screen, transport, mode);
    }
    #[cfg(feature = "virtio-gpu-virgl")]
    if let Some(render) = render {
        render.register();
    }
    Ok(())
}
