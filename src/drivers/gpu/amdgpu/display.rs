//! Native HDMI scanout. Only the presentation worker owns live hardware.
use super::{
    atombios::{AtomBios, HdmiRoute},
    gart::{Res, Session},
    *,
};
use crate::{
    drivers::fb,
    fs::{Errno, FsResult},
};
use alloc::boxed::Box;

const SIZE: (u32, u32) = (1280, 720);
struct Output {
    s: Session<'static>,
    layout: inventory::Layout,
    rom: Vec<u8>,
    atom: AtomBios,
    route: HdmiRoute,
    mode: Option<edid::DisplayMode>,
    active: Option<dce::ActivePipe>,
    handler: Option<ih::Handler>,
    invalid_since: Option<u64>,
    dma: bool,
    failed: bool,
    release: bool,
    link: link::Link,
}

impl Output {
    fn detect(&mut self) {
        self.mode = None;
        if !self.link.connected {
            return;
        }
        let clk = u32::from(self.atom.firmware_info.core_ref_clk_10khz) * 10;
        if let Ok((_, _, m)) = hdmi::probe_edid_and_mode(&self.s.regs, &self.route, clk)
            && (m.width, m.height, m.pixel_clock_khz, m.interlaced) == (1280, 720, 74250, false)
            && (59_800..=60_200).contains(&m.refresh_mhz())
            && hdmi::plan_for_mode(&self.layout, &m).is_ok()
        {
            self.mode = Some(m);
        }
    }
    fn host(&self) -> fb::HostOutputs {
        let mut host: fb::HostOutputs = Default::default();
        host[0] = self.mode.map(|_| SIZE);
        host
    }
    fn blank(&mut self) -> Res<()> {
        if let Some(mut pipe) = self.active.take() {
            pipe.teardown(&self.s, &self.rom, &self.atom)?;
            dce::verify_guard_pages(&mut self.s, &pipe.layout)?;
            crate::kinfo!("amdgpu: display blank guards=ok");
        }
        Ok(())
    }
    fn stop(&mut self) -> Res<()> {
        self.release = false;
        let mut result = self.blank();
        if let Some(handler) = self.handler.take() {
            let mask = ddc::hpd_ack_and_rearm(&self.s.regs, &self.route, false);
            let stop = handler.stop_display(&self.s);
            result = result.and(mask.map(|_| ())).and(stop.map(|_| ()));
        }
        if self.dma {
            if let Err(e) = self.s.shutdown() {
                let _ = self.s.master(false);
                panic!("Polaris DMA quarantine: {}", e);
            }
            self.dma = false;
            crate::kinfo!("amdgpu: display release bm=0 pending=0 status={:?}", result);
        }
        result
    }
    fn poll(&mut self) -> Res<()> {
        if self.release {
            self.stop()?;
        }
        // An invalid sample is never a plug event. While blank, allow the
        // sink to settle without touching any display programming registers.
        let now = crate::time::now_ns();
        let high = match ddc::hpd_sense(&self.s.regs, &self.route) {
            Ok(level) => {
                self.invalid_since = None;
                level
            }
            Err(e) if self.active.is_none() => {
                if self.invalid_since.is_none() {
                    crate::kinfo!("amdgpu: retrying unavailable HPD sample");
                }
                if now.saturating_sub(*self.invalid_since.get_or_insert(now)) < 1_000_000_000 {
                    return Ok(());
                }
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        if let Some(h) = &mut self.handler {
            h.drain_display(&self.s)?;
            if h.take_hpd_pending() {
                ddc::hpd_ack_and_rearm(&self.s.regs, &self.route, true)?;
            }
        }
        if let Some(pipe) = &self.active {
            pipe.check_health(&self.s)?;
        }
        if self.link.changed(high, now) {
            // A physical edge can interrupt PCI access. Retire the old DMA
            // session before the sink returns and republish GART on first use.
            self.stop()?;
            self.detect();
            crate::kinfo!(
                "amdgpu: HDMI connected={} supported={}",
                high,
                self.mode.is_some()
            );
        }
        Ok(())
    }
    fn stage(
        s: &mut Session<'_>,
        scan: &scanout::ScanoutLayout,
        index: usize,
        u: &fb::ScanoutUpdate<'_>,
    ) -> Res<()> {
        let base = scan.buffer_addr(index).gpu_addr;
        if scan.pitch_bytes != u.mode.stride {
            return Err("invalid scanout pitch");
        }
        for (off, len) in scanout::ChunkIter::new(u.mode.size() as u64, 65536)? {
            s.src.sync_for_cpu();
            u.pixels
                .stage(off as usize, &mut s.src.as_mut_slice()[..len]);
            s.src.sync_for_device();
            sdma::copy_polled(s, packets::SRC, base + off, len)?;
        }
        Ok(())
    }
    fn draw(&mut self, u: &fb::ScanoutUpdate<'_>) -> Res<()> {
        if self.release {
            self.stop()?;
        }
        let s = &mut self.s;
        if self.active.is_none() {
            let mode = self.mode.ok_or("no HDMI mode")?;
            let scan = hdmi::plan_for_mode(&self.layout, &mode)?;
            if !self.dma {
                dce::assert_all_crtcs_idle(s)?;
                s.master(false)?;
                self.dma = true;
                s.setup(&self.layout)?;
                s.master(true)?;
            }
            dce::init_guard_pages(s, &scan)?;
            Self::stage(s, &scan, 0, u)?;
            if self.handler.is_none() {
                self.handler = Some(ih::Handler::start_display(s, self.route.hpd_index, false)?);
                ddc::hpd_arm_irq(&s.regs, &self.route, true)?;
            }
            self.active = Some(dce::ActivePipe::enable(
                s, &self.rom, &self.atom, self.route, mode, scan,
            )?);
            self.active.as_mut().unwrap().enable_vblank_pflip_irqs(s)?;
        }
        let pipe = self.active.as_mut().unwrap();
        let h = self.handler.as_mut().unwrap();
        let next = pipe.active_buf ^ 1;
        Self::stage(s, &pipe.layout, next, u)?;
        if !pipe.flip_vsync(s, h, next, false)? {
            return Err("flip aborted");
        }
        pipe.check_health(s)
    }
    fn fail(&mut self, e: &'static str) -> Errno {
        crate::kerror!("amdgpu: display failed: {}", e);
        self.failed = true;
        let _ = self.stop();
        Errno::EIO
    }
}
impl fb::GpuDriver for Output {
    fn failed(&self) -> bool {
        self.failed
    }
    fn enabled_heads(&self) -> u32 {
        u32::from(self.active.is_some() && !self.release)
    }
    fn topology(&mut self) -> FsResult<Option<fb::HostOutputs>> {
        if self.failed {
            return Err(Errno::EIO);
        }
        self.poll().map_err(|e| self.fail(e))?;
        Ok(Some(self.host()))
    }
    fn present(&mut self, _: u32, _: fb::Rect) -> FsResult<()> {
        Err(Errno::EOPNOTSUPP)
    }
    fn destroy_scanout(&mut self, _: u32, _: u32) -> FsResult<()> {
        Ok(())
    }
    fn release_scanout(&mut self, _: u32) -> FsResult<()> {
        // Seat release runs under the controller lock. Retire on the next worker tick.
        self.release = true;
        Ok(())
    }
    fn apply(&mut self, updates: &[fb::ScanoutUpdate<'_>], disabled: &[u32]) -> FsResult<()> {
        if self.failed {
            return Err(Errno::EIO);
        }
        if updates.is_empty() && disabled == [0] {
            return self.release_scanout(0);
        }
        let [u] = updates else {
            return Err(Errno::EINVAL);
        };
        if !disabled.is_empty()
            || u.head != 0
            || (u.mode.width, u.mode.height) != SIZE
            || u.mode.stride != 5120
        {
            return Err(Errno::EINVAL);
        }
        if self.mode.is_none() || self.link.unstable() {
            return Err(Errno::EAGAIN);
        }
        let start = crate::time::now_ns();
        let result = self.draw(u).map_err(|e| self.fail(e));
        if result.is_ok()
            && self
                .handler
                .as_ref()
                .is_some_and(|h| h.display_counters().pflip == 1)
        {
            crate::kinfo!(
                "amdgpu: first display flip latched elapsed_us={}",
                (crate::time::now_ns() - start) / 1000
            );
        }
        result
    }
}

pub(super) fn register(
    device: &PciDevice,
    layout: inventory::Layout,
    rom: Vec<u8>,
    atom: AtomBios,
) -> Res<()> {
    let route = atom.resolve_hdmi_route()?;
    let s = gart::prepare(device, &layout, Mode::Display)?;
    dce::assert_all_crtcs_idle(&s)?;
    ddc::hpd_init(&s.regs, &route)?;
    let connected = ddc::hpd_sense(&s.regs, &route)?;
    let mut output = Output {
        s,
        layout,
        rom,
        atom,
        route,
        mode: None,
        active: None,
        handler: None,
        invalid_since: None,
        dma: false,
        failed: false,
        release: false,
        link: link::Link::new(connected),
    };
    output.detect();
    let host = output.host();
    let mode = fb::Mode {
        physical: 0,
        mapped: 0,
        width: 1280,
        height: 720,
        stride: 5120,
        order: fb::PixelOrder::Bgrx,
        write_combining: false,
    };
    if !fb::register_gpu(
        device.address,
        "Polaris HDMI",
        &[(0, mode, None)],
        &[SIZE],
        Box::new(output),
        host,
    ) {
        return Err("display registration failed");
    }
    crate::kinfo!(
        "amdgpu: {} native HDMI registered mode={:?}",
        device.address,
        host[0]
    );
    Ok(())
}
