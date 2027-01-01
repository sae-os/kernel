//! The kernel's filesystem instance: the global VFS, boot-time mounts, and
//! the file API on behalf of the current process.

use super::devfs::DevFs;
use super::errno::{Errno, FsResult};
use super::file::{Fd, FileTable, OpenFlags, Whence};
use super::initramfs;
use super::inode::{DirEntry, FileSystem, Stat};
#[cfg(feature = "procfs")]
use super::procfs::{Generator, ProcFs};
use super::ramfs::RamFs;
#[cfg(feature = "sysfs")]
use super::sysfs::{Entry, SysFs};
use super::vfs::Vfs;
use crate::boot::boot_info::{BootInfo, DisplayMode, PhysicalRange};
#[cfg(feature = "sysfs")]
use crate::drivers::{fb, pci};
use crate::mm::PhysAddr;
use crate::mm::paging::phys_to_virt;
#[cfg(any(feature = "sysfs", feature = "live-media", feature = "procfs"))]
use alloc::format;
#[cfg(feature = "sysfs")]
use alloc::string::String;
use alloc::sync::Arc;
#[cfg(feature = "sysfs")]
use alloc::vec;
use alloc::vec::Vec;

pub static VFS: Vfs = Vfs::new();

static INITRAMFS_LOADED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Whether the bootloader handed over an initramfs (`init` says so when it
/// finds no program to run).
pub fn initramfs_loaded() -> bool {
    INITRAMFS_LOADED.load(core::sync::atomic::Ordering::Relaxed)
}

/// Mount ramfs at `/` and unpack every initramfs archive the bootloader
/// loaded into it (later archives override earlier files), then hand their
/// memory back. Needs the page heap: initramfs files are each one allocation,
/// and the static heap (10 MiB) could not hold a large one.
pub fn init(boot_info: &BootInfo) {
    assert!(
        crate::mm::heap::page_heap_enabled(),
        "fs::init before the page heap (mm::finish_boot)"
    );
    let usable_frames = crate::mm::frame::stats().usable_frames;
    super::cache::init_memory_budget(usable_frames as usize);
    let root = RamFs::with_limit(super::ramfs::root_limit(usable_frames * 4096));
    VFS.mount("/", root.clone()).expect("mount ramfs at /");
    let archives: Vec<PhysicalRange> = boot_info.initramfs.iter().flatten().copied().collect();
    if archives.is_empty() {
        crate::kwarn!("fs: no initramfs; / starts empty");
    } else {
        INITRAMFS_LOADED.store(true, core::sync::atomic::Ordering::Relaxed);
    }
    for range in archives {
        // Bootloader memory is ordinary RAM, reachable through the direct map.
        let archive = unsafe {
            core::slice::from_raw_parts(
                phys_to_virt(PhysAddr(range.start)).0 as *const u8,
                (range.end - range.start) as usize,
            )
        };
        match initramfs::unpack(&root.root(), archive) {
            Ok(unpacked) => {
                crate::kinfo!(
                    "fs: initramfs at {:#x}: {} files, {} bytes",
                    range.start,
                    unpacked.files,
                    unpacked.bytes
                );
                for (path, error, size) in &unpacked.skipped {
                    crate::kerror!(
                        "fs: initramfs: /{} ({} KiB) not unpacked: {:?}",
                        path,
                        size.div_ceil(1024),
                        error
                    );
                }
            }
            Err(error) => {
                crate::kerror!("fs: initramfs at {:#x} rejected: {:?}", range.start, error)
            }
        }
    }
    let held = crate::mm::frame::held_frames();
    crate::mm::release_initramfs();
    let released = held - crate::mm::frame::held_frames();
    if released != 0 {
        crate::kinfo!("fs: released {} KiB of initramfs memory", released * 4);
    }
    if !crate::exec::eager_requested() {
        crate::mm::image::init(usable_frames);
    }
}

/// Mount device and kernel filesystems after PCI probes and framebuffer numbering.
pub fn mount_devices(boot_info: &BootInfo) {
    let display = cfg!(any(
        feature = "keyboard",
        feature = "usb-keyboard",
        feature = "gpm"
    )) && match boot_info.display {
        DisplayMode::VgaText { .. } => cfg!(feature = "vga-text"),
        DisplayMode::GopFramebuffer(_) => cfg!(feature = "framebuffer"),
    };
    let params = crate::cmdline::params();
    let shared = match params.get("saeos.tty") {
        Some("shared") => true,
        Some("split") | None => false,
        Some(mode) => {
            crate::kwarn!(
                "fs: unknown saeos.tty mode {:?}; using split terminals",
                mode
            );
            false
        }
    } || (cfg!(feature = "kernel-shell") && params.flag("saeos.kshell"));
    mount_pseudo(
        "/dev",
        DevFs::with_terminals(shared, display, cfg!(feature = "serial")),
    );
    mount_pseudo("/dev/shm", super::ramfs::RamFs::shared_memory());
    #[cfg(feature = "sysfs")]
    mount_pseudo("/sys", sysfs());
    #[cfg(feature = "procfs")]
    mount_pseudo(
        "/proc",
        ProcFs::with_dynamic(
            {
                let files: Vec<(&'static str, Generator)> = alloc::vec![
                    ("cmdline", generator(proc_cmdline)),
                    ("cpuinfo", generator(crate::arch::x86_64::smp::proc_text)),
                    (
                        "interrupts",
                        generator(crate::arch::x86_64::vectors::proc_text)
                    ),
                    ("meminfo", generator(proc_meminfo)),
                    ("loadavg", generator(super::proc_system::loadavg)),
                    ("stat", generator(super::proc_system::stat)),
                    ("uptime", generator(super::proc_system::uptime)),
                    #[cfg(feature = "user-test")]
                    (
                        "dynamic-stats",
                        generator(crate::mm::address_space::dynamic_stats)
                    ),
                    ("mounts", generator(proc_mounts)),
                    ("fb", generator(crate::drivers::fb::proc_text)),
                    #[cfg(feature = "iommu")]
                    ("iommu", generator(crate::arch::x86_64::iommu::proc_text)),
                    ("pci", generator(crate::drivers::pci::proc_text)),
                    (
                        "pci-drivers",
                        generator(crate::drivers::pci::proc_text_with_drivers),
                    ),
                    ("sound", generator(crate::sound::proc_text)),
                    #[cfg(feature = "net")]
                    ("netcfg", generator(crate::net::status)),
                ];
                let entries: Vec<_> = files
                    .into_iter()
                    .map(|(name, read)| (name, super::procfs::Entry::File(read)))
                    .chain(cfg!(feature = "kmsg").then_some((
                        "kmsg",
                        super::procfs::Entry::Custom {
                            mode: 0o400,
                            create: |stat| Arc::new(super::kmsg::ProcKmsg(stat)),
                        },
                    )))
                    .collect();
                #[cfg(feature = "sysctl")]
                let mut settings = crate::sysctl::Registry::default();
                #[cfg(feature = "sysctl")]
                {
                    crate::klog::register_settings(&mut settings);
                    crate::pid::register_settings(&mut settings);
                }
                #[cfg(feature = "crypto-user-api")]
                let entries = entries
                    .into_iter()
                    .chain(crate::crypto::global().proc_entries_with(settings))
                    .collect();
                #[cfg(all(feature = "sysctl", not(feature = "crypto-user-api")))]
                let entries = entries
                    .into_iter()
                    .chain(core::iter::once(("sys", settings.into_entry())))
                    .collect();
                entries
            },
            Some(&super::proc_pid::Processes),
        ),
    );
}

#[cfg(feature = "sysfs")]
fn sysfs() -> Arc<SysFs> {
    let framebuffers = (0..fb::count())
        .map(|index| {
            let size = Entry::file(move || {
                let info = fb::screen_info(index)?;
                Ok(format!("{},{}\n", info.width, info.height).into_bytes())
            });
            let stride = Entry::file(move || {
                let info = fb::screen_info(index)?;
                Ok(format!("{}\n", info.stride).into_bytes())
            });
            (
                format!("fb{index}"),
                Entry::Directory(vec![
                    ("virtual_size".into(), size),
                    ("stride".into(), stride),
                ]),
            )
        })
        .collect();

    // The address, the driver, and the name of each render node.
    let renderers: Vec<_> = crate::drivers::drm::nodes()
        .into_iter()
        .zip(crate::drivers::drm::FIRST_MINOR..)
        .map(|(node, minor)| (node.address(), node.driver(), minor))
        .collect();

    let mut devices = pci::devices();
    devices.sort_unstable_by_key(|device| device.address);
    let pci_devices = devices
        .into_iter()
        .map(|device| {
            let address = device.address;
            let attribute = |show: fn(&pci::device::PciDevice) -> Vec<u8>| {
                Entry::file(move || {
                    let device =
                        pci::find(|device| device.address == address).ok_or(Errno::ENODEV)?;
                    Ok(show(&device))
                })
            };
            let subsys_raw = {
                use crate::drivers::pci::config::ConfigSpace;
                pci::config_space().read32(address, 0x2c)
            };
            let subsys_vendor = (subsys_raw & 0xffff) as u16;
            let subsys_device = (subsys_raw >> 16) as u16;
            let renderer = renderers
                .iter()
                .find(|(at, ..)| *at == address)
                .map(|&(_, driver, minor)| (driver, minor));
            let mut entries = vec![
                (
                    "vendor".into(),
                    attribute(|device| format!("0x{:04x}\n", device.vendor).into_bytes()),
                ),
                (
                    "device".into(),
                    attribute(|device| format!("0x{:04x}\n", device.device_id).into_bytes()),
                ),
                (
                    "subsystem_vendor".into(),
                    Entry::file(move || Ok(format!("0x{:04x}\n", subsys_vendor).into_bytes())),
                ),
                (
                    "subsystem_device".into(),
                    Entry::file(move || Ok(format!("0x{:04x}\n", subsys_device).into_bytes())),
                ),
                (
                    "revision".into(),
                    attribute(|device| format!("0x{:02x}\n", device.revision).into_bytes()),
                ),
                (
                    "class".into(),
                    attribute(|device| {
                        format!(
                            "0x{:02x}{:02x}{:02x}\n",
                            device.class, device.subclass, device.prog_if
                        )
                        .into_bytes()
                    }),
                ),
                ("subsystem".into(), Entry::symlink("/sys/bus/pci")),
                (
                    "uevent".into(),
                    Entry::file(move || {
                        let d =
                            pci::find(|device| device.address == address).ok_or(Errno::ENODEV)?;
                        let driver_line = renderer
                            .map_or_else(String::new, |(driver, _)| format!("DRIVER={driver}\n"));
                        Ok(format!(
                            "{driver_line}PCI_CLASS={:02X}{:02X}{:02X}\nPCI_ID={:04X}:{:04X}\nPCI_SUBSYS_ID={:04X}:{:04X}\nPCI_SLOT_NAME=0000:{address}\n",
                            d.class,
                            d.subclass,
                            d.prog_if,
                            d.vendor,
                            d.device_id,
                            subsys_vendor,
                            subsys_device,
                        )
                        .into_bytes())
                    }),
                ),
            ];
            if let Some((_, minor)) = renderer {
                let name = format!("renderD{minor}");
                entries.push((
                    "drm".into(),
                    Entry::Directory(vec![(name, Entry::Directory(vec![]))]),
                ));
            }
            (format!("0000:{address}"), Entry::Directory(entries))
        })
        .collect();

    let mut class_entries = vec![("graphics".into(), Entry::Directory(framebuffers))];
    let mut root_entries = vec![];
    if !renderers.is_empty() {
        let nodes = renderers
            .iter()
            .map(|&(address, _, minor)| {
                let uevent = format!(
                    "MAJOR=226\nMINOR={minor}\nDEVNAME=dri/renderD{minor}\nDEVTYPE=drm_minor\n"
                );
                let node = vec![
                    (
                        "dev".into(),
                        Entry::file(move || Ok(format!("226:{minor}\n").into_bytes())),
                    ),
                    (
                        "uevent".into(),
                        Entry::file(move || Ok(uevent.clone().into_bytes())),
                    ),
                    (
                        "device".into(),
                        Entry::symlink(format!("/sys/bus/pci/devices/0000:{address}")),
                    ),
                ];
                (format!("renderD{minor}"), Entry::Directory(node))
            })
            .collect();
        class_entries.push(("drm".into(), Entry::Directory(nodes)));
        let numbers = renderers
            .iter()
            .map(|(.., minor)| {
                (
                    format!("226:{minor}"),
                    Entry::symlink(format!("/sys/class/drm/renderD{minor}")),
                )
            })
            .collect();
        root_entries.push((
            "dev".into(),
            Entry::Directory(vec![("char".into(), Entry::Directory(numbers))]),
        ));
    }

    root_entries.push(("class".into(), Entry::Directory(class_entries)));
    root_entries.push((
        "bus".into(),
        Entry::Directory(vec![(
            "pci".into(),
            Entry::Directory(vec![("devices".into(), Entry::Directory(pci_devices))]),
        )]),
    ));

    SysFs::new(root_entries)
}

#[cfg(feature = "procfs")]
fn generator(function: fn() -> Vec<u8>) -> Generator {
    Arc::new(function)
}

/// Create `path` (unless the initramfs did) and mount `filesystem` there.
fn mount_pseudo(path: &str, filesystem: Arc<dyn FileSystem>) {
    if VFS.stat(path).is_err()
        && let Err(error) = VFS.mkdir(path)
    {
        crate::kerror!("fs: cannot create {}: {}", path, error);
    }
    if let Err(error) = VFS.mount(path, filesystem) {
        crate::kerror!("fs: cannot mount {}: {}", path, error);
    }
}

/// `/proc/cmdline`: the command line and a newline, exactly as Linux.
#[cfg(feature = "procfs")]
fn proc_cmdline() -> Vec<u8> {
    let mut contents = Vec::from(crate::cmdline::raw().as_bytes());
    contents.push(b'\n');
    contents
}

/// `/proc/meminfo`: physical memory, in Linux's format (kB).
#[cfg(feature = "procfs")]
fn proc_meminfo() -> Vec<u8> {
    let stats = crate::mm::frame::stats();
    let cache = super::cache::stats();
    alloc::format!(
        "MemTotal: {:>8} kB\nMemFree:  {:>8} kB\nCached:   {:>8} kB\nDirty:    {:>8} kB\n",
        stats.usable_frames * 4,
        stats.free_frames * 4,
        cache.cached_pages * 4,
        cache.dirty_pages * 4
    )
    .into_bytes()
}

/// Honor optional `saeos.mount=/dev/vda:/work` kernel command line parameter
/// after the scheduler and interrupts are active.
#[cfg(feature = "ext2")]
pub fn auto_mount_cmdline() {
    let Some(spec) = crate::cmdline::params().get("saeos.mount") else {
        return;
    };
    let Some((source, target)) = spec.split_once(':') else {
        crate::kwarn!("fs: invalid saeos.mount={:?} (expected <dev>:<dir>)", spec);
        return;
    };
    let dev_inode = match VFS.lookup(source) {
        Ok(inode) => inode,
        Err(err) => {
            crate::kwarn!("fs: saeos.mount: cannot find {}: {}", source, err);
            return;
        }
    };
    let Some(device) = dev_inode.as_block_device() else {
        crate::kwarn!("fs: saeos.mount: {} is not a block device", source);
        return;
    };
    if let Err(err) = VFS.mkdir(target).or_else(|e| match e {
        Errno::EEXIST => Ok(()),
        other => Err(other),
    }) {
        crate::kwarn!("fs: saeos.mount: cannot create {}: {}", target, err);
        return;
    }
    match super::ext2::Ext2Fs::mount(device, false) {
        Ok(fs) => {
            if let Err(err) = VFS.mount(target, fs) {
                crate::kwarn!(
                    "fs: saeos.mount: mount {} on {} failed: {}",
                    source,
                    target,
                    err
                );
            } else {
                crate::kinfo!("fs: mounted {} (ext2) on {}", source, target);
            }
        }
        Err(err) => {
            crate::kwarn!("fs: saeos.mount: ext2 mount {} failed: {}", source, err);
        }
    }
}

/// `/proc/mounts`: `device mountpoint type options 0 0`, as Linux.
#[cfg(feature = "procfs")]
fn proc_mounts() -> Vec<u8> {
    let mut contents = alloc::string::String::new();
    for (path, name, read_only) in VFS.mounts() {
        let mode = if read_only { "ro" } else { "rw" };
        contents.push_str(&format!("{name} {path} {name} {mode} 0 0\n"));
    }
    contents.into_bytes()
}

/// The current task's process file table. Taken under a brief process-table
/// lock and released before any I/O, so file operations never run with
/// interrupts masked.
pub fn current_files() -> FsResult<Arc<FileTable>> {
    let task = crate::scheduler::current().ok_or(Errno::EBADF)?;
    let process = crate::scheduler::SCHEDULER
        .lock()
        .task(task)
        .and_then(|task| task.process_id)
        .ok_or(Errno::EBADF)?;
    crate::scheduler::PROCESSES
        .lock()
        .process(process)
        .map(|process| process.files.clone())
        .ok_or(Errno::EBADF)
}

pub fn open(path: &str, flags: OpenFlags) -> FsResult<Fd> {
    VFS.open(&*current_files()?, path, flags)
}

pub fn close(fd: Fd) -> FsResult<()> {
    VFS.close(&*current_files()?, fd)
}

pub fn read(fd: Fd, buf: &mut [u8]) -> FsResult<usize> {
    VFS.read(&*current_files()?, fd, buf)
}

pub fn write(fd: Fd, buf: &[u8]) -> FsResult<usize> {
    VFS.write(&*current_files()?, fd, buf)
}

pub fn lseek(fd: Fd, offset: i64, whence: Whence) -> FsResult<u64> {
    VFS.lseek(&*current_files()?, fd, offset, whence)
}

pub fn fstat(fd: Fd) -> FsResult<Stat> {
    VFS.fstat(&*current_files()?, fd)
}

pub fn readdir(fd: Fd) -> FsResult<Vec<DirEntry>> {
    VFS.readdir(&*current_files()?, fd)
}

pub fn stat(path: &str) -> FsResult<Stat> {
    VFS.stat(path)
}

pub fn mkdir(path: &str) -> FsResult<()> {
    VFS.mkdir(path)
}

pub fn unlink(path: &str) -> FsResult<()> {
    VFS.unlink(path)
}

pub fn rmdir(path: &str) -> FsResult<()> {
    VFS.rmdir(path)
}

pub fn rename(old: &str, new: &str) -> FsResult<()> {
    VFS.rename(old, new)
}

/// Match the boot image ID before opening a live filesystem. Keep /dev,
/// /proc, /sys and writable session directories on the original mounts.
#[cfg(feature = "live-media")]
pub fn mount_live(id: &str) -> FsResult<()> {
    use super::iso9660::Volume;
    use super::squashfs::SquashFs;
    let devices = super::block::registered_devices();
    let (name, volume) = match Volume::find_live(id, devices.clone()) {
        #[cfg(feature = "exfat")]
        Err(Errno::ENOENT) => super::exfat::find_live(id, devices)?,
        found => found?,
    };
    let root = SquashFs::mount(Arc::new(volume.file("SAEOS/ROOT.SQF")?))?;
    let mut mounts = Vec::new();
    for dir in ["bin", "sbin", "lib", "lib64", "usr", "opt", "etc"] {
        match root.subtree(dir) {
            Ok(tree) => mounts.push((format!("/{dir}"), tree)),
            Err(Errno::ENOENT) => continue,
            Err(e) => return Err(e),
        }
    }
    if mounts.is_empty() {
        return Err(Errno::ENOENT);
    }
    for (path, tree) in mounts {
        match VFS.mkdir(&path) {
            Ok(()) | Err(Errno::EEXIST) => (),
            Err(e) => return Err(e),
        }
        VFS.mount(&path, tree)?;
    }
    crate::kinfo!("live: mounted SquashFS from {} (media {})", name, id);
    Ok(())
}
