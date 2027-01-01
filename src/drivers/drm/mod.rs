//! Render nodes: `/dev/dri/renderD128` and up, with what their drivers share.

pub(crate) mod abi;
pub(crate) mod sync;
pub(crate) mod syncobj;

use crate::drivers::pci::config::Address;
use crate::fs::inode::UserIo;
use crate::fs::{Errno, FsResult, Inode, Stat};
use crate::sync::SpinMutex;
use abi::{read_u32, read_u64, write_i32, write_u64};
use alloc::sync::Arc;
use alloc::vec::Vec;

/// Linux's device number of a render node is this and its index.
pub const FIRST_MINOR: u32 = 128;

/// A GPU that programs can render with.
pub(crate) trait RenderNode: Send + Sync {
    /// The name of the Linux driver whose interface this is.
    fn driver(&self) -> &'static str;
    fn address(&self) -> Address;
    fn open(&self, stat: Stat) -> FsResult<Arc<dyn Inode>>;
}

static NODES: SpinMutex<Vec<Arc<dyn RenderNode>>> = SpinMutex::new(Vec::new());

/// Nodes keep the order in which their devices were found.
pub(crate) fn register(node: Arc<dyn RenderNode>) {
    NODES.lock().push(node);
}

pub(crate) fn nodes() -> Vec<Arc<dyn RenderNode>> {
    NODES.lock().clone()
}

pub(crate) fn open(index: usize, stat: Stat) -> FsResult<Arc<dyn Inode>> {
    let node = NODES.lock().get(index).cloned().ok_or(Errno::ENODEV)?;
    node.open(stat)
}

pub(crate) fn read<const N: usize>(io: &dyn UserIo, address: u64) -> FsResult<[u8; N]> {
    let mut bytes = [0; N];
    io.read_user(address, &mut bytes)?;
    Ok(bytes)
}

/// Read a structure that has grown over time. Fields that the program does not
/// know are zero. The size is part of the request number.
#[cfg_attr(not(feature = "virtio-gpu-virgl"), allow(dead_code))]
pub(crate) fn read_grown<const N: usize>(
    io: &dyn UserIo,
    address: u64,
    request: u64,
    smallest: usize,
) -> FsResult<[u8; N]> {
    let size = (request >> 16) as usize & 0x3fff;
    if size < smallest {
        return Err(Errno::EINVAL);
    }
    let mut bytes = [0; N];
    io.read_user(address, &mut bytes[..size.min(N)])?;
    Ok(bytes)
}

pub(crate) fn version(
    arg: u64,
    io: &dyn UserIo,
    version: [i32; 3],
    name: &[u8],
    date: &[u8],
    description: &[u8],
) -> FsResult<()> {
    // struct drm_version: three numbers@0, then a length and a pointer for the
    // name@16, the date@32, and the description@48
    let mut reply = read::<64>(io, arg)?;
    for (i, number) in version.into_iter().enumerate() {
        write_i32(&mut reply, i * 4, number);
    }
    for (at, text) in [(16, name), (32, date), (48, description)] {
        let (room, pointer) = (read_u64(&reply, at), read_u64(&reply, at + 8));
        if pointer != 0 {
            io.write_user(pointer, &text[..text.len().min(room as usize)])?;
        }
        write_u64(&mut reply, at, text.len() as u64);
    }
    io.write_user(arg, &reply)
}

/// A request to turn a buffer into a file.
pub(crate) struct PrimeExport {
    pub handle: u32,
    flags: u32,
    arg: u64,
}

impl PrimeExport {
    const CLOEXEC: u32 = 0o200_0000;
    const RDWR: u32 = 2;

    pub fn read(io: &dyn UserIo, arg: u64) -> FsResult<Self> {
        // struct drm_prime_handle: handle@0, flags@4, fd@8
        let request = read::<12>(io, arg)?;
        let flags = read_u32(&request, 4);
        if flags & !(Self::CLOEXEC | Self::RDWR) != 0 {
            return Err(Errno::EINVAL);
        }
        Ok(Self {
            handle: read_u32(&request, 0),
            flags,
            arg,
        })
    }

    pub fn finish(self, io: &dyn UserIo, file: Arc<dyn Inode>) -> FsResult<()> {
        let fd = io.insert_fd(
            file,
            self.flags & Self::CLOEXEC != 0,
            self.flags & Self::RDWR != 0,
        )?;
        io.write_user(self.arg + 8, &fd.to_ne_bytes())
    }
}
