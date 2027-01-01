//! The parts of Linux's DRM and DMA-BUF interface that all render nodes share,
//! as in libdrm 2.4.124.
#![allow(dead_code)]

// Core DRM ioctl numbers (x86_64 Linux encoding, type 'd' = 0x64).
pub const DRM_IOCTL_VERSION: u64 = 0xc040_6400;
pub const DRM_IOCTL_GEM_CLOSE: u64 = 0x4008_6409;
pub const DRM_IOCTL_GET_CAP: u64 = 0xc010_640c;
pub const DRM_IOCTL_AUTH_MAGIC: u64 = 0x4004_6411;
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: u64 = 0xc00c_642d;
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: u64 = 0xc00c_642e;
pub const DRM_IOCTL_SYNCOBJ_CREATE: u64 = 0xc008_64bf;
pub const DRM_IOCTL_SYNCOBJ_DESTROY: u64 = 0xc008_64c0;
pub const DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: u64 = 0xc010_64c1;
pub const DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: u64 = 0xc010_64c2;
pub const DRM_IOCTL_SYNCOBJ_WAIT: u64 = 0xc028_64c3;
/// Before Linux 6.6, the wait requests had no deadline hint.
pub const DRM_IOCTL_SYNCOBJ_WAIT_OLD: u64 = 0xc020_64c3;
pub const DRM_IOCTL_SYNCOBJ_RESET: u64 = 0xc010_64c4;
pub const DRM_IOCTL_SYNCOBJ_SIGNAL: u64 = 0xc010_64c5;
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: u64 = 0xc030_64ca;
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT_OLD: u64 = 0xc028_64ca;
pub const DRM_IOCTL_SYNCOBJ_QUERY: u64 = 0xc018_64cb;
pub const DRM_IOCTL_SYNCOBJ_TRANSFER: u64 = 0xc020_64cc;
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL: u64 = 0xc018_64cd;
pub const DRM_IOCTL_SYNCOBJ_EVENTFD: u64 = 0xc018_64cf;

// Linux DMA-BUF ioctl numbers (type 'b' = 0x62).
pub const DMA_BUF_IOCTL_SYNC: u64 = 0x4008_6200;
pub const DMA_BUF_SET_NAME_A: u64 = 0x4004_6201;
pub const DMA_BUF_SET_NAME_B: u64 = 0x4008_6201;
pub const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: u64 = 0xc008_6202;
pub const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: u64 = 0x4008_6203;
pub const DMA_BUF_SYNC_RW: u32 = 3;
pub const DMA_BUF_SYNC_END: u64 = 4;

// Linux sync file ioctl numbers (type '>' = 0x3e).
pub const SYNC_IOC_MERGE: u64 = 0xc030_3e03;
pub const SYNC_IOC_FILE_INFO: u64 = 0xc038_3e04;

// DRM PRIME capabilities & fourcc/modifier constants for linear scanout import.
pub const DRM_PRIME_CAP_IMPORT: u64 = 1;
pub const DRM_PRIME_CAP_EXPORT: u64 = 2;
pub const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258; // 'XR24'
pub const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241; // 'AR24'
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;

// Core DRM capabilities.
pub const DRM_CAP_PRIME: u64 = 5;
pub const DRM_CAP_SYNCOBJ: u64 = 19;
pub const DRM_CAP_SYNCOBJ_TIMELINE: u64 = 20;

// Syncobj flags.
pub const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE: u32 = 1 << 2;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE: u32 = 1 << 3;
pub const DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED: u32 = 1 << 0;
/// For both directions between a handle and a file descriptor.
pub const DRM_SYNCOBJ_FD_SYNC_FILE: u32 = 1 << 0;

#[inline]
pub fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
pub fn read_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
pub fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
pub fn read_i64(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
pub fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_i32(buf: &mut [u8], off: usize, v: i32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
