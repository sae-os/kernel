//! Native local IPC using the x86-64 UNIX socket and ancillary-data layouts.
use super::{Context, UserMemory, fd};
use crate::fs::file::OpenFile;
use crate::fs::local::{MAX_MESSAGE, PeerCred, Socket};
use crate::fs::shm::{SHM_MAX, SharedMemory};
use crate::fs::{Errno, FsResult, Inode, OpenFlags};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;

const UNIX: u64 = 1;
const NONBLOCK: u64 = 0x800;
const CLOEXEC: u64 = 0x80000;
const DONTWAIT: u64 = 0x40;
pub(super) const NOSIGNAL: u64 = 0x4000;
const CMSG_CLOEXEC: u64 = 0x4000_0000;
const CONTROL_TRUNCATED: u32 = 8;
const MAX_CONTROL_LEN: usize = 256;
const SOL_SOCKET: u64 = 1;
const SO_TYPE: u64 = 3;
const SO_ERROR: u64 = 4;
const SO_PEERCRED: u64 = 17;
const MFD_CLOEXEC: u64 = 1;
const MFD_ALLOW_SEALING: u64 = 2;

fn caller_cred<M: UserMemory>(ctx: &Context<M>) -> PeerCred {
    let creds = ctx.process.credentials();
    PeerCred {
        pid: ctx.process.getpid() as u32,
        uid: creds.uid,
        gid: creds.gid,
    }
}

fn flags(flags: u64) -> OpenFlags {
    let mut open = OpenFlags::READ_WRITE;
    if flags & NONBLOCK != 0 {
        open = open | OpenFlags::NONBLOCK;
    }
    if flags & CLOEXEC != 0 {
        open = open | OpenFlags::CLOEXEC;
    }
    open
}

fn socket_file<M: UserMemory>(ctx: &Context<M>, number: u64) -> FsResult<Arc<OpenFile>> {
    let file = ctx.files.get(fd(number)?)?;
    if !file.inode.as_any().is::<Socket>() {
        return Err(Errno::ENOTSOCK);
    }
    Ok(file)
}

pub fn is_socket<M: UserMemory>(ctx: &Context<M>, number: u64) -> bool {
    socket_file(ctx, number).is_ok()
}

pub fn socket<M: UserMemory>(ctx: &Context<M>, kind: u64, protocol: u64) -> FsResult<u64> {
    if kind & !(NONBLOCK | CLOEXEC) != 1 || protocol != 0 {
        return Err(Errno::EPROTONOSUPPORT);
    }
    ctx.files
        .insert(OpenFile::new(Socket::new(), flags(kind)))
        .map(u64::from)
}

pub fn socketpair<M: UserMemory>(
    ctx: &Context<M>,
    domain: u64,
    kind: u64,
    protocol: u64,
    sv: u64,
) -> FsResult<u64> {
    if domain != UNIX {
        return Err(Errno::EAFNOSUPPORT);
    }
    if kind & !(NONBLOCK | CLOEXEC) != 1 || protocol != 0 {
        return Err(Errno::EPROTONOSUPPORT);
    }
    let open = flags(kind);
    let [a, b] = Socket::pair(caller_cred(ctx));
    let [fd0, fd1] = ctx
        .files
        .insert_pair([OpenFile::new(a, open), OpenFile::new(b, open)])?;
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&fd0.to_le_bytes());
    bytes[4..].copy_from_slice(&fd1.to_le_bytes());
    if let Err(error) = ctx.memory.write(sv, &bytes) {
        let _ = ctx.files.remove(fd0);
        let _ = ctx.files.remove(fd1);
        return Err(error);
    }
    Ok(0)
}

pub fn getsockopt<M: UserMemory>(ctx: &Context<M>, args: [u64; 6]) -> FsResult<u64> {
    let [number, level, option, val_ptr, len_ptr, _] = args;
    let file = socket_file(ctx, number)?;
    if level != SOL_SOCKET {
        return Err(Errno::EOPNOTSUPP);
    }
    let mut len_bytes = [0u8; 4];
    ctx.memory.read(len_ptr, &mut len_bytes)?;
    let capacity = u32::from_le_bytes(len_bytes) as usize;
    match option {
        SO_PEERCRED => {
            if capacity < 12 {
                return Err(Errno::EINVAL);
            }
            let socket = file.inode.as_any().downcast_ref::<Socket>().unwrap();
            let cred = socket.peer_cred()?;
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(&cred.pid.to_le_bytes());
            out[4..8].copy_from_slice(&cred.uid.to_le_bytes());
            out[8..12].copy_from_slice(&cred.gid.to_le_bytes());
            ctx.memory.write(val_ptr, &out)?;
            ctx.memory.write(len_ptr, &12u32.to_le_bytes())?;
            Ok(0)
        }
        SO_TYPE => {
            if capacity < 4 {
                return Err(Errno::EINVAL);
            }
            ctx.memory.write(val_ptr, &1u32.to_le_bytes())?;
            ctx.memory.write(len_ptr, &4u32.to_le_bytes())?;
            Ok(0)
        }
        SO_ERROR => {
            if capacity < 4 {
                return Err(Errno::EINVAL);
            }
            ctx.memory.write(val_ptr, &0u32.to_le_bytes())?;
            ctx.memory.write(len_ptr, &4u32.to_le_bytes())?;
            Ok(0)
        }
        _ => Err(Errno::EOPNOTSUPP),
    }
}

fn path<M: UserMemory>(ctx: &Context<M>, address: u64, size: u64) -> FsResult<String> {
    if !(3..=110).contains(&size) {
        return Err(Errno::EINVAL);
    }
    let mut bytes = [0; 110];
    let bytes = &mut bytes[..size as usize];
    ctx.memory.read(address, bytes)?;
    if u16::from_le_bytes([bytes[0], bytes[1]]) != UNIX as u16 {
        return Err(Errno::EAFNOSUPPORT);
    }
    let name = &bytes[2..];
    let end = name
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(name.len());
    if end == 0 {
        return Err(Errno::EINVAL);
    }
    let name = core::str::from_utf8(&name[..end]).map_err(|_| Errno::EINVAL)?;
    Ok(crate::fs::path::resolve(&ctx.process.cwd(), name))
}

pub fn bind<M: UserMemory>(
    ctx: &Context<M>,
    number: u64,
    address: u64,
    size: u64,
) -> FsResult<u64> {
    let file = socket_file(ctx, number)?;
    let inode: Arc<dyn Any + Send + Sync> = file.inode.clone();
    let socket = inode.downcast::<Socket>().map_err(|_| Errno::ENOTSOCK)?;
    let path = path(ctx, address, size)?;
    socket.bind(|| {
        ctx.vfs
            .bind_socket(&path, &socket, &ctx.process.credentials())
    })?;
    Ok(0)
}

pub fn connect<M: UserMemory>(
    ctx: &Context<M>,
    number: u64,
    address: u64,
    size: u64,
) -> FsResult<u64> {
    let file = socket_file(ctx, number)?;
    let socket = file.inode.as_any().downcast_ref::<Socket>().unwrap();
    let path = path(ctx, address, size)?;
    let listener = ctx.vfs.socket_address(&path, &ctx.process.credentials())?;
    socket.connect(listener, caller_cred(ctx), file.nonblocking())?;
    Ok(0)
}

pub fn listen<M: UserMemory>(ctx: &Context<M>, number: u64, backlog: u64) -> FsResult<u64> {
    let file = socket_file(ctx, number)?;
    file.inode
        .as_any()
        .downcast_ref::<Socket>()
        .unwrap()
        .listen(backlog as usize, caller_cred(ctx))?;
    Ok(0)
}

pub fn shutdown<M: UserMemory>(ctx: &Context<M>, number: u64, how: u64) -> FsResult<u64> {
    let file = socket_file(ctx, number)?;
    if how > 2 {
        return Err(Errno::EINVAL);
    }
    file.inode
        .as_any()
        .downcast_ref::<Socket>()
        .unwrap()
        .shutdown(how != 1, how != 0)?;
    Ok(0)
}

pub fn accept<M: UserMemory>(
    ctx: &Context<M>,
    number: u64,
    address: u64,
    size: u64,
    options: u64,
) -> FsResult<u64> {
    if options & !(NONBLOCK | CLOEXEC) != 0 {
        return Err(Errno::EINVAL);
    }
    if address != 0 {
        let mut capacity = [0; 4];
        ctx.memory.read(size, &mut capacity)?;
        if u32::from_le_bytes(capacity) >= 2 {
            ctx.memory.write(address, &(UNIX as u16).to_le_bytes())?;
        }
        ctx.memory.write(size, &2u32.to_le_bytes())?;
    }
    let file = socket_file(ctx, number)?;
    let socket = file.inode.as_any().downcast_ref::<Socket>().unwrap();
    socket.accept(file.nonblocking(), |peer| {
        ctx.files
            .insert(OpenFile::new(peer.clone(), flags(options)))
            .map(u64::from)
    })
}

struct Message {
    iov: Vec<(u64, usize)>,
    capacity: usize,
    control: u64,
    control_len: usize,
}

fn word(record: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(record[offset..offset + 8].try_into().unwrap())
}

impl Message {
    fn read<M: UserMemory>(ctx: &Context<M>, header: u64) -> FsResult<Self> {
        let mut record = [0; 56];
        ctx.memory.read(header, &mut record)?;
        if word(&record, 0) != 0 || word(&record, 24) > 16 {
            return Err(Errno::EINVAL);
        }
        let mut iov = Vec::new();
        let mut capacity = 0;
        for index in 0..word(&record, 24) {
            let mut entry = [0; 16];
            let address = word(&record, 16)
                .checked_add(index * 16)
                .ok_or(Errno::EFAULT)?;
            ctx.memory.read(address, &mut entry)?;
            let length = (word(&entry, 8) as usize).min(MAX_MESSAGE - capacity);
            iov.push((word(&entry, 0), length));
            capacity += length;
        }
        Ok(Self {
            iov,
            capacity,
            control: word(&record, 32),
            control_len: word(&record, 40) as usize,
        })
    }
}

pub fn sendmsg<M: UserMemory>(
    ctx: &Context<M>,
    number: u64,
    header: u64,
    flags: u64,
) -> FsResult<u64> {
    if flags & !(DONTWAIT | NOSIGNAL) != 0 {
        return Err(Errno::EINVAL);
    }
    let file = socket_file(ctx, number)?;
    let message = Message::read(ctx, header)?;
    let mut bytes = alloc::vec![0; message.capacity];
    let mut offset = 0;
    for (address, length) in message.iov {
        if length != 0 {
            ctx.memory
                .read(address, &mut bytes[offset..offset + length])?;
        }
        offset += length;
    }
    let mut rights = Vec::new();
    if message.control_len != 0 {
        if !(20..=MAX_CONTROL_LEN).contains(&message.control_len) {
            return Err(Errno::EINVAL);
        }
        let mut control = [0; MAX_CONTROL_LEN];
        ctx.memory
            .read(message.control, &mut control[..message.control_len])?;
        let size = word(&control, 0) as usize;
        if !(20..=message.control_len).contains(&size)
            || !(size - 16).is_multiple_of(4)
            || control[8..16] != [1, 0, 0, 0, 1, 0, 0, 0]
            || message.control_len > size.next_multiple_of(8)
        {
            return Err(Errno::EINVAL);
        }
        let fd_count = (size - 16) / 4;
        if fd_count > 32 {
            return Err(Errno::EINVAL);
        }
        for fd in control[16..size].as_chunks::<4>().0 {
            let right = ctx.files.get_any(u32::from_le_bytes(*fd))?;
            if !right.inode.passable() {
                return Err(Errno::EOPNOTSUPP);
            }
            rights.push(right);
        }
    }
    let socket = file.inode.as_any().downcast_ref::<Socket>().unwrap();
    socket
        .send(bytes, rights, file.nonblocking() || flags & DONTWAIT != 0)
        .map(|n| n as u64)
}

pub fn recvmsg<M: UserMemory>(
    ctx: &Context<M>,
    number: u64,
    header: u64,
    flags: u64,
) -> FsResult<u64> {
    if flags & !(DONTWAIT | CMSG_CLOEXEC) != 0 {
        return Err(Errno::EINVAL);
    }
    let file = socket_file(ctx, number)?;
    let message = Message::read(ctx, header)?;
    let socket = file.inode.as_any().downcast_ref::<Socket>().unwrap();
    let count = socket.receive(
        message.capacity,
        file.nonblocking() || flags & DONTWAIT != 0,
        |mut bytes, rights| {
            for &(address, capacity) in &message.iov {
                let count = capacity.min(bytes.len());
                if count != 0 {
                    ctx.memory.write(address, &bytes[..count])?;
                    bytes = &bytes[count..];
                }
            }
            let fitting = rights
                .len()
                .min(message.control_len.saturating_sub(16) / 4)
                .min(32);
            ctx.files.receive_descriptors(
                &rights[..fitting],
                flags & CMSG_CLOEXEC != 0,
                |numbers| {
                    let mut used = 0;
                    if !numbers.is_empty() {
                        let mut control = [0; MAX_CONTROL_LEN];
                        let size = 16 + numbers.len() * 4;
                        used = size.next_multiple_of(8).min(message.control_len);
                        control[..8].copy_from_slice(&(size as u64).to_le_bytes());
                        control[8..16].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);
                        for (number, out) in
                            numbers.iter().zip(control[16..].as_chunks_mut::<4>().0)
                        {
                            *out = number.to_le_bytes();
                        }
                        ctx.memory.write(message.control, &control[..used])?;
                    }
                    ctx.memory
                        .write(header + 40, &(used as u64).to_le_bytes())?;
                    let result = if fitting < rights.len() {
                        CONTROL_TRUNCATED
                    } else {
                        0
                    };
                    ctx.memory.write(header + 48, &result.to_le_bytes())
                },
            )
        },
    )?;
    if count == 0 {
        ctx.memory.write(header + 40, &0u64.to_le_bytes())?;
        ctx.memory.write(header + 48, &0u32.to_le_bytes())?;
    }
    Ok(count as u64)
}

pub fn shm_create<M: UserMemory>(ctx: &Context<M>, length: u64, options: u64) -> FsResult<u64> {
    if !(1..=SHM_MAX as u64).contains(&length) || options & !CLOEXEC != 0 {
        return Err(Errno::EINVAL);
    }
    let credentials = ctx.process.credentials();
    let memory = SharedMemory::anonymous(String::from("shm"), &credentials);
    memory.truncate(length)?;
    ctx.files
        .insert(OpenFile::new(memory, flags(options)))
        .map(u64::from)
}

/// As in Linux: `NAME_MAX` without "memfd:".
const MFD_NAME_MAX: usize = 249;

pub fn memfd_create<M: UserMemory>(
    ctx: &Context<M>,
    name_ptr: u64,
    mfd_flags: u64,
) -> FsResult<u64> {
    if mfd_flags & !(MFD_CLOEXEC | MFD_ALLOW_SEALING) != 0 {
        return Err(Errno::EINVAL);
    }
    let name = ctx
        .memory
        .read_cstr(name_ptr, MFD_NAME_MAX)
        .map_err(|error| match error {
            Errno::ENAMETOOLONG => Errno::EINVAL,
            error => error,
        })?;
    let mut open = OpenFlags::READ_WRITE;
    if mfd_flags & MFD_CLOEXEC != 0 {
        open = open | OpenFlags::CLOEXEC;
    }
    let credentials = ctx.process.credentials();
    let memory = SharedMemory::anonymous(name, &credentials);
    ctx.files.insert(OpenFile::new(memory, open)).map(u64::from)
}
