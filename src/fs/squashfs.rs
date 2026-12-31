//! SquashFS 4.0 live images, gzip compression and no tail fragments.
//! Disk offsets are bytes. Metadata references are compressed block offsets
//! plus an offset within the decompressed 8 KiB block.
use super::{
    block::BlockDevice,
    cache::{self, CACHE_PAGE_SIZE as PAGE, CacheFrame, CacheParticipant, CachedPage, PageCache},
    credentials::{MODE_MASK, Permissions},
    errno::{Errno::*, FsResult},
    gzip,
    inode::{DirEntry, FileSystem, Inode, InodeKind, Stat, new_fs_id},
    lock::Mutex,
};
use alloc::{
    collections::VecDeque,
    string::String,
    sync::{Arc, Weak},
    vec,
    vec::Vec,
};
use core::any::Any;

const META: usize = 8192;
/// Holds the whole tables of a normal image, so that opening files mostly needs
/// no device reads.
const META_BLOCKS: usize = 64;
const RAW: u32 = 1 << 24;
fn u16at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
fn u32at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[derive(Clone)]
struct Cached {
    start: u64,
    next: u64,
    bytes: Arc<Vec<u8>>,
}
struct Image {
    disk: Arc<dyn BlockDevice>,
    id: u64,
    end: u64,
    inodes: u64,
    dirs: u64,
    owners: Vec<u32>,
    block: usize,
    /// Recent metadata blocks. File data goes to `pages`.
    cache: Mutex<VecDeque<Cached>>,
    pages: PageCache,
}
struct Meta<'a> {
    fs: &'a Image,
    next: u64,
    bytes: Arc<Vec<u8>>,
    pos: usize,
}
impl Meta<'_> {
    fn take(&mut self, n: usize) -> FsResult<Vec<u8>> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            if self.pos == self.bytes.len() {
                *self = self.fs.meta(self.next, 0)?;
            }
            let count = (n - out.len()).min(self.bytes.len() - self.pos);
            out.extend_from_slice(&self.bytes[self.pos..self.pos + count]);
            self.pos += count;
        }
        Ok(out)
    }
}

fn inflate(input: Vec<u8>, raw: bool, limit: usize) -> FsResult<Vec<u8>> {
    let data = if raw {
        input
    } else {
        gzip::decompress_zlib(&input, limit).map_err(|_| EIO)?
    };
    if data.is_empty() || data.len() > limit {
        return Err(EIO);
    }
    Ok(data)
}

impl Image {
    fn raw(&self, offset: u64, n: usize) -> FsResult<Vec<u8>> {
        if offset
            .checked_add(n as u64)
            .is_none_or(|end| end > self.end)
        {
            return Err(EIO);
        }
        let bs = self.disk.block_size();
        let skip = (offset % bs as u64) as usize;
        let mut bytes = vec![0; (skip + n).next_multiple_of(bs)];
        self.disk.read_blocks(offset / bs as u64, &mut bytes)?;
        bytes.copy_within(skip..skip + n, 0);
        bytes.truncate(n);
        Ok(bytes)
    }

    fn decode(&self, offset: u64, encoded: u32, limit: usize) -> FsResult<Vec<u8>> {
        let len = (encoded & !RAW) as usize;
        if len == 0 || len > limit {
            return Err(EIO);
        }
        inflate(self.raw(offset, len)?, encoded & RAW != 0, limit)
    }

    /// The metadata block at `start`. The lock is never held across a device
    /// read or inflation.
    fn meta(&self, start: u64, pos: usize) -> FsResult<Meta<'_>> {
        let cached = {
            let mut cache = self.cache.lock();
            let hit = cache.iter().position(|c| c.start == start);
            hit.and_then(|i| cache.remove(i)).inspect(|hit| {
                cache.push_back(hit.clone());
            })
        };
        let block = match cached {
            Some(block) => block,
            None => {
                // One read for the header and the data. The rest of the image
                // can be shorter than a full block.
                let left = self.end.saturating_sub(start).min(2 + META as u64);
                let mut data = self.raw(start, left as usize)?;
                let tag = u16at(data.get(..2).ok_or(EIO)?, 0);
                let len = usize::from(tag & 0x7fff);
                if len > data.len() - 2 {
                    return Err(EIO);
                }
                data.truncate(2 + len);
                data.drain(..2);
                let block = Cached {
                    start,
                    next: start + 2 + len as u64,
                    bytes: Arc::new(inflate(data, tag & 0x8000 != 0, META)?),
                };
                let mut cache = self.cache.lock();
                if cache.len() == META_BLOCKS {
                    cache.pop_front();
                }
                cache.push_back(block.clone());
                block
            }
        };
        if pos >= block.bytes.len() {
            return Err(EIO);
        }
        Ok(Meta {
            fs: self,
            next: block.next,
            bytes: block.bytes,
            pos,
        })
    }
    fn owner(&self, index: u16) -> FsResult<u32> {
        self.owners.get(usize::from(index)).copied().ok_or(EIO)
    }
    fn read_owners(&self, ids: u64, count: u16) -> FsResult<Vec<u32>> {
        let ptr = u64at(&self.raw(ids, 8)?, 0);
        // Blocks of the table follow each other, as in the other tables.
        let table = self.meta(ptr, 0)?.take(usize::from(count) * 4)?;
        Ok(table.chunks(4).map(|id| u32at(id, 0)).collect())
    }
    fn node(self: &Arc<Self>, reference: u64) -> FsResult<Arc<Node>> {
        let mut stream = self.meta(
            self.inodes.checked_add(reference >> 16).ok_or(EIO)?,
            reference as u16 as usize,
        )?;
        let h = stream.take(16)?;
        let ty = u16at(&h, 0);
        let mut stat = Stat {
            ino: u32at(&h, 12).into(),
            fs_id: self.id,
            kind: kind(ty)?,
            size: 0,
            nlink: 1,
            mtime_ns: u64::from(u32at(&h, 8)) * 1_000_000_000,
            rdev: 0,
            permissions: Permissions {
                mode: u16at(&h, 2) & MODE_MASK,
                uid: self.owner(u16at(&h, 4))?,
                gid: self.owner(u16at(&h, 6))?,
            },
        };
        let content = match ty {
            1 | 8 => {
                let d = stream.take(if ty == 1 { 16 } else { 24 })?;
                let (start, pos, size, links) = if ty == 1 {
                    (
                        u32at(&d, 0),
                        u16at(&d, 10),
                        u32::from(u16at(&d, 8)),
                        u32at(&d, 4),
                    )
                } else {
                    (u32at(&d, 8), u16at(&d, 18), u32at(&d, 4), u32at(&d, 0))
                };
                stat.nlink = links;
                stat.size = size.checked_sub(3).ok_or(EIO)?.into();
                Content::Directory(self.dirs + u64::from(start), pos.into())
            }
            2 | 9 => {
                let d = stream.take(if ty == 2 { 16 } else { 40 })?;
                let (mut offset, size, fragment) = if ty == 2 {
                    (
                        u64::from(u32at(&d, 0)),
                        u64::from(u32at(&d, 12)),
                        u32at(&d, 4),
                    )
                } else {
                    stat.nlink = u32at(&d, 24);
                    (u64at(&d, 0), u64at(&d, 8), u32at(&d, 28))
                };
                if fragment != u32::MAX {
                    return Err(EIO);
                }
                stat.size = size;
                let count = size.div_ceil(self.block as u64);
                if count > 65536 {
                    return Err(EIO);
                }
                let mut blocks = Vec::new();
                for _ in 0..count {
                    let encoded = u32at(&stream.take(4)?, 0);
                    let len = encoded & !RAW;
                    if len as usize > self.block
                        || offset
                            .checked_add(len.into())
                            .is_none_or(|end| end > self.inodes)
                    {
                        return Err(EIO);
                    }
                    blocks.push((offset, encoded));
                    offset += u64::from(len);
                }
                Content::File(blocks)
            }
            3 | 10 => {
                let d = stream.take(8)?;
                stat.nlink = u32at(&d, 0);
                stat.size = u32at(&d, 4).into();
                if stat.size > 4096 {
                    return Err(EIO);
                }
                Content::Link(String::from_utf8(stream.take(stat.size as usize)?).map_err(|_| EIO)?)
            }
            _ => return Err(EIO),
        };
        Ok(Arc::new(Node {
            fs: self.clone(),
            stat,
            content,
        }))
    }
}

impl CacheParticipant for Image {
    fn reclaim_clean(&self, target: usize) -> usize {
        self.pages.reclaim_clean(target)
    }
    fn writeback_dirty(&self) -> FsResult<usize> {
        Ok(0)
    }
}

fn kind(ty: u16) -> FsResult<InodeKind> {
    match ty {
        1 | 8 => Ok(InodeKind::Directory),
        2 | 9 => Ok(InodeKind::File),
        3 | 10 => Ok(InodeKind::Symlink),
        _ => Err(EIO),
    }
}
enum Content {
    Directory(u64, usize),
    File(Vec<(u64, u32)>),
    Link(String),
}
pub struct Node {
    fs: Arc<Image>,
    stat: Stat,
    content: Content,
}

impl Node {
    /// Fetch a page of the file, zeroed behind its end. Reading one also
    /// caches the rest of its block, since inflating that is the slow part.
    pub fn page(&self, index: u64) -> FsResult<Arc<CachedPage>> {
        let Content::File(blocks) = &self.content else {
            return Err(EISDIR);
        };
        let per_block = (self.fs.block / PAGE) as u64;
        let first = index - index % per_block;
        let mut data = Vec::new();
        let pages = &self.fs.pages;
        let page = pages.get_or_load(self.stat.ino, index, false, |out| {
            let i = (index / per_block) as usize;
            let &(disk, encoded) = blocks.get(i).ok_or(EIO)?;
            if encoded == 0 {
                return Ok(()); // A hole. New frames are zeroed.
            }
            data = self.fs.decode(disk, encoded, self.fs.block)?;
            if data.len() != (self.stat.size as usize - i * self.fs.block).min(self.fs.block) {
                return Err(EIO);
            }
            if let Some(part) = data.chunks(PAGE).nth((index - first) as usize) {
                out[..part.len()].copy_from_slice(part);
            }
            Ok(())
        })?;
        for (other, part) in (first..).zip(data.chunks(PAGE)) {
            if other == index || pages.contains(self.stat.ino, other) {
                continue;
            }
            let Ok(mut frame) = CacheFrame::alloc_zeroed() else {
                break;
            };
            frame.as_bytes_mut()[..part.len()].copy_from_slice(part);
            pages.insert_preloaded(self.stat.ino, other, frame);
        }
        Ok(page)
    }

    fn walk(&self, mut visit: impl FnMut(DirEntry, u64) -> bool) -> FsResult<()> {
        let Content::Directory(start, pos) = self.content else {
            return Err(ENOTDIR);
        };
        let mut left = self.stat.size;
        if left == 0 {
            return Ok(());
        }
        let mut reader = self.fs.meta(start, pos)?;
        while left > 0 {
            left = left.checked_sub(12).ok_or(EIO)?;
            let h = reader.take(12)?;
            let count = u32at(&h, 0);
            if count >= 256 {
                return Err(EIO);
            }
            for _ in 0..=count {
                let e = reader.take(8)?;
                let len = usize::from(u16at(&e, 6)) + 1;
                if len > 256 {
                    return Err(EIO);
                }
                left = left.checked_sub(8 + len as u64).ok_or(EIO)?;
                let name = String::from_utf8(reader.take(len)?).map_err(|_| EIO)?;
                if name.contains(['/', '\0']) || matches!(name.as_str(), "." | "..") {
                    return Err(EIO);
                }
                let ino = u32at(&h, 8)
                    .checked_add_signed(i32::from(u16at(&e, 2) as i16))
                    .ok_or(EIO)?;
                let reference = (u64::from(u32at(&h, 4)) << 16) | u64::from(u16at(&e, 0));
                if visit(
                    DirEntry {
                        name,
                        ino: ino.into(),
                        kind: kind(u16at(&e, 4))?,
                    },
                    reference,
                ) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}
impl Inode for Node {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn stat(&self) -> Stat {
        self.stat
    }
    fn cacheable_lookups(&self) -> bool {
        true
    }
    fn lookup(&self, name: &str) -> FsResult<Arc<dyn Inode>> {
        let mut found = None;
        self.walk(|e, r| {
            if e.name == name {
                found = Some((e, r));
                true
            } else {
                false
            }
        })?;
        let (e, r) = found.ok_or(ENOENT)?;
        let node = self.fs.node(r)?;
        if node.stat.ino != e.ino || node.stat.kind != e.kind {
            return Err(EIO);
        }
        Ok(node)
    }
    fn entries(&self) -> FsResult<Vec<DirEntry>> {
        let mut entries = Vec::new();
        self.walk(|e, _| {
            entries.push(e);
            false
        })?;
        Ok(entries)
    }
    fn readlink(&self) -> FsResult<String> {
        match &self.content {
            Content::Link(s) => Ok(s.clone()),
            _ => Err(EINVAL),
        }
    }
    fn write_at(&self, _: u64, _: &[u8]) -> FsResult<usize> {
        Err(EROFS)
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> FsResult<usize> {
        if !matches!(self.content, Content::File(_)) {
            return Err(EISDIR);
        }
        let n = self.stat.size.saturating_sub(offset).min(out.len() as u64) as usize;
        let mut done = 0;
        while done < n {
            let pos = offset as usize + done;
            let skip = pos % PAGE;
            let take = (PAGE - skip).min(n - done);
            self.page((pos / PAGE) as u64)?.with_read(|page| {
                out[done..done + take].copy_from_slice(&page[skip..skip + take]);
            })?;
            done += take;
        }
        Ok(done)
    }
}

pub struct SquashFs(Arc<Node>);
impl SquashFs {
    pub fn mount(disk: Arc<dyn BlockDevice>) -> FsResult<Arc<Self>> {
        let bs = disk.block_size();
        if !matches!(bs, 512 | 1024 | 2048 | 4096) {
            return Err(EINVAL);
        }
        let mut b = vec![0; bs];
        disk.read_block(0, &mut b)?;
        let block = u32at(&b, 12) as usize;
        let end = u64at(&b, 40);
        let inodes = u64at(&b, 64);
        let dirs = u64at(&b, 72);
        let ids = u64at(&b, 48);
        if &b[..4] != b"hsqs"
            || u32at(&b, 28) != 4
            || u16at(&b, 20) != 1
            || u32at(&b, 16) != 0
            || !block.is_power_of_two()
            || !(4096..=131072).contains(&block)
            || u32::from(u16at(&b, 22)) != block.ilog2()
            || end > disk.block_count().saturating_mul(bs as u64)
            || end > u64::from(u32::MAX) * 2
            || inodes < 96
            || dirs <= inodes
            || ids < dirs
            || ids >= end
        {
            return Err(EINVAL);
        }
        let mut fs = Image {
            disk,
            id: new_fs_id(),
            end,
            inodes,
            dirs,
            owners: Vec::new(),
            block,
            cache: Mutex::new(VecDeque::new()),
            pages: PageCache::new(cache::recommended_page_cache_entries()),
        };
        fs.owners = fs.read_owners(ids, u16at(&b, 26))?;
        let fs = Arc::new(fs);
        cache::register_participant(Arc::downgrade(&fs) as Weak<dyn CacheParticipant>);
        let root = fs.node(u64at(&b, 32))?;
        if root.stat.kind != InodeKind::Directory {
            return Err(EIO);
        }
        Ok(Arc::new(Self(root)))
    }
}
impl FileSystem for SquashFs {
    fn root(&self) -> Arc<dyn Inode> {
        self.0.clone()
    }
    fn name(&self) -> &'static str {
        "squashfs"
    }
    fn is_read_only(&self) -> bool {
        true
    }
}

impl SquashFs {
    /// Expose a system directory while leaving the boot ramfs writable.
    pub fn subtree(&self, name: &str) -> FsResult<Arc<Self>> {
        let mut found = None;
        self.0.walk(|e, r| {
            if e.name == name {
                found = Some(r);
                true
            } else {
                false
            }
        })?;
        let node = self.0.fs.node(found.ok_or(ENOENT)?)?;
        if node.stat.kind != InodeKind::Directory {
            return Err(ENOTDIR);
        }
        Ok(Arc::new(Self(node)))
    }
}
