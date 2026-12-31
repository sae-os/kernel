//! Read-only primary ISO 9660 namespace for live media. Only contiguous,
//! non-interleaved files on a single volume are supported.
use super::block::{BlockDevice, new_device_id};
use super::errno::{Errno, FsResult};
use alloc::sync::Arc;

const SECTOR: usize = 2048;

#[derive(Clone, Copy)]
struct Extent {
    start: u64,
    size: u64,
    directory: bool,
}

pub struct Volume {
    disk: Arc<dyn BlockDevice>,
    sectors: u64,
    root: Extent,
}

pub struct File {
    disk: Arc<dyn BlockDevice>,
    extent: Extent,
    id: u64,
}

// Numeric fields are stored twice, little endian then big endian.
fn number(data: &[u8]) -> FsResult<u64> {
    let (le, be) = data.split_at(data.len() / 2);
    if !le.iter().eq(be.iter().rev()) {
        return Err(Errno::EIO);
    }
    Ok(be.iter().fold(0, |v, b| v * 256 + u64::from(*b)))
}

fn record(data: &[u8], sectors: u64) -> FsResult<(Extent, &[u8])> {
    if data.len() < 34
        || data[0] as usize != data.len()
        || data[32] == 0
        || data[1] != 0
        || data[25] & 0x84 != 0
        || data[26] != 0
        || data[27] != 0
        || number(&data[28..32])? != 1
    {
        return Err(Errno::EIO);
    }
    let start = number(&data[2..10])?;
    let size = number(&data[10..18])?;
    if start + size.div_ceil(SECTOR as u64) > sectors {
        return Err(Errno::EIO);
    }
    let name = data.get(33..33 + data[32] as usize).ok_or(Errno::EIO)?;
    Ok((
        Extent {
            start,
            size,
            directory: data[25] & 2 != 0,
        },
        name,
    ))
}

impl Volume {
    /// Refuse ambiguous media instead of depending on device enumeration order.
    pub fn find_live<T>(
        id: &str,
        devices: impl IntoIterator<Item = (T, Arc<dyn BlockDevice>)>,
    ) -> FsResult<(T, Self)> {
        if id.is_empty() || id.len() > 64 {
            return Err(Errno::EINVAL);
        }
        let mut selected = None;
        for (name, dev) in devices {
            let Ok(volume) = Volume::open(dev) else {
                continue;
            };
            let Ok(marker) = volume.file("SAEOS/MEDIA.ID") else {
                continue;
            };
            if marker.size() != id.len() as u64 {
                continue;
            }
            let mut buf = [0; 64];
            if marker.read_at(0, &mut buf).is_err() || &buf[..id.len()] != id.as_bytes() {
                continue;
            }
            if selected.is_some() {
                return Err(Errno::EBUSY);
            }
            selected = Some((name, volume));
        }
        selected.ok_or(Errno::ENOENT)
    }

    pub fn open(disk: Arc<dyn BlockDevice>) -> FsResult<Self> {
        let bs = disk.block_size();
        if !matches!(bs, 512 | 1024 | 2048) {
            return Err(Errno::EINVAL);
        }
        let ratio = (SECTOR / bs) as u64;
        let mut buf = [0; SECTOR];
        for sector in 16..80 {
            disk.read_blocks(sector * ratio, &mut buf)?;
            if &buf[1..7] != b"CD001\x01" || buf[0] == 255 {
                break;
            }
            if buf[0] != 1 {
                continue;
            }
            let sectors = number(&buf[80..88])?;
            if sectors <= sector
                || sectors > disk.block_count() / ratio
                || number(&buf[128..132])? != SECTOR as u64
            {
                return Err(Errno::EIO);
            }
            let (root, name) = record(&buf[156..190], sectors)?;
            if !root.directory || name != [0] {
                return Err(Errno::EIO);
            }
            return Ok(Self {
                disk,
                sectors,
                root,
            });
        }
        Err(Errno::EINVAL)
    }

    fn lookup(&self, dir: Extent, component: &str) -> FsResult<Extent> {
        if !dir.directory {
            return Err(Errno::ENOTDIR);
        }
        let mut buf = [0; SECTOR];
        let ratio = (SECTOR / self.disk.block_size()) as u64;
        for i in 0..dir.size.div_ceil(SECTOR as u64) {
            self.disk.read_blocks((dir.start + i) * ratio, &mut buf)?;
            let remaining = dir.size - i * SECTOR as u64;
            let mut entries = &buf[..remaining.min(SECTOR as u64) as usize];
            while let Some(&len) = entries.first() {
                if len == 0 {
                    break;
                }
                let (item, rest) = entries.split_at_checked(len as usize).ok_or(Errno::EIO)?;
                entries = rest;
                let (extent, name) = record(item, self.sectors)?;
                if name == [0] || name == [1] {
                    continue;
                }
                let name = name.strip_suffix(b";1").unwrap_or(name);
                if name
                    .strip_suffix(b".")
                    .unwrap_or(name)
                    .eq_ignore_ascii_case(component.as_bytes())
                {
                    return Ok(extent);
                }
            }
        }
        Err(Errno::ENOENT)
    }

    pub fn file(&self, path: &str) -> FsResult<File> {
        let mut extent = self.root;
        for part in path.strip_prefix('/').unwrap_or(path).split('/') {
            if matches!(part, "" | "." | "..") {
                return Err(Errno::EINVAL);
            }
            extent = self.lookup(extent, part)?;
        }
        if extent.directory {
            return Err(Errno::EISDIR);
        }
        Ok(File {
            disk: self.disk.clone(),
            extent,
            id: new_device_id(),
        })
    }
}

impl File {
    pub fn size(&self) -> u64 {
        self.extent.size
    }
    pub fn read_at(&self, offset: u64, out: &mut [u8]) -> FsResult<usize> {
        let count = self.size().saturating_sub(offset).min(out.len() as u64) as usize;
        let bs = self.disk.block_size();
        let mut done = 0;
        while done < count {
            let pos = self.extent.start * SECTOR as u64 + offset + done as u64;
            let block = pos / bs as u64;
            let skip = (pos % bs as u64) as usize;
            let left = count - done;
            if skip == 0 && left >= bs {
                let n = left / bs * bs;
                self.disk.read_blocks(block, &mut out[done..done + n])?;
                done += n;
            } else {
                let mut scratch = [0; SECTOR];
                self.disk.read_block(block, &mut scratch[..bs])?;
                let n = left.min(bs - skip);
                out[done..done + n].copy_from_slice(&scratch[skip..skip + n]);
                done += n;
            }
        }
        Ok(done)
    }
}

// Expose only complete blocks. The image builder must pad filesystem images.
impl BlockDevice for File {
    fn device_id(&self) -> u64 {
        self.id
    }
    fn block_size(&self) -> usize {
        512
    }
    fn block_count(&self) -> u64 {
        self.size() / 512
    }
    fn is_read_only(&self) -> bool {
        true
    }
    fn read_blocks(&self, start: u64, out: &mut [u8]) -> FsResult<()> {
        if out.is_empty() || !out.len().is_multiple_of(512) {
            return Err(Errno::EINVAL);
        }
        if start
            .checked_add((out.len() / 512) as u64)
            .is_none_or(|end| end > self.block_count())
        {
            return Err(Errno::EIO);
        }
        self.read_at(start * 512, out)?;
        Ok(())
    }
    fn write_blocks(&self, _: u64, _: &[u8]) -> FsResult<()> {
        Err(Errno::EROFS)
    }
}

#[cfg(not(host_model))]
#[cfg(feature = "user-test")]
pub fn verify_fixture() {
    let disk = super::block::find_device("vda").expect("ISO test drive");
    let volume = Volume::open(disk).expect("primary volume");
    let file = volume.file("/saeos/root.sqf").expect("test payload");
    let mut data = [0; 512];
    assert_eq!(file.size(), 8192);
    for block in 0..16 {
        file.read_block(block, &mut data).expect("payload block");
        for (i, &byte) in data.iter().enumerate() {
            assert_eq!(byte, ((block * 512 + i as u64) % 251) as u8);
        }
    }
    crate::kinfo!("iso9660: verified 8192 bytes from vda");
}
