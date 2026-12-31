//! Finds ISO images on exFAT, read-only. Ventoy keeps its images this way:
//! the disk that the firmware booted from exists only until the kernel starts.
use super::block::{BlockDevice, new_device_id, parse_gpt};
use super::errno::{Errno, FsResult};
use super::iso9660::Volume;
use alloc::{
    collections::{BTreeSet, VecDeque},
    string::String,
    sync::Arc,
    vec,
    vec::Vec,
};

const BLOCK: u64 = 512;
const ENTRY: usize = 32;
const DIRECTORY: u16 = 0x10;
/// Larger directories are skipped.
const MAX_DIRECTORY: u64 = 16 << 20;

struct ExFat {
    disk: Arc<dyn BlockDevice>,
    /// Byte offsets on the disk.
    fat: u64,
    heap: u64,
    cluster: u64,
    /// Clusters are numbered from 2 up to this one, which is not valid.
    end: u32,
    root: u32,
}

/// `size` bytes at `start` on the disk.
#[derive(Clone, Copy)]
struct Run {
    start: u64,
    size: u64,
}

/// A file as a read-only disk.
pub struct Image {
    disk: Arc<dyn BlockDevice>,
    runs: Vec<Run>,
    size: u64,
    id: u64,
}

struct Entry {
    directory: bool,
    iso: bool,
    contiguous: bool,
    first: u32,
    size: u64,
}

fn u16_at(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([data[at], data[at + 1]])
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}

fn u64_at(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at + 8].try_into().unwrap())
}

/// Where partitions can start, in blocks. Zero stands for the whole disk.
fn partitions(disk: &dyn BlockDevice) -> Vec<u64> {
    let mut starts = vec![0];
    if let Ok(gpt) = parse_gpt(disk)
        && !gpt.is_empty()
    {
        starts.extend(gpt.iter().map(|p| p.first_lba));
        return starts;
    }
    let mut mbr = vec![0; disk.block_size()];
    if disk.read_block(0, &mut mbr).is_ok() && mbr[510..512] == [0x55, 0xaa] {
        starts.extend(
            mbr[446..510]
                .chunks(16)
                .filter(|p| p[4] != 0)
                .map(|p| u64::from(u32_at(p, 8))),
        );
    }
    starts
}

impl ExFat {
    fn open(disk: Arc<dyn BlockDevice>, start: u64) -> FsResult<Self> {
        let bs = disk.block_size() as u64;
        let mut boot = vec![0; bs as usize];
        disk.read_block(start, &mut boot)?;
        if &boot[3..11] != b"EXFAT   " || boot[510..512] != [0x55, 0xaa] {
            return Err(Errno::EINVAL);
        }
        let (sector, cluster) = (u32::from(boot[108]), u32::from(boot[109]));
        // A cluster has at most 32 MiB.
        if !(9..=12).contains(&sector) || sector + cluster > 25 || 1 << sector < bs {
            return Err(Errno::EIO);
        }
        let base = start.checked_mul(bs).ok_or(Errno::EIO)?;
        let offset = |at| base + (u64::from(u32_at(&boot, at)) << sector);
        Ok(Self {
            fat: offset(80),
            heap: offset(88),
            cluster: 1 << (sector + cluster),
            end: u32_at(&boot, 92).checked_add(2).ok_or(Errno::EIO)?,
            root: u32_at(&boot, 96),
            disk,
        })
    }

    /// The runs of a file. Without a size, follow the chain to its end.
    fn runs(&self, first: u32, size: Option<u64>, contiguous: bool) -> FsResult<Vec<Run>> {
        let mut left = size.unwrap_or(MAX_DIRECTORY);
        // Also the end of a chain that loops.
        if size.is_some() && left.div_ceil(self.cluster) > u64::from(self.end - 2) {
            return Err(Errno::EIO);
        }
        let bs = self.disk.block_size() as u64;
        let (mut table, mut table_at) = (vec![0; bs as usize], None);
        let mut runs: Vec<Run> = Vec::new();
        let mut cluster = first;
        while left != 0 {
            if size.is_none() && cluster == u32::MAX {
                break;
            }
            if cluster < 2 || cluster >= self.end {
                return Err(Errno::EIO);
            }
            let start = self.heap + u64::from(cluster - 2) * self.cluster;
            if contiguous {
                if left.div_ceil(self.cluster) > u64::from(self.end - cluster) {
                    return Err(Errno::EIO);
                }
                return Ok(vec![Run { start, size: left }]);
            }
            let count = left.min(self.cluster);
            match runs.last_mut() {
                Some(run) if run.start + run.size == start => run.size += count,
                _ => runs.push(Run { start, size: count }),
            }
            left -= count;
            if left != 0 {
                let at = self.fat + u64::from(cluster) * 4;
                if table_at != Some(at / bs) {
                    self.disk.read_block(at / bs, &mut table)?;
                    table_at = Some(at / bs);
                }
                cluster = u32_at(&table, (at % bs) as usize);
            }
        }
        Ok(runs)
    }

    fn image(&self, runs: Vec<Run>) -> Image {
        Image {
            disk: self.disk.clone(),
            size: runs.iter().map(|run| run.size).sum(),
            runs,
            id: new_device_id(),
        }
    }

    fn entries(&self, directory: &Image) -> FsResult<Vec<Entry>> {
        // Most directories fill little of their first cluster.
        let mut data = Vec::new();
        let mut step = 4096;
        while (data.len() as u64) < directory.size {
            let start = data.len();
            data.resize(directory.size.min((start + step) as u64) as usize, 0);
            directory.read_blocks(start as u64 / BLOCK, &mut data[start..])?;
            if data[start..].iter().step_by(ENTRY).any(|kind| *kind == 0) {
                break;
            }
            step = (step * 2).min(1 << 20);
        }
        let mut found = Vec::new();
        let mut entries = data.as_chunks::<ENTRY>().0.iter().map(|entry| &entry[..]);
        while let Some(file) = entries.next() {
            match file[0] {
                0 => break,
                0x85 => {}
                _ => continue,
            }
            let set: Vec<&[u8]> = entries.by_ref().take(file[1].into()).collect();
            let Some((stream, names)) = set.split_first() else {
                continue;
            };
            if stream[0] != 0xc0 {
                continue;
            }
            let name: Vec<u16> = names
                .iter()
                .filter(|entry| entry[0] == 0xc1)
                .flat_map(|entry| (2..ENTRY).step_by(2).map(|at| u16_at(entry, at)))
                .take(stream[3].into())
                .collect();
            let name = String::from_utf16_lossy(&name).to_ascii_lowercase();
            found.push(Entry {
                directory: u16_at(file, 4) & DIRECTORY != 0,
                iso: name.ends_with(".iso"),
                contiguous: stream[1] & 2 != 0,
                first: u32_at(stream, 20),
                size: u64_at(stream, 24),
            });
        }
        Ok(found)
    }

    /// Call `check` with every image until it returns a result, those in the
    /// fewest directories first. Skip what cannot be read.
    fn search<T>(&self, check: &mut impl FnMut(Image) -> Option<T>) -> FsResult<Option<T>> {
        let mut directories = VecDeque::from([self.runs(self.root, None, false)?]);
        // A damaged tree can contain itself.
        let mut seen = BTreeSet::from([self.root]);
        while let Some(runs) = directories.pop_front() {
            let Ok(entries) = self.entries(&self.image(runs)) else {
                continue;
            };
            for entry in entries {
                let wanted = if entry.directory {
                    entry.size <= MAX_DIRECTORY && seen.insert(entry.first)
                } else {
                    entry.iso
                };
                if entry.size == 0 || !wanted {
                    continue;
                }
                let Ok(runs) = self.runs(entry.first, Some(entry.size), entry.contiguous) else {
                    continue;
                };
                if entry.directory {
                    directories.push_back(runs);
                } else if let Some(result) = check(self.image(runs)) {
                    return Ok(Some(result));
                }
            }
        }
        Ok(None)
    }
}

/// Find the live medium `id` among the ISO images on exFAT partitions. Copies
/// of an image have the same contents, so take the first.
pub fn find_live<T>(
    id: &str,
    devices: impl IntoIterator<Item = (T, Arc<dyn BlockDevice>)>,
) -> FsResult<(T, Volume)> {
    for (name, disk) in devices {
        for start in partitions(&*disk) {
            let Ok(volume) = ExFat::open(disk.clone(), start) else {
                continue;
            };
            let mut check = |image| {
                let image: Arc<dyn BlockDevice> = Arc::new(image);
                Volume::find_live(id, [((), image)]).ok()
            };
            if let Ok(Some(((), found))) = volume.search(&mut check) {
                return Ok((name, found));
            }
        }
    }
    Err(Errno::ENOENT)
}

impl BlockDevice for Image {
    fn device_id(&self) -> u64 {
        self.id
    }
    fn block_size(&self) -> usize {
        BLOCK as usize
    }
    fn block_count(&self) -> u64 {
        self.size / BLOCK
    }
    fn is_read_only(&self) -> bool {
        true
    }
    fn read_blocks(&self, start: u64, out: &mut [u8]) -> FsResult<()> {
        if out.is_empty() || !out.len().is_multiple_of(BLOCK as usize) {
            return Err(Errno::EINVAL);
        }
        let mut skip = start.checked_mul(BLOCK).ok_or(Errno::EIO)?;
        if skip
            .checked_add(out.len() as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(Errno::EIO);
        }
        let bs = self.disk.block_size() as u64;
        let mut out = out;
        for run in &self.runs {
            if skip >= run.size {
                skip -= run.size;
                continue;
            }
            let mut at = run.start + skip;
            let count = (run.size - skip).min(out.len() as u64) as usize;
            let (mut part, rest) = out.split_at_mut(count);
            skip = 0;
            while !part.is_empty() {
                let inside = (at % bs) as usize;
                let whole = part.len() / bs as usize * bs as usize;
                let done = if inside == 0 && whole != 0 {
                    self.disk.read_blocks(at / bs, &mut part[..whole])?;
                    whole
                } else {
                    let mut block = vec![0; bs as usize];
                    self.disk.read_block(at / bs, &mut block)?;
                    let done = part.len().min(bs as usize - inside);
                    part[..done].copy_from_slice(&block[inside..inside + done]);
                    done
                };
                part = &mut part[done..];
                at += done as u64;
            }
            out = rest;
            if out.is_empty() {
                return Ok(());
            }
        }
        Err(Errno::EIO)
    }
    fn write_blocks(&self, _: u64, _: &[u8]) -> FsResult<()> {
        Err(Errno::EROFS)
    }
}
