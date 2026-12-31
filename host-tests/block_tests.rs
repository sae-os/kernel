use crate::fs::block::{BlockDevice, CrashDisk, PartitionDevice, RamDisk, crc32, parse_gpt};
use crate::fs::ramfs::RamFs;
use crate::fs::vfs::Vfs;
use crate::fs::{Errno, FileTable, InodeKind, OpenFlags};
use alloc::sync::Arc;

#[test]
fn ramdisk_multiblock_and_scatter_gather() {
    let disk = RamDisk::new(512, 16).unwrap();
    let mut w = [0u8; 1536];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    disk.write_blocks(2, &w).unwrap();

    let mut b0 = [0u8; 512];
    let mut b1 = [0u8; 512];
    let mut b2 = [0u8; 512];
    disk.read_blocks_vec(2, &mut [&mut b0, &mut b1, &mut b2])
        .unwrap();
    assert_eq!(&b0[..], &w[0..512]);
    assert_eq!(&b1[..], &w[512..1024]);
    assert_eq!(&b2[..], &w[1024..1536]);

    // Write via scatter-gather and verify via contiguous read.
    let s0 = [0xAAu8; 512];
    let s1 = [0x55u8; 512];
    disk.write_blocks_vec(10, &[&s0, &s1]).unwrap();
    let mut out = [0u8; 1024];
    disk.read_blocks(10, &mut out).unwrap();
    assert_eq!(&out[..512], &s0[..]);
    assert_eq!(&out[512..], &s1[..]);

    // Bounds & alignment errors.
    assert_eq!(disk.read_blocks(15, &mut out), Err(Errno::EIO));
    assert_eq!(disk.read_blocks(0, &mut [0u8; 100]), Err(Errno::EINVAL));
    disk.set_read_only(true);
    assert_eq!(disk.write_block(0, &s0), Err(Errno::EROFS));
}

#[test]
fn crash_disk_durability_and_error_injection() {
    let disk = CrashDisk::new(512, 8).unwrap();
    let a = [0x11u8; 512];
    let b = [0x22u8; 512];

    disk.write_block(1, &a).unwrap();
    disk.flush().unwrap();
    disk.write_block(2, &b).unwrap();

    // Before crash, both are visible.
    let mut buf = [0u8; 512];
    disk.read_block(2, &mut buf).unwrap();
    assert_eq!(buf, b);

    // Crash discards unflushed block 2, preserves flushed block 1.
    disk.simulate_crash();
    disk.read_block(1, &mut buf).unwrap();
    assert_eq!(buf, a);
    disk.read_block(2, &mut buf).unwrap();
    assert_eq!(buf, [0u8; 512]);

    disk.set_fail_writes(true);
    assert_eq!(disk.write_block(3, &b), Err(Errno::EIO));
    assert_eq!(disk.flush(), Err(Errno::EIO));
}

#[test]
fn partition_device_translates_and_clamps() {
    let parent = Arc::new(RamDisk::new(512, 32).unwrap());
    let part = PartitionDevice::new(parent.clone(), 8, 4).unwrap();
    let payload = [0x77u8; 1024];
    part.write_blocks(1, &payload).unwrap();

    // Must land at parent blocks 9..11.
    let mut check = [0u8; 1024];
    parent.read_blocks(9, &mut check).unwrap();
    assert_eq!(check, payload);

    // Out of partition bounds fails even though parent has more blocks.
    assert_eq!(part.read_blocks(3, &mut check), Err(Errno::EIO));
    assert!(PartitionDevice::new(parent, 30, 4).is_err());
}

fn build_gpt_disk(total_blocks: u64, parts: &[(u64, u64)]) -> RamDisk {
    let disk = RamDisk::new(512, total_blocks).unwrap();
    let mut entries = vec![0u8; 128 * 128]; // 128 entries * 128 bytes = 32 sectors (LBA 2..34)
    for (i, &(first, last)) in parts.iter().enumerate() {
        let off = i * 128;
        // Non-zero Linux filesystem type GUID.
        entries[off..off + 16].copy_from_slice(&[
            0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47,
            0x7D, 0xE4,
        ]);
        entries[off + 16] = (i + 1) as u8;
        entries[off + 32..off + 40].copy_from_slice(&first.to_le_bytes());
        entries[off + 40..off + 48].copy_from_slice(&last.to_le_bytes());
    }
    let entries_crc = crc32(&entries);
    disk.write_blocks(2, &entries).unwrap();

    let mut header = [0u8; 512];
    header[0..8].copy_from_slice(b"EFI PART");
    header[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
    header[12..16].copy_from_slice(&92u32.to_le_bytes());
    header[24..32].copy_from_slice(&1u64.to_le_bytes()); // my_lba
    header[32..40].copy_from_slice(&(total_blocks - 1).to_le_bytes()); // alternate_lba
    header[40..48].copy_from_slice(&34u64.to_le_bytes()); // first_usable
    header[48..56].copy_from_slice(&(total_blocks - 34).to_le_bytes()); // last_usable
    header[72..80].copy_from_slice(&2u64.to_le_bytes()); // entries_lba
    header[80..84].copy_from_slice(&128u32.to_le_bytes()); // num_entries
    header[84..88].copy_from_slice(&128u32.to_le_bytes()); // entry_size
    header[88..92].copy_from_slice(&entries_crc.to_le_bytes());
    let header_crc = crc32(&header[..92]);
    header[16..20].copy_from_slice(&header_crc.to_le_bytes());
    disk.write_block(1, &header).unwrap();
    disk
}

#[test]
fn gpt_parser_valid_and_corrupted() {
    // Non-GPT disk returns empty.
    let blank = RamDisk::new(512, 128).unwrap();
    assert!(parse_gpt(&blank).unwrap().is_empty());

    // Valid GPT with 2 partitions.
    let disk = build_gpt_disk(256, &[(40, 100), (101, 200)]);
    let parsed = parse_gpt(&disk).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].index, 1);
    assert_eq!((parsed[0].first_lba, parsed[0].last_lba), (40, 100));
    assert_eq!(parsed[1].index, 2);
    assert_eq!((parsed[1].first_lba, parsed[1].last_lba), (101, 200));

    // Corrupt a byte in the partition array -> EINVAL.
    let mut sector = [0u8; 512];
    disk.read_block(2, &mut sector).unwrap();
    sector[5] ^= 0xff;
    disk.write_block(2, &sector).unwrap();
    assert_eq!(parse_gpt(&disk), Err(Errno::EINVAL));

    // Corrupt header CRC -> EINVAL.
    let disk2 = build_gpt_disk(256, &[(40, 100)]);
    disk2.read_block(1, &mut sector).unwrap();
    sector[16] ^= 0x01;
    disk2.write_block(1, &sector).unwrap();
    assert_eq!(parse_gpt(&disk2), Err(Errno::EINVAL));
}

#[test]
fn vfs_symlinks_and_unmount() {
    let vfs = Vfs::new();
    let files = FileTable::new();
    vfs.mount("/", RamFs::new()).unwrap();
    vfs.mkdir("/dir").unwrap();
    let fd = vfs
        .open(
            &files,
            "/dir/target.txt",
            OpenFlags::READ_WRITE | OpenFlags::CREATE,
        )
        .unwrap();
    vfs.write(&files, fd, b"hello").unwrap();
    vfs.close(&files, fd).unwrap();

    // Relative and absolute symlinks.
    vfs.symlink("target.txt", "/dir/rel").unwrap();
    vfs.symlink("/dir/rel", "/abs").unwrap();
    assert_eq!(vfs.readlink("/dir/rel").unwrap(), "target.txt");
    assert_eq!(vfs.lstat("/abs").unwrap().kind, InodeKind::Symlink);
    assert_eq!(vfs.stat("/abs").unwrap().kind, InodeKind::File);
    assert_eq!(vfs.stat("/abs").unwrap().size, 5);

    // Symlink loop returns ELOOP.
    vfs.symlink("/loop_b", "/loop_a").unwrap();
    vfs.symlink("/loop_a", "/loop_b").unwrap();
    assert_eq!(vfs.stat("/loop_a"), Err(Errno::ELOOP));
    assert_eq!(vfs.lstat("/loop_a").unwrap().kind, InodeKind::Symlink);

    // Mount & unmount.
    vfs.mkdir("/mnt").unwrap();
    vfs.mount("/mnt", RamFs::new()).unwrap();
    assert_eq!(vfs.unmount("/"), Err(Errno::EBUSY));
    vfs.sync_all().unwrap();
    vfs.unmount("/mnt").unwrap();
    assert_eq!(vfs.unmount("/mnt"), Err(Errno::EINVAL));
}

fn iso_number(dst: &mut [u8], n: u32) {
    let half = dst.len() / 2;
    dst[..half].copy_from_slice(&n.to_le_bytes()[..half]);
    dst[half..].copy_from_slice(&n.to_be_bytes()[4 - half..]);
}

fn iso_entry(dst: &mut [u8], name: &[u8], start: u32, size: u32, flags: u8) {
    dst[0] = (33 + name.len()).next_multiple_of(2) as u8;
    iso_number(&mut dst[2..10], start);
    iso_number(&mut dst[10..18], size);
    dst[25] = flags;
    iso_number(&mut dst[28..32], 1);
    dst[32] = name.len() as u8;
    dst[33..33 + name.len()].copy_from_slice(name);
}

#[test]
fn iso9660_contiguous_image() {
    use crate::fs::Errno::*;
    use crate::fs::iso9660::Volume;
    use iso_entry as entry;
    use iso_number as both;
    let mut image = vec![0; 24 * 2048];
    let pvd = &mut image[16 * 2048..17 * 2048];
    pvd[..7].copy_from_slice(b"\x01CD001\x01");
    both(&mut pvd[80..88], 24);
    both(&mut pvd[128..132], 2048);
    entry(&mut pvd[156..], &[0], 18, 2048, 2);
    entry(&mut image[18 * 2048..], b"SAEOS", 19, 4096, 2);
    let record = 20 * 2048;
    entry(&mut image[record..], b"ROOT.SQF;1", 21, 4097, 0);
    let data = 21 * 2048;
    for (i, b) in image[data..].iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let volume =
        |bs, bytes| Volume::open(Arc::new(RamDisk::from_bytes(bs, bytes).unwrap())).unwrap();
    for bs in [512, 1024, 2048] {
        let vol = volume(bs, image.clone());
        assert!(matches!(vol.file("missing"), Err(ENOENT)));
        let file = vol.file("/saeos/root.sqf").unwrap();
        let mut buf = [0; 4096];
        assert_eq!(file.read_at(15, &mut buf), Ok(4082));
        assert_eq!(&buf[..4082], &image[data + 15..data + 4097]);
        assert_eq!(file.read_at(u64::MAX, &mut buf), Ok(0));
        file.read_blocks(0, &mut buf).unwrap();
        assert_eq!(buf, image[data..data + 4096]);
        assert_eq!(file.read_blocks(1, &mut buf), Err(EIO));
        assert_eq!(file.write_blocks(0, &buf), Err(EROFS));
    }
    for (offset, value) in [(0, 12), (2, 22), (25, 128), (32, 255)] {
        let mut bad = image.clone();
        bad[record + offset] = value;
        assert!(matches!(volume(512, bad).file("SAEOS/ROOT.SQF"), Err(EIO)));
    }
    both(&mut image[record + 2..record + 10], 23);
    assert!(matches!(
        volume(2048, image).file("SAEOS/ROOT.SQF"),
        Err(EIO)
    ));
}

/// An exFAT partition at block 8 with 1 KiB clusters. The heap starts at block
/// 16 of the partition and the root directory is cluster 2.
struct ExFatImage(Vec<u8>);

impl ExFatImage {
    const PART: usize = 8 * 512;
    const FAT: usize = Self::PART + 4 * 512;

    fn new() -> Self {
        let mut disk = vec![0; 256 * 1024];
        disk[446 + 4] = 7;
        disk[446 + 8] = 8;
        disk[510..512].copy_from_slice(&[0x55, 0xaa]);
        let boot = &mut disk[Self::PART..];
        boot[3..11].copy_from_slice(b"EXFAT   ");
        boot[80] = 4;
        boot[88] = 16;
        boot[92] = 200;
        boot[96] = 2;
        boot[108..110].copy_from_slice(&[9, 1]);
        boot[510..512].copy_from_slice(&[0x55, 0xaa]);
        let mut image = Self(disk);
        image.chain(&[2]);
        image
    }

    fn cluster(&mut self, n: u32) -> &mut [u8] {
        let at = Self::PART + 16 * 512 + (n as usize - 2) * 1024;
        &mut self.0[at..at + 1024]
    }

    fn link(&mut self, from: u32, to: u32) {
        let at = Self::FAT + from as usize * 4;
        self.0[at..at + 4].copy_from_slice(&to.to_le_bytes());
    }

    fn chain(&mut self, clusters: &[u32]) {
        for pair in clusters.windows(2) {
            self.link(pair[0], pair[1]);
        }
        self.link(*clusters.last().unwrap(), u32::MAX);
    }

    /// Add an entry to the directory in `parent` and store `data`. A file
    /// without a chain in the FAT is `contiguous`.
    fn add(
        &mut self,
        parent: u32,
        name: &str,
        dir: bool,
        at: &[u32],
        data: &[u8],
        contiguous: bool,
    ) {
        for (n, part) in at.iter().zip(data.chunks(1024)) {
            self.cluster(*n)[..part.len()].copy_from_slice(part);
        }
        if !contiguous {
            self.chain(at);
        }
        let name: Vec<u16> = name.encode_utf16().collect();
        let mut set = vec![0; 64];
        set[0] = 0x85;
        set[1] = 1 + name.len().div_ceil(15) as u8;
        set[4] = if dir { 0x10 } else { 0x20 };
        set[32] = 0xc0;
        set[33] = 1 | u8::from(contiguous) << 1;
        set[35] = name.len() as u8;
        set[52..56].copy_from_slice(&at[0].to_le_bytes());
        set[56..64].copy_from_slice(&(data.len() as u64).to_le_bytes());
        for part in name.chunks(15) {
            let mut entry = vec![0xc1, 0];
            entry.extend(part.iter().flat_map(|c| c.to_le_bytes()));
            entry.resize(32, 0);
            set.extend(entry);
        }
        let parent = self.cluster(parent);
        let free = parent.chunks(32).position(|e| e[0] == 0).unwrap() * 32;
        parent[free..free + set.len()].copy_from_slice(&set);
    }

    fn find(&self, id: &str) -> crate::fs::FsResult<Vec<u8>> {
        let disk: Arc<dyn BlockDevice> =
            Arc::new(RamDisk::from_bytes(512, self.0.clone()).unwrap());
        let (name, volume) = crate::fs::exfat::find_live(id, [("usb1", disk)])?;
        assert_eq!(name, "usb1");
        let file = volume.file("SAEOS/ROOT.SQF")?;
        let mut data = vec![0; file.size() as usize];
        assert_eq!(file.read_at(0, &mut data), Ok(data.len()));
        Ok(data)
    }
}

/// The smallest live medium: `/SAEOS/MEDIA.ID` and a 5000 byte `ROOT.SQF`.
fn live_iso(id: &str) -> (Vec<u8>, Vec<u8>) {
    let mut image = vec![0; 24 * 2048];
    let pvd = &mut image[16 * 2048..17 * 2048];
    pvd[..7].copy_from_slice(b"\x01CD001\x01");
    iso_number(&mut pvd[80..88], 24);
    iso_number(&mut pvd[128..132], 2048);
    iso_entry(&mut pvd[156..], &[0], 18, 2048, 2);
    iso_entry(&mut image[18 * 2048..], b"SAEOS", 19, 2048, 2);
    let directory = &mut image[19 * 2048..];
    iso_entry(directory, b"MEDIA.ID;1", 20, id.len() as u32, 0);
    let next = directory[0] as usize;
    iso_entry(&mut directory[next..], b"ROOT.SQF;1", 21, 5000, 0);
    image[20 * 2048..][..id.len()].copy_from_slice(id.as_bytes());
    let data: Vec<u8> = (0..5000u32).map(|i| (i * 7 % 251) as u8).collect();
    image[21 * 2048..][..5000].copy_from_slice(&data);
    (image, data)
}

#[test]
fn live_image_on_exfat() {
    let (iso, data) = live_iso("one");
    let (other, _) = live_iso("two");
    let run = |start: u32| (start..start + 48).collect::<Vec<_>>();
    // Contiguous, next to another image and a file that is not an image.
    let mut image = ExFatImage::new();
    image.add(2, "notes.txt", false, &[3], b"text", true);
    image.add(2, "other.iso", false, &run(4), &other, true);
    image.add(
        2,
        "a name longer than one entry.ISO",
        false,
        &run(60),
        &iso,
        true,
    );
    assert_eq!(image.find("one").unwrap(), data);
    assert_eq!(image.find("three"), Err(Errno::ENOENT));
    // A copy is not an error.
    image.add(2, "copy.iso", false, &run(120), &iso, true);
    assert_eq!(image.find("one").unwrap(), data);

    // Fragmented, two directories down.
    let mut image = ExFatImage::new();
    image.add(2, "linux", true, &[3], &[0; 1024], true);
    image.add(3, "live", true, &[4], &[0; 1024], false);
    let mut clusters: Vec<u32> = (0..48).map(|i| 10 + i * 3).collect();
    clusters[20..30].reverse();
    image.add(4, "saeos.iso", false, &clusters, &iso, false);
    // A directory that contains itself ends the search too.
    image.add(4, "loop", true, &[3], &[], true);
    let at = image
        .cluster(4)
        .chunks(32)
        .rposition(|e| e[0] == 0xc0)
        .unwrap()
        * 32;
    image.cluster(4)[at + 24..at + 32].copy_from_slice(&1024u64.to_le_bytes());
    assert_eq!(image.find("one").unwrap(), data);
    assert_eq!(image.find("two"), Err(Errno::ENOENT));

    // Damage is not found, and never a panic or an endless loop.
    for (from, to) in [
        (clusters[5], 0),
        (clusters[5], 5000),
        (clusters[5], clusters[4]),
    ] {
        let mut bad = ExFatImage(image.0.clone());
        bad.link(from, to);
        assert_eq!(bad.find("one"), Err(Errno::ENOENT));
    }
    for size in [0, 100, u64::MAX, 1 << 40] {
        let mut bad = ExFatImage(image.0.clone());
        bad.cluster(4)[56..64].copy_from_slice(&size.to_le_bytes());
        assert_eq!(bad.find("one"), Err(Errno::ENOENT));
    }
    for (offset, value) in [
        (3, 0),
        (92, 0),
        (96, 0),
        (96, 255),
        (108, 0),
        (108, 200),
        (109, 200),
    ] {
        let mut bad = ExFatImage(image.0.clone());
        bad.0[ExFatImage::PART + offset] = value;
        assert_eq!(bad.find("one"), Err(Errno::ENOENT));
    }
}

#[test]
#[ignore = "generated by make squashfs-test"]
fn squashfs_on_iso() {
    use crate::fs::{iso9660::Volume, squashfs::SquashFs};
    let image = std::fs::read(std::env::var("SAEOS_TEST_ISO").unwrap()).unwrap();
    for bs in [512, 2048] {
        let disk = Arc::new(RamDisk::from_bytes(bs, image.clone()).unwrap());
        let dev: Arc<dyn BlockDevice> = disk;
        let other: Arc<dyn BlockDevice> = Arc::new(RamDisk::new(bs, 128).unwrap());
        assert!(matches!(
            Volume::find_live("wrong-iso", [(0, dev.clone())]),
            Err(Errno::ENOENT)
        ));
        assert!(matches!(
            Volume::find_live("test-live", [(0, dev.clone()), (1, dev.clone())]),
            Err(Errno::EBUSY)
        ));
        let (id, volume) = Volume::find_live("test-live", [(0, other), (1, dev)]).unwrap();
        assert_eq!(id, 1);
        let file = volume.file("/SAEOS/ROOT.SQF").unwrap();
        let mut bytes = vec![0; file.size() as usize];
        file.read_at(0, &mut bytes).unwrap();
        let inode_table = u64::from_le_bytes(bytes[64..72].try_into().unwrap()) as usize;
        let root_ref = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        for offset in [0, 20, 28, inode_table + (root_ref >> 16) as usize] {
            let mut broken = bytes.clone();
            broken[offset..offset + 2].fill(0);
            let disk = RamDisk::from_bytes(512, broken).unwrap();
            assert!(SquashFs::mount(Arc::new(disk)).is_err());
        }
        let fs = SquashFs::mount(Arc::new(file)).unwrap();
        let vfs = Vfs::new();
        vfs.mount("/", fs).unwrap();
        let node = vfs.lookup("/payload").unwrap();
        assert_eq!(node.stat().size, 300_000);
        assert_eq!(node.write_at(0, b"x"), Err(Errno::EROFS));
        assert_eq!(vfs.readlink("/payload").unwrap(), "bin/data");
        let entries = vfs.lookup("/bin").unwrap().entries().unwrap();
        assert_eq!(entries.len(), 602);
        assert_eq!(vfs.stat("/bin/entry-0599").unwrap().size, 0);
        let mut buf = vec![0; 17000];
        for start in [131060, 262100, 0, 299991, 300000] {
            let n = node.read_at(start, &mut buf).unwrap();
            assert_eq!(n, buf.len().min(300000 - start as usize));
            for (i, &b) in buf[..n].iter().enumerate() {
                assert_eq!(b, ((start as usize + i) % 251) as u8);
            }
        }
    }
}

#[test]
fn detached_device_disappears_without_reusing_its_identity() {
    use crate::fs::block::{find_device, register_device, unregister_device};
    let disk = Arc::new(RamDisk::new(512, 4).unwrap());
    let name = "test-usb-unplug";
    register_device(name.into(), disk.clone()).unwrap();
    let handle = find_device(name).unwrap();
    unregister_device(disk.device_id());
    assert!(find_device(name).is_none());
    let replacement = Arc::new(RamDisk::new(512, 4).unwrap());
    register_device(name.into(), replacement.clone()).unwrap();
    unregister_device(handle.device_id());
    assert_eq!(
        find_device(name).unwrap().device_id(),
        replacement.device_id()
    );
    unregister_device(replacement.device_id());
}

#[path = "../src/drivers/scsi.rs"]
mod scsi;

/// Fails each READ CAPACITY with the next (sense key, code), then succeeds.
struct Senses {
    left: std::cell::RefCell<Vec<(u8, u8)>>,
    pauses: std::cell::Cell<usize>,
}

impl scsi::Transport for Senses {
    fn data_in(&self, cdb: &[u8], data: &mut [u8]) -> Result<(), Errno> {
        let mut left = self.left.borrow_mut();
        match (cdb[0], left.first().copied()) {
            (0x25, None) => {
                data[..4].copy_from_slice(&99u32.to_be_bytes());
                data[4..].copy_from_slice(&512u32.to_be_bytes());
                Ok(())
            }
            (0x25, Some(_)) => Err(Errno::EIO),
            (3, Some((key, code))) => {
                left.remove(0);
                (data[2], data[12]) = (key, code);
                Ok(())
            }
            _ => panic!("unexpected command {cdb:?}"),
        }
    }
    fn pause(&self) {
        self.pauses.set(self.pauses.get() + 1);
    }
}

#[test]
fn scsi_capacity_waits_for_the_medium() {
    let run = |senses: &[(u8, u8)]| {
        let drive = Senses {
            left: senses.to_vec().into(),
            pauses: 0.into(),
        };
        (scsi::capacity(&drive), drive.pauses.get())
    };
    assert_eq!(run(&[]), (Ok((100, 512)), 0));
    // Reset, then two reports that the drive is becoming ready.
    assert_eq!(run(&[(6, 0x29), (2, 4), (2, 4)]), (Ok((100, 512)), 2));
    // An empty drive and a medium error fail without waiting.
    assert_eq!(run(&[(2, 0x3a)]), (Err(Errno::EIO), 0));
    assert_eq!(run(&[(3, 0x11)]), (Err(Errno::EIO), 0));
    assert_eq!(run(&[(2, 4); 60]), (Err(Errno::EIO), 50));
}
