use super::*;
use crate::fs::{FileTable, OpenFlags, ramfs::RamFs};

#[test]
fn firmware_snapshot() {
    let vfs = Vfs::new();
    vfs.mount("/", RamFs::new()).unwrap();
    vfs.mkdir("/lib").unwrap();
    vfs.mkdir("/lib/firmware").unwrap();
    let f = FileTable::new();
    let fd = vfs
        .open(
            &f,
            "/lib/firmware/demo",
            OpenFlags::WRITE | OpenFlags::CREATE,
        )
        .unwrap();
    vfs.write(&f, fd, b"test").unwrap();
    let fw = load(&vfs, "/lib/firmware", "demo", true).unwrap();
    assert_eq!(fw.as_bytes(), b"test");
    assert_eq!(
        load(&vfs, "/lib/firmware", "demo", false)
            .unwrap()
            .as_bytes(),
        b"test"
    );
    vfs.symlink("demo", "/lib/firmware/link").unwrap();
    assert_eq!(
        load(&vfs, "/lib/firmware", "link", true).unwrap_err(),
        Error::Untrusted
    );
    assert_eq!(
        load(&vfs, "/lib/firmware", "absent", true).unwrap_err(),
        Error::Missing
    );
}

#[test]
fn firmware_limits() {
    for name in [
        "",
        "a/../file",
        "./x",
        "/file",
        "a//b",
        "x/",
        "a\\b",
        "a\0b",
    ] {
        assert_eq!(validate(name), Err(Error::InvalidName));
    }
    assert_eq!(
        read_exact(0, |_, _| unreachable!()).unwrap_err(),
        Error::Empty
    );
    assert_eq!(
        read_exact(u64::MAX, |_, _| unreachable!()).unwrap_err(),
        Error::TooLarge
    );
    assert_eq!(read_exact(10, |_, _| Ok(0)).unwrap_err(), Error::ShortRead);
    assert_eq!(
        read_exact(4, |i, b| {
            b[0] = i as u8;
            Ok(1)
        })
        .unwrap()
        .as_bytes(),
        &[0, 1, 2, 3]
    );
}
