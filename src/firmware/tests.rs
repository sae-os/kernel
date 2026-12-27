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

#[test]
fn shared_and_pinned() {
    let c = cache::Cache::new();
    let fw = c
        .get("dev", || Ok(Firmware(Arc::new(vec![1; MAX_FILE]))))
        .unwrap();
    let first = fw.pin().unwrap();
    let second = fw.pin().unwrap();
    assert!(matches!(fw.pin(), Err(Error::Budget)));
    drop(fw);
    assert_eq!(
        c.get("dev", || unreachable!()).unwrap().as_bytes().len(),
        MAX_FILE
    );
    drop((first, second));
    assert_eq!(
        c.get("dev", || Err(Error::Missing)).unwrap_err(),
        Error::Missing
    );
    assert_eq!(
        c.get("dev", || Ok(Firmware(Arc::new(vec![7]))))
            .unwrap()
            .as_bytes(),
        &[7]
    );
}

#[test]
fn firmware_fallback() {
    let vfs = Vfs::new();
    vfs.mount("/", RamFs::new()).unwrap();
    for dir in [
        "/usr",
        "/usr/lib",
        "/usr/lib/firmware",
        "/lib",
        "/lib/firmware",
    ] {
        vfs.mkdir(dir).unwrap();
    }
    let files = FileTable::new();
    let fd = vfs
        .open(
            &files,
            "/usr/lib/firmware/x",
            OpenFlags::WRITE | OpenFlags::CREATE,
        )
        .unwrap();
    vfs.write(&files, fd, b"ok").unwrap();
    assert_eq!(
        cache::providers(&vfs, "x", false).unwrap_err(),
        Error::Missing
    );
    assert_eq!(cache::providers(&vfs, "x", true).unwrap().as_bytes(), b"ok");
    vfs.symlink("/usr/lib/firmware/x", "/lib/firmware/x")
        .unwrap();
    assert_eq!(
        cache::providers(&vfs, "x", true).unwrap_err(),
        Error::Untrusted
    );
}

#[test]
fn firmware_concurrent() {
    let cache = cache::Cache::new();
    let calls = core::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    cache
                        .get("same", || {
                            calls.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                            Ok(Firmware(Arc::new(vec![42])))
                        })
                        .unwrap()
                })
            })
            .collect();
        let handles: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert!(handles.iter().all(|fw| Arc::ptr_eq(&fw.0, &handles[0].0)));
    });
    assert_eq!(calls.into_inner(), 1);
}
