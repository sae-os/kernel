//! Serialize misses under a sleeping lock. No provider may recurse into request.
//! Weak entries never keep the payload alive. Pins are scoped to their guards.
use super::{Error, Firmware, MAX_FILE, load, validate};
use crate::fs::{lock::SleepMutex, vfs::Vfs};
use alloc::{
    string::String,
    sync::{Arc, Weak},
    vec::Vec,
};
use core::sync::atomic::{AtomicUsize, Ordering};

const MAX_ENTRIES: usize = 64;
const MAX_ACTIVE: usize = 8 << 20;
const MAX_PINNED: usize = 4 << 20;
static PINNED: AtomicUsize = AtomicUsize::new(0);

#[must_use = "dropping the guard unpins the firmware"]
pub struct Pin(Firmware);

impl Drop for Pin {
    fn drop(&mut self) {
        PINNED.fetch_sub(self.0.as_bytes().len(), Ordering::Relaxed);
    }
}

impl Firmware {
    /// Each guard reserves its own budget, even if the payload is shared.
    pub fn pin(&self) -> Result<Pin, Error> {
        let size = self.as_bytes().len();
        PINNED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                n.checked_add(size).filter(|total| *total <= MAX_PINNED)
            })
            .map_err(|_| Error::Budget)?;
        Ok(Pin(self.clone()))
    }
}

struct Entry {
    name: String,
    image: Weak<Vec<u8>>,
    bytes: usize,
}
pub(super) struct Cache(SleepMutex<Vec<Entry>>);

impl Cache {
    pub const fn new() -> Self {
        Self(SleepMutex::new(Vec::new()))
    }

    pub fn get(
        &self,
        name: &str,
        fetch: impl FnOnce() -> Result<Firmware, Error>,
    ) -> Result<Firmware, Error> {
        validate(name)?;
        let mut entries = self.0.lock();
        entries.retain(|e| e.image.strong_count() != 0);
        if let Some(image) = entries
            .iter()
            .find(|e| e.name == name)
            .and_then(|e| e.image.upgrade())
        {
            return Ok(Firmware(image));
        }
        if entries.len() >= MAX_ENTRIES {
            return Err(Error::Budget);
        }
        let used = entries.iter().map(|e| e.bytes).sum::<usize>();
        let fw = fetch()?;
        let bytes = fw.as_bytes().len();
        if bytes > MAX_FILE || used + bytes > MAX_ACTIVE {
            return Err(Error::Budget);
        }
        entries.push(Entry {
            name: name.into(),
            image: Arc::downgrade(&fw.0),
            bytes,
        });
        Ok(fw)
    }
}

// Fixed provider order. Only absence allows the next provider to answer.
pub(super) fn providers(vfs: &Vfs, name: &str, runtime: bool) -> Result<Firmware, Error> {
    match load(vfs, "/lib/firmware", name, true) {
        Err(Error::Missing) if runtime => load(vfs, "/usr/lib/firmware", name, false),
        result => result,
    }
}
