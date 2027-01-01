//! Bookkeeping of a split queue: which requests the device still has, and how
//! far its fences are. Nothing here touches the device.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

/// Where the parts of a queue of `size` entries are, from the start of its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub size: u16,
    pub avail: u64,
    pub used: u64,
    pub bytes: usize,
}

impl Layout {
    /// `size` must be a power of two.
    pub const fn new(size: u16) -> Self {
        let n = size as u64;
        let avail = n * 16;
        let used = (avail + 6 + n * 2).next_multiple_of(4);
        Self {
            size,
            avail,
            used,
            bytes: (used + 6 + n * 8) as usize,
        }
    }
}

/// Fences that a device signals in order. A refused request comes back early,
/// even if it has a fence. So a fence counts as done only once all fences before
/// it are.
pub struct Fences {
    /// In order, and whether each came back.
    pending: VecDeque<(u64, bool)>,
    newest: u64,
}

impl Fences {
    /// With room for `size` of them, which count from `newest` on.
    pub fn new(size: usize, newest: u64) -> Self {
        Self {
            // Interrupt handlers must not allocate.
            pending: VecDeque::with_capacity(size),
            newest,
        }
    }

    pub fn newest(&self) -> u64 {
        self.newest
    }

    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    pub fn start(&mut self) -> u64 {
        self.newest += 1;
        self.pending.push_back((self.newest, false));
        self.newest
    }

    pub fn finish(&mut self, fence: u64) {
        if let Some(entry) = self.pending.iter_mut().find(|entry| entry.0 == fence) {
            entry.1 = true;
        }
        while let Some((_, true)) = self.pending.front() {
            self.pending.pop_front();
        }
    }

    /// The newest fence that is done, along with all before it.
    pub fn completed(&self) -> u64 {
        self.pending
            .front()
            .map_or(self.newest, |&(oldest, _)| oldest - 1)
    }
}

struct Slot<T> {
    request: T,
    fence: u64,
}

/// The requests that the device has.
///
/// A device may finish them in any order: it holds back the answer to a fenced
/// request until the GPU is done, and answers others at once.
pub struct InFlight<T> {
    /// Descriptors that the device does not have.
    free: Vec<u16>,
    /// The descriptor after each one in a chain.
    next: Vec<Option<u16>>,
    /// By the first descriptor of the chain.
    slots: Vec<Option<Slot<T>>>,
    count: usize,
    fences: Fences,
}

impl<T> InFlight<T> {
    /// Its fences count from `newest` on.
    pub fn new(size: u16, newest: u64) -> Self {
        let size = usize::from(size);
        Self {
            free: (0..size as u16).rev().collect(),
            next: alloc::vec![None; size],
            slots: (0..size).map(|_| None).collect(),
            count: 0,
            fences: Fences::new(size, newest),
        }
    }

    pub fn free(&self) -> usize {
        self.free.len()
    }

    /// The number of requests that the device has.
    pub fn len(&self) -> usize {
        self.count
    }

    /// The fence that the next fenced request gets.
    pub fn next_fence(&self) -> u64 {
        self.fences.newest() + 1
    }

    /// Take `count` descriptors for a request, if there are as many.
    /// Returns them in the order of the chain.
    pub fn start(&mut self, count: usize, fenced: bool, request: T) -> Result<Vec<u16>, T> {
        if count == 0 || count > self.free.len() {
            return Err(request);
        }
        let chain = self.free.split_off(self.free.len() - count);
        for pair in chain.windows(2) {
            self.next[usize::from(pair[0])] = Some(pair[1]);
        }
        let fence = if fenced { self.fences.start() } else { 0 };
        self.slots[usize::from(chain[0])] = Some(Slot { request, fence });
        self.count += 1;
        Ok(chain)
    }

    /// The device returned a chain. `None` means that it did not have it.
    pub fn finish(&mut self, head: u32) -> Option<T> {
        let slot = self.slots.get_mut(head as usize)?.take()?;
        self.count -= 1;
        let mut at = Some(head as u16);
        while let Some(descriptor) = at {
            at = self.next[usize::from(descriptor)].take();
            self.free.push(descriptor);
        }
        if slot.fence != 0 {
            self.fences.finish(slot.fence);
        }
        Some(slot.request)
    }

    /// The newest fence that is done, along with all before it.
    pub fn completed(&self) -> u64 {
        self.fences.completed()
    }

    /// Take a request back from a device that was reset.
    pub fn abandon(&mut self) -> Option<T> {
        let slot = self.slots.iter_mut().find(|slot| slot.is_some())?.take()?;
        self.count -= 1;
        Some(slot.request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_follows_the_specification() {
        assert_eq!(
            Layout::new(2),
            Layout {
                size: 2,
                avail: 32,
                used: 44,
                bytes: 66
            }
        );
        let large = Layout::new(256);
        assert_eq!((large.avail, large.used % 4), (4096, 0));
        assert!(large.used >= large.avail + 6 + 512);
    }

    #[test]
    fn chains_return_their_descriptors() {
        let mut ring = InFlight::new(8, 0);
        let a = ring.start(3, false, 'a').unwrap();
        let b = ring.start(5, false, 'b').unwrap();
        assert!(a.iter().all(|descriptor| !b.contains(descriptor)));
        assert_eq!((ring.free(), ring.len()), (0, 2));
        assert_eq!(ring.start(1, true, 'c'), Err('c'));
        assert_eq!(ring.next_fence(), 1);
        assert_eq!(ring.finish(a[0].into()), Some('a'));
        assert_eq!(ring.free(), 3);
        // Twice, in the middle of a chain, or outside of the ring.
        assert_eq!(ring.finish(a[0].into()), None);
        assert_eq!(ring.finish(b[1].into()), None);
        assert_eq!(ring.finish(8), None);
        assert_eq!(ring.finish(u32::MAX), None);
        assert_eq!(ring.finish(b[0].into()), Some('b'));
        assert_eq!((ring.free(), ring.len()), (8, 0));
    }

    #[test]
    fn a_fence_waits_for_those_before_it() {
        let mut ring = InFlight::new(8, 0);
        let heads: Vec<u32> = (0..4)
            .map(|i| u32::from(ring.start(2, i != 1, i).unwrap()[0]))
            .collect();
        assert_eq!(ring.completed(), 0);
        // One without a fence says nothing.
        ring.finish(heads[1]);
        assert_eq!(ring.completed(), 0);
        ring.finish(heads[3]);
        assert_eq!(ring.completed(), 0);
        ring.finish(heads[0]);
        assert_eq!(ring.completed(), 1);
        ring.finish(heads[2]);
        assert_eq!(ring.completed(), 3);
    }

    /// Every order in which five fenced requests can come back.
    #[test]
    fn fences_are_right_in_any_order() {
        fn visit(order: &mut Vec<usize>) {
            if order.len() < 5 {
                for next in 0..5 {
                    if !order.contains(&next) {
                        order.push(next);
                        visit(order);
                        order.pop();
                    }
                }
                return;
            }
            let mut ring = InFlight::new(5, 0);
            let heads: Vec<u32> = (0..5)
                .map(|i| u32::from(ring.start(1, true, i).unwrap()[0]))
                .collect();
            for done in 1..=5 {
                assert_eq!(ring.finish(heads[order[done - 1]]), Some(order[done - 1]));
                let expected = (0..5).take_while(|i| order[..done].contains(i)).count();
                assert_eq!(ring.completed(), expected as u64);
            }
        }
        visit(&mut Vec::new());
    }

    #[test]
    fn a_reset_returns_everything() {
        let mut ring = InFlight::new(8, 0);
        for i in 0..3 {
            ring.start(2, true, i).unwrap();
        }
        let mut left: Vec<_> = core::iter::from_fn(|| ring.abandon()).collect();
        left.sort_unstable();
        assert_eq!(left, [0, 1, 2]);
        assert_eq!(ring.len(), 0);
    }
}
