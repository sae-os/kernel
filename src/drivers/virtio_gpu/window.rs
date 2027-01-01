//! Which parts of the window for host memory are free. Nothing here touches the
//! device.

use alloc::collections::BTreeMap;

/// Free parts by their start, with their length. None touches the next one.
pub struct Window {
    free: BTreeMap<u64, u64>,
}

impl Window {
    pub fn new(length: u64) -> Self {
        Self {
            free: BTreeMap::from([(0, length)]),
        }
    }

    /// Take the first part that is large enough.
    pub fn take(&mut self, length: u64) -> Option<u64> {
        let (&start, &free) = self.free.iter().find(|&(_, &free)| free >= length)?;
        self.free.remove(&start);
        if free > length {
            self.free.insert(start + length, free - length);
        }
        Some(start)
    }

    /// Return a part that came from [`Self::take`].
    pub fn give(&mut self, mut start: u64, mut length: u64) {
        if let Some((&before, &free)) = self.free.range(..start).next_back() {
            debug_assert!(before + free <= start);
            if before + free == start {
                start = before;
                length += free;
            }
        }
        if let Some(after) = self.free.remove(&(start + length)) {
            length += after;
        }
        self.free.insert(start, length);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn parts_come_back_as_one() {
        let mut window = Window::new(10);
        assert_eq!(window.take(11), None);
        let parts: Vec<u64> = (0..5).map(|_| window.take(2).unwrap()).collect();
        assert_eq!(parts, [0, 2, 4, 6, 8]);
        assert_eq!(window.take(1), None);
        for part in [2, 6, 4] {
            window.give(part, 2);
        }
        assert_eq!(window.take(7), None);
        assert_eq!(window.take(6), Some(2));
        for (part, length) in [(8, 2), (2, 6), (0, 2)] {
            window.give(part, length);
        }
        assert_eq!(window.free, BTreeMap::from([(0, 10)]));
    }

    /// Random use, next to a list of who has what.
    #[test]
    fn no_part_has_two_owners() {
        let mut window = Window::new(64);
        let mut owner = [0u32; 64];
        let mut held: Vec<(u64, u64)> = Vec::new();
        let mut random = 1u32;
        for round in 1..20_000 {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let pick = (random >> 16) as usize;
            if pick.is_multiple_of(2) && !held.is_empty() {
                let (start, length) = held.swap_remove(pick / 2 % held.len());
                owner[start as usize..][..length as usize].fill(0);
                window.give(start, length);
            } else {
                let length = (pick / 2 % 12 + 1) as u64;
                let fits = owner
                    .windows(length as usize)
                    .any(|part| part.iter().all(|&owner| owner == 0));
                let start = window.take(length);
                assert_eq!(start.is_some(), fits);
                if let Some(start) = start {
                    let part = &mut owner[start as usize..][..length as usize];
                    assert!(part.iter().all(|&owner| owner == 0));
                    part.fill(round);
                    held.push((start, length));
                }
            }
        }
    }
}
