//! Fences and the contents of sync objects.

use alloc::collections::VecDeque;

/// GPU work to wait for, or that is done. Each ring finishes its jobs in order,
/// so its newest job stands for any number of them. Zero means no job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fence {
    pub gfx: u64,
    pub sdma: u64,
}

impl Fence {
    pub const DONE: Self = Self { gfx: 0, sdma: 0 };

    pub fn merge(self, other: Self) -> Self {
        Self {
            gfx: self.gfx.max(other.gfx),
            sdma: self.sdma.max(other.sdma),
        }
    }

    pub fn is_done(self, completed: Self) -> bool {
        self.gfx <= completed.gfx && self.sdma <= completed.sdma
    }
}

/// What sync objects are about. The default is work that is done.
pub trait Work: Clone + Default + PartialEq {
    /// Both.
    fn and(self, other: &Self) -> Self;
}

impl Work for Fence {
    fn and(self, other: &Self) -> Self {
        self.merge(*other)
    }
}

/// What a DRM sync object holds.
#[derive(Debug, Default)]
pub enum Payload<F = Fence> {
    /// Nobody submitted the work yet.
    #[default]
    Empty,
    Binary(F),
    Timeline(Timeline<F>),
}

/// Numbered points. As in Linux, a point also waits for all points before it.
#[derive(Debug, Default)]
pub struct Timeline<F = Fence> {
    signaled: u64,
    /// Ordered by point, and each fence includes the ones before it.
    pending: VecDeque<(u64, F)>,
}

impl<F: Work> Payload<F> {
    /// The fence of a point, or `None` if it was not submitted. Zero asks for
    /// everything that the object holds.
    pub fn find(&self, point: u64) -> Option<F> {
        match self {
            Self::Empty => None,
            Self::Binary(fence) => (point == 0).then(|| fence.clone()),
            Self::Timeline(line) if point == 0 => {
                let last = line.pending.back();
                Some(last.map_or_else(F::default, |(_, fence)| fence.clone()))
            }
            Self::Timeline(line) if point <= line.signaled => Some(F::default()),
            Self::Timeline(line) => line
                .pending
                .iter()
                .find(|&&(at, _)| at >= point)
                .map(|(_, fence)| fence.clone()),
        }
    }

    /// Set a point. Zero replaces everything that the object holds.
    pub fn set(&mut self, point: u64, fence: F, is_done: impl Fn(&F) -> bool) {
        if point == 0 {
            *self = Self::Binary(fence);
            return;
        }
        let fence = fence.and(&self.find(0).unwrap_or_default());
        if !matches!(self, Self::Timeline(_)) {
            *self = Self::Timeline(Timeline {
                signaled: 0,
                pending: VecDeque::new(),
            });
        }
        let Self::Timeline(line) = self else {
            unreachable!()
        };
        line.retire(&is_done);
        // Points must grow. Linux raises a smaller one to the newest.
        let point = point.max(line.last());
        // Points with the same fence count as one. This also bounds the list by
        // the number of jobs on the rings.
        match line.pending.back_mut() {
            Some(last) if last.1 == fence || last.0 == point => *last = (point, fence),
            _ => line.pending.push_back((point, fence)),
        }
        line.retire(&is_done);
    }

    /// The newest point that is done.
    pub fn signaled(&mut self, is_done: impl Fn(&F) -> bool) -> u64 {
        match self {
            Self::Timeline(line) => {
                line.retire(&is_done);
                line.signaled
            }
            _ => 0,
        }
    }

    /// The newest point that was submitted.
    pub fn submitted(&self) -> u64 {
        match self {
            Self::Timeline(line) => line.last(),
            _ => 0,
        }
    }
}

impl<F: Work> Timeline<F> {
    fn last(&self) -> u64 {
        self.pending.back().map_or(self.signaled, |&(at, _)| at)
    }

    fn retire(&mut self, is_done: &impl Fn(&F) -> bool) {
        while let Some((at, fence)) = self.pending.front()
            && is_done(fence)
        {
            self.signaled = *at;
            self.pending.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fence_needs_both_rings() {
        let fence = Fence { gfx: 3, sdma: 9 };
        assert!(Fence::DONE.is_done(Fence::DONE));
        assert!(!fence.is_done(Fence { gfx: 3, sdma: 8 }));
        assert!(!fence.is_done(Fence { gfx: 2, sdma: 9 }));
        assert!(fence.is_done(fence));
        let other = Fence { gfx: 7, sdma: 1 };
        assert_eq!(fence.merge(other), Fence { gfx: 7, sdma: 9 });
    }

    fn gfx(seq: u64) -> Fence {
        Fence { gfx: seq, sdma: 0 }
    }

    /// What is done once the rings are this far.
    fn at(completed: Fence) -> impl Fn(&Fence) -> bool {
        move |fence| fence.is_done(completed)
    }

    #[test]
    fn a_binary_object_has_no_points() {
        let mut object = Payload::<Fence>::default();
        assert_eq!(object.find(0), None);
        object.set(0, gfx(4), at(Fence::DONE));
        assert_eq!(object.find(0), Some(gfx(4)));
        assert_eq!(object.find(1), None);
        assert_eq!((object.signaled(at(gfx(9))), object.submitted()), (0, 0));
    }

    #[test]
    fn a_point_waits_for_the_ones_before_it() {
        let mut object = Payload::<Fence>::default();
        object.set(10, Fence { gfx: 0, sdma: 7 }, at(Fence::DONE));
        object.set(20, gfx(4), at(Fence::DONE));
        assert_eq!(object.find(20), Some(Fence { gfx: 4, sdma: 7 }));
        // A missing point is reached with the next one.
        assert_eq!(object.find(3), object.find(10));
        assert_eq!(object.find(11), object.find(20));
        assert_eq!(object.find(21), None);
        assert_eq!(object.signaled(at(gfx(4))), 0);
        assert_eq!(object.signaled(at(Fence { gfx: 3, sdma: 7 })), 10);
        assert_eq!(object.find(10), Some(Fence::DONE));
        assert_eq!(object.signaled(at(Fence { gfx: 4, sdma: 7 })), 20);
        assert_eq!(object.submitted(), 20);
        assert_eq!(object.find(0), Some(Fence::DONE));
        assert_eq!(object.find(21), None);
    }

    #[test]
    fn a_signal_from_the_cpu_does_not_overtake_jobs() {
        let mut object = Payload::Binary(gfx(2));
        object.set(1, Fence::DONE, at(Fence::DONE));
        assert_eq!(object.signaled(at(gfx(1))), 0);
        assert_eq!(object.signaled(at(gfx(2))), 1);
        object.set(0, gfx(8), at(gfx(2)));
        assert_eq!(object.find(1), None);
        assert_eq!(object.find(0), Some(gfx(8)));
    }

    #[test]
    fn points_do_not_go_back_or_pile_up() {
        let mut object = Payload::<Fence>::default();
        for point in 1..=1000 {
            object.set(point, gfx(5), at(Fence::DONE));
        }
        object.set(7, gfx(6), at(Fence::DONE));
        let Payload::Timeline(line) = &object else {
            panic!()
        };
        assert_eq!(line.pending.len(), 1);
        assert_eq!(object.find(1000), Some(gfx(6)));
        assert_eq!(object.signaled(at(gfx(6))), 1000);
        object.set(3, Fence::DONE, at(gfx(6)));
        assert_eq!(object.submitted(), 1000);
    }
}
