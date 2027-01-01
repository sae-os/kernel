//! The implicit ordering of jobs that share a buffer. As in Linux, a job waits for
//! earlier work on its buffers by other clients only. A client orders its own jobs
//! with fences.

#[cfg(host_model)]
use super::drm_sync::Fence;
#[cfg(not(host_model))]
use crate::drivers::drm::sync::Fence;

/// The client of work that came as a fence from user space.
const UNKNOWN_CLIENT: u64 = 0;

/// The jobs on one ring that used a buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingUse {
    last: u64,
    client: u64,
    /// The newest job by any client except `client`.
    others: u64,
}

impl RingUse {
    pub fn record(&mut self, seq: u64, client: u64) {
        if self.client != client {
            self.others = self.last;
            self.client = client;
        }
        self.last = seq;
    }

    /// Add work of an unknown client, which may be older than the newest job.
    pub fn import(&mut self, seq: u64) {
        if seq > self.last {
            self.record(seq, UNKNOWN_CLIENT);
        } else if self.client != UNKNOWN_CLIENT {
            self.others = self.others.max(seq);
        }
    }

    /// The newest job, whoever sent it. Zero means there is none.
    pub fn last(&self) -> u64 {
        self.last
    }

    /// The newest job that `client` did not send. Zero means there is none.
    pub fn last_by_others(&self, client: u64) -> u64 {
        if self.client == client {
            self.others
        } else {
            self.last
        }
    }
}

/// The jobs that used a buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferUse {
    pub gfx: RingUse,
    pub sdma: RingUse,
}

impl BufferUse {
    pub fn fence(&self) -> Fence {
        Fence {
            gfx: self.gfx.last(),
            sdma: self.sdma.last(),
        }
    }

    pub fn fence_of_others(&self, client: u64) -> Fence {
        Fence {
            gfx: self.gfx.last_by_others(client),
            sdma: self.sdma.last_by_others(client),
        }
    }

    pub fn import(&mut self, fence: Fence) {
        self.gfx.import(fence.gfx);
        self.sdma.import(fence.sdma);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_client_does_not_wait_for_itself() {
        let mut ring = RingUse::default();
        assert_eq!(ring.last_by_others(1), 0);
        ring.record(5, 1);
        ring.record(6, 1);
        assert_eq!(ring.last(), 6);
        assert_eq!(ring.last_by_others(1), 0);
        assert_eq!(ring.last_by_others(2), 6);
    }

    #[test]
    fn an_older_job_of_another_client_is_not_forgotten() {
        let mut ring = RingUse::default();
        ring.record(5, 1);
        ring.record(6, 2);
        ring.record(7, 1);
        ring.record(8, 1);
        assert_eq!(ring.last_by_others(1), 6);
        assert_eq!(ring.last_by_others(2), 8);
        assert_eq!(ring.last_by_others(3), 8);
    }

    /// Compare with a list of every job, over all orders of three clients and
    /// imports of every earlier job.
    #[test]
    fn matches_a_full_history() {
        for import in 0..=7u64 {
            for from in 0..=import {
                for mut order in 0..3u32.pow(7) {
                    let mut ring = RingUse::default();
                    let mut history = [0u64; 3];
                    let mut imported = 0;
                    for seq in 1..=7 {
                        let client = (order % 3) as usize;
                        order /= 3;
                        ring.record(seq, client as u64 + 1);
                        history[client] = seq;
                        if seq == import {
                            ring.import(from);
                            imported = from;
                        }
                        for me in 0..3 {
                            let others = (0..3).filter(|&c| c != me).map(|c| history[c]);
                            let expected = others.max().unwrap().max(imported);
                            assert_eq!(ring.last_by_others(me as u64 + 1), expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_newer_import_counts_for_everyone() {
        let mut uses = BufferUse::default();
        uses.gfx.record(3, 1);
        uses.import(Fence { gfx: 5, sdma: 2 });
        for client in 1..4 {
            assert_eq!(uses.fence_of_others(client), Fence { gfx: 5, sdma: 2 });
        }
        uses.gfx.record(6, 1);
        assert_eq!(uses.fence_of_others(1), Fence { gfx: 5, sdma: 2 });
        assert_eq!(uses.fence(), Fence { gfx: 6, sdma: 2 });
    }
}
