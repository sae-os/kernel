//! Implicit ordering of GPU jobs that share a buffer.
//!
//! As in Linux, a job waits for earlier work on its buffers by other clients
//! only. A client orders its own jobs with fences.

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
    pub fn is_idle(&self, gfx_completed: u64, sdma_completed: u64) -> bool {
        self.gfx.last() <= gfx_completed && self.sdma.last() <= sdma_completed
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

    /// Compare with a list of every job, over all orders of three clients.
    #[test]
    fn matches_a_full_history() {
        for mut order in 0..3u32.pow(7) {
            let mut ring = RingUse::default();
            let mut history = [0u64; 3];
            for seq in 1..=7 {
                let client = (order % 3) as usize;
                order /= 3;
                ring.record(seq, client as u64 + 1);
                history[client] = seq;
                for me in 0..3 {
                    let expected = (0..3).filter(|&c| c != me).map(|c| history[c]).max();
                    assert_eq!(Some(ring.last_by_others(me as u64 + 1)), expected);
                }
            }
        }
    }

    #[test]
    fn idle_needs_both_rings() {
        let mut uses = BufferUse::default();
        assert!(uses.is_idle(0, 0));
        uses.gfx.record(3, 1);
        uses.sdma.record(9, 1);
        assert!(!uses.is_idle(3, 8));
        assert!(!uses.is_idle(2, 9));
        assert!(uses.is_idle(3, 9));
    }
}
