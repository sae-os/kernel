//! Polling HPD in the presentation worker must debounce in wall time:
//! submissions can drive the worker much faster than its idle timer.
pub struct Link {
    pub connected: bool,
    edge: Option<u64>,
}

impl Link {
    pub fn new(connected: bool) -> Self {
        Self {
            connected,
            edge: None,
        }
    }

    pub fn unstable(&self) -> bool {
        self.edge.is_some()
    }

    pub fn changed(&mut self, high: bool, now: u64) -> bool {
        if high == self.connected {
            self.edge = None;
            return false;
        }
        if now.saturating_sub(*self.edge.get_or_insert(now)) < 100_000_000 {
            return false;
        }
        self.connected = high;
        self.edge = None;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounce_restarts_the_full_interval() {
        let mut link = Link::new(true);
        for now in 0..120 {
            assert!(!link.changed(false, now));
        }
        assert!(link.unstable());
        assert!(!link.changed(true, 99_000_000));
        assert!(!link.unstable());
        assert!(!link.changed(false, 100_000_000));
        assert!(!link.changed(false, 199_999_999));
        assert!(link.changed(false, 200_000_000));
        assert!(!link.changed(false, 300_000_000));
        assert!(!link.connected);
    }

    #[test]
    fn disconnected_boot_and_repeated_cycles() {
        let mut link = Link::new(false);
        for i in 0..40 {
            let high = i % 2 == 0;
            let start = i * 200_000_000;
            assert!(!link.changed(high, start));
            assert!(link.changed(high, start + 100_000_000));
            assert!(!link.unstable());
            assert_eq!(link.connected, high);
        }
    }
}
