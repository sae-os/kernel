//! The load averages of Linux: the number of runnable tasks, averaged over
//! about 1, 5 and 15 minutes. Fixed point numbers with 11 fractional bits.

use super::Tick;

const ONE: u64 = 1 << 11;
/// Ticks between samples. One more than 5 seconds, as in Linux, so that the
/// samples do not coincide with work done every second.
const INTERVAL: Tick = 5 * 1000 + 1;
/// `ONE / exp(5 s / 1 min)`, and the same for 5 and 15 minutes.
const DECAY: [u64; 3] = [1884, 2014, 2037];

#[derive(Debug, Default)]
pub struct LoadAverage {
    averages: [u64; 3],
    next: Tick,
}

impl LoadAverage {
    pub const fn new() -> Self {
        Self {
            averages: [0; 3],
            next: INTERVAL,
        }
    }

    /// Called on every tick; counts the runnable tasks when a sample is due.
    pub fn tick(&mut self, now: Tick, runnable: impl FnOnce() -> usize) {
        if now < self.next {
            return;
        }
        self.next = now + INTERVAL;
        let active = runnable() as u64 * ONE;
        for (average, decay) in self.averages.iter_mut().zip(DECAY) {
            let mut sum = *average * decay + active * (ONE - decay);
            // Round up while rising, or the average would never get there.
            if active >= *average {
                sum += ONE - 1;
            }
            *average = sum / ONE;
        }
    }

    /// In hundredths, rounded.
    pub fn hundredths(&self) -> [u64; 3] {
        self.averages
            .map(|average| (average + ONE / 200) * 100 / ONE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_number_of_runnable_tasks() {
        let mut load = LoadAverage::new();
        load.tick(INTERVAL - 1, || unreachable!());
        assert_eq!(load.hundredths(), [0, 0, 0]);
        load.tick(INTERVAL, || 1);
        assert_eq!(load.hundredths(), [8, 2, 1]);
        load.tick(INTERVAL + 1, || unreachable!());
        let mut now = INTERVAL;
        for _ in 0..12 {
            now += INTERVAL;
            load.tick(now, || 1);
        }
        // After a bit more than a minute: 1 - 1/e, and less for the others.
        let [one, five, fifteen] = load.hundredths();
        assert!((63..70).contains(&one), "{one}");
        assert!(five < one && fifteen < five);
        for _ in 0..3000 {
            now += INTERVAL;
            load.tick(now, || 2);
        }
        assert_eq!(load.hundredths(), [200, 200, 200]);
        for _ in 0..3000 {
            now += INTERVAL;
            load.tick(now, || 0);
        }
        assert_eq!(load.hundredths(), [0, 0, 0]);
    }
}
