//! CPU time split into user and system time, as in Linux.
//!
//! The scheduler measures exactly how long a task ran, but not in which mode.
//! Each timer tick samples the mode, and the exact time is divided in the
//! ratio of the samples.

use super::Nanos;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuTime {
    pub user: Nanos,
    pub system: Nanos,
}

impl CpuTime {
    pub fn add(&mut self, other: Self) {
        self.user = self.user.saturating_add(other.user);
        self.system = self.system.saturating_add(other.system);
    }
}

/// How often the timer found a task in each mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModeTicks {
    pub user: u64,
    pub system: u64,
}

/// What the timer found a CPU doing, in ticks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuTicks {
    pub user: u64,
    /// In user mode, in a task with a positive nice value.
    pub nice: u64,
    pub system: u64,
    pub idle: u64,
}

impl ModeTicks {
    pub fn count(&mut self, user: bool) {
        if user {
            self.user += 1;
        } else {
            self.system += 1;
        }
    }

    pub fn add(&mut self, other: Self) {
        self.user += other.user;
        self.system += other.system;
    }

    /// Divide `runtime`. `reported` is the previous result: neither time ever
    /// goes back, although the ratio changes.
    pub fn split(self, runtime: Nanos, reported: &mut CpuTime) -> CpuTime {
        if runtime > reported.user.saturating_add(reported.system) {
            let ticks = self.user + self.system;
            let system = if self.system == 0 {
                0
            } else {
                (u128::from(runtime) * u128::from(self.system) / u128::from(ticks)) as Nanos
            };
            let system = system.clamp(reported.system, runtime - reported.user);
            *reported = CpuTime {
                user: runtime - system,
                system,
            };
        }
        *reported
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_is_divided_in_the_ratio_of_the_samples() {
        let ticks = ModeTicks { user: 3, system: 1 };
        let time = ticks.split(1000, &mut CpuTime::default());
        assert_eq!((time.user, time.system), (750, 250));
        // Never sampled: user time, as in Linux.
        let time = ModeTicks::default().split(9, &mut CpuTime::default());
        assert_eq!((time.user, time.system), (9, 0));
    }

    #[test]
    fn neither_time_goes_back() {
        let mut reported = CpuTime::default();
        let mut ticks = ModeTicks { user: 0, system: 5 };
        assert_eq!(ticks.split(500, &mut reported).system, 500);
        ticks.user = 95;
        let time = ticks.split(600, &mut reported);
        assert_eq!((time.user, time.system), (100, 500));
        assert_eq!(ticks.split(550, &mut reported), time);
        let time = ticks.split(100_000, &mut reported);
        assert_eq!((time.user, time.system), (95_000, 5_000));
    }
}
