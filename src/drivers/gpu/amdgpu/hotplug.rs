//! Pure-Rust HDMI hotplug state machine with generation tracking and pending
//! flip cancellation. Zero `unsafe`.

#[cfg(not(host_model))]
use super::edid::DisplayMode;
#[cfg(host_model)]
use crate::amdgpu_edid::DisplayMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkState {
    Disconnected,
    Probing {
        generation: u64,
    },
    Active {
        generation: u64,
        mode: DisplayMode,
        pending_flip: Option<u64>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotplugAction {
    None,
    BeginProbe {
        generation: u64,
    },
    TeardownAndDisconnect {
        cancelled_flip: Option<u64>,
    },
    TeardownAndReprobe {
        cancelled_flip: Option<u64>,
        new_generation: u64,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct HotplugMachine {
    state: LinkState,
    next_generation: u64,
    hpd_events: u32,
    disconnects: u32,
    reconnects: u32,
    probe_failures: u32,
}

impl HotplugMachine {
    pub const fn new() -> Self {
        Self {
            state: LinkState::Disconnected,
            next_generation: 0,
            hpd_events: 0,
            disconnects: 0,
            reconnects: 0,
            probe_failures: 0,
        }
    }

    #[allow(dead_code)]
    pub const fn state(&self) -> LinkState {
        self.state
    }

    #[allow(dead_code)]
    pub const fn active_generation(&self) -> Option<u64> {
        match self.state {
            LinkState::Active { generation, .. } => Some(generation),
            _ => None,
        }
    }

    pub const fn stats(&self) -> (u32, u32, u32, u32) {
        (
            self.hpd_events,
            self.disconnects,
            self.reconnects,
            self.probe_failures,
        )
    }

    fn alloc_generation(&mut self) -> u64 {
        self.next_generation = self.next_generation.saturating_add(1);
        self.next_generation
    }

    /// Process a debounced HPD sense observation (`connected = true/false`).
    pub fn on_hpd(&mut self, connected: bool) -> HotplugAction {
        self.hpd_events = self.hpd_events.saturating_add(1);
        match (self.state, connected) {
            (LinkState::Disconnected, false) => HotplugAction::None,
            (LinkState::Disconnected, true) => {
                let generation = self.alloc_generation();
                self.state = LinkState::Probing { generation };
                if generation > 1 {
                    self.reconnects = self.reconnects.saturating_add(1);
                }
                HotplugAction::BeginProbe { generation }
            }
            (LinkState::Probing { .. }, false) => {
                self.state = LinkState::Disconnected;
                self.disconnects = self.disconnects.saturating_add(1);
                HotplugAction::None
            }
            (LinkState::Probing { .. }, true) => {
                // Bounce while already probing: bump generation so stale EDID results are rejected.
                let generation = self.alloc_generation();
                self.state = LinkState::Probing { generation };
                HotplugAction::BeginProbe { generation }
            }
            (LinkState::Active { pending_flip, .. }, false) => {
                self.state = LinkState::Disconnected;
                self.disconnects = self.disconnects.saturating_add(1);
                HotplugAction::TeardownAndDisconnect {
                    cancelled_flip: pending_flip,
                }
            }
            (LinkState::Active { pending_flip, .. }, true) => {
                // Short HPD pulse / rapid unplug+replug while active: tear down old link,
                // cancel any pending flip, and re-probe EDID cleanly on a new generation.
                let generation = self.alloc_generation();
                self.state = LinkState::Probing { generation };
                self.disconnects = self.disconnects.saturating_add(1);
                self.reconnects = self.reconnects.saturating_add(1);
                HotplugAction::TeardownAndReprobe {
                    cancelled_flip: pending_flip,
                    new_generation: generation,
                }
            }
        }
    }

    /// Complete an EDID probe + modeset for `generation`. Rejects stale
    /// generations if an HPD bounce happened mid-probe.
    pub fn on_probe_success(
        &mut self,
        generation: u64,
        mode: DisplayMode,
    ) -> Result<(), &'static str> {
        match self.state {
            LinkState::Probing { generation: cur } if cur == generation => {
                self.state = LinkState::Active {
                    generation,
                    mode,
                    pending_flip: None,
                };
                Ok(())
            }
            _ => Err("stale hotplug generation"),
        }
    }

    /// Record a failed DDC/EDID/modeset probe for `generation` and return to `Disconnected`.
    pub fn on_probe_failure(&mut self, generation: u64) {
        self.probe_failures = self.probe_failures.saturating_add(1);
        if matches!(self.state, LinkState::Probing { generation: cur } if cur == generation) {
            self.state = LinkState::Disconnected;
        }
    }

    /// Arm a synchronous page flip on the currently active link generation.
    pub fn begin_flip(&mut self, generation: u64, flip_id: u64) -> Result<(), &'static str> {
        match &mut self.state {
            LinkState::Active {
                generation: cur,
                pending_flip,
                ..
            } if *cur == generation => {
                if pending_flip.is_some() {
                    return Err("flip already pending");
                }
                *pending_flip = Some(flip_id);
                Ok(())
            }
            _ => Err("link not active for flip"),
        }
    }

    /// Complete a pending page flip if it matches the active generation and ID.
    pub fn complete_flip(&mut self, generation: u64, flip_id: u64) -> Result<(), &'static str> {
        match &mut self.state {
            LinkState::Active {
                generation: cur,
                pending_flip,
                ..
            } if *cur == generation && *pending_flip == Some(flip_id) => {
                *pending_flip = None;
                Ok(())
            }
            _ => Err("stale or unmatched flip completion"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amdgpu_edid::ModeSource;

    fn sample_mode() -> DisplayMode {
        DisplayMode {
            width: 1280,
            height: 720,
            h_total: 1650,
            h_sync_start: 1390,
            h_sync_end: 1430,
            v_total: 750,
            v_sync_start: 725,
            v_sync_end: 730,
            pixel_clock_khz: 74_250,
            hsync_pos: true,
            vsync_pos: true,
            interlaced: false,
            vic: 4,
            aspect_16_9: true,
            source: ModeSource::BaseDtd,
        }
    }

    #[test]
    fn boot_unplugged_then_connect_flip_unplug_reconnect() {
        let mut sm = HotplugMachine::new();
        assert_eq!(sm.state(), LinkState::Disconnected);
        assert_eq!(sm.on_hpd(false), HotplugAction::None);

        assert_eq!(sm.on_hpd(true), HotplugAction::BeginProbe { generation: 1 });
        sm.on_probe_success(1, sample_mode()).unwrap();
        assert_eq!(sm.active_generation(), Some(1));

        sm.begin_flip(1, 42).unwrap();
        // Live cable unplug while flip 42 is in flight!
        assert_eq!(
            sm.on_hpd(false),
            HotplugAction::TeardownAndDisconnect {
                cancelled_flip: Some(42)
            }
        );
        assert_eq!(sm.state(), LinkState::Disconnected);
        // Late completion from old generation must be rejected.
        assert!(sm.complete_flip(1, 42).is_err());

        // Live reconnect -> new generation 2
        assert_eq!(sm.on_hpd(true), HotplugAction::BeginProbe { generation: 2 });
        sm.on_probe_success(2, sample_mode()).unwrap();
        assert_eq!(sm.active_generation(), Some(2));
        sm.begin_flip(2, 1).unwrap();
        sm.complete_flip(2, 1).unwrap();
        assert_eq!(sm.stats(), (4, 1, 1, 0));
    }

    #[test]
    fn reused_flip_id_survives_stale_completions_after_reconnect() {
        let mut sm = HotplugMachine::new();
        sm.on_hpd(true);
        sm.on_probe_success(1, sample_mode()).unwrap();
        sm.begin_flip(1, 1).unwrap();
        sm.on_hpd(false);
        sm.on_hpd(true);
        sm.on_probe_success(2, sample_mode()).unwrap();
        sm.begin_flip(2, 1).unwrap();

        // Each link starts numbering flips at one. Old work must never
        // retire the new front buffer, even when the numeric IDs match.
        assert!(sm.complete_flip(1, 1).is_err());
        assert!(sm.complete_flip(2, 2).is_err());
        assert!(sm.begin_flip(2, 2).is_err());
        sm.complete_flip(2, 1).unwrap();
        assert!(sm.complete_flip(2, 1).is_err());
        sm.begin_flip(2, 2).unwrap();
    }

    #[test]
    fn rapid_hpd_bounce_and_loss_during_ddc() {
        let mut sm = HotplugMachine::new();
        assert_eq!(sm.on_hpd(true), HotplugAction::BeginProbe { generation: 1 });
        // HPD drops mid-DDC read
        assert_eq!(sm.on_hpd(false), HotplugAction::None);
        // Late EDID result for generation 1 must be rejected!
        assert!(sm.on_probe_success(1, sample_mode()).is_err());
        assert_eq!(sm.state(), LinkState::Disconnected);

        // Bounce: connect -> connect (pulse) -> invalid EDID -> connect -> success
        assert_eq!(sm.on_hpd(true), HotplugAction::BeginProbe { generation: 2 });
        assert_eq!(sm.on_hpd(true), HotplugAction::BeginProbe { generation: 3 });
        assert!(sm.on_probe_success(2, sample_mode()).is_err());
        // Invalid EDID on generation 3
        sm.on_probe_failure(3);
        assert_eq!(sm.state(), LinkState::Disconnected);

        // Next connect succeeds
        assert_eq!(sm.on_hpd(true), HotplugAction::BeginProbe { generation: 4 });
        sm.on_probe_success(4, sample_mode()).unwrap();
        assert_eq!(sm.active_generation(), Some(4));

        // Short pulse while active with pending flip triggers teardown + reprobe
        sm.begin_flip(4, 99).unwrap();
        assert_eq!(
            sm.on_hpd(true),
            HotplugAction::TeardownAndReprobe {
                cancelled_flip: Some(99),
                new_generation: 5,
            }
        );
        sm.on_probe_success(5, sample_mode()).unwrap();
        assert_eq!(sm.active_generation(), Some(5));
    }
}
