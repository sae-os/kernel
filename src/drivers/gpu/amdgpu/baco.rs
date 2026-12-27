//! Polaris10 BACO (Bus Alive, Chip Off) reset sequence.
//!
//! Matches Linux `drivers/gpu/drm/amd/pm/powerplay/hwmgr/polaris_baco.c`,
//! `smu7_baco.c`, and `common_baco.c` using only bounded BAR5 MMIO register
//! accesses through `AtomIo`, without enabling PCI bus mastering.

#[cfg(not(host_model))]
use super::atom_exec::AtomIo;
#[cfg(host_model)]
use crate::amdgpu_atom_exec::AtomIo;

// bif_5_0_d.h / bif_5_0_sh_mask.h
const MM_CC_BIF_BX_FUSESTRAP0: u32 = 0x14d7;
const STRAP_BIF_PX_CAPABLE_MASK: u32 = 0x2;
const MM_BACO_CNTL: u32 = 0x14e5;
const BACO_EN_MASK: u32 = 0x1;
const BACO_BCLK_OFF_MASK: u32 = 0x2;
const BACO_ISO_DIS_MASK: u32 = 0x4;
const BACO_POWER_OFF_MASK: u32 = 0x8;
const BACO_RESET_EN_MASK: u32 = 0x10;
const BACO_MODE_MASK: u32 = 0x40;
const BACO_ANA_ISO_DIS_MASK: u32 = 0x80;
const RCU_BIF_CONFIG_DONE_MASK: u32 = 0x100;
const PWRGOOD_BF_MASK: u32 = 0x200;
const PWRGOOD_MASK: u32 = 0x1c00;
const BACO_BIF_SCLK_SWITCH_MASK: u32 = 0x40000;
const MM_BIF_FB_EN: u32 = 0x1524;
const MM_BIOS_SCRATCH_6: u32 = 0x5cf;
const MM_BIOS_SCRATCH_7: u32 = 0x5d0;

// smu_7_1_3_d.h / smu_7_1_3_sh_mask.h
const MM_GCK_SMC_IND_INDEX: u32 = 0x80;
const MM_GCK_SMC_IND_DATA: u32 = 0x81;
const MM_GPIOPAD_MASK: u32 = 0x182;
const MM_GPIOPAD_EN: u32 = 0x184;
const MM_GPIOPAD_PU_EN: u32 = 0x192;
const MM_GPIOPAD_PD_EN: u32 = 0x193;
const IX_GCK_DFS_BYPASS_CNTL: u32 = 0xc050_0118;
const IX_CG_SPLL_FUNC_CNTL: u32 = 0xc050_0140;
const IX_MPLL_BYPASSCLK_SEL: u32 = 0xc050_019c;
const IX_CG_CLKPIN_CNTL: u32 = 0xc050_01a0;
const IX_CG_CLKPIN_CNTL_2: u32 = 0xc050_01a4;
const IX_THM_CLK_CNTL: u32 = 0xc050_01a8;
const IX_MISC_CLK_CTRL: u32 = 0xc050_01ac;

// dce_11_0_d.h / dce_11_0_sh_mask.h
const MM_DC_GPIO_GENERIC_MASK: u32 = 0x4860;
const MM_DC_GPIO_GENERIC_EN: u32 = 0x4862;
const MM_DC_GPIO_DVODATA_MASK: u32 = 0x4864;
const MM_DC_GPIO_DVODATA_EN: u32 = 0x4866;
const MM_DC_GPIO_SYNCA_MASK: u32 = 0x4884;
const MM_DC_GPIO_SYNCA_EN: u32 = 0x4886;
const MM_DC_GPIO_PAD_STRENGTH_1: u32 = 0x4894;

// gmc_8_1_d.h / gmc_8_1_sh_mask.h
const MM_MC_SEQ_DRAM: u32 = 0xa26;
const MM_MPLL_CNTL_MODE: u32 = 0xaec;
const MM_MPLL_FUNC_CNTL_2: u32 = 0xaef;

const WAIT_TIMEOUT_MS: u32 = 5_000;
const BACO_SETTLE_MS: u32 = 20;

#[derive(Clone, Copy)]
enum BacoCmd {
    Write {
        reg: u32,
        val: u32,
    },
    Rmw {
        reg: u32,
        mask: u32,
        shift: u32,
        val: u32,
    },
    WaitFor {
        reg: u32,
        mask: u32,
        val: u32,
    },
    DelayUs(u32),
}

const GPIO_TBL: &[BacoCmd] = &[
    BacoCmd::Write {
        reg: MM_GPIOPAD_EN,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GPIOPAD_PD_EN,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GPIOPAD_PU_EN,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GPIOPAD_MASK,
        val: 0xff77_ffff,
    },
    BacoCmd::Write {
        reg: MM_DC_GPIO_DVODATA_EN,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_DC_GPIO_DVODATA_MASK,
        val: 0xffff_ffff,
    },
    BacoCmd::Write {
        reg: MM_DC_GPIO_GENERIC_EN,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: MM_DC_GPIO_GENERIC_MASK,
        mask: 0x0,
        shift: 0,
        val: 0x0333_3333,
    },
    BacoCmd::Write {
        reg: MM_DC_GPIO_SYNCA_EN,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: MM_DC_GPIO_SYNCA_MASK,
        mask: 0x0,
        shift: 0,
        val: 0x0000_1111,
    },
];

const ENABLE_FB_REQ_REJ_TBL: &[BacoCmd] = &[
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: 0xc030_0024,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x1,
        shift: 0,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_BIF_FB_EN,
        val: 0x0,
    },
];

const USE_BCLK_TBL: &[BacoCmd] = &[
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_CG_SPLL_FUNC_CNTL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x8,
        shift: 3,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: 0xc050_0170,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x0400_0000,
        shift: 26,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_GCK_DFS_BYPASS_CNTL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x80,
        shift: 7,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_MPLL_BYPASSCLK_SEL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0xff00,
        shift: 8,
        val: 0x2,
    },
    BacoCmd::Rmw {
        reg: MM_MPLL_CNTL_MODE,
        mask: 0x100,
        shift: 8,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: MM_MPLL_CNTL_MODE,
        mask: 0x800,
        shift: 11,
        val: 0x0,
    },
];

const TURN_OFF_PLLS_TBL: &[BacoCmd] = &[
    BacoCmd::Rmw {
        reg: MM_DC_GPIO_PAD_STRENGTH_1,
        mask: 0xf0,
        shift: 4,
        val: 0x1,
    },
    BacoCmd::DelayUs(1),
    BacoCmd::Rmw {
        reg: MM_MC_SEQ_DRAM,
        mask: 0x1000_0000,
        shift: 28,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: 0xc050_02b0,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x10,
        shift: 4,
        val: 0x1,
    },
    BacoCmd::WaitFor {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x10,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: 0xc050_032c,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x10,
        shift: 4,
        val: 0x1,
    },
    BacoCmd::WaitFor {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x10,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: 0xc050_0080,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x1,
        shift: 0,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: 0xda2,
        mask: 0x40,
        shift: 6,
        val: 0x0,
    },
    BacoCmd::DelayUs(3),
    BacoCmd::Rmw {
        reg: 0xda2,
        mask: 0x8,
        shift: 3,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: 0xda2,
        mask: 0x003f_ff00,
        shift: 8,
        val: 0x32,
    },
    BacoCmd::DelayUs(3),
    BacoCmd::Rmw {
        reg: MM_MPLL_FUNC_CNTL_2,
        mask: 0x0001_0000,
        shift: 16,
        val: 0x0,
    },
    BacoCmd::DelayUs(5),
];

const CLK_REQ_B_TBL: &[BacoCmd] = &[
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_THM_CLK_CNTL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0xff,
        shift: 0,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0xff00,
        shift: 8,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_MISC_CLK_CTRL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0xff,
        shift: 0,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0xff00,
        shift: 8,
        val: 0x1,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_CG_CLKPIN_CNTL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x4,
        shift: 2,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_CG_CLKPIN_CNTL_2,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0x8,
        shift: 3,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_GCK_SMC_IND_INDEX,
        val: IX_MPLL_BYPASSCLK_SEL,
    },
    BacoCmd::Rmw {
        reg: MM_GCK_SMC_IND_DATA,
        mask: 0xff00,
        shift: 8,
        val: 0x4,
    },
];

const ENTER_BACO_TBL: &[BacoCmd] = &[
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_EN_MASK,
        shift: 0,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_BIF_SCLK_SWITCH_MASK,
        shift: 18,
        val: 0x1,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_BIF_SCLK_SWITCH_MASK,
        val: BACO_BIF_SCLK_SWITCH_MASK,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_BCLK_OFF_MASK,
        shift: 1,
        val: 0x1,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_BCLK_OFF_MASK,
        val: BACO_BCLK_OFF_MASK,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_ISO_DIS_MASK,
        shift: 2,
        val: 0x0,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_ISO_DIS_MASK,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_ANA_ISO_DIS_MASK,
        shift: 7,
        val: 0x0,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_ANA_ISO_DIS_MASK,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_POWER_OFF_MASK,
        shift: 3,
        val: 0x1,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_POWER_OFF_MASK,
        val: BACO_POWER_OFF_MASK,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_MODE_MASK,
        val: BACO_MODE_MASK,
    },
];

const EXIT_BACO_TBL: &[BacoCmd] = &[
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_RESET_EN_MASK,
        shift: 4,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_BCLK_OFF_MASK,
        shift: 1,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_POWER_OFF_MASK,
        shift: 3,
        val: 0x0,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: PWRGOOD_BF_MASK,
        val: PWRGOOD_BF_MASK,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_ISO_DIS_MASK,
        shift: 2,
        val: 0x1,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: PWRGOOD_MASK,
        val: PWRGOOD_MASK,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_ANA_ISO_DIS_MASK,
        shift: 7,
        val: 0x1,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_BIF_SCLK_SWITCH_MASK,
        shift: 18,
        val: 0x0,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_RESET_EN_MASK,
        shift: 4,
        val: 0x0,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: RCU_BIF_CONFIG_DONE_MASK,
        val: RCU_BIF_CONFIG_DONE_MASK,
    },
    BacoCmd::Rmw {
        reg: MM_BACO_CNTL,
        mask: BACO_EN_MASK,
        shift: 0,
        val: 0x0,
    },
    BacoCmd::WaitFor {
        reg: MM_BACO_CNTL,
        mask: BACO_MODE_MASK,
        val: 0x0,
    },
];

const CLEAN_BACO_TBL: &[BacoCmd] = &[
    BacoCmd::Write {
        reg: MM_BIOS_SCRATCH_6,
        val: 0x0,
    },
    BacoCmd::Write {
        reg: MM_BIOS_SCRATCH_7,
        val: 0x0,
    },
];

/// Return `true` when the Polaris10 BIF fuse strap advertises BACO capability.
pub fn is_capable<IO: AtomIo>(io: &mut IO) -> Result<bool, &'static str> {
    let strap = io.reg_read(MM_CC_BIF_BX_FUSESTRAP0)?;
    Ok((strap & STRAP_BIF_PX_CAPABLE_MASK) != 0)
}

fn run_table<IO: AtomIo>(io: &mut IO, cmds: &[BacoCmd]) -> Result<(), &'static str> {
    for &cmd in cmds {
        match cmd {
            BacoCmd::Write { reg, val } => io.reg_write(reg, val)?,
            BacoCmd::Rmw {
                reg,
                mask,
                shift,
                val,
            } => {
                let cur = io.reg_read(reg)?;
                let next = (cur & !mask) | val.wrapping_shl(shift);
                io.reg_write(reg, next)?;
            }
            BacoCmd::WaitFor { reg, mask, val } => {
                let mut matched = false;
                for _ in 0..WAIT_TIMEOUT_MS {
                    io.delay_ms(1);
                    if (io.reg_read(reg)? & mask) == val {
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    return Err("Polaris BACO register poll timed out");
                }
            }
            BacoCmd::DelayUs(us) => io.delay_us(us),
        }
    }
    Ok(())
}

/// Execute a full Polaris10 BACO enter -> settle (20ms) -> exit -> scratch-clear reset.
pub fn reset<IO: AtomIo>(io: &mut IO) -> Result<(), &'static str> {
    let in_baco = (io.reg_read(MM_BACO_CNTL)? & BACO_MODE_MASK) != 0;
    if !in_baco {
        run_table(io, GPIO_TBL)?;
        run_table(io, ENABLE_FB_REQ_REJ_TBL)?;
        run_table(io, USE_BCLK_TBL)?;
        run_table(io, TURN_OFF_PLLS_TBL)?;
        run_table(io, CLK_REQ_B_TBL)?;
        run_table(io, ENTER_BACO_TBL)?;
    }

    // Hardware requires at least 20ms between regulator off and on.
    io.delay_ms(BACO_SETTLE_MS);

    run_table(io, EXIT_BACO_TBL)?;
    run_table(io, CLEAN_BACO_TBL)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use super::*;
    use alloc::collections::BTreeMap;

    struct MockBacoIo {
        regs: BTreeMap<u32, u32>,
        delays_ms: u64,
        delays_us: u64,
        entered: bool,
    }

    impl MockBacoIo {
        fn new(px_capable: bool) -> Self {
            let mut regs = BTreeMap::new();
            regs.insert(
                MM_CC_BIF_BX_FUSESTRAP0,
                if px_capable {
                    STRAP_BIF_PX_CAPABLE_MASK | 1
                } else {
                    1
                },
            );
            regs.insert(MM_BACO_CNTL, 0x1f84);
            regs.insert(MM_BIOS_SCRATCH_6, 0x1234);
            regs.insert(MM_BIOS_SCRATCH_7, 0x200);
            Self {
                regs,
                delays_ms: 0,
                delays_us: 0,
                entered: false,
            }
        }
    }

    impl AtomIo for MockBacoIo {
        fn reg_read(&mut self, reg: u32) -> Result<u32, &'static str> {
            Ok(self.regs.get(&reg).copied().unwrap_or(0))
        }

        fn reg_write(&mut self, reg: u32, mut val: u32) -> Result<(), &'static str> {
            if reg == MM_GCK_SMC_IND_DATA {
                // PLL shutdown ack bit 4 clears once written.
                val &= !0x10;
            } else if reg == MM_BACO_CNTL {
                if (val & BACO_POWER_OFF_MASK) != 0 {
                    val |= BACO_MODE_MASK;
                    val &= !(PWRGOOD_BF_MASK | PWRGOOD_MASK | RCU_BIF_CONFIG_DONE_MASK);
                    self.entered = true;
                } else {
                    if (val & BACO_ISO_DIS_MASK) != 0 {
                        val |= PWRGOOD_MASK;
                    }
                    val |= PWRGOOD_BF_MASK | RCU_BIF_CONFIG_DONE_MASK;
                    if (val & BACO_EN_MASK) == 0 {
                        val &= !BACO_MODE_MASK;
                    }
                }
            }
            self.regs.insert(reg, val);
            Ok(())
        }

        fn delay_us(&mut self, micros: u32) {
            self.delays_us += u64::from(micros);
        }

        fn delay_ms(&mut self, millis: u32) {
            self.delays_ms += u64::from(millis);
        }
    }

    #[test]
    fn polaris_baco_detects_capability_and_clears_scratch_registers() {
        let mut io = MockBacoIo::new(true);
        assert!(is_capable(&mut io).unwrap());
        reset(&mut io).unwrap();
        assert!(io.entered);
        assert!(io.delays_ms >= u64::from(BACO_SETTLE_MS));
        assert_eq!(io.regs.get(&MM_BIOS_SCRATCH_6), Some(&0));
        assert_eq!(io.regs.get(&MM_BIOS_SCRATCH_7), Some(&0));
        assert_eq!(io.regs.get(&MM_BACO_CNTL).unwrap() & BACO_MODE_MASK, 0);

        let mut no_baco = MockBacoIo::new(false);
        assert!(!is_capable(&mut no_baco).unwrap());
    }
}
