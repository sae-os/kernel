//! Polaris10 DCE 11.2 Hardware I2C DDC engine and HPD sensing/control.
//!
//! Register layouts and sequences verified against Linux v6.12
//! `dc/dce/dce_i2c_hw.c`, `dce_v11_0.c`, and `dce_11_0_{d,sh_mask}.h`.
//! All DDC line and HPD indices are parameterized from AtomBIOS `HdmiRoute`.

use super::atombios::HdmiRoute;
use super::edid::{EDID_BLOCK_LEN, MAX_EDID_BLOCKS};
use crate::mm::paging::ReadWriteMmio;
use crate::time::tsc;
use alloc::vec::Vec;

const MICROSECOND_TIME_BASE_DIV: u32 = 0x13b;

const DC_I2C_CONTROL: u32 = 0x16d4;
const DC_I2C_ARBITRATION: u32 = 0x16d5;
const DC_I2C_SW_STATUS: u32 = 0x16d7;
const DC_I2C_DDC1_HW_STATUS: u32 = 0x16d8;
const DC_I2C_DDC1_SPEED: u32 = 0x16de;
const DC_I2C_DDC1_SETUP: u32 = 0x16df;
const DC_I2C_TRANSACTION0: u32 = 0x16ea;
const DC_I2C_DATA: u32 = 0x16ee;

const DC_HPD0_INT_STATUS: u32 = 0x1898;
const DC_HPD0_INT_CONTROL: u32 = 0x1899;
const DC_HPD0_CONTROL: u32 = 0x189a;
const DC_HPD0_TOGGLE_FILT_CNTL: u32 = 0x189c;

// DC_I2C_CONTROL bits
const I2C_GO: u32 = 1 << 0;
const I2C_SOFT_RESET: u32 = 1 << 1;
const I2C_SEND_RESET: u32 = 1 << 2;
const I2C_SW_STATUS_RESET: u32 = 1 << 3;
const I2C_DDC_SELECT_SHIFT: u32 = 8;
const I2C_DDC_SELECT_MASK: u32 = 0x7 << 8;
const I2C_TX_COUNT_SHIFT: u32 = 20;
const I2C_TX_COUNT_MASK: u32 = 0x3 << 20;

// DC_I2C_ARBITRATION bits
const I2C_REG_RW_CNTL_STATUS_MASK: u32 = 0x3 << 2;
const I2C_REG_RW_CNTL_DMCU_ONLY: u32 = 0x1 << 2;
const I2C_NO_QUEUED_SW_GO: u32 = 1 << 4;
const I2C_SW_USE_I2C_REG_REQ: u32 = 1 << 20;
const I2C_SW_DONE_USING_I2C_REG: u32 = 1 << 21;

// DC_I2C_SW_STATUS bits
const I2C_SW_STATUS_MASK: u32 = 0x3;
const I2C_SW_STATUS_USED_BY_SW: u32 = 1;
const I2C_SW_DONE: u32 = 1 << 2;
const I2C_SW_ABORTED: u32 = 1 << 4;
const I2C_SW_TIMEOUT: u32 = 1 << 5;
const I2C_SW_STOPPED_ON_NACK: u32 = 1 << 8;

// DC_I2C_TRANSACTIONn bits
const TX_RW_READ: u32 = 1 << 0;
const TX_STOP_ON_NACK: u32 = 1 << 8;
const TX_START: u32 = 1 << 12;
const TX_STOP: u32 = 1 << 13;
const TX_COUNT_SHIFT: u32 = 16;

// DC_I2C_DATA bits
const DATA_RW_READ: u32 = 1 << 0;
const DATA_BYTE_SHIFT: u32 = 8;
const DATA_INDEX_SHIFT: u32 = 16;
const DATA_INDEX_WRITE: u32 = 1 << 31;

// DC_I2C_DDCn_SETUP bits
const DDC_ENABLE: u32 = 1 << 6;
const DDC_TIME_LIMIT_DEFAULT: u32 = 0x18 << 24;

// HPD register bits
const HPD_SENSE_BIT: u32 = 1 << 1;
const HPD_INT_ACK_BIT: u32 = 1 << 0;
#[cfg(feature = "iommu")]
const HPD_INT_POLARITY_BIT: u32 = 1 << 8;
const HPD_INT_EN_BIT: u32 = 1 << 16;
const HPD_EN_BIT: u32 = 1 << 28;

/// Conservative 50 kHz DDC clock for broad HDMI cable and sink compatibility.
const DDC_SPEED_KHZ: u32 = 50;
const DDC_CHUNK_BYTES: usize = 16;
const DDC_RETRIES: usize = 3;
const DDC_ADDR_EDID_7BIT: u8 = 0x50;
const DDC_ADDR_SEGMENT_7BIT: u8 = 0x30;

fn rreg(mmio: &ReadWriteMmio, reg: u32) -> Result<u32, &'static str> {
    mmio.read32(u64::from(reg) * 4)
        .filter(|v| *v != u32::MAX)
        .ok_or("DCE register read unavailable")
}

fn wreg(mmio: &ReadWriteMmio, reg: u32, val: u32) -> Result<(), &'static str> {
    mmio.write32(u64::from(reg) * 4, val)
        .then_some(())
        .ok_or("DCE register write out of range")
}

fn hpd_stride(hpd_index: u8) -> Result<u32, &'static str> {
    if hpd_index >= 6 {
        return Err("HPD index out of range");
    }
    Ok(u32::from(hpd_index) * 8)
}

/// Enable the HPD input block and debounce filter for `route.hpd_index`.
pub fn hpd_init(mmio: &ReadWriteMmio, route: &HdmiRoute) -> Result<(), &'static str> {
    let off = hpd_stride(route.hpd_index)?;
    let ctrl = rreg(mmio, DC_HPD0_CONTROL + off)?;
    wreg(mmio, DC_HPD0_CONTROL + off, ctrl | HPD_EN_BIT)?;
    // DC_HPD_TOGGLE_FILT_CNTL fields are in 10 ms units (Linux dc/gpio/hw_hpd.c):
    // 5 = 50 ms connect debounce (bits 7:0), 5 = 50 ms disconnect debounce (bits 27:20).
    let filt = rreg(mmio, DC_HPD0_TOGGLE_FILT_CNTL + off)?;
    let filt = (filt & !(0xff | (0xff << 20))) | 5u32 | (5u32 << 20);
    wreg(mmio, DC_HPD0_TOGGLE_FILT_CNTL + off, filt)?;
    // Allow HPD sense logic to settle after enabling DC_HPD_EN.
    tsc::delay_us(2000);
    Ok(())
}

/// Disable HPD interrupt and power down the HPD block cleanly on teardown.
pub fn hpd_fini(mmio: &ReadWriteMmio, route: &HdmiRoute) -> Result<(), &'static str> {
    let off = hpd_stride(route.hpd_index)?;
    let int_ctrl = rreg(mmio, DC_HPD0_INT_CONTROL + off)?;
    wreg(
        mmio,
        DC_HPD0_INT_CONTROL + off,
        (int_ctrl & !HPD_INT_EN_BIT) | HPD_INT_ACK_BIT,
    )?;
    let ctrl = rreg(mmio, DC_HPD0_CONTROL + off)?;
    wreg(mmio, DC_HPD0_CONTROL + off, ctrl & !HPD_EN_BIT)?;
    Ok(())
}

/// Sample the current HPD sense pin (`true` = connected).
pub fn hpd_sense(mmio: &ReadWriteMmio, route: &HdmiRoute) -> Result<bool, &'static str> {
    let off = hpd_stride(route.hpd_index)?;
    let status = rreg(mmio, DC_HPD0_INT_STATUS + off)?;
    Ok(status & HPD_SENSE_BIT != 0)
}

/// Acknowledge any pending HPD edge, arm polarity for the opposite transition,
/// and enable the HPD interrupt for `route.hpd_index`.
#[cfg(feature = "iommu")]
pub fn hpd_arm_irq(
    mmio: &ReadWriteMmio,
    route: &HdmiRoute,
    currently_connected: bool,
) -> Result<(), &'static str> {
    let off = hpd_stride(route.hpd_index)?;
    let mut ctrl = rreg(mmio, DC_HPD0_INT_CONTROL + off)?;
    // Polarity 0 detects disconnect while connected; polarity 1 detects connect while disconnected.
    if currently_connected {
        ctrl &= !HPD_INT_POLARITY_BIT;
    } else {
        ctrl |= HPD_INT_POLARITY_BIT;
    }
    ctrl |= HPD_INT_ACK_BIT | HPD_INT_EN_BIT;
    wreg(mmio, DC_HPD0_INT_CONTROL + off, ctrl)?;
    let _ = rreg(mmio, DC_HPD0_INT_STATUS + off)?;
    Ok(())
}

/// Acknowledge an HPD interrupt and flip polarity to track the next edge.
/// Returns the live HPD sense state after acknowledging.
#[cfg(feature = "iommu")]
pub fn hpd_ack_and_rearm(
    mmio: &ReadWriteMmio,
    route: &HdmiRoute,
    keep_enabled: bool,
) -> Result<bool, &'static str> {
    let off = hpd_stride(route.hpd_index)?;
    let status = rreg(mmio, DC_HPD0_INT_STATUS + off)?;
    let connected = status & HPD_SENSE_BIT != 0;
    let mut ctrl = rreg(mmio, DC_HPD0_INT_CONTROL + off)?;
    if connected {
        ctrl &= !HPD_INT_POLARITY_BIT;
    } else {
        ctrl |= HPD_INT_POLARITY_BIT;
    }
    if keep_enabled {
        ctrl |= HPD_INT_EN_BIT;
    } else {
        ctrl &= !HPD_INT_EN_BIT;
    }
    ctrl |= HPD_INT_ACK_BIT;
    wreg(mmio, DC_HPD0_INT_CONTROL + off, ctrl)?;
    Ok(connected)
}

/// RAII guard owning the DCE HW I2C controller and GPIO DDC pin mux for one
/// bounded EDID read. Restores GPIO mask registers and releases I2C arbitration
/// unconditionally on Drop.
struct DdcGuard<'a> {
    mmio: &'a ReadWriteMmio,
    ddc_line: u8,
    clk_mask_reg: u32,
    data_mask_reg: u32,
    saved_clk_mask: u32,
    saved_data_mask: u32,
}

impl<'a> DdcGuard<'a> {
    fn acquire(
        mmio: &'a ReadWriteMmio,
        route: &HdmiRoute,
        ref_clk_khz: u32,
    ) -> Result<Self, &'static str> {
        let line = route.ddc_line;
        if line >= 6 {
            return Err("DDC line out of range");
        }
        let hw_status_reg = DC_I2C_DDC1_HW_STATUS + u32::from(line);
        let speed_reg = DC_I2C_DDC1_SPEED + u32::from(line) * 2;
        let setup_reg = DC_I2C_DDC1_SETUP + u32::from(line) * 2;

        // Check HW/DMCU arbitration before claiming the engine.
        if (rreg(mmio, hw_status_reg)? & 0x3) == 2 {
            return Err("DDC engine busy in hardware");
        }
        if (rreg(mmio, DC_I2C_ARBITRATION)? & I2C_REG_RW_CNTL_STATUS_MASK)
            == I2C_REG_RW_CNTL_DMCU_ONLY
        {
            return Err("DDC arbitration owned by DMCU");
        }

        let clk_mask_reg = u32::from(route.ddc.clk_mask_reg);
        let data_mask_reg = u32::from(route.ddc.data_mask_reg);
        let saved_clk_mask = rreg(mmio, clk_mask_reg)?;
        let saved_data_mask = if data_mask_reg == clk_mask_reg {
            saved_clk_mask
        } else {
            rreg(mmio, data_mask_reg)?
        };

        // Hand DDC CLK/DATA pins from SW GPIO to HW I2C by clearing MASK bits.
        let clk_bit = 1u32 << route.ddc.clk_mask_shift;
        let data_bit = 1u32 << route.ddc.data_mask_shift;
        if clk_mask_reg == data_mask_reg {
            wreg(mmio, clk_mask_reg, saved_clk_mask & !(clk_bit | data_bit))?;
        } else {
            wreg(mmio, clk_mask_reg, saved_clk_mask & !clk_bit)?;
            wreg(mmio, data_mask_reg, saved_data_mask & !data_bit)?;
        }

        let guard = Self {
            mmio,
            ddc_line: line,
            clk_mask_reg,
            data_mask_reg,
            saved_clk_mask,
            saved_data_mask,
        };

        // Claim SW arbitration.
        let arb = rreg(mmio, DC_I2C_ARBITRATION)?;
        wreg(
            mmio,
            DC_I2C_ARBITRATION,
            (arb & !I2C_NO_QUEUED_SW_GO) | I2C_SW_USE_I2C_REG_REQ,
        )?;

        // Compute I2C prescale matching Linux dce_i2c_hw.c set_speed().
        let tb = rreg(mmio, MICROSECOND_TIME_BASE_DIV)?;
        let ref_base_div = tb & 0x7f;
        let xtal_ref_div = match (tb >> 8) & 0x7f {
            0 => 2,
            v => v,
        };
        let i2c_ref_clock = if ref_base_div == 0 {
            ref_clk_khz.max(27_000).saturating_mul(2)
        } else {
            ref_base_div.saturating_mul(1000)
        };
        let prescale = ((i2c_ref_clock / xtal_ref_div) / DDC_SPEED_KHZ).clamp(1, 0xffff);
        // threshold = 2 (bits 1:0), start_stop_timing = 1 for <= 50 kHz (bits 9:8)
        let speed_val = (prescale << 16) | (1u32 << 8) | 2u32;
        wreg(mmio, speed_reg, speed_val)?;

        // Select DDC line and reset SW status.
        let ctrl = rreg(mmio, DC_I2C_CONTROL)?;
        let ctrl = (ctrl
            & !(I2C_GO
                | I2C_SOFT_RESET
                | I2C_SEND_RESET
                | I2C_DDC_SELECT_MASK
                | I2C_TX_COUNT_MASK))
            | I2C_SW_STATUS_RESET
            | (u32::from(line) << I2C_DDC_SELECT_SHIFT);
        wreg(mmio, DC_I2C_CONTROL, ctrl)?;

        // Enable DDC channel with standard DCE time limit.
        wreg(mmio, setup_reg, DDC_TIME_LIMIT_DEFAULT | DDC_ENABLE)?;
        tsc::delay_us(50);

        Ok(guard)
    }

    fn bus_reset(&self) -> Result<(), &'static str> {
        let ctrl = (u32::from(self.ddc_line) << I2C_DDC_SELECT_SHIFT)
            | I2C_SW_STATUS_RESET
            | I2C_SEND_RESET;
        wreg(self.mmio, DC_I2C_CONTROL, ctrl)?;
        wreg(
            self.mmio,
            DC_I2C_CONTROL,
            (u32::from(self.ddc_line) << I2C_DDC_SELECT_SHIFT) | I2C_SEND_RESET | I2C_GO,
        )?;
        for _ in 0..2000 {
            let st = rreg(self.mmio, DC_I2C_SW_STATUS)?;
            if (st & I2C_SW_STATUS_MASK) != I2C_SW_STATUS_USED_BY_SW {
                break;
            }
            tsc::delay_us(20);
        }
        wreg(
            self.mmio,
            DC_I2C_CONTROL,
            (u32::from(self.ddc_line) << I2C_DDC_SELECT_SHIFT)
                | I2C_SOFT_RESET
                | I2C_SW_STATUS_RESET,
        )?;
        tsc::delay_us(50);
        Ok(())
    }

    fn read_chunk(&self, segment: u8, offset: u8, out: &mut [u8]) -> Result<(), &'static str> {
        let len = out.len();
        if len == 0 || len > DDC_CHUNK_BYTES {
            return Err("invalid DDC chunk length");
        }
        let use_seg = segment > 0;
        let tx_count: u32 = if use_seg { 3 } else { 2 };
        let mut tx_idx = 0u32;

        // Clear SW status and verify engine idle.
        wreg(
            self.mmio,
            DC_I2C_CONTROL,
            (u32::from(self.ddc_line) << I2C_DDC_SELECT_SHIFT) | I2C_SW_STATUS_RESET,
        )?;
        if (rreg(self.mmio, DC_I2C_SW_STATUS)? & I2C_SW_STATUS_MASK) == I2C_SW_STATUS_USED_BY_SW {
            return Err("DDC controller still busy");
        }

        // Write TX descriptors and circular FIFO entries.
        let mut fifo_write_count = 0u32;
        if use_seg {
            wreg(
                self.mmio,
                DC_I2C_TRANSACTION0 + tx_idx,
                TX_STOP_ON_NACK | TX_START | (1u32 << TX_COUNT_SHIFT),
            )?;
            tx_idx += 1;
            // Address byte 0x60 at index 0, then segment byte.
            wreg(
                self.mmio,
                DC_I2C_DATA,
                DATA_INDEX_WRITE | (u32::from(DDC_ADDR_SEGMENT_7BIT << 1) << DATA_BYTE_SHIFT),
            )?;
            wreg(
                self.mmio,
                DC_I2C_DATA,
                u32::from(segment) << DATA_BYTE_SHIFT,
            )?;
            fifo_write_count += 2;
        }

        // Offset write transaction (START, no STOP -> repeated START for read).
        wreg(
            self.mmio,
            DC_I2C_TRANSACTION0 + tx_idx,
            TX_STOP_ON_NACK | TX_START | (1u32 << TX_COUNT_SHIFT),
        )?;
        tx_idx += 1;
        let addr_wr = u32::from(DDC_ADDR_EDID_7BIT << 1) << DATA_BYTE_SHIFT;
        if fifo_write_count == 0 {
            wreg(self.mmio, DC_I2C_DATA, DATA_INDEX_WRITE | addr_wr)?;
        } else {
            wreg(self.mmio, DC_I2C_DATA, addr_wr)?;
        }
        wreg(self.mmio, DC_I2C_DATA, u32::from(offset) << DATA_BYTE_SHIFT)?;
        fifo_write_count += 2;

        // Read transaction (repeated START, STOP after `len` bytes).
        wreg(
            self.mmio,
            DC_I2C_TRANSACTION0 + tx_idx,
            TX_RW_READ | TX_STOP_ON_NACK | TX_START | TX_STOP | ((len as u32) << TX_COUNT_SHIFT),
        )?;
        wreg(
            self.mmio,
            DC_I2C_DATA,
            u32::from((DDC_ADDR_EDID_7BIT << 1) | 1) << DATA_BYTE_SHIFT,
        )?;
        fifo_write_count += 1;

        // Ensure DDC setup has clean zero drive/delay fields and ENABLE set.
        let setup_reg = DC_I2C_DDC1_SETUP + u32::from(self.ddc_line) * 2;
        wreg(self.mmio, setup_reg, DDC_TIME_LIMIT_DEFAULT | DDC_ENABLE)?;

        // Reset SW status, program transaction count (N - 1), then fire GO.
        let base_ctrl = (u32::from(self.ddc_line) << I2C_DDC_SELECT_SHIFT)
            | ((tx_count - 1) << I2C_TX_COUNT_SHIFT);
        wreg(self.mmio, DC_I2C_CONTROL, base_ctrl | I2C_SW_STATUS_RESET)?;
        wreg(self.mmio, DC_I2C_CONTROL, base_ctrl)?;
        wreg(self.mmio, DC_I2C_CONTROL, base_ctrl | I2C_GO)?;

        // Bounded poll (~40 ms budget per 16-byte chunk at 50 kHz; actual time ~3.5 ms).
        let mut final_status = 0u32;
        let mut completed = false;
        for _ in 0..4000 {
            let st = rreg(self.mmio, DC_I2C_SW_STATUS)?;
            if (st & I2C_SW_STATUS_MASK) != I2C_SW_STATUS_USED_BY_SW {
                final_status = st;
                completed = true;
                break;
            }
            tsc::delay_us(10);
        }
        if !completed {
            return Err("DDC I2C poll timeout");
        }
        if final_status & I2C_SW_STOPPED_ON_NACK != 0 {
            return Err("DDC I2C NACK");
        }
        if final_status & I2C_SW_TIMEOUT != 0 {
            return Err("DDC I2C hardware timeout");
        }
        if final_status & I2C_SW_ABORTED != 0 {
            return Err("DDC I2C aborted");
        }
        if final_status & I2C_SW_DONE == 0 {
            return Err("DDC I2C did not complete");
        }

        // Read returned bytes starting at fifo_write_count in circular FIFO.
        wreg(
            self.mmio,
            DC_I2C_DATA,
            DATA_INDEX_WRITE | (fifo_write_count << DATA_INDEX_SHIFT) | DATA_RW_READ,
        )?;
        for byte in out.iter_mut() {
            let raw = rreg(self.mmio, DC_I2C_DATA)?;
            *byte = ((raw >> DATA_BYTE_SHIFT) & 0xff) as u8;
        }
        Ok(())
    }
}

impl Drop for DdcGuard<'_> {
    fn drop(&mut self) {
        let setup_reg = DC_I2C_DDC1_SETUP + u32::from(self.ddc_line) * 2;
        let sw_busy = rreg(self.mmio, DC_I2C_SW_STATUS)
            .map(|st| (st & I2C_SW_STATUS_MASK) == I2C_SW_STATUS_USED_BY_SW)
            .unwrap_or(false);
        let reset_bits = if sw_busy {
            I2C_SOFT_RESET | I2C_SW_STATUS_RESET
        } else {
            I2C_SW_STATUS_RESET
        };
        let _ = wreg(
            self.mmio,
            DC_I2C_CONTROL,
            (u32::from(self.ddc_line) << I2C_DDC_SELECT_SHIFT) | reset_bits,
        );
        let _ = wreg(self.mmio, setup_reg, DDC_TIME_LIMIT_DEFAULT);
        if let Ok(arb) = rreg(self.mmio, DC_I2C_ARBITRATION) {
            let _ = wreg(
                self.mmio,
                DC_I2C_ARBITRATION,
                (arb & !I2C_SW_USE_I2C_REG_REQ) | I2C_SW_DONE_USING_I2C_REG,
            );
        }
        if self.clk_mask_reg == self.data_mask_reg {
            let _ = wreg(self.mmio, self.clk_mask_reg, self.saved_clk_mask);
        } else {
            let _ = wreg(self.mmio, self.clk_mask_reg, self.saved_clk_mask);
            let _ = wreg(self.mmio, self.data_mask_reg, self.saved_data_mask);
        }
    }
}

/// Read up to 4 EDID 128-byte blocks (base + extensions) over the hardware DDC
/// engine for `route`. Checks HPD before reading and retries boundedly on
/// transient I2C errors with bus recovery.
pub fn read_edid(
    mmio: &ReadWriteMmio,
    route: &HdmiRoute,
    ref_clk_khz: u32,
) -> Result<Vec<u8>, &'static str> {
    if !hpd_sense(mmio, route)? {
        return Err("HDMI HPD low (no monitor detected)");
    }
    let guard = DdcGuard::acquire(mmio, route, ref_clk_khz)?;

    let read_block = |block_idx: usize,
                      dst: &mut [u8; EDID_BLOCK_LEN]|
     -> Result<(), &'static str> {
        let segment = (block_idx / 2) as u8;
        let base_off = ((block_idx % 2) * EDID_BLOCK_LEN) as u8;
        for chunk_idx in 0..(EDID_BLOCK_LEN / DDC_CHUNK_BYTES) {
            let off = base_off.wrapping_add((chunk_idx * DDC_CHUNK_BYTES) as u8);
            let slice = &mut dst[chunk_idx * DDC_CHUNK_BYTES..(chunk_idx + 1) * DDC_CHUNK_BYTES];
            let mut last_err = "DDC read failed";
            let mut ok = false;
            for attempt in 0..DDC_RETRIES {
                if attempt > 0 {
                    let _ = guard.bus_reset();
                    tsc::delay_us(2000);
                    if !hpd_sense(mmio, route).unwrap_or(false) {
                        return Err("HDMI HPD dropped during EDID read");
                    }
                }
                match guard.read_chunk(segment, off, slice) {
                    Ok(()) => {
                        ok = true;
                        break;
                    }
                    Err(e) => {
                        last_err = e;
                    }
                }
            }
            if !ok {
                return Err(last_err);
            }
        }
        Ok(())
    };

    let mut base = [0u8; EDID_BLOCK_LEN];
    read_block(0, &mut base)?;
    let ext_count = usize::from(base[126]).min(MAX_EDID_BLOCKS - 1);
    let total_blocks = 1 + ext_count;

    let mut out = Vec::new();
    out.try_reserve_exact(total_blocks * EDID_BLOCK_LEN)
        .map_err(|_| "EDID buffer allocation failed")?;
    out.extend_from_slice(&base);

    for blk in 1..total_blocks {
        let mut ext = [0u8; EDID_BLOCK_LEN];
        read_block(blk, &mut ext)?;
        out.extend_from_slice(&ext);
    }

    Ok(out)
}
