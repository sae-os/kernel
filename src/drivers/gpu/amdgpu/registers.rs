//! Only direct, reviewed DWORD indices belong here. No indexed access fallback.
struct Register<T> {
    index: u32,
    decode: fn(u32) -> Result<T, &'static str>,
}

impl<T> Register<T> {
    fn read(&self, length: u64, load: impl FnOnce(u64) -> u32) -> Result<T, &'static str> {
        let offset = u64::from(self.index) * 4;
        if offset + 4 > length {
            return Err("register outside BAR5");
        }
        (self.decode)(load(offset))
    }
}

pub(super) mod bif {
    use super::Register;

    // Linux drivers/gpu/drm/amd/include/asic_reg/bif/bif_5_0_d.h,
    // mmCONFIG_MEMSIZE. gmc_v8_0.c interprets the result as MiB.
    // For discovery reject malformed upper bits instead of guessing capacity.
    const CONFIG_MEMSIZE: Register<u32> = Register {
        index: 0x150a,
        decode: |raw| match raw {
            4096 | 8192 => Ok(raw),
            _ => Err("unexpected RX 570 CONFIG_MEMSIZE"),
        },
    };

    pub(crate) fn vram_mib(
        length: u64,
        load: impl FnOnce(u64) -> u32,
    ) -> Result<u32, &'static str> {
        CONFIG_MEMSIZE.read(length, load)
    }
}

#[cfg(test)]
mod tests {
    use super::bif::vram_mib;

    #[test]
    fn bif_dword_offset_and_limit() {
        assert_eq!(
            vram_mib(0x542c, |offset| {
                assert_eq!(offset, 0x5428);
                8192
            }),
            Ok(8192)
        );
        for len in [0, 0x5428, 0x542b] {
            assert!(vram_mib(len, |_| panic!("short mapping reached hardware")).is_err());
        }
    }

    #[test]
    fn reject_invalid_capacity() {
        for raw in [0, 1, 8191, 0xffff2000, u32::MAX] {
            assert!(vram_mib(256 << 10, |_| raw).is_err());
        }
    }
}
