#[cfg(not(host_model))]
use crate::drivers::pci::device::{Bar, PciDevice};
#[cfg(host_model)]
use crate::pci::device::{Bar, PciDevice};

pub fn supported(dev: &PciDevice) -> bool {
    (
        dev.vendor,
        dev.device_id,
        dev.revision,
        dev.class,
        dev.subclass,
        dev.header_type,
    ) == (0x1002, 0x67df, 0xef, 3, 0, 0)
}

pub fn check(bars: &[Option<Bar>; 6]) -> Result<(), &'static str> {
    let mut ranges = [(0, 0); 3];
    for (i, (index, bytes)) in [(0, 256u64 << 20), (2, 2 << 20), (5, 256 << 10)]
        .into_iter()
        .enumerate()
    {
        let Some(Bar::Memory {
            address,
            size,
            prefetchable,
            wide,
        }) = bars[index]
        else {
            return Err("missing memory BAR");
        };
        if address == 0
            || size != bytes
            || address % size != 0
            || prefetchable != (index != 5)
            || wide != (index != 5)
        {
            return Err("unexpected Polaris BAR layout");
        }
        let end = address.checked_add(size).ok_or("BAR overflow")?;
        if (!wide && end > 1 << 32) || ranges[..i].iter().any(|&(lo, hi)| address < hi && lo < end)
        {
            return Err("invalid Polaris BAR range");
        }
        ranges[i] = (address, end);
    }
    if !matches!(bars[4], Some(Bar::Io { port, size: 256 }) if port != 0 && port % 256 == 0) {
        return Err("invalid Polaris I/O BAR");
    }
    Ok(())
}
