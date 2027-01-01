use super::{Context, UserMemory, check_range};
use crate::fs::{Errno, FsResult};
use crate::process::signal_frame::{HandlerStack, SS_ONSTACK};
use crate::process::signals::{
    SA_NOCLDSTOP, SA_NOCLDWAIT, SA_NODEFER, SA_ONSTACK, SA_RESETHAND, SA_RESTART, SA_RESTORER,
    SA_SIGINFO, SignalAction, supported,
};

pub(super) fn action<M: UserMemory>(
    ctx: &Context<'_, M>,
    signal: i32,
    new: u64,
    previous: u64,
    mask_size: u64,
) -> FsResult<u64> {
    if mask_size != 8 || !(1..=64).contains(&signal) {
        return Err(Errno::EINVAL);
    }
    if !supported(signal) {
        return Err(Errno::EOPNOTSUPP);
    }
    let replacement = if new == 0 {
        None
    } else {
        let mut bytes = [0; 32];
        ctx.memory.read(new, &mut bytes)?;
        let word = |offset| u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        let action = SignalAction {
            handler: word(0),
            flags: word(8),
            restorer: word(16),
            mask: word(24),
        };
        const FLAGS: u64 = SA_RESTORER
            | SA_RESTART
            | SA_SIGINFO
            | SA_NODEFER
            | SA_ONSTACK
            | SA_RESETHAND
            | SA_NOCLDSTOP
            | SA_NOCLDWAIT;
        if action.flags & !FLAGS != 0 {
            return Err(Errno::EOPNOTSUPP);
        }
        if action.handler > 1 {
            if action.flags & SA_RESTORER == 0 || action.restorer < 2 {
                return Err(Errno::EINVAL);
            }
            check_range(action.handler, 1)?;
            check_range(action.restorer, 1)?;
        }
        Some(action)
    };
    if previous != 0 {
        let old = ctx.process.signal_action(signal);
        let mut bytes = [0; 32];
        for (slot, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip([
            old.handler,
            old.flags,
            old.restorer,
            old.mask,
        ]) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        ctx.memory.write(previous, &bytes)?;
    }
    if let Some(action) = replacement {
        ctx.process.set_signal_action(signal, action);
    }
    Ok(0)
}

pub(super) fn mask<M: UserMemory>(
    ctx: &Context<'_, M>,
    how: i32,
    new: u64,
    previous: u64,
    mask_size: u64,
) -> FsResult<u64> {
    if mask_size != 8 {
        return Err(Errno::EINVAL);
    }
    let old = ctx.process.signal_mask();
    let replacement = if new == 0 {
        None
    } else {
        let mut bytes = [0; 8];
        ctx.memory.read(new, &mut bytes)?;
        let mask = u64::from_le_bytes(bytes);
        Some(match how {
            0 => old | mask,
            1 => old & !mask,
            2 => mask,
            _ => return Err(Errno::EINVAL),
        })
    };
    if previous != 0 {
        ctx.memory.write(previous, &old.to_le_bytes())?;
    }
    if let Some(mask) = replacement {
        ctx.process.set_signal_mask(mask);
    }
    Ok(0)
}

/// `sigaltstack`, with the `stack_t` of Linux: address, flags, size.
pub(super) fn stack<M: UserMemory>(ctx: &Context<'_, M>, new: u64, previous: u64) -> FsResult<u64> {
    let (old, rsp) = ctx.process.signal_stack();
    let flags = old.flags(rsp);
    let replacement = if new == 0 {
        None
    } else {
        let mut bytes = [0; 24];
        ctx.memory.read(new, &mut bytes)?;
        let word = |offset| u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        // It can not go away while a handler uses it.
        if flags == SS_ONSTACK {
            return Err(Errno::EPERM);
        }
        Some(HandlerStack::new(word(0), word(8) as u32, word(16))?)
    };
    if previous != 0 {
        let mut bytes = [0; 24];
        for (slot, word) in
            bytes
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip([old.base, flags.into(), old.size])
        {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        ctx.memory.write(previous, &bytes)?;
    }
    if let Some(stack) = replacement {
        ctx.process.set_signal_stack(stack);
    }
    Ok(0)
}
