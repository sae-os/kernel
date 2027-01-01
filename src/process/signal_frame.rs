//! What the kernel leaves on the stack of a program to run a signal handler,
//! and the checks when the program gives it back.
//!
//! ```text
//! high  interrupted stack, then the 128 bytes below it that belong to it
//!       FpuState (512 bytes, aligned to 16)
//!       siginfo_t (32 bytes used, 128 reserved)      <- second argument
//!       ucontext_t, with the layout of Linux         <- third argument
//! low   return address, which calls rt_sigreturn     <- rsp of the handler
//! ```
//!
//! The program can write anything into this before `rt_sigreturn`, or call it
//! without any handler. `IRET` with a bad instruction pointer faults inside the
//! kernel, so nothing here is used before it was checked.

use crate::task::FpuState;

/// Bytes below the stack pointer that belong to the interrupted function.
const RED_ZONE: u64 = 128;
/// Where user addresses end. Higher ones are not canonical.
const CANONICAL_END: u64 = 1 << 47;

/// Sent by the kernel, without more details.
pub const SI_KERNEL: i32 = 0x80;

/// `ucontext_t` of Linux with its `mcontext_t`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct UserContext {
    pub flags: u64,
    pub link: u64,
    pub stack_base: u64,
    pub stack_flags: u64,
    pub stack_size: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub rdx: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rsp: u64,
    pub rip: u64,
    pub rflags: u64,
    pub cs: u16,
    pub gs: u16,
    pub fs: u16,
    pub ss: u16,
    pub error: u64,
    pub trap: u64,
    pub old_mask: u64,
    pub fault_address: u64,
    /// Where the FPU state is. Zero gives the program a clean one.
    pub fpu: u64,
    pub reserved: [u64; 8],
    pub mask: u64,
}

/// `siginfo_t` of SaeOS. The rest of its 128 bytes is free for new fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SignalInfo {
    pub signal: i32,
    pub error: i32,
    pub code: i32,
    pub process: i32,
    pub user: u32,
    pub status: i32,
    pub address: u64,
    pub reserved: [u64; 12],
}

#[repr(C)]
pub struct SignalFrame {
    pub restorer: u64,
    pub context: UserContext,
    pub info: SignalInfo,
    pub fpu: [u8; 512],
}

const _: () = {
    use core::mem::offset_of;
    assert!(size_of::<UserContext>() == 304);
    assert!(offset_of!(UserContext, r8) == 40);
    assert!(offset_of!(UserContext, rip) == 168);
    assert!(offset_of!(UserContext, fpu) == 224);
    assert!(offset_of!(UserContext, mask) == 296);
    assert!(size_of::<SignalInfo>() == 128);
    assert!(offset_of!(SignalInfo, address) == 24);
    // No padding anywhere, so no byte of the kernel can leak.
    assert!(offset_of!(SignalFrame, info) == 312);
    assert!(offset_of!(SignalFrame, fpu) == 440);
    assert!(size_of::<SignalFrame>() == 952);
};

impl SignalFrame {
    /// The address of a frame for a program interrupted at `rsp`.
    pub fn place(rsp: u64) -> Option<u64> {
        // A called function finds its return address 8 bytes below an aligned
        // address. That also aligns the FPU state.
        Some((rsp.checked_sub(RED_ZONE + size_of::<Self>() as u64 + 8)? & !15) + 8)
    }

    pub const fn info_address(frame: u64) -> u64 {
        frame + core::mem::offset_of!(Self, info) as u64
    }

    pub const fn context_address(frame: u64) -> u64 {
        frame + core::mem::offset_of!(Self, context) as u64
    }

    pub const fn fpu_address(frame: u64) -> u64 {
        frame + core::mem::offset_of!(Self, fpu) as u64
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: a `repr(C)` struct of integers without padding, see above.
        unsafe { core::slice::from_raw_parts((&raw const *self).cast(), size_of::<Self>()) }
    }
}

impl UserContext {
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: integers without padding, and any bytes are valid integers.
        unsafe { core::slice::from_raw_parts_mut((&raw mut *self).cast(), size_of::<Self>()) }
    }

    /// Whether `IRET` can take these addresses.
    pub fn addresses_valid(&self) -> bool {
        self.rip < CANONICAL_END && self.rsp < CANONICAL_END
    }

    /// The flags a program can change without the kernel. Interrupts stay on,
    /// and the program gets no I/O ports and no nested task.
    pub fn user_flags(&self) -> u64 {
        const CHANGEABLE: u64 = (1 << 0) // carry
            | (1 << 2) // parity
            | (1 << 4) // auxiliary carry
            | (1 << 6) // zero
            | (1 << 7) // sign
            | (1 << 8) // trap
            | (1 << 10) // direction
            | (1 << 11) // overflow
            | (1 << 16) // resume
            | (1 << 18); // alignment check
        const ALWAYS: u64 = (1 << 1) | (1 << 9);
        self.rflags & CHANGEABLE | ALWAYS
    }
}

/// Whether `FXRSTOR` can load `state`. `saved` is any image that `FXSAVE` wrote
/// on this CPU, which says what `MXCSR` can hold. Everything else is free.
pub fn fpu_valid(state: &FpuState, saved: &FpuState) -> bool {
    /// What a CPU supports if it leaves the field empty.
    const OLD_MXCSR: u32 = 0xffbf;
    let word =
        |image: &FpuState, at: usize| u32::from_le_bytes(image.0[at..at + 4].try_into().unwrap());
    let supported = match word(saved, 28) {
        0 => OLD_MXCSR,
        mask => mask,
    };
    word(state, 24) & !supported == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_keep_the_red_zone_and_are_aligned() {
        for rsp in 0x7000_0000_0000..0x7000_0000_0040 {
            let frame = SignalFrame::place(rsp).unwrap();
            assert_eq!(frame % 16, 8);
            assert_eq!(SignalFrame::fpu_address(frame) % 16, 0);
            let end = frame + size_of::<SignalFrame>() as u64;
            assert!(end <= rsp - 128 && end + 24 > rsp - 128);
        }
        assert_eq!(SignalFrame::place(0), None);
        assert_eq!(SignalFrame::place(1087), None);
        assert_eq!(SignalFrame::place(1088), Some(8));
    }

    #[test]
    fn only_harmless_flags_come_back() {
        let flags = |rflags| {
            UserContext {
                rflags,
                ..Default::default()
            }
            .user_flags()
        };
        assert_eq!(flags(0), 0x202);
        assert_eq!(flags(u64::MAX), 0x50fd7);
        // I/O privilege, nested task, virtual 8086 mode, virtual interrupts.
        for bit in [12, 13, 14, 17, 19, 20, 21, 63] {
            assert_eq!(flags(1 << bit), 0x202);
        }
    }

    #[test]
    fn addresses_must_be_canonical() {
        let valid = |rip, rsp| {
            UserContext {
                rip,
                rsp,
                ..Default::default()
            }
            .addresses_valid()
        };
        assert!(valid(0, 0));
        assert!(valid(CANONICAL_END - 1, CANONICAL_END - 1));
        for bad in [CANONICAL_END, 1 << 63, 0xffff_8000_0000_0000, u64::MAX] {
            assert!(!valid(bad, 0x1000));
            assert!(!valid(0x1000, bad));
        }
    }

    #[test]
    fn mxcsr_is_checked_against_the_cpu() {
        let image = |mxcsr: u32, mask: u32| {
            let mut state = FpuState([0; 512]);
            state.0[24..28].copy_from_slice(&mxcsr.to_le_bytes());
            state.0[28..32].copy_from_slice(&mask.to_le_bytes());
            state
        };
        assert!(fpu_valid(&FpuState::INITIAL, &image(0, 0)));
        assert!(fpu_valid(&image(0xffff, 0), &image(0, 0xffff)));
        // Denormals are zeros, which the first CPUs with SSE do not have.
        assert!(!fpu_valid(&image(0x40, 0), &image(0, 0)));
        assert!(!fpu_valid(&image(0x1_0000, u32::MAX), &image(0, 0xffff)));
    }
}
