use crate::arch::x86_64::apic::lapic::SPURIOUS_INTERRUPT_VECTOR;
use crate::arch::x86_64::context;
use crate::arch::x86_64::cpu;
use crate::arch::x86_64::fpu;
use crate::arch::x86_64::gdt;
use crate::arch::x86_64::interrupt_controller;
use crate::arch::x86_64::pic;
use crate::arch::x86_64::syscall::UserFrame;
use crate::arch::x86_64::vectors;
#[cfg(all(feature = "keyboard", not(feature = "gpm")))]
use crate::drivers::keyboard;
use crate::mm::kvm;
use crate::process::signal_frame::SI_KERNEL;
use crate::process::signals::{SIGBUS, SIGFPE, SIGILL, SIGSEGV, SIGTRAP};
use crate::scheduler::Fault;

unsafe extern "sysv64" {
    fn saeos_exc_stub_0();
    fn saeos_exc_stub_1();
    fn saeos_exc_stub_2();
    fn saeos_exc_stub_3();
    fn saeos_exc_stub_4();
    fn saeos_exc_stub_5();
    fn saeos_exc_stub_6();
    fn saeos_exc_stub_7();
    fn saeos_exc_stub_8();
    fn saeos_exc_stub_9();
    fn saeos_exc_stub_10();
    fn saeos_exc_stub_11();
    fn saeos_exc_stub_12();
    fn saeos_exc_stub_13();
    fn saeos_exc_stub_16();
    fn saeos_exc_stub_17();
    fn saeos_exc_stub_18();
    fn saeos_exc_stub_19();
    fn saeos_exc_stub_20();
    fn saeos_exc_stub_21();
    fn saeos_exc_stub_28();
    fn saeos_exc_stub_29();
    fn saeos_exc_stub_30();
    #[cfg(feature = "keyboard")]
    fn saeos_irq_stub_33();
    #[cfg(feature = "serial")]
    fn saeos_irq_stub_36();
    fn saeos_irq_stub_241();
    fn saeos_irq_stub_254();
    fn saeos_irq_stub_255();
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct InterruptStackFrame {
    pub instruction_pointer: u64,
    pub code_segment: u64,
    pub cpu_flags: u64,
    pub stack_pointer: u64,
    pub stack_segment: u64,
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
pub struct IdtEntry {
    pointer_low: u16,
    gdt_selector: u16,
    options: u16,
    pointer_middle: u16,
    pointer_high: u32,
    reserved: u32,
}

impl IdtEntry {
    pub const fn missing() -> Self {
        Self {
            pointer_low: 0,
            gdt_selector: 0,
            options: 0,
            pointer_middle: 0,
            pointer_high: 0,
            reserved: 0,
        }
    }

    pub fn set_handler_addr(&mut self, addr: u64) -> &mut Self {
        self.pointer_low = addr as u16;
        self.pointer_middle = (addr >> 16) as u16;
        self.pointer_high = (addr >> 32) as u32;
        self.gdt_selector = 0x08; // Kernel Code Segment
        self.options = 0x8E00; // Present, 64-bit Interrupt Gate
        self.reserved = 0;
        self
    }

    /// Let programs raise this exception with an instruction (`int3`).
    pub fn set_user_callable(&mut self) -> &mut Self {
        self.options |= 3 << 13;
        self
    }

    pub fn set_stack_index(&mut self, index: u16) -> &mut Self {
        self.options = (self.options & 0xFFF8) | ((index + 1) & 0x07);
        self
    }
}

#[repr(C, packed)]
pub struct InterruptDescriptorTable {
    pub entries: [IdtEntry; 256],
}

impl InterruptDescriptorTable {
    pub const fn new() -> Self {
        Self {
            entries: [IdtEntry::missing(); 256],
        }
    }
}

impl Default for InterruptDescriptorTable {
    fn default() -> Self {
        Self::new()
    }
}

#[repr(C, packed)]
struct IdtDescriptor {
    limit: u16,
    base: u64,
}

static mut IDT: InterruptDescriptorTable = InterruptDescriptorTable::new();

pub fn init() {
    unsafe {
        // 1. CPU Exceptions (vectors 15, 22..=27 and 31 are reserved).
        // Every entry uses a uniform NASM stub in `interrupt.asm` with `swapgs`.
        let exceptions: [(usize, u64); 20] = [
            (0, saeos_exc_stub_0 as *const () as u64),
            (1, saeos_exc_stub_1 as *const () as u64),
            (3, saeos_exc_stub_3 as *const () as u64),
            (4, saeos_exc_stub_4 as *const () as u64),
            (5, saeos_exc_stub_5 as *const () as u64),
            (6, saeos_exc_stub_6 as *const () as u64),
            (7, saeos_exc_stub_7 as *const () as u64),
            (9, saeos_exc_stub_9 as *const () as u64),
            (10, saeos_exc_stub_10 as *const () as u64),
            (11, saeos_exc_stub_11 as *const () as u64),
            (12, saeos_exc_stub_12 as *const () as u64),
            (13, saeos_exc_stub_13 as *const () as u64),
            (14, context::PAGE_FAULT_ENTRY as *const () as u64),
            (16, saeos_exc_stub_16 as *const () as u64),
            (17, saeos_exc_stub_17 as *const () as u64),
            (19, saeos_exc_stub_19 as *const () as u64),
            (20, saeos_exc_stub_20 as *const () as u64),
            (21, saeos_exc_stub_21 as *const () as u64),
            (28, saeos_exc_stub_28 as *const () as u64),
            (29, saeos_exc_stub_29 as *const () as u64),
        ];
        for (vector, handler) in exceptions {
            IDT.entries[vector].set_handler_addr(handler);
        }
        IDT.entries[usize::from(BREAKPOINT)].set_user_callable();
        IDT.entries[30].set_handler_addr(saeos_exc_stub_30 as *const () as u64);
        // #DF, NMI, and #MC can arrive with the current stack unusable (or
        // inside the syscall/iretq swapgs window), so each uses a per-CPU IST
        // stack and checks IA32_GS_BASE directly.
        IDT.entries[8]
            .set_handler_addr(saeos_exc_stub_8 as *const () as u64)
            .set_stack_index(gdt::DOUBLE_FAULT_IST_INDEX);
        IDT.entries[2]
            .set_handler_addr(saeos_exc_stub_2 as *const () as u64)
            .set_stack_index(gdt::NMI_IST_INDEX);
        IDT.entries[18]
            .set_handler_addr(saeos_exc_stub_18 as *const () as u64)
            .set_stack_index(gdt::MACHINE_CHECK_IST_INDEX);

        // 2. Hardware Interrupts (timer 0x20, keyboard 0x21, COM1 0x24)
        IDT.entries[pic::PIC_1_OFFSET as usize]
            .set_handler_addr(context::TIMER_INTERRUPT_ENTRY as *const () as u64);
        #[cfg(feature = "keyboard")]
        IDT.entries[(pic::PIC_1_OFFSET + 1) as usize]
            .set_handler_addr(saeos_irq_stub_33 as *const () as u64);
        #[cfg(feature = "serial")]
        IDT.entries[crate::drivers::serial::RECEIVE_VECTOR as usize]
            .set_handler_addr(saeos_irq_stub_36 as *const () as u64);

        // 3. Dynamically allocated MSI vectors (`0x40..0x60`)
        for index in 0..vectors::COUNT {
            IDT.entries[usize::from(vectors::FIRST) + index]
                .set_handler_addr(vectors::STUBS[index]);
        }

        // 4. Dedicated SMP IPI vectors & APIC spurious vector (`0xFF`)
        IDT.entries[vectors::IPI_RESCHEDULE as usize]
            .set_handler_addr(context::RESCHEDULE_IPI_ENTRY as *const () as u64);
        IDT.entries[vectors::IPI_TLB_SHOOTDOWN as usize]
            .set_handler_addr(saeos_irq_stub_241 as *const () as u64);
        IDT.entries[vectors::IPI_PANIC_HALT as usize]
            .set_handler_addr(saeos_irq_stub_254 as *const () as u64);
        IDT.entries[SPURIOUS_INTERRUPT_VECTOR as usize]
            .set_handler_addr(saeos_irq_stub_255 as *const () as u64);

        load_current();
    }
}

/// Load the shared read-only IDT on the current CPU (used by BSP and APs).
pub fn load_on_ap() {
    unsafe { load_current() };
}

unsafe fn load_current() {
    let idt_descriptor = IdtDescriptor {
        limit: (core::mem::size_of::<InterruptDescriptorTable>() - 1) as u16,
        base: (&raw const IDT) as u64,
    };
    unsafe {
        core::arch::asm!(
            "lidt [{ptr}]",
            ptr = in(reg) &idt_descriptor,
            options(readonly, nostack, preserves_flags)
        );
    }
}

// Exception Handlers
//
// An exception in user mode raises a signal. In the kernel, every one but #BP is
// fatal and reports through `crate::fatal`, which cannot deadlock on a lock held
// by the faulting code.

/// Formats an optional exception error code.
struct ErrorCode(Option<u64>);

impl core::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.0 {
            Some(code) => write!(f, " err={code:#x}"),
            None => Ok(()),
        }
    }
}

/// The running task, if the scheduler lock is free (the fault may have
/// happened while it was held).
struct CurrentTask;

impl core::fmt::Display for CurrentTask {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let task = crate::scheduler::SCHEDULER
            .try_lock()
            .and_then(|scheduler| {
                let id = scheduler.current()?;
                scheduler.task(id).map(|task| (id, task.name))
            });
        match task {
            Some((id, name)) => write!(f, "task '{}' (id {})", name, id.0),
            None => f.write_str("task unknown"),
        }
    }
}

/// Vector a `fault-test` build deliberately triggers (`ud2`).
const FAULT_TEST_VECTOR: u8 = 6;

fn report_exception(
    vector: u8,
    name: &str,
    error_code: Option<u64>,
    frame: &InterruptStackFrame,
) -> ! {
    let expected = cfg!(feature = "fault-test") && vector == FAULT_TEST_VECTOR;
    crate::fatal::report(
        format_args!(
            "[EXCEPTION {}: {}]{} RIP={:#x} CS={:#x} RFLAGS={:#x} RSP={:#x} {}",
            vector,
            name,
            ErrorCode(error_code),
            frame.instruction_pointer,
            frame.code_segment,
            frame.cpu_flags,
            frame.stack_pointer,
            CurrentTask
        ),
        expected,
    )
}

const BREAKPOINT: u8 = 3;
const DOUBLE_FAULT: u8 = 8;
const PAGE_FAULT: u8 = 14;

/// Registers saved by the exception entries, then what the CPU pushed.
#[repr(C)]
pub struct ExceptionFrame {
    registers: [u64; 15],
    vector: u64,
    error_code: u64,
    cpu: InterruptStackFrame,
}

impl ExceptionFrame {
    /// Raise `fault` in the thread that caused this exception. Returns with its
    /// handler in the frame, or does not return.
    fn raise(&mut self, fault: Fault) {
        let mut frame = UserFrame::from_parts(&self.registers, &self.cpu);
        crate::scheduler::prepare_user_return(&mut frame, None, Some(fault));
        (self.registers, self.cpu) = frame.into_parts();
    }
}

/// What a user-mode exception tells the handler of its signal, like on Linux.
fn user_fault(vector: u8, error: u64, rip: u64) -> Fault {
    const ILL_ILLOPN: i32 = 2;
    const FPE_INTDIV: i32 = 1;
    const BUS_ADRALN: i32 = 1;
    let (signal, code, address) = match vector {
        0 => (SIGFPE, FPE_INTDIV, rip),
        1 => (SIGTRAP, debug_code(), rip),
        BREAKPOINT => (SIGTRAP, SI_KERNEL, 0),
        6 => (SIGILL, ILL_ILLOPN, rip),
        11 | 12 => (SIGBUS, SI_KERNEL, 0),
        16 | 19 => (SIGFPE, fpu::error_code(vector == 19), rip),
        17 => (SIGBUS, BUS_ADRALN, 0),
        _ => (SIGSEGV, SI_KERNEL, 0),
    };
    Fault {
        signal,
        code,
        address,
        trap: vector.into(),
        error,
        fault_address: 0,
        name: exception_info(vector).0,
    }
}

/// Why #DB came: after a single step, or from `int1`. `DR6` keeps its bits.
fn debug_code() -> i32 {
    const TRAP_BRKPT: i32 = 1;
    const TRAP_TRACE: i32 = 2;
    const SINGLE_STEP: u64 = 1 << 14;
    const CLEAR: u64 = 0xffff_0ff0;
    let status: u64;
    unsafe {
        core::arch::asm!("mov {}, dr6", out(reg) status, options(nomem, nostack, preserves_flags));
        core::arch::asm!("mov dr6, {}", in(reg) CLEAR, options(nomem, nostack, preserves_flags));
    }
    if status & SINGLE_STEP != 0 {
        TRAP_TRACE
    } else {
        TRAP_BRKPT
    }
}

fn exception_info(vector: u8) -> (&'static str, bool) {
    match vector {
        0 => ("DIVIDE ERROR (#DE)", false),
        1 => ("DEBUG (#DB)", false),
        BREAKPOINT => ("BREAKPOINT (#BP)", false),
        2 => ("NON-MASKABLE INTERRUPT (NMI)", false),
        4 => ("OVERFLOW (#OF)", false),
        5 => ("BOUND RANGE EXCEEDED (#BR)", false),
        6 => ("INVALID OPCODE (#UD)", false),
        7 => ("DEVICE NOT AVAILABLE (#NM)", false),
        8 => ("DOUBLE FAULT (#DF)", true),
        9 => ("COPROCESSOR SEGMENT OVERRUN", false),
        10 => ("INVALID TSS (#TS)", true),
        11 => ("SEGMENT NOT PRESENT (#NP)", true),
        12 => ("STACK-SEGMENT FAULT (#SS)", true),
        13 => ("GENERAL PROTECTION FAULT (#GP)", true),
        16 => ("x87 FLOATING-POINT (#MF)", false),
        17 => ("ALIGNMENT CHECK (#AC)", true),
        18 => ("MACHINE CHECK (#MC)", false),
        19 => ("SIMD FLOATING-POINT (#XM)", false),
        20 => ("VIRTUALIZATION (#VE)", false),
        21 => ("CONTROL PROTECTION (#CP)", true),
        28 => ("HYPERVISOR INJECTION (#HV)", false),
        29 => ("VMM COMMUNICATION (#VC)", true),
        30 => ("SECURITY (#SX)", true),
        _ => ("UNKNOWN EXCEPTION", false),
    }
}

/// Every exception on the stack of a task other than `#PF` (which uses
/// [`saeos_page_fault_rust`]). Invoked from `interrupt.asm` after `swapgs`, with
/// interrupts off.
#[unsafe(no_mangle)]
extern "sysv64" fn saeos_exception_dispatch_rust(exception: &mut ExceptionFrame) {
    let vector = exception.vector as u8;
    let error_code = exception.error_code;
    let frame = &exception.cpu;
    if crate::arch::x86_64::syscall::from_user(frame.code_segment) {
        let fault = user_fault(vector, error_code, frame.instruction_pointer);
        exception.raise(fault);
        return;
    }
    if vector == BREAKPOINT {
        let next = unsafe { core::ptr::read_volatile(frame.instruction_pointer as *const u8) };
        if next == 0xcc {
            report_exception(
                BREAKPOINT,
                "BREAKPOINT IN INT3 PADDING (wild jump?)",
                None,
                frame,
            );
        }
        BREAKPOINTS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        crate::kinfo!(
            "breakpoint: RIP={:#x} RSP={:#x}; resuming",
            frame.instruction_pointer - 1,
            frame.stack_pointer
        );
        return;
    }
    let (name, has_error_code) = exception_info(vector);
    report_exception(vector, name, has_error_code.then_some(error_code), frame);
}

/// `#DF`, NMI and `#MC`, which have a stack of their own and end the system.
#[unsafe(no_mangle)]
extern "sysv64" fn saeos_ist_exception_rust(
    vector: u64,
    error_code: u64,
    frame: &InterruptStackFrame,
) -> ! {
    let vector = vector as u8;
    if vector == DOUBLE_FAULT {
        // A guard-page hit cannot push a #PF frame, so overflows arrive here with
        // CR2 still naming the guard address.
        check_stack_overflow(read_cr2(), frame.instruction_pointer);
    }
    let (name, has_error_code) = exception_info(vector);
    report_exception(vector, name, has_error_code.then_some(error_code), frame);
}

static BREAKPOINTS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Number of `int3` breakpoints handled and resumed.
pub fn breakpoints_handled() -> u64 {
    BREAKPOINTS.load(core::sync::atomic::Ordering::Relaxed)
}

fn read_cr2() -> u64 {
    let address: u64;
    unsafe {
        core::arch::asm!("mov {}, cr2", out(reg) address, options(nomem, nostack, preserves_flags));
    }
    address
}

/// If `address` hit a kernel-stack guard, report the overflowing task and
/// stop. An overflow is the expected outcome only in the guard test.
fn check_stack_overflow(address: u64, instruction_pointer: u64) {
    let Some(kvm::FaultKind::StackGuard { slot, stack }) = kvm::classify_fault(address) else {
        return;
    };
    let passed = cfg!(feature = "mm-guard-test");
    match crate::scheduler::try_task_on_stack(stack.base) {
        Some((task, name)) => crate::fatal::report(
            format_args!(
                "[KERNEL STACK OVERFLOW in task '{}' (id {}), stack {:#x}..{:#x}, fault {:#x}, RIP={:#x}]",
                name, task.0, stack.base, stack.top, address, instruction_pointer
            ),
            passed,
        ),
        None => crate::fatal::report(
            format_args!(
                "[KERNEL STACK OVERFLOW in stack slot {}, stack {:#x}..{:#x}, fault {:#x}, RIP={:#x}]",
                slot, stack.base, stack.top, address, instruction_pointer
            ),
            passed,
        ),
    }
}

/// The signal for a page fault that the kernel could not resolve.
fn user_page_fault(address: u64, error: u64, out_of_memory: bool) -> Fault {
    use crate::mm::{address_space, uaccess::USER_TOP};
    const BUS_ADRERR: i32 = 2;
    const SEGV_MAPERR: i32 = 1;
    const SEGV_ACCERR: i32 = 2;
    const PRESENT: u64 = 1;

    let mapped = address < USER_TOP
        && address_space::active().is_some_and(|id| address_space::is_mapped(id, address));
    let (signal, code, name) = match (out_of_memory, mapped) {
        (true, _) => (SIGBUS, BUS_ADRERR, "OUT OF MEMORY (page fault)"),
        (false, true) => (SIGSEGV, SEGV_ACCERR, "PAGE FAULT"),
        (false, false) => (SIGSEGV, SEGV_MAPERR, "PAGE FAULT"),
    };
    Fault {
        signal,
        code,
        address,
        trap: PAGE_FAULT.into(),
        // Do not tell a program which addresses the kernel uses.
        error: if address < USER_TOP {
            error
        } else {
            error | PRESENT
        },
        fault_address: address,
        name,
    }
}

/// Called by `saeos_page_fault_entry` with interrupts disabled. Resolve
/// permitted user faults and resume failed user copies at their fixups.
#[unsafe(no_mangle)]
extern "sysv64" fn saeos_page_fault_rust(exception: &mut ExceptionFrame) {
    use crate::mm::address_space::{self, UserPageAccess};
    use crate::mm::{paging::CowResolution, uaccess};

    const PRESENT: u64 = 1 << 0;
    const WRITE: u64 = 1 << 1;
    const RESERVED: u64 = 1 << 3;
    const EXECUTE: u64 = 1 << 4;

    // The entry stub clears DF (user code may have set it).
    debug_assert!(crate::arch::x86_64::cpu::direction_flag_clear());
    let address = read_cr2();
    let code = exception.error_code;
    let frame = &mut exception.cpu;
    let from_user = crate::arch::x86_64::syscall::from_user(frame.code_segment);
    let fixup = uaccess::fixup_for(frame.instruction_pointer, address);
    let from_copy = !from_user && uaccess::is_copy_instruction(frame.instruction_pointer);
    #[cfg(feature = "boot-test")]
    if !from_user
        && code == (PRESENT | WRITE)
        && let Some(ip) =
            crate::mm::paging::protection_test::fixup(frame.instruction_pointer, address)
    {
        frame.instruction_pointer = ip;
        return;
    }
    crate::perf::FAULTS.add(1);
    let mut out_of_memory = false;

    if address < uaccess::USER_TOP && code & RESERVED == 0 {
        if code & PRESENT == 0
            && (from_user || (from_copy && code & EXECUTE == 0))
            && let Some(id) = address_space::active()
        {
            let access = if code & EXECUTE != 0 {
                UserPageAccess::Execute
            } else if code & WRITE != 0 {
                UserPageAccess::Write
            } else {
                UserPageAccess::Read
            };
            // `#PF` does not use an IST stack. Once CR2 is saved above, re-enable
            // interrupts if the faulting context had IF=1 so demand paging from
            // disk (`virtio-blk`) can safely sleep on MSI-X completions.
            let enable_irqs = frame.cpu_flags & (1 << 9) != 0;
            if enable_irqs {
                crate::arch::x86_64::cpu::sti();
            }
            let fault_result = address_space::fault_in_user_page(id, address, access);
            if enable_irqs {
                crate::arch::x86_64::cpu::cli();
            }
            match fault_result {
                Ok(()) => return,
                Err(error) => out_of_memory = error == crate::fs::Errno::ENOMEM,
            }
        }
        // A write to a present user page may need a private copy after fork.
        if code & (PRESENT | WRITE | EXECUTE) == PRESENT | WRITE && (from_user || from_copy) {
            match address_space::resolve_write_fault(address) {
                CowResolution::Resolved => return,
                CowResolution::OutOfMemory => out_of_memory = true,
                _ => {}
            }
        }
    }
    if let Some(fixup) = fixup {
        frame.instruction_pointer = fixup;
        return;
    }
    if from_user {
        exception.raise(user_page_fault(address, code, out_of_memory));
        return;
    }
    // A large frame can touch the guard while RSP is still on the stack, in
    // which case the #PF itself is delivered normally.
    check_stack_overflow(address, frame.instruction_pointer);
    crate::fatal::report(
        format_args!(
            "[EXCEPTION 14: PAGE FAULT (#PF)] address={:#x} err={:#x} ({}) RIP={:#x} RSP={:#x} {}",
            address,
            code,
            PageFaultCause(code),
            frame.instruction_pointer,
            frame.stack_pointer,
            CurrentTask
        ),
        false,
    )
}

/// Decodes the #PF error code bits.
struct PageFaultCause(u64);

impl core::fmt::Display for PageFaultCause {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let code = self.0;
        f.write_str(if code & 1 != 0 {
            "protection"
        } else {
            "not present"
        })?;
        f.write_str(if code & 2 != 0 { ", write" } else { ", read" })?;
        if code & 4 != 0 {
            f.write_str(", user")?;
        }
        if code & 8 != 0 {
            f.write_str(", reserved bit")?;
        }
        if code & 16 != 0 {
            f.write_str(", instruction fetch")?;
        }
        Ok(())
    }
}

/// Unified Rust dispatcher for hardware IRQs, MSI vectors, non-preemptive
/// IPIs (`IPI_TLB_SHOOTDOWN`, `IPI_PANIC_HALT`), and APIC spurious interrupts.
/// Invoked from `interrupt.asm` after `swapgs`.
#[unsafe(no_mangle)]
extern "sysv64" fn saeos_irq_dispatch_rust(vector: u64) {
    let vec = vector as u8;
    match vec {
        #[cfg(feature = "keyboard")]
        v if v == pic::PIC_1_OFFSET + 1 => {
            let _irq = crate::arch::x86_64::irq::enter();
            #[cfg(feature = "gpm")]
            crate::drivers::mouse::keyboard_irq();
            #[cfg(not(feature = "gpm"))]
            keyboard::handle_scancode(unsafe { cpu::inb(0x60) });
            interrupt_controller::notify_end_of_interrupt(v);
        }
        #[cfg(feature = "serial")]
        v if v == crate::drivers::serial::RECEIVE_VECTOR => {
            let _irq = crate::arch::x86_64::irq::enter();
            crate::drivers::serial::drain_input();
            interrupt_controller::notify_end_of_interrupt(v);
        }
        v if (vectors::FIRST..vectors::FIRST + vectors::COUNT as u8).contains(&v) => {
            vectors::dispatch(v);
        }
        vectors::IPI_TLB_SHOOTDOWN => {
            let _irq = crate::arch::x86_64::irq::enter();
            super::tlb::handle_ipi();
            interrupt_controller::notify_end_of_interrupt(vectors::IPI_TLB_SHOOTDOWN);
        }
        vectors::IPI_PANIC_HALT => {
            interrupt_controller::notify_end_of_interrupt(vectors::IPI_PANIC_HALT);
            loop {
                cpu::cli();
                cpu::hlt();
            }
        }
        SPURIOUS_INTERRUPT_VECTOR => {
            // Intel SDM: no EOI for spurious APIC interrupts.
        }
        _ => {}
    }
}
