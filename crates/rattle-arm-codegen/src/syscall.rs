//! Portable AArch64 OS syscall lowering for macOS ARM64 (`DarwinArm64`) and Linux ARM64 (`LinuxArm64`).

use rattle_arm_bin::TargetOs;
use rattle_arm_isa::{Assembler, Cond, Reg, Width};

use crate::CodegenError;

/// Resolve a portable Rattle syscall name to the target OS's raw syscall number.
pub fn syscall_number(target: TargetOs, name: &str) -> Result<u64, CodegenError> {
    match (target, name) {
        // macOS ARM64 BSD syscalls (`x16`, `svc #0x80`)
        (TargetOs::DarwinArm64, "exit" | "exit_group") => Ok(1),
        (TargetOs::DarwinArm64, "read") => Ok(3),
        (TargetOs::DarwinArm64, "write") => Ok(4),
        (TargetOs::DarwinArm64, "close") => Ok(6),
        (TargetOs::DarwinArm64, "getpid") => Ok(20),
        (TargetOs::DarwinArm64, "munmap") => Ok(73),
        (TargetOs::DarwinArm64, "mmap") => Ok(197),
        (TargetOs::DarwinArm64, "lseek") => Ok(199),

        // Linux ARM64 syscalls (`x8`, `svc #0`)
        (TargetOs::LinuxArm64, "close") => Ok(57),
        (TargetOs::LinuxArm64, "lseek") => Ok(62),
        (TargetOs::LinuxArm64, "read") => Ok(63),
        (TargetOs::LinuxArm64, "write") => Ok(64),
        (TargetOs::LinuxArm64, "exit") => Ok(93),
        (TargetOs::LinuxArm64, "exit_group") => Ok(94),
        (TargetOs::LinuxArm64, "sched_yield") => Ok(124),
        (TargetOs::LinuxArm64, "getpid") => Ok(172),
        (TargetOs::LinuxArm64, "munmap") => Ok(215),
        (TargetOs::LinuxArm64, "mmap") => Ok(222),

        _ => Err(CodegenError::UnsupportedSyscall {
            target,
            name: name.to_string(),
        }),
    }
}

/// Emit the OS syscall trap instruction sequence.
///
/// Expects syscall arguments already loaded in `x0..x5`.
/// Leaves the POSIX-convention signed result (`>= 0` or `-errno`) in `x0`.
pub fn emit_syscall_trap(
    asm: &mut Assembler,
    target: TargetOs,
    name: &str,
) -> Result<(), CodegenError> {
    if target == TargetOs::DarwinArm64 && name == "sched_yield" {
        // XNU has no BSD `sched_yield` syscall; invoke Mach trap -59 (`swtch_pri(0)`).
        // Mach traps use negative x16 without BSD carry-flag errno signaling.
        asm.movn(Width::W64, Reg::X16, 58, 0);
        asm.movz(Width::W64, Reg::X0, 0, 0);
        asm.svc(0x80);
        asm.movz(Width::W64, Reg::X0, 0, 0);
        return Ok(());
    }
    let nr = syscall_number(target, name)?;
    match target {
        TargetOs::DarwinArm64 => {
            asm.emit_imm64(Reg::X16, nr);
            asm.svc(0x80);
            // Darwin sets Carry (C=1) with positive errno in x0 on failure; negate x0 when CS.
            asm.csneg(Width::W64, Reg::X0, Reg::X0, Reg::X0, Cond::CC);
        }
        TargetOs::LinuxArm64 => {
            asm.emit_imm64(Reg::X8, nr);
            asm.svc(0);
        }
    }
    Ok(())
}

/// Emit process termination with exit status already in `x0`.
pub fn emit_exit_with_x0(asm: &mut Assembler, target: TargetOs) {
    match target {
        TargetOs::DarwinArm64 => {
            asm.emit_imm64(Reg::X16, 1); // SYS_exit
            asm.svc(0x80);
        }
        TargetOs::LinuxArm64 => {
            asm.emit_imm64(Reg::X8, 94); // SYS_exit_group
            asm.svc(0);
        }
    }
    asm.brk(0);
}

/// Emit process termination with an immediate exit code (used for `Abort`).
pub fn emit_exit_imm(asm: &mut Assembler, target: TargetOs, code: u16) {
    asm.movz(Width::W64, Reg::X0, code, 0);
    emit_exit_with_x0(asm, target);
}
