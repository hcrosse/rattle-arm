//! Directly runnable AArch64 executable emitters for macOS Mach-O and Linux static ELF64.
//!
//! Emits native `aarch64-apple-darwin` Mach-O executables (with built-in pure-Rust
//! ad-hoc SHA-256 `LC_CODE_SIGNATURE`) and `aarch64-unknown-linux` static ELF64
//! executables directly from raw machine code and static data bytes, with no
//! external assembler, linker, or signing tool required.

pub mod codesign;
pub mod elf;
pub mod macho;

use std::fmt;

/// Target operating system / executable container format for AArch64 output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetOs {
    /// macOS ARM64 (`aarch64-apple-darwin`), 16 KiB page size, `TEXT_VMADDR = 0x1_0000_0000`.
    DarwinArm64,
    /// Linux ARM64 (`aarch64-unknown-linux`), 64 KiB segment alignment for 4K/16K/64K kernels.
    LinuxArm64,
}

impl TargetOs {
    /// Segment alignment / page size in bytes for this target.
    pub const fn page_size(self) -> u64 {
        match self {
            TargetOs::DarwinArm64 => macho::PAGE_SIZE,
            TargetOs::LinuxArm64 => elf::PAGE_SIZE,
        }
    }

    /// Base virtual address of the executable text segment (`__TEXT` / RX `PT_LOAD`).
    pub const fn text_vmaddr(self) -> u64 {
        match self {
            TargetOs::DarwinArm64 => macho::TEXT_VMADDR,
            TargetOs::LinuxArm64 => elf::TEXT_VMADDR,
        }
    }
}

/// Raw AArch64 machine code and static data to package into a runnable executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryImage {
    /// AArch64 instructions (must be non-empty and 4-byte aligned).
    pub code: Vec<u8>,
    /// Read-only static constants (e.g. strings, float literals), placed in RX segment.
    pub rodata: Vec<u8>,
    /// Mutable initialized static data, placed in RW segment when non-empty.
    pub data: Vec<u8>,
    /// Size in bytes of zero-initialized static data, placed in RW segment after `data`.
    pub bss_size: usize,
    /// Byte offset within `code` where execution starts (must be 4-byte aligned and `< code.len()`).
    pub entry_offset: u64,
}

impl BinaryImage {
    /// Create a minimal image containing only machine code with `entry_offset = 0`.
    pub fn from_code(code: Vec<u8>) -> Self {
        Self {
            code,
            rodata: Vec::new(),
            data: Vec::new(),
            bss_size: 0,
            entry_offset: 0,
        }
    }

    /// Validate code alignment and entry offset bounds.
    pub fn validate(&self) -> Result<(), EmitError> {
        if self.code.is_empty() {
            return Err(EmitError::EmptyCode);
        }
        if !self.code.len().is_multiple_of(4) {
            return Err(EmitError::UnalignedCode {
                len: self.code.len(),
            });
        }
        if self.entry_offset >= self.code.len() as u64 || !self.entry_offset.is_multiple_of(4) {
            return Err(EmitError::InvalidEntryOffset {
                entry_offset: self.entry_offset,
                code_len: self.code.len(),
            });
        }
        Ok(())
    }

    /// Compute the [`LayoutPlan`] for this image on `target`.
    pub fn layout(&self, target: TargetOs) -> Result<LayoutPlan, EmitError> {
        LayoutPlan::compute(
            target,
            self.code.len(),
            self.rodata.len(),
            self.data.len(),
            self.bss_size,
        )
    }
}

/// Pre-computed virtual addresses and file offsets for an executable image.
///
/// Use this before patching PC-relative `adr`/`adrp` instructions so the emitted
/// binary matches the exact addresses seen by the compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutPlan {
    pub target: TargetOs,
    pub text_vmaddr: u64,
    pub code_file_offset: u64,
    pub code_vmaddr: u64,
    pub rodata_file_offset: u64,
    pub rodata_vmaddr: u64,
    pub data_file_offset: u64,
    pub data_vmaddr: u64,
    pub bss_vmaddr: u64,
    pub has_data_segment: bool,
}

impl LayoutPlan {
    /// Compute exact layout for the given target and section sizes.
    pub fn compute(
        target: TargetOs,
        code_len: usize,
        rodata_len: usize,
        data_len: usize,
        bss_size: usize,
    ) -> Result<Self, EmitError> {
        match target {
            TargetOs::DarwinArm64 => {
                macho::compute_layout(code_len, rodata_len, data_len, bss_size)
            }
            TargetOs::LinuxArm64 => elf::compute_layout(code_len, rodata_len, data_len, bss_size),
        }
    }

    /// Virtual address of the entry point at `entry_offset` bytes into `code`.
    pub fn entry_vmaddr(&self, entry_offset: u64) -> Result<u64, EmitError> {
        self.code_vmaddr
            .checked_add(entry_offset)
            .ok_or(EmitError::LayoutOverflow)
    }
}

/// Errors returned when validating or emitting an executable image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitError {
    /// `BinaryImage::code` was empty.
    EmptyCode,
    /// `BinaryImage::code` length was not a multiple of 4 bytes (AArch64 instruction width).
    UnalignedCode { len: usize },
    /// `BinaryImage::entry_offset` was out of range or not 4-byte aligned.
    InvalidEntryOffset { entry_offset: u64, code_len: usize },
    /// Image size or alignment calculation overflowed container limits.
    LayoutOverflow,
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmitError::EmptyCode => write!(f, "code section must not be empty"),
            EmitError::UnalignedCode { len } => {
                write!(f, "code length ({len}) must be a multiple of 4 bytes")
            }
            EmitError::InvalidEntryOffset {
                entry_offset,
                code_len,
            } => write!(
                f,
                "entry offset ({entry_offset}) must be 4-byte aligned and less than code length ({code_len})"
            ),
            EmitError::LayoutOverflow => write!(f, "executable layout overflowed container limits"),
        }
    }
}

impl std::error::Error for EmitError {}

/// Emit a runnable executable for `target` from `image`.
pub fn emit_executable(target: TargetOs, image: &BinaryImage) -> Result<Vec<u8>, EmitError> {
    match target {
        TargetOs::DarwinArm64 => macho::emit(image),
        TargetOs::LinuxArm64 => elf::emit(image),
    }
}

pub(crate) fn align_up(value: u64, align: u64) -> Result<u64, EmitError> {
    debug_assert!(align.is_power_of_two());
    value
        .checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or(EmitError::LayoutOverflow)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_segment_layout(
    target: TargetOs,
    text_vmaddr: u64,
    page_size: u64,
    headers_end: u64,
    align_text_end: bool,
    code_len: usize,
    rodata_len: usize,
    data_len: usize,
    bss_size: usize,
) -> Result<LayoutPlan, EmitError> {
    let has_data_seg = data_len > 0 || bss_size > 0;
    let code_file_offset = align_up(headers_end, 16)?;
    let code_vmaddr = text_vmaddr
        .checked_add(code_file_offset)
        .ok_or(EmitError::LayoutOverflow)?;

    let code_end = code_file_offset
        .checked_add(code_len as u64)
        .ok_or(EmitError::LayoutOverflow)?;
    let rodata_file_offset = align_up(code_end, 16)?;
    let rodata_vmaddr = text_vmaddr
        .checked_add(rodata_file_offset)
        .ok_or(EmitError::LayoutOverflow)?;

    let text_raw_end = rodata_file_offset
        .checked_add(rodata_len as u64)
        .ok_or(EmitError::LayoutOverflow)?;

    let text_seg_end = if align_text_end || has_data_seg {
        align_up(text_raw_end, page_size)?
    } else {
        text_raw_end
    };
    let _ = text_vmaddr
        .checked_add(text_seg_end)
        .ok_or(EmitError::LayoutOverflow)?;

    let (data_file_offset, data_vmaddr, bss_vmaddr) = if has_data_seg {
        let data_off = text_seg_end;
        let data_va = text_vmaddr
            .checked_add(data_off)
            .ok_or(EmitError::LayoutOverflow)?;
        let data_end_va = data_va
            .checked_add(data_len as u64)
            .ok_or(EmitError::LayoutOverflow)?;
        let bss_va = align_up(data_end_va, 16)?;
        let bss_end_va = bss_va
            .checked_add(bss_size as u64)
            .ok_or(EmitError::LayoutOverflow)?;
        let _ = align_up(bss_end_va, page_size)?;
        (data_off, data_va, bss_va)
    } else {
        (0, 0, 0)
    };

    Ok(LayoutPlan {
        target,
        text_vmaddr,
        code_file_offset,
        code_vmaddr,
        rodata_file_offset,
        rodata_vmaddr,
        data_file_offset,
        data_vmaddr,
        bss_vmaddr,
        has_data_segment: has_data_seg,
    })
}
