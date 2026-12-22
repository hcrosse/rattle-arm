//! Static Linux ARM64 (`aarch64-unknown-linux`) ELF64 executable emitter.
//!
//! Uses 64 KiB (`0x10000`) segment alignment so emitted binaries run on 4 KiB,
//! 16 KiB, and 64 KiB page-size Linux ARM64 kernels without W^X page overlap.

use crate::{compute_segment_layout, BinaryImage, EmitError, LayoutPlan, TargetOs};

pub const PAGE_SIZE: u64 = 0x10000; // 64 KiB
pub const TEXT_VMADDR: u64 = 0x0040_0000;

const ELF_HEADER_SIZE: u64 = 64;
const ELF_PHDR_SIZE: u64 = 56;

const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT_BYTE: u8 = 1;
const ELFOSABI_NONE: u8 = 0;

const ET_EXEC: u16 = 2;
const EM_AARCH64: u16 = 183;
const EV_CURRENT: u32 = 1;

const PT_LOAD: u32 = 1;
const PF_X: u32 = 0x1;
const PF_W: u32 = 0x2;
const PF_R: u32 = 0x4;

pub(crate) fn compute_layout(
    code_len: usize,
    rodata_len: usize,
    data_len: usize,
    bss_size: usize,
) -> Result<LayoutPlan, EmitError> {
    let phnum: u64 = if data_len > 0 || bss_size > 0 { 2 } else { 1 };
    let headers_end = ELF_HEADER_SIZE + phnum * ELF_PHDR_SIZE;
    compute_segment_layout(
        TargetOs::LinuxArm64,
        TEXT_VMADDR,
        PAGE_SIZE,
        headers_end,
        false,
        code_len,
        rodata_len,
        data_len,
        bss_size,
    )
}

/// Emit a static Linux ARM64 ELF64 executable.
pub fn emit(image: &BinaryImage) -> Result<Vec<u8>, EmitError> {
    image.validate()?;
    let plan = compute_layout(
        image.code.len(),
        image.rodata.len(),
        image.data.len(),
        image.bss_size,
    )?;

    let phnum: u16 = if plan.has_data_segment { 2 } else { 1 };
    let entry_vmaddr = plan.entry_vmaddr(image.entry_offset)?;
    let rx_filesz = plan
        .rodata_file_offset
        .checked_add(image.rodata.len() as u64)
        .ok_or(EmitError::LayoutOverflow)?;

    let total_file_size_u64 = if plan.has_data_segment && !image.data.is_empty() {
        plan.data_file_offset
            .checked_add(image.data.len() as u64)
            .ok_or(EmitError::LayoutOverflow)?
    } else {
        rx_filesz
    };
    let total_file_size =
        usize::try_from(total_file_size_u64).map_err(|_| EmitError::LayoutOverflow)?;

    let mut buf = Vec::with_capacity(total_file_size);

    // --- ELF64 Header (64 bytes) ---
    buf.extend_from_slice(&ELF_MAGIC);
    buf.push(ELFCLASS64);
    buf.push(ELFDATA2LSB);
    buf.push(EV_CURRENT_BYTE);
    buf.push(ELFOSABI_NONE);
    buf.extend_from_slice(&[0u8; 8]); // EI_ABIVERSION + EI_PAD
    buf.extend_from_slice(&ET_EXEC.to_le_bytes()); // e_type
    buf.extend_from_slice(&EM_AARCH64.to_le_bytes()); // e_machine
    buf.extend_from_slice(&EV_CURRENT.to_le_bytes()); // e_version
    buf.extend_from_slice(&entry_vmaddr.to_le_bytes()); // e_entry
    buf.extend_from_slice(&ELF_HEADER_SIZE.to_le_bytes()); // e_phoff
    buf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    buf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    buf.extend_from_slice(&(ELF_HEADER_SIZE as u16).to_le_bytes()); // e_ehsize
    buf.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize
    buf.extend_from_slice(&phnum.to_le_bytes()); // e_phnum
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx
    debug_assert_eq!(buf.len() as u64, ELF_HEADER_SIZE);

    // --- Program Header 0: PT_LOAD (RX: headers + code + rodata) ---
    write_phdr(
        &mut buf,
        PT_LOAD,
        PF_R | PF_X,
        0,
        TEXT_VMADDR,
        rx_filesz,
        rx_filesz,
        PAGE_SIZE,
    );

    // --- Program Header 1: PT_LOAD (RW: data + bss), optional ---
    if plan.has_data_segment {
        let rw_filesz = image.data.len() as u64;
        let rw_memsz = (plan.bss_vmaddr - plan.data_vmaddr)
            .checked_add(image.bss_size as u64)
            .ok_or(EmitError::LayoutOverflow)?;
        // When data is empty (BSS-only), p_offset can still be page-aligned (0) so
        // p_offset % PAGE_SIZE == p_vaddr % PAGE_SIZE without bloating the file.
        let rw_file_offset = if image.data.is_empty() {
            0
        } else {
            plan.data_file_offset
        };
        write_phdr(
            &mut buf,
            PT_LOAD,
            PF_R | PF_W,
            rw_file_offset,
            plan.data_vmaddr,
            rw_filesz,
            rw_memsz,
            PAGE_SIZE,
        );
    }

    // Pad to code_file_offset and write code.
    buf.resize(plan.code_file_offset as usize, 0);
    buf.extend_from_slice(&image.code);

    // Pad to rodata_file_offset and write rodata.
    buf.resize(plan.rodata_file_offset as usize, 0);
    buf.extend_from_slice(&image.rodata);

    // Pad to data_file_offset and write initialized data (if any).
    if !image.data.is_empty() {
        buf.resize(plan.data_file_offset as usize, 0);
        buf.extend_from_slice(&image.data);
    }

    debug_assert_eq!(buf.len(), total_file_size);
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn write_phdr(
    buf: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    buf.extend_from_slice(&p_type.to_le_bytes());
    buf.extend_from_slice(&p_flags.to_le_bytes());
    buf.extend_from_slice(&p_offset.to_le_bytes());
    buf.extend_from_slice(&p_vaddr.to_le_bytes());
    buf.extend_from_slice(&p_vaddr.to_le_bytes()); // p_paddr
    buf.extend_from_slice(&p_filesz.to_le_bytes());
    buf.extend_from_slice(&p_memsz.to_le_bytes());
    buf.extend_from_slice(&p_align.to_le_bytes());
}
