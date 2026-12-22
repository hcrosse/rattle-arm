//! macOS ARM64 (`aarch64-apple-darwin`) Mach-O 64-bit executable emitter.
//!
//! Emits a PIE `MH_EXECUTE` binary with `__PAGEZERO`, `__TEXT`, optional `__DATA`,
//! `__LINKEDIT`, minimal dyld chained fixups / exports trie, and a built-in
//! pure-Rust ad-hoc SHA-256 `LC_CODE_SIGNATURE` so it runs directly on Apple Silicon.

use crate::codesign;
use crate::{align_up, compute_segment_layout, BinaryImage, EmitError, LayoutPlan, TargetOs};

pub const PAGE_SIZE: u64 = 0x4000; // 16 KiB
pub const TEXT_VMADDR: u64 = 0x1_0000_0000; // 4 GiB
pub const DEFAULT_IDENTIFIER: &str = "rattle-arm";

const MACH_HEADER_64_SIZE: u64 = 32;
const SEGMENT_COMMAND_64_SIZE: u64 = 72;
const SECTION_64_SIZE: u64 = 80;

const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_EXECUTE: u32 = 2;

const MH_NOUNDEFS: u32 = 0x0000_0001;
const MH_DYLDLINK: u32 = 0x0000_0004;
const MH_TWOLEVEL: u32 = 0x0000_0080;
const MH_PIE: u32 = 0x0020_0000;

const LC_SYMTAB: u32 = 0x0000_0002;
const LC_DYSYMTAB: u32 = 0x0000_000b;
const LC_LOAD_DYLIB: u32 = 0x0000_000c;
const LC_LOAD_DYLINKER: u32 = 0x0000_000e;
const LC_SEGMENT_64: u32 = 0x0000_0019;
const LC_CODE_SIGNATURE: u32 = 0x0000_001d;
const LC_BUILD_VERSION: u32 = 0x0000_0032;
const LC_MAIN: u32 = 0x8000_0028;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

const VM_PROT_NONE: u32 = 0x0;
const VM_PROT_READ: u32 = 0x1;
const VM_PROT_WRITE: u32 = 0x2;
const VM_PROT_EXECUTE: u32 = 0x4;

const S_REGULAR: u32 = 0x0;
const S_ZEROFILL: u32 = 0x1;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

const PLATFORM_MACOS: u32 = 1;
const MACOS_VERSION_11_0: u32 = 11 << 16;
const MACOS_VERSION_15_0: u32 = 15 << 16;

const DYLINKER_PATH: &[u8] = b"/usr/lib/dyld\0";
const LIBSYSTEM_PATH: &[u8] = b"/usr/lib/libSystem.B.dylib\0";

const LC_LINKEDIT_DATA_SIZE: u64 = 16;
const LC_SYMTAB_SIZE: u64 = 24;
const LC_DYSYMTAB_SIZE: u64 = 80;
const LC_BUILD_VERSION_SIZE: u64 = 24;
const LC_MAIN_SIZE: u64 = 24;

fn dylinker_cmd_size() -> u64 {
    align_up_const(12 + DYLINKER_PATH.len() as u64, 8)
}

fn dylib_cmd_size() -> u64 {
    align_up_const(24 + LIBSYSTEM_PATH.len() as u64, 8)
}

const fn align_up_const(value: u64, align: u64) -> u64 {
    (value + align - 1) & !(align - 1)
}

fn sizeofcmds(has_rodata: bool, has_data: bool, has_bss: bool) -> (u32, u64) {
    let has_data_seg = has_data || has_bss;
    let text_nsects: u64 = if has_rodata { 2 } else { 1 };
    let data_nsects: u64 = (has_data as u64) + (has_bss as u64);

    let mut ncmds: u32 = 0;
    let mut size: u64 = 0;

    // __PAGEZERO
    ncmds += 1;
    size += SEGMENT_COMMAND_64_SIZE;

    // __TEXT
    ncmds += 1;
    size += SEGMENT_COMMAND_64_SIZE + text_nsects * SECTION_64_SIZE;

    // __DATA (optional)
    if has_data_seg {
        ncmds += 1;
        size += SEGMENT_COMMAND_64_SIZE + data_nsects * SECTION_64_SIZE;
    }

    // __LINKEDIT
    ncmds += 1;
    size += SEGMENT_COMMAND_64_SIZE;

    // LC_DYLD_CHAINED_FIXUPS + LC_DYLD_EXPORTS_TRIE
    ncmds += 2;
    size += 2 * LC_LINKEDIT_DATA_SIZE;

    // LC_SYMTAB + LC_DYSYMTAB
    ncmds += 2;
    size += LC_SYMTAB_SIZE + LC_DYSYMTAB_SIZE;

    // LC_LOAD_DYLINKER
    ncmds += 1;
    size += dylinker_cmd_size();

    // LC_BUILD_VERSION
    ncmds += 1;
    size += LC_BUILD_VERSION_SIZE;

    // LC_MAIN
    ncmds += 1;
    size += LC_MAIN_SIZE;

    // LC_LOAD_DYLIB
    ncmds += 1;
    size += dylib_cmd_size();

    // LC_CODE_SIGNATURE
    ncmds += 1;
    size += LC_LINKEDIT_DATA_SIZE;

    (ncmds, size)
}

pub(crate) fn compute_layout(
    code_len: usize,
    rodata_len: usize,
    data_len: usize,
    bss_size: usize,
) -> Result<LayoutPlan, EmitError> {
    let (_, cmds_size) = sizeofcmds(rodata_len > 0, data_len > 0, bss_size > 0);
    let headers_end = MACH_HEADER_64_SIZE
        .checked_add(cmds_size)
        .ok_or(EmitError::LayoutOverflow)?;
    compute_segment_layout(
        TargetOs::DarwinArm64,
        TEXT_VMADDR,
        PAGE_SIZE,
        headers_end,
        true,
        code_len,
        rodata_len,
        data_len,
        bss_size,
    )
}

/// Emit a directly runnable, ad-hoc signed macOS ARM64 Mach-O executable
/// using [`DEFAULT_IDENTIFIER`] as the code signature identifier.
pub fn emit(image: &BinaryImage) -> Result<Vec<u8>, EmitError> {
    emit_with_identifier(image, DEFAULT_IDENTIFIER)
}

/// Emit a directly runnable, ad-hoc signed macOS ARM64 Mach-O executable
/// with a custom code signature identifier.
pub fn emit_with_identifier(image: &BinaryImage, identifier: &str) -> Result<Vec<u8>, EmitError> {
    image.validate()?;
    let plan = compute_layout(
        image.code.len(),
        image.rodata.len(),
        image.data.len(),
        image.bss_size,
    )?;

    let has_rodata = !image.rodata.is_empty();
    let has_data = !image.data.is_empty();
    let has_bss = image.bss_size > 0;
    let has_data_seg = plan.has_data_segment;

    let (ncmds, cmds_size) = sizeofcmds(has_rodata, has_data, has_bss);
    let cmds_size_u32 = to_u32(cmds_size)?;

    let text_raw_end = plan
        .rodata_file_offset
        .checked_add(image.rodata.len() as u64)
        .ok_or(EmitError::LayoutOverflow)?;
    let text_seg_size = align_up(text_raw_end, PAGE_SIZE)?;

    let (data_filesize, data_vmsize) = if has_data_seg {
        let fsize = if has_data {
            align_up(image.data.len() as u64, PAGE_SIZE)?
        } else {
            0
        };
        let mem_end = (plan.bss_vmaddr - plan.data_vmaddr)
            .checked_add(image.bss_size as u64)
            .ok_or(EmitError::LayoutOverflow)?;
        let vsize = align_up(mem_end, PAGE_SIZE)?;
        (fsize, vsize)
    } else {
        (0, 0)
    };

    let linkedit_fileoff = text_seg_size
        .checked_add(data_filesize)
        .ok_or(EmitError::LayoutOverflow)?;
    let linkedit_vmaddr = TEXT_VMADDR
        .checked_add(text_seg_size)
        .and_then(|v| v.checked_add(data_vmsize))
        .ok_or(EmitError::LayoutOverflow)?;

    // Build __LINKEDIT payloads (before code signature).
    let seg_count: u32 = if has_data_seg { 4 } else { 3 };
    let chained_fixups = build_empty_chained_fixups(seg_count);
    let exports_trie = [0u8; 8];
    let strtab = [0u8; 8];

    let fixups_off = linkedit_fileoff;
    let fixups_size = chained_fixups.len() as u64;

    let exports_off = fixups_off
        .checked_add(fixups_size)
        .ok_or(EmitError::LayoutOverflow)?;
    let exports_size = exports_trie.len() as u64;

    let symtab_off = exports_off
        .checked_add(exports_size)
        .ok_or(EmitError::LayoutOverflow)?;
    let strtab_off = symtab_off;
    let strtab_size = strtab.len() as u64;

    // Code signature must be 16-byte aligned.
    let strtab_end = strtab_off
        .checked_add(strtab_size)
        .ok_or(EmitError::LayoutOverflow)?;
    let codesig_off = align_up(strtab_end, 16)?;
    let codesig_size = codesign::signature_size(codesig_off, identifier)?;

    let total_file_size = codesig_off
        .checked_add(codesig_size)
        .ok_or(EmitError::LayoutOverflow)?;
    let total_file_size_usize =
        usize::try_from(total_file_size).map_err(|_| EmitError::LayoutOverflow)?;
    let linkedit_filesize = total_file_size
        .checked_sub(linkedit_fileoff)
        .ok_or(EmitError::LayoutOverflow)?;
    let linkedit_vmsize = align_up(linkedit_filesize, PAGE_SIZE)?;
    let _ = linkedit_vmaddr
        .checked_add(linkedit_vmsize)
        .ok_or(EmitError::LayoutOverflow)?;

    let entryoff = plan
        .code_file_offset
        .checked_add(image.entry_offset)
        .ok_or(EmitError::LayoutOverflow)?;

    let mut buf = Vec::with_capacity(total_file_size_usize);

    // --- mach_header_64 (32 bytes) ---
    buf.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
    buf.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
    buf.extend_from_slice(&CPU_SUBTYPE_ARM64_ALL.to_le_bytes());
    buf.extend_from_slice(&MH_EXECUTE.to_le_bytes());
    buf.extend_from_slice(&ncmds.to_le_bytes());
    buf.extend_from_slice(&cmds_size_u32.to_le_bytes());
    buf.extend_from_slice(&(MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
    debug_assert_eq!(buf.len() as u64, MACH_HEADER_64_SIZE);

    let cmds_start = buf.len();

    // 1. __PAGEZERO
    write_segment_64(
        &mut buf,
        b"__PAGEZERO",
        0,
        TEXT_VMADDR,
        0,
        0,
        VM_PROT_NONE,
        VM_PROT_NONE,
        0,
    );

    // 2. __TEXT
    let text_nsects: u32 = if has_rodata { 2 } else { 1 };
    write_segment_64(
        &mut buf,
        b"__TEXT",
        TEXT_VMADDR,
        text_seg_size,
        0,
        text_seg_size,
        VM_PROT_READ | VM_PROT_EXECUTE,
        VM_PROT_READ | VM_PROT_EXECUTE,
        text_nsects,
    );
    write_section_64(
        &mut buf,
        b"__text",
        b"__TEXT",
        plan.code_vmaddr,
        image.code.len() as u64,
        to_u32(plan.code_file_offset)?,
        2, // 2^2 = 4-byte alignment
        S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );
    if has_rodata {
        write_section_64(
            &mut buf,
            b"__const",
            b"__TEXT",
            plan.rodata_vmaddr,
            image.rodata.len() as u64,
            to_u32(plan.rodata_file_offset)?,
            4, // 2^4 = 16-byte alignment
            S_REGULAR,
        );
    }

    // 3. __DATA (optional)
    if has_data_seg {
        let data_nsects: u32 = (has_data as u32) + (has_bss as u32);
        write_segment_64(
            &mut buf,
            b"__DATA",
            plan.data_vmaddr,
            data_vmsize,
            plan.data_file_offset,
            data_filesize,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_PROT_READ | VM_PROT_WRITE,
            data_nsects,
        );
        if has_data {
            write_section_64(
                &mut buf,
                b"__data",
                b"__DATA",
                plan.data_vmaddr,
                image.data.len() as u64,
                to_u32(plan.data_file_offset)?,
                4, // 16-byte alignment
                S_REGULAR,
            );
        }
        if has_bss {
            write_section_64(
                &mut buf,
                b"__bss",
                b"__DATA",
                plan.bss_vmaddr,
                image.bss_size as u64,
                0, // S_ZEROFILL sections have file offset 0
                4, // 16-byte alignment
                S_ZEROFILL,
            );
        }
    }

    // 4. __LINKEDIT
    write_segment_64(
        &mut buf,
        b"__LINKEDIT",
        linkedit_vmaddr,
        linkedit_vmsize,
        linkedit_fileoff,
        linkedit_filesize,
        VM_PROT_READ,
        VM_PROT_READ,
        0,
    );

    // 5. LC_DYLD_CHAINED_FIXUPS
    write_linkedit_data_cmd(
        &mut buf,
        LC_DYLD_CHAINED_FIXUPS,
        to_u32(fixups_off)?,
        to_u32(fixups_size)?,
    );

    // 6. LC_DYLD_EXPORTS_TRIE
    write_linkedit_data_cmd(
        &mut buf,
        LC_DYLD_EXPORTS_TRIE,
        to_u32(exports_off)?,
        to_u32(exports_size)?,
    );

    // 7. LC_SYMTAB
    buf.extend_from_slice(&LC_SYMTAB.to_le_bytes());
    buf.extend_from_slice(&(LC_SYMTAB_SIZE as u32).to_le_bytes());
    buf.extend_from_slice(&to_u32(symtab_off)?.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // nsyms
    buf.extend_from_slice(&to_u32(strtab_off)?.to_le_bytes());
    buf.extend_from_slice(&to_u32(strtab_size)?.to_le_bytes());

    // 8. LC_DYSYMTAB
    buf.extend_from_slice(&LC_DYSYMTAB.to_le_bytes());
    buf.extend_from_slice(&(LC_DYSYMTAB_SIZE as u32).to_le_bytes());
    buf.extend_from_slice(&[0u8; (LC_DYSYMTAB_SIZE - 8) as usize]);

    // 9. LC_LOAD_DYLINKER
    let dylinker_size = dylinker_cmd_size();
    let dylinker_start = buf.len();
    buf.extend_from_slice(&LC_LOAD_DYLINKER.to_le_bytes());
    buf.extend_from_slice(&(dylinker_size as u32).to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // name offset
    buf.extend_from_slice(DYLINKER_PATH);
    buf.resize(dylinker_start + dylinker_size as usize, 0);

    // 10. LC_BUILD_VERSION
    buf.extend_from_slice(&LC_BUILD_VERSION.to_le_bytes());
    buf.extend_from_slice(&(LC_BUILD_VERSION_SIZE as u32).to_le_bytes());
    buf.extend_from_slice(&PLATFORM_MACOS.to_le_bytes());
    buf.extend_from_slice(&MACOS_VERSION_11_0.to_le_bytes()); // minos (macOS 11.0 for all Apple Silicon)
    buf.extend_from_slice(&MACOS_VERSION_15_0.to_le_bytes()); // sdk
    buf.extend_from_slice(&0u32.to_le_bytes()); // ntools

    // 11. LC_MAIN
    buf.extend_from_slice(&LC_MAIN.to_le_bytes());
    buf.extend_from_slice(&(LC_MAIN_SIZE as u32).to_le_bytes());
    buf.extend_from_slice(&entryoff.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // stacksize (default)

    // 12. LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib)
    let dylib_size = dylib_cmd_size();
    let dylib_start = buf.len();
    buf.extend_from_slice(&LC_LOAD_DYLIB.to_le_bytes());
    buf.extend_from_slice(&(dylib_size as u32).to_le_bytes());
    buf.extend_from_slice(&24u32.to_le_bytes()); // name offset
    buf.extend_from_slice(&2u32.to_le_bytes()); // timestamp
    buf.extend_from_slice(&0x0547_0000u32.to_le_bytes()); // current_version (1351.0.0)
    buf.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // compatibility_version (1.0.0)
    buf.extend_from_slice(LIBSYSTEM_PATH);
    buf.resize(dylib_start + dylib_size as usize, 0);

    // 13. LC_CODE_SIGNATURE
    write_linkedit_data_cmd(
        &mut buf,
        LC_CODE_SIGNATURE,
        to_u32(codesig_off)?,
        to_u32(codesig_size)?,
    );

    debug_assert_eq!((buf.len() - cmds_start) as u64, cmds_size);

    // --- __TEXT payload: code + rodata ---
    buf.resize(plan.code_file_offset as usize, 0);
    buf.extend_from_slice(&image.code);

    if has_rodata {
        buf.resize(plan.rodata_file_offset as usize, 0);
        buf.extend_from_slice(&image.rodata);
    }

    // Pad __TEXT to page boundary.
    buf.resize(text_seg_size as usize, 0);

    // --- __DATA payload (if initialized data exists) ---
    if has_data {
        debug_assert_eq!(buf.len() as u64, plan.data_file_offset);
        buf.extend_from_slice(&image.data);
        let data_end = plan
            .data_file_offset
            .checked_add(data_filesize)
            .ok_or(EmitError::LayoutOverflow)?;
        buf.resize(
            usize::try_from(data_end).map_err(|_| EmitError::LayoutOverflow)?,
            0,
        );
    }

    // --- __LINKEDIT payload (pre-signature) ---
    debug_assert_eq!(buf.len() as u64, linkedit_fileoff);
    buf.extend_from_slice(&chained_fixups);
    buf.extend_from_slice(&exports_trie);
    buf.extend_from_slice(&strtab);
    buf.resize(
        usize::try_from(codesig_off).map_err(|_| EmitError::LayoutOverflow)?,
        0,
    );

    // --- Ad-hoc SHA-256 Code Signature ---
    let signature = codesign::build_adhoc_signature(&buf, identifier, 0, text_seg_size)?;
    debug_assert_eq!(signature.len() as u64, codesig_size);
    buf.extend_from_slice(&signature);

    debug_assert_eq!(buf.len() as u64, total_file_size);
    Ok(buf)
}

fn build_empty_chained_fixups(seg_count: u32) -> Vec<u8> {
    // dyld_chained_fixups_header (28 bytes) + 4-byte pad -> starts at offset 32.
    let starts_offset: u32 = 32;
    let starts_size: u32 = 4 + 4 * seg_count;
    let imports_offset: u32 = starts_offset + starts_size;
    let symbols_offset: u32 = imports_offset;
    let total_size = align_up_const((symbols_offset + 1) as u64, 8) as usize;

    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&0u32.to_le_bytes()); // fixups_version = 0
    out.extend_from_slice(&starts_offset.to_le_bytes());
    out.extend_from_slice(&imports_offset.to_le_bytes());
    out.extend_from_slice(&symbols_offset.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // imports_count = 0
    out.extend_from_slice(&1u32.to_le_bytes()); // imports_format = DYLD_CHAINED_IMPORT
    out.extend_from_slice(&0u32.to_le_bytes()); // symbols_format = 0
    out.extend_from_slice(&0u32.to_le_bytes()); // padding to offset 32

    // dyld_chained_starts_in_image
    out.extend_from_slice(&seg_count.to_le_bytes());
    for _ in 0..seg_count {
        out.extend_from_slice(&0u32.to_le_bytes()); // seg_info_offset = 0 (none)
    }

    // Empty symbols pool + 8-byte alignment padding
    out.resize(total_size, 0);
    out
}

#[allow(clippy::too_many_arguments)]
fn write_segment_64(
    buf: &mut Vec<u8>,
    segname: &[u8],
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
) {
    let cmdsize = (SEGMENT_COMMAND_64_SIZE + (nsects as u64) * SECTION_64_SIZE) as u32;
    buf.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
    buf.extend_from_slice(&cmdsize.to_le_bytes());
    write_fixed_name(buf, segname);
    buf.extend_from_slice(&vmaddr.to_le_bytes());
    buf.extend_from_slice(&vmsize.to_le_bytes());
    buf.extend_from_slice(&fileoff.to_le_bytes());
    buf.extend_from_slice(&filesize.to_le_bytes());
    buf.extend_from_slice(&maxprot.to_le_bytes());
    buf.extend_from_slice(&initprot.to_le_bytes());
    buf.extend_from_slice(&nsects.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // flags
}

#[allow(clippy::too_many_arguments)]
fn write_section_64(
    buf: &mut Vec<u8>,
    sectname: &[u8],
    segname: &[u8],
    addr: u64,
    size: u64,
    offset: u32,
    align_log2: u32,
    flags: u32,
) {
    write_fixed_name(buf, sectname);
    write_fixed_name(buf, segname);
    buf.extend_from_slice(&addr.to_le_bytes());
    buf.extend_from_slice(&size.to_le_bytes());
    buf.extend_from_slice(&offset.to_le_bytes());
    buf.extend_from_slice(&align_log2.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reloff
    buf.extend_from_slice(&0u32.to_le_bytes()); // nreloc
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved1
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved2
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved3
}

fn write_linkedit_data_cmd(buf: &mut Vec<u8>, cmd: u32, dataoff: u32, datasize: u32) {
    buf.extend_from_slice(&cmd.to_le_bytes());
    buf.extend_from_slice(&(LC_LINKEDIT_DATA_SIZE as u32).to_le_bytes());
    buf.extend_from_slice(&dataoff.to_le_bytes());
    buf.extend_from_slice(&datasize.to_le_bytes());
}

fn write_fixed_name(buf: &mut Vec<u8>, name: &[u8]) {
    let mut fixed = [0u8; 16];
    let n = name.len().min(16);
    fixed[..n].copy_from_slice(&name[..n]);
    buf.extend_from_slice(&fixed);
}

fn to_u32(value: u64) -> Result<u32, EmitError> {
    u32::try_from(value).map_err(|_| EmitError::LayoutOverflow)
}
