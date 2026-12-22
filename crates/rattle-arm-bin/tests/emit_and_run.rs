use rattle_arm_bin::{emit_executable, BinaryImage, EmitError, LayoutPlan, TargetOs};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct BinTempDir(PathBuf);

impl BinTempDir {
    fn create(name: &str) -> Self {
        let pid = std::process::id();
        let base = std::env::temp_dir();
        for _ in 0..1024 {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("rattle-arm-bin-{name}-{pid}-{id}"));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create temp dir {}: {e}", dir.display()),
            }
        }
        panic!("failed to allocate unique temp dir for rattle-arm-bin test");
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for BinTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn push_insn(code: &mut Vec<u8>, insn: u32) {
    code.extend_from_slice(&insn.to_le_bytes());
}

/// `movz x<rd>, #imm16, lsl #(shift16 * 16)`
fn movz(rd: u32, imm16: u16, shift16: u32) -> u32 {
    0xd280_0000 | ((shift16 & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31)
}

/// `adrp x<rd>, <page_of(target_va) - page_of(pc_va)>`
fn adrp(rd: u32, pc_va: u64, target_va: u64) -> u32 {
    let pc_page = (pc_va & !0xfff) as i64;
    let target_page = (target_va & !0xfff) as i64;
    let page_delta = (target_page - pc_page) >> 12;
    assert!(
        (-(1 << 20)..(1 << 20)).contains(&page_delta),
        "adrp page delta out of range: {page_delta}"
    );
    let immlo = (page_delta & 0x3) as u32;
    let immhi = ((page_delta >> 2) & 0x7_ffff) as u32;
    0x9000_0000 | (immlo << 29) | (immhi << 5) | (rd & 31)
}

/// `add x<rd>, x<rn>, #imm12`
fn add_x_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
    assert!(imm12 < 4096);
    0x9100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31)
}

/// `add w<rd>, w<rn>, #imm12`
fn add_w_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
    assert!(imm12 < 4096);
    0x1100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31)
}

/// `add w<rd>, w<rn>, w<rm>`
fn add_w_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x0b00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

/// `ldrb w<rt>, [x<rn>, #imm12]`
fn ldrb_imm(rt: u32, rn: u32, imm12: u32) -> u32 {
    assert!(imm12 < 4096);
    0x3940_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31)
}

/// `strb w<rt>, [x<rn>, #imm12]`
fn strb_imm(rt: u32, rn: u32, imm12: u32) -> u32 {
    assert!(imm12 < 4096);
    0x3900_0000 | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rt & 31)
}

/// `svc #imm16`
fn svc(imm16: u16) -> u32 {
    0xd400_0001 | ((imm16 as u32) << 5)
}

/// `brk #0`
fn brk0() -> u32 {
    0xd420_0000
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn write_executable(path: &PathBuf, bytes: &[u8]) {
    use std::os::unix::fs::PermissionsExt;
    fs::write(path, bytes).expect("write binary");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn darwin_run_hello_and_exit_code() {
    let msg = b"hello from arm64\n";
    let code_len = 9 * 4; // 9 AArch64 instructions
    let plan = LayoutPlan::compute(TargetOs::DarwinArm64, code_len, msg.len(), 0, 0).unwrap();

    let mut code = Vec::with_capacity(code_len);
    // write(1, rodata, msg.len())
    push_insn(&mut code, movz(0, 1, 0)); // x0 = 1 (stdout)
    let adrp_pc = plan.code_vmaddr + code.len() as u64;
    push_insn(&mut code, adrp(1, adrp_pc, plan.rodata_vmaddr)); // x1 = page(rodata)
    push_insn(
        &mut code,
        add_x_imm(1, 1, (plan.rodata_vmaddr & 0xfff) as u32),
    ); // x1 += page_off(rodata)
    push_insn(&mut code, movz(2, msg.len() as u16, 0)); // x2 = 17
    push_insn(&mut code, movz(16, 4, 0)); // x16 = 4 (BSD SYS_write)
    push_insn(&mut code, svc(0x80)); // svc #0x80

    // exit(42)
    push_insn(&mut code, movz(0, 42, 0)); // x0 = 42
    push_insn(&mut code, movz(16, 1, 0)); // x16 = 1 (BSD SYS_exit)
    push_insn(&mut code, svc(0x80)); // svc #0x80
    assert_eq!(code.len(), code_len);

    let image = BinaryImage {
        code,
        rodata: msg.to_vec(),
        data: Vec::new(),
        bss_size: 0,
        entry_offset: 0,
    };

    let bytes = emit_executable(TargetOs::DarwinArm64, &image).expect("emit Mach-O");
    let dir = BinTempDir::create("hello");
    let path = dir.path().join("hello");
    write_executable(&path, &bytes);

    // Run emitted Mach-O binary directly (no external codesign!).
    let output = Command::new(&path)
        .output()
        .expect("execute emitted Mach-O binary");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "hello from arm64\n"
    );
    assert_eq!(output.status.code(), Some(42));

    // Verify otool -hv and codesign -v accept our binary cleanly.
    let otool = Command::new("otool")
        .args(["-hv"])
        .arg(&path)
        .output()
        .expect("run otool -hv");
    assert!(
        otool.status.success(),
        "otool -hv failed: {}",
        String::from_utf8_lossy(&otool.stderr)
    );
    let otool_stdout = String::from_utf8_lossy(&otool.stdout);
    assert!(
        otool_stdout.contains("ARM64"),
        "otool output: {otool_stdout}"
    );
    assert!(
        otool_stdout.contains("EXECUTE"),
        "otool output: {otool_stdout}"
    );
    assert!(otool_stdout.contains("PIE"), "otool output: {otool_stdout}");

    let codesign = Command::new("codesign")
        .args(["-v", "--strict"])
        .arg(&path)
        .output()
        .expect("run codesign -v");
    assert!(
        codesign.status.success(),
        "codesign -v failed: {}",
        String::from_utf8_lossy(&codesign.stderr)
    );
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn darwin_run_data_and_bss_read_write() {
    // Initialized __data starts with 'A' (65); __bss is 64 zero-initialized bytes.
    let data = vec![b'A'];
    let bss_size = 64usize;
    let code_len = 23 * 4;
    let plan =
        LayoutPlan::compute(TargetOs::DarwinArm64, code_len, 0, data.len(), bss_size).unwrap();
    assert!(plan.has_data_segment);
    assert!((plan.data_vmaddr - plan.code_vmaddr) as i64 > 0);
    assert!((plan.bss_vmaddr - plan.code_vmaddr) as i64 > 0);

    let mut code = Vec::with_capacity(code_len);

    // x9 = &data[0]
    let pc = plan.code_vmaddr + code.len() as u64;
    push_insn(&mut code, adrp(9, pc, plan.data_vmaddr));
    push_insn(
        &mut code,
        add_x_imm(9, 9, (plan.data_vmaddr & 0xfff) as u32),
    );

    // data[0] = data[0] + 1 ('A' -> 'B' = 66), then reload into w11
    push_insn(&mut code, ldrb_imm(11, 9, 0));
    push_insn(&mut code, add_w_imm(11, 11, 1));
    push_insn(&mut code, strb_imm(11, 9, 0));
    push_insn(&mut code, ldrb_imm(11, 9, 0));

    // x10 = &bss[0]
    let pc = plan.code_vmaddr + code.len() as u64;
    push_insn(&mut code, adrp(10, pc, plan.bss_vmaddr));
    push_insn(
        &mut code,
        add_x_imm(10, 10, (plan.bss_vmaddr & 0xfff) as u32),
    );

    // Verify bss[0] starts at 0: bss[0] = bss[0] + 10 -> 10, reload into w12
    push_insn(&mut code, ldrb_imm(12, 10, 0));
    push_insn(&mut code, add_w_imm(12, 12, 10));
    push_insn(&mut code, strb_imm(12, 10, 0));
    push_insn(&mut code, ldrb_imm(12, 10, 0));

    // Store "B\n" at bss[1..3] and write(1, &bss[1], 2)
    push_insn(&mut code, strb_imm(11, 10, 1));
    push_insn(&mut code, movz(13, b'\n' as u16, 0));
    push_insn(&mut code, strb_imm(13, 10, 2));

    push_insn(&mut code, movz(0, 1, 0)); // x0 = 1
    push_insn(&mut code, add_x_imm(1, 10, 1)); // x1 = &bss[1]
    push_insn(&mut code, movz(2, 2, 0)); // x2 = 2
    push_insn(&mut code, movz(16, 4, 0)); // SYS_write
    push_insn(&mut code, svc(0x80));

    // exit(w11 + w12) = exit(66 + 10 = 76)
    push_insn(&mut code, add_w_reg(0, 11, 12));
    push_insn(&mut code, movz(16, 1, 0)); // SYS_exit
    push_insn(&mut code, svc(0x80));
    assert_eq!(code.len(), code_len);

    let image = BinaryImage {
        code,
        rodata: Vec::new(),
        data,
        bss_size,
        entry_offset: 0,
    };

    let bytes = emit_executable(TargetOs::DarwinArm64, &image).expect("emit Mach-O with data+bss");
    let dir = BinTempDir::create("data_bss");
    let path = dir.path().join("data_bss");
    write_executable(&path, &bytes);

    let output = Command::new(&path)
        .output()
        .expect("execute Mach-O data+bss binary");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "B\n");
    assert_eq!(output.status.code(), Some(76));

    let codesign = Command::new("codesign")
        .args(["-v", "--strict"])
        .arg(&path)
        .output()
        .expect("run codesign -v");
    assert!(
        codesign.status.success(),
        "codesign -v failed: {}",
        String::from_utf8_lossy(&codesign.stderr)
    );
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn darwin_run_bss_only_and_nonzero_entry_offset() {
    let bss_size = 32usize;
    let code_len = 9 * 4;
    let plan = LayoutPlan::compute(TargetOs::DarwinArm64, code_len, 0, 0, bss_size).unwrap();

    let mut code = Vec::with_capacity(code_len);
    // Offset 0: trap if entry_offset is ignored.
    push_insn(&mut code, brk0());

    // Offset 4 (actual entry): read bss[0] (must be 0), add 23, store, reload, exit(23).
    let pc = plan.code_vmaddr + code.len() as u64;
    push_insn(&mut code, adrp(9, pc, plan.bss_vmaddr));
    push_insn(&mut code, add_x_imm(9, 9, (plan.bss_vmaddr & 0xfff) as u32));
    push_insn(&mut code, ldrb_imm(0, 9, 0));
    push_insn(&mut code, add_w_imm(0, 0, 23));
    push_insn(&mut code, strb_imm(0, 9, 0));
    push_insn(&mut code, ldrb_imm(0, 9, 0));
    push_insn(&mut code, movz(16, 1, 0));
    push_insn(&mut code, svc(0x80));
    assert_eq!(code.len(), code_len);

    let image = BinaryImage {
        code,
        rodata: Vec::new(),
        data: Vec::new(),
        bss_size,
        entry_offset: 4,
    };

    let bytes = emit_executable(TargetOs::DarwinArm64, &image).expect("emit BSS-only Mach-O");
    let dir = BinTempDir::create("bss_only");
    let path = dir.path().join("bss_only");
    write_executable(&path, &bytes);

    let output = Command::new(&path)
        .output()
        .expect("execute BSS-only Mach-O");
    assert_eq!(output.status.code(), Some(23));
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn darwin_large_image_multi_page_signature() {
    // > 20 KiB of rodata so __TEXT spans multiple 16 KiB Mach-O pages and
    // CodeDirectory hashes > 5 separate 4 KiB code slots.
    let mut rodata = vec![b'X'; 20_000];
    let tail = b"tail-ok\n";
    let tail_offset = rodata.len();
    rodata.extend_from_slice(tail);

    let code_len = 9 * 4;
    let plan = LayoutPlan::compute(TargetOs::DarwinArm64, code_len, rodata.len(), 0, 0).unwrap();
    let tail_va = plan.rodata_vmaddr + tail_offset as u64;

    let mut code = Vec::with_capacity(code_len);
    push_insn(&mut code, movz(0, 1, 0));
    let pc = plan.code_vmaddr + code.len() as u64;
    push_insn(&mut code, adrp(1, pc, tail_va));
    push_insn(&mut code, add_x_imm(1, 1, (tail_va & 0xfff) as u32));
    push_insn(&mut code, movz(2, tail.len() as u16, 0));
    push_insn(&mut code, movz(16, 4, 0));
    push_insn(&mut code, svc(0x80));
    push_insn(&mut code, movz(0, 7, 0));
    push_insn(&mut code, movz(16, 1, 0));
    push_insn(&mut code, svc(0x80));
    assert_eq!(code.len(), code_len);

    let image = BinaryImage {
        code,
        rodata,
        data: Vec::new(),
        bss_size: 0,
        entry_offset: 0,
    };

    let bytes = emit_executable(TargetOs::DarwinArm64, &image).expect("emit multi-page Mach-O");
    let dir = BinTempDir::create("multi_page");
    let path = dir.path().join("multi_page");
    write_executable(&path, &bytes);

    let output = Command::new(&path)
        .output()
        .expect("execute multi-page Mach-O");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "tail-ok\n");
    assert_eq!(output.status.code(), Some(7));

    let codesign = Command::new("codesign")
        .args(["-v", "--strict"])
        .arg(&path)
        .output()
        .expect("run codesign -v");
    assert!(
        codesign.status.success(),
        "codesign -v failed: {}",
        String::from_utf8_lossy(&codesign.stderr)
    );
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap())
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

#[test]
fn elf_structure_segments_and_offsets() {
    let code = vec![0x1f, 0x20, 0x03, 0xd5, 0x01, 0x00, 0x00, 0xd4]; // nop; svc #0
    let rodata = b"hello linux\n".to_vec();
    let data = vec![0xde, 0xad, 0xbe, 0xef];
    let bss_size = 128;

    let plan = LayoutPlan::compute(
        TargetOs::LinuxArm64,
        code.len(),
        rodata.len(),
        data.len(),
        bss_size,
    )
    .unwrap();

    let image = BinaryImage {
        code: code.clone(),
        rodata: rodata.clone(),
        data: data.clone(),
        bss_size,
        entry_offset: 4,
    };

    let bytes = emit_executable(TargetOs::LinuxArm64, &image).expect("emit ELF64");

    // Verify ELF64 header
    assert_eq!(&bytes[0..4], b"\x7fELF");
    assert_eq!(bytes[4], 2); // ELFCLASS64
    assert_eq!(bytes[5], 1); // ELFDATA2LSB
    assert_eq!(bytes[6], 1); // EV_CURRENT
    assert_eq!(read_u16_le(&bytes, 16), 2); // ET_EXEC
    assert_eq!(read_u16_le(&bytes, 18), 183); // EM_AARCH64
    assert_eq!(read_u32_le(&bytes, 20), 1); // EV_CURRENT
    assert_eq!(read_u64_le(&bytes, 24), plan.entry_vmaddr(4).unwrap());
    assert_eq!(read_u64_le(&bytes, 32), 64); // e_phoff
    assert_eq!(read_u16_le(&bytes, 52), 64); // e_ehsize
    assert_eq!(read_u16_le(&bytes, 54), 56); // e_phentsize
    assert_eq!(read_u16_le(&bytes, 56), 2); // e_phnum

    // Program header 0: RX PT_LOAD
    let ph0 = 64;
    assert_eq!(read_u32_le(&bytes, ph0), 1); // PT_LOAD
    assert_eq!(read_u32_le(&bytes, ph0 + 4), 5); // PF_R | PF_X
    assert_eq!(read_u64_le(&bytes, ph0 + 8), 0); // p_offset
    assert_eq!(
        read_u64_le(&bytes, ph0 + 16),
        TargetOs::LinuxArm64.text_vmaddr()
    );
    let rx_filesz = read_u64_le(&bytes, ph0 + 32);
    let rx_memsz = read_u64_le(&bytes, ph0 + 40);
    assert_eq!(rx_filesz, plan.rodata_file_offset + rodata.len() as u64);
    assert_eq!(rx_memsz, rx_filesz);
    assert_eq!(read_u64_le(&bytes, ph0 + 48), 0x10000); // 64 KiB alignment

    // Program header 1: RW PT_LOAD
    let ph1 = 64 + 56;
    assert_eq!(read_u32_le(&bytes, ph1), 1); // PT_LOAD
    assert_eq!(read_u32_le(&bytes, ph1 + 4), 6); // PF_R | PF_W
    let rw_off = read_u64_le(&bytes, ph1 + 8);
    let rw_va = read_u64_le(&bytes, ph1 + 16);
    let rw_filesz = read_u64_le(&bytes, ph1 + 32);
    let rw_memsz = read_u64_le(&bytes, ph1 + 40);
    let rw_align = read_u64_le(&bytes, ph1 + 48);
    assert_eq!(rw_align, 0x10000);
    assert_eq!(rw_off % rw_align, rw_va % rw_align);
    assert_eq!(rw_off, plan.data_file_offset);
    assert_eq!(rw_va, plan.data_vmaddr);
    assert_eq!(rw_filesz, data.len() as u64);
    assert_eq!(
        rw_memsz,
        (plan.bss_vmaddr - plan.data_vmaddr) + bss_size as u64
    );

    // Verify exact payloads at planned offsets
    assert_eq!(
        &bytes[plan.code_file_offset as usize..plan.code_file_offset as usize + code.len()],
        code.as_slice()
    );
    assert_eq!(
        &bytes[plan.rodata_file_offset as usize..plan.rodata_file_offset as usize + rodata.len()],
        rodata.as_slice()
    );
    assert_eq!(
        &bytes[plan.data_file_offset as usize..plan.data_file_offset as usize + data.len()],
        data.as_slice()
    );

    // Check with `file` utility if present on host.
    let dir = BinTempDir::create("linux_elf");
    let path = dir.path().join("linux_elf");
    fs::write(&path, &bytes).expect("write ELF64");
    if let Ok(out) = Command::new("file").arg(&path).output() {
        assert!(out.status.success());
        let desc = String::from_utf8_lossy(&out.stdout);
        assert!(desc.contains("ELF 64-bit LSB executable"), "file: {desc}");
        assert!(desc.contains("ARM aarch64"), "file: {desc}");
        assert!(desc.contains("statically linked"), "file: {desc}");
    }
}

#[test]
fn elf_code_only_has_single_load_segment() {
    let image = BinaryImage::from_code(vec![0x1f, 0x20, 0x03, 0xd5]);
    let bytes = emit_executable(TargetOs::LinuxArm64, &image).expect("emit code-only ELF64");
    assert_eq!(read_u16_le(&bytes, 56), 1); // e_phnum == 1
    let plan = image.layout(TargetOs::LinuxArm64).unwrap();
    assert!(!plan.has_data_segment);
    assert_eq!(plan.data_vmaddr, 0);
    assert_eq!(plan.bss_vmaddr, 0);
}

#[test]
fn elf_bss_only_segment() {
    let image = BinaryImage {
        code: vec![0x1f, 0x20, 0x03, 0xd5],
        rodata: Vec::new(),
        data: Vec::new(),
        bss_size: 64,
        entry_offset: 0,
    };
    let plan = image.layout(TargetOs::LinuxArm64).unwrap();
    let bytes = emit_executable(TargetOs::LinuxArm64, &image).expect("emit BSS-only ELF64");
    assert_eq!(read_u16_le(&bytes, 56), 2); // e_phnum == 2

    let ph1 = 64 + 56;
    let rw_off = read_u64_le(&bytes, ph1 + 8);
    let rw_va = read_u64_le(&bytes, ph1 + 16);
    let rw_filesz = read_u64_le(&bytes, ph1 + 32);
    let rw_memsz = read_u64_le(&bytes, ph1 + 40);
    let rw_align = read_u64_le(&bytes, ph1 + 48);
    assert_eq!(rw_align, 0x10000);
    assert_eq!(rw_off % rw_align, rw_va % rw_align);
    assert_eq!(rw_va, plan.data_vmaddr);
    assert_eq!(rw_va, plan.bss_vmaddr);
    assert_eq!(rw_filesz, 0);
    assert_eq!(rw_memsz, 64);
}

#[test]
fn validation_rejects_invalid_images() {
    let empty = BinaryImage::from_code(Vec::new());
    assert_eq!(
        emit_executable(TargetOs::DarwinArm64, &empty),
        Err(EmitError::EmptyCode)
    );
    assert_eq!(
        emit_executable(TargetOs::LinuxArm64, &empty),
        Err(EmitError::EmptyCode)
    );

    let unaligned = BinaryImage::from_code(vec![0u8; 6]);
    assert_eq!(
        emit_executable(TargetOs::DarwinArm64, &unaligned),
        Err(EmitError::UnalignedCode { len: 6 })
    );

    let bad_entry_oob = BinaryImage {
        code: vec![0u8; 8],
        rodata: Vec::new(),
        data: Vec::new(),
        bss_size: 0,
        entry_offset: 8,
    };
    assert_eq!(
        emit_executable(TargetOs::LinuxArm64, &bad_entry_oob),
        Err(EmitError::InvalidEntryOffset {
            entry_offset: 8,
            code_len: 8,
        })
    );

    let bad_entry_unaligned = BinaryImage {
        code: vec![0u8; 8],
        rodata: Vec::new(),
        data: Vec::new(),
        bss_size: 0,
        entry_offset: 2,
    };
    assert_eq!(
        emit_executable(TargetOs::DarwinArm64, &bad_entry_unaligned),
        Err(EmitError::InvalidEntryOffset {
            entry_offset: 2,
            code_len: 8,
        })
    );
}
