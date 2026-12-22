use std::collections::HashMap;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use std::process::Command;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use std::sync::atomic::{AtomicU64, Ordering};

use rattle_arm_isa::{
    encode, patch_add_imm12, patch_adr21, patch_adrp21, patch_branch26, patch_cond_branch19,
    patch_tbz14, AsmError, Assembler, Cond, EncodeError, ExtendKind, FpWidth, Inst, MemOp, Reg,
    RelocKind, ShiftKind, VReg, Width,
};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use rattle_arm_isa::{BarrierKind, LogicalOp, PairMode, RegOffsetExtend};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
static COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
struct OracleTempDir(std::path::PathBuf);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl OracleTempDir {
    fn create() -> Self {
        use std::os::unix::fs::DirBuilderExt;
        let pid = std::process::id();
        let base = std::env::temp_dir();
        for _ in 0..1024 {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("rattle-arm-isa-oracle-{pid}-{id}"));
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            match builder.create(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create temp dir {}: {e}", dir.display()),
            }
        }
        panic!("failed to allocate unique temp dir for oracle_as");
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for OracleTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Assemble `asm_src` with the host's `/usr/bin/as -arch arm64` and extract
/// the raw 32-bit little-endian instruction words from `__TEXT,__text` via
/// `/usr/bin/otool -t`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn assemble_with_system_as(asm_src: &str) -> Vec<u32> {
    let dir = OracleTempDir::create();

    let s_path = dir.path().join("test.s");
    let o_path = dir.path().join("test.o");
    std::fs::write(&s_path, asm_src).expect("write asm");

    let status = Command::new("/usr/bin/as")
        .args(["-arch", "arm64", "-o"])
        .arg(&o_path)
        .arg(&s_path)
        .output()
        .expect("invoke /usr/bin/as");
    if !status.status.success() {
        panic!(
            "/usr/bin/as failed:\nstdout: {}\nstderr: {}\n--- asm ---\n{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr),
            asm_src
        );
    }

    let otool = Command::new("/usr/bin/otool")
        .args(["-t"])
        .arg(&o_path)
        .output()
        .expect("invoke /usr/bin/otool");
    drop(dir);

    assert!(
        otool.status.success(),
        "otool failed: {}",
        String::from_utf8_lossy(&otool.stderr)
    );

    let stdout = String::from_utf8(otool.stdout).expect("utf8 otool output");
    let mut words = Vec::new();
    for line in stdout.lines() {
        // Lines look like: "0000000000000000 d2800000 f2a00000 ..."
        let mut toks = line.split_whitespace();
        let Some(addr) = toks.next() else {
            continue;
        };
        if addr.len() != 16 || !addr.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        for tok in toks {
            if tok.len() == 8 && tok.chars().all(|c| c.is_ascii_hexdigit()) {
                let w = u32::from_str_radix(tok, 16).expect("hex word");
                words.push(w);
            }
        }
    }
    words
}

fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty(), "code length not a multiple of 4");
    chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn assert_matches_system_as(asm: Assembler) {
    let code = asm.finish().expect("assemble");
    let asm_text = format!(".text\n{}", code.to_asm_string());
    let ours = bytes_to_words(&code.bytes);
    let expected = assemble_with_system_as(&asm_text);

    assert_eq!(
        ours.len(),
        expected.len(),
        "word count mismatch (ours={}, as={})\n--- asm ---\n{}",
        ours.len(),
        expected.len(),
        asm_text
    );

    let asm_raw = code.to_asm_string();
    let lines: Vec<&str> = asm_raw
        .lines()
        .filter(|l| !l.trim_end().ends_with(':') && !l.trim().is_empty())
        .map(str::trim)
        .collect();

    for (i, (&got, &want)) in ours.iter().zip(expected.iter()).enumerate() {
        if got != want {
            let line = lines.get(i).copied().unwrap_or("<unknown>");
            panic!(
                "encoding mismatch at instruction #{i} (`{line}`): got {got:#010x}, expected {want:#010x}\n--- asm ---\n{asm_text}"
            );
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_moves_and_immediates() {
    let mut a = Assembler::new();
    a.movz(Width::W64, Reg::X0, 0x1234, 0);
    a.movz(Width::W64, Reg::X1, 0xABCD, 1);
    a.movz(Width::W64, Reg::X2, 0x00FF, 2);
    a.movz(Width::W64, Reg::X3, 0xBEEF, 3);
    a.movz(Width::W32, Reg::X4, 0x5678, 0);
    a.movz(Width::W32, Reg::X5, 0x9ABC, 1);

    a.movn(Width::W64, Reg::X6, 0x0000, 0);
    a.movn(Width::W64, Reg::X7, 0x1234, 2);
    a.movn(Width::W32, Reg::X8, 0x4321, 1);

    a.movk(Width::W64, Reg::X0, 0x5678, 1);
    a.movk(Width::W64, Reg::X0, 0x9ABC, 2);
    a.movk(Width::W64, Reg::X0, 0xDEF0, 3);
    a.movk(Width::W32, Reg::X4, 0x1111, 1);

    a.mov(Width::W64, Reg::X9, Reg::X10);
    a.mov(Width::W32, Reg::X11, Reg::X12);
    a.mov(Width::W64, Reg::FP, Reg::SP);
    a.mov(Width::W64, Reg::SP, Reg::FP);
    a.mov(Width::W32, Reg::SP, Reg::X13);

    a.emit_imm64(Reg::X14, 0);
    a.emit_imm64(Reg::X15, u64::MAX);
    a.emit_imm64(Reg::X16, 0x1234_5678_9ABC_DEF0);
    a.emit_imm64(Reg::X17, 0xFFFF_FFFF_FFFF_1234);
    a.emit_imm64(Reg::X19, 0xFFFF_0000_FFFF_1234);
    a.emit_imm32(Reg::X20, 0);
    a.emit_imm32(Reg::X21, u32::MAX);
    a.emit_imm32(Reg::X22, 0xDEAD_BEEF);
    a.emit_imm32(Reg::X23, 0xFFFF_0042);

    assert_matches_system_as(a);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_integer_arithmetic() {
    let mut a = Assembler::new();
    for w in [Width::W32, Width::W64] {
        a.add_imm(w, Reg::X0, Reg::X1, 42, false);
        a.add_imm(w, Reg::X0, Reg::X1, 42, true);
        a.add_imm(w, Reg::SP, Reg::SP, 16, false);
        a.sub_imm(w, Reg::SP, Reg::SP, 32, false);
        a.adds_imm(w, Reg::X2, Reg::X3, 0xFFF, false);
        a.subs_imm(w, Reg::X4, Reg::SP, 16, true);

        a.add_reg(w, Reg::X5, Reg::X6, Reg::X7);
        a.sub_reg(w, Reg::X5, Reg::X6, Reg::X7);
        a.adds_shifted(w, Reg::X8, Reg::X9, Reg::X10, ShiftKind::Lsl, 3);
        a.subs_shifted(w, Reg::X11, Reg::X12, Reg::X13, ShiftKind::Lsr, 5);
        a.add_shifted(w, Reg::X14, Reg::X15, Reg::X16, ShiftKind::Asr, 7);

        for ext in [
            ExtendKind::Uxtb,
            ExtendKind::Uxth,
            ExtendKind::Uxtw,
            ExtendKind::Sxtb,
            ExtendKind::Sxth,
            ExtendKind::Sxtw,
        ] {
            a.add_ext(w, Reg::X0, Reg::SP, Reg::X1, ext, 0);
            a.sub_ext(w, Reg::SP, Reg::SP, Reg::X2, ext, 2);
            a.adds_ext(w, Reg::X3, Reg::X4, Reg::X5, ext, 4);
            a.subs_ext(w, Reg::XZR, Reg::SP, Reg::X6, ext, 1);
        }

        a.mul(w, Reg::X0, Reg::X1, Reg::X2);
        a.madd(w, Reg::X3, Reg::X4, Reg::X5, Reg::X6);
        a.msub(w, Reg::X7, Reg::X8, Reg::X9, Reg::X10);
        a.sdiv(w, Reg::X11, Reg::X12, Reg::X13);
        a.udiv(w, Reg::X14, Reg::X15, Reg::X16);
        a.neg(w, Reg::X17, Reg::X19);
        a.negs(w, Reg::X20, Reg::X21);
    }

    a.add_ext(Width::W64, Reg::X0, Reg::SP, Reg::X1, ExtendKind::Uxtx, 3);
    a.sub_ext(Width::W64, Reg::X0, Reg::SP, Reg::X1, ExtendKind::Sxtx, 2);

    a.smull(Reg::X0, Reg::X1, Reg::X2);
    a.umull(Reg::X3, Reg::X4, Reg::X5);
    a.smulh(Reg::X6, Reg::X7, Reg::X8);
    a.umulh(Reg::X9, Reg::X10, Reg::X11);

    assert_matches_system_as(a);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_logical_shifts_bitfields_unary() {
    let mut a = Assembler::new();
    for w in [Width::W32, Width::W64] {
        a.and(w, Reg::X0, Reg::X1, Reg::X2);
        a.orr(w, Reg::X3, Reg::X4, Reg::X5);
        a.eor(w, Reg::X6, Reg::X7, Reg::X8);
        a.orn(w, Reg::X9, Reg::X10, Reg::X11);
        a.bic(w, Reg::X12, Reg::X13, Reg::X14);
        a.ands(w, Reg::X15, Reg::X16, Reg::X17);
        a.logical_shifted(
            w,
            LogicalOp::Eon,
            Reg::X19,
            Reg::X20,
            Reg::X21,
            ShiftKind::Ror,
            5,
        );
        a.logical_shifted(
            w,
            LogicalOp::Bics,
            Reg::X22,
            Reg::X23,
            Reg::X24,
            ShiftKind::Asr,
            3,
        );
        a.mvn(w, Reg::X0, Reg::X1);

        a.lslv(w, Reg::X2, Reg::X3, Reg::X4);
        a.lsrv(w, Reg::X5, Reg::X6, Reg::X7);
        a.asrv(w, Reg::X8, Reg::X9, Reg::X10);
        a.rorv(w, Reg::X11, Reg::X12, Reg::X13);

        a.ubfm(w, Reg::X0, Reg::X1, 3, 15);
        a.sbfm(w, Reg::X2, Reg::X3, 4, 19);
        a.bfm(w, Reg::X4, Reg::X5, 2, 10);
        a.extr(w, Reg::X6, Reg::X7, Reg::X8, 7);

        a.lsl_imm(w, Reg::X9, Reg::X10, 5);
        a.lsr_imm(w, Reg::X11, Reg::X12, 6);
        a.asr_imm(w, Reg::X13, Reg::X14, 7);
        a.ror_imm(w, Reg::X15, Reg::X16, 8);
        a.sxtb(w, Reg::X17, Reg::X19);
        a.sxth(w, Reg::X20, Reg::X21);
        a.bfi(w, Reg::X22, Reg::X23, 4, 8);
        a.ubfx(w, Reg::X24, Reg::X25, 3, 9);
        a.sbfx(w, Reg::X26, Reg::X27, 2, 7);

        a.clz(w, Reg::X0, Reg::X1);
        a.rbit(w, Reg::X2, Reg::X3);
        a.rev(w, Reg::X4, Reg::X5);
        a.rev16(w, Reg::X6, Reg::X7);
    }

    a.sxtw(Reg::X0, Reg::X1);
    a.uxtb(Reg::X2, Reg::X3);
    a.uxth(Reg::X4, Reg::X5);
    a.rev32(Reg::X6, Reg::X7);

    assert_matches_system_as(a);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_compare_and_conditional() {
    let mut a = Assembler::new();
    for w in [Width::W32, Width::W64] {
        a.cmp_imm(w, Reg::X0, 100, false);
        a.cmp_imm(w, Reg::SP, 4, true);
        a.cmp_reg(w, Reg::X1, Reg::X2);
        a.cmn_imm(w, Reg::X3, 55, false);
        a.cmn_reg(w, Reg::X4, Reg::X5);
        a.tst(w, Reg::X6, Reg::X7);

        a.csel(w, Reg::X0, Reg::X1, Reg::X2, Cond::Eq);
        a.csinc(w, Reg::X3, Reg::X4, Reg::X5, Cond::Ne);
        a.csinv(w, Reg::X6, Reg::X7, Reg::X8, Cond::Lt);
        a.csneg(w, Reg::X9, Reg::X10, Reg::X11, Cond::Ge);
        a.cset(w, Reg::X12, Cond::Gt);
        a.cset(w, Reg::X13, Cond::Lo);
        a.cset(w, Reg::X14, Cond::Hs);
    }
    assert_matches_system_as(a);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_control_flow_and_system() {
    let mut a = Assembler::new();
    let entry = a.new_named_label("_entry");
    let loop_hdr = a.new_label();
    let done = a.new_named_label("_done");

    a.bind(entry);
    a.b(loop_hdr);
    a.bl(done);

    for cond in [
        Cond::Eq,
        Cond::Ne,
        Cond::Hs,
        Cond::Lo,
        Cond::Mi,
        Cond::Pl,
        Cond::Vs,
        Cond::Vc,
        Cond::Hi,
        Cond::Ls,
        Cond::Ge,
        Cond::Lt,
        Cond::Gt,
        Cond::Le,
        Cond::Al,
    ] {
        a.b_cond(cond, done);
    }

    a.bind(loop_hdr);
    a.cbz(Width::W64, Reg::X0, done);
    a.cbnz(Width::W32, Reg::X1, loop_hdr);
    a.tbz(Reg::X2, 5, done);
    a.tbnz(Reg::X3, 47, loop_hdr);
    a.adr(Reg::X4, done);
    a.adr(Reg::X5, entry);

    a.br(Reg::X16);
    a.blr(Reg::X17);
    a.ret(None);
    a.ret(Some(Reg::X16));
    a.nop();
    a.brk(0);
    a.brk(0xF000);
    a.svc(0x80);
    a.dmb(BarrierKind::Ish);
    a.dmb(BarrierKind::Ishst);
    a.dsb(BarrierKind::Sy);
    a.isb();

    a.bind(done);
    a.ret(None);

    assert_matches_system_as(a);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_memory_load_store() {
    let mut a = Assembler::new();
    for w in [Width::W32, Width::W64] {
        a.ldr(w, Reg::X0, Reg::X1, 0);
        a.ldr(w, Reg::X0, Reg::SP, 16);
        a.str(w, Reg::X2, Reg::SP, 32);
        a.ldrsb(w, Reg::X3, Reg::X4, 7);
        a.ldrsh(w, Reg::X5, Reg::X6, 14);
        a.ldur(w, Reg::X7, Reg::FP, -16);
        a.stur(w, Reg::X8, Reg::FP, -8);
        a.ldursb(w, Reg::X9, Reg::FP, -1);
        a.ldursh(w, Reg::X10, Reg::FP, -6);
        a.ldr_reg(w, Reg::X11, Reg::X12, Reg::X13);
        a.str_reg(w, Reg::X14, Reg::X15, Reg::X16);

        a.stp(w, PairMode::SignedOffset, Reg::X0, Reg::X1, Reg::SP, 0);
        a.stp(w, PairMode::SignedOffset, Reg::X2, Reg::X3, Reg::SP, 16);
        a.stp(w, PairMode::PreIndex, Reg::FP, Reg::LR, Reg::SP, -16);
        a.ldp(w, PairMode::PostIndex, Reg::FP, Reg::LR, Reg::SP, 16);

        a.ldxr(w, Reg::X0, Reg::X1);
        a.ldaxr(w, Reg::X2, Reg::X3);
        a.stxr(w, Reg::X4, Reg::X5, Reg::X6);
        a.stlxr(w, Reg::X7, Reg::X8, Reg::X9);
    }

    a.ldrb(Reg::X0, Reg::X1, 5);
    a.strb(Reg::X2, Reg::X3, 9);
    a.ldrh(Reg::X4, Reg::X5, 10);
    a.strh(Reg::X6, Reg::X7, 12);
    a.ldrsw(Reg::X8, Reg::X9, 24);

    a.ldurb(Reg::X0, Reg::FP, -3);
    a.sturb(Reg::X1, Reg::FP, -4);
    a.ldurh(Reg::X2, Reg::FP, -6);
    a.sturh(Reg::X3, Reg::FP, -8);
    a.ldursw(Reg::X4, Reg::FP, -12);

    a.mem_reg_offset(
        MemOp::Ldr(Width::W64),
        Reg::X0,
        Reg::X1,
        Reg::X2,
        RegOffsetExtend::Lsl,
        true,
    );
    a.mem_reg_offset(
        MemOp::Str(Width::W32),
        Reg::X3,
        Reg::X4,
        Reg::X5,
        RegOffsetExtend::Uxtw,
        true,
    );
    a.mem_reg_offset(
        MemOp::Ldrh,
        Reg::X6,
        Reg::X7,
        Reg::X8,
        RegOffsetExtend::Sxtw,
        true,
    );
    a.mem_reg_offset(
        MemOp::Ldrsw,
        Reg::X9,
        Reg::X10,
        Reg::X11,
        RegOffsetExtend::Sxtx,
        false,
    );

    assert_matches_system_as(a);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn oracle_floating_point() {
    let mut a = Assembler::new();
    for w in [FpWidth::F32, FpWidth::F64] {
        a.fadd(w, VReg::V0, VReg::V1, VReg::V2);
        a.fsub(w, VReg::V3, VReg::V4, VReg::V5);
        a.fmul(w, VReg::V6, VReg::V7, VReg::V8);
        a.fdiv(w, VReg::V9, VReg::V10, VReg::V11);
        a.fmadd(w, VReg::V12, VReg::V13, VReg::V14, VReg::V15);
        a.fmin(w, VReg::V16, VReg::V17, VReg::V18);
        a.fmax(w, VReg::V19, VReg::V20, VReg::V21);
        a.fminnm(w, VReg::V22, VReg::V23, VReg::V24);
        a.fmaxnm(w, VReg::V25, VReg::V26, VReg::V27);

        a.fmov(w, VReg::V0, VReg::V1);
        a.fabs(w, VReg::V2, VReg::V3);
        a.fneg(w, VReg::V4, VReg::V5);
        a.fsqrt(w, VReg::V6, VReg::V7);
        a.frintn(w, VReg::V8, VReg::V9);
        a.frintz(w, VReg::V10, VReg::V11);
        a.frintp(w, VReg::V12, VReg::V13);
        a.frintm(w, VReg::V14, VReg::V15);
        a.frinta(w, VReg::V16, VReg::V17);

        a.fcmp(w, VReg::V0, VReg::V1);
        a.fcmp_zero(w, VReg::V2);
        a.fcsel(w, VReg::V3, VReg::V4, VReg::V5, Cond::Gt);

        a.fmov_gp_to_fp(w, VReg::V6, Reg::X7);
        a.fmov_fp_to_gp(w, Reg::X8, VReg::V9);

        for iw in [Width::W32, Width::W64] {
            a.scvtf(w, iw, VReg::V0, Reg::X1);
            a.ucvtf(w, iw, VReg::V2, Reg::X3);
            a.fcvtzs(iw, w, Reg::X4, VReg::V5);
            a.fcvtzu(iw, w, Reg::X6, VReg::V7);
        }

        a.ldr_fp(w, VReg::V0, Reg::SP, 0);
        a.str_fp(w, VReg::V1, Reg::SP, 16);
        a.ldur_fp(w, VReg::V2, Reg::FP, -16);
        a.stur_fp(w, VReg::V3, Reg::FP, -8);
        a.mem_fp_reg_offset(
            w,
            true,
            VReg::V4,
            Reg::X5,
            Reg::X6,
            RegOffsetExtend::Lsl,
            true,
        );
        a.mem_fp_reg_offset(
            w,
            false,
            VReg::V7,
            Reg::X8,
            Reg::X9,
            RegOffsetExtend::Sxtw,
            false,
        );

        a.stp_fp(w, PairMode::PreIndex, VReg::V8, VReg::V9, Reg::SP, -16);
        a.ldp_fp(w, PairMode::PostIndex, VReg::V8, VReg::V9, Reg::SP, 16);
    }

    a.fcvt(FpWidth::F64, FpWidth::F32, VReg::V0, VReg::V1);
    a.fcvt(FpWidth::F32, FpWidth::F64, VReg::V2, VReg::V3);

    assert_matches_system_as(a);
}

#[test]
fn test_emit_imm64_and_imm32_semantics() {
    fn eval_mov_seq(words: &[u32]) -> u64 {
        let mut acc: u64 = 0xCAFE_BABE_DEAD_BEEF;
        for &w in words {
            let sf = (w >> 31) & 1;
            let opc = (w >> 29) & 3;
            let hw = ((w >> 21) & 3) * 16;
            let imm16 = ((w >> 5) & 0xFFFF) as u64;
            match opc {
                0b10 => acc = imm16 << hw, // movz
                0b00 => {
                    // movn
                    acc = !(imm16 << hw);
                    if sf == 0 {
                        acc &= 0xFFFF_FFFF;
                    }
                }
                0b11 => {
                    // movk
                    acc = (acc & !(0xFFFFu64 << hw)) | (imm16 << hw);
                    if sf == 0 {
                        acc &= 0xFFFF_FFFF;
                    }
                }
                _ => panic!("unexpected opcode in emit_imm sequence: {w:#010x}"),
            }
        }
        acc
    }

    let cases64 = [
        0u64,
        1,
        0xFFFF,
        0x1_0000,
        u64::MAX,
        !0x1234u64,
        0xFFFF_FFFF_0000_0000,
        0x0000_FFFF_0000_FFFF,
        0xFFFF_0000_FFFF_FFFF,
        0x1234_5678_9ABC_DEF0,
        0x8000_0000_0000_0000,
    ];
    for &val in &cases64 {
        let mut a = Assembler::new();
        a.emit_imm64(Reg::X0, val);
        let code = a.finish().unwrap();
        let words = bytes_to_words(&code.bytes);
        assert!(words.len() <= 4);
        assert_eq!(eval_mov_seq(&words), val, "imm64 failed for {val:#018x}");
    }

    let cases32 = [
        0u32,
        1,
        0xFFFF,
        0x1_0000,
        u32::MAX,
        0xFFFF_1234,
        0x1234_FFFF,
        0xDEAD_BEEF,
    ];
    for &val in &cases32 {
        let mut a = Assembler::new();
        a.emit_imm32(Reg::X0, val);
        let code = a.finish().unwrap();
        let words = bytes_to_words(&code.bytes);
        assert!(words.len() <= 2);
        assert_eq!(
            eval_mov_seq(&words),
            val as u64,
            "imm32 failed for {val:#010x}"
        );
    }
}

#[test]
fn test_relocs_and_adrp_patching() {
    let mut a = Assembler::new();
    let main_lbl = a.new_named_label("_main");
    a.bind(main_lbl);
    a.adrp_sym(Reg::X0, "_msg");
    a.add_sym_lo12(Reg::X0, Reg::X0, "_msg");
    a.bl_sym("_puts");
    a.ret(None);

    let mut code = a.finish().unwrap();
    assert_eq!(code.labels.get("_main"), Some(&0));
    assert_eq!(code.relocs.len(), 3);
    assert_eq!(code.relocs[0].kind, RelocKind::AdrpPage21);
    assert_eq!(code.relocs[0].offset, 0);
    assert_eq!(code.relocs[0].target, "_msg");
    assert_eq!(code.relocs[1].kind, RelocKind::AddLo12);
    assert_eq!(code.relocs[1].offset, 4);
    assert_eq!(code.relocs[2].kind, RelocKind::Branch26);
    assert_eq!(code.relocs[2].offset, 8);

    // Patch adrp + add for target at page +3, offset 0x128 from pc=0x100004000.
    let pc: u64 = 0x1_0000_4000;
    let target: u64 = 0x1_0000_7128;
    let page_delta = ((target & !0xFFF) as i64 - (pc & !0xFFF) as i64) >> 12;
    let w0 = u32::from_le_bytes(code.bytes[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(code.bytes[4..8].try_into().unwrap());
    let p0 = patch_adrp21(w0, page_delta).unwrap();
    let p1 = patch_add_imm12(w1, (target & 0xFFF) as u16).unwrap();
    code.bytes[0..4].copy_from_slice(&p0.to_le_bytes());
    code.bytes[4..8].copy_from_slice(&p1.to_le_bytes());

    assert_eq!(
        p0,
        encode(&Inst::Adrp {
            rd: Reg::X0,
            page_offset: 3
        })
        .unwrap()
    );
    assert_eq!(
        p1,
        encode(&Inst::AddSubImm {
            w: Width::W64,
            sub: false,
            set_flags: false,
            rd: Reg::X0,
            rn: Reg::X0,
            imm12: 0x128,
            shift12: false,
        })
        .unwrap()
    );

    let asm_str = code.to_asm_string();
    assert!(asm_str.contains("adrp x0, _msg@PAGE"));
    assert!(asm_str.contains("add x0, x0, _msg@PAGEOFF"));
    assert!(asm_str.contains("bl _puts"));
}

#[test]
fn test_encode_and_assembler_errors() {
    // SP in GP-only position
    assert!(matches!(
        encode(&Inst::Madd {
            w: Width::W64,
            rd: Reg::SP,
            rn: Reg::X0,
            rm: Reg::X1,
            ra: Reg::XZR
        }),
        Err(EncodeError::InvalidRegister { role: "rd", .. })
    ));
    // XZR as base address
    assert!(matches!(
        encode(&Inst::MemUnsigned {
            op: MemOp::Ldr(Width::W64),
            rt: Reg::X0,
            rn: Reg::XZR,
            offset: 0
        }),
        Err(EncodeError::InvalidRegister { role: "rn", .. })
    ));
    // Unaligned scaled load offset
    assert!(matches!(
        encode(&Inst::MemUnsigned {
            op: MemOp::Ldr(Width::W64),
            rt: Reg::X0,
            rn: Reg::SP,
            offset: 4
        }),
        Err(EncodeError::UnalignedOffset { align: 8, .. })
    ));
    // Invalid ROR in ADD shifted
    assert!(matches!(
        encode(&Inst::AddSubShifted {
            w: Width::W64,
            sub: false,
            set_flags: false,
            rd: Reg::X0,
            rn: Reg::X1,
            rm: Reg::X2,
            shift: ShiftKind::Ror,
            amount: 1,
        }),
        Err(EncodeError::InvalidShift { .. })
    ));
    // rev32 on W32
    assert!(matches!(
        encode(&Inst::UnaryInt {
            w: Width::W32,
            op: rattle_arm_isa::UnaryIntOp::Rev32,
            rd: Reg::X0,
            rn: Reg::X1,
        }),
        Err(EncodeError::InvalidOperand(_))
    ));
    // fcvt same width
    assert!(matches!(
        encode(&Inst::Fcvt {
            dst: FpWidth::F64,
            src: FpWidth::F64,
            rd: VReg::V0,
            rn: VReg::V1
        }),
        Err(EncodeError::InvalidOperand(_))
    ));

    // Unbound label
    let mut a = Assembler::new();
    let missing = a.new_named_label("_missing");
    a.b(missing);
    assert!(matches!(a.finish(), Err(AsmError::UnboundLabel { .. })));

    // Duplicate label bind
    let mut a = Assembler::new();
    let l = a.new_label();
    a.bind(l);
    a.bind(l);
    assert!(matches!(
        a.finish(),
        Err(AsmError::DuplicateLabelBind { .. })
    ));

    // Duplicate named label
    let mut a = Assembler::new();
    let _ = a.new_named_label("_dup");
    let _ = a.new_named_label("_dup");
    assert!(matches!(
        a.finish(),
        Err(AsmError::DuplicateLabelName { .. })
    ));

    // Ensure HashMap import is exercised via label map check
    let mut a = Assembler::new();
    let l1 = a.new_named_label("_f1");
    let l2 = a.new_named_label("_f2");
    a.bind(l1);
    a.nop();
    a.bind(l2);
    a.ret(None);
    let code = a.finish().unwrap();
    let expected: HashMap<String, usize> = [("_f1".to_string(), 0), ("_f2".to_string(), 4)]
        .into_iter()
        .collect();
    assert_eq!(code.labels, expected);
}

#[test]
fn test_validation_regressions_and_64bit_patch_range() {
    // lsl_imm out-of-range must record AsmError::Encode instead of panicking/wrapping.
    let mut a = Assembler::new();
    a.lsl_imm(Width::W32, Reg::X0, Reg::X1, 32);
    assert!(matches!(
        a.finish(),
        Err(AsmError::Encode {
            error: EncodeError::InvalidShift { .. },
            ..
        })
    ));

    let mut a = Assembler::new();
    a.lsl_imm(Width::W64, Reg::X0, Reg::X1, 64);
    assert!(matches!(
        a.finish(),
        Err(AsmError::Encode {
            error: EncodeError::InvalidShift { .. },
            ..
        })
    ));

    // bfi/ubfx/sbfx invalid width or lsb + width > bits must record AsmError::Encode.
    for case in [0u8, 1, 2] {
        let mut a = Assembler::new();
        match case {
            0 => a.bfi(Width::W32, Reg::X0, Reg::X1, 30, 4),
            1 => a.ubfx(Width::W32, Reg::X0, Reg::X1, 0, 0),
            _ => a.sbfx(Width::W64, Reg::X0, Reg::X1, 60, 8),
        }
        assert!(matches!(
            a.finish(),
            Err(AsmError::Encode {
                error: EncodeError::InvalidOperand(_),
                ..
            })
        ));
    }

    // cset(Cond::Al) must fail cleanly instead of silently yielding 0.
    let mut a = Assembler::new();
    a.cset(Width::W32, Reg::X0, Cond::Al);
    assert!(matches!(
        a.finish(),
        Err(AsmError::Encode {
            error: EncodeError::InvalidOperand(_),
            ..
        })
    ));

    // AddSubExtended with W32 + Uxtx/Sxtx must format rm as wM, not xM.
    let inst_uxtx = Inst::AddSubExtended {
        w: Width::W32,
        sub: false,
        set_flags: false,
        rd: Reg::X0,
        rn: Reg::X1,
        rm: Reg::X2,
        extend: ExtendKind::Uxtx,
        amount: 0,
    };
    assert_eq!(inst_uxtx.to_string(), "add w0, w1, w2, uxtx");
    let inst_sxtx = Inst::AddSubExtended {
        w: Width::W32,
        sub: true,
        set_flags: false,
        rd: Reg::X0,
        rn: Reg::X1,
        rm: Reg::X2,
        extend: ExtendKind::Sxtx,
        amount: 2,
    };
    assert_eq!(inst_sxtx.to_string(), "sub w0, w1, w2, sxtx #2");

    // >2 GiB deltas (which previously wrapped silently via `as i32`) must return ImmediateOutOfRange.
    let over_2gib: i64 = (1i64 << 32) + 4; // wraps to +4 if truncated to i32!
    let b_word = encode(&Inst::B { offset: 0 }).unwrap();
    assert!(matches!(
        patch_branch26(b_word, over_2gib),
        Err(EncodeError::ImmediateOutOfRange { .. })
    ));
    let bcond_word = encode(&Inst::BCond {
        cond: Cond::Eq,
        offset: 0,
    })
    .unwrap();
    assert!(matches!(
        patch_cond_branch19(bcond_word, over_2gib),
        Err(EncodeError::ImmediateOutOfRange { .. })
    ));
    let tbz_word = encode(&Inst::Tbz {
        rt: Reg::X0,
        bit: 0,
        offset: 0,
    })
    .unwrap();
    assert!(matches!(
        patch_tbz14(tbz_word, over_2gib),
        Err(EncodeError::ImmediateOutOfRange { .. })
    ));
    let adr_word = encode(&Inst::Adr {
        rd: Reg::X0,
        offset: 0,
    })
    .unwrap();
    assert!(matches!(
        patch_adr21(adr_word, over_2gib),
        Err(EncodeError::ImmediateOutOfRange { .. })
    ));
    let adrp_word = encode(&Inst::Adrp {
        rd: Reg::X0,
        page_offset: 0,
    })
    .unwrap();
    assert!(matches!(
        patch_adrp21(adrp_word, 1i64 << 32),
        Err(EncodeError::ImmediateOutOfRange { .. })
    ));

    // finish_at computes accurate local ADRP page deltas for non-4KiB-aligned bases.
    let mut a = Assembler::new();
    let target = a.new_label();
    a.adrp(Reg::X0, target);
    a.nop();
    a.bind(target);
    // Base 0x1000_0FFC: adrp is at 0x1000_0FFC (page 0x1000_0000), target at 0x1000_1004 (page 0x1000_1000) -> delta +1.
    let code = a.finish_at(0x1000_0FFC).unwrap();
    let got = u32::from_le_bytes(code.bytes[0..4].try_into().unwrap());
    let want = encode(&Inst::Adrp {
        rd: Reg::X0,
        page_offset: 1,
    })
    .unwrap();
    assert_eq!(got, want);
}
