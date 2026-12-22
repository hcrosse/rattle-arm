use core::fmt;

use crate::inst::{CselOp, Inst, LogicalOp, PairMode, RegOffsetExtend, UnaryIntOp};
use crate::reg::{FpWidth, Reg, ShiftKind, Width};

/// Format an `Inst` as standard AArch64 assembly syntax.
///
/// When `target_label` is `Some(name)`, branch and PC-relative instructions
/// format their target as the given symbol/label name instead of a PC-relative
/// numeric expression.
pub fn fmt_inst(
    inst: &Inst,
    target_label: Option<&str>,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match *inst {
        Inst::Movz { w, rd, imm16, hw } => fmt_mov_wide("movz", w, rd, imm16, hw, f),
        Inst::Movn { w, rd, imm16, hw } => fmt_mov_wide("movn", w, rd, imm16, hw, f),
        Inst::Movk { w, rd, imm16, hw } => fmt_mov_wide("movk", w, rd, imm16, hw, f),

        Inst::AddSubImm {
            w,
            sub,
            set_flags,
            rd,
            rn,
            imm12,
            shift12,
        } => {
            if let Some(sym) = target_label
                && !sub
                && !set_flags
                && imm12 == 0
                && !shift12
            {
                return write!(
                    f,
                    "add {}, {}, {sym}@PAGEOFF",
                    rd.fmt_width(w),
                    rn.fmt_width(w)
                );
            }
            if !sub && !set_flags && imm12 == 0 && !shift12 && (rd.is_sp() || rn.is_sp()) {
                return write!(f, "mov {}, {}", rd.fmt_width(w), rn.fmt_width(w));
            }
            if set_flags && rd.is_zr() {
                let mn = if sub { "cmp" } else { "cmn" };
                write!(f, "{mn} {}, #{imm12}", rn.fmt_width(w))?;
                if shift12 {
                    f.write_str(", lsl #12")?;
                }
                return Ok(());
            }
            let mn = match (sub, set_flags) {
                (false, false) => "add",
                (false, true) => "adds",
                (true, false) => "sub",
                (true, true) => "subs",
            };
            write!(f, "{mn} {}, {}, #{imm12}", rd.fmt_width(w), rn.fmt_width(w))?;
            if shift12 {
                f.write_str(", lsl #12")?;
            }
            Ok(())
        }

        Inst::AddSubShifted {
            w,
            sub,
            set_flags,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => {
            if set_flags && rd.is_zr() {
                let mn = if sub { "cmp" } else { "cmn" };
                write!(f, "{mn} {}, {}", rn.fmt_width(w), rm.fmt_width(w))?;
                return fmt_opt_shift(shift, amount, f);
            }
            if sub && rn.is_zr() {
                let mn = if set_flags { "negs" } else { "neg" };
                write!(f, "{mn} {}, {}", rd.fmt_width(w), rm.fmt_width(w))?;
                return fmt_opt_shift(shift, amount, f);
            }
            let mn = match (sub, set_flags) {
                (false, false) => "add",
                (false, true) => "adds",
                (true, false) => "sub",
                (true, true) => "subs",
            };
            write!(
                f,
                "{mn} {}, {}, {}",
                rd.fmt_width(w),
                rn.fmt_width(w),
                rm.fmt_width(w)
            )?;
            fmt_opt_shift(shift, amount, f)
        }

        Inst::AddSubExtended {
            w,
            sub,
            set_flags,
            rd,
            rn,
            rm,
            extend,
            amount,
        } => {
            let rm_w = if w == Width::W64 && extend.is_64bit_src() {
                Width::W64
            } else {
                Width::W32
            };
            if set_flags && rd.is_zr() {
                let mn = if sub { "cmp" } else { "cmn" };
                write!(
                    f,
                    "{mn} {}, {}, {}",
                    rn.fmt_width(w),
                    rm.fmt_width(rm_w),
                    extend.mnemonic()
                )?;
            } else {
                let mn = match (sub, set_flags) {
                    (false, false) => "add",
                    (false, true) => "adds",
                    (true, false) => "sub",
                    (true, true) => "subs",
                };
                write!(
                    f,
                    "{mn} {}, {}, {}, {}",
                    rd.fmt_width(w),
                    rn.fmt_width(w),
                    rm.fmt_width(rm_w),
                    extend.mnemonic()
                )?;
            }
            if amount != 0 {
                write!(f, " #{amount}")?;
            }
            Ok(())
        }

        Inst::Madd { w, rd, rn, rm, ra } => {
            if ra.is_zr() {
                write!(
                    f,
                    "mul {}, {}, {}",
                    rd.fmt_width(w),
                    rn.fmt_width(w),
                    rm.fmt_width(w)
                )
            } else {
                write!(
                    f,
                    "madd {}, {}, {}, {}",
                    rd.fmt_width(w),
                    rn.fmt_width(w),
                    rm.fmt_width(w),
                    ra.fmt_width(w)
                )
            }
        }
        Inst::Msub { w, rd, rn, rm, ra } => write!(
            f,
            "msub {}, {}, {}, {}",
            rd.fmt_width(w),
            rn.fmt_width(w),
            rm.fmt_width(w),
            ra.fmt_width(w)
        ),
        Inst::Smull { rd, rn, rm } => write!(
            f,
            "smull {}, {}, {}",
            rd.fmt_width(Width::W64),
            rn.fmt_width(Width::W32),
            rm.fmt_width(Width::W32)
        ),
        Inst::Umull { rd, rn, rm } => write!(
            f,
            "umull {}, {}, {}",
            rd.fmt_width(Width::W64),
            rn.fmt_width(Width::W32),
            rm.fmt_width(Width::W32)
        ),
        Inst::Smulh { rd, rn, rm } => write!(f, "smulh {rd}, {rn}, {rm}"),
        Inst::Umulh { rd, rn, rm } => write!(f, "umulh {rd}, {rn}, {rm}"),
        Inst::Sdiv { w, rd, rn, rm } => {
            write!(
                f,
                "sdiv {}, {}, {}",
                rd.fmt_width(w),
                rn.fmt_width(w),
                rm.fmt_width(w)
            )
        }
        Inst::Udiv { w, rd, rn, rm } => {
            write!(
                f,
                "udiv {}, {}, {}",
                rd.fmt_width(w),
                rn.fmt_width(w),
                rm.fmt_width(w)
            )
        }

        Inst::LogicalShifted {
            w,
            op,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => {
            if op == LogicalOp::Orr && rn.is_zr() && shift == ShiftKind::Lsl && amount == 0 {
                return write!(f, "mov {}, {}", rd.fmt_width(w), rm.fmt_width(w));
            }
            if op == LogicalOp::Orn && rn.is_zr() {
                write!(f, "mvn {}, {}", rd.fmt_width(w), rm.fmt_width(w))?;
                return fmt_opt_shift(shift, amount, f);
            }
            if op == LogicalOp::Ands && rd.is_zr() {
                write!(f, "tst {}, {}", rn.fmt_width(w), rm.fmt_width(w))?;
                return fmt_opt_shift(shift, amount, f);
            }
            write!(
                f,
                "{} {}, {}, {}",
                op.mnemonic(),
                rd.fmt_width(w),
                rn.fmt_width(w),
                rm.fmt_width(w)
            )?;
            fmt_opt_shift(shift, amount, f)
        }

        Inst::ShiftVar { w, op, rd, rn, rm } => write!(
            f,
            "{} {}, {}, {}",
            op.mnemonic(),
            rd.fmt_width(w),
            rn.fmt_width(w),
            rm.fmt_width(w)
        ),

        Inst::Bitfield {
            w,
            op,
            rd,
            rn,
            immr,
            imms,
        } => write!(
            f,
            "{} {}, {}, #{immr}, #{imms}",
            op.mnemonic(),
            rd.fmt_width(w),
            rn.fmt_width(w)
        ),

        Inst::Extr { w, rd, rn, rm, lsb } => write!(
            f,
            "extr {}, {}, {}, #{lsb}",
            rd.fmt_width(w),
            rn.fmt_width(w),
            rm.fmt_width(w)
        ),

        Inst::UnaryInt { w, op, rd, rn } => {
            let mn = match op {
                UnaryIntOp::Rbit => "rbit",
                UnaryIntOp::Rev16 => "rev16",
                UnaryIntOp::Rev32 => "rev32",
                UnaryIntOp::Rev => "rev",
                UnaryIntOp::Clz => "clz",
            };
            write!(f, "{mn} {}, {}", rd.fmt_width(w), rn.fmt_width(w))
        }

        Inst::Csel {
            w,
            op,
            rd,
            rn,
            rm,
            cond,
        } => {
            if op == CselOp::Csinc && rn.is_zr() && rm.is_zr() && cond != crate::reg::Cond::Al {
                return write!(f, "cset {}, {}", rd.fmt_width(w), cond.invert());
            }
            write!(
                f,
                "{} {}, {}, {}, {cond}",
                op.mnemonic(),
                rd.fmt_width(w),
                rn.fmt_width(w),
                rm.fmt_width(w)
            )
        }

        Inst::B { offset } => {
            f.write_str("b ")?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Bl { offset } => {
            f.write_str("bl ")?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::BCond { cond, offset } => {
            write!(f, "b.{cond} ")?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Cbz { w, rt, offset } => {
            write!(f, "cbz {}, ", rt.fmt_width(w))?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Cbnz { w, rt, offset } => {
            write!(f, "cbnz {}, ", rt.fmt_width(w))?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Tbz { rt, bit, offset } => {
            let w = if bit >= 32 { Width::W64 } else { Width::W32 };
            write!(f, "tbz {}, #{bit}, ", rt.fmt_width(w))?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Tbnz { rt, bit, offset } => {
            let w = if bit >= 32 { Width::W64 } else { Width::W32 };
            write!(f, "tbnz {}, #{bit}, ", rt.fmt_width(w))?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Br { rn } => write!(f, "br {rn}"),
        Inst::Blr { rn } => write!(f, "blr {rn}"),
        Inst::Ret { rn } => {
            if rn == Reg::LR {
                f.write_str("ret")
            } else {
                write!(f, "ret {rn}")
            }
        }

        Inst::Nop => f.write_str("nop"),
        Inst::Brk { imm16 } => write!(f, "brk #{imm16}"),
        Inst::Svc { imm16 } => write!(f, "svc #{imm16}"),
        Inst::Dmb { kind } => write!(f, "dmb {}", kind.mnemonic()),
        Inst::Dsb { kind } => write!(f, "dsb {}", kind.mnemonic()),
        Inst::Isb => f.write_str("isb"),

        Inst::Adr { rd, offset } => {
            write!(f, "adr {rd}, ")?;
            fmt_pc_target(target_label, offset, f)
        }
        Inst::Adrp { rd, page_offset } => {
            if let Some(label) = target_label {
                write!(f, "adrp {rd}, {label}@PAGE")
            } else {
                write!(f, "adrp {rd}, #{:#x}", (page_offset as i64) * 4096)
            }
        }

        Inst::MemUnsigned { op, rt, rn, offset } => {
            let mn = op.unsigned_mnemonic();
            let rt_s = rt.fmt_width(op.reg_width());
            if offset == 0 {
                write!(f, "{mn} {rt_s}, [{rn}]")
            } else {
                write!(f, "{mn} {rt_s}, [{rn}, #{offset}]")
            }
        }
        Inst::MemUnscaled { op, rt, rn, offset } => {
            let mn = op.unscaled_mnemonic();
            let rt_s = rt.fmt_width(op.reg_width());
            if offset == 0 {
                write!(f, "{mn} {rt_s}, [{rn}]")
            } else {
                write!(f, "{mn} {rt_s}, [{rn}, #{offset}]")
            }
        }
        Inst::MemRegOffset {
            op,
            rt,
            rn,
            rm,
            extend,
            scaled,
        } => {
            let mn = op.unsigned_mnemonic();
            let rt_s = rt.fmt_width(op.reg_width());
            let (_, _, scale) = op.encoding();
            fmt_reg_offset(mn, &rt_s.to_string(), rn, rm, extend, scaled, scale, f)
        }

        Inst::PairGp {
            w,
            load,
            mode,
            rt,
            rt2,
            rn,
            offset,
        } => {
            let mn = if load { "ldp" } else { "stp" };
            let r1 = rt.fmt_width(w);
            let r2 = rt2.fmt_width(w);
            fmt_pair(mn, &r1.to_string(), &r2.to_string(), rn, mode, offset, f)
        }
        Inst::PairFp {
            w,
            load,
            mode,
            rt,
            rt2,
            rn,
            offset,
        } => {
            let mn = if load { "ldp" } else { "stp" };
            let r1 = rt.fmt_width(w);
            let r2 = rt2.fmt_width(w);
            fmt_pair(mn, &r1.to_string(), &r2.to_string(), rn, mode, offset, f)
        }

        Inst::Ldxr { w, acquire, rt, rn } => {
            let mn = if acquire { "ldaxr" } else { "ldxr" };
            write!(f, "{mn} {}, [{rn}]", rt.fmt_width(w))
        }
        Inst::Stxr {
            w,
            release,
            rs,
            rt,
            rn,
        } => {
            let mn = if release { "stlxr" } else { "stxr" };
            write!(
                f,
                "{mn} {}, {}, [{rn}]",
                rs.fmt_width(Width::W32),
                rt.fmt_width(w)
            )
        }

        Inst::FpBinary { w, op, rd, rn, rm } => write!(
            f,
            "{} {}, {}, {}",
            op.mnemonic(),
            rd.fmt_width(w),
            rn.fmt_width(w),
            rm.fmt_width(w)
        ),
        Inst::Fmadd { w, rd, rn, rm, ra } => write!(
            f,
            "fmadd {}, {}, {}, {}",
            rd.fmt_width(w),
            rn.fmt_width(w),
            rm.fmt_width(w),
            ra.fmt_width(w)
        ),
        Inst::FpUnary { w, op, rd, rn } => {
            write!(
                f,
                "{} {}, {}",
                op.mnemonic(),
                rd.fmt_width(w),
                rn.fmt_width(w)
            )
        }
        Inst::Fcvt { dst, src, rd, rn } => {
            write!(f, "fcvt {}, {}", rd.fmt_width(dst), rn.fmt_width(src))
        }
        Inst::Fcmp { w, rn, rm } => write!(f, "fcmp {}, {}", rn.fmt_width(w), rm.fmt_width(w)),
        Inst::FcmpZero { w, rn } => write!(f, "fcmp {}, #0.0", rn.fmt_width(w)),
        Inst::Fcsel {
            w,
            rd,
            rn,
            rm,
            cond,
        } => write!(
            f,
            "fcsel {}, {}, {}, {cond}",
            rd.fmt_width(w),
            rn.fmt_width(w),
            rm.fmt_width(w)
        ),
        Inst::FmovGpToFp { w, rd, rn } => {
            let gp_w = match w {
                FpWidth::F32 => Width::W32,
                FpWidth::F64 => Width::W64,
            };
            write!(f, "fmov {}, {}", rd.fmt_width(w), rn.fmt_width(gp_w))
        }
        Inst::FmovFpToGp { w, rd, rn } => {
            let gp_w = match w {
                FpWidth::F32 => Width::W32,
                FpWidth::F64 => Width::W64,
            };
            write!(f, "fmov {}, {}", rd.fmt_width(gp_w), rn.fmt_width(w))
        }
        Inst::Scvtf { dst, src, rd, rn } => {
            write!(f, "scvtf {}, {}", rd.fmt_width(dst), rn.fmt_width(src))
        }
        Inst::Ucvtf { dst, src, rd, rn } => {
            write!(f, "ucvtf {}, {}", rd.fmt_width(dst), rn.fmt_width(src))
        }
        Inst::Fcvtzs { dst, src, rd, rn } => {
            write!(f, "fcvtzs {}, {}", rd.fmt_width(dst), rn.fmt_width(src))
        }
        Inst::Fcvtzu { dst, src, rd, rn } => {
            write!(f, "fcvtzu {}, {}", rd.fmt_width(dst), rn.fmt_width(src))
        }
        Inst::MemFpUnsigned {
            w,
            load,
            rt,
            rn,
            offset,
        } => {
            let mn = if load { "ldr" } else { "str" };
            let rt_s = rt.fmt_width(w);
            if offset == 0 {
                write!(f, "{mn} {rt_s}, [{rn}]")
            } else {
                write!(f, "{mn} {rt_s}, [{rn}, #{offset}]")
            }
        }
        Inst::MemFpUnscaled {
            w,
            load,
            rt,
            rn,
            offset,
        } => {
            let mn = if load { "ldur" } else { "stur" };
            let rt_s = rt.fmt_width(w);
            if offset == 0 {
                write!(f, "{mn} {rt_s}, [{rn}]")
            } else {
                write!(f, "{mn} {rt_s}, [{rn}, #{offset}]")
            }
        }
        Inst::MemFpRegOffset {
            w,
            load,
            rt,
            rn,
            rm,
            extend,
            scaled,
        } => {
            let mn = if load { "ldr" } else { "str" };
            let rt_s = rt.fmt_width(w);
            fmt_reg_offset(
                mn,
                &rt_s.to_string(),
                rn,
                rm,
                extend,
                scaled,
                w.byte_size(),
                f,
            )
        }
    }
}

fn fmt_mov_wide(
    mn: &str,
    w: Width,
    rd: Reg,
    imm16: u16,
    hw: u8,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    if hw == 0 {
        write!(f, "{mn} {}, #{imm16:#x}", rd.fmt_width(w))
    } else {
        write!(
            f,
            "{mn} {}, #{imm16:#x}, lsl #{}",
            rd.fmt_width(w),
            u32::from(hw) * 16
        )
    }
}

fn fmt_opt_shift(shift: ShiftKind, amount: u8, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if shift == ShiftKind::Lsl && amount == 0 {
        Ok(())
    } else {
        write!(f, ", {} #{amount}", shift.mnemonic())
    }
}

fn fmt_pc_target(
    target_label: Option<&str>,
    offset: i32,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    if let Some(label) = target_label {
        f.write_str(label)
    } else if offset >= 0 {
        write!(f, ". + {offset}")
    } else {
        write!(f, ". - {}", -(offset as i64))
    }
}

#[allow(clippy::too_many_arguments)]
fn fmt_reg_offset(
    mn: &str,
    rt_s: &str,
    rn: Reg,
    rm: Reg,
    extend: RegOffsetExtend,
    scaled: bool,
    scale: u32,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let shift = scale.trailing_zeros();
    match (extend, scaled) {
        (RegOffsetExtend::Lsl, false) => write!(f, "{mn} {rt_s}, [{rn}, {rm}]"),
        (RegOffsetExtend::Lsl, true) => write!(f, "{mn} {rt_s}, [{rn}, {rm}, lsl #{shift}]"),
        (RegOffsetExtend::Uxtw, false) => {
            write!(f, "{mn} {rt_s}, [{rn}, {}, uxtw]", rm.fmt_width(Width::W32))
        }
        (RegOffsetExtend::Uxtw, true) => {
            write!(
                f,
                "{mn} {rt_s}, [{rn}, {}, uxtw #{shift}]",
                rm.fmt_width(Width::W32)
            )
        }
        (RegOffsetExtend::Sxtw, false) => {
            write!(f, "{mn} {rt_s}, [{rn}, {}, sxtw]", rm.fmt_width(Width::W32))
        }
        (RegOffsetExtend::Sxtw, true) => {
            write!(
                f,
                "{mn} {rt_s}, [{rn}, {}, sxtw #{shift}]",
                rm.fmt_width(Width::W32)
            )
        }
        (RegOffsetExtend::Sxtx, false) => write!(f, "{mn} {rt_s}, [{rn}, {rm}, sxtx]"),
        (RegOffsetExtend::Sxtx, true) => write!(f, "{mn} {rt_s}, [{rn}, {rm}, sxtx #{shift}]"),
    }
}

fn fmt_pair(
    mn: &str,
    r1: &str,
    r2: &str,
    rn: Reg,
    mode: PairMode,
    offset: i16,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match mode {
        PairMode::SignedOffset if offset == 0 => write!(f, "{mn} {r1}, {r2}, [{rn}]"),
        PairMode::SignedOffset => write!(f, "{mn} {r1}, {r2}, [{rn}, #{offset}]"),
        PairMode::PreIndex => write!(f, "{mn} {r1}, {r2}, [{rn}, #{offset}]!"),
        PairMode::PostIndex => write!(f, "{mn} {r1}, {r2}, [{rn}], #{offset}"),
    }
}

impl fmt::Display for Inst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_inst(self, None, f)
    }
}

/// Helper to format an `Inst` with a known target label name.
pub struct InstWithLabel<'a> {
    pub inst: &'a Inst,
    pub label: Option<&'a str>,
}

impl fmt::Display for InstWithLabel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_inst(self.inst, self.label, f)
    }
}
