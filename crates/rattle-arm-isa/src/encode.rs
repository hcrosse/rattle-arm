use core::fmt;

use crate::inst::{
    BitfieldOp, CselOp, FpBinaryOp, FpUnaryOp, Inst, LogicalOp, MemOp, PairMode, RegOffsetExtend,
    ShiftVarOp, UnaryIntOp,
};
use crate::reg::{BarrierKind, Cond, ExtendKind, FpWidth, Reg, ShiftKind, VReg, Width};

/// Error returned when an instruction has invalid or out-of-range operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    InvalidRegister {
        role: &'static str,
        reg: Reg,
    },
    InvalidShift {
        shift: ShiftKind,
        amount: u8,
        width: Width,
    },
    ImmediateOutOfRange {
        kind: &'static str,
        value: i64,
        min: i64,
        max: i64,
    },
    UnalignedOffset {
        kind: &'static str,
        offset: i64,
        align: u32,
    },
    InvalidOperand(&'static str),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::InvalidRegister { role, reg } => {
                write!(f, "invalid register {reg} for {role}")
            }
            EncodeError::InvalidShift {
                shift,
                amount,
                width,
            } => {
                write!(
                    f,
                    "invalid shift {} #{amount} for {:?}",
                    shift.mnemonic(),
                    width
                )
            }
            EncodeError::ImmediateOutOfRange {
                kind,
                value,
                min,
                max,
            } => {
                write!(f, "{kind} immediate {value} out of range [{min}, {max}]")
            }
            EncodeError::UnalignedOffset {
                kind,
                offset,
                align,
            } => {
                write!(f, "{kind} offset {offset} is not aligned to {align} bytes")
            }
            EncodeError::InvalidOperand(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for EncodeError {}

#[inline]
fn require_gp_or_zr(role: &'static str, reg: Reg) -> Result<u32, EncodeError> {
    if reg.is_sp() {
        Err(EncodeError::InvalidRegister { role, reg })
    } else {
        Ok(reg.code())
    }
}

#[inline]
fn require_gp_or_sp(role: &'static str, reg: Reg) -> Result<u32, EncodeError> {
    if reg.is_zr() {
        Err(EncodeError::InvalidRegister { role, reg })
    } else {
        Ok(reg.code())
    }
}

#[inline]
fn check_range(kind: &'static str, value: i64, min: i64, max: i64) -> Result<(), EncodeError> {
    if value < min || value > max {
        Err(EncodeError::ImmediateOutOfRange {
            kind,
            value,
            min,
            max,
        })
    } else {
        Ok(())
    }
}

#[inline]
fn check_branch_imm(kind: &'static str, byte_offset: i64, bits: u32) -> Result<u32, EncodeError> {
    if byte_offset & 3 != 0 {
        return Err(EncodeError::UnalignedOffset {
            kind,
            offset: byte_offset,
            align: 4,
        });
    }
    let scaled = byte_offset >> 2;
    let min = -(1i64 << (bits - 1));
    let max = (1i64 << (bits - 1)) - 1;
    check_range(kind, scaled, min, max)?;
    Ok((scaled as u32) & ((1u32 << bits) - 1))
}

/// Encode a single AArch64 instruction into its 32-bit machine word.
pub fn encode(inst: &Inst) -> Result<u32, EncodeError> {
    match *inst {
        Inst::Movz { w, rd, imm16, hw } => encode_mov_wide(w, 0b10, rd, imm16, hw),
        Inst::Movn { w, rd, imm16, hw } => encode_mov_wide(w, 0b00, rd, imm16, hw),
        Inst::Movk { w, rd, imm16, hw } => encode_mov_wide(w, 0b11, rd, imm16, hw),

        Inst::AddSubImm {
            w,
            sub,
            set_flags,
            rd,
            rn,
            imm12,
            shift12,
        } => encode_add_sub_imm(w, sub, set_flags, rd, rn, imm12, shift12),
        Inst::AddSubShifted {
            w,
            sub,
            set_flags,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => encode_add_sub_shifted(w, sub, set_flags, rd, rn, rm, shift, amount),
        Inst::AddSubExtended {
            w,
            sub,
            set_flags,
            rd,
            rn,
            rm,
            extend,
            amount,
        } => encode_add_sub_extended(w, sub, set_flags, rd, rn, rm, extend, amount),

        Inst::Madd { w, rd, rn, rm, ra } => encode_madd_msub(w, 0, rd, rn, rm, ra),
        Inst::Msub { w, rd, rn, rm, ra } => encode_madd_msub(w, 1, rd, rn, rm, ra),
        Inst::Smull { rd, rn, rm } => encode_mul3(0b001, rd, rn, rm),
        Inst::Umull { rd, rn, rm } => encode_mul3(0b101, rd, rn, rm),
        Inst::Smulh { rd, rn, rm } => encode_mul3(0b010, rd, rn, rm),
        Inst::Umulh { rd, rn, rm } => encode_mul3(0b110, rd, rn, rm),
        Inst::Udiv { w, rd, rn, rm } => encode_div(w, 0, rd, rn, rm),
        Inst::Sdiv { w, rd, rn, rm } => encode_div(w, 1, rd, rn, rm),

        Inst::LogicalShifted {
            w,
            op,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => encode_logical_shifted(w, op, rd, rn, rm, shift, amount),
        Inst::ShiftVar { w, op, rd, rn, rm } => encode_shift_var(w, op, rd, rn, rm),
        Inst::Bitfield {
            w,
            op,
            rd,
            rn,
            immr,
            imms,
        } => encode_bitfield(w, op, rd, rn, immr, imms),
        Inst::Extr { w, rd, rn, rm, lsb } => encode_extr(w, rd, rn, rm, lsb),
        Inst::UnaryInt { w, op, rd, rn } => encode_unary_int(w, op, rd, rn),

        Inst::Csel {
            w,
            op,
            rd,
            rn,
            rm,
            cond,
        } => encode_csel(w, op, rd, rn, rm, cond),

        Inst::B { offset } => {
            let imm26 = check_branch_imm("b", offset as i64, 26)?;
            Ok((0b000101 << 26) | imm26)
        }
        Inst::Bl { offset } => {
            let imm26 = check_branch_imm("bl", offset as i64, 26)?;
            Ok((0b100101 << 26) | imm26)
        }
        Inst::BCond { cond, offset } => {
            let imm19 = check_branch_imm("b.cond", offset as i64, 19)?;
            Ok((0b01010100 << 24) | (imm19 << 5) | cond.code())
        }
        Inst::Cbz { w, rt, offset } => encode_cbz(w, 0, rt, offset),
        Inst::Cbnz { w, rt, offset } => encode_cbz(w, 1, rt, offset),
        Inst::Tbz { rt, bit, offset } => encode_tbz(0, rt, bit, offset),
        Inst::Tbnz { rt, bit, offset } => encode_tbz(1, rt, bit, offset),
        Inst::Br { rn } => Ok(0xD61F_0000 | (require_gp_or_zr("rn", rn)? << 5)),
        Inst::Blr { rn } => Ok(0xD63F_0000 | (require_gp_or_zr("rn", rn)? << 5)),
        Inst::Ret { rn } => Ok(0xD65F_0000 | (require_gp_or_zr("rn", rn)? << 5)),

        Inst::Nop => Ok(0xD503_201F),
        Inst::Brk { imm16 } => Ok(0xD420_0000 | ((imm16 as u32) << 5)),
        Inst::Svc { imm16 } => Ok(0xD400_0001 | ((imm16 as u32) << 5)),
        Inst::Dmb { kind } => encode_barrier(0b101, kind),
        Inst::Dsb { kind } => encode_barrier(0b100, kind),
        Inst::Isb => Ok(0xD503_3FDF),

        Inst::Adr { rd, offset } => encode_adr(0, rd, offset),
        Inst::Adrp { rd, page_offset } => encode_adr(1, rd, page_offset),

        Inst::MemUnsigned { op, rt, rn, offset } => encode_mem_unsigned(op, rt, rn, offset),
        Inst::MemUnscaled { op, rt, rn, offset } => encode_mem_unscaled(op, rt, rn, offset),
        Inst::MemRegOffset {
            op,
            rt,
            rn,
            rm,
            extend,
            scaled,
        } => encode_mem_reg_offset(op, rt, rn, rm, extend, scaled),
        Inst::PairGp {
            w,
            load,
            mode,
            rt,
            rt2,
            rn,
            offset,
        } => encode_pair_gp(w, load, mode, rt, rt2, rn, offset),
        Inst::PairFp {
            w,
            load,
            mode,
            rt,
            rt2,
            rn,
            offset,
        } => encode_pair_fp(w, load, mode, rt, rt2, rn, offset),

        Inst::Ldxr { w, acquire, rt, rn } => encode_ldxr(w, acquire, rt, rn),
        Inst::Stxr {
            w,
            release,
            rs,
            rt,
            rn,
        } => encode_stxr(w, release, rs, rt, rn),

        Inst::FpBinary { w, op, rd, rn, rm } => encode_fp_binary(w, op, rd, rn, rm),
        Inst::Fmadd { w, rd, rn, rm, ra } => Ok((0b0001_1111 << 24)
            | (w.ftype() << 22)
            | (rm.code() << 16)
            | (ra.code() << 10)
            | (rn.code() << 5)
            | rd.code()),
        Inst::FpUnary { w, op, rd, rn } => encode_fp_unary(w, op, rd, rn),
        Inst::Fcvt { dst, src, rd, rn } => encode_fcvt(dst, src, rd, rn),
        Inst::Fcmp { w, rn, rm } => Ok((0b0001_1110 << 24)
            | (w.ftype() << 22)
            | (1 << 21)
            | (rm.code() << 16)
            | (0b001000 << 10)
            | (rn.code() << 5)),
        Inst::FcmpZero { w, rn } => Ok((0b0001_1110 << 24)
            | (w.ftype() << 22)
            | (1 << 21)
            | (0b001000 << 10)
            | (rn.code() << 5)
            | 0b01000),
        Inst::Fcsel {
            w,
            rd,
            rn,
            rm,
            cond,
        } => Ok((0b0001_1110 << 24)
            | (w.ftype() << 22)
            | (1 << 21)
            | (rm.code() << 16)
            | (cond.code() << 12)
            | (0b11 << 10)
            | (rn.code() << 5)
            | rd.code()),
        Inst::FmovGpToFp { w, rd, rn } => {
            let sf = match w {
                FpWidth::F32 => 0,
                FpWidth::F64 => 1,
            };
            let rn = require_gp_or_zr("rn", rn)?;
            Ok((sf << 31)
                | (0b0011110 << 24)
                | (w.ftype() << 22)
                | (1 << 21)
                | (0b111 << 16)
                | (rn << 5)
                | rd.code())
        }
        Inst::FmovFpToGp { w, rd, rn } => {
            let sf = match w {
                FpWidth::F32 => 0,
                FpWidth::F64 => 1,
            };
            let rd = require_gp_or_zr("rd", rd)?;
            Ok((sf << 31)
                | (0b0011110 << 24)
                | (w.ftype() << 22)
                | (1 << 21)
                | (0b110 << 16)
                | (rn.code() << 5)
                | rd)
        }
        Inst::Scvtf { dst, src, rd, rn } => encode_int_to_fp(dst, src, 0b010, rd, rn),
        Inst::Ucvtf { dst, src, rd, rn } => encode_int_to_fp(dst, src, 0b011, rd, rn),
        Inst::Fcvtzs { dst, src, rd, rn } => encode_fp_to_int(dst, src, 0b000, rd, rn),
        Inst::Fcvtzu { dst, src, rd, rn } => encode_fp_to_int(dst, src, 0b001, rd, rn),
        Inst::MemFpUnsigned {
            w,
            load,
            rt,
            rn,
            offset,
        } => encode_mem_fp_unsigned(w, load, rt, rn, offset),
        Inst::MemFpUnscaled {
            w,
            load,
            rt,
            rn,
            offset,
        } => encode_mem_fp_unscaled(w, load, rt, rn, offset),
        Inst::MemFpRegOffset {
            w,
            load,
            rt,
            rn,
            rm,
            extend,
            scaled,
        } => encode_mem_fp_reg_offset(w, load, rt, rn, rm, extend, scaled),
    }
}

fn encode_mov_wide(w: Width, opc: u32, rd: Reg, imm16: u16, hw: u8) -> Result<u32, EncodeError> {
    let max_hw = match w {
        Width::W32 => 1,
        Width::W64 => 3,
    };
    check_range("mov wide hw", hw as i64, 0, max_hw)?;
    let rd = require_gp_or_zr("rd", rd)?;
    Ok((w.sf() << 31)
        | (opc << 29)
        | (0b100101 << 23)
        | ((hw as u32) << 21)
        | ((imm16 as u32) << 5)
        | rd)
}

fn encode_add_sub_imm(
    w: Width,
    sub: bool,
    set_flags: bool,
    rd: Reg,
    rn: Reg,
    imm12: u16,
    shift12: bool,
) -> Result<u32, EncodeError> {
    check_range("add/sub imm12", imm12 as i64, 0, 0xFFF)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let rd = if set_flags {
        require_gp_or_zr("rd", rd)?
    } else {
        require_gp_or_sp("rd", rd)?
    };
    let op = sub as u32;
    let s = set_flags as u32;
    let sh = shift12 as u32;
    Ok((w.sf() << 31)
        | (op << 30)
        | (s << 29)
        | (0b100010 << 23)
        | (sh << 22)
        | ((imm12 as u32) << 10)
        | (rn << 5)
        | rd)
}

#[allow(clippy::too_many_arguments)]
fn encode_add_sub_shifted(
    w: Width,
    sub: bool,
    set_flags: bool,
    rd: Reg,
    rn: Reg,
    rm: Reg,
    shift: ShiftKind,
    amount: u8,
) -> Result<u32, EncodeError> {
    if shift == ShiftKind::Ror || amount >= w.bits() {
        return Err(EncodeError::InvalidShift {
            shift,
            amount,
            width: w,
        });
    }
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    Ok((w.sf() << 31)
        | ((sub as u32) << 30)
        | ((set_flags as u32) << 29)
        | (0b01011 << 24)
        | (shift.code() << 22)
        | (rm << 16)
        | ((amount as u32) << 10)
        | (rn << 5)
        | rd)
}

#[allow(clippy::too_many_arguments)]
fn encode_add_sub_extended(
    w: Width,
    sub: bool,
    set_flags: bool,
    rd: Reg,
    rn: Reg,
    rm: Reg,
    extend: ExtendKind,
    amount: u8,
) -> Result<u32, EncodeError> {
    check_range("extend shift", amount as i64, 0, 4)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let rd = if set_flags {
        require_gp_or_zr("rd", rd)?
    } else {
        require_gp_or_sp("rd", rd)?
    };
    let rm = require_gp_or_zr("rm", rm)?;
    Ok((w.sf() << 31)
        | ((sub as u32) << 30)
        | ((set_flags as u32) << 29)
        | (0b0101_1001 << 21)
        | (rm << 16)
        | (extend.code() << 13)
        | ((amount as u32) << 10)
        | (rn << 5)
        | rd)
}

fn encode_madd_msub(
    w: Width,
    o0: u32,
    rd: Reg,
    rn: Reg,
    rm: Reg,
    ra: Reg,
) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    let ra = require_gp_or_zr("ra", ra)?;
    Ok((w.sf() << 31)
        | (0b0011011000 << 21)
        | (rm << 16)
        | (o0 << 15)
        | (ra << 10)
        | (rn << 5)
        | rd)
}

fn encode_mul3(op31: u32, rd: Reg, rn: Reg, rm: Reg) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    Ok((1 << 31) | (0b0011011 << 24) | (op31 << 21) | (rm << 16) | (31 << 10) | (rn << 5) | rd)
}

fn encode_div(w: Width, o1: u32, rd: Reg, rn: Reg, rm: Reg) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    Ok((w.sf() << 31)
        | (0b0011010110 << 21)
        | (rm << 16)
        | (0b00001 << 11)
        | (o1 << 10)
        | (rn << 5)
        | rd)
}

fn encode_logical_shifted(
    w: Width,
    op: LogicalOp,
    rd: Reg,
    rn: Reg,
    rm: Reg,
    shift: ShiftKind,
    amount: u8,
) -> Result<u32, EncodeError> {
    if amount >= w.bits() {
        return Err(EncodeError::InvalidShift {
            shift,
            amount,
            width: w,
        });
    }
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    let (opc, n) = op.encoding();
    Ok((w.sf() << 31)
        | (opc << 29)
        | (0b01010 << 24)
        | (shift.code() << 22)
        | (n << 21)
        | (rm << 16)
        | ((amount as u32) << 10)
        | (rn << 5)
        | rd)
}

fn encode_shift_var(
    w: Width,
    op: ShiftVarOp,
    rd: Reg,
    rn: Reg,
    rm: Reg,
) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    Ok((w.sf() << 31)
        | (0b0011010110 << 21)
        | (rm << 16)
        | (0b0010 << 12)
        | (op.op2() << 10)
        | (rn << 5)
        | rd)
}

fn encode_bitfield(
    w: Width,
    op: BitfieldOp,
    rd: Reg,
    rn: Reg,
    immr: u8,
    imms: u8,
) -> Result<u32, EncodeError> {
    let max = (w.bits() - 1) as i64;
    check_range("bitfield immr", immr as i64, 0, max)?;
    check_range("bitfield imms", imms as i64, 0, max)?;
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    Ok((w.sf() << 31)
        | (op.opc() << 29)
        | (0b100110 << 23)
        | (w.sf() << 22)
        | ((immr as u32) << 16)
        | ((imms as u32) << 10)
        | (rn << 5)
        | rd)
}

fn encode_extr(w: Width, rd: Reg, rn: Reg, rm: Reg, lsb: u8) -> Result<u32, EncodeError> {
    check_range("extr lsb", lsb as i64, 0, (w.bits() - 1) as i64)?;
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    Ok((w.sf() << 31)
        | (0b00100111 << 23)
        | (w.sf() << 22)
        | (rm << 16)
        | ((lsb as u32) << 10)
        | (rn << 5)
        | rd)
}

fn encode_unary_int(w: Width, op: UnaryIntOp, rd: Reg, rn: Reg) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let opcode: u32 = match (w, op) {
        (_, UnaryIntOp::Rbit) => 0b000000,
        (_, UnaryIntOp::Rev16) => 0b000001,
        (Width::W32, UnaryIntOp::Rev) => 0b000010,
        (Width::W64, UnaryIntOp::Rev32) => 0b000010,
        (Width::W32, UnaryIntOp::Rev32) => {
            return Err(EncodeError::InvalidOperand(
                "rev32 is only valid for 64-bit registers",
            ));
        }
        (Width::W64, UnaryIntOp::Rev) => 0b000011,
        (_, UnaryIntOp::Clz) => 0b000100,
    };
    Ok((w.sf() << 31) | (0b1011010110 << 21) | (opcode << 10) | (rn << 5) | rd)
}

fn encode_csel(
    w: Width,
    op: CselOp,
    rd: Reg,
    rn: Reg,
    rm: Reg,
    cond: Cond,
) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    let rn = require_gp_or_zr("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    let (op_bit, o2) = op.encoding();
    Ok((w.sf() << 31)
        | (op_bit << 30)
        | (0b011010100 << 21)
        | (rm << 16)
        | (cond.code() << 12)
        | (o2 << 10)
        | (rn << 5)
        | rd)
}

fn encode_cbz(w: Width, op: u32, rt: Reg, offset: i32) -> Result<u32, EncodeError> {
    let rt = require_gp_or_zr("rt", rt)?;
    let imm19 = check_branch_imm("cbz/cbnz", offset as i64, 19)?;
    Ok((w.sf() << 31) | (0b011010 << 25) | (op << 24) | (imm19 << 5) | rt)
}

fn encode_tbz(op: u32, rt: Reg, bit: u8, offset: i32) -> Result<u32, EncodeError> {
    check_range("tbz/tbnz bit", bit as i64, 0, 63)?;
    let rt = require_gp_or_zr("rt", rt)?;
    let imm14 = check_branch_imm("tbz/tbnz", offset as i64, 14)?;
    let b5 = (bit as u32) >> 5;
    let b40 = (bit as u32) & 0x1F;
    Ok((b5 << 31) | (0b011011 << 25) | (op << 24) | (b40 << 19) | (imm14 << 5) | rt)
}

fn encode_barrier(op2: u32, kind: BarrierKind) -> Result<u32, EncodeError> {
    Ok(0xD503_301F | (kind.code() << 8) | (op2 << 5))
}

fn encode_adr(op: u32, rd: Reg, imm21: i32) -> Result<u32, EncodeError> {
    check_range("adr/adrp", imm21 as i64, -(1 << 20), (1 << 20) - 1)?;
    let rd = require_gp_or_zr("rd", rd)?;
    let u = (imm21 as u32) & 0x1F_FFFF;
    let immlo = u & 0x3;
    let immhi = (u >> 2) & 0x7FFFF;
    Ok((op << 31) | (immlo << 29) | (0b10000 << 24) | (immhi << 5) | rd)
}

fn encode_mem_unsigned(op: MemOp, rt: Reg, rn: Reg, offset: u32) -> Result<u32, EncodeError> {
    let rt = require_gp_or_zr("rt", rt)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let (size, opc, scale) = op.encoding();
    if !offset.is_multiple_of(scale) {
        return Err(EncodeError::UnalignedOffset {
            kind: op.unsigned_mnemonic(),
            offset: offset as i64,
            align: scale,
        });
    }
    let scaled = offset / scale;
    check_range("mem unsigned offset", scaled as i64, 0, 0xFFF)?;
    Ok((size << 30) | (0b111001 << 24) | (opc << 22) | (scaled << 10) | (rn << 5) | rt)
}

fn encode_mem_unscaled(op: MemOp, rt: Reg, rn: Reg, offset: i16) -> Result<u32, EncodeError> {
    check_range("mem unscaled imm9", offset as i64, -256, 255)?;
    let rt = require_gp_or_zr("rt", rt)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let (size, opc, _) = op.encoding();
    let imm9 = (offset as u32) & 0x1FF;
    Ok((size << 30) | (0b111000 << 24) | (opc << 22) | (imm9 << 12) | (rn << 5) | rt)
}

fn encode_mem_reg_offset(
    op: MemOp,
    rt: Reg,
    rn: Reg,
    rm: Reg,
    extend: RegOffsetExtend,
    scaled: bool,
) -> Result<u32, EncodeError> {
    let rt = require_gp_or_zr("rt", rt)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    let (size, opc, _) = op.encoding();
    Ok((size << 30)
        | (0b111000 << 24)
        | (opc << 22)
        | (1 << 21)
        | (rm << 16)
        | (extend.option_bits() << 13)
        | ((scaled as u32) << 12)
        | (0b10 << 10)
        | (rn << 5)
        | rt)
}

fn encode_pair_mode(mode: PairMode) -> u32 {
    match mode {
        PairMode::PostIndex => 0b001,
        PairMode::SignedOffset => 0b010,
        PairMode::PreIndex => 0b011,
    }
}

fn encode_pair_gp(
    w: Width,
    load: bool,
    mode: PairMode,
    rt: Reg,
    rt2: Reg,
    rn: Reg,
    offset: i16,
) -> Result<u32, EncodeError> {
    let rt = require_gp_or_zr("rt", rt)?;
    let rt2 = require_gp_or_zr("rt2", rt2)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let (opc, scale): (u32, i16) = match w {
        Width::W32 => (0b00, 4),
        Width::W64 => (0b10, 8),
    };
    if offset % scale != 0 {
        return Err(EncodeError::UnalignedOffset {
            kind: if load { "ldp" } else { "stp" },
            offset: offset as i64,
            align: scale as u32,
        });
    }
    let scaled = (offset / scale) as i64;
    check_range("stp/ldp imm7", scaled, -64, 63)?;
    let imm7 = (scaled as u32) & 0x7F;
    Ok((opc << 30)
        | (0b101 << 27)
        | (encode_pair_mode(mode) << 23)
        | ((load as u32) << 22)
        | (imm7 << 15)
        | (rt2 << 10)
        | (rn << 5)
        | rt)
}

fn encode_pair_fp(
    w: FpWidth,
    load: bool,
    mode: PairMode,
    rt: VReg,
    rt2: VReg,
    rn: Reg,
    offset: i16,
) -> Result<u32, EncodeError> {
    let rn = require_gp_or_sp("rn", rn)?;
    let (opc, scale): (u32, i16) = match w {
        FpWidth::F32 => (0b00, 4),
        FpWidth::F64 => (0b01, 8),
    };
    if offset % scale != 0 {
        return Err(EncodeError::UnalignedOffset {
            kind: if load { "ldp (fp)" } else { "stp (fp)" },
            offset: offset as i64,
            align: scale as u32,
        });
    }
    let scaled = (offset / scale) as i64;
    check_range("stp/ldp fp imm7", scaled, -64, 63)?;
    let imm7 = (scaled as u32) & 0x7F;
    Ok((opc << 30)
        | (0b101 << 27)
        | (1 << 26)
        | (encode_pair_mode(mode) << 23)
        | ((load as u32) << 22)
        | (imm7 << 15)
        | (rt2.code() << 10)
        | (rn << 5)
        | rt.code())
}

fn encode_ldxr(w: Width, acquire: bool, rt: Reg, rn: Reg) -> Result<u32, EncodeError> {
    let rt = require_gp_or_zr("rt", rt)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let size = match w {
        Width::W32 => 0b10,
        Width::W64 => 0b11,
    };
    Ok((size << 30)
        | (0b001000 << 24)
        | (1 << 22)
        | (31 << 16)
        | ((acquire as u32) << 15)
        | (31 << 10)
        | (rn << 5)
        | rt)
}

fn encode_stxr(w: Width, release: bool, rs: Reg, rt: Reg, rn: Reg) -> Result<u32, EncodeError> {
    let rs = require_gp_or_zr("rs", rs)?;
    let rt = require_gp_or_zr("rt", rt)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let size = match w {
        Width::W32 => 0b10,
        Width::W64 => 0b11,
    };
    Ok((size << 30)
        | (0b001000 << 24)
        | (rs << 16)
        | ((release as u32) << 15)
        | (31 << 10)
        | (rn << 5)
        | rt)
}

fn encode_fp_binary(
    w: FpWidth,
    op: FpBinaryOp,
    rd: VReg,
    rn: VReg,
    rm: VReg,
) -> Result<u32, EncodeError> {
    Ok((0b0001_1110 << 24)
        | (w.ftype() << 22)
        | (1 << 21)
        | (rm.code() << 16)
        | (op.opcode() << 12)
        | (0b10 << 10)
        | (rn.code() << 5)
        | rd.code())
}

fn encode_fp_unary(w: FpWidth, op: FpUnaryOp, rd: VReg, rn: VReg) -> Result<u32, EncodeError> {
    Ok((0b0001_1110 << 24)
        | (w.ftype() << 22)
        | (1 << 21)
        | (op.opcode() << 15)
        | (0b10000 << 10)
        | (rn.code() << 5)
        | rd.code())
}

fn encode_fcvt(dst: FpWidth, src: FpWidth, rd: VReg, rn: VReg) -> Result<u32, EncodeError> {
    if dst == src {
        return Err(EncodeError::InvalidOperand(
            "fcvt source and destination widths must differ",
        ));
    }
    Ok((0b0001_1110 << 24)
        | (src.ftype() << 22)
        | (1 << 21)
        | (0b0001 << 17)
        | (dst.ftype() << 15)
        | (0b10000 << 10)
        | (rn.code() << 5)
        | rd.code())
}

fn encode_int_to_fp(
    dst: FpWidth,
    src: Width,
    opcode: u32,
    rd: VReg,
    rn: Reg,
) -> Result<u32, EncodeError> {
    let rn = require_gp_or_zr("rn", rn)?;
    Ok((src.sf() << 31)
        | (0b0011110 << 24)
        | (dst.ftype() << 22)
        | (1 << 21)
        | (opcode << 16)
        | (rn << 5)
        | rd.code())
}

fn encode_fp_to_int(
    dst: Width,
    src: FpWidth,
    opcode: u32,
    rd: Reg,
    rn: VReg,
) -> Result<u32, EncodeError> {
    let rd = require_gp_or_zr("rd", rd)?;
    Ok((dst.sf() << 31)
        | (0b0011110 << 24)
        | (src.ftype() << 22)
        | (1 << 21)
        | (0b11 << 19)
        | (opcode << 16)
        | (rn.code() << 5)
        | rd)
}

fn encode_mem_fp_unsigned(
    w: FpWidth,
    load: bool,
    rt: VReg,
    rn: Reg,
    offset: u32,
) -> Result<u32, EncodeError> {
    let rn = require_gp_or_sp("rn", rn)?;
    let (size, scale) = match w {
        FpWidth::F32 => (0b10u32, 4u32),
        FpWidth::F64 => (0b11u32, 8u32),
    };
    if !offset.is_multiple_of(scale) {
        return Err(EncodeError::UnalignedOffset {
            kind: if load { "ldr (fp)" } else { "str (fp)" },
            offset: offset as i64,
            align: scale,
        });
    }
    let scaled = offset / scale;
    check_range("fp mem unsigned offset", scaled as i64, 0, 0xFFF)?;
    let opc = load as u32;
    Ok((size << 30) | (0b111101 << 24) | (opc << 22) | (scaled << 10) | (rn << 5) | rt.code())
}

fn encode_mem_fp_unscaled(
    w: FpWidth,
    load: bool,
    rt: VReg,
    rn: Reg,
    offset: i16,
) -> Result<u32, EncodeError> {
    check_range("fp mem unscaled imm9", offset as i64, -256, 255)?;
    let rn = require_gp_or_sp("rn", rn)?;
    let size = match w {
        FpWidth::F32 => 0b10u32,
        FpWidth::F64 => 0b11u32,
    };
    let opc = load as u32;
    let imm9 = (offset as u32) & 0x1FF;
    Ok((size << 30) | (0b111100 << 24) | (opc << 22) | (imm9 << 12) | (rn << 5) | rt.code())
}

fn encode_mem_fp_reg_offset(
    w: FpWidth,
    load: bool,
    rt: VReg,
    rn: Reg,
    rm: Reg,
    extend: RegOffsetExtend,
    scaled: bool,
) -> Result<u32, EncodeError> {
    let rn = require_gp_or_sp("rn", rn)?;
    let rm = require_gp_or_zr("rm", rm)?;
    let size = match w {
        FpWidth::F32 => 0b10u32,
        FpWidth::F64 => 0b11u32,
    };
    let opc = load as u32;
    Ok((size << 30)
        | (0b111100 << 24)
        | (opc << 22)
        | (1 << 21)
        | (rm << 16)
        | (extend.option_bits() << 13)
        | ((scaled as u32) << 12)
        | (0b10 << 10)
        | (rn << 5)
        | rt.code())
}

// --- Instruction patching helpers for fixups and external relocations ---

/// Patch a `b` or `bl` instruction word with a signed PC-relative byte offset.
pub fn patch_branch26(word: u32, byte_offset: i64) -> Result<u32, EncodeError> {
    let imm26 = check_branch_imm("b/bl", byte_offset, 26)?;
    Ok((word & !0x03FF_FFFF) | imm26)
}

/// Patch a `b.cond`, `cbz`, or `cbnz` instruction word with a signed PC-relative byte offset.
pub fn patch_cond_branch19(word: u32, byte_offset: i64) -> Result<u32, EncodeError> {
    let imm19 = check_branch_imm("b.cond/cbz/cbnz", byte_offset, 19)?;
    Ok((word & !(0x7FFFF << 5)) | (imm19 << 5))
}

/// Patch a `tbz` or `tbnz` instruction word with a signed PC-relative byte offset.
pub fn patch_tbz14(word: u32, byte_offset: i64) -> Result<u32, EncodeError> {
    let imm14 = check_branch_imm("tbz/tbnz", byte_offset, 14)?;
    Ok((word & !(0x3FFF << 5)) | (imm14 << 5))
}

fn patch_adr_imm21(kind: &'static str, word: u32, imm21: i64) -> Result<u32, EncodeError> {
    check_range(kind, imm21, -(1 << 20), (1 << 20) - 1)?;
    let u = (imm21 as u32) & 0x1F_FFFF;
    let immlo = u & 0x3;
    let immhi = (u >> 2) & 0x7FFFF;
    Ok((word & !((0x3 << 29) | (0x7FFFF << 5))) | (immlo << 29) | (immhi << 5))
}

/// Patch an `adr` instruction word with a signed 21-bit byte offset.
pub fn patch_adr21(word: u32, byte_offset: i64) -> Result<u32, EncodeError> {
    patch_adr_imm21("adr", word, byte_offset)
}

/// Patch an `adrp` instruction word with a signed 21-bit 4KiB page delta:
/// `((target_addr & !0xFFF) - (pc & !0xFFF)) >> 12`.
pub fn patch_adrp21(word: u32, page_delta: i64) -> Result<u32, EncodeError> {
    patch_adr_imm21("adrp", word, page_delta)
}

/// Patch an `add rd, rn, #imm12` instruction word with a 12-bit page offset (`target_addr & 0xFFF`).
pub fn patch_add_imm12(word: u32, imm12: u16) -> Result<u32, EncodeError> {
    check_range("add imm12", imm12 as i64, 0, 0xFFF)?;
    Ok((word & !(0xFFF << 10)) | ((imm12 as u32) << 10))
}
