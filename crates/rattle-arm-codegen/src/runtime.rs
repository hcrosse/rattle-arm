//! Low-level AArch64 runtime emission helpers.
//!
//! All helpers strictly limit internal scratch register usage to `x16` and `x17` (unless
//! explicitly passed other scratch registers), preserving `x0..x15` across frame/memory ops.

use rattle_arm_isa::{Assembler, Cond, ExtendKind, FpWidth, Reg, ShiftKind, VReg, Width};

/// Scratch registers reserved exclusively for `runtime.rs` address/offset helpers.
const RT_SCRATCH_A: Reg = Reg::X16;
const RT_SCRATCH_B: Reg = Reg::X17;

/// Emit `rd = rn + imm` for arbitrary unsigned `imm` (supports `rn == SP` and `rd == SP`).
///
/// Uses `RT_SCRATCH_B` (`x17`) if `imm` does not fit in a single `add` immediate instruction.
pub fn emit_add_imm_any(asm: &mut Assembler, rd: Reg, rn: Reg, imm: u64) {
    if imm == 0 {
        if rd != rn {
            asm.mov(Width::W64, rd, rn);
        }
        return;
    }
    if imm <= 0xFFF {
        asm.add_imm(Width::W64, rd, rn, imm as u16, false);
    } else if (imm & 0xFFF) == 0 && (imm >> 12) <= 0xFFF {
        asm.add_imm(Width::W64, rd, rn, (imm >> 12) as u16, true);
    } else if imm <= 0xFF_FFFF && rd != rn {
        let hi = (imm >> 12) as u16;
        let lo = (imm & 0xFFF) as u16;
        asm.add_imm(Width::W64, rd, rn, hi, true);
        asm.add_imm(Width::W64, rd, rd, lo, false);
    } else {
        asm.emit_imm64(RT_SCRATCH_B, imm);
        if rd.is_sp() || rn.is_sp() {
            asm.add_ext(Width::W64, rd, rn, RT_SCRATCH_B, ExtendKind::Uxtx, 0);
        } else {
            asm.add_reg(Width::W64, rd, rn, RT_SCRATCH_B);
        }
    }
}

/// Emit `rd = rn - imm` for arbitrary unsigned `imm` (supports `rn == SP` and `rd == SP`).
///
/// Uses `RT_SCRATCH_B` (`x17`) if `imm` does not fit in a single `sub` immediate instruction.
pub fn emit_sub_imm_any(asm: &mut Assembler, rd: Reg, rn: Reg, imm: u64) {
    if imm == 0 {
        if rd != rn {
            asm.mov(Width::W64, rd, rn);
        }
        return;
    }
    if imm <= 0xFFF {
        asm.sub_imm(Width::W64, rd, rn, imm as u16, false);
    } else if (imm & 0xFFF) == 0 && (imm >> 12) <= 0xFFF {
        asm.sub_imm(Width::W64, rd, rn, (imm >> 12) as u16, true);
    } else {
        asm.emit_imm64(RT_SCRATCH_B, imm);
        if rd.is_sp() || rn.is_sp() {
            asm.sub_ext(Width::W64, rd, rn, RT_SCRATCH_B, ExtendKind::Uxtx, 0);
        } else {
            asm.sub_reg(Width::W64, rd, rn, RT_SCRATCH_B);
        }
    }
}

/// Compute `dst = sp + sp_offset` for an arbitrary stack frame offset.
pub fn emit_slot_addr(asm: &mut Assembler, dst: Reg, sp_offset: u64) {
    emit_add_imm_any(asm, dst, Reg::SP, sp_offset);
}

fn resolve_mem_addr(asm: &mut Assembler, base: Reg, offset: u64, size: u64) -> (Reg, u32) {
    let fits_unsigned = offset.is_multiple_of(size) && (offset / size) <= 0xFFF;
    if fits_unsigned {
        (base, offset as u32)
    } else {
        emit_add_imm_any(asm, RT_SCRATCH_A, base, offset);
        (RT_SCRATCH_A, 0)
    }
}

/// Load a scalar integer of `size` bytes (1, 2, 4, or 8) from `[base + offset]` into `dst`.
///
/// If `signed` is true, sign-extends 1/2/4-byte loads to 64 bits in `dst`.
/// If `signed` is false, zero-extends 1/2/4-byte loads to 64 bits in `dst`.
/// Uses `x16`/`x17` internally if `offset` does not fit in the instruction's immediate encoding.
pub fn emit_load_int_mem(
    asm: &mut Assembler,
    dst: Reg,
    base: Reg,
    offset: u64,
    size: u64,
    signed: bool,
) {
    let (addr_reg, imm_off) = resolve_mem_addr(asm, base, offset, size);
    match (size, signed) {
        (1, false) => asm.ldrb(dst, addr_reg, imm_off),
        (1, true) => asm.ldrsb(Width::W64, dst, addr_reg, imm_off),
        (2, false) => asm.ldrh(dst, addr_reg, imm_off),
        (2, true) => asm.ldrsh(Width::W64, dst, addr_reg, imm_off),
        (4, false) => asm.ldr(Width::W32, dst, addr_reg, imm_off),
        (4, true) => asm.ldrsw(dst, addr_reg, imm_off),
        (8, _) => asm.ldr(Width::W64, dst, addr_reg, imm_off),
        _ => unreachable!("invalid scalar integer size {size}"),
    }
}

/// Store a scalar integer of `size` bytes (1, 2, 4, or 8) from `src` into `[base + offset]`.
pub fn emit_store_int_mem(asm: &mut Assembler, src: Reg, base: Reg, offset: u64, size: u64) {
    let (addr_reg, imm_off) = resolve_mem_addr(asm, base, offset, size);
    match size {
        1 => asm.strb(src, addr_reg, imm_off),
        2 => asm.strh(src, addr_reg, imm_off),
        4 => asm.str(Width::W32, src, addr_reg, imm_off),
        8 => asm.str(Width::W64, src, addr_reg, imm_off),
        _ => unreachable!("invalid scalar integer size {size}"),
    }
}

/// Load a scalar float (`f32` or `f64`) from `[base + offset]` into `dst`.
pub fn emit_load_fp_mem(asm: &mut Assembler, dst: VReg, base: Reg, offset: u64, w: FpWidth) {
    let (addr_reg, imm_off) = resolve_mem_addr(asm, base, offset, w.byte_size() as u64);
    asm.ldr_fp(w, dst, addr_reg, imm_off);
}

/// Store a scalar float (`f32` or `f64`) from `src` into `[base + offset]`.
pub fn emit_store_fp_mem(asm: &mut Assembler, src: VReg, base: Reg, offset: u64, w: FpWidth) {
    let (addr_reg, imm_off) = resolve_mem_addr(asm, base, offset, w.byte_size() as u64);
    asm.str_fp(w, src, addr_reg, imm_off);
}

/// Load a scalar integer from stack slot `[sp + sp_offset]`.
pub fn emit_load_int_slot(asm: &mut Assembler, dst: Reg, sp_offset: u64, size: u64, signed: bool) {
    emit_load_int_mem(asm, dst, Reg::SP, sp_offset, size, signed);
}

/// Store a scalar integer into stack slot `[sp + sp_offset]`.
pub fn emit_store_int_slot(asm: &mut Assembler, src: Reg, sp_offset: u64, size: u64) {
    emit_store_int_mem(asm, src, Reg::SP, sp_offset, size);
}

/// Load a scalar float from stack slot `[sp + sp_offset]`.
pub fn emit_load_fp_slot(asm: &mut Assembler, dst: VReg, sp_offset: u64, w: FpWidth) {
    emit_load_fp_mem(asm, dst, Reg::SP, sp_offset, w);
}

/// Store a scalar float into stack slot `[sp + sp_offset]`.
pub fn emit_store_fp_slot(asm: &mut Assembler, src: VReg, sp_offset: u64, w: FpWidth) {
    emit_store_fp_mem(asm, src, Reg::SP, sp_offset, w);
}

fn emit_memcpy_tail(
    asm: &mut Assembler,
    dst_ptr: Reg,
    src_ptr: Reg,
    tmp: Reg,
    mut off: u32,
    mut rem: u32,
) {
    if rem >= 4 {
        asm.ldr(Width::W32, tmp, src_ptr, off);
        asm.str(Width::W32, tmp, dst_ptr, off);
        off += 4;
        rem -= 4;
    }
    if rem >= 2 {
        asm.ldrh(tmp, src_ptr, off);
        asm.strh(tmp, dst_ptr, off);
        off += 2;
        rem -= 2;
    }
    if rem >= 1 {
        asm.ldrb(tmp, src_ptr, off);
        asm.strb(tmp, dst_ptr, off);
    }
}

/// Copy `size` compile-time-known bytes from `[src_ptr]` to `[dst_ptr]`.
///
/// Preserves `dst_ptr` and `src_ptr` when `size <= 64`; uses `x14`, `x15`, `x16`, `x17` as scratch.
/// For large `size > 64`, uses a compact loop. `dst_ptr` and `src_ptr` must not be `x14..x17`.
pub fn emit_memcpy_fixed(asm: &mut Assembler, dst_ptr: Reg, src_ptr: Reg, size: u64) {
    if size == 0 {
        return;
    }
    if size <= 64 {
        let mut off = 0u32;
        let mut rem = size as u32;
        while rem >= 8 {
            asm.ldr(Width::W64, RT_SCRATCH_A, src_ptr, off);
            asm.str(Width::W64, RT_SCRATCH_A, dst_ptr, off);
            off += 8;
            rem -= 8;
        }
        emit_memcpy_tail(asm, dst_ptr, src_ptr, RT_SCRATCH_A, off, rem);
        return;
    }

    // Loop copy in chunks of 8 bytes, then tail bytes.
    // Scratch: x14 = cur_dst, x15 = cur_src, x16 = rem_count, x17 = temp value.
    let cur_dst = Reg::X14;
    let cur_src = Reg::X15;
    let rem_reg = RT_SCRATCH_A;
    let tmp = RT_SCRATCH_B;

    asm.mov(Width::W64, cur_dst, dst_ptr);
    asm.mov(Width::W64, cur_src, src_ptr);
    let qwords = size / 8;
    if qwords > 0 {
        asm.emit_imm64(rem_reg, qwords);
        let loop_lbl = asm.new_label();
        asm.bind(loop_lbl);
        asm.ldr(Width::W64, tmp, cur_src, 0);
        asm.str(Width::W64, tmp, cur_dst, 0);
        asm.add_imm(Width::W64, cur_src, cur_src, 8, false);
        asm.add_imm(Width::W64, cur_dst, cur_dst, 8, false);
        asm.subs_imm(Width::W64, rem_reg, rem_reg, 1, false);
        asm.b_cond(Cond::Ne, loop_lbl);
    }
    emit_memcpy_tail(asm, cur_dst, cur_src, tmp, 0, (size % 8) as u32);
}

/// Emit `memmove(dst_reg, src_reg, len_reg)` handling arbitrary overlap.
/// Clobbers `dst_reg`, `src_reg`, `len_reg`, and `x16`/`x17`.
pub fn emit_memmove_dynamic(asm: &mut Assembler, dst_reg: Reg, src_reg: Reg, len_reg: Reg) {
    let done = asm.new_label();
    let backward = asm.new_label();
    let fwd_loop = asm.new_label();
    let bwd_loop = asm.new_label();

    asm.cbz(Width::W64, len_reg, done);
    asm.cmp_reg(Width::W64, dst_reg, src_reg);
    asm.b_cond(Cond::Eq, done);
    asm.b_cond(Cond::Hi, backward);

    // Forward copy: dst < src
    asm.bind(fwd_loop);
    asm.ldrb(RT_SCRATCH_A, src_reg, 0);
    asm.strb(RT_SCRATCH_A, dst_reg, 0);
    asm.add_imm(Width::W64, src_reg, src_reg, 1, false);
    asm.add_imm(Width::W64, dst_reg, dst_reg, 1, false);
    asm.subs_imm(Width::W64, len_reg, len_reg, 1, false);
    asm.b_cond(Cond::Ne, fwd_loop);
    asm.b(done);

    // Backward copy: dst > src
    asm.bind(backward);
    asm.add_reg(Width::W64, src_reg, src_reg, len_reg);
    asm.add_reg(Width::W64, dst_reg, dst_reg, len_reg);
    asm.bind(bwd_loop);
    asm.sub_imm(Width::W64, src_reg, src_reg, 1, false);
    asm.sub_imm(Width::W64, dst_reg, dst_reg, 1, false);
    asm.ldrb(RT_SCRATCH_A, src_reg, 0);
    asm.strb(RT_SCRATCH_A, dst_reg, 0);
    asm.subs_imm(Width::W64, len_reg, len_reg, 1, false);
    asm.b_cond(Cond::Ne, bwd_loop);

    asm.bind(done);
}

/// Emit `memset(dst_reg, byte_reg, len_reg)`. Clobbers `dst_reg`, `len_reg`.
pub fn emit_memset_dynamic(asm: &mut Assembler, dst_reg: Reg, byte_reg: Reg, len_reg: Reg) {
    let done = asm.new_label();
    let loop_lbl = asm.new_label();
    asm.cbz(Width::W64, len_reg, done);
    asm.bind(loop_lbl);
    asm.strb(byte_reg, dst_reg, 0);
    asm.add_imm(Width::W64, dst_reg, dst_reg, 1, false);
    asm.subs_imm(Width::W64, len_reg, len_reg, 1, false);
    asm.b_cond(Cond::Ne, loop_lbl);
    asm.bind(done);
}

/// Emit `memcmp(left_reg, right_reg, len_reg) -> out_reg` returning `-1`, `0`, or `1` (as `i8`).
/// Clobbers `left_reg`, `right_reg`, `len_reg`, `x16`, `x17`.
pub fn emit_memcmp_dynamic(
    asm: &mut Assembler,
    out_reg: Reg,
    left_reg: Reg,
    right_reg: Reg,
    len_reg: Reg,
) {
    let equal = asm.new_label();
    let diff = asm.new_label();
    let done = asm.new_label();
    let loop_lbl = asm.new_label();

    asm.cbz(Width::W64, len_reg, equal);
    asm.bind(loop_lbl);
    asm.ldrb(RT_SCRATCH_A, left_reg, 0);
    asm.ldrb(RT_SCRATCH_B, right_reg, 0);
    asm.cmp_reg(Width::W32, RT_SCRATCH_A, RT_SCRATCH_B);
    asm.b_cond(Cond::Ne, diff);
    asm.add_imm(Width::W64, left_reg, left_reg, 1, false);
    asm.add_imm(Width::W64, right_reg, right_reg, 1, false);
    asm.subs_imm(Width::W64, len_reg, len_reg, 1, false);
    asm.b_cond(Cond::Ne, loop_lbl);

    asm.bind(equal);
    asm.movz(Width::W32, out_reg, 0, 0);
    asm.b(done);

    asm.bind(diff);
    // unsigned comparison: if left > right -> +1, else -1
    asm.movz(Width::W32, RT_SCRATCH_A, 1, 0);
    asm.movn(Width::W32, RT_SCRATCH_B, 0, 0); // -1
    asm.csel(Width::W32, out_reg, RT_SCRATCH_A, RT_SCRATCH_B, Cond::Hi);

    asm.bind(done);
}

/// Emit 64-bit SWAR popcount: `dst = popcount(src)` using pure GP instructions.
/// Clobbers `tmp1`, `tmp2`, `x16`.
pub fn emit_popcount64(asm: &mut Assembler, dst: Reg, src: Reg, tmp1: Reg, tmp2: Reg) {
    if dst != src {
        asm.mov(Width::W64, dst, src);
    }
    // x = x - ((x >> 1) & 0x5555_5555_5555_5555)
    asm.lsr_imm(Width::W64, tmp1, dst, 1);
    asm.emit_imm64(tmp2, 0x5555_5555_5555_5555);
    asm.and(Width::W64, tmp1, tmp1, tmp2);
    asm.sub_reg(Width::W64, dst, dst, tmp1);

    // x = (x & 0x3333_3333_3333_3333) + ((x >> 2) & 0x3333_3333_3333_3333)
    asm.emit_imm64(tmp2, 0x3333_3333_3333_3333);
    asm.and(Width::W64, tmp1, dst, tmp2);
    asm.lsr_imm(Width::W64, RT_SCRATCH_A, dst, 2);
    asm.and(Width::W64, RT_SCRATCH_A, RT_SCRATCH_A, tmp2);
    asm.add_reg(Width::W64, dst, tmp1, RT_SCRATCH_A);

    // x = (x + (x >> 4)) & 0x0F0F_0F0F_0F0F_0F0F
    asm.add_shifted(Width::W64, dst, dst, dst, ShiftKind::Lsr, 4);
    asm.emit_imm64(tmp2, 0x0F0F_0F0F_0F0F_0F0F);
    asm.and(Width::W64, dst, dst, tmp2);

    // x = (x * 0x0101_0101_0101_0101) >> 56
    asm.emit_imm64(tmp2, 0x0101_0101_0101_0101);
    asm.mul(Width::W64, dst, dst, tmp2);
    asm.lsr_imm(Width::W64, dst, dst, 56);
}

/// Emit exact IEEE 754 `fmod(d0, d1) -> d0` using bit-level binary long division.
///
/// Handles all special cases (`NaN`, `±Inf`, `±0.0`, subnormals, large exponent deltas)
/// without precision loss. Clobbers `x9..x16` and updates `d0`.
pub fn emit_fmod64(asm: &mut Assembler) {
    let ret_nan = asm.new_label();
    let ret_zero = asm.new_label();
    let ret_x = asm.new_label();
    let norm_x_done = asm.new_label();
    let norm_y_done = asm.new_label();
    let div_loop = asm.new_label();
    let after_loop = asm.new_label();
    let subnormal_pack = asm.new_label();
    let pack_done = asm.new_label();

    // x9 = bits(x), x10 = bits(y), x15 = sign(x), x16 = sign_mask
    asm.fmov_fp_to_gp(FpWidth::F64, Reg::X9, VReg::V0);
    asm.fmov_fp_to_gp(FpWidth::F64, Reg::X10, VReg::V1);
    asm.emit_imm64(Reg::X16, 1u64 << 63);
    asm.and(Width::W64, Reg::X15, Reg::X9, Reg::X16);
    asm.bic(Width::W64, Reg::X9, Reg::X9, Reg::X16); // abs_x
    asm.bic(Width::W64, Reg::X10, Reg::X10, Reg::X16); // abs_y

    // Extract biased exponents: x11 = ex, x12 = ey
    asm.lsr_imm(Width::W64, Reg::X11, Reg::X9, 52);
    asm.lsr_imm(Width::W64, Reg::X12, Reg::X10, 52);

    // Invalid / NaN cases: abs_y == 0 || ex == 0x7FF || abs_y > +Inf (y is NaN)
    asm.cbz(Width::W64, Reg::X10, ret_nan);
    asm.cmp_imm(Width::W64, Reg::X11, 0x7FF, false);
    asm.b_cond(Cond::Eq, ret_nan);
    asm.emit_imm64(Reg::X16, 0x7FF0_0000_0000_0000);
    asm.cmp_reg(Width::W64, Reg::X10, Reg::X16);
    asm.b_cond(Cond::Hi, ret_nan);

    // Fast paths when |x| <= |y| (also handles finite x % ±Inf -> x, and ±0.0 % y -> ±0.0)
    asm.cmp_reg(Width::W64, Reg::X9, Reg::X10);
    asm.b_cond(Cond::Lo, ret_x);
    asm.b_cond(Cond::Eq, ret_zero);

    // Normalize significands to bit 52 (implicit bit = 1 << 52 in x16).
    asm.emit_imm64(Reg::X16, 1u64 << 52);

    // Normalize x (x9 = abs_x, x11 = ex)
    let x_subnormal = asm.new_label();
    asm.cbz(Width::W64, Reg::X11, x_subnormal);
    asm.ubfx(Width::W64, Reg::X9, Reg::X9, 0, 52);
    asm.orr(Width::W64, Reg::X9, Reg::X9, Reg::X16);
    asm.b(norm_x_done);

    asm.bind(x_subnormal);
    asm.clz(Width::W64, Reg::X13, Reg::X9);
    asm.sub_imm(Width::W64, Reg::X13, Reg::X13, 11, false);
    asm.lslv(Width::W64, Reg::X9, Reg::X9, Reg::X13);
    asm.movz(Width::W64, Reg::X11, 1, 0);
    asm.sub_reg(Width::W64, Reg::X11, Reg::X11, Reg::X13);
    asm.bind(norm_x_done);

    // Normalize y (x10 = abs_y, x12 = ey)
    let y_subnormal = asm.new_label();
    asm.cbz(Width::W64, Reg::X12, y_subnormal);
    asm.ubfx(Width::W64, Reg::X10, Reg::X10, 0, 52);
    asm.orr(Width::W64, Reg::X10, Reg::X10, Reg::X16);
    asm.b(norm_y_done);

    asm.bind(y_subnormal);
    asm.clz(Width::W64, Reg::X13, Reg::X10);
    asm.sub_imm(Width::W64, Reg::X13, Reg::X13, 11, false);
    asm.lslv(Width::W64, Reg::X10, Reg::X10, Reg::X13);
    asm.movz(Width::W64, Reg::X12, 1, 0);
    asm.sub_reg(Width::W64, Reg::X12, Reg::X12, Reg::X13);
    asm.bind(norm_y_done);

    // Binary long division: x13 = ex - ey >= 0
    asm.subs_reg(Width::W64, Reg::X13, Reg::X11, Reg::X12);
    asm.b_cond(Cond::Eq, after_loop);

    asm.bind(div_loop);
    asm.subs_reg(Width::W64, Reg::X14, Reg::X9, Reg::X10);
    asm.csel(Width::W64, Reg::X9, Reg::X14, Reg::X9, Cond::Hs);
    asm.cbz(Width::W64, Reg::X9, ret_zero);
    asm.lsl_imm(Width::W64, Reg::X9, Reg::X9, 1);
    asm.subs_imm(Width::W64, Reg::X13, Reg::X13, 1, false);
    asm.b_cond(Cond::Ne, div_loop);

    asm.bind(after_loop);
    asm.subs_reg(Width::W64, Reg::X14, Reg::X9, Reg::X10);
    asm.csel(Width::W64, Reg::X9, Reg::X14, Reg::X9, Cond::Hs);
    asm.cbz(Width::W64, Reg::X9, ret_zero);

    // Re-normalize remainder mx (x9) with exponent ey (x12) and sign_x (x15)
    asm.clz(Width::W64, Reg::X13, Reg::X9);
    asm.sub_imm(Width::W64, Reg::X13, Reg::X13, 11, false);
    asm.lslv(Width::W64, Reg::X9, Reg::X9, Reg::X13);
    asm.sub_reg(Width::W64, Reg::X12, Reg::X12, Reg::X13);

    asm.cmp_imm(Width::W64, Reg::X12, 0, false);
    asm.b_cond(Cond::Le, subnormal_pack);

    // Normal result: sign_x | (ey << 52) | (mx & ((1<<52)-1))
    asm.ubfx(Width::W64, Reg::X9, Reg::X9, 0, 52);
    asm.lsl_imm(Width::W64, Reg::X12, Reg::X12, 52);
    asm.orr(Width::W64, Reg::X9, Reg::X9, Reg::X12);
    asm.orr(Width::W64, Reg::X9, Reg::X9, Reg::X15);
    asm.b(pack_done);

    // Subnormal result: sign_x | (mx >> (1 - ey))
    asm.bind(subnormal_pack);
    asm.movz(Width::W64, Reg::X13, 1, 0);
    asm.sub_reg(Width::W64, Reg::X13, Reg::X13, Reg::X12);
    asm.lsrv(Width::W64, Reg::X9, Reg::X9, Reg::X13);
    asm.orr(Width::W64, Reg::X9, Reg::X9, Reg::X15);

    asm.bind(pack_done);
    asm.fmov_gp_to_fp(FpWidth::F64, VReg::V0, Reg::X9);
    asm.b(ret_x);

    asm.bind(ret_zero);
    asm.fmov_gp_to_fp(FpWidth::F64, VReg::V0, Reg::X15);
    asm.b(ret_x);

    asm.bind(ret_nan);
    asm.emit_imm64(Reg::X9, 0x7FF8_0000_0000_0000);
    asm.fmov_gp_to_fp(FpWidth::F64, VReg::V0, Reg::X9);

    asm.bind(ret_x);
}
