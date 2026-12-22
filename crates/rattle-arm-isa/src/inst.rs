use crate::reg::{BarrierKind, Cond, ExtendKind, FpWidth, Reg, ShiftKind, VReg, Width};

/// Addressing mode for `stp` / `ldp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PairMode {
    /// `[rn, #imm]`
    SignedOffset,
    /// `[rn, #imm]!`
    PreIndex,
    /// `[rn], #imm`
    PostIndex,
}

/// Memory access kind for single-register GP loads and stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemOp {
    Str(Width),
    Ldr(Width),
    Strb,
    Ldrb,
    Ldrsb(Width),
    Strh,
    Ldrh,
    Ldrsh(Width),
    Ldrsw,
}

impl MemOp {
    /// `(size, opc, byte_scale)` for AArch64 load/store encodings.
    #[inline]
    pub const fn encoding(self) -> (u32, u32, u32) {
        match self {
            MemOp::Strb => (0b00, 0b00, 1),
            MemOp::Ldrb => (0b00, 0b01, 1),
            MemOp::Ldrsb(Width::W64) => (0b00, 0b10, 1),
            MemOp::Ldrsb(Width::W32) => (0b00, 0b11, 1),
            MemOp::Strh => (0b01, 0b00, 2),
            MemOp::Ldrh => (0b01, 0b01, 2),
            MemOp::Ldrsh(Width::W64) => (0b01, 0b10, 2),
            MemOp::Ldrsh(Width::W32) => (0b01, 0b11, 2),
            MemOp::Str(Width::W32) => (0b10, 0b00, 4),
            MemOp::Ldr(Width::W32) => (0b10, 0b01, 4),
            MemOp::Ldrsw => (0b10, 0b10, 4),
            MemOp::Str(Width::W64) => (0b11, 0b00, 8),
            MemOp::Ldr(Width::W64) => (0b11, 0b01, 8),
        }
    }

    /// Width of the target register `rt`.
    #[inline]
    pub const fn reg_width(self) -> Width {
        match self {
            MemOp::Str(w) | MemOp::Ldr(w) | MemOp::Ldrsb(w) | MemOp::Ldrsh(w) => w,
            MemOp::Strb | MemOp::Ldrb | MemOp::Strh | MemOp::Ldrh => Width::W32,
            MemOp::Ldrsw => Width::W64,
        }
    }

    pub const fn unsigned_mnemonic(self) -> &'static str {
        match self {
            MemOp::Str(_) => "str",
            MemOp::Ldr(_) => "ldr",
            MemOp::Strb => "strb",
            MemOp::Ldrb => "ldrb",
            MemOp::Ldrsb(_) => "ldrsb",
            MemOp::Strh => "strh",
            MemOp::Ldrh => "ldrh",
            MemOp::Ldrsh(_) => "ldrsh",
            MemOp::Ldrsw => "ldrsw",
        }
    }

    pub const fn unscaled_mnemonic(self) -> &'static str {
        match self {
            MemOp::Str(_) => "stur",
            MemOp::Ldr(_) => "ldur",
            MemOp::Strb => "sturb",
            MemOp::Ldrb => "ldurb",
            MemOp::Ldrsb(_) => "ldursb",
            MemOp::Strh => "sturh",
            MemOp::Ldrh => "ldurh",
            MemOp::Ldrsh(_) => "ldursh",
            MemOp::Ldrsw => "ldursw",
        }
    }
}

/// Extension mode for register-offset load/store `[rn, rm{, extend {#shift}}]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegOffsetExtend {
    /// `uxtw` (`wM`, option = 0b010)
    Uxtw,
    /// `lsl` / `uxtx` (`xM`, option = 0b011)
    Lsl,
    /// `sxtw` (`wM`, option = 0b110)
    Sxtw,
    /// `sxtx` (`xM`, option = 0b111)
    Sxtx,
}

impl RegOffsetExtend {
    #[inline]
    pub const fn option_bits(self) -> u32 {
        match self {
            RegOffsetExtend::Uxtw => 0b010,
            RegOffsetExtend::Lsl => 0b011,
            RegOffsetExtend::Sxtw => 0b110,
            RegOffsetExtend::Sxtx => 0b111,
        }
    }
}

/// Shifted-register logical operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogicalOp {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Eon,
    Ands,
    Bics,
}

impl LogicalOp {
    /// `(opc, N)`
    #[inline]
    pub const fn encoding(self) -> (u32, u32) {
        match self {
            LogicalOp::And => (0b00, 0),
            LogicalOp::Bic => (0b00, 1),
            LogicalOp::Orr => (0b01, 0),
            LogicalOp::Orn => (0b01, 1),
            LogicalOp::Eor => (0b10, 0),
            LogicalOp::Eon => (0b10, 1),
            LogicalOp::Ands => (0b11, 0),
            LogicalOp::Bics => (0b11, 1),
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            LogicalOp::And => "and",
            LogicalOp::Bic => "bic",
            LogicalOp::Orr => "orr",
            LogicalOp::Orn => "orn",
            LogicalOp::Eor => "eor",
            LogicalOp::Eon => "eon",
            LogicalOp::Ands => "ands",
            LogicalOp::Bics => "bics",
        }
    }
}

/// Variable shift instruction kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftVarOp {
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
}

impl ShiftVarOp {
    #[inline]
    pub const fn op2(self) -> u32 {
        match self {
            ShiftVarOp::Lslv => 0b00,
            ShiftVarOp::Lsrv => 0b01,
            ShiftVarOp::Asrv => 0b10,
            ShiftVarOp::Rorv => 0b11,
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            ShiftVarOp::Lslv => "lslv",
            ShiftVarOp::Lsrv => "lsrv",
            ShiftVarOp::Asrv => "asrv",
            ShiftVarOp::Rorv => "rorv",
        }
    }
}

/// Bitfield move instruction kind (`sbfm`, `bfm`, `ubfm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitfieldOp {
    Sbfm,
    Bfm,
    Ubfm,
}

impl BitfieldOp {
    #[inline]
    pub const fn opc(self) -> u32 {
        match self {
            BitfieldOp::Sbfm => 0b00,
            BitfieldOp::Bfm => 0b01,
            BitfieldOp::Ubfm => 0b10,
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            BitfieldOp::Sbfm => "sbfm",
            BitfieldOp::Bfm => "bfm",
            BitfieldOp::Ubfm => "ubfm",
        }
    }
}

/// Single-source integer data-processing operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryIntOp {
    Rbit,
    Rev16,
    /// `rev32` (only valid for `Width::W64`).
    Rev32,
    Rev,
    Clz,
}

/// Conditional select operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CselOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

impl CselOp {
    /// `(op, o2)`
    #[inline]
    pub const fn encoding(self) -> (u32, u32) {
        match self {
            CselOp::Csel => (0, 0),
            CselOp::Csinc => (0, 1),
            CselOp::Csinv => (1, 0),
            CselOp::Csneg => (1, 1),
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            CselOp::Csel => "csel",
            CselOp::Csinc => "csinc",
            CselOp::Csinv => "csinv",
            CselOp::Csneg => "csneg",
        }
    }
}

/// Two-source scalar floating-point arithmetic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpBinaryOp {
    Fmul,
    Fdiv,
    Fadd,
    Fsub,
    Fmax,
    Fmin,
    Fmaxnm,
    Fminnm,
}

impl FpBinaryOp {
    #[inline]
    pub const fn opcode(self) -> u32 {
        match self {
            FpBinaryOp::Fmul => 0b0000,
            FpBinaryOp::Fdiv => 0b0001,
            FpBinaryOp::Fadd => 0b0010,
            FpBinaryOp::Fsub => 0b0011,
            FpBinaryOp::Fmax => 0b0100,
            FpBinaryOp::Fmin => 0b0101,
            FpBinaryOp::Fmaxnm => 0b0110,
            FpBinaryOp::Fminnm => 0b0111,
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            FpBinaryOp::Fmul => "fmul",
            FpBinaryOp::Fdiv => "fdiv",
            FpBinaryOp::Fadd => "fadd",
            FpBinaryOp::Fsub => "fsub",
            FpBinaryOp::Fmax => "fmax",
            FpBinaryOp::Fmin => "fmin",
            FpBinaryOp::Fmaxnm => "fmaxnm",
            FpBinaryOp::Fminnm => "fminnm",
        }
    }
}

/// Single-source scalar floating-point operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpUnaryOp {
    Fmov,
    Fabs,
    Fneg,
    Fsqrt,
    Frintn,
    Frintp,
    Frintm,
    Frintz,
    Frinta,
}

impl FpUnaryOp {
    #[inline]
    pub const fn opcode(self) -> u32 {
        match self {
            FpUnaryOp::Fmov => 0b000000,
            FpUnaryOp::Fabs => 0b000001,
            FpUnaryOp::Fneg => 0b000010,
            FpUnaryOp::Fsqrt => 0b000011,
            FpUnaryOp::Frintn => 0b001000,
            FpUnaryOp::Frintp => 0b001001,
            FpUnaryOp::Frintm => 0b001010,
            FpUnaryOp::Frintz => 0b001011,
            FpUnaryOp::Frinta => 0b001100,
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            FpUnaryOp::Fmov => "fmov",
            FpUnaryOp::Fabs => "fabs",
            FpUnaryOp::Fneg => "fneg",
            FpUnaryOp::Fsqrt => "fsqrt",
            FpUnaryOp::Frintn => "frintn",
            FpUnaryOp::Frintp => "frintp",
            FpUnaryOp::Frintm => "frintm",
            FpUnaryOp::Frintz => "frintz",
            FpUnaryOp::Frinta => "frinta",
        }
    }
}

/// AArch64 instruction representation.
///
/// Branch and PC-relative instructions carry their resolved byte or page
/// offsets directly; `Assembler` resolves label targets and patches them into
/// the emitted instruction stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Inst {
    // --- Move wide immediate ---
    Movz {
        w: Width,
        rd: Reg,
        imm16: u16,
        hw: u8,
    },
    Movn {
        w: Width,
        rd: Reg,
        imm16: u16,
        hw: u8,
    },
    Movk {
        w: Width,
        rd: Reg,
        imm16: u16,
        hw: u8,
    },

    // --- Integer Add / Sub ---
    AddSubImm {
        w: Width,
        sub: bool,
        set_flags: bool,
        rd: Reg,
        rn: Reg,
        imm12: u16,
        shift12: bool,
    },
    AddSubShifted {
        w: Width,
        sub: bool,
        set_flags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    },
    AddSubExtended {
        w: Width,
        sub: bool,
        set_flags: bool,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        extend: ExtendKind,
        amount: u8,
    },

    // --- Multiply / Divide ---
    Madd {
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
    },
    Msub {
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
    },
    Smull {
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Umull {
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Smulh {
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Umulh {
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Sdiv {
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Udiv {
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },

    // --- Logical / Shift / Bitfield / Unary ---
    LogicalShifted {
        w: Width,
        op: LogicalOp,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    },
    ShiftVar {
        w: Width,
        op: ShiftVarOp,
        rd: Reg,
        rn: Reg,
        rm: Reg,
    },
    Bitfield {
        w: Width,
        op: BitfieldOp,
        rd: Reg,
        rn: Reg,
        immr: u8,
        imms: u8,
    },
    Extr {
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        lsb: u8,
    },
    UnaryInt {
        w: Width,
        op: UnaryIntOp,
        rd: Reg,
        rn: Reg,
    },

    // --- Conditional Select ---
    Csel {
        w: Width,
        op: CselOp,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        cond: Cond,
    },

    // --- Control Flow ---
    /// PC-relative branch (`offset` in bytes, multiple of 4, signed 28-bit range).
    B {
        offset: i32,
    },
    /// PC-relative branch with link (`offset` in bytes, multiple of 4).
    Bl {
        offset: i32,
    },
    /// Conditional branch (`offset` in bytes, multiple of 4, signed 21-bit range).
    BCond {
        cond: Cond,
        offset: i32,
    },
    /// Compare and branch on zero (`offset` in bytes, multiple of 4).
    Cbz {
        w: Width,
        rt: Reg,
        offset: i32,
    },
    /// Compare and branch on non-zero (`offset` in bytes, multiple of 4).
    Cbnz {
        w: Width,
        rt: Reg,
        offset: i32,
    },
    /// Test bit and branch if zero (`bit` in 0..64, `offset` in bytes, multiple of 4).
    Tbz {
        rt: Reg,
        bit: u8,
        offset: i32,
    },
    /// Test bit and branch if non-zero (`bit` in 0..64, `offset` in bytes, multiple of 4).
    Tbnz {
        rt: Reg,
        bit: u8,
        offset: i32,
    },
    Br {
        rn: Reg,
    },
    Blr {
        rn: Reg,
    },
    Ret {
        rn: Reg,
    },

    // --- System / Barriers ---
    Nop,
    Brk {
        imm16: u16,
    },
    Svc {
        imm16: u16,
    },
    Dmb {
        kind: BarrierKind,
    },
    Dsb {
        kind: BarrierKind,
    },
    Isb,

    // --- PC-relative Addressing ---
    /// `adr rd, #byte_offset` (signed 21-bit byte offset).
    Adr {
        rd: Reg,
        offset: i32,
    },
    /// `adrp rd, #page_offset` (signed 21-bit page offset, i.e. delta in 4KiB pages).
    Adrp {
        rd: Reg,
        page_offset: i32,
    },

    // --- General-Purpose Memory ---
    /// Unsigned scaled immediate offset `[rn, #byte_offset]`.
    MemUnsigned {
        op: MemOp,
        rt: Reg,
        rn: Reg,
        offset: u32,
    },
    /// Unscaled signed 9-bit immediate offset `[rn, #imm9]` (`ldur`/`stur`/etc.).
    MemUnscaled {
        op: MemOp,
        rt: Reg,
        rn: Reg,
        offset: i16,
    },
    /// Register offset `[rn, rm{, extend {#shift}}]`.
    MemRegOffset {
        op: MemOp,
        rt: Reg,
        rn: Reg,
        rm: Reg,
        extend: RegOffsetExtend,
        scaled: bool,
    },
    /// Load/store pair of GP registers (`stp`/`ldp`).
    PairGp {
        w: Width,
        load: bool,
        mode: PairMode,
        rt: Reg,
        rt2: Reg,
        rn: Reg,
        offset: i16,
    },
    /// Load/store pair of FP registers (`stp`/`ldp` for `s` or `d`).
    PairFp {
        w: FpWidth,
        load: bool,
        mode: PairMode,
        rt: VReg,
        rt2: VReg,
        rn: Reg,
        offset: i16,
    },

    // --- Exclusive Load / Store ---
    Ldxr {
        w: Width,
        acquire: bool,
        rt: Reg,
        rn: Reg,
    },
    Stxr {
        w: Width,
        release: bool,
        rs: Reg,
        rt: Reg,
        rn: Reg,
    },

    // --- Floating Point ---
    FpBinary {
        w: FpWidth,
        op: FpBinaryOp,
        rd: VReg,
        rn: VReg,
        rm: VReg,
    },
    Fmadd {
        w: FpWidth,
        rd: VReg,
        rn: VReg,
        rm: VReg,
        ra: VReg,
    },
    FpUnary {
        w: FpWidth,
        op: FpUnaryOp,
        rd: VReg,
        rn: VReg,
    },
    Fcvt {
        dst: FpWidth,
        src: FpWidth,
        rd: VReg,
        rn: VReg,
    },
    Fcmp {
        w: FpWidth,
        rn: VReg,
        rm: VReg,
    },
    FcmpZero {
        w: FpWidth,
        rn: VReg,
    },
    Fcsel {
        w: FpWidth,
        rd: VReg,
        rn: VReg,
        rm: VReg,
        cond: Cond,
    },
    /// Bitwise move from GP register to FP register (`fmov s, w` or `fmov d, x`).
    FmovGpToFp {
        w: FpWidth,
        rd: VReg,
        rn: Reg,
    },
    /// Bitwise move from FP register to GP register (`fmov w, s` or `fmov x, d`).
    FmovFpToGp {
        w: FpWidth,
        rd: Reg,
        rn: VReg,
    },
    /// Signed integer to FP (`scvtf`).
    Scvtf {
        dst: FpWidth,
        src: Width,
        rd: VReg,
        rn: Reg,
    },
    /// Unsigned integer to FP (`ucvtf`).
    Ucvtf {
        dst: FpWidth,
        src: Width,
        rd: VReg,
        rn: Reg,
    },
    /// FP to signed integer, round toward zero (`fcvtzs`).
    Fcvtzs {
        dst: Width,
        src: FpWidth,
        rd: Reg,
        rn: VReg,
    },
    /// FP to unsigned integer, round toward zero (`fcvtzu`).
    Fcvtzu {
        dst: Width,
        src: FpWidth,
        rd: Reg,
        rn: VReg,
    },
    /// Unsigned scaled immediate FP load/store (`ldr`/`str` `s`/`d`).
    MemFpUnsigned {
        w: FpWidth,
        load: bool,
        rt: VReg,
        rn: Reg,
        offset: u32,
    },
    /// Unscaled signed 9-bit immediate FP load/store (`ldur`/`stur` `s`/`d`).
    MemFpUnscaled {
        w: FpWidth,
        load: bool,
        rt: VReg,
        rn: Reg,
        offset: i16,
    },
    /// Register offset FP load/store (`ldr`/`str` `s`/`d` `[rn, rm{, ...}]`).
    MemFpRegOffset {
        w: FpWidth,
        load: bool,
        rt: VReg,
        rn: Reg,
        rm: Reg,
        extend: RegOffsetExtend,
        scaled: bool,
    },
}
