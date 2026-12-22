use core::fmt;

/// Operand width for general-purpose integer instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Width {
    W32,
    W64,
}

impl Width {
    #[inline]
    pub const fn sf(self) -> u32 {
        match self {
            Width::W32 => 0,
            Width::W64 => 1,
        }
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        match self {
            Width::W32 => 32,
            Width::W64 => 64,
        }
    }
}

/// Operand width for scalar floating-point instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpWidth {
    /// Single-precision (`s0..s31`, IEEE 754 binary32).
    F32,
    /// Double-precision (`d0..d31`, IEEE 754 binary64).
    F64,
}

impl FpWidth {
    #[inline]
    pub const fn ftype(self) -> u32 {
        match self {
            FpWidth::F32 => 0b00,
            FpWidth::F64 => 0b01,
        }
    }

    #[inline]
    pub const fn byte_size(self) -> u32 {
        match self {
            FpWidth::F32 => 4,
            FpWidth::F64 => 8,
        }
    }
}

/// AArch64 general-purpose register (`x0..=x30`, `xzr`, or `sp`).
///
/// `XZR` and `SP` are distinct values even though both encode to register field
/// `31`. The encoder validates whether a given operand position accepts `SP` or
/// `XZR`, and the formatter prints `sp`/`wsp` vs `xzr`/`wzr` accordingly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Reg(u8);

impl Reg {
    pub const X0: Reg = Reg(0);
    pub const X1: Reg = Reg(1);
    pub const X2: Reg = Reg(2);
    pub const X3: Reg = Reg(3);
    pub const X4: Reg = Reg(4);
    pub const X5: Reg = Reg(5);
    pub const X6: Reg = Reg(6);
    pub const X7: Reg = Reg(7);
    pub const X8: Reg = Reg(8);
    pub const X9: Reg = Reg(9);
    pub const X10: Reg = Reg(10);
    pub const X11: Reg = Reg(11);
    pub const X12: Reg = Reg(12);
    pub const X13: Reg = Reg(13);
    pub const X14: Reg = Reg(14);
    pub const X15: Reg = Reg(15);
    pub const X16: Reg = Reg(16);
    pub const X17: Reg = Reg(17);
    pub const X18: Reg = Reg(18);
    pub const X19: Reg = Reg(19);
    pub const X20: Reg = Reg(20);
    pub const X21: Reg = Reg(21);
    pub const X22: Reg = Reg(22);
    pub const X23: Reg = Reg(23);
    pub const X24: Reg = Reg(24);
    pub const X25: Reg = Reg(25);
    pub const X26: Reg = Reg(26);
    pub const X27: Reg = Reg(27);
    pub const X28: Reg = Reg(28);
    pub const X29: Reg = Reg(29);
    pub const X30: Reg = Reg(30);

    /// Frame pointer (`x29`).
    pub const FP: Reg = Reg::X29;
    /// Link register (`x30`).
    pub const LR: Reg = Reg::X30;
    /// Zero register (`xzr` / `wzr`, encodes as 31).
    pub const XZR: Reg = Reg(31);
    /// Stack pointer (`sp` / `wsp`, encodes as 31).
    pub const SP: Reg = Reg(32);

    /// Create a general-purpose register `x0..=x30`. Returns `None` for `n > 30`.
    #[inline]
    pub const fn new(n: u8) -> Option<Reg> {
        if n <= 30 {
            Some(Reg(n))
        } else {
            None
        }
    }

    /// 5-bit architectural register number (`0..=31`).
    #[inline]
    pub const fn code(self) -> u32 {
        if self.0 == 32 {
            31
        } else {
            self.0 as u32
        }
    }

    #[inline]
    pub const fn is_sp(self) -> bool {
        self.0 == 32
    }

    #[inline]
    pub const fn is_zr(self) -> bool {
        self.0 == 31
    }

    /// Format this register at the given width (`xN`/`xzr`/`sp` or `wN`/`wzr`/`wsp`).
    pub fn fmt_width(self, w: Width) -> RegDisplay {
        RegDisplay {
            reg: self,
            width: w,
        }
    }
}

/// Display adapter for a `Reg` at a specific `Width`.
#[derive(Debug, Clone, Copy)]
pub struct RegDisplay {
    reg: Reg,
    width: Width,
}

impl fmt::Display for RegDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.reg.0, self.width) {
            (31, Width::W64) => f.write_str("xzr"),
            (31, Width::W32) => f.write_str("wzr"),
            (32, Width::W64) => f.write_str("sp"),
            (32, Width::W32) => f.write_str("wsp"),
            (n, Width::W64) => write!(f, "x{n}"),
            (n, Width::W32) => write!(f, "w{n}"),
        }
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_width(Width::W64).fmt(f)
    }
}

/// AArch64 SIMD/floating-point register (`v0..=v31`, viewed as `sN` or `dN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VReg(u8);

impl VReg {
    pub const V0: VReg = VReg(0);
    pub const V1: VReg = VReg(1);
    pub const V2: VReg = VReg(2);
    pub const V3: VReg = VReg(3);
    pub const V4: VReg = VReg(4);
    pub const V5: VReg = VReg(5);
    pub const V6: VReg = VReg(6);
    pub const V7: VReg = VReg(7);
    pub const V8: VReg = VReg(8);
    pub const V9: VReg = VReg(9);
    pub const V10: VReg = VReg(10);
    pub const V11: VReg = VReg(11);
    pub const V12: VReg = VReg(12);
    pub const V13: VReg = VReg(13);
    pub const V14: VReg = VReg(14);
    pub const V15: VReg = VReg(15);
    pub const V16: VReg = VReg(16);
    pub const V17: VReg = VReg(17);
    pub const V18: VReg = VReg(18);
    pub const V19: VReg = VReg(19);
    pub const V20: VReg = VReg(20);
    pub const V21: VReg = VReg(21);
    pub const V22: VReg = VReg(22);
    pub const V23: VReg = VReg(23);
    pub const V24: VReg = VReg(24);
    pub const V25: VReg = VReg(25);
    pub const V26: VReg = VReg(26);
    pub const V27: VReg = VReg(27);
    pub const V28: VReg = VReg(28);
    pub const V29: VReg = VReg(29);
    pub const V30: VReg = VReg(30);
    pub const V31: VReg = VReg(31);

    /// Create a SIMD/FP register `v0..=v31`. Returns `None` for `n > 31`.
    #[inline]
    pub const fn new(n: u8) -> Option<VReg> {
        if n <= 31 {
            Some(VReg(n))
        } else {
            None
        }
    }

    #[inline]
    pub const fn code(self) -> u32 {
        self.0 as u32
    }

    pub fn fmt_width(self, w: FpWidth) -> VRegDisplay {
        VRegDisplay {
            reg: self,
            width: w,
        }
    }
}

/// Display adapter for a `VReg` at a specific `FpWidth` (`sN` or `dN`).
#[derive(Debug, Clone, Copy)]
pub struct VRegDisplay {
    reg: VReg,
    width: FpWidth,
}

impl fmt::Display for VRegDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.width {
            FpWidth::F32 => write!(f, "s{}", self.reg.0),
            FpWidth::F64 => write!(f, "d{}", self.reg.0),
        }
    }
}

impl fmt::Display for VReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "d{}", self.0)
    }
}

/// AArch64 condition codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Cond {
    Eq = 0b0000,
    Ne = 0b0001,
    Hs = 0b0010,
    Lo = 0b0011,
    Mi = 0b0100,
    Pl = 0b0101,
    Vs = 0b0110,
    Vc = 0b0111,
    Hi = 0b1000,
    Ls = 0b1001,
    Ge = 0b1010,
    Lt = 0b1011,
    Gt = 0b1100,
    Le = 0b1101,
    Al = 0b1110,
}

impl Cond {
    /// Unsigned higher or same (carry set), alias for `Hs`.
    pub const CS: Cond = Cond::Hs;
    /// Unsigned lower (carry clear), alias for `Lo`.
    pub const CC: Cond = Cond::Lo;

    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Return the logical inverse condition (used by `cset` and branch inversion).
    #[inline]
    pub const fn invert(self) -> Cond {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Hs => Cond::Lo,
            Cond::Lo => Cond::Hs,
            Cond::Mi => Cond::Pl,
            Cond::Pl => Cond::Mi,
            Cond::Vs => Cond::Vc,
            Cond::Vc => Cond::Vs,
            Cond::Hi => Cond::Ls,
            Cond::Ls => Cond::Hi,
            Cond::Ge => Cond::Lt,
            Cond::Lt => Cond::Ge,
            Cond::Gt => Cond::Le,
            Cond::Le => Cond::Gt,
            Cond::Al => Cond::Al,
        }
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            Cond::Eq => "eq",
            Cond::Ne => "ne",
            Cond::Hs => "hs",
            Cond::Lo => "lo",
            Cond::Mi => "mi",
            Cond::Pl => "pl",
            Cond::Vs => "vs",
            Cond::Vc => "vc",
            Cond::Hi => "hi",
            Cond::Ls => "ls",
            Cond::Ge => "ge",
            Cond::Lt => "lt",
            Cond::Gt => "gt",
            Cond::Le => "le",
            Cond::Al => "al",
        }
    }
}

impl fmt::Display for Cond {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

/// Shift operation for shifted-register ALU instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShiftKind {
    Lsl = 0b00,
    Lsr = 0b01,
    Asr = 0b10,
    Ror = 0b11,
}

impl ShiftKind {
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            ShiftKind::Lsl => "lsl",
            ShiftKind::Lsr => "lsr",
            ShiftKind::Asr => "asr",
            ShiftKind::Ror => "ror",
        }
    }
}

/// Register extension kind for extended-register ADD/SUB and register-offset loads/stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExtendKind {
    Uxtb = 0b000,
    Uxth = 0b001,
    Uxtw = 0b010,
    Uxtx = 0b011,
    Sxtb = 0b100,
    Sxth = 0b101,
    Sxtw = 0b110,
    Sxtx = 0b111,
}

impl ExtendKind {
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            ExtendKind::Uxtb => "uxtb",
            ExtendKind::Uxth => "uxth",
            ExtendKind::Uxtw => "uxtw",
            ExtendKind::Uxtx => "uxtx",
            ExtendKind::Sxtb => "sxtb",
            ExtendKind::Sxth => "sxth",
            ExtendKind::Sxtw => "sxtw",
            ExtendKind::Sxtx => "sxtx",
        }
    }

    /// True if `rm` is formatted as a 64-bit register (`xN`) rather than 32-bit (`wN`).
    #[inline]
    pub const fn is_64bit_src(self) -> bool {
        matches!(self, ExtendKind::Uxtx | ExtendKind::Sxtx)
    }
}

/// Memory barrier shareability domain for `dmb` / `dsb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BarrierKind {
    Oshld = 0b0001,
    Oshst = 0b0010,
    Osh = 0b0011,
    Nshld = 0b0101,
    Nshst = 0b0110,
    Nsh = 0b0111,
    Ishld = 0b1001,
    Ishst = 0b1010,
    Ish = 0b1011,
    Ld = 0b1101,
    St = 0b1110,
    Sy = 0b1111,
}

impl BarrierKind {
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            BarrierKind::Oshld => "oshld",
            BarrierKind::Oshst => "oshst",
            BarrierKind::Osh => "osh",
            BarrierKind::Nshld => "nshld",
            BarrierKind::Nshst => "nshst",
            BarrierKind::Nsh => "nsh",
            BarrierKind::Ishld => "ishld",
            BarrierKind::Ishst => "ishst",
            BarrierKind::Ish => "ish",
            BarrierKind::Ld => "ld",
            BarrierKind::St => "st",
            BarrierKind::Sy => "sy",
        }
    }
}
