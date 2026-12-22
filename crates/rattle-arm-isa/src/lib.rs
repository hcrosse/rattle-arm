//! Direct AArch64 (ARM64) instruction encoder, label/fixup assembler, and
//! assembly formatter (`--emit-asm`).

pub mod asm;
pub mod encode;
pub mod fmt;
pub mod inst;
pub mod reg;

pub use asm::{AsmError, AssembledCode, Assembler, Label, Reloc, RelocKind};
pub use encode::{
    encode, patch_add_imm12, patch_adr21, patch_adrp21, patch_branch26, patch_cond_branch19,
    patch_tbz14, EncodeError,
};
pub use fmt::{fmt_inst, InstWithLabel};
pub use inst::{
    BitfieldOp, CselOp, FpBinaryOp, FpUnaryOp, Inst, LogicalOp, MemOp, PairMode, RegOffsetExtend,
    ShiftVarOp, UnaryIntOp,
};
pub use reg::{BarrierKind, Cond, ExtendKind, FpWidth, Reg, ShiftKind, VReg, Width};
