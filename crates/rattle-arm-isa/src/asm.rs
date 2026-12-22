use core::fmt;
use std::collections::{HashMap, HashSet};

use crate::encode::{
    encode, patch_adr21, patch_adrp21, patch_branch26, patch_cond_branch19, patch_tbz14,
    EncodeError,
};
use crate::fmt::InstWithLabel;
use crate::inst::{
    BitfieldOp, CselOp, FpBinaryOp, FpUnaryOp, Inst, LogicalOp, MemOp, PairMode, RegOffsetExtend,
    ShiftVarOp, UnaryIntOp,
};
use crate::reg::{BarrierKind, Cond, ExtendKind, FpWidth, Reg, ShiftKind, VReg, Width};

/// Handle to a label managed by an [`Assembler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(u32);

impl Label {
    #[inline]
    pub const fn id(self) -> u32 {
        self.0
    }
}

/// Kind of external/data relocation emitted by [`Assembler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelocKind {
    /// 21-bit 4KiB page delta for `adrp`.
    AdrpPage21,
    /// 12-bit page offset for `add rd, rn, #imm12`.
    AddLo12,
    /// 21-bit PC-relative byte offset for `adr`.
    Adr21,
    /// 26-bit PC-relative instruction offset for `b` / `bl`.
    Branch26,
}

/// Unresolved relocation against a named symbol (e.g. rodata, data, or external function).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reloc {
    /// Byte offset of the 4-byte instruction within `AssembledCode::bytes`.
    pub offset: usize,
    pub kind: RelocKind,
    pub target: String,
    pub addend: i64,
}

/// Error produced during assembly or fixup resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsmError {
    Encode {
        offset: usize,
        error: EncodeError,
    },
    UnboundLabel {
        label: String,
    },
    DuplicateLabelBind {
        label: String,
    },
    DuplicateLabelName {
        name: String,
    },
    InvalidLabel {
        id: u32,
    },
    FixupFailed {
        offset: usize,
        label: String,
        error: EncodeError,
    },
    InvalidAlign {
        align: usize,
    },
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AsmError::Encode { offset, error } => {
                write!(f, "encode error at offset {offset:#x}: {error}")
            }
            AsmError::UnboundLabel { label } => {
                write!(f, "label '{label}' was referenced but never bound")
            }
            AsmError::DuplicateLabelBind { label } => {
                write!(f, "label '{label}' bound more than once")
            }
            AsmError::DuplicateLabelName { name } => write!(f, "duplicate named label '{name}'"),
            AsmError::InvalidLabel { id } => write!(f, "invalid label handle {id}"),
            AsmError::FixupFailed {
                offset,
                label,
                error,
            } => {
                write!(f, "fixup at {offset:#x} to '{label}' failed: {error}")
            }
            AsmError::InvalidAlign { align } => {
                write!(f, "alignment {align} must be a non-zero power of two")
            }
        }
    }
}

impl std::error::Error for AsmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AsmError::Encode { error, .. } | AsmError::FixupFailed { error, .. } => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FixupKind {
    Branch26,
    CondBranch19,
    Tbz14,
    Adr21,
    Adrp21,
}

#[derive(Debug, Clone)]
struct Fixup {
    offset: usize,
    kind: FixupKind,
    target: Label,
}

#[derive(Debug, Clone)]
struct LabelInfo {
    name: String,
    offset: Option<usize>,
}

#[derive(Debug, Clone)]
enum AsmItem {
    Label(String),
    Inst {
        inst: Inst,
        target_label: Option<String>,
    },
    RawBytes(Vec<u8>),
}

/// Finished machine code buffer with resolved label addresses, external
/// relocations, and formatted assembly output.
#[derive(Debug, Clone)]
pub struct AssembledCode {
    /// Little-endian AArch64 machine code (and any inline data).
    pub bytes: Vec<u8>,
    /// Byte offset of every bound label (both named and auto-generated).
    pub labels: HashMap<String, usize>,
    /// Relocations against external/data symbols to be patched by the binary emitter.
    pub relocs: Vec<Reloc>,
    items: Vec<AsmItem>,
}

impl AssembledCode {
    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Render the assembled stream as human-readable AArch64 assembly (`--emit-asm`).
    pub fn to_asm_string(&self) -> String {
        let mut out = String::new();
        for item in &self.items {
            match item {
                AsmItem::Label(name) => {
                    out.push_str(name);
                    out.push_str(":\n");
                }
                AsmItem::Inst { inst, target_label } => {
                    use core::fmt::Write;
                    out.push_str("    ");
                    let _ = writeln!(
                        out,
                        "{}",
                        InstWithLabel {
                            inst,
                            label: target_label.as_deref()
                        }
                    );
                }
                AsmItem::RawBytes(bytes) => {
                    use core::fmt::Write;
                    for chunk in bytes.chunks(8) {
                        out.push_str("    .byte ");
                        for (i, b) in chunk.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            let _ = write!(out, "{b:#04x}");
                        }
                        out.push('\n');
                    }
                }
            }
        }
        out
    }
}

/// Direct AArch64 assembler with label fixups, symbol relocations, and `--emit-asm` formatting.
#[derive(Debug, Default)]
pub struct Assembler {
    bytes: Vec<u8>,
    labels: Vec<LabelInfo>,
    named_labels: HashSet<String>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
    items: Vec<AsmItem>,
    deferred_error: Option<AsmError>,
}

impl Assembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current byte offset in the emitted code buffer.
    #[inline]
    pub fn offset(&self) -> usize {
        self.bytes.len()
    }

    /// Create an anonymous local label (formatted as `.L0`, `.L1`, ...).
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(LabelInfo {
            name: format!(".L{id}"),
            offset: None,
        });
        Label(id)
    }

    /// Create a named label (e.g. function entry point) for clean `--emit-asm` output.
    pub fn new_named_label(&mut self, name: impl Into<String>) -> Label {
        let name = name.into();
        if !self.named_labels.insert(name.clone()) {
            self.record_error(AsmError::DuplicateLabelName { name: name.clone() });
        }
        let id = self.labels.len() as u32;
        self.labels.push(LabelInfo { name, offset: None });
        Label(id)
    }

    /// Bind `label` to the current byte offset.
    pub fn bind(&mut self, label: Label) {
        let offset = self.bytes.len();
        let Some(info) = self.labels.get_mut(label.0 as usize) else {
            self.record_error(AsmError::InvalidLabel { id: label.0 });
            return;
        };
        if info.offset.is_some() {
            let name = info.name.clone();
            self.record_error(AsmError::DuplicateLabelBind { label: name });
            return;
        }
        info.offset = Some(offset);
        self.items.push(AsmItem::Label(info.name.clone()));
    }

    /// Emit a single encoded instruction.
    pub fn emit(&mut self, inst: Inst) {
        self.emit_with_label(inst, None);
    }

    fn emit_with_label(&mut self, inst: Inst, target_label: Option<String>) -> bool {
        let offset = self.bytes.len();
        match encode(&inst) {
            Ok(word) => {
                self.bytes.extend_from_slice(&word.to_le_bytes());
                self.items.push(AsmItem::Inst { inst, target_label });
                true
            }
            Err(error) => {
                self.record_error(AsmError::Encode { offset, error });
                false
            }
        }
    }

    fn emit_sym_reloc(&mut self, inst: Inst, kind: RelocKind, sym: impl Into<String>) {
        let sym = sym.into();
        let offset = self.bytes.len();
        if self.emit_with_label(inst, Some(sym.clone())) {
            self.relocs.push(Reloc {
                offset,
                kind,
                target: sym,
                addend: 0,
            });
        }
    }

    fn emit_fixup(&mut self, inst: Inst, kind: FixupKind, target: Label) {
        let offset = self.bytes.len();
        let label_name = self.labels.get(target.0 as usize).map(|l| l.name.clone());
        if label_name.is_none() {
            self.record_error(AsmError::InvalidLabel { id: target.0 });
            return;
        }
        if self.emit_with_label(inst, label_name) {
            self.fixups.push(Fixup {
                offset,
                kind,
                target,
            });
        }
    }

    /// Record an explicit relocation at `offset`.
    pub fn add_reloc(
        &mut self,
        offset: usize,
        kind: RelocKind,
        target: impl Into<String>,
        addend: i64,
    ) {
        self.relocs.push(Reloc {
            offset,
            kind,
            target: target.into(),
            addend,
        });
    }

    /// Emit raw bytes (for inline constant pools or data).
    pub fn emit_bytes(&mut self, data: &[u8]) {
        if !data.is_empty() {
            self.bytes.extend_from_slice(data);
            self.items.push(AsmItem::RawBytes(data.to_vec()));
        }
    }

    pub fn emit_u32(&mut self, val: u32) {
        self.emit_bytes(&val.to_le_bytes());
    }

    pub fn emit_u64(&mut self, val: u64) {
        self.emit_bytes(&val.to_le_bytes());
    }

    /// Pad the buffer with zero bytes up to `align` (must be a non-zero power of two).
    pub fn align(&mut self, align: usize) {
        if align == 0 || !align.is_power_of_two() {
            self.record_error(AsmError::InvalidAlign { align });
            return;
        }
        let rem = self.bytes.len() & (align - 1);
        if rem != 0 {
            let pad = align - rem;
            self.emit_bytes(&vec![0u8; pad]);
        }
    }

    /// Resolve all internal label fixups assuming `base_vmaddr = 0` and return [`AssembledCode`].
    ///
    /// If the code buffer contains local `adrp` fixups and will be loaded at a non-4KiB-aligned
    /// virtual address, use [`Assembler::finish_at`] with the runtime `code_vmaddr` instead.
    pub fn finish(self) -> Result<AssembledCode, AsmError> {
        self.finish_at(0)
    }

    /// Resolve all internal label fixups using `base_vmaddr` for local `adrp` 4KiB page deltas
    /// and return the finished [`AssembledCode`].
    pub fn finish_at(mut self, base_vmaddr: u64) -> Result<AssembledCode, AsmError> {
        if let Some(err) = self.deferred_error.take() {
            return Err(err);
        }

        for fixup in &self.fixups {
            let info = self
                .labels
                .get(fixup.target.0 as usize)
                .ok_or(AsmError::InvalidLabel { id: fixup.target.0 })?;
            let target_off = info.offset.ok_or_else(|| AsmError::UnboundLabel {
                label: info.name.clone(),
            })?;
            let delta = target_off as i64 - fixup.offset as i64;
            let word = u32::from_le_bytes(
                self.bytes[fixup.offset..fixup.offset + 4]
                    .try_into()
                    .unwrap(),
            );
            let patched = match fixup.kind {
                FixupKind::Branch26 => patch_branch26(word, delta),
                FixupKind::CondBranch19 => patch_cond_branch19(word, delta),
                FixupKind::Tbz14 => patch_tbz14(word, delta),
                FixupKind::Adr21 => patch_adr21(word, delta),
                FixupKind::Adrp21 => {
                    let pc_addr = base_vmaddr.wrapping_add(fixup.offset as u64);
                    let target_addr = base_vmaddr.wrapping_add(target_off as u64);
                    let page_delta = (((target_addr & !0xFFF) as i128 - (pc_addr & !0xFFF) as i128)
                        >> 12) as i64;
                    patch_adrp21(word, page_delta)
                }
            }
            .map_err(|error| AsmError::FixupFailed {
                offset: fixup.offset,
                label: info.name.clone(),
                error,
            })?;
            self.bytes[fixup.offset..fixup.offset + 4].copy_from_slice(&patched.to_le_bytes());
        }

        let mut labels = HashMap::new();
        for info in &self.labels {
            if let Some(off) = info.offset {
                labels.insert(info.name.clone(), off);
            }
        }

        Ok(AssembledCode {
            bytes: self.bytes,
            labels,
            relocs: self.relocs,
            items: self.items,
        })
    }

    fn record_error(&mut self, err: AsmError) {
        if self.deferred_error.is_none() {
            self.deferred_error = Some(err);
        }
    }

    // =========================================================================
    // Moves / Immediates
    // =========================================================================

    pub fn movz(&mut self, w: Width, rd: Reg, imm16: u16, hw: u8) {
        self.emit(Inst::Movz { w, rd, imm16, hw });
    }

    pub fn movn(&mut self, w: Width, rd: Reg, imm16: u16, hw: u8) {
        self.emit(Inst::Movn { w, rd, imm16, hw });
    }

    pub fn movk(&mut self, w: Width, rd: Reg, imm16: u16, hw: u8) {
        self.emit(Inst::Movk { w, rd, imm16, hw });
    }

    /// Register-to-register move (handles `SP` via `add rd, rn, #0` and GP/XZR via `orr`).
    pub fn mov(&mut self, w: Width, rd: Reg, rn: Reg) {
        if rd.is_sp() || rn.is_sp() {
            self.emit(Inst::AddSubImm {
                w,
                sub: false,
                set_flags: false,
                rd,
                rn,
                imm12: 0,
                shift12: false,
            });
        } else {
            self.emit(Inst::LogicalShifted {
                w,
                op: LogicalOp::Orr,
                rd,
                rn: Reg::XZR,
                rm: rn,
                shift: ShiftKind::Lsl,
                amount: 0,
            });
        }
    }

    /// Materialize an arbitrary 64-bit constant using a minimal `movz`/`movn`/`movk` sequence.
    pub fn emit_imm64(&mut self, rd: Reg, val: u64) {
        let chunks = [
            (val & 0xFFFF) as u16,
            ((val >> 16) & 0xFFFF) as u16,
            ((val >> 32) & 0xFFFF) as u16,
            ((val >> 48) & 0xFFFF) as u16,
        ];
        let zeros = chunks.iter().filter(|&&c| c == 0x0000).count();
        let ones = chunks.iter().filter(|&&c| c == 0xFFFF).count();

        if zeros >= ones {
            let mut emitted_first = false;
            for (hw, &chunk) in chunks.iter().enumerate() {
                if chunk != 0 {
                    if !emitted_first {
                        self.movz(Width::W64, rd, chunk, hw as u8);
                        emitted_first = true;
                    } else {
                        self.movk(Width::W64, rd, chunk, hw as u8);
                    }
                }
            }
            if !emitted_first {
                self.movz(Width::W64, rd, 0, 0);
            }
        } else {
            let mut emitted_first = false;
            for (hw, &chunk) in chunks.iter().enumerate() {
                if chunk != 0xFFFF {
                    if !emitted_first {
                        self.movn(Width::W64, rd, !chunk, hw as u8);
                        emitted_first = true;
                    } else {
                        self.movk(Width::W64, rd, chunk, hw as u8);
                    }
                }
            }
            if !emitted_first {
                self.movn(Width::W64, rd, 0, 0);
            }
        }
    }

    /// Materialize an arbitrary 32-bit constant using a minimal `movz`/`movn`/`movk` sequence.
    pub fn emit_imm32(&mut self, rd: Reg, val: u32) {
        let lo = (val & 0xFFFF) as u16;
        let hi = ((val >> 16) & 0xFFFF) as u16;
        if val == 0 {
            self.movz(Width::W32, rd, 0, 0);
        } else if val == u32::MAX {
            self.movn(Width::W32, rd, 0, 0);
        } else if hi == 0 {
            self.movz(Width::W32, rd, lo, 0);
        } else if lo == 0 {
            self.movz(Width::W32, rd, hi, 1);
        } else if hi == 0xFFFF {
            self.movn(Width::W32, rd, !lo, 0);
        } else if lo == 0xFFFF {
            self.movn(Width::W32, rd, !hi, 1);
        } else {
            self.movz(Width::W32, rd, lo, 0);
            self.movk(Width::W32, rd, hi, 1);
        }
    }

    // =========================================================================
    // Integer Arithmetic
    // =========================================================================

    pub fn add_imm(&mut self, w: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        self.emit(Inst::AddSubImm {
            w,
            sub: false,
            set_flags: false,
            rd,
            rn,
            imm12,
            shift12,
        });
    }

    pub fn adds_imm(&mut self, w: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        self.emit(Inst::AddSubImm {
            w,
            sub: false,
            set_flags: true,
            rd,
            rn,
            imm12,
            shift12,
        });
    }

    pub fn sub_imm(&mut self, w: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        self.emit(Inst::AddSubImm {
            w,
            sub: true,
            set_flags: false,
            rd,
            rn,
            imm12,
            shift12,
        });
    }

    pub fn subs_imm(&mut self, w: Width, rd: Reg, rn: Reg, imm12: u16, shift12: bool) {
        self.emit(Inst::AddSubImm {
            w,
            sub: true,
            set_flags: true,
            rd,
            rn,
            imm12,
            shift12,
        });
    }

    pub fn add_reg(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.add_shifted(w, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn sub_reg(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.sub_shifted(w, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn adds_reg(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.adds_shifted(w, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn subs_reg(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.subs_shifted(w, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn add_shifted(
        &mut self,
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    ) {
        self.emit(Inst::AddSubShifted {
            w,
            sub: false,
            set_flags: false,
            rd,
            rn,
            rm,
            shift,
            amount,
        });
    }

    pub fn adds_shifted(
        &mut self,
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    ) {
        self.emit(Inst::AddSubShifted {
            w,
            sub: false,
            set_flags: true,
            rd,
            rn,
            rm,
            shift,
            amount,
        });
    }

    pub fn sub_shifted(
        &mut self,
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    ) {
        self.emit(Inst::AddSubShifted {
            w,
            sub: true,
            set_flags: false,
            rd,
            rn,
            rm,
            shift,
            amount,
        });
    }

    pub fn subs_shifted(
        &mut self,
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    ) {
        self.emit(Inst::AddSubShifted {
            w,
            sub: true,
            set_flags: true,
            rd,
            rn,
            rm,
            shift,
            amount,
        });
    }

    pub fn add_ext(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, extend: ExtendKind, amount: u8) {
        self.emit(Inst::AddSubExtended {
            w,
            sub: false,
            set_flags: false,
            rd,
            rn,
            rm,
            extend,
            amount,
        });
    }

    pub fn adds_ext(
        &mut self,
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        extend: ExtendKind,
        amount: u8,
    ) {
        self.emit(Inst::AddSubExtended {
            w,
            sub: false,
            set_flags: true,
            rd,
            rn,
            rm,
            extend,
            amount,
        });
    }

    pub fn sub_ext(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, extend: ExtendKind, amount: u8) {
        self.emit(Inst::AddSubExtended {
            w,
            sub: true,
            set_flags: false,
            rd,
            rn,
            rm,
            extend,
            amount,
        });
    }

    pub fn subs_ext(
        &mut self,
        w: Width,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        extend: ExtendKind,
        amount: u8,
    ) {
        self.emit(Inst::AddSubExtended {
            w,
            sub: true,
            set_flags: true,
            rd,
            rn,
            rm,
            extend,
            amount,
        });
    }

    pub fn mul(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Madd {
            w,
            rd,
            rn,
            rm,
            ra: Reg::XZR,
        });
    }

    pub fn madd(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(Inst::Madd { w, rd, rn, rm, ra });
    }

    pub fn msub(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(Inst::Msub { w, rd, rn, rm, ra });
    }

    pub fn smull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Smull { rd, rn, rm });
    }

    pub fn umull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Umull { rd, rn, rm });
    }

    pub fn smulh(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Smulh { rd, rn, rm });
    }

    pub fn umulh(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Umulh { rd, rn, rm });
    }

    pub fn sdiv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Sdiv { w, rd, rn, rm });
    }

    pub fn udiv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::Udiv { w, rd, rn, rm });
    }

    pub fn neg(&mut self, w: Width, rd: Reg, rm: Reg) {
        self.sub_shifted(w, rd, Reg::XZR, rm, ShiftKind::Lsl, 0);
    }

    pub fn negs(&mut self, w: Width, rd: Reg, rm: Reg) {
        self.subs_shifted(w, rd, Reg::XZR, rm, ShiftKind::Lsl, 0);
    }

    // =========================================================================
    // Logical / Bitwise / Shifts / Bitfield / Unary
    // =========================================================================

    pub fn and(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::And, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn orr(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::Orr, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn eor(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::Eor, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn orn(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::Orn, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn bic(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::Bic, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn ands(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::Ands, rd, rn, rm, ShiftKind::Lsl, 0);
    }

    pub fn mvn(&mut self, w: Width, rd: Reg, rm: Reg) {
        self.logical_shifted(w, LogicalOp::Orn, rd, Reg::XZR, rm, ShiftKind::Lsl, 0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logical_shifted(
        &mut self,
        w: Width,
        op: LogicalOp,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: ShiftKind,
        amount: u8,
    ) {
        self.emit(Inst::LogicalShifted {
            w,
            op,
            rd,
            rn,
            rm,
            shift,
            amount,
        });
    }

    pub fn lslv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::ShiftVar {
            w,
            op: ShiftVarOp::Lslv,
            rd,
            rn,
            rm,
        });
    }

    pub fn lsrv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::ShiftVar {
            w,
            op: ShiftVarOp::Lsrv,
            rd,
            rn,
            rm,
        });
    }

    pub fn asrv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::ShiftVar {
            w,
            op: ShiftVarOp::Asrv,
            rd,
            rn,
            rm,
        });
    }

    pub fn rorv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(Inst::ShiftVar {
            w,
            op: ShiftVarOp::Rorv,
            rd,
            rn,
            rm,
        });
    }

    pub fn ubfm(&mut self, w: Width, rd: Reg, rn: Reg, immr: u8, imms: u8) {
        self.emit(Inst::Bitfield {
            w,
            op: BitfieldOp::Ubfm,
            rd,
            rn,
            immr,
            imms,
        });
    }

    pub fn sbfm(&mut self, w: Width, rd: Reg, rn: Reg, immr: u8, imms: u8) {
        self.emit(Inst::Bitfield {
            w,
            op: BitfieldOp::Sbfm,
            rd,
            rn,
            immr,
            imms,
        });
    }

    pub fn bfm(&mut self, w: Width, rd: Reg, rn: Reg, immr: u8, imms: u8) {
        self.emit(Inst::Bitfield {
            w,
            op: BitfieldOp::Bfm,
            rd,
            rn,
            immr,
            imms,
        });
    }

    pub fn extr(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, lsb: u8) {
        self.emit(Inst::Extr { w, rd, rn, rm, lsb });
    }

    pub fn lsl_imm(&mut self, w: Width, rd: Reg, rn: Reg, shift: u8) {
        let bits = w.bits();
        if shift >= bits {
            self.record_error(AsmError::Encode {
                offset: self.bytes.len(),
                error: EncodeError::InvalidShift {
                    shift: ShiftKind::Lsl,
                    amount: shift,
                    width: w,
                },
            });
            return;
        }
        let immr = (bits - shift) % bits;
        let imms = bits - 1 - shift;
        self.ubfm(w, rd, rn, immr, imms);
    }

    pub fn lsr_imm(&mut self, w: Width, rd: Reg, rn: Reg, shift: u8) {
        self.ubfm(w, rd, rn, shift, w.bits() - 1);
    }

    pub fn asr_imm(&mut self, w: Width, rd: Reg, rn: Reg, shift: u8) {
        self.sbfm(w, rd, rn, shift, w.bits() - 1);
    }

    pub fn ror_imm(&mut self, w: Width, rd: Reg, rn: Reg, shift: u8) {
        self.extr(w, rd, rn, rn, shift);
    }

    pub fn sxtb(&mut self, w: Width, rd: Reg, rn: Reg) {
        self.sbfm(w, rd, rn, 0, 7);
    }

    pub fn sxth(&mut self, w: Width, rd: Reg, rn: Reg) {
        self.sbfm(w, rd, rn, 0, 15);
    }

    pub fn sxtw(&mut self, rd: Reg, rn: Reg) {
        self.sbfm(Width::W64, rd, rn, 0, 31);
    }

    pub fn uxtb(&mut self, rd: Reg, rn: Reg) {
        self.ubfm(Width::W32, rd, rn, 0, 7);
    }

    pub fn uxth(&mut self, rd: Reg, rn: Reg) {
        self.ubfm(Width::W32, rd, rn, 0, 15);
    }

    fn validate_bitfield_slice(&mut self, w: Width, lsb: u8, width: u8) -> bool {
        let bits = w.bits() as u16;
        if width == 0 || (lsb as u16) + (width as u16) > bits {
            self.record_error(AsmError::Encode {
                offset: self.bytes.len(),
                error: EncodeError::InvalidOperand(
                    "bitfield width must be >= 1 and lsb + width <= register width",
                ),
            });
            return false;
        }
        true
    }

    pub fn bfi(&mut self, w: Width, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        if !self.validate_bitfield_slice(w, lsb, width) {
            return;
        }
        let bits = w.bits();
        let immr = (bits - lsb) % bits;
        let imms = width - 1;
        self.bfm(w, rd, rn, immr, imms);
    }

    pub fn ubfx(&mut self, w: Width, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        if !self.validate_bitfield_slice(w, lsb, width) {
            return;
        }
        self.ubfm(w, rd, rn, lsb, lsb + width - 1);
    }

    pub fn sbfx(&mut self, w: Width, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        if !self.validate_bitfield_slice(w, lsb, width) {
            return;
        }
        self.sbfm(w, rd, rn, lsb, lsb + width - 1);
    }

    pub fn clz(&mut self, w: Width, rd: Reg, rn: Reg) {
        self.emit(Inst::UnaryInt {
            w,
            op: UnaryIntOp::Clz,
            rd,
            rn,
        });
    }

    pub fn rbit(&mut self, w: Width, rd: Reg, rn: Reg) {
        self.emit(Inst::UnaryInt {
            w,
            op: UnaryIntOp::Rbit,
            rd,
            rn,
        });
    }

    pub fn rev(&mut self, w: Width, rd: Reg, rn: Reg) {
        self.emit(Inst::UnaryInt {
            w,
            op: UnaryIntOp::Rev,
            rd,
            rn,
        });
    }

    pub fn rev16(&mut self, w: Width, rd: Reg, rn: Reg) {
        self.emit(Inst::UnaryInt {
            w,
            op: UnaryIntOp::Rev16,
            rd,
            rn,
        });
    }

    pub fn rev32(&mut self, rd: Reg, rn: Reg) {
        self.emit(Inst::UnaryInt {
            w: Width::W64,
            op: UnaryIntOp::Rev32,
            rd,
            rn,
        });
    }

    // =========================================================================
    // Compare & Conditional
    // =========================================================================

    pub fn cmp_imm(&mut self, w: Width, rn: Reg, imm12: u16, shift12: bool) {
        self.subs_imm(w, Reg::XZR, rn, imm12, shift12);
    }

    pub fn cmp_reg(&mut self, w: Width, rn: Reg, rm: Reg) {
        self.subs_reg(w, Reg::XZR, rn, rm);
    }

    pub fn cmn_imm(&mut self, w: Width, rn: Reg, imm12: u16, shift12: bool) {
        self.adds_imm(w, Reg::XZR, rn, imm12, shift12);
    }

    pub fn cmn_reg(&mut self, w: Width, rn: Reg, rm: Reg) {
        self.adds_reg(w, Reg::XZR, rn, rm);
    }

    pub fn tst(&mut self, w: Width, rn: Reg, rm: Reg) {
        self.ands(w, Reg::XZR, rn, rm);
    }

    pub fn csel(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(Inst::Csel {
            w,
            op: CselOp::Csel,
            rd,
            rn,
            rm,
            cond,
        });
    }

    pub fn csinc(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(Inst::Csel {
            w,
            op: CselOp::Csinc,
            rd,
            rn,
            rm,
            cond,
        });
    }

    pub fn csinv(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(Inst::Csel {
            w,
            op: CselOp::Csinv,
            rd,
            rn,
            rm,
            cond,
        });
    }

    pub fn csneg(&mut self, w: Width, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(Inst::Csel {
            w,
            op: CselOp::Csneg,
            rd,
            rn,
            rm,
            cond,
        });
    }

    pub fn cset(&mut self, w: Width, rd: Reg, cond: Cond) {
        if cond == Cond::Al {
            self.record_error(AsmError::Encode {
                offset: self.bytes.len(),
                error: EncodeError::InvalidOperand("cset does not accept Cond::Al"),
            });
            return;
        }
        self.csinc(w, rd, Reg::XZR, Reg::XZR, cond.invert());
    }

    // =========================================================================
    // Control Flow & System
    // =========================================================================

    pub fn b(&mut self, label: Label) {
        self.emit_fixup(Inst::B { offset: 0 }, FixupKind::Branch26, label);
    }

    pub fn bl(&mut self, label: Label) {
        self.emit_fixup(Inst::Bl { offset: 0 }, FixupKind::Branch26, label);
    }

    pub fn b_sym(&mut self, sym: impl Into<String>) {
        self.emit_sym_reloc(Inst::B { offset: 0 }, RelocKind::Branch26, sym);
    }

    pub fn bl_sym(&mut self, sym: impl Into<String>) {
        self.emit_sym_reloc(Inst::Bl { offset: 0 }, RelocKind::Branch26, sym);
    }

    pub fn b_cond(&mut self, cond: Cond, label: Label) {
        self.emit_fixup(
            Inst::BCond { cond, offset: 0 },
            FixupKind::CondBranch19,
            label,
        );
    }

    pub fn cbz(&mut self, w: Width, rt: Reg, label: Label) {
        self.emit_fixup(
            Inst::Cbz { w, rt, offset: 0 },
            FixupKind::CondBranch19,
            label,
        );
    }

    pub fn cbnz(&mut self, w: Width, rt: Reg, label: Label) {
        self.emit_fixup(
            Inst::Cbnz { w, rt, offset: 0 },
            FixupKind::CondBranch19,
            label,
        );
    }

    pub fn tbz(&mut self, rt: Reg, bit: u8, label: Label) {
        self.emit_fixup(Inst::Tbz { rt, bit, offset: 0 }, FixupKind::Tbz14, label);
    }

    pub fn tbnz(&mut self, rt: Reg, bit: u8, label: Label) {
        self.emit_fixup(Inst::Tbnz { rt, bit, offset: 0 }, FixupKind::Tbz14, label);
    }

    pub fn br(&mut self, rn: Reg) {
        self.emit(Inst::Br { rn });
    }

    pub fn blr(&mut self, rn: Reg) {
        self.emit(Inst::Blr { rn });
    }

    pub fn ret(&mut self, rn: Option<Reg>) {
        self.emit(Inst::Ret {
            rn: rn.unwrap_or(Reg::LR),
        });
    }

    pub fn nop(&mut self) {
        self.emit(Inst::Nop);
    }

    pub fn brk(&mut self, imm16: u16) {
        self.emit(Inst::Brk { imm16 });
    }

    pub fn svc(&mut self, imm16: u16) {
        self.emit(Inst::Svc { imm16 });
    }

    pub fn dmb(&mut self, kind: BarrierKind) {
        self.emit(Inst::Dmb { kind });
    }

    pub fn dsb(&mut self, kind: BarrierKind) {
        self.emit(Inst::Dsb { kind });
    }

    pub fn isb(&mut self) {
        self.emit(Inst::Isb);
    }

    // =========================================================================
    // PC-relative Addressing
    // =========================================================================

    pub fn adr(&mut self, rd: Reg, label: Label) {
        self.emit_fixup(Inst::Adr { rd, offset: 0 }, FixupKind::Adr21, label);
    }

    pub fn adrp(&mut self, rd: Reg, label: Label) {
        self.emit_fixup(Inst::Adrp { rd, page_offset: 0 }, FixupKind::Adrp21, label);
    }

    pub fn adr_sym(&mut self, rd: Reg, sym: impl Into<String>) {
        self.emit_sym_reloc(Inst::Adr { rd, offset: 0 }, RelocKind::Adr21, sym);
    }

    /// Emit `adrp rd, sym@PAGE` and record an `AdrpPage21` relocation.
    pub fn adrp_sym(&mut self, rd: Reg, sym: impl Into<String>) {
        self.emit_sym_reloc(
            Inst::Adrp { rd, page_offset: 0 },
            RelocKind::AdrpPage21,
            sym,
        );
    }

    /// Emit `add rd, rn, sym@PAGEOFF` (placeholder imm12 = 0) and record an `AddLo12` relocation.
    pub fn add_sym_lo12(&mut self, rd: Reg, rn: Reg, sym: impl Into<String>) {
        self.emit_sym_reloc(
            Inst::AddSubImm {
                w: Width::W64,
                sub: false,
                set_flags: false,
                rd,
                rn,
                imm12: 0,
                shift12: false,
            },
            RelocKind::AddLo12,
            sym,
        );
    }

    // =========================================================================
    // Memory Load / Store
    // =========================================================================

    pub fn ldr(&mut self, w: Width, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Ldr(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn str(&mut self, w: Width, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Str(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn ldrb(&mut self, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Ldrb,
            rt,
            rn,
            offset,
        });
    }

    pub fn strb(&mut self, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Strb,
            rt,
            rn,
            offset,
        });
    }

    pub fn ldrh(&mut self, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Ldrh,
            rt,
            rn,
            offset,
        });
    }

    pub fn strh(&mut self, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Strh,
            rt,
            rn,
            offset,
        });
    }

    pub fn ldrsb(&mut self, w: Width, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Ldrsb(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn ldrsh(&mut self, w: Width, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Ldrsh(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn ldrsw(&mut self, rt: Reg, rn: Reg, offset: u32) {
        self.emit(Inst::MemUnsigned {
            op: MemOp::Ldrsw,
            rt,
            rn,
            offset,
        });
    }

    pub fn ldur(&mut self, w: Width, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Ldr(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn stur(&mut self, w: Width, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Str(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn ldurb(&mut self, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Ldrb,
            rt,
            rn,
            offset,
        });
    }

    pub fn sturb(&mut self, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Strb,
            rt,
            rn,
            offset,
        });
    }

    pub fn ldurh(&mut self, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Ldrh,
            rt,
            rn,
            offset,
        });
    }

    pub fn sturh(&mut self, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Strh,
            rt,
            rn,
            offset,
        });
    }

    pub fn ldursb(&mut self, w: Width, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Ldrsb(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn ldursh(&mut self, w: Width, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Ldrsh(w),
            rt,
            rn,
            offset,
        });
    }

    pub fn ldursw(&mut self, rt: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::MemUnscaled {
            op: MemOp::Ldrsw,
            rt,
            rn,
            offset,
        });
    }

    pub fn mem_reg_offset(
        &mut self,
        op: MemOp,
        rt: Reg,
        rn: Reg,
        rm: Reg,
        extend: RegOffsetExtend,
        scaled: bool,
    ) {
        self.emit(Inst::MemRegOffset {
            op,
            rt,
            rn,
            rm,
            extend,
            scaled,
        });
    }

    pub fn ldr_reg(&mut self, w: Width, rt: Reg, rn: Reg, rm: Reg) {
        self.mem_reg_offset(MemOp::Ldr(w), rt, rn, rm, RegOffsetExtend::Lsl, false);
    }

    pub fn str_reg(&mut self, w: Width, rt: Reg, rn: Reg, rm: Reg) {
        self.mem_reg_offset(MemOp::Str(w), rt, rn, rm, RegOffsetExtend::Lsl, false);
    }

    pub fn stp(&mut self, w: Width, mode: PairMode, rt: Reg, rt2: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::PairGp {
            w,
            load: false,
            mode,
            rt,
            rt2,
            rn,
            offset,
        });
    }

    pub fn ldp(&mut self, w: Width, mode: PairMode, rt: Reg, rt2: Reg, rn: Reg, offset: i16) {
        self.emit(Inst::PairGp {
            w,
            load: true,
            mode,
            rt,
            rt2,
            rn,
            offset,
        });
    }

    pub fn stp_fp(
        &mut self,
        w: FpWidth,
        mode: PairMode,
        rt: VReg,
        rt2: VReg,
        rn: Reg,
        offset: i16,
    ) {
        self.emit(Inst::PairFp {
            w,
            load: false,
            mode,
            rt,
            rt2,
            rn,
            offset,
        });
    }

    pub fn ldp_fp(
        &mut self,
        w: FpWidth,
        mode: PairMode,
        rt: VReg,
        rt2: VReg,
        rn: Reg,
        offset: i16,
    ) {
        self.emit(Inst::PairFp {
            w,
            load: true,
            mode,
            rt,
            rt2,
            rn,
            offset,
        });
    }

    pub fn ldxr(&mut self, w: Width, rt: Reg, rn: Reg) {
        self.emit(Inst::Ldxr {
            w,
            acquire: false,
            rt,
            rn,
        });
    }

    pub fn ldaxr(&mut self, w: Width, rt: Reg, rn: Reg) {
        self.emit(Inst::Ldxr {
            w,
            acquire: true,
            rt,
            rn,
        });
    }

    pub fn stxr(&mut self, w: Width, rs: Reg, rt: Reg, rn: Reg) {
        self.emit(Inst::Stxr {
            w,
            release: false,
            rs,
            rt,
            rn,
        });
    }

    pub fn stlxr(&mut self, w: Width, rs: Reg, rt: Reg, rn: Reg) {
        self.emit(Inst::Stxr {
            w,
            release: true,
            rs,
            rt,
            rn,
        });
    }

    // =========================================================================
    // Floating Point
    // =========================================================================

    pub fn fadd(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fadd,
            rd,
            rn,
            rm,
        });
    }

    pub fn fsub(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fsub,
            rd,
            rn,
            rm,
        });
    }

    pub fn fmul(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fmul,
            rd,
            rn,
            rm,
        });
    }

    pub fn fdiv(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fdiv,
            rd,
            rn,
            rm,
        });
    }

    pub fn fmin(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fmin,
            rd,
            rn,
            rm,
        });
    }

    pub fn fmax(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fmax,
            rd,
            rn,
            rm,
        });
    }

    pub fn fminnm(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fminnm,
            rd,
            rn,
            rm,
        });
    }

    pub fn fmaxnm(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg) {
        self.emit(Inst::FpBinary {
            w,
            op: FpBinaryOp::Fmaxnm,
            rd,
            rn,
            rm,
        });
    }

    pub fn fmadd(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg, ra: VReg) {
        self.emit(Inst::Fmadd { w, rd, rn, rm, ra });
    }

    pub fn fmov(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Fmov,
            rd,
            rn,
        });
    }

    pub fn fabs(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Fabs,
            rd,
            rn,
        });
    }

    pub fn fneg(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Fneg,
            rd,
            rn,
        });
    }

    pub fn fsqrt(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Fsqrt,
            rd,
            rn,
        });
    }

    pub fn frintn(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Frintn,
            rd,
            rn,
        });
    }

    pub fn frintz(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Frintz,
            rd,
            rn,
        });
    }

    pub fn frintp(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Frintp,
            rd,
            rn,
        });
    }

    pub fn frintm(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Frintm,
            rd,
            rn,
        });
    }

    pub fn frinta(&mut self, w: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::FpUnary {
            w,
            op: FpUnaryOp::Frinta,
            rd,
            rn,
        });
    }

    pub fn fcvt(&mut self, dst: FpWidth, src: FpWidth, rd: VReg, rn: VReg) {
        self.emit(Inst::Fcvt { dst, src, rd, rn });
    }

    pub fn fcmp(&mut self, w: FpWidth, rn: VReg, rm: VReg) {
        self.emit(Inst::Fcmp { w, rn, rm });
    }

    pub fn fcmp_zero(&mut self, w: FpWidth, rn: VReg) {
        self.emit(Inst::FcmpZero { w, rn });
    }

    pub fn fcsel(&mut self, w: FpWidth, rd: VReg, rn: VReg, rm: VReg, cond: Cond) {
        self.emit(Inst::Fcsel {
            w,
            rd,
            rn,
            rm,
            cond,
        });
    }

    pub fn fmov_gp_to_fp(&mut self, w: FpWidth, rd: VReg, rn: Reg) {
        self.emit(Inst::FmovGpToFp { w, rd, rn });
    }

    pub fn fmov_fp_to_gp(&mut self, w: FpWidth, rd: Reg, rn: VReg) {
        self.emit(Inst::FmovFpToGp { w, rd, rn });
    }

    pub fn scvtf(&mut self, dst: FpWidth, src: Width, rd: VReg, rn: Reg) {
        self.emit(Inst::Scvtf { dst, src, rd, rn });
    }

    pub fn ucvtf(&mut self, dst: FpWidth, src: Width, rd: VReg, rn: Reg) {
        self.emit(Inst::Ucvtf { dst, src, rd, rn });
    }

    pub fn fcvtzs(&mut self, dst: Width, src: FpWidth, rd: Reg, rn: VReg) {
        self.emit(Inst::Fcvtzs { dst, src, rd, rn });
    }

    pub fn fcvtzu(&mut self, dst: Width, src: FpWidth, rd: Reg, rn: VReg) {
        self.emit(Inst::Fcvtzu { dst, src, rd, rn });
    }

    pub fn ldr_fp(&mut self, w: FpWidth, rt: VReg, rn: Reg, offset: u32) {
        self.emit(Inst::MemFpUnsigned {
            w,
            load: true,
            rt,
            rn,
            offset,
        });
    }

    pub fn str_fp(&mut self, w: FpWidth, rt: VReg, rn: Reg, offset: u32) {
        self.emit(Inst::MemFpUnsigned {
            w,
            load: false,
            rt,
            rn,
            offset,
        });
    }

    pub fn ldur_fp(&mut self, w: FpWidth, rt: VReg, rn: Reg, offset: i16) {
        self.emit(Inst::MemFpUnscaled {
            w,
            load: true,
            rt,
            rn,
            offset,
        });
    }

    pub fn stur_fp(&mut self, w: FpWidth, rt: VReg, rn: Reg, offset: i16) {
        self.emit(Inst::MemFpUnscaled {
            w,
            load: false,
            rt,
            rn,
            offset,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mem_fp_reg_offset(
        &mut self,
        w: FpWidth,
        load: bool,
        rt: VReg,
        rn: Reg,
        rm: Reg,
        extend: RegOffsetExtend,
        scaled: bool,
    ) {
        self.emit(Inst::MemFpRegOffset {
            w,
            load,
            rt,
            rn,
            rm,
            extend,
            scaled,
        });
    }
}
