//! End-to-end Rattle MIR -> direct AArch64 machine code compiler for macOS ARM64 (Mach-O)
//! and Linux ARM64 (static ELF64).

mod abi;
mod lower;
mod runtime;
mod syscall;

use std::collections::HashMap;
use std::fmt;

use rattle_arm_bin::{emit_executable, BinaryImage, EmitError, LayoutPlan, TargetOs};
use rattle_arm_isa::{
    patch_add_imm12, patch_adr21, patch_adrp21, patch_branch26, AsmError, EncodeError, RelocKind,
};
use rattle_arm_mir::{parse_and_decode, LayoutEngine, LayoutError, MirError, MirProgram};

/// Compilation options for `rattle-arm-codegen`.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Target OS and executable format (`DarwinArm64` or `LinuxArm64`).
    pub target: TargetOs,
    /// Name of the Rattle entry point function (default `"main"`).
    pub entry: String,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target: TargetOs::DarwinArm64,
            entry: "main".to_string(),
        }
    }
}

impl CompileOptions {
    pub fn for_target(target: TargetOs) -> Self {
        Self {
            target,
            entry: "main".to_string(),
        }
    }

    pub fn entry(mut self, entry: impl Into<String>) -> Self {
        self.entry = entry.into();
        self
    }
}

/// Complete compiled AArch64 executable artifact and diagnostics.
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    /// Ready-to-run Mach-O (macOS ARM64) or static ELF64 (Linux ARM64) executable bytes.
    pub executable: Vec<u8>,
    /// Final patched AArch64 machine code section bytes.
    pub code: Vec<u8>,
    /// Read-only static data section bytes.
    pub rodata: Vec<u8>,
    /// Mutable initialized static data section bytes.
    pub data: Vec<u8>,
    /// Computed executable virtual-memory layout plan.
    pub layout_plan: LayoutPlan,
    /// Human-readable AArch64 assembly listing (`--emit-asm`).
    pub asm_text: String,
    /// Map from emitted symbol/label name to byte offset in `code`.
    pub labels: HashMap<String, usize>,
}

/// Summary of a MIR program for `rattle-arm inspect`.
#[derive(Debug, Clone)]
pub struct ProgramSummary {
    pub types: Vec<TypeSummary>,
    pub functions: Vec<FunctionSummary>,
    pub statics_count: usize,
    pub impls_count: usize,
}

#[derive(Debug, Clone)]
pub struct TypeSummary {
    pub id: u64,
    pub name: String,
    pub variants: usize,
    pub size: Option<u64>,
    pub align: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct FunctionSummary {
    pub id: u64,
    pub name: String,
    pub param_count: usize,
    pub local_count: usize,
    pub generic_params: u64,
    pub stmt_count: usize,
}

/// Errors produced during MIR lowering, relocation patching, or executable emission.
#[derive(Debug)]
pub enum CodegenError {
    Mir(MirError),
    Layout(LayoutError),
    Asm(AsmError),
    Emit(EmitError),
    Encode(EncodeError),
    EntryNotFound(String),
    UnknownFunction(u64),
    InvalidLocal(u64),
    UnresolvedSymbol(String),
    UnsupportedSyscall { target: TargetOs, name: String },
    FrameOverflow,
    Unsupported(String),
}

impl From<MirError> for CodegenError {
    fn from(e: MirError) -> Self {
        CodegenError::Mir(e)
    }
}

impl From<LayoutError> for CodegenError {
    fn from(e: LayoutError) -> Self {
        CodegenError::Layout(e)
    }
}

impl From<AsmError> for CodegenError {
    fn from(e: AsmError) -> Self {
        CodegenError::Asm(e)
    }
}

impl From<EmitError> for CodegenError {
    fn from(e: EmitError) -> Self {
        CodegenError::Emit(e)
    }
}

impl From<EncodeError> for CodegenError {
    fn from(e: EncodeError) -> Self {
        CodegenError::Encode(e)
    }
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodegenError::Mir(e) => write!(f, "MIR error: {e}"),
            CodegenError::Layout(e) => write!(f, "layout error: {e}"),
            CodegenError::Asm(e) => write!(f, "assembler error: {e}"),
            CodegenError::Emit(e) => write!(f, "binary emit error: {e}"),
            CodegenError::Encode(e) => write!(f, "instruction patch error: {e}"),
            CodegenError::EntryNotFound(name) => {
                write!(f, "entry function '{name}' not found in MIR program")
            }
            CodegenError::UnknownFunction(id) => write!(f, "unknown MIR function id {id}"),
            CodegenError::InvalidLocal(idx) => write!(f, "invalid MIR local index {idx}"),
            CodegenError::UnresolvedSymbol(sym) => {
                write!(f, "unresolved relocation target symbol '{sym}'")
            }
            CodegenError::UnsupportedSyscall { target, name } => {
                write!(f, "unsupported syscall '{name}' for target {target:?}")
            }
            CodegenError::FrameOverflow => write!(f, "stack frame size overflowed u64"),
            CodegenError::Unsupported(msg) => write!(f, "unsupported MIR construct: {msg}"),
        }
    }
}

impl std::error::Error for CodegenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CodegenError::Mir(e) => Some(e),
            CodegenError::Layout(e) => Some(e),
            CodegenError::Asm(e) => Some(e),
            CodegenError::Emit(e) => Some(e),
            CodegenError::Encode(e) => Some(e),
            _ => None,
        }
    }
}

/// Compile a decoded `MirProgram` directly into a runnable AArch64 executable.
pub fn compile_program(
    program: &MirProgram,
    options: &CompileOptions,
) -> Result<CompiledArtifact, CodegenError> {
    let mut lowered = lower::lower_program(program, options)?;
    let asm_text = lowered.assembled.to_asm_string();

    let plan = LayoutPlan::compute(
        options.target,
        lowered.assembled.bytes.len(),
        lowered.rodata.len(),
        lowered.data.len(),
        lowered.bss_size,
    )?;

    // Build complete symbol -> runtime virtual address map.
    let mut sym_vmaddrs: HashMap<String, u64> = HashMap::new();
    for (name, &off) in &lowered.assembled.labels {
        let va = plan
            .code_vmaddr
            .checked_add(off as u64)
            .ok_or(CodegenError::Emit(EmitError::LayoutOverflow))?;
        sym_vmaddrs.insert(name.clone(), va);
    }
    for (name, &off) in &lowered.rodata_syms {
        let va = plan
            .rodata_vmaddr
            .checked_add(off)
            .ok_or(CodegenError::Emit(EmitError::LayoutOverflow))?;
        sym_vmaddrs.insert(name.clone(), va);
    }
    for (name, &off) in &lowered.data_syms {
        let va = plan
            .data_vmaddr
            .checked_add(off)
            .ok_or(CodegenError::Emit(EmitError::LayoutOverflow))?;
        sym_vmaddrs.insert(name.clone(), va);
    }

    // Patch all symbol relocations against the exact target LayoutPlan addresses.
    for reloc in &lowered.assembled.relocs {
        let base_va = sym_vmaddrs
            .get(&reloc.target)
            .copied()
            .ok_or_else(|| CodegenError::UnresolvedSymbol(reloc.target.clone()))?;
        let target_va = u64::try_from(base_va as i128 + reloc.addend as i128)
            .map_err(|_| CodegenError::Emit(EmitError::LayoutOverflow))?;
        let pc_va = plan
            .code_vmaddr
            .checked_add(reloc.offset as u64)
            .ok_or(CodegenError::Emit(EmitError::LayoutOverflow))?;

        let word = u32::from_le_bytes(
            lowered.assembled.bytes[reloc.offset..reloc.offset + 4]
                .try_into()
                .unwrap(),
        );
        let patched = match reloc.kind {
            RelocKind::AdrpPage21 => {
                let page_delta =
                    i64::try_from(((target_va & !0xFFF) as i128 - (pc_va & !0xFFF) as i128) >> 12)
                        .map_err(|_| CodegenError::Emit(EmitError::LayoutOverflow))?;
                patch_adrp21(word, page_delta)?
            }
            RelocKind::AddLo12 => {
                let lo12 = (target_va & 0xFFF) as u16;
                patch_add_imm12(word, lo12)?
            }
            RelocKind::Adr21 => {
                let delta = i64::try_from(target_va as i128 - pc_va as i128)
                    .map_err(|_| CodegenError::Emit(EmitError::LayoutOverflow))?;
                patch_adr21(word, delta)?
            }
            RelocKind::Branch26 => {
                let delta = i64::try_from(target_va as i128 - pc_va as i128)
                    .map_err(|_| CodegenError::Emit(EmitError::LayoutOverflow))?;
                patch_branch26(word, delta)?
            }
        };
        lowered.assembled.bytes[reloc.offset..reloc.offset + 4]
            .copy_from_slice(&patched.to_le_bytes());
    }

    let image = BinaryImage {
        code: lowered.assembled.bytes,
        rodata: lowered.rodata,
        data: lowered.data,
        bss_size: lowered.bss_size,
        entry_offset: 0,
    };
    let executable = emit_executable(options.target, &image)?;

    Ok(CompiledArtifact {
        executable,
        code: image.code,
        rodata: image.rodata,
        data: image.data,
        layout_plan: plan,
        asm_text,
        labels: lowered.assembled.labels,
    })
}

/// Parse a raw AnTT MIR string (`--from-mir`) and compile it directly into a runnable executable.
pub fn compile_mir_str(
    mir_text: &str,
    options: &CompileOptions,
) -> Result<CompiledArtifact, CodegenError> {
    let program = parse_and_decode(mir_text)?;
    compile_program(&program, options)
}

/// Inspect a decoded `MirProgram` and summarize its types, layouts, and functions.
pub fn inspect_program(program: &MirProgram) -> Result<ProgramSummary, CodegenError> {
    let resolved_types = abi::resolve_program_types(program)?;
    let mut layouts = LayoutEngine::new(&resolved_types);

    let mut types = Vec::with_capacity(program.types.len());
    let mut type_ids: Vec<u64> = program.types.keys().copied().collect();
    type_ids.sort_unstable();
    for id in type_ids {
        let td = &program.types[&id];
        let name = td.name.clone().unwrap_or_else(|| format!("type_{id}"));
        let (size, align) = if td.generics.parameter_count == 0 {
            match layouts.layout_of(&rattle_arm_mir::Ty::Named(id)) {
                Ok(l) => (Some(l.size), Some(l.align)),
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        };
        types.push(TypeSummary {
            id,
            name,
            variants: td.variants.len(),
            size,
            align,
        });
    }

    let mut functions = Vec::with_capacity(program.functions.len());
    for f in &program.functions {
        functions.push(FunctionSummary {
            id: f.id,
            name: f.name.clone(),
            param_count: f.params.len(),
            local_count: f.locals.len(),
            generic_params: f.generics.parameter_count,
            stmt_count: count_stmts(&f.body),
        });
    }

    Ok(ProgramSummary {
        types,
        functions,
        statics_count: program.statics.len(),
        impls_count: program.impls.len(),
    })
}

fn count_stmts(stmts: &[rattle_arm_mir::Stmt]) -> usize {
    let mut total = 0;
    for s in stmts {
        total += 1;
        match s {
            rattle_arm_mir::Stmt::WithStorage { body, .. }
            | rattle_arm_mir::Stmt::WithWitness { body, .. }
            | rattle_arm_mir::Stmt::Block(body)
            | rattle_arm_mir::Stmt::Loop(body) => {
                total += count_stmts(body);
            }
            rattle_arm_mir::Stmt::Cond {
                then_body,
                else_body,
                ..
            } => {
                total += count_stmts(then_body) + count_stmts(else_body);
            }
            rattle_arm_mir::Stmt::Switch {
                arms, otherwise, ..
            } => {
                for a in arms {
                    total += count_stmts(&a.body);
                }
                total += count_stmts(otherwise);
            }
            _ => {}
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOWCASE_MIR_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/showcase.mir.txt"
    );

    #[test]
    fn compiles_showcase_mir_for_both_targets_and_emits_asm() {
        let mir = std::fs::read_to_string(SHOWCASE_MIR_PATH).expect("read showcase.mir.txt");

        let darwin = compile_mir_str(&mir, &CompileOptions::for_target(TargetOs::DarwinArm64))
            .expect("compile showcase for darwin-arm64");
        assert!(darwin.executable.starts_with(&0xfeed_facfu32.to_le_bytes()));
        assert!(darwin.asm_text.contains("_start:"));
        assert!(darwin.asm_text.contains("svc #128"));

        let linux = compile_mir_str(&mir, &CompileOptions::for_target(TargetOs::LinuxArm64))
            .expect("compile showcase for linux-arm64");
        assert!(linux.executable.starts_with(b"\x7fELF"));
        assert!(linux.asm_text.contains("_start:"));
        assert!(linux.asm_text.contains("svc #0"));
    }

    #[test]
    fn compiles_showcase_mir_with_custom_entry() {
        let mir = std::fs::read_to_string(SHOWCASE_MIR_PATH).expect("read showcase.mir.txt");
        let prog = parse_and_decode(&mir).expect("decode showcase.mir.txt");
        let summary = inspect_program(&prog).expect("inspect showcase");
        assert_eq!(summary.types.len(), 2);
        assert!(summary.types.iter().any(|t| t.name == "Shape"));
        let buf32 = summary
            .types
            .iter()
            .find(|t| t.name == "Buf32")
            .expect("Buf32 type summary");
        assert_eq!(buf32.size, Some(32));
        assert_eq!(buf32.align, Some(8));
        assert_eq!(summary.functions.len(), 5);

        let err = compile_program(
            &prog,
            &CompileOptions::for_target(TargetOs::DarwinArm64).entry("factorial"),
        )
        .unwrap_err();
        assert!(
            matches!(err, CodegenError::Unsupported(ref msg) if msg.contains("factorial")),
            "unexpected error for non-nullary entry: {err:?}"
        );

        let art = compile_program(
            &prog,
            &CompileOptions::for_target(TargetOs::DarwinArm64).entry("main"),
        )
        .expect("compile showcase with explicit entry main");
        assert!(art.executable.starts_with(&0xfeed_facfu32.to_le_bytes()));
        assert!(art.asm_text.contains("_start:"));
    }
}
